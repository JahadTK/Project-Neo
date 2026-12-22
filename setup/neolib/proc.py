"""Start, stop and look at the server. Only processes that this installation started are ever stopped."""
import base64
import glob
import json
import os
import re
import shlex
import signal
import struct
import subprocess
import time
import urllib.error
import urllib.request
import zlib

from . import conf, engine, models, system as S, ui
from .ui import Stop

SCRIPT = "neo_server.py"
OLD_SCRIPT = "solo_server.py"  # its name before 0.8.0 (a server of an earlier version may still run)
MULTI_SCRIPT = "multi_gpu_server.py"
UNIT = "project-neo.service"


def started_at(pid):
    """The kernel's start time of a process: with the pid it names one process, even after the pid is used again."""
    s = S.read(f"/proc/{pid}/stat")
    f = s[s.rfind(")") + 2:].split()
    return f[19] if len(f) > 19 and f[0] != "Z" else None


def boot():
    return S.read("/proc/sys/kernel/random/boot_id")


def alive(w):
    return w.get("boot") == boot() and started_at(w["pid"]) == w["started"] is not None


def workers():
    """The running server processes of this installation (one per card; today always one)."""
    return [w for w in (conf.state("server") or {}).get("workers", []) if alive(w)]


def ours(c=None):
    return {w["pid"] for w in workers()}


def by_hand():
    """Servers of this folder that were started without neo (server/run.sh): [pid]."""
    mine, out = ours(), []
    for d in glob.glob("/proc/[0-9]*/cmdline"):
        pid = int(d.split("/")[2])
        a = S.read(d).split("\0")
        s = next((x for x in a[1:5] if os.path.basename(x) in (SCRIPT, OLD_SCRIPT, MULTI_SCRIPT)), None)
        if s and pid not in mine:
            s = os.path.realpath(os.path.join(os.path.realpath(f"/proc/{pid}/cwd"), s))
            if s.startswith(os.path.realpath(conf.HOME) + "/"):
                out.append(pid)
    return out


def url(w):
    h = {"0.0.0.0": "127.0.0.1", "::": "[::1]"}.get(w["host"], w["host"])
    return f"http://{h}:{w['port']}"


def call(w, path, body=None, timeout=10, key=None):
    """(HTTP status, parsed JSON) or (0, reason)."""
    h = {"Content-Type": "application/json"}
    if key:
        h["Authorization"] = "Bearer " + key
    req = urllib.request.Request(url(w) + path, None if body is None else json.dumps(body).encode(), h)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never through a proxy
    try:
        with opener.open(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read())
        except ValueError:
            return e.code, {}
    except (OSError, ValueError) as e:
        return 0, str(getattr(e, "reason", e))


def empty(st, h):
    """Whether /health's answer (st, h) says the server runs with no model loaded (load_at_start = off, or ./neo unload)."""
    return st == 503 and isinstance(h, dict) and h.get("status") == "empty"


def log_tail(n=12):
    return engine.tail(conf.LOG, n)


def need(c):
    """Everything start needs, or a Stop that says what to do."""
    if c is None:
        raise Stop("Project Neo is not set up yet.", "Run ./neo setup")
    conf.validate(c)
    e = engine.find()
    if not e:
        raise Stop(f"The engine that belongs to this version ({conf.version()}) is missing. An engine from another version is "
                   "never used, because code and engine must match.", "Run ./neo setup; it fetches the right one and keeps your settings.")
    if not engine.venv_ok():
        raise Stop("The Python packages for this version are missing.", "Run ./neo setup")
    miss = models.status(c)["missing"]
    if miss:
        f = models.files(c)
        raise Stop("Missing or incomplete: " + "; ".join(f"{models.NAME[n]}" + (f" ({conf.tilde(f[n])})" if n in f else "") for n in miss) + ".",
                   ["If its drive is not connected, connect it.", "If it moved:            ./neo config model /new/folder   (or: ngram_file)",
                    "To download it:         ./neo setup"])
    if c["images"] == "on" and not models.projector(c):
        raise Stop("Image input is on, but the image projector (" + models.PROJECTOR + ") is missing.",
                   ["To get it:        ./neo config images on", "To go without:    ./neo config images off"])
    return e


def card(c):
    """Every card in the setting, checked: a P100, a new enough driver, and enough free VRAM. Returns them."""
    cards, err = S.smi()
    if not cards:
        raise Stop("The NVIDIA driver does not answer.", "See what is wrong:  ./neo doctor")
    p = [str(y["index"]) for y in cards if y["p100"] and not y["small"]]
    out = []
    for g in conf.gpus(c):
        x = next((x for x in cards if x["index"] == g), None)
        if x is None or not x["p100"] or x["small"]:
            raise Stop(f"Card {g} is " + ("not there." if x is None else f"a {x['name']}, not a 16 GB Tesla P100."),
                       f"Choose the P100:  ./neo config gpus {p[0]}" if p else "No 16 GB P100 was found; see ./neo doctor")
        if int(x["driver"].split(".")[0]) < S.DRIVER_MIN:
            raise Stop(f"NVIDIA driver {x['driver']} is too old; {S.DRIVER_MIN} or newer is needed.", S.driver_hint())
        want = S.VRAM_MIN[65536]
        for i in range(20):  # a server that just ended gives its memory back within seconds
            if x["free"] >= want or S.users(x):
                break
            time.sleep(0.5)
            x = next((y for y in S.smi()[0] if y["index"] == g), x)
        if x["free"] < want:
            who = [f"{name} (process {pid}) holds {mib} MiB" for pid, name, mib in S.users(x)] or ["something the driver does not name"]
            others = [i for i in p if i != str(g)]
            raise Stop(f"Card {g} has {x['free']} MiB free; a {int(c['context']) // 1024}K context needs about {want}. In use by: " + "; ".join(who) + ".",
                       ["Close that program (neo never stops programs it did not start), then run ./neo start again.",
                        *([f"Or use another card:  ./neo config gpus {others[0]}"] if others else [])])
        out.append(x)
    return out


TABLE_ENV = {"ram": {"NEO_NGRAM": "ram", "NEO_NGRAM_WARM": "1"}, "drive": {"NEO_NGRAM": "ssd", "NEO_NGRAM_WARM": "0"}}


def command(c, e):
    cards = conf.gpus(c)
    # always the several-card server, also for one card, so that cards can be added and taken out while it runs
    script = MULTI_SCRIPT
    cmd = [engine.python(), "-B", os.path.join(conf.ROOT, "server", script), models.engine_path(c), "--host", c["host"], "--port", c["port"],
           "--ctx", c["context"], "--reasoning-effort", c["reasoning"], "--lib", e["path"], *shlex.split(c["extra_args"])]
    cmd += ["--loop-guard", c["loop_guard"], "--loop-escalate", c["loop_escalate"], "--alias", c["alias"], "--stop-grace", c["stop_grace"],
            "--responses-mb", c["responses_mb"]]
    cmd += ["--no-mtp"] * (c["draft_mtp"] == "off") + ["--no-lookup"] * (c["draft_lookup"] == "off")
    if c["slots"] != "1":
        cmd += ["--slots", c["slots"], "--balance", c["balance"], "--prompt-order", c["prompt_order"]]
    if c["batch"] != "auto":
        cmd += ["--batch", c["batch"]]
    if c["load_at_start"] == "off":  # no card at start: ./neo load or the web page loads the model
        cmd += ["--no-load"]
    if conf.open_without_key(c):  # the user's choice; start and status say so
        cmd += ["--no-key-on-network"]
    if c["images"] == "on":  # off: nothing of the encoder loads
        cmd += ["--mmproj", models.projector(c), "--image-max-mb", c["image_max_mb"], "--image-cache-mb", c["image_cache_mb"]]
        cmd += ["--image-encoder", c["image_encoder"]]
        cmd += ["--image-fetch"] * (c["image_fetch"] == "on")
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    # the engine picks each card itself (neo_open_dev) by the number nvidia-smi shows, so every card stays visible: a
    # card added later must be one the process can see, and a list such as 1,2 must not be renumbered to 0,1
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", PYTHONUNBUFFERED="1", PYTHONUTF8="1", NEO_GPUS=",".join(str(g) for g in cards))
    env.setdefault("NEO_DRAFT_SET", os.path.join(conf.ROOT, "engine/data", models.variant_of(c).draft_set))
    env.setdefault("NEO_DRAFT_VOCAB", "65536")
    env.update(TABLE_ENV[models.table_place(c)[0]])
    env.setdefault("NEO_KV_STREAM", "1")  # one memory layout for every context size; conversations can be set aside
    env["NEO_NGRAM_WARM"] = "1" if c["ngram_warm"] == "on" else "0"
    env["NEO_VISION_MAX_TOKENS"] = c["image_max_tokens"]
    if c["image_threads"] != "auto":
        env["NEO_VIS_THREADS"] = c["image_threads"]
    if c["conversations_ram"] != "auto":
        env["NEO_PARK_GB"] = c["conversations_ram"]
    if float(c["conversations_disk"]) > 0:
        d = os.path.expanduser(c["conversations_folder"]) or os.path.join(conf.STATE, "conversations")
        os.makedirs(d, mode=0o700, exist_ok=True)
        env.update(NEO_PARK_DIR=d, NEO_PARK_DISK_GB=c["conversations_disk"])
    env.pop("NEO_API_KEY", None)
    if c["api_key"]:
        env["NEO_API_KEY"] = c["api_key"]  # not on the command line, where every user could read it
    return cmd, env


def record(c, pid):
    w = {"pid": pid, "started": started_at(pid), "boot": boot(), "gpu": conf.gpus(c)[0], "gpus": conf.gpus(c), "host": c["host"], "port": int(c["port"]),
         "context": int(c["context"]), "table": models.table_place(c)[0], "version": conf.version(), "root": conf.ROOT, "time": time.time()}
    conf.save_state("server", {"workers": [w]})
    return w


def service_active():
    return S.run(["systemctl", "--user", "is-active", "-q", UNIT])[0] == 0


def service_enabled():
    return S.run(["systemctl", "--user", "is-enabled", "-q", UNIT])[0] == 0


def preflight(c):
    """The checks before a start; returns the engine, or None if the server already runs."""
    e = need(c)
    for w in workers():
        if w["root"] != conf.ROOT:  # left by an interrupted update
            stop(quiet=True)
            continue
        st, h = call(w, "/health", timeout=5)
        state = ("is already running" if st == 200 else "is running with no model loaded (./neo load loads it)" if empty(st, h) else
                 "is still loading" if st == 503 else "runs but does not answer (./neo logs, ./neo restart)")
        ui.say(f"The server {state}: {url(w)}/v1   (process {w['pid']}, card {w['gpu']})")
        return None
    last = conf.state("server")
    if last and last.get("workers"):
        w = last["workers"][0]
        if w.get("boot") == boot():
            ui.say("The last server ended without ./neo stop (it crashed or was killed). Its last lines:")
            ui.say(log_tail(5))
        conf.drop_state("server")
    hand = by_hand()
    if hand:
        raise Stop(f"A server of this folder is already running; it was started by hand (process {hand[0]}).",
                   [f"Keep using it, or end it with  kill {hand[0]}  and run ./neo start again."])
    free, why = S.port_free(c["host"], c["port"])
    for _ in range(30 if not free and "in use" in why else 0):  # a server that just stopped can hold it a few seconds longer
        time.sleep(0.5)
        free, why = S.port_free(c["host"], c["port"])
        if free:
            break
    if not free:
        who = S.port_holder(c["port"])
        by = f"by {who[1]} (process {who[0]})" if who else "by another program"
        if "in use" in why:
            raise Stop(f"Port {c['port']} is already used {by}.", ["Choose another port:  ./neo config port 8095",
                       *([] if who else [f"To see what uses it:  sudo ss -ltnp 'sport = :{c['port']}'"])])
        raise Stop(f"The server cannot listen on {c['host']}:{c['port']}: {why}.", "Check 'host' and 'port' in neo.conf.")
    if c["load_at_start"] != "off":  # off: nothing goes on a card now; ./neo load checks them
        card(c)
    return e


def start(foreground=False, service=True, load=False):
    """load: the model loads at start whatever load_at_start says (the update's test of a new version)."""
    c = conf.load()
    if load and c is not None:
        c = dict(c, load_at_start="on")
    if not foreground and service and conf.ROOT == conf.HOME and service_enabled() and not workers():
        need(c)
        preflight(c)
        S.run(["systemctl", "--user", "reset-failed", UNIT])
        rc, _, err = S.run(["systemctl", "--user", "start", "--no-block", UNIT])
        if rc:
            raise Stop(f"The service did not start: {err.strip()}", "Turn it off to start without it:  ./neo service off")
        for _ in range(60):
            if workers():
                return wait_ready(c, workers()[0])
            time.sleep(0.5)
        raise Stop("The service did not start the server.", f"Look at:  journalctl --user -u {UNIT} -n 30")
    e = preflight(c)
    if e is None:
        return True
    cmd, env = command(c, e)
    ui.say(f"Starting; {models.table_line(c)}.")
    os.makedirs(conf.STATE, exist_ok=True)
    if os.path.exists(conf.LOG):
        os.replace(conf.LOG, conf.LOG + ".1")
    log = os.open(conf.LOG, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_APPEND, 0o600)
    if foreground:
        record(c, os.getpid())
        if ui.TTY:
            ui.say(f"Running in the foreground on {url({'host': c['host'], 'port': c['port']})}/v1; Ctrl-C ends it.")
            os.close(log)
        else:
            os.dup2(log, 1)
            os.dup2(log, 2)
        os.execve(cmd[0], cmd, env)
    p = subprocess.Popen(cmd, env=env, cwd=conf.HOME, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
    os.close(log)
    return wait_ready(c, record(c, p.pid), p)


def wait_ready(c, w, p=None):
    """Shows the loading progress until the server answers."""
    say = ui.Progress("loading the model", 15.4e9)
    t0 = time.time()
    last = 0
    try:
        while True:
            if p:
                p.poll()  # reaps it, so that a crash shows at once
            if not alive(w):
                say.done()
                conf.drop_state("server")
                raise Stop("The server ended while starting. Its last lines:\n" + log_tail(), explain(S.read(conf.LOG)))
            st, h = call(w, "/health", timeout=5)
            if st == 200 or empty(st, h):
                break
            now = time.time()
            if now - last > (2 if ui.TTY else 10):
                last = now
                if c.get("load_at_start") == "off":  # only the tokenizer and the page: seconds
                    say.line(f"  starting with no model loaded, {now - t0:.0f} s")
                    time.sleep(0.5)
                    continue
                gpus = w.get("gpus") or [w["gpu"]]
                cards = S.smi()[0]
                # several cards load one after another (the engine loads one model at a time), so the total is what counts
                got = sum(m for x in cards if x["index"] in gpus for pid, _, m in S.users(x)) * 2**20
                full = 16.3e9 * len(gpus)
                say.line(f"  loading the model: {min(99, 100 * got / full):.0f}%"
                         + (f" on {len(gpus)} cards" if len(gpus) > 1 else "") + f", {now - t0:.0f} s" if got < 0.975 * full else
                         f"  checking and warming up, {now - t0:.0f} s")
            time.sleep(0.5)
    except KeyboardInterrupt:
        say.done()
        ui.say("Cancelled.")
        stop(quiet=True)
        raise
    say.line(f"  ready after {time.time() - t0:.0f} s")
    say.done()
    if empty(st, h):
        ui.say(f"The server is running with no model loaded (load_at_start = off): {url(w)}/v1")
        ui.say("Requests get an error until it is loaded: ./neo load, or Load on the web page (the same address).")
    else:
        ui.say(f"The server is running: {url(w)}/v1")
    if conf.open_without_key(c):
        ui.say("Other computers reach it at this computer's address, same port. It has no API key, so anyone on the network can use it"
               " (set one:  ./neo config api_key SOME-LONG-SECRET).")
    elif not conf.is_local(c["host"]):
        ui.say("Other computers reach it at this computer's address, same port, with the API key from neo.conf.")
    return True


def explain(log):
    if "VRAM" in log and ("needs" in log or "fit" in log) or "out of memory" in log:
        return ["The card does not have enough free memory. See who uses it:  ./neo doctor", "A smaller context needs less:  ./neo config context 64K"]
    if "Address already in use" in log:
        return "Another program took the port. Choose another:  ./neo config port 8095"
    return "The whole log: ./neo logs. If this looks like a bug, open a GitHub issue with it and the output of ./neo doctor."


def stop_seconds():
    """The longest a server may take to end: the answers' grace, cutting them off, and writing the conversations to the drive
    (tens of GB of them in memory take minutes)."""
    return int(float((conf.load(quiet=True) or {}).get("stop_grace") or 8)) + 20 + 240


def service_patience():
    """The service's unit, if there is one, gets the same time: those written before 0.10.0 had 20 seconds, after which systemd
    killed the server in the middle of storing."""
    path = os.path.expanduser(f"~/.config/systemd/user/{UNIT}")
    old = S.read(path)
    new = re.sub(r"(?m)^TimeoutStopSec=.*$", f"TimeoutStopSec={stop_seconds() + 10}", old)
    if old and new != old:
        conf.write_atomic(path, new, 0o644)
        S.run(["systemctl", "--user", "daemon-reload"])


def stop(quiet=False):
    say = (lambda s: None) if quiet else ui.say
    ws = workers()
    if not ws:
        conf.drop_state("server")
        hand = by_hand()
        if hand and not quiet:
            say(f"No server started by neo is running. One was started by hand: process {hand[0]} (end it with  kill {hand[0]} ).")
        else:
            say("The server is not running.")
        return False
    if service_active() and any(str(w["pid"]) == S.run(["systemctl", "--user", "show", "-p", "MainPID", "--value", UNIT])[1].strip() for w in ws):
        service_patience()
        S.run(["systemctl", "--user", "stop", "--no-block", UNIT])
    else:
        for w in ws:
            os.kill(w["pid"], signal.SIGTERM)
    say("Stopping; an answer in progress gets a few seconds to finish.")
    for sig, seconds in ((None, stop_seconds()), (signal.SIGKILL, 10)):
        left = [w for w in ws if alive(w)]
        for w in left if sig else []:
            os.kill(w["pid"], sig)
        end = time.time() + seconds
        while time.time() < end and any(alive(w) for w in ws):
            reap()
            time.sleep(0.2)
    if any(alive(w) for w in ws):
        raise Stop(f"Process {ws[0]['pid']} does not end. The driver may be stuck.", "Restart the computer if it stays that way.")
    conf.drop_state("server")
    gpus = {g for w in ws for g in (w.get("gpus") or [w["gpu"]])}
    for _ in range(20):  # the driver takes the memory back a moment after the process is gone
        cards = [x for x in S.smi()[0] if x["index"] in gpus]
        if all(x["free"] > 0.9 * x["total"] for x in cards):
            break
        time.sleep(0.5)
    say("Stopped." + "".join(f" Card {x['index']} has {x['free']} of {x['total']} MiB free." for x in cards))
    if any(x["free"] <= 0.9 * x["total"] for x in cards):
        say("Another program holds the rest (see ./neo doctor).")
    return True


def reap():
    try:
        while os.waitpid(-1, os.WNOHANG)[0]:
            pass
    except ChildProcessError:
        pass


def status():
    c = conf.load()
    if c is None:
        ui.say("Project Neo is not set up yet. Run ./neo setup")
        return 1
    ws = workers()
    ui.say(f"Project Neo {conf.version()}")
    if not ws:
        last = conf.state("server")
        if last and last["workers"][0].get("boot") == boot():
            ui.say("The server is not running; it ended without ./neo stop. See ./neo logs, then ./neo start")
        else:
            ui.say("The server is not running. Start it:  ./neo start")
        ui.say(f"  model     {models.which(c)}")
        ui.say(f"  models    {models.where(c)}")
        ui.say(f"  images    {models.images_line(c)}")
        for pid in by_hand():
            ui.say(f"One was started by hand: process {pid}")
        return 1
    for w in ws:
        st, h = call(w, "/health", timeout=5)
        st2, s = call(w, "/stats", timeout=5, key=c["api_key"])
        gpus = w.get("gpus") or [w["gpu"]]
        ui.say(f"  address   {url(w)}/v1")
        ui.say(f"  state     {'ready' if st == 200 else 'no model loaded' if empty(st, h) else 'loading' if st == 503 else 'not answering'}, "
               f"up {ui.duration(time.time() - w['time'])}"
               + (f", {h['busy']} working, {h['waiting']} waiting" if st == 200 and "busy" in h else ""))
        if empty(st, h):
            ui.say("            nothing is on the cards; requests get an error until ./neo load (or Load on the web page) loads it")
        ui.say(f"  model     {models.which(c)}")
        ui.say(f"  models    {models.where(c)}; n-gram table " + ("in memory" if w.get("table") != "drive" else "read from the drive"))
        ui.say(f"  context   {w['context']} tokens" + (f", prompts read {s['batch']} at a time" if st2 == 200 else ""))
        if st == 200 and "images" in h:  # what the running server does; neo.conf may have changed since
            img = "on, PNG, JPEG and WebP" if h["images"] else "off"
            if h["images"] != (c["images"] == "on"):
                img += f" (neo.conf says {c['images']}: ./neo restart)"
        else:
            img = models.images_line(c)
        ui.say(f"  images    {img}")
        if len(gpus) > 1:
            # one line per card: what each is doing, and how many conversations moved between them
            per = {x["gpu"]: x for x in (s.get("cards", {}).get("cards") or [])} if st2 == 200 else {}
            for g in gpus:
                x = next((y for y in S.smi()[0] if y["index"] == g), None)
                p = per.get(g)
                extra = f", {p['served']} requests" if p else ""
                if p and (p["handovers_in"] or p["handovers_out"]):
                    extra += f", {p['handovers_in']} conversations taken over, {p['handovers_out']} handed on"
                ui.say(f"  card {g}    {x['name'] if x else 'not there'}, {x['free'] if x else '?'} MiB free{extra}")
            if st2 == 200:
                hc = s.get("cards", {})
                ui.say(f"  together  {len(gpus)} cards, one port; {hc.get('conversations', 0)} conversations known"
                       + (f", {hc.get('handover_failed', 0)} handovers fell back to reading again" if hc.get("handover_failed") else ""))
        else:
            for x in S.smi()[0]:
                if x["index"] == gpus[0]:
                    ui.say(f"  card      {x['index']}: {x['name']}, {x['free']} MiB free")
        ui.say(f"  process   {w['pid']}, version {w['version']}")
        if w["version"] != conf.version():
            ui.say("  The code has changed since it started:  ./neo restart")
    return 0


def reason(r):
    """The message of an error answer (OpenAI's shape, or the page's {"error": text})."""
    if isinstance(r, dict):
        e = r.get("error")
        return (e.get("message") if isinstance(e, dict) else e) or str(r)
    return str(r)


def cards_now(c, w):
    """What the running server has: (its cards, {card: change} for those being loaded, taken off or failed, whether it may be
    left with none), from the web page's figures."""
    st, s = call(w, "/neo/stats?requests=1&graph=30&window=1", timeout=20, key=c["api_key"])
    if st != 200:
        raise Stop(f"The server does not answer as expected ({st}: {reason(s)}).", "See ./neo status and ./neo logs")
    return {x["gpu"] for x in s["cards"]}, {x["gpu"]: x for x in s.get("card_changes") or []}, bool(s.get("can_empty"))


def running(c):
    if c is None:
        raise Stop("Project Neo is not set up yet.", "Run ./neo setup")
    ws = workers()
    if not ws:
        raise Stop("The server is not running.", "Start it first:  ./neo start")
    return ws[0]


def load(cards=None):
    """./neo load [CARDS]: the running server loads the model on these cards (default: the gpus setting), and this waits until
    they serve. Cards it has already stay as they are."""
    c = conf.load()
    w = running(c)
    if cards:
        try:
            want = conf.gpus({"gpus": conf.check("gpus", cards)})
        except ValueError as e:
            raise Stop(f"./neo load {cards}: {e}")
    else:
        want = conf.gpus(c)
    have, changing, _ = cards_now(c, w)
    todo = [g for g in want if g not in have and changing.get(g, {}).get("state") not in ("loading", "removing")]
    wait = [g for g in want if g not in have]
    if not wait:
        ui.say(f"The model is already loaded on card{'s' if len(want) > 1 else ''} {', '.join(map(str, want))}: {url(w)}/v1")
        return True
    if todo:
        card(dict(c, gpus=",".join(map(str, todo))))  # a P100, the driver, enough free VRAM
    for g in todo:
        st, r = call(w, "/neo/cards", {"action": "load", "gpu": g}, timeout=30, key=c["api_key"])
        if st != 200:
            raise Stop(f"Card {g}: {reason(r)}")
    say = ui.Progress("loading the model", 15.4e9)
    t0 = last = time.time()
    try:
        while True:
            if not alive(w):
                say.done()
                raise Stop("The server ended while loading. Its last lines:\n" + log_tail(), explain(S.read(conf.LOG)))
            have, changing, _ = cards_now(c, w)
            failed = [(g, changing[g].get("error") or "") for g in wait if changing.get(g, {}).get("state") == "failed"]
            if failed:
                say.done()
                raise Stop("; ".join(f"Card {g} could not load the model: {e}" for g, e in failed), explain(" ".join(e for _, e in failed)))
            if all(g in have for g in wait):
                break
            now = time.time()
            if now - last < (2 if ui.TTY else 10):
                time.sleep(1)
                continue
            last = now
            cards_ = [x for x in S.smi()[0] if x["index"] in wait]
            got = sum(m for x in cards_ for pid, _, m in S.users(x) if pid in ours()) * 2**20
            full = 16.3e9 * len(wait)
            say.line(f"  loading the model: {min(99, 100 * got / full):.0f}%" + (f" on {len(wait)} cards" if len(wait) > 1 else "")
                     + f", {now - t0:.0f} s" if got < 0.975 * full else f"  checking and warming up, {now - t0:.0f} s")
            time.sleep(1)
    except KeyboardInterrupt:
        say.done()
        ui.say("Stopped waiting; the server goes on loading (./neo status shows it).")
        raise
    say.line(f"  ready after {time.time() - t0:.0f} s")
    say.done()
    ui.say(f"The model is loaded on card{'s' if len(want) > 1 else ''} {', '.join(map(str, want))}: {url(w)}/v1")
    return True


def unload():
    """./neo unload: every card's model is taken off (an answer in progress is finished first), and the server goes on with none,
    as after a start with load_at_start = off. Only a server started that way can be left with none."""
    c = conf.load()
    w = running(c)
    have, changing, can_empty = cards_now(c, w)
    busy = sorted(g for g, x in changing.items() if x["state"] == "loading")
    if not have and not busy:
        ui.say("No model is loaded; the cards are free.")
        return True
    if not can_empty:
        raise Stop("This server was started with load_at_start = on, so it keeps the model on at least one card.",
                   ["To end it:                      ./neo stop",
                    "To start with no model instead:  ./neo config load_at_start off, then ./neo restart"])
    if busy:
        raise Stop(f"Card {', '.join(map(str, busy))} is still loading the model.", "Wait until it is loaded (./neo status), then ./neo unload")
    for g in sorted(have):
        st, r = call(w, "/neo/cards", {"action": "unload", "gpu": g}, timeout=30, key=c["api_key"])
        if st != 200:
            raise Stop(f"Card {g}: {reason(r)}")
    ui.say("Taking the model off; an answer in progress is finished first.")
    t0 = time.time()
    while True:
        left, changing, _ = cards_now(c, w)
        if not left and not any(x["state"] == "removing" for x in changing.values()):
            break
        if left and not any(x["state"] == "removing" for x in changing.values()) and time.time() - t0 > 5:
            err = "; ".join(x.get("error") or "" for x in changing.values() if x.get("error"))
            raise Stop(f"Card {', '.join(map(str, sorted(left)))} still has the model" + (f": {err}" if err else "."), "See ./neo logs")
        time.sleep(0.5)
    for _ in range(20):  # the driver takes the memory back a moment after the model is closed
        cards_ = [x for x in S.smi()[0] if x["index"] in have]
        if all(x["free"] > 0.9 * x["total"] for x in cards_):
            break
        time.sleep(0.5)
    ui.say("No model is loaded now; requests get an error until ./neo load." + "".join(f" Card {x['index']} has {x['free']} of {x['total']} MiB free."
                                                                                     for x in cards_))
    return True


def logs(follow=False, n=60):
    if not os.path.exists(conf.LOG):
        ui.say("There is no log yet.")
        return 1
    if follow:
        os.execvp("tail", ["tail", "-n", str(n), "-F", conf.LOG])
    ui.say("\n".join(S.read(conf.LOG).splitlines()[-n:]))
    return 0


def service(on):
    path = os.path.expanduser(f"~/.config/systemd/user/{UNIT}")
    if S.run(["systemctl", "--user", "show-environment"])[0]:
        raise Stop("This system has no systemd user services.", "Start the server with ./neo start instead.")
    if not on:
        if workers() and service_active():
            stop()
        S.run(["systemctl", "--user", "disable", "--now", UNIT], 60)
        if os.path.exists(path):
            os.remove(path)
        S.run(["systemctl", "--user", "daemon-reload"])
        ui.say("The service is off and removed. ./neo start still works by hand.")
        return
    was = bool(workers())
    if was:
        stop()
    q = os.path.join(conf.HOME, "neo").replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%")
    conf.write_atomic(path, f"""[Unit]
Description=Project Neo

[Service]
ExecStart="{q}" start --foreground
Restart=on-failure
RestartSec=20
TimeoutStopSec={stop_seconds() + 10}

[Install]
WantedBy=default.target
""", 0o644)
    S.run(["systemctl", "--user", "daemon-reload"])
    rc, _, err = S.run(["systemctl", "--user", "enable", UNIT])
    if rc:
        raise Stop(f"The service could not be turned on: {err.strip()}")
    ui.say("The service is on: the server starts when you log in. ./neo start, stop and restart work as before.")
    if S.run(["loginctl", "show-user", str(os.getuid()), "-p", "Linger", "--value"])[1].strip() != "yes":
        ui.say(f"To start it at boot, before anyone logs in, run once:  sudo loginctl enable-linger {shlex.quote(os.environ.get('USER') or str(os.getuid()))}")
    if was:
        start()


TOOL = {"type": "function", "function": {"name": "get_weather", "description": "Current weather in a city", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city", "days"]}}}


def red_png(w=64, h=48):
    """A small red PNG, made here (zlib only), for the image test."""
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    rows = b"".join(b"\x00" + b"\xdc\x14\x14" * w for _ in range(h))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


def quick_test():
    """A few requests to the running server. Returns True if all is well."""
    c = conf.load(quiet=True)
    ws = workers()
    if not ws:
        raise Stop("The server is not running.", "Start it first:  ./neo start")
    w, good = ws[0], True

    def chat(text, **kw):
        st, r = call(w, "/v1/chat/completions", dict({"messages": [{"role": "user", "content": text}], "temperature": 0,
                                                      "reasoning_effort": "off"}, **kw), 300, c["api_key"])
        if st != 200:
            return None, f"{st}: {r if isinstance(r, str) else (r.get('error') or r)}"
        return r, ""

    def result(okay, name, detail=""):
        nonlocal good
        good = good and okay
        (ui.ok if okay else ui.fail)(name + (f": {detail}" if detail else ""))

    ui.say("Testing the server.")
    r, why = chat("What is 17 + 25? Answer with the number only.", max_tokens=20)
    a = r["choices"][0]["message"]["content"].strip() if r else why
    result("42" in a, "a short question", f"17 + 25 = {a}" if r else a)
    r, why = chat("Write about 200 words on why the sky is blue.", max_tokens=300)
    result(bool(r) and len(r["choices"][0]["message"]["content"]) > 300, "a longer answer",
           f"{r['timings']['predicted_per_second']:.0f} tokens per second" if r else why)
    r, why = chat("What will the weather be in Zürich over the next 3 days?", tools=[TOOL], max_tokens=200)
    calls = (r["choices"][0]["message"].get("tool_calls") or []) if r else []
    try:
        args = json.loads(calls[0]["function"]["arguments"])
        fine = calls[0]["function"]["name"] == "get_weather" and "rich" in args["city"] and args["days"] == 3
    except (IndexError, KeyError, ValueError, TypeError):
        fine = False
    result(fine, "a tool call (what agents need)", "" if fine else why or "the model did not call the tool")
    if c["images"] == "on":
        r, why = chat([{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(red_png()).decode()}},
                       {"type": "text", "text": "What colour fills this image? One word."}], max_tokens=10)
        a = r["choices"][0]["message"]["content"].strip() if r else why
        result(bool(r) and "red" in a.lower(), "an image", f"{a}, encoded in {r['timings'].get('image_encode_ms', 0) / 1e3:.1f} s" if r else a)
    ui.say("All good." if good else "Something is wrong. Look at ./neo logs, and open a GitHub issue with ./neo doctor's output.")
    return good
