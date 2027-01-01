"""Start, stop and look at the server. Only processes that this installation started are ever stopped."""
import base64
import contextlib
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

from . import conf, engine, fit, forget, models, system as S, ui
from .ui import Stop

SCRIPT = "neo_server.py"
OLD_SCRIPT = "solo_server.py"  # its name before 0.8.0 (a server of an earlier version may still run)
MULTI_SCRIPT = "multi_gpu_server.py"
FRONT = "front.py"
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


def family(pid):
    """A process and those it started: the server and those of its models."""
    out, more = {pid}, [pid]
    while more:
        p = more.pop()
        for t in glob.glob(f"/proc/{p}/task/*/children"):
            for x in S.read(t).split():
                if int(x) not in out:
                    out.add(int(x))
                    more.append(int(x))
    return out


def ours(c=None):
    return {p for w in workers() for p in family(w["pid"])}


def by_hand():
    """Servers of this folder that were started without neo (server/run.sh): [pid]."""
    mine, out = ours(), []
    for d in glob.glob("/proc/[0-9]*/cmdline"):
        pid = int(d.split("/")[2])
        a = S.read(d).split("\0")
        s = next((x for x in a[1:5] if os.path.basename(x) in (SCRIPT, OLD_SCRIPT, MULTI_SCRIPT, FRONT)), None)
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


def need(c, d=None):
    """Everything a start needs, or a Stop that says what to do. d: only this model (a view); without: every one that is loaded."""
    if c is None:
        raise Stop("Project Neo is not set up yet.", "Run ./neo setup")
    conf.validate(c)
    e = engine.find()
    if not e:
        raise Stop(f"The engine that belongs to this version ({conf.version()}) is missing. An engine from another version is "
                   "never used, because code and engine must match.", "Run ./neo setup; it fetches the right one and keeps your settings.")
    if not engine.venv_ok():
        raise Stop("The Python packages for this version are missing.", "Run ./neo setup")
    if not conf.there(c):
        raise Stop("No model is set up yet.", "Run ./neo setup")
    for x in conf.views(c) if d is None else [d]:
        miss = models.status(x)["missing"]
        if miss:
            f, m = models.files(x), x["variant"]
            raise Stop("Missing or incomplete: " + "; ".join(f"{models.NAME[n]}" + (f" ({conf.tilde(f[n])})" if n in f else "") for n in miss) + ".",
                       ["If its drive is not connected, connect it.", f"If it moved:       ./neo config {m}.model /new/folder   (or: {m}.ngram_file)",
                        f"To download it:    ./neo get {m}"])
        if x["images"] == "on" and not models.projector(x):
            raise Stop("Image input is on, but the image projector (" + models.PROJECTOR + ") is missing.",
                       ["To get it:        ./neo config images on", "To go without:    ./neo config images off"])
    return e


def card(ds):
    """Every card of these models (views), checked: a P100, a new enough driver, and enough free VRAM. Returns them."""
    cards, err = S.smi()
    if not cards:
        raise Stop("The NVIDIA driver does not answer.", "See what is wrong:  ./neo doctor")
    p = [str(y["index"]) for y in cards if y["p100"]]
    out = []
    for g, c in sorted(((g, d) for d in ds for g in conf.gpus(d)), key=lambda x: x[0]):
        load = f"./neo load {c['variant']} "
        x = next((x for x in cards if x["index"] == g), None)
        if x is None or not x["p100"]:
            raise Stop(f"Card {g} is " + ("not there." if x is None else f"a {x['name']}, not a Tesla P100."),
                       f"The P100s here: {', '.join(p)}; for example  {load}{p[0]}" if p else "No P100 was found; see ./neo doctor")
        if int(x["driver"].split(".")[0]) < S.DRIVER_MIN:
            raise Stop(f"NVIDIA driver {x['driver']} is too old; {S.DRIVER_MIN} or newer is needed.", S.driver_hint())
        want = S.vram_min(x)
        for i in range(20):  # a server that just ended gives its memory back within seconds
            if x["free"] >= want or S.users(x):
                break
            time.sleep(0.5)
            x = next((y for y in S.smi()[0] if y["index"] == g), x)
        if x["free"] < want:
            who = [f"{name} (process {pid}) holds {mib} MiB" for pid, name, mib in S.users(x)] or ["something the driver does not name"]
            others = [i for i in p if i != str(g)]
            raise Stop(f"Card {g} has {x['free']} MiB free; a {int(c['context']) // 1024}K context needs about {want}. In use by: " + "; ".join(who) + ".",
                       ["Close that program (neo never stops programs it did not start), then try again.",
                        *([f"Or use another card:  {load}{others[0]}"] if others else [])])
        out.append(x)
    ex, free = sum(models.experts_ram(d) for d in ds), S.ram()[1]
    if ex and free and free < ex + fit.START_RAM:
        raise Stop(f"{'A 12 GB card' if S.small_cards() & {g for d in ds for g in conf.gpus(d)} else 'One card'} holds only a part of the model's experts; all of them stay in system memory, {ex / 1e9:.1f} GB of it, and with the rest "
                   f"about {(ex + fit.START_RAM) / 2**30:.0f} GB must be free. Free now: {free / 2**30:.0f} GB.",
                   "Close other programs, or load it on two 16 GB cards that work as one (0+1).")
    return out


TABLE_ENV = {"ram": {"NEO_NGRAM": "ram", "NEO_NGRAM_WARM": "1"}, "drive": {"NEO_NGRAM": "ssd", "NEO_NGRAM_WARM": "0"}}


def command(c, e):
    """(command, environment) of the server: server/front.py, which runs no model itself. It starts a process for each model that is loaded
    (worker) and ends it when the model is unloaded."""
    cmd = [engine.python(), "-B", os.path.join(conf.ROOT, "server", FRONT), "--host", c["host"], "--port", c["port"], "--lib", e["path"], "--stop-grace", c["stop_grace"]]
    if conf.open_without_key(c):  # the user's choice; start and status say so
        cmd += ["--no-key-on-network"]
    for x in c["web_origins"].split():
        cmd += ["--web-origin", x]
    words = shlex.split(c["extra_args"])
    for i, x in enumerate(words):  # the only one of the extra options that is the front's
        if x == "--allowed-host" and i + 1 < len(words) or x.startswith("--allowed-host="):
            cmd += words[i:i + 2] if x == "--allowed-host" else [x]
    if c["load_at_start"] == "off":  # nothing at the start: ./neo load, the web page or a request (load_on_request) loads a model
        cmd += ["--no-load"]
    env = clean_env()
    env.pop("NEO_API_KEY", None)
    if c["api_key"]:
        env["NEO_API_KEY"] = c["api_key"]  # not on the command line, where every user could read it
    return cmd, env


def clean_env():
    env = dict(os.environ)
    # every card stays visible, by the number nvidia-smi shows: a list such as 1,2 must not be renumbered to 0,1
    for k in ("PYTHONPATH", "PYTHONHOME", "CUDA_VISIBLE_DEVICES"):
        env.pop(k, None)
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", PYTHONUNBUFFERED="1", PYTHONUTF8="1")
    return env


def worker(d, lib, others=(), wait=False):
    """(command, environment) of the process that runs one model: d is its view with the cards. It listens on this computer only, on a port the
    front gives it. others: the models that run already, for the place of the n-gram table. wait: it loads when the first request comes."""
    cmd, env = one(d, {"path": lib}, models.place_beside(d, others))
    for name, value in (("--host", "127.0.0.1"), ("--port", "0")):
        cmd[cmd.index(name) + 1] = value
    drop = {"--no-key-on-network", "--no-load"}
    cmd = [x for x in cmd if x not in drop] + (["--no-load", "--load-on-request", d["gpus"]] if wait else [])
    if float(d["conversations_disk"]) > 0:
        if not others:
            forget.move_in(d, d["variant"])
        env["NEO_PARK_DIR"] = os.path.join(env["NEO_PARK_DIR"], d["variant"])
        os.makedirs(env["NEO_PARK_DIR"], mode=0o700, exist_ok=True)
    env["NEO_PART"] = d["variant"]
    return cmd, env


def one(c, e, table):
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
    if c["conversations_days"] != "0":
        cmd += ["--forget-days", f"{conf.seconds(c['conversations_days']) / 86400:.9g}"]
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
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", PYTHONUNBUFFERED="1", PYTHONUTF8="1", NEO_GPUS=c["gpus"])
    env.setdefault("NEO_DRAFT_SET", os.path.join(conf.ROOT, "engine/data", models.variant_of(c).draft_set))
    env.setdefault("NEO_DRAFT_VOCAB", "65536")
    env.update(TABLE_ENV[table[0]])
    env.setdefault("NEO_KV_STREAM", "1")  # one memory layout for every context size; conversations can be set aside
    env["NEO_NGRAM_WARM"] = "1" if c["ngram_warm"] == "on" else "0"
    env["NEO_VISION_MAX_TOKENS"] = c["image_max_tokens"]
    env.pop("NEO_INDEX_BITS", None)
    bits = fit.resolve(c)[0]
    if bits != "32":  # not set at 32, so that conversations stored by 0.11.0 and before continue
        env["NEO_INDEX_BITS"] = bits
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
    w = {"pid": pid, "started": started_at(pid), "boot": boot(), "gpus": conf.every_gpu(c) if c["load_at_start"] != "off" else [], "host": c["host"], "port": int(c["port"]),
         "version": conf.version(), "root": conf.ROOT, "time": time.time()}
    conf.save_state("server", {"workers": [w]})
    return w


def unit_path():
    return os.path.expanduser(f"~/.config/systemd/user/{UNIT}")


def service_of_another():
    """The ./neo of a service that belongs to another Project Neo folder, or "". That one is never started, stopped or changed from
    here: with two folders on one computer, the second would otherwise start, end or replace the first one's server. A service whose
    folder is gone (it was moved) belongs to nobody."""
    m = re.search(r'(?m)^ExecStart="((?:[^"\\]|\\.)*)"', S.read(unit_path()))
    p = re.sub(r"\\(.)", r"\1", m.group(1)).replace("%%", "%") if m else ""
    return p if p and os.path.exists(p) and os.path.realpath(p) != os.path.realpath(os.path.join(conf.HOME, "neo")) else ""


def service_active():
    return not service_of_another() and S.run(["systemctl", "--user", "is-active", "-q", UNIT])[0] == 0


def service_enabled():
    return not service_of_another() and S.run(["systemctl", "--user", "is-enabled", "-q", UNIT])[0] == 0


def preflight(c):
    """The checks before a start; returns the engine, or None if the server already runs."""
    e = need(c)
    for w in workers():
        if w["root"] != conf.ROOT:  # left by an interrupted update
            stop(quiet=True)
            continue
        st, h = call(w, "/health", timeout=5)
        state = ("is already running" if st == 200 else "is running with no model loaded (./neo load loads one)" if empty(st, h) else
                 "is still loading" if st == 503 else "runs but does not answer (./neo logs, ./neo restart)")
        ui.say(f"The server {state}: {url(w)}/v1   (process {w['pid']})")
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
    if c["load_at_start"] != "off":  # off: nothing goes on a card now; loading checks them
        card(conf.views(c))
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
    vs = conf.views(c) if c["load_at_start"] != "off" else []
    ui.say("Starting" + (", with " + ", ".join(f"{d['variant']} on {d['gpus']}" for d in vs) if vs else "") + ".")
    if S.small_cards() & {g for d in vs for g in conf.gpus(d)}:
        ui.say(fit.SMALL_SAYS)
    note = fit.memory_note(vs)
    if note:
        (ui.warn if note[0] == "short" else ui.info)(note[1])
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
            if (st == 200 or empty(st, h)) and "loading" not in ((h.get("models") or {}).values() if isinstance(h, dict) else ()):
                break
            now = time.time()
            if now - last > (2 if ui.TTY else 10):
                last = now
                if c.get("load_at_start") == "off":  # only the tokenizer and the page: seconds
                    say.line(f"  starting, {now - t0:.0f} s")
                    time.sleep(0.5)
                    continue
                gpus = w["gpus"]
                cards = S.smi()[0]
                # several cards load one after another (the engine loads one model at a time), so the total is what counts
                got = sum(m for x in cards if x["index"] in gpus for pid, _, m in S.users(x) if pid in family(w["pid"])) * 2**20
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
    ui.say(f"The server is running: {url(w)}/v1" + ("  (no model is loaded: ./neo load, or the web page at the same address)" if empty(st, h) else ""))
    for name, state in (h.get("models") or {}).items():
        ui.say(f"  {name}: {state}")
    failed = [x for x in (h.get("failed") or [])]
    for x in failed:
        ui.warn(f"{x['model']} was not loaded: {x['error']}")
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
    path = unit_path()
    if service_of_another():
        return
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
    mine = {p for w in ws for p in family(w["pid"])}
    gpus = {x["index"] for x in S.smi()[0] if any(pid in mine for pid, _, _ in S.users(x))}
    if service_active() and any(str(w["pid"]) == S.run(["systemctl", "--user", "show", "-p", "MainPID", "--value", UNIT])[1].strip() for w in ws):
        service_patience()
        S.run(["systemctl", "--user", "stop", "--no-block", UNIT])
    else:
        for w in ws:
            with contextlib.suppress(ProcessLookupError):  # it has just ended by itself
                os.kill(w["pid"], signal.SIGTERM)
    say("Stopping; an answer in progress gets a few seconds to finish.")
    for sig, seconds in ((None, stop_seconds()), (signal.SIGKILL, 10)):
        left = [w for w in ws if alive(w)]
        for w in left if sig else []:
            with contextlib.suppress(ProcessLookupError):
                os.kill(w["pid"], sig)
        end = time.time() + seconds
        while time.time() < end and any(alive(w) for w in ws):
            reap()
            time.sleep(0.2)
    if any(alive(w) for w in ws):
        raise Stop(f"Process {ws[0]['pid']} does not end. The driver may be stuck.", "Restart the computer if it stays that way.")
    conf.drop_state("server")
    for _ in range(20):  # the driver takes the memory back a moment after the process is gone
        cards = [x for x in S.smi()[0] if x["index"] in gpus] if gpus else []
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
        for d in conf.views(c):
            ui.say(f"  {d['variant']:<9} {models.variant_of(d).title}, on {'cards' if len(conf.gpus(d)) > 1 else 'card'} {d['gpus']} when it runs")
        ui.say(f"  images    {models.images_line(conf.view(c))}")
        for pid in by_hand():
            ui.say(f"One was started by hand: process {pid}")
        return 1
    w = ws[0]
    st, h = call(w, "/health", timeout=5)
    st2, m = call(w, "/neo/models", timeout=20, key=c["api_key"])
    ui.say(f"  address   {url(w)}/v1")
    ui.say(f"  state     {'ready' if st == 200 else 'no model is loaded' if empty(st, h) else 'loading' if st == 503 else 'not answering'}, "
           f"up {ui.duration(time.time() - w['time'])}" + (f", {h['busy']} working, {h['waiting']} waiting" if st == 200 and "busy" in h else ""))
    if st2 == 200:
        show_models(c, m)
    if c["load_on_request"] != "off":
        ui.say(f"  requests  load the model they name if it is not loaded, on {'the cards it had last' if c['load_on_request'] == 'last' else 'the first free P100s'}; after "
               "./neo unload " + ("not until it is loaded by hand (after_unload = wait)" if c["after_unload"] == "wait" else "too (after_unload = load)"))
    if c["idle_unload"] != "0":
        ui.say(f"  idle      a model that gets no request for {c['idle_unload']} minutes is unloaded (idle_unload)")
    if isinstance(h, dict) and "images" in h:
        ui.say("  images    " + ("on, PNG, JPEG and WebP" if h["images"] else "off") + ("" if h["images"] == (c["images"] == "on") else f" (neo.conf says {c['images']}: ./neo restart)"))
    ui.say(f"  process   {w['pid']}, version {w['version']}")
    if w["version"] != conf.version():
        ui.say("  The code has changed since it started:  ./neo restart")
    return 0


STATES = {"ready": "ready", "loading": "loading", "unloading": "is being unloaded", "off": "not loaded", "failed": "could not be loaded", "getting": "being downloaded"}


def show_models(c, m, every=False):
    """The models of /neo/models: the loaded ones, or every one that Neo knows."""
    for x in m["models"]:
        if x["state"] == "off" and not every:
            continue
        on = f" on {'cards' if len(x['cards']) > 1 else 'card'} {x['cards']}" + (" as one" if "+" in x["cards"] else "") if x["cards"] else ""
        ui.say(f"  {x['key']:<9} {STATES.get(x['state'], x['state'])}{on}, context {x['context'] // 1024}K, {x['slots']} at once"
               + (f", index {x['index_bits']} bits" if x.get("index_bits") else "") if x["state"] != "off" else
               f"  {x['key']:<9} " + ("not loaded" + (f" (last on {x['last']})" if x["last"] else "") if x["there"] else f"not here ({x['size'] / 1e9:.1f} GB to download: ./neo get {x['key']})"))
        if x["state"] != "off" or every:
            ui.say(f"            {x['title']}; apps call it {x['name']}")
        if x.get("error"):
            ui.say(f"            {x['error']}")
    for x in m["cards"]:
        who = next((y["key"] for y in m["models"] if y["key"] == x["model"]), None)
        ui.say(f"  card {x['gpu']}    {x['name']}, {x['free_mib']} of {x['mem_mib']} MiB free" + (f", {who}" if who else ", in use by another program" if x["foreign"] else ""))


def reason(r):
    """The message of an error answer (OpenAI's shape, or the page's {"error": text})."""
    if isinstance(r, dict):
        e = r.get("error")
        return (e.get("message") if isinstance(e, dict) else e) or str(r)
    return str(r)


def running(c):
    if c is None:
        raise Stop("Project Neo is not set up yet.", "Run ./neo setup")
    ws = workers()
    if not ws:
        raise Stop("The server is not running.", "Start it first:  ./neo start")
    return ws[0]


def the_models(c, w):
    st, m = call(w, "/neo/models", timeout=30, key=c["api_key"])
    if st != 200:
        raise Stop(f"The server does not answer as expected ({st}: {reason(m)}).", "See ./neo status and ./neo logs")
    return m


def pick(c, words):
    """What ./neo load means: [(model, its cards or None for those the server proposes)]. words: MODEL, MODEL CARDS, CARDS or none (what was
    loaded last)."""
    named = [conf.by_name(c, x) for x in words]
    if not words:
        return conf.loaded(c)
    if len(words) > 2 or len(words) == 2 and not named[0]:
        raise Stop(f"./neo load {' '.join(words)}: give a model, or a model and its cards.", ["The models: " + ", ".join(conf.MODELS), "For example:  ./neo load q4 0+1"])
    cards = words[-1] if named[-1] is None else None
    if cards is not None:
        if not cards[:1].isdigit():
            raise Stop(f"There is no model called {cards}.", "The models: " + ", ".join(conf.MODELS))
        try:
            cards = conf.check("gpus", cards)
        except ValueError as e:
            raise Stop(f"./neo load {' '.join(words)}: {e}")
    m = next((x for x in named if x), None)
    if m is None:
        if len(conf.there(c)) != 1:
            raise Stop(f"Which model shall go on {cards}?", [f"./neo load {x} {cards}" for x in conf.there(c)])
        m = conf.there(c)[0]
    return [(m, cards)]


def load(words=(), switch=False, context=None, slots=None):
    """./neo load [MODEL] [CARDS]: the running server loads a model on one or more cards (0; 0,1: a copy on each; 0+1: two that work as one), beside
    those that are loaded; this waits until it serves. switch: models that are in the way are unloaded first."""
    c = conf.load()
    w = running(c)
    wait = []
    for m, cards in pick(c, list(words)):
        opt = {}
        for k, v in (("context", context), ("slots", slots)):
            if v is not None:
                try:
                    opt[k] = conf.check(k, v)
                except ValueError as e:
                    raise Stop(f"{k}: {e}")
        st, r = call(w, "/neo/load", {"model": m, "cards": cards, "switch": switch, **opt}, timeout=120, key=c["api_key"])
        if st != 200:
            more = " ".join([f"./neo load {m}", *([cards] if cards else []), *([f"--context {context}"] if context else []), *([f"--slots {slots}"] if slots else [])])
            raise Stop(reason(r), [f"To do that:  {more} --switch"] if isinstance(r, dict) and r.get("switch") else r.get("todo") if isinstance(r, dict) else None)
        if r.get("already"):
            ui.say(f"{m} is already loaded on {r['cards']}.")
        else:
            wait.append(m)
            ui.say(f"Loading {m} on {'cards' if len(r['cards']) > 1 else 'card'} {r['cards']}{', which work as one' if '+' in r['cards'] else ''}.")
            if r.get("note"):
                ui.info(r["note"])
    say = ui.Progress("loading", 15.4e9)
    t0 = last = time.time()
    try:
        while wait:
            if not alive(w):
                say.done()
                raise Stop("The server ended. Its last lines:\n" + log_tail(), explain(S.read(conf.LOG)))
            now = {x["key"]: x for x in the_models(c, w)["models"]}
            bad = [m for m in wait if now[m]["state"] in ("failed", "off")]
            if bad:
                say.done()
                raise Stop("; ".join(f"{m} could not be loaded: {now[m].get('error') or 'see ./neo logs'}" for m in bad), explain(" ".join(now[m].get("error") or "" for m in bad)))
            if all(now[m]["state"] == "ready" for m in wait):
                bad = [m for m in wait if now[m].get("error")]
                if bad:  # a copy on one more card that could not be loaded; the others go on
                    say.done()
                    raise Stop("; ".join(now[m]["error"] for m in bad))
                break
            if time.time() - last >= (2 if ui.TTY else 10):
                last = time.time()
                say.line("  loading: " + ", ".join(f"{m} {100 * (now[m].get('progress') or 0):.0f}%" for m in wait if now[m]["state"] != "ready") + f", {last - t0:.0f} s")
            time.sleep(0.7)
    except KeyboardInterrupt:
        say.done()
        ui.say("Stopped waiting; the server goes on loading (./neo status shows it).")
        raise
    if wait:
        say.line(f"  ready after {time.time() - t0:.0f} s")
    say.done()
    for m in wait:
        ui.say(f"{m} answers at {url(w)}/v1 as {now[m]['name']}")
    return True


def unload(word=None, cards=None):
    """./neo unload [MODEL [CARDS]]: a model is taken off its cards, or all of them (CARDS: only the copy there; the others go on). An answer in
    progress is finished first, and the server goes on."""
    c = conf.load()
    w = running(c)
    m = conf.by_name(c, word) if word else None
    if word and not m:
        raise Stop(f"There is no model called {word}.", "The models: " + ", ".join(conf.MODELS))
    on = [x["key"] for x in the_models(c, w)["models"] if x["state"] in ("ready", "loading") and m in (None, x["key"])]
    if not on:
        ui.say(f"{word} is not loaded." if word else "No model is loaded; the cards are free.")
        return True
    for x in on:
        st, r = call(w, "/neo/unload", dict({"model": x}, **({"cards": cards} if cards else {})), timeout=30, key=c["api_key"])
        if st != 200:
            raise Stop(f"{x}: {reason(r)}")
    if cards:
        ui.say(f"Unloading {m} from {cards}; an answer in progress there is finished first.")
        gone = set(cards.split(","))
        while alive(w):
            x = next(x for x in the_models(c, w)["models"] if x["key"] == m)
            if x["state"] not in ("ready", "loading", "unloading") or not gone & set(x["cards"].split(",")):
                break
            if not x.get("leaving") and x["state"] == "ready" and x.get("error"):
                raise Stop(f"{m} stays there: {x['error']}")
            time.sleep(0.5)
        ui.say(f"Unloaded. {m} goes on on {x['cards']}." if x["state"] == "ready" else "Unloaded.")
        return True
    ui.say("Unloading " + ", ".join(on) + "; an answer in progress is finished first.")
    while alive(w) and any(x["key"] in on and x["state"] in ("ready", "loading", "unloading") for x in the_models(c, w)["models"]):
        time.sleep(0.5)
    now = the_models(c, w)
    left = [x["key"] for x in now["models"] if x["state"] == "ready"]
    ui.say("Unloaded. " + (f"Still loaded: {', '.join(left)}." if left else "No model is loaded now; the server goes on."))
    if c["load_on_request"] != "off":
        ui.say("The next request loads it again (after_unload = load)." if c["after_unload"] == "load" else "Requests do not load it until ./neo load (after_unload = wait).")
    return True


def models_list():
    """./neo models: every model that Neo knows, where it is and how it is set."""
    c = conf.load()
    if c is None:
        raise Stop("Project Neo is not set up yet.", "Run ./neo setup")
    ws = workers()
    if ws:
        show_models(c, the_models(c, ws[0]), every=True)
    else:
        for m in conf.MODELS:
            d = conf.view(c, m)
            v = models.variant_of(d)
            here = d["model"] and not models.status(d)["missing"]
            ui.say(f"  {m:<9} " + (f"{int(d['context']) // 1024}K context, {d['slots']} at once" + (f", last on {d['gpus']}" if d["gpus"] else "") if here else
                                   f"not here ({models.total(v) / 1e9:.1f} GB with its n-gram table: ./neo get {m})"))
            ui.say(f"            {v.title}; apps call it {d['alias']}")
        ui.say("The server is not running.")
    ui.say("  ./neo load MODEL CARDS   for example  ./neo load q4 0+1   (options: --context 256K --slots 2)")
    return 0


def forget_all():
    """./neo forget: every conversation that is not in use is deleted, after a question. The server may run (with or without a model) or not."""
    c = conf.load()
    if c is None:
        raise Stop("Project Neo is not set up yet.", "Run ./neo setup")
    ws = workers()
    if ws:
        def ask(dry):
            st, r = call(ws[0], "/neo/forget", {"dry": dry}, timeout=600, key=c["api_key"])
            if st != 200:
                raise Stop(f"The server did not do it ({st}: {reason(r)}).", "See ./neo logs")
            return r
        r = ask(True)
    else:
        n, b = map(sum, zip(*(forget.stored(d, dry=True) for d in forget.folders(c))))
        r = {"memory": 0, "memory_bytes": 0, "stored": n, "stored_bytes": b, "responses": 0, "running": 0}
    parts = [f"{r['stored']} on the drive ({ui.size(r['stored_bytes'])})"] * bool(r["stored"]) + \
        [f"{r['memory']} in memory and on the cards"] * bool(r["memory"]) + [f"{r['responses']} responses kept for apps to continue"] * bool(r["responses"])
    if not parts and not r["stored_bytes"]:
        ui.say("There are no conversations to delete" + (f"; {r['running']} in use stay." if r["running"] else "."))
        return 0
    ui.say("This deletes the stored conversations: " + (", ".join(parts) or f"unfinished files ({ui.size(r['stored_bytes'])})") + ".")
    if r["running"]:
        ui.say(f"{r['running']} that a request is using now stay{'s' if r['running'] == 1 else ''}.")
    ui.say("Your apps keep their own chats; one that goes on is read again from its start. This cannot be undone.")
    if not ui.yes("Delete them?", False, scripted=ui.ASSUME_YES):
        ui.say("Nothing was deleted.")
        return 1
    if ws:
        r = ask(False)
    else:
        if workers():  # started meanwhile: its store has the files open
            raise Stop("The server was started meanwhile.", "Run ./neo forget again")
        r["stored"], r["stored_bytes"] = map(sum, zip(*(forget.stored(d) for d in forget.folders(c))))
    ui.ok(f"deleted: {r['stored']} on the drive ({ui.size(r['stored_bytes'])}), {r['memory']} in memory")
    return 0


def logs(follow=False, n=60):
    if not os.path.exists(conf.LOG):
        ui.say("There is no log yet.")
        return 1
    if follow:
        os.execvp("tail", ["tail", "-n", str(n), "-F", conf.LOG])
    ui.say("\n".join(S.read(conf.LOG).splitlines()[-n:]))
    return 0


def service(on):
    path, other = unit_path(), service_of_another()
    if S.run(["systemctl", "--user", "show-environment"])[0]:
        raise Stop("This system has no systemd user services.", "Start the server with ./neo start instead.")
    if other:
        raise Stop(f"The service belongs to another Project Neo folder ({conf.tilde(os.path.dirname(other))}); it stays as it is.",
                   ["Start this one with ./neo start", "Or turn the other one's service off, in its folder:  ./neo service off"])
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
    """A few requests to the running server, to each model that is loaded. Returns True if all is well."""
    c = conf.load(quiet=True)
    ws = workers()
    if not ws:
        raise Stop("The server is not running.", "Start it first:  ./neo start")
    on, good = [x for x in the_models(c, ws[0])["models"] if x["state"] == "ready"], []
    for x in on:
        if len(on) > 1:
            ui.head(x["key"])
        good.append(test_model(c, ws[0], x["name"]))
    if not good:
        raise Stop("No model is loaded.", "Load one:  ./neo load")
    return all(good)


def test_model(c, w, name):
    good = True

    def chat(text, **kw):
        st, r = call(w, "/v1/chat/completions", dict({"messages": [{"role": "user", "content": text}], "temperature": 0,
                                                      "reasoning_effort": "off", "model": name}, **kw), 300, c["api_key"])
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
    ui.say("All good." if good else "Something is wrong. Look at ./neo logs, and open a GitHub issue with the file ./neo report makes.")
    return good
