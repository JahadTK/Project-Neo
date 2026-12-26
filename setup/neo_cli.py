#!/usr/bin/env python3
"""The ./neo command. Standard library only, Python 3.9 or newer."""
import argparse
import glob
import json
import os
import secrets
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from neolib import bench, conf, engine, fit, hardware, models, proc, report, system as S, ui, update  # noqa: E402
from neolib.doctor import doctor  # noqa: E402
from neolib.ui import Stop  # noqa: E402

HELP = """Project Neo: Qwen4-35B-A3B on Tesla P100s.

  ./neo setup              set up, or change the setup later; safe to run again at any time
  ./neo start              start the server in the background (--foreground to stay)
  ./neo stop               stop it
  ./neo restart            stop and start
  ./neo status             is it running, where, and what is free on the card; the web page is at the same address
  ./neo models             the models: which are here, which are loaded, their names for apps
  ./neo load MODEL [CARDS]   load a model beside the others: on one card (0), on two that work as one (0+1), or a copy on each (0,1);
                           options: --context 256K --slots 2 --switch (unload what is in the way). Without a model: what was loaded last
  ./neo unload [MODEL [CARDS]]  take a model off its cards (CARDS: only the copy there), or all of them; the server goes on
  ./neo get MODEL          download a model (or find it on this computer): ista, swift, iq2s, q4
  ./neo forget             delete the stored conversations (asks first; those in use stay)
  ./neo test               a quick test of the running server
  ./neo bench              a speed test of about four minutes, the same for everybody, with a table to share
  ./neo chat               a small chat in the terminal
  ./neo logs [-f]          the server's log
  ./neo doctor             check this computer (changes nothing)
  ./neo report             one text file for a bug report: the check, settings and log, without names, paths or conversations
  ./neo config             show the settings;  ./neo config context 256K  changes one
  ./neo config q4.context 256K   changes it for one model: MODEL.context, .slots, .index_bits, .alias (its name for apps)
  ./neo config images on       image input (PNG, JPEG, WebP); downloads the 0.9 GB image projector
  ./neo update             get the newest version;  --rollback goes back to the one before
  ./neo service on|off     start automatically with the computer (off by default)
  sudo ./neo hardware enable   the web page's Hardware tab: power limits, clocks, fans (disable, status)
  ./neo uninstall          remove what setup made

./neo setup --help lists its options for scripts."""


def pick_cards(a, c):
    """Which cards the server uses: one, or several that share one port (docs/UNITY-PLAN.md)."""
    cards, _ = S.smi()
    p = [x for x in cards if x["p100"]]
    if not p:
        doctor()
        raise Stop("Project Neo cannot run here yet.", "Fix the problems marked FAIL above, then run ./neo setup again.")
    drv = int(p[0]["driver"].split(".")[0])
    if drv < S.DRIVER_MIN:
        raise Stop(f"NVIDIA driver {p[0]['driver']} is too old; {S.DRIVER_MIN} or newer is needed.", S.driver_hint())
    ids = [x["index"] for x in p]
    ui.head("Cards")
    mine = proc.ours()
    for x in p:
        use = [f"{name}, {mib} MiB" for pid, name, mib in S.users(x) if pid not in mine]
        ui.info(f"card {x['index']}: {x['name']}{' (12 GB)' if x['small'] else ''}, PCIe x{x['width']}, " + (f"in use ({'; '.join(use)})" if use else "free"))

    def chk(v):
        v = conf.check("gpus", v)
        for g in conf.gpus({"gpus": v}):
            if g not in ids:
                raise ValueError(f"card {g} is not a Tesla P100; the ones here: " + ", ".join(map(str, ids)))
        return v

    if a.multi_gpu is not None:
        want = chk(a.multi_gpu)
    elif a.gpu is not None:
        want = chk(a.gpu)
    elif len(ids) == 1:
        want = str(ids[0])
        ui.say(f"  Using card {want}.")
    else:
        last = conf.view(c)["gpus"] if c["set"] else ""
        d = last if last and set(conf.gpus({"gpus": last})) <= set(ids) else str(max(p, key=lambda x: x["free"])["index"])
        ui.say("  One card is enough for most of the models. 0+1: cards 0 and 1 work as one; 0,1: a copy on each. More models, and other cards for")
        ui.say("  them, can be loaded at any time: on the web page, or with ./neo load.")
        want = ui.ask("Which cards for the first model?", d, chk)
    if S.small_cards() & set(conf.gpus({"gpus": want})):
        ui.say("  " + fit.SMALL_SAYS)
    return want


def pick_table(a, c):
    """Which n-gram table: --ngram-table, the configured one, or, where memory holds only the small one, a question."""
    if a.ngram_table is not None:
        return arg("ngram_table", a.ngram_table)
    free = max(0, S.ram()[1] - 0)
    if c["ngram_table"] == "small" or conf.there(c) or free >= models.TABLE + models.SPARE or free < models.table_bytes({"ngram_table": "small"}) + models.SPARE:
        return c["ngram_table"]
    ui.head("N-gram table")
    ui.say(f"  The full table (41 GB) does not fit in this computer's memory ({models.mem(free)} free) and would be read from the drive. The small")
    ui.say("  one (21.8 GB, the same table rounded to 8 bits) does fit. ./neo config ngram_table full|small changes it later.")
    return "small" if ui.yes("Use the small table?", False) else "full"


def setup(a):
    c = conf.load()
    c = dict(c or {k: v[0] for k, v in {**conf.KEYS, **conf.OF_MODELS}.items()}, set=c is not None)
    open_by_choice = c["set"] and conf.open_without_key(c)  # set up before as open to the network with no key: kept so
    ui.say(f"Project Neo {conf.version()} setup. Press Enter to take the suggestion in [brackets].")
    if conf.state("update"):
        ui.say("(An update was interrupted earlier; nothing had been replaced. ./neo update starts it again.)")
    if os.geteuid() == 0 and not os.environ.get("NEO_ROOT_OK"):
        ui.warn("You are running this as root. It is not needed; a normal user is better.")
    cards = pick_cards(a, c)

    models.NO_DOWNLOAD = a.no_download
    v = models.VARIANTS[a.variant] if a.variant else models.ask_variant(c)
    c["ngram_table"] = pick_table(a, c)
    v = v.with_table(models.TABLES[c["ngram_table"]])
    plan = models.choose(conf.view(c, v.key), a.models, a.ngram, a.find, v)
    if v.pair and "+" not in cards:
        two = [g for g in dict.fromkeys(conf.gpus({"gpus": cards}) + [x["index"] for x in S.smi()[0] if x["p100"]]) if g not in S.small_cards()][:2]
        if len(two) == 2 and ui.yes(f"{models.cap(v.label)} is larger than one card. Use cards {two[0]} and {two[1]} as one? (on one card it is less than half as fast)", True):
            cards = f"{two[0]}+{two[1]}"

    ui.head("Settings")
    if a.context is not None:
        c["context"] = arg("context", a.context)
    else:
        c["context"] = ui.ask("Context, the longest conversation it can hold: 64K, 128K, 256K, 512K, 768K or 1M (a full 768K takes 10 GB of memory, a full 1M 16 GB)",
                              f"{int(c['context']) // 1024}K", lambda v: conf.check("context", v))
    if a.slots is not None:  # not asked: ./neo config slots, or the web page
        c["slots"] = arg("slots", a.slots)
    running = proc.workers()

    def port_ok(v):
        v = conf.check("port", v)
        if not any(str(w["port"]) == v for w in running) and not S.port_free("127.0.0.1", v)[0]:
            who = S.port_holder(v)
            raise ValueError(f"port {v} is in use" + (f" by {who[0]} ({who[1]})" if who else "") + "; choose another")
        return v
    if a.port is not None:
        c["port"] = arg("port", a.port)
    else:
        d = int(c["port"])
        if not c["set"]:
            while not S.port_free("127.0.0.1", d)[0] and d < 8194:
                d += 1
        c["port"] = ui.ask("Port", d, port_ok)
    if a.network or a.local:
        c["host"] = "0.0.0.0" if a.network else "127.0.0.1"
    else:
        net = ui.yes("Should other computers on your network be able to use it? (an API key is advised)", not conf.is_local(c["host"]))
        c["host"] = ("0.0.0.0" if conf.is_local(c["host"]) else c["host"]) if net else "127.0.0.1"
    if a.api_key is not None:
        c["api_key"] = arg("api_key", a.api_key)
    elif not conf.is_local(c["host"]) and not c["api_key"] and not open_by_choice:
        c["api_key"] = ui.ask("API key (Enter takes this random one; - for none, so anyone on the network can use it)",
                              "neo-" + secrets.token_urlsafe(24), lambda v: "" if v.strip() == "-" else conf.check("api_key", v) or no_key())
    if a.ngram_in is not None:
        c["ngram"] = arg("ngram", a.ngram_in)
    if a.images is not None:
        c["images"] = arg("images", a.images)
    else:
        c["images"] = "on" if ui.yes("Image input (PNG, JPEG and WebP in chat messages)? It needs the image projector, a 0.9 GB download; "
                                     "text answers are the same either way.", c["images"] == "on") else "off"
    was = c.pop("set")
    f = {**plan["have"], **plan["get"]}
    d = dict(conf.view(c, v.key, cards), model=f[v.model], ngram_file=f[v.table], context=c["context"], slots=c["slots"])
    if os.path.dirname(d["ngram_file"]) in (os.path.dirname(d["model"]), os.path.join(os.path.dirname(d["model"]), "ngram")):
        d["ngram_file"] = ""
    if c["images"] == "on":  # the projector: found, or downloaded beside the model with the rest
        got = next((p for p in models.projector_places(d, models.look(d) if a.models is None else []) if models.good(p, models.PROJECTOR)), None)
        if got:
            plan["have"][models.PROJECTOR] = got
        elif models.NO_DOWNLOAD:
            raise Stop(f"Image input is on, but {models.PROJECTOR} is not here (--no-download was given).",
                       ["Leave --no-download out to download it (0.9 GB), or --images off"])
        else:
            got = plan["get"][models.PROJECTOR] = os.path.join(os.path.dirname(d["model"]), models.PROJECTOR)
        d["projector_file"] = got  # one for all models
    c = conf.put(c, d)
    if a.context is not None:  # said for this model
        c[f"{v.key}.context"] = ""
    others = [(m, g) for m, g in conf.loaded(c) if m != v.key and not set(conf.gpus({"gpus": g})) & set(conf.gpus({"gpus": cards}))]
    c = conf.with_loaded(c, [(v.key, cards), *others])
    conf.validate(c)
    conf.save(c)
    d = conf.view(c, v.key)
    ui.head("Summary")
    ui.say(f"  card{'s' if len(cards) > 1 else ''} {cards}{' as one' if '+' in cards else ''}, context {int(c['context']) // 1024}K, port {c['port']}, "
           + ("this computer only" if conf.is_local(c["host"]) else "open to the network, with an API key" if c["api_key"]
              else "open to the network, without an API key: anyone on it can use the server"))
    ui.say(f"  models: {models.where(d)} ({models.variant_of(d).title})")
    ui.say(f"  {models.table_line(d)}")
    ui.say("  image input " + ("on (the image projector " + ("to download, 0.9 GB)" if models.PROJECTOR in plan["get"] else "is there)")
                              if c["images"] == "on" else "off (./neo config images on adds it later)"))
    if c["ngram"] == "auto":
        ui.say("  (that is decided at each start; ./neo config ngram ram or drive fixes it)")
    ui.ok(f"saved in neo.conf{' (updated)' if was else ''}; if setup is interrupted, run it again and it continues")

    prepare(a.build)

    ui.head("Model files")
    models.carry_out(plan, check=not a.skip_verify, v=v)
    ui.ok(("the files are" if models.PROJECTOR in {**plan["have"], **plan["get"]} else "both files are") + " complete"
          + ("" if a.skip_verify else " and their SHA-256 is right"))

    if a.service:
        proc.service(True)
    ui.head("Done")
    if running:
        if ui.yes("The server is running with the old settings. Restart it now?", True, scripted=a.start):
            proc.stop()
            proc.start()
        return 0
    if ui.yes("Start the server now?", True, scripted=a.start):
        proc.start()
        ui.say()
        proc.quick_test()
    usage(c)
    return 0


def usage(c):
    u = proc.url({"host": c["host"], "port": c["port"]})
    ui.say()
    ui.say("How to use it:")
    ui.say("  ./neo chat                      talk to it here")
    ui.say(f"  {u + '/v1':<30}  the address for programs and agents (OpenAI-compatible)")
    if c["api_key"]:
        ui.say("                                  with the API key from neo.conf")
    ui.say("  ./neo start, stop, status, update, help")


def no_key():
    raise ValueError("a key is needed for network access")


def arg(k, v):
    try:
        return conf.check(k, v)
    except ValueError as e:
        raise Stop(f"--{k.replace('_', '-')} {v}: {e}")


def prepare(build=False):
    """The Python packages and the engine that belong to this code."""
    ui.head("Engine")
    engine.packages()
    ui.ok("Python packages")
    e = engine.find()
    if e and not (build and e["kind"].startswith("ready-made")):
        ui.ok(f"engine: {e['kind']}")
        return
    old = engine.earlier_build()
    if old and old[1] == "current" and not build:
        e = engine.install(old[0], "your own build from engine/build")
        ui.ok(f"engine: {e['kind']}")
        return
    if old and old[1] == "old":
        ui.info("The library in engine/build belongs to an older version, so it is not used (and not touched).")
    if not build:
        why = engine.ready_made()
        if not why:
            ui.ok(f"engine: {engine.find()['kind']}")
            return
        ui.warn(f"No ready-made engine: {why}.")
    ui.say("  Building it here downloads a compiler, CMake and CUDA 12.6 (about 250 MB) into .neo/toolchain. Nothing is")
    ui.say("  installed into the system, and the driver is not touched. They fall under the licences of NVIDIA (CUDA EULA) and GNU.")
    if not ui.yes("Build the engine on this computer?", True, scripted=build):
        raise Stop("There is no engine for this version yet.", "Run ./neo setup --build to build it.")
    ui.ok(f"engine: {engine.build()['kind']}")


HOW = {"variant": "Models are not a setting any more: each is loaded on its own, beside the others.", "gpus": "Cards are chosen when a model is loaded.",
       "alias": "Each model has its own name for apps.", "model": "Each model has its own file.", "ngram_file": "Each model names its own n-gram table."}


def moved(name, value):
    """What to do instead of a setting that was the one model's before 1.0."""
    value = value or "..."
    todo = {"variant": [f"./neo load {value if value in conf.MODELS else 'swift'}", "See them all:  ./neo models"],
            "gpus": [f"./neo load {conf.main(conf.load(quiet=True))} {value if value[:1].isdigit() else '0'}"]}
    return Stop(HOW[name], todo.get(name, [f"./neo config {m}.{name} {value}" for m in conf.there(conf.load(quiet=True))[:2]]))


def get(a):
    """./neo get MODEL: a model's files are found on this computer or downloaded, checked, and set up; ./neo load then loads it."""
    c = conf.load()
    if c is None:
        raise Stop("Project Neo is not set up yet.", "Run ./neo setup")
    m = conf.by_name(c, a.model)
    if m is None:
        raise Stop(f"There is no model called {a.model}.", "The models: " + ", ".join(conf.MODELS))
    v = models.VARIANTS[m]
    base = conf.view(c)
    d = os.path.dirname(base["model"]) if base["model"] else ""
    have = {models.variant_of(conf.view(c, x)).table for x in conf.there(c)}
    need = [n for n in models.variant_of(conf.view(c, m)).files() if n not in have]
    pid = os.getpid()
    conf.save_state("getting", {"model": m, "pid": pid, "started": proc.started_at(pid), "boot": proc.boot(), "size": sum(models.SIZE[n] for n in need),
                                "paths": [os.path.join(d, os.path.basename(n)) for n in need]})
    try:
        new = models.fetch(c, m)
        c = conf.load()  # it can have taken an hour: only this model's files change
        for k in ("model", "ngram_file"):
            c[f"{m}.{k}"] = new[f"{m}.{k}"]
        c["projector_file"] = c["projector_file"] or new["projector_file"]
        conf.save(c)
    finally:
        conf.drop_state("getting")
    ui.ok(f"{m}: {v.title}, {conf.tilde(c[f'{m}.model'])}")
    ui.say(f"  Load it:  ./neo load {m}" + (" 0+1" if v.pair else ""))
    return 0


def config(a):
    c = conf.load()
    if c is None:
        raise Stop("Project Neo is not set up yet.", "Run ./neo setup")
    if not a.name:
        for k in conf.KEYS:
            v = c[k]
            if k == "api_key" and v:
                v = v[:4] + "... (in neo.conf)"
            ui.say(f"  {k:<20}= {conf.tilde(v)}")
        for k in conf.OF_MODELS:
            if c[k]:
                ui.say(f"  {k:<20}= {conf.tilde(c[k])}")
        ui.say("\nChange one:  ./neo config NAME VALUE     for one model:  ./neo config q4.context 256K     The file: neo.conf")
        return 0
    k = conf.RENAMED.get(a.name, a.name)
    if k in HOW:
        raise moved(k, a.value)
    m, _, sub = k.partition(".")
    if sub and k not in conf.OF_MODELS and conf.by_name(c, m):  # by its name for apps
        k = f"{conf.by_name(c, m)}.{sub}"
    if k not in conf.KEYS and k not in conf.OF_MODELS:
        raise Stop(f"There is no setting called '{a.name}'.", ["The settings: " + ", ".join(conf.KEYS), "For one model: MODEL." + ", MODEL.".join(conf.OWN) + " (the models: " + ", ".join(conf.MODELS) + ")"])
    if a.value is None:
        ui.say(c[k])
        return 0
    if k == "api_key" and a.value == "-":  # from the standard input, so that it is on no command line (the web page does this)
        a.value = sys.stdin.readline().strip()
    m, _, sub = k.partition(".")
    if k == "ngram_table":  # the other table for every model that shares it: found, or downloaded beside the model
        try:
            key = conf.check(k, a.value)
        except ValueError as e:
            raise Stop(f"{k}: {e}")
        for x in conf.there(c):
            if not models.VARIANTS[x].own:
                c = conf.put(c, models.switch_table(conf.view(dict(c, ngram_table=conf.load(quiet=True)["ngram_table"]), x), key))
        c["ngram_table"] = key
        conf.validate(c)
        conf.save(c)
        ui.ok(f"ngram_table = {key}")
        ui.say("  Conversations stored on the drive are read again with the other table.")
    elif k == "images":  # on: the projector found, or downloaded beside the model, and checked; off: it is just not loaded
        try:
            yes = conf.check(k, a.value) == "on"
        except ValueError as e:
            raise Stop(f"{k}: {e}")
        if yes:
            d = models.images_on(conf.view(c))
            c["projector_file"] = models.projector(d) or d["projector_file"]
        c["images"] = "on" if yes else "off"
        conf.validate(c)
        conf.save(c)
        ui.ok(f"images = {c['images']}" + (f": {conf.tilde(c['projector_file'])}" if yes else " (nothing of the image encoder is loaded)"))
    else:
        if k == "projector_file" and a.value:
            p = models.clean(a.value)
            p = p if os.path.isfile(p) else os.path.join(p, models.PROJECTOR)
            if not models.good(p, models.PROJECTOR):
                raise Stop(f"{conf.tilde(p)} is not the image projector this version uses ({models.PROJECTOR}, {ui.size(models.PROJECTOR_SIZE)}).")
            a.value = p
        if sub in ("model", "ngram_file") and a.value:  # a folder or a file; nothing is moved
            d = conf.view(c, m)
            n = models.variant_of(d).model if sub == "model" else models.variant_of(d).table
            p = models.clean(a.value)
            got = p if models.good(p, n) else models.from_folder(p)["files"].get(n)
            if not got:
                raise Stop(f"{models.cap(models.NAME[n])} is not in {p}.", f"To find or download it:  ./neo get {m}")
            if sub == "model" and not d["ngram_file"]:  # the table stays where it is, unless the new folder has one too
                t = models.variant_of(d).table
                old = models.files(d).get(t)
                if models.status(dict(d, model=got))["missing"] and old and models.good(old, t):
                    c[f"{m}.ngram_file"] = old
            a.value = got
        try:
            c[k] = conf.check(k, a.value)
        except ValueError as e:
            raise Stop(f"{k}: {e}")
        conf.validate(c)
        if sub in ("context", "slots", "index_bits") and c[f"{m}.cards"]:
            conf.validate_model(conf.view(c, m))
        conf.save(c)
        ui.ok(f"{k} = {(conf.tilde(c[k]) or '(as for all)') if k != 'api_key' else '(saved)'}")
        note = fit.memory_note(conf.views(c), max(0, S.ram()[1] - fit.START_RAM + fit.own(proc.ours())[1])) if (sub or k) in ("slots", "context", "index_bits", "ngram") else None
        if note:
            (ui.warn if note[0] == "short" else ui.info)(note[1])
    if proc.workers():
        if sub in ("context", "slots", "index_bits"):
            ui.say(f"It takes effect when {m} is loaded the next time:  ./neo load {m} --switch")
        elif sub != "cards":
            ui.say("It takes effect with:  ./neo restart" + (" (on the web page it changes at once)" if k in ("idle_unload", "load_on_request", "after_unload", "conversations_days", "conversations_unused") else ""))
    return 0


def uninstall():
    c = conf.load(quiet=True) or {}
    mine = [p for p in conf.state("downloaded", []) if os.path.exists(p)]
    parts = [p + ".part" for p in ([p for m in conf.there(c) for p in models.files(conf.view(c, m)).values()] if c else ()) if os.path.exists(p + ".part")]
    ui.say("This stops the server and deletes:")
    for p, what in ((conf.STATE, "engine, Python packages, build tools, log"), (conf.CONF, "the settings")):
        if os.path.exists(p):
            ui.say(f"  {conf.tilde(p)}   ({what})")
    if not ui.yes("Go on?", False, scripted=ui.ASSUME_YES):
        return 0
    if proc.service_enabled():
        proc.service(False)
    proc.stop(quiet=True)
    if mine or parts:
        ui.say("The models that setup downloaded:")
        for p in mine + parts:
            ui.say(f"  {conf.tilde(p)}   ({ui.size(os.path.getsize(p))})")
        if ui.yes("Delete them too? You would have to download them again.", False, scripted=False):
            for p in mine + parts:
                s2 = os.path.join(os.path.dirname(p), models.split2_for(p))
                os.remove(p)
                if os.path.islink(s2) and not os.path.exists(s2):
                    os.remove(s2)
        else:
            ui.say("  Kept.")
    elif c and conf.there(c):
        ui.say("The models were there before setup and stay: " + "; ".join(models.where(conf.view(c, m)) for m in conf.there(c)))
    shutil.rmtree(conf.STATE, ignore_errors=True)
    if os.path.exists(conf.CONF):
        os.remove(conf.CONF)
    ui.say(f"Removed. What is left is this folder with the code: {conf.tilde(conf.HOME)}")
    return 0


def chat():
    """A small terminal chat."""
    import http.client
    c, ws = conf.load(), proc.workers()
    if not ws:
        raise Stop("The server is not running.", "Start it:  ./neo start")
    ui.say("Type a message; an empty line ends the chat. Reasoning is shown dimmed.")
    msgs = []
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            q = ""
        if not q:
            return 0
        msgs.append({"role": "user", "content": q})
        h = {"Content-Type": "application/json", **({"Authorization": "Bearer " + c["api_key"]} if c["api_key"] else {})}
        con = http.client.HTTPConnection(proc.url(ws[0])[7:], timeout=600)
        got = {"reasoning_content": "", "content": ""}
        try:
            con.request("POST", "/v1/chat/completions", json.dumps({"messages": msgs, "stream": True}), h)
            r = con.getresponse()
            for line in r:
                if r.status != 200:
                    raise Stop(f"The server answered {r.status}: {line.decode()}")
                if not line.startswith(b"data: {"):
                    continue
                d = json.loads(line[6:])
                if d.get("error"):
                    raise Stop(d["error"]["message"])
                for k, v in (d["choices"][0]["delta"] if d.get("choices") else {}).items():
                    if k in got and v:
                        if k == "content" and not got[k] and got["reasoning_content"]:
                            print("\n")
                        got[k] += v
                        print(ui.paint("2", v) if k == "reasoning_content" else v, end="", flush=True)
        except KeyboardInterrupt:
            print("  (stopped)", end="")
        except (OSError, http.client.HTTPException) as e:
            raise Stop(f"The connection to the server broke: {e}", "See ./neo status and ./neo logs")
        finally:
            con.close()
        print()
        msgs.append({"role": "assistant", **got})


def prepare_update():
    if conf.load(quiet=True) is not None:
        conf.validate(conf.load())
        prepare()
    return 0


def paths():
    """For server/run.sh: the model, the Python and the engine library of this installation, one per line."""
    c, e = conf.load(quiet=True), engine.find()
    d = conf.view(c) if c else None
    print(models.engine_path(d) if d and d["model"] and not models.status(d)["missing"] else "", engine.python() if engine.venv_ok() else "", e["path"] if e else "",
          {"ram": "ram", "drive": "ssd"}[models.table_place(d)[0]] if d else "", sep="\n")


def try_version():
    """Used by update: start this version's server, test it, stop it. Why it could not even start goes to update (state "try")."""
    conf.drop_state("try")
    try:
        try:
            proc.start(service=False, load=True)  # with load_at_start = off too: the test needs the model
        except Stop as e:
            conf.save_state("try", {"why": "\n".join([str(e), *e.todo[:1]])})
            raise
        return 0 if proc.quick_test() else 1
    finally:
        proc.stop()


def restart(a):
    """Stops the server and starts it again, but first checks that the settings can start (files, engine, images), so a
    setting that cannot start never leaves nothing running. --check: only the check."""
    proc.need(conf.load())
    if a.check:
        ui.say("The settings can start.")
        return 0
    proc.stop()
    proc.start(a.foreground)
    return 0


def main():
    ap = argparse.ArgumentParser(prog="./neo", add_help=False)
    sub = ap.add_subparsers(dest="cmd")
    p = {n: sub.add_parser(n, prog=f"./neo {n}") for n in ("setup", "start", "stop", "restart", "status", "load", "unload", "models", "get", "test", "chat", "logs", "doctor", "report", "bench", "forget",
                                                         "config", "update", "service", "hardware", "uninstall", "help", "_prepare", "_try", "_paths")}
    s = p["setup"]
    s.add_argument("--variant", metavar="ista|swift|iq2s|q4", choices=list(models.VARIANTS),
                   help="the first model: ista (the original, the default), swift (UkisAI's fine-tune, trained to think for fewer tokens), iq2s (smaller) or q4 (larger, for two cards)")
    s.add_argument("--models", "--models-dir", metavar="DIR", help="where the models are, or where to download them")
    s.add_argument("--ngram", metavar="FILE_OR_DIR", help="the n-gram table (41 GB), if it is or should go somewhere else")
    s.add_argument("--ngram-in", metavar="auto|ram|drive", help="keep the n-gram table in memory, or read it from the drive (default auto: "
                   "in memory if it fits)")
    s.add_argument("--ngram-table", metavar="full|small", help="the full n-gram table (41 GB, the default) or the small one (21.8 GB, rounded to 8 bits)")
    s.add_argument("--images", metavar="on|off", help="image input: on downloads the 0.9 GB image projector (default off; asked)")
    s.add_argument("--find", action="store_true", help="search all mounted drives for the model files first (can take minutes)")
    s.add_argument("--gpu", metavar="N", help="which card (nvidia-smi's number)")
    s.add_argument("--multi-gpu", metavar="N,N", help="several cards on one port, as many as the computer has, for example 0,1,2; 0+1: two that work as one")
    s.add_argument("--context", metavar="64K..1M")
    s.add_argument("--slots", metavar="1-4", help="conversations at once on each card (default 1: the others wait)")
    s.add_argument("--port", metavar="PORT")
    g = s.add_mutually_exclusive_group()
    g.add_argument("--local", action="store_true", help="only this computer can use the server")
    g.add_argument("--network", action="store_true", help="the whole network can, with an API key")
    s.add_argument("--api-key", metavar="KEY")
    s.add_argument("--build", action="store_true", help="build the engine from source instead of downloading it")
    s.add_argument("--no-download", action="store_true", help="stop with a message if a model file is missing")
    s.add_argument("--skip-verify", action="store_true", help="do not check the SHA-256 of model files that are already here")
    s.add_argument("--service", action="store_true", help="also start the server automatically (systemd user service)")
    s.add_argument("--start", action="store_true", help="with --yes: start the server at the end")
    p["bench"].add_argument("model", nargs="?", help="which model, if several are loaded")
    p["bench"].add_argument("-y", "--yes", action="store_true", help="measure even if the server or a card is busy")
    for n in ("setup", "update", "uninstall", "forget"):
        p[n].add_argument("-y", "--yes", action="store_true", help="ask nothing; take the options given and the suggestions")
    for n in ("start", "restart"):
        p[n].add_argument("--foreground", action="store_true", help="stay in the foreground")
    p["restart"].add_argument("--check", action="store_true", help="only check that the settings can start, and stop nothing")
    p["load"].add_argument("what", nargs="*", metavar="[MODEL] [CARDS]", help="which model (ista, swift, iq2s, q4, or its name for apps), and on which cards: 0; 0+1, two "
                           "that work as one; 0,1, a copy on each. Without cards: those it had last, or free ones. Without a model: what was loaded last")
    p["load"].add_argument("--context", metavar="64K..1M", help="its context from now on")
    p["load"].add_argument("--slots", metavar="1-4", help="its conversations at once on each card from now on")
    p["load"].add_argument("--switch", action="store_true", help="unload what is in the way first")
    p["unload"].add_argument("model", nargs="?", help="which model (default: every one)")
    p["unload"].add_argument("cards", nargs="?", help="only its copy on this card (2), or on these two (0+1); the others go on")
    p["get"].add_argument("model", help="ista, swift, iq2s or q4")
    p["logs"].add_argument("-f", dest="follow", action="store_true", help="follow the log")
    p["logs"].add_argument("-n", type=int, default=60, help="lines (default 60)")
    p["config"].add_argument("name", nargs="?")
    p["config"].add_argument("value", nargs="?")
    p["update"].add_argument("--page", action="store_true", help=argparse.SUPPRESS)  # started by the web page's button
    p["update"].add_argument("--rollback", action="store_true", help="go back to the version before the last update")
    p["service"].add_argument("what", choices=["on", "off"])
    p["hardware"].add_argument("what", choices=["enable", "disable", "status"])
    p["hardware"].add_argument("--dry-run", action="store_true", help="the helper reads everything and changes nothing (to try the page)")
    if len(sys.argv) < 2 or sys.argv[1] in ("help", "-h", "--help"):
        ui.say(HELP)
        return 0
    if sys.argv[1] == "--version":
        ui.say(conf.version())
        return 0
    if sys.argv[1] not in p:
        ui.say(f"There is no command '{sys.argv[1]}'.\n\n{HELP}")
        return 2
    a = ap.parse_args()
    ui.ASSUME_YES = getattr(a, "yes", False) or os.environ.get("NEO_YES") == "1"  # NEO_YES: the web page's changes
    f = {"setup": lambda: setup(a), "start": lambda: proc.start(a.foreground) and 0, "stop": lambda: proc.stop() and 0,
         "restart": lambda: restart(a), "status": proc.status,
         "load": lambda: proc.load(a.what, a.switch, a.context, a.slots) and 0, "models": proc.models_list, "get": lambda: get(a), "unload": lambda: proc.unload(a.model, a.cards) and 0,
         "test": lambda: 0 if proc.quick_test() else 1, "chat": chat, "logs": lambda: proc.logs(a.follow, a.n), "doctor": doctor, "report": report.report,
         "bench": lambda: bench.bench(a.model), "forget": proc.forget_all,
         "config": lambda: config(a), "update": (lambda: update.from_page(a.rollback)) if getattr(a, "page", False) else update.rollback if getattr(a, "rollback", False) else update.update,
         "service": lambda: proc.service(a.what == "on"),
         "hardware": lambda: {"enable": lambda: hardware.enable(a.dry_run), "disable": hardware.disable, "status": hardware.status}[a.what](), "uninstall": uninstall, "_prepare": prepare_update, "_try": try_version, "_paths": paths}
    return int(f[a.cmd]() or 0)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Stop as e:
        ui.say()
        ui.say(ui.paint("31", "Stopped: ") + str(e))
        for t in e.todo:
            ui.say("  " + t)
        sys.exit(1)
    except KeyboardInterrupt:
        ui.say("\nInterrupted. Run the same command again to continue.")
        sys.exit(130)
    except BrokenPipeError:  # for example ./neo logs | head
        os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
        sys.exit(1)
