"""./neo report: one text file for a bug report: the doctor's check, the settings, the running server and the log. Nothing is sent.

What may not be in it: names, paths, addresses, keys and anything of a conversation. The log is therefore not copied but rebuilt: requests
are counted, quoted text is cut out, and a word that Neo's own source does not contain is left out ("...")."""
import collections
import contextlib
import getpass
import io
import os
import re
import socket
import time

from . import conf, engine, fit, models, proc, system as S, ui

LINES = 120  # of each log
# what the system, C++ and CUDA say when a program ends badly
CRASH = """terminate called after throwing an instance of what segmentation fault core dumped aborted killed bus error illegal instruction double free
corrupted corruption size invalid pointer malloc munmap assertion failed cannot open shared object file no such directory version not found required by
undefined symbol lookup permission denied input output device space left too many files cuda out memory launch timeout hardware exception stack traceback
most recent call last timed connection refused reset broken pipe address already in use"""
SHOWN = {"context", "slots", "index_bits", "balance", "prompt_order", "ngram", "images", "loaded", "load_at_start", "idle_unload", "load_on_request", "after_unload", "conversations_days", "conversations_unused", "conversations_ram",
         "conversations_disk", "responses_mb", "port", "reasoning", "draft_mtp", "draft_lookup", "loop_guard", "loop_escalate", "batch", "stop_grace",
         "ngram_warm", "image_encoder", "image_fetch", "image_max_mb", "image_cache_mb", "image_max_tokens", "image_threads"}


def setting(k, v):
    """A setting's value as the report may show it."""
    if k in SHOWN or k.endswith((".context", ".slots", ".index_bits", ".cards")):
        return v
    if k == "host":
        return "this computer only" if conf.is_local(v) else "open to the network"
    if k == "extra_args":  # the options' names, not what was given to them
        return " ".join(re.findall(r"(?<!\S)--[a-z][a-z-]*", v)) + (" (values left out)" if v else "") or "none"
    return "set" if v else "not set"


class Clean:
    def __init__(self, c, root=conf.ROOT):
        self.words, self.files = set(CRASH.split()), set(models.SIZE)
        self.files.update(os.listdir(os.path.join(root, "engine", "data")))
        for top in ("server", "setup", "engine/src"):
            for base, dirs, names in os.walk(os.path.join(root, top)):
                dirs[:] = [d for d in dirs if d not in ("__pycache__", "tests", "web")]
                for n in names:
                    if n.endswith((".py", ".cpp", ".cu", ".h", ".cuh")):
                        self.files.add(n)
                        self.words.update(w.lower() for w in re.findall(r"[A-Za-z]{2,}", S.read(os.path.join(base, n))))
        own = {c.get("api_key") or ""}
        own.update(c.get(f"{m}.alias") or "" for m in conf.MODELS)
        for f in (getpass.getuser, socket.gethostname):
            with contextlib.suppress(Exception):
                own.add(f())
                own.add(f().split(".")[0])
        self.own = sorted((x for x in own if len(x) > 1), key=len, reverse=True)

    def path(self, m):
        base = m.group(0).rstrip("/").rsplit("/", 1)[-1]
        return base if base in self.files else "<path>"

    def __call__(self, s, limit=240):
        for x in self.own:
            s = re.sub(r"(?<![A-Za-z0-9])" + re.escape(x) + r"(?![A-Za-z0-9])", "<name>", s, flags=re.I)
        s = re.sub(r"\S+@\S+", "<mail>", s)
        s = re.sub(r"\b[a-z][a-z0-9+.-]*://\S+", "<link>", s, flags=re.I)
        s = re.sub(r'''"[^"]*"?|`[^`]*`?|(?<![A-Za-z])'.*'(?![A-Za-z])|(?<![A-Za-z])'[^']*$''', '"..."', s)
        s = re.sub(r"\b(?!127\.0\.0\.1\b|0\.0\.0\.0\b)\d{1,3}(?:\.\d{1,3}){3}\b", "<address>", s)
        s = re.sub(r"(?<![\w.])(?:[0-9a-f]{0,4}:){3,7}[0-9a-f]{0,4}(?![\w:])", "<address>", s, flags=re.I)
        s = re.sub(r"(?<![\w.<])~?/[^\s:,;()]+", self.path, s)
        s = re.sub(r"[^\x20-\x7e]+", "...", s)

        def word(m):
            w = m.group(0)
            return w if len(w) < 2 or w.lower() in self.words or w in self.files else "..."
        s = re.sub(r"<(?:path|name|mail|link|address)>|[\w.-]+\.(?:gguf|py|cpp|cu|h|txt|so)\b|[A-Za-z]+",
                   lambda m: m.group(0) if m.group(0)[0] == "<" else (m.group(0) if m.group(0) in self.files else "<file>") if "." in m.group(0) else word(m), s)
        s = re.sub(r"\.\.\.(?:[\s,]*\.\.\.)+", "...", s)
        return s[:limit] + (" ..." if len(s) > limit else "")


def log(path, clean):
    """(lines to show, requests counted by path and status) of a server log."""
    out, asked, like, frames = [], collections.Counter(), {}, 0
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.rstrip()
                m = re.match(r'\d\d:\d\d:\d\d "([A-Z]+) (\S+)[^"]*" (\d{3})', line)
                if m:
                    p = m.group(2).split("?")[0]
                    known = re.match(r"/(?:v1|neo|web)/[a-z_/.-]*$|/(?:health|stats|metrics|props|tokenize)?$", p)
                    asked[(f"{m.group(1)} {p if known and clean(p.replace('/', ' ')).count('...') == 0 else '(another address)'}", m.group(3))] += 1
                    continue
                f_ = re.match(r'\s+File "([^"]+)", line (\d+), in (\S+)', line)
                if f_:
                    base = os.path.basename(f_.group(1))
                    text, frames = f"  in {base if base in clean.files else 'a Python library'}, line {f_.group(2)}", 1
                elif frames and line[:1] in (" ", "\t"):
                    continue  # the source line under a frame
                elif not line:
                    continue
                else:
                    frames = 0
                    text = clean(re.sub(r"; then token -?\d+ there, -?\d+ here", "", line))  # a token's number is a word of the conversation
                # the first two lines of a kind are shown and the last one, the rest are counted
                kind = re.sub(r"\d+", "#", text)
                n = like[kind] = like.get(kind, 0) + 1
                out.append((kind, n, text))
    except OSError:
        return None, asked
    lines = []
    for kind, n, text in out:
        if n <= 2 or n == like[kind]:
            lines.append(text + (f"   ({n - 3} more like it before this one)" if n > 3 else ""))
    return lines, asked


def xids():
    """The card's own error messages of this boot, if this user may read them."""
    rc, out, _ = S.run(["journalctl", "-k", "-b", "-o", "short-unix", "--no-pager"], timeout=20)
    if rc:
        return None
    return [time.strftime("%m-%d %H:%M ", time.localtime(float(x.split()[0]))) + re.sub(r"pid=[^,]*, name=[^,]*, ?", "", x[x.index("Xid"):])[:160]
            for x in out.splitlines() if "NVRM: Xid" in x and re.match(r"\d+\.\d+ ", x)]


def build(c):
    from .doctor import doctor
    clean, L = Clean(c or {}), []
    say = L.append
    say(f"Project Neo report, version {conf.version()}, {time.strftime('%Y-%m-%d %H:%M')}")
    say("No names, paths, addresses, keys or conversation text: what was cut out shows as ... or <...>. Read it before you share it.")

    say("\n== Computer (./neo doctor)")
    buf, plain = io.StringIO(), ui.paint
    ui.paint = lambda code, s: s
    try:
        with contextlib.redirect_stdout(buf):
            doctor()
    finally:
        ui.paint = plain
    text = buf.getvalue()
    for x in clean.own:
        text = re.sub(r"(?<![A-Za-z0-9])" + re.escape(x) + r"(?![A-Za-z0-9])", "<name>", text, flags=re.I)
    L.extend(x for x in re.sub(r"(?<![\w.])~?/(?!s\b)[^\s:,;()]+/[^\s:,;()]+", "<path>", text).splitlines()[2:] if x.strip())
    x = xids()
    say("Card errors in the kernel log (Xid): " + ("this user may not read them" if x is None else "none" if not x else f"{len(x)}, the last:"))
    L.extend("  " + y for y in (x or [])[-8:])
    if c is None:
        return "\n".join(L) + "\n"

    say("\n== Settings (* = changed)")
    for k in conf.KEYS:
        if c[k] != conf.KEYS[k][0] or k in ("loaded", "context", "slots", "index_bits", "ngram", "batch"):
            say(f"  {'*' if c[k] != conf.KEYS[k][0] else ' '} {k:<17}= {setting(k, c[k])}")
    for k in conf.OF_MODELS:
        if c[k]:
            say(f"  * {k:<17}= {setting(k, c[k])}")
    for d in conf.views(c):
        bits, how = fit.resolve(d)
        say(f"  {d['variant']} on {d['gpus']}: context {int(d['context']) // 1024}K, {d['slots']} at once, index {bits} bits ({how}); n-gram table: {models.table_place(d)[0]}")
    note = fit.memory_note(conf.views(c))
    if note:
        say("  " + note[1])

    say("\n== Server")
    ws = proc.workers()
    e = engine.find()
    say(f"  engine: {e['kind'] if e else 'missing'}" + (f", source {engine.source_id()[:12]}" if e else ""))
    if not ws:
        was = next((w for w in (conf.state("server") or {}).get("workers", [])), None)
        # ./neo stop takes the record away; it is still there when the server ended by itself
        say("  not running" + (f"; it was started {time.strftime('%Y-%m-%d %H:%M', time.localtime(w0))} and ended without ./neo stop"
                               + ("" if was.get("boot") == proc.boot() else " (the computer was restarted since)")
                               if was and (w0 := was.get("time")) else ""))
    else:
        st, h = proc.call(ws[0], "/health")
        say(f"  /health: {st or 'no answer'} " + ", ".join(f"{k} {h[k]}" for k in ("status", "loaded", "busy", "waiting") if isinstance(h, dict) and k in h))
        st, m = proc.call(ws[0], "/neo/models", timeout=20, key=c["api_key"])
        for x in m["models"] if st == 200 else []:
            if x["state"] == "off":
                continue
            say(f"  {x['key']}: {x['state']} on {x['cards'] or '-'}" + (f", {x['error']}" if x["error"] else ""))
            st, s = proc.call(ws[0], "/stats?model=" + x["key"], key=c["api_key"]) if x["state"] == "ready" else (0, None)
            if st == 200:
                say("    " + ", ".join(f"{k} {s[k]}" for k in ("n_ctx", "batch", "index_bits", "steps", "drafted", "accepted", "emitted") if k in s))
                v = s.get("conversations") or {}
                say("    parked: " + ", ".join(f"{k} {v[k]}" for k in v if isinstance(v[k], (int, float)))[:400])

    for name, path in (("Log", conf.LOG), ("Log of the start before", conf.LOG + ".1")):
        lines, asked = log(path, clean)
        say(f"\n== {name}")
        if lines is None:
            say("  there is none")
            continue
        for (what, code), n in asked.most_common(20):
            say(f"  {n} x {what} -> {code}")
        if len(lines) > LINES:  # the start says how the model was loaded, the end what went wrong
            lines = lines[:40] + [f"... {len(lines) - LINES} lines left out ..."] + lines[-(LINES - 40):]
        L.extend("  " + x for x in lines)
    return "\n".join(L) + "\n"


def report():
    c = conf.load(quiet=True)
    ui.say("Collecting the report. Nothing is changed and nothing is sent.")
    text = build(c)
    out = os.path.join(conf.HOME, "neo-report.txt")
    conf.write_atomic(out, text)
    ui.say()
    ui.say(text)
    ui.ok(f"saved as {conf.tilde(out)} ({len(text.splitlines())} lines)")
    ui.say("Read it through, then add it to a GitHub issue. A sentence on what you did and what you expected helps most.")
    return 0
