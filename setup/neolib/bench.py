"""./neo bench: a short speed test of the running server that is the same for everybody, with a small table to share.

Fixed on purpose, so that two results can be compared: the texts, greedy answers without reasoning, and answers that are not allowed to end
early. How fast the model writes depends on what it writes (drafts are accepted more often in code), so conversations at once are compared
with the same task alone, never with another one."""
import http.client
import json
import os
import statistics
import threading
import time
import urllib.parse

from . import conf, models, proc, system as S, ui
from .ui import Stop

VERSION = 1  # of the test: raise it when anything below changes, results of two versions cannot be compared
TASKS = [("code", "Write a Python module with a small LRU cache class, a decorator that uses it, and unit tests for both."),
         ("explanation", "Explain how a suspension bridge carries its load, from the deck to the ground, for a curious teenager."),
         ("story", "Write a short story about a lighthouse keeper who finds a letter in a bottle every morning.")]
TOKENS, ROUNDS, READS = 400, 2, (4000, 16000, 48000)
TEXT = os.path.join(conf.ROOT, "bench", "texts", "ctx-text.txt")


class Ask(threading.Thread):
    model = ""

    def __init__(self, w, key, prompt, tokens):
        super().__init__(daemon=True)
        self.u, self.key = urllib.parse.urlparse(proc.url(w)), key
        self.body = {"model": self.model, "messages": [{"role": "user", "content": prompt}], "max_tokens": tokens, "temperature": 0, "seed": 1, "stream": True,
                     "ignore_eos": True, "reasoning_effort": "off", "loop_guard": "off"}
        self.first = self.end = self.timings = self.error = None

    def run(self):
        try:
            c = http.client.HTTPConnection(self.u.hostname, self.u.port, timeout=1800)
            h = {"Content-Type": "application/json"}
            if self.key:
                h["Authorization"] = "Bearer " + self.key
            c.request("POST", "/v1/chat/completions", json.dumps(self.body), h)
            r = c.getresponse()
            if r.status != 200:
                raise RuntimeError(f"HTTP {r.status}: {r.read().decode('utf-8', 'replace')[:200]}")
            for line in r:
                if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                    continue
                d = json.loads(line[6:])
                if "error" in d:
                    raise RuntimeError(str(d["error"])[:200])
                self.timings = d.get("timings") or self.timings
                delta = d["choices"][0]["delta"] if d.get("choices") else {}
                if self.first is None and delta.get("content"):
                    self.first = time.time()
            self.end = time.time()
            if not self.timings or self.first is None:
                raise RuntimeError("the answer broke off")
        except Exception as e:  # noqa: BLE001
            self.error = str(e) or type(e).__name__


def ask(w, key, prompts, tokens):
    rs = [Ask(w, key, p, tokens) for p in prompts]
    for r in rs:
        r.start()
    for r in rs:
        r.join()
    bad = next((r.error for r in rs if r.error), None)
    if bad:
        raise Stop(f"A request of the test failed: {bad}", "Look at ./neo logs, or make a report with ./neo report")
    return rs


def together(rs):
    """Tokens a second of all of them, from the first token of any to the end of the last."""
    return sum(r.timings["predicted_n"] for r in rs) / (max(r.end for r in rs) - min(r.first for r in rs))


def groups(cards, slots):
    """How many conversations at once to measure: on one card 2 up to its slots; on several one a card, then every slot."""
    return list(range(2, slots + 1)) if cards == 1 else sorted({cards, cards * slots})


def quiet(w, c, gpus):
    """The server and its cards must have nothing else to do, or the numbers mean nothing."""
    st, h = proc.call(w, "/health")
    if proc.empty(st, h):
        raise Stop("No model is loaded.", "Load it first:  ./neo load")
    if st != 200:
        raise Stop("The server does not answer yet.", "See  ./neo status")
    if h.get("busy") or h.get("waiting"):
        return f"the server is busy ({h.get('busy', 0)} running, {h.get('waiting', 0)} waiting)"
    mine = proc.ours(c)
    for x in S.smi()[0]:
        if x["index"] in gpus:
            other = [name for pid, name, _ in S.users(x) if pid not in mine]
            if other:
                return f"another program ({other[0]}) uses card {x['index']}"
    return None


def cards_line(gpus):
    rc, out, _ = S.run(["nvidia-smi", "--query-gpu=index,name,power.limit,pcie.link.gen.max,pcie.link.width.current", "--format=csv,noheader,nounits"])
    got = []
    for line in out.splitlines() if rc == 0 else []:
        v = [x.strip() for x in line.split(",")]
        if len(v) == 5 and v[0].isdigit() and int(v[0]) in gpus:
            got.append(f"{v[1]} ({v[2].split('.')[0]} W, PCIe {v[3]}.0 x{v[4]})")
    return ", ".join(f"{got.count(x)} x {x}" for x in dict.fromkeys(got)) or f"{len(gpus)} cards"


def bench(name=None):
    c = conf.load(quiet=True)
    ws = proc.workers()
    if not ws:
        raise Stop("The server is not running.", "Start it first:  ./neo start")
    w, key = ws[0], c["api_key"]
    on = [x for x in proc.the_models(c, w)["models"] if x["state"] == "ready"]
    m = conf.by_name(c, name) if name else on[0]["key"] if len(on) == 1 else None
    x = next((x for x in on if x["key"] == m), None)
    if x is None:
        raise Stop("No model is loaded." if not on else f"{name} is not loaded." if name else "Which model shall be measured?",
                   [f"./neo bench {y['key']}" for y in on] or "Load one first:  ./neo load")
    Ask.model, gpus, slots, ctx = x["name"], conf.gpus({"gpus": x["cards"]}), x["slots"], x["context"]
    why = quiet(w, c, gpus)
    if why:
        ui.warn(f"Right now {why}: the numbers would be too low.")
        if not ui.yes("Measure anyway?", False, scripted=ui.ASSUME_YES):
            return 1
    st, s = proc.call(w, "/stats?model=" + m, key=key)
    if st != 200:
        raise Stop("The server does not answer /stats.", "See  ./neo status")
    with open(TEXT, encoding="utf-8") as f:
        text = f.read()
    run = f"{int(time.time() * 1000) & 0xffffff:06x}"  # at the start of every prompt: nothing is continued from an earlier run
    num = iter(range(10 ** 6))
    fresh = lambda p: f"[{run}-{next(num):03d}]\n{p}"
    t0 = time.time()
    ui.say("Measuring the speed; this takes about four minutes. Best without other work on this computer.")
    ask(w, key, [fresh("Say hello.")], 60)

    rows, alone = [], {}
    for name, task in TASKS:
        alone[name] = statistics.mean(together(ask(w, key, [fresh(task)], TOKENS)) for _ in range(ROUNDS))
        ui.ok(f"writing, {name}: {alone[name]:.1f} tokens a second")
    mean = statistics.mean(alone.values())
    rows.append(("Writing, one conversation", f"{mean:.1f} tok/s", ", ".join(f"{n} {v:.0f}" for n, v in alone.items())))
    for n in READS:
        if n + 2000 > ctx:
            ui.info(f"reading {n // 1000}K tokens: left out, the context is {ctx // 1024}K")
            continue
        r = ask(w, key, [fresh(text[:int(n * 3.6)] + "\n\nExplain in detail what this text is about.")], 200)[0].timings
        got = r["prompt_n"]
        read = got / (r["prompt_ms"] / 1e3)
        ui.ok(f"reading {got} tokens: {read:.0f} tokens a second, then writing {r['predicted_per_second']:.1f}")
        rows.append((f"Reading {got / 1000:.0f}K tokens", f"{read:.0f} tok/s", f"writing after them {r['predicted_per_second']:.0f}"))
    for n in groups(len(x["cards"].split(",")), slots):
        tot = {name: statistics.mean(together(ask(w, key, [fresh(task) for _ in range(n)], TOKENS)) for _ in range(ROUNDS)) for name, task in TASKS}
        all_, gain = statistics.mean(tot.values()), statistics.mean(tot[k] / alone[k] for k in tot)
        ui.ok(f"{n} conversations at once: {all_:.1f} tokens a second together, {gain:.2f} times one alone")
        rows.append((f"{n} conversations at once", f"{all_:.1f} tok/s", f"{gain:.2f}x one alone, each {all_ / n:.0f}"))

    place = "in memory" if models.table_place(conf.view(c, m))[0] == "ram" else "read from the drive"
    ui.say(f"\nDone in {ui.duration(time.time() - t0)}. To share (no names or addresses in it):\n")
    ui.say(f"Project Neo {conf.version()}, ./neo bench {VERSION}, {m} on {x['cards']}")
    ui.say(f"{cards_line(gpus)}; {S.cpu()['name']}")
    ui.say(f"context {ctx // 1024}K, {slots} at once on a card, index {s.get('index_bits', 32)}-bit, prompts read {s['batch']} at a time, n-gram table {place}"
           + (f"\nNote: {why}" if why else "") + "\n")
    ui.say("| Test | Speed | |\n| --- | ---: | --- |")
    for a, b, x in rows:
        ui.say(f"| {a} | {b} | {x} |")
    return 0
