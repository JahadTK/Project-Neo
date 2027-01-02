#!/usr/bin/env python3
"""full_test.py: EVERY test of Project Neo, for people who change its code. This is NOT the benchmark, and not needed to use Neo.

    to see that your installation works:   ./neo test      (seconds)
    to measure and share its speed:        ./neo bench     (about four minutes)

This one takes two P100s (or the two cards of a port) and all they have for HOURS. It checks that a changed Neo, or one ported to another
card, still computes the same and that every part still works: the numbers themselves, storing and restoring conversations, several at once,
the server's APIs, tools, images, long stress runs. Its report can be compared with one from the cards Neo was made for.

  python3 tests/full_test.py run --one IQ3_XXS.gguf --two Q4_K_XL.gguf --mmproj MMPROJ.gguf [--cards 0,1] [--build engine/build]
      Runs everything and writes full-test/report.md, report.json and one file to send: full-test-GPU-DATE.tar.gz
      --yes           start without asking
      --estimate      only say how long it will take
      --resume        go on after an interruption: what passed with this very build and these models is not run again
      --only A,B      only these parts: offline, engine, accuracy, server, speed, or single tests by name (the verdict is then INCOMPLETE)
  python3 tests/full_test.py compare THEIRS OURS [--out FILE.md]
      Two reports (report.json or the .tar.gz) of the same model files next to each other: are the port's results those of the card
      the engine was made for? On the same kind of card the logits must be the same to the last bit.
  python3 tests/full_test.py keep-speed REPORT
      After a release: its speeds go into tests/speed_release.json. The speed part fails when a later version is more than 6 percent slower on
      the same kind of card, at the same power limit, with the same model file.
  python3 tests/full_test.py selftest
      Does this script itself notice failures? Needs no card.

Exit code: 0 everything passed, 1 something FAILED, 2 nothing failed but something was not run (INCOMPLETE).

It needs: the engine built with its tests (engine/build.sh), the packages of ./neo setup (or --python), 16 GB of memory (with less than
about 57 GB free the n-gram table is read from the drive, which must be an SSD: slower, the same results), 5 GB of free disk space beside the models,
and cards that nothing else uses. Two tests use the OpenAI and Anthropic packages, for these tests only:
  python3 -m venv sdk && sdk/bin/pip install openai anthropic pydantic        then add  --sdk-python sdk/bin/python
It loads the models on its own port (--port) and stops only what it started. It sends nothing anywhere.
"""
import argparse
import array
import glob
import hashlib
import heapq
import json
import math
import os
import re
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.join(ROOT, "bench")  # the texts, the questions and the measuring scripts
FORMAT = 2
VOCAB = 248320
PASS, FAIL, KNOWN, SKIP = "PASS", "FAIL", "KNOWN", "SKIPPED"
PARTS = ("offline", "engine", "accuracy", "server", "speed")

# The limits. Change them only together with whoever judges the port: a report says which ones it used.
LIMITS = {
    "ppl_percent": 0.5,         # perplexity against the reference card, same model file and text
    "spread_percent": 0.5,      # perplexity of one model on one text, between ways to compute it on one computer
    "top1_percent": 97.0,       # rows with the same first choice as the reference (or as the other number of cards)
    "kl_mean": 0.005,           # mean KL divergence over the rows, from the 20 likeliest tokens and the rest as one
    "known_answers_less": 2,    # known answers right: at most so many fewer than the reference
    "step_kl": 0.03,            # mean KL divergence of steps of 2 to 16 tokens from single ones, the same card and text (P100: 0.010 to 0.020)
    "speed_percent": -3.0,      # only between two runs on the same kind of card
    "release_percent": -6.0,    # each speed against the last release's (one run of seconds to minutes: some vary by 3 or 4)
}

# Checks inside a test that also fail on the card the engine was made for: they judge the model's wording, not the engine. They are listed
# in the report all the same. Anything else that fails counts.
KNOWN_FAILS = [
    ("special", r"control tokens in the assistant's own history", "the model describes the token instead of quoting it"),
    ("special", r"a file with all 33 control tokens, read and copied \(effort low\)", "the model reports the copy instead of printing it"),
    ("anthropic", r"parallel tool_use blocks", "the model asks for one city at a time (Q4_K_XL)"),
    ("anthropic", r"auto \(effort off, (plain|stream)\)", "a near tie between two wordings (IQ3_XXS on two cards)"),
    ("responses", r"auto \(effort off, (plain|stream)\)", "a near tie between two wordings (IQ3_XXS on two cards)"),
]
SUMMARY_FAIL = re.compile(r"^FAIL \(\d+\)$")

# seconds on two P100s with 16 GB of memory (25 Dec 2026), for the time estimate
MEASURED = {
    "offline": 49, "one-store-sizes": 16, "one-restore": 45, "one-slots-exact": 704, "one-logprobs": 74, "two-store-sizes": 88, "two-restore": 112,
    "two-slots-exact": 443, "two-logprobs": 104, "shared-memory": 13, "handover": 37, "one-logits": 173, "one-ppl-a-steps512": 68,
    "one-ppl-b-steps512": 67, "one-ppl-a-steps4": 160, "one-ppl-b-steps4": 160, "one-ppl-a-steps12": 134, "one-ppl-b-steps12": 134,
    "one-ppl-a-steps16": 135, "one-ppl-b-steps16": 135, "one-ppl-long": 64, "one-ppl-spread": 1, "two-logits": 486, "two-ppl-a-steps512": 110,
    "two-ppl-b-steps512": 114, "two-ppl-a-steps4": 172, "two-ppl-b-steps4": 170, "two-ppl-a-steps12": 137, "two-ppl-b-steps12": 139,
    "two-ppl-a-steps16": 133, "two-ppl-b-steps16": 135, "two-ppl-long": 102, "two-ppl-spread": 1, "one-model-one-or-two-cards": 109, "one-start": 12,
    "one-special": 14, "one-api": 88, "one-metrics": 1, "one-logprobs-api": 5, "one-constrained": 14, "one-penalties": 68, "one-responses": 67,
    "one-anthropic": 10, "one-snapshots": 166, "one-needle": 80, "one-known-answers": 95, "one-start-4-slots": 14, "one-slots": 411, "one-stress":
    653, "one-start-images": 15, "one-images": 88, "two-start": 74, "two-special": 13, "two-api": 54, "two-metrics": 1, "two-logprobs-api": 3,
    "two-constrained": 13, "two-penalties": 50, "two-responses": 42, "two-anthropic": 8, "two-snapshots": 43, "two-needle": 48, "two-known-answers":
    70, "two-slots": 248, "two-stress": 321, "two-start-images": 77, "two-images": 52, "copies-start": 24, "copies-stress": 285, "one-start-speed":
    17, "one-speed": 194, "two-start-speed": 79, "two-speed": 142}
# what a port must leave as it is: the programs, questions and texts that judge it. Test programs of its own are welcome beside them
JUDGES = ("server/tests/*.py", "engine/tests/test_slots.cu", "engine/tests/test_restore.cu", "engine/tests/test_store_sizes.cu", "engine/tests/test_logprobs.cu", "engine/tests/test_multi_ctx.cu",
          "engine/tests/test_shared_store.cu", "engine/tests/duo_dump.cu", "engine/tests/len_dump.cu", "engine/tests/path_kl.cu", "engine/tools/neo_cli.cpp", "bench/texts/*", "bench/known_answers.json", "bench/variants.py", "bench/mixes.py",
          "bench/ctx_speed.py", "bench/snap_exact.py")

COLOUR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
C = {PASS: "32;1", FAIL: "97;41;1", KNOWN: "33;1", SKIP: "35;1", "dim": "2", "bold": "1"}


def paint(s, k):
    return f"\033[{C[k]}m{s}\033[0m" if COLOUR else s


def say(s=""):
    print(s, flush=True)


def banner(title, lines, kind=FAIL):
    w = min(110, max([len(title)] + [len(x) for x in lines]) + 4)
    bell = "\a" if kind == FAIL and COLOUR else ""
    say(bell + "\n" + paint("#" * w, kind))
    say(paint(f"# {title}".ljust(w), kind))
    for x in lines:
        say(paint(f"# {x}"[:200].ljust(w), kind))
    say(paint("#" * w, kind) + "\n")


def human(s):
    s = int(round(s))
    return f"{s} s" if s < 90 else f"{s / 60:.0f} min" if s < 5400 else f"{s // 3600} h {s % 3600 // 60:02d} min"


def out_of(cmd, **k):
    try:
        return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=60, **k).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def meminfo(key):
    """GB, from /proc/meminfo; 0 if it cannot be read."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            return int(re.search(key + r":\s*(\d+)", f.read())[1]) * 1024 / 1e9
    except (OSError, TypeError):
        return 0.0


def sha(path, label=""):
    h, n, size, t = hashlib.sha256(), 0, os.path.getsize(path), time.time()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 24)
            if not b:
                break
            h.update(b)
            n += len(b)
            if label and COLOUR and time.time() - t > 1:
                t = time.time()
                print(f"\r  {label}: {100 * n / size:.0f}%  ", end="", flush=True)
    if label and COLOUR:
        print("\r" + " " * 70 + "\r", end="")
    return h.hexdigest()


def splits(path):
    """All files of a model whose first split is given."""
    m = re.match(r"(.*)-00001-of-(\d{5})\.gguf$", path)
    return [f"{m[1]}-{i:05d}-of-{m[2]}.gguf" for i in range(1, int(m[2]) + 1)] if m else [path]


# ---------------------------------------------------------------- what the results are compared by

def digest(path):
    """A file of logits (fp32 rows) as something small: its hash, and for each row the 20 likeliest tokens with their log probabilities."""
    n = os.path.getsize(path) // (4 * VOCAB)
    if not n or os.path.getsize(path) != n * 4 * VOCAB:
        raise ValueError(f"{os.path.getsize(path)} bytes are not whole rows of logits")
    h, rows = hashlib.sha256(), []
    with open(path, "rb") as f:
        for _ in range(n):
            b = f.read(4 * VOCAB)
            h.update(b)
            a = array.array("f")
            a.frombytes(b)
            top = heapq.nlargest(20, range(VOCAB), key=a.__getitem__)
            mx = a[top[0]]
            z = sum(math.exp(x - mx) for x in a)
            if not math.isfinite(z):
                raise ValueError(f"row {len(rows)} holds a value that is not a number")
            lz = math.log(z)
            rows.append([[t, round(a[t] - mx - lz, 5)] for t in top])
    return {"sha256": h.hexdigest(), "rows": rows}


def distance(a, b):
    """Two digests: rows, share with the same first choice, mean and largest KL. A token that is not among the other's 20 counts with the
    least that the other gives to one of its own; all others are one remainder. So this is an estimate, near the true one."""
    if len(a["rows"]) != len(b["rows"]):
        raise ValueError(f"{len(a['rows'])} rows against {len(b['rows'])}")
    same, kls = 0, []
    for x, y in zip(a["rows"], b["rows"]):
        same += x[0][0] == y[0][0]
        q, low = dict(map(tuple, y)), y[-1][1]
        kl = pr = qr = 0.0
        for t, lp in x:
            p, lq = math.exp(lp), q.get(t, low)
            kl += p * (lp - lq)
            pr += p
            qr += math.exp(lq)
        pr, qr = max(1 - pr, 1e-9), max(1 - qr, 1e-9)
        kls.append(max(0.0, kl + pr * math.log(pr / qr)))
    n = len(kls)
    return {"rows": n, "same_bits": a["sha256"] == b["sha256"], "top1_percent": 100 * same / n, "kl_mean": sum(kls) / n, "kl_max": max(kls)}


def close_enough(d):
    return d["same_bits"] or (d["top1_percent"] >= LIMITS["top1_percent"] and d["kl_mean"] <= LIMITS["kl_mean"])


def show_distance(d):
    return "the same bits" if d["same_bits"] else (f"{d['top1_percent']:.1f}% the same first choice, KL mean {d['kl_mean']:.1e}, largest {d['kl_max']:.1e} "
                                                   f"({d['rows']} rows)")


def judge(test, code, text):
    """(status, the checks that failed, those of them that are known). A test that says FAIL but ends with 0 has failed too."""
    fails = [x.strip() for x in text.splitlines() if re.match(r"\s*(FAIL\b|FAILED\b)|.*\bDIFFERENT\b", x) and not SUMMARY_FAIL.match(x.strip())]
    fails = [x for x in fails if not re.match(r"FAILED?:?\s*0\b", x)]
    known = [(x, why) for x in fails for t, pat, why in KNOWN_FAILS if test.endswith(t) and re.search(pat, x)]
    left = [x for x in fails if x not in [k[0] for k in known]]
    if code == 0 and not fails:
        return PASS, [], []
    if code == 1 and known and not left and "Traceback" not in text:
        return KNOWN, [], known
    return FAIL, left or [f"exit code {code}" if code is not None else "ran out of time"], known


# ---------------------------------------------------------------- the run

class Check:
    def __init__(self, a):
        self.a = a
        self.cards = a.cards.split(",")
        self.out = os.path.abspath(a.out)
        self.logs = os.path.join(self.out, "logs")
        self.build = os.path.abspath(a.build)
        self.results, self.server, self.child = [], None, None
        self.done_s = self.plan_s = 0.0
        self.url = f"http://127.0.0.1:{a.port}"
        self.py = a.python or next(iter(sorted(glob.glob(os.path.join(ROOT, ".neo", "venv-*", "bin", "python")))), "")
        self.values = {}
        have = a.memory or meminfo("MemAvailable")
        table = max([os.path.getsize(splits(m)[-1]) / 1e9 for m in (a.one, a.two) if m and os.path.exists(splits(m)[-1])] or [41])
        self.ngram = a.ngram if a.ngram != "auto" else "ram" if have > table + 16 else "ssd"
        self.park = 12 if have > 45 else 6 if have > 24 else 3  # GB for conversations that are set aside
        self.slow = 1.0  # MEASURED is with the table on the drive

    # -- the list of tests: (name, part, seconds on P100s, share of it that a faster card shortens, function)
    def tests(self):
        one, two, T = self.a.one, self.a.two, []

        def t(name, part, secs, share, f, needs=None):
            T.append({"name": name, "part": part, "secs": MEASURED.get(name, secs), "share": share, "f": f, "needs": needs})
        t("offline", "offline", 90, 0, self.offline)
        eng = lambda exe, *x, duo=False, env=None: (lambda n: self.program(n, [os.path.join(self.build, exe), *x], duo=duo, env=env))  # noqa: E731
        lib = os.path.join(self.build, "libneo.so")
        tok = lambda k: os.path.join(self.out, k + ".tokens")  # noqa: E731
        for m, path, duo in (("one", one, False), ("two", two, True)):
            t(f"{m}-store-sizes", "engine", 85 if duo else 30, 0.1, eng("test_store_sizes", path, "--lib", lib, duo=duo), path)
            t(f"{m}-restore", "engine", 100 if duo else 60, 0.4, eng("test_restore", path, tok("a"), duo=duo), path)
            t(f"{m}-slots-exact", "engine", 405 if duo else 700, 0.8,
              eng("test_slots", path, "--tokens", tok("long"), "--reps", "1" if duo else "2", "--slots", "4", "--ctx", "65536", duo=duo), path)
            t(f"{m}-logprobs", "engine", 65, 0.7, eng("test_logprobs", path, os.path.join(self.out, "prompts.ids"), duo=duo), path)
            t(f"{m}-lengths", "engine", 1300 if duo else 1500, 0.9, lambda n, p=path, d=duo: self.lengths(n, p, d), path)
        t("shared-memory", "engine", 15, 0, eng("test_shared_store", "5", duo="both"))
        t("handover", "engine", 45, 0.5, eng("test_multi_ctx", one, "--cards", "0,1", "--lib", lib, duo="both"), one)
        for m, path, duo in (("one", one, False), ("two", two, True)):
            t(f"{m}-logits", "accuracy", 130 if duo else 80, 0.3, lambda n, p=path, d=duo: self.logits(n, p, d), path)
            for b, secs in ((512, 60), (4, 150), (12, 110), (16, 100)):
                for x in "ab":
                    t(f"{m}-ppl-{x}-steps{b}", "accuracy", secs, 0.7, lambda n, p=path, d=duo, b=b, x=x: self.ppl(n, p, d, x, b, 512), path)
            t(f"{m}-streaming", "accuracy", 240, 0.8, lambda n, p=path, d=duo: self.streaming(n, p, d), path)
            t(f"{m}-step-sizes", "accuracy", 330, 0.8, lambda n, p=path, d=duo: self.step_sizes(n, p, d), path)
            t(f"{m}-ppl-long", "accuracy", 90, 0.6, lambda n, p=path, d=duo: self.ppl(n, p, d, "a", 2048, 4096), path)
            t(f"{m}-ppl-spread", "accuracy", 1, 0, lambda n, m=m: self.spread(n, m), path)
        t("one-model-one-or-two-cards", "accuracy", 100, 0.3, self.one_or_two, one)
        live = lambda f, *x, sdk=False: (lambda n: self.live(n, f, *x, sdk=sdk))  # noqa: E731
        ST, img = "server/tests/", bool(self.a.mmproj)
        for m, path in (("one", one), ("two", two)):
            duo = m == "two"
            alone, more = (dict(slots=2, ctx=65536, park=self.park),) * 2 if duo else (dict(slots=1, ctx=65536, park=self.park), dict(slots=4, ctx=131072, park=self.park))
            start = lambda n, k, p=path, d=duo: self.start(n, p, d, **k)  # noqa: E731
            t(f"{m}-start", "server", 110 if duo else 45, 0.1, lambda n, k=alone, s=start: s(n, k), path)
            t(f"{m}-special", "server", 15, 0.8, live(ST + "test_special.py", path), path)
            t(f"{m}-api", "server", 90, 0.7, live(ST + "test_api.py"), path)
            t(f"{m}-metrics", "server", 2, 0, live(ST + "test_metrics.py"), path)
            t(f"{m}-logprobs-api", "server", 5, 0.8, live(ST + "test_logprobs.py"), path)
            t(f"{m}-constrained", "server", 15, 0.8, live(ST + "test_constrain_live.py"), path)
            t(f"{m}-loops", "server", 240, 0.9, live(ST + "loops_live.py", "--part", "stuck,free,leaks", "--tries", "2", "--guard", "on", "--strict"), path)
            t(f"{m}-penalties", "server", 65, 0.8, live(ST + "test_adjust.py"), path)
            t(f"{m}-responses", "server", 70, 0.8, live(ST + "responses_live.py", sdk=True), path)
            t(f"{m}-anthropic", "server", 10, 0.8, live(ST + "anthropic_live.py", sdk=True), path)
            t(f"{m}-snapshots", "server", 60, 0.8, live("bench/snap_exact.py", os.path.join(HERE, "texts", "ctx-text.txt"), "24000", "3"), path)
            t(f"{m}-needle", "server", 60, 0.9, self.needle, path)
            t(f"{m}-known-answers", "server", 600 if duo else 900, 1.0, self.known, path)
            if not duo:
                t(f"{m}-start-4-slots", "server", 45, 0.1, lambda n, k=more, s=start: s(n, k), path)
            t(f"{m}-slots", "server", 245 if duo else 410, 0.9, live(ST + "test_slots.py"), path)
            t(f"{m}-stress", "server", 600, 0.9, live(ST + "test_slots_cards.py", "--stress", "400"), path)
            t(f"{m}-start-images", "server", 110 if duo else 45, 0.1, lambda n, s=start: s(n, dict(slots=2, ctx=65536, park=0, img=True)), path)
            t(f"{m}-images", "server", 60, 0.7, live(ST + "test_images_live.py") if img else self.no_images, path)
        t("copies-start", "server", 60, 0.1, lambda n: self.start(n, one, "copies", slots=1, ctx=65536, park=self.park), one)
        t("copies-stress", "server", 200, 0.9, live(ST + "test_slots_cards.py", "--stress", "150"), one)
        for m, path in (("one", one), ("two", two)):
            t(f"{m}-start-speed", "speed", 100 if m == "two" else 45, 0.1,
              lambda n, p=path, d=m == "two": self.start(n, p, d, slots=2, ctx=131072, park=self.park, calibrate=True), path)
            t(f"{m}-speed", "speed", 260, 0.9, lambda n, p=path: self.speed(n, p), path)
            t(f"{m}-start-alone", "speed", 100 if m == "two" else 45, 0.1,
              lambda n, p=path, d=m == "two": self.start(n, p, d, slots=1, ctx=65536, park=self.park, calibrate=True), path)
            t(f"{m}-alone", "speed", 150, 0.9, lambda n, p=path: self.alone(n, p), path)
        return T

    def seconds(self, t):
        return t["secs"] * (1 - t["share"] + t["share"] / self.a.faster) * self.slow

    # -- running a program
    def env(self, duo, more=None):
        e = {k: v for k, v in os.environ.items() if not k.startswith("NEO_") or k in self.a.keep}
        e.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=",".join(self.cards[:2]) if duo else self.cards[0], NEO_CALIBRATE="0", NEO_NGRAM=self.ngram,
                 NEO_INDEX_BITS="16", PYTHONDONTWRITEBYTECODE="1", NEO_DATA=self.out, PYTHONUNBUFFERED="1")
        if duo is True:
            e.update(NEO_DUO="1", NEO_KV_STREAM="1")
        e.update(more or {})
        return e

    def call(self, name, cmd, env, limit):
        """Runs cmd with its output in the log. (exit code or None if it ran out of time, output)"""
        p = os.path.join(self.logs, name + ".log")
        with open(p, "w", encoding="utf-8") as f:
            f.write("$ " + " ".join(cmd) + "\n")
            f.flush()
            self.child = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, cwd=ROOT, start_new_session=True)
            try:
                rc = self.child.wait(timeout=limit)
            except subprocess.TimeoutExpired:
                rc = None
            finally:
                self.kill(self.child)
                self.child = None
        with open(p, encoding="utf-8", errors="replace") as f:
            return rc, f.read()

    @staticmethod
    def kill(p, wait=20):
        for s in (signal.SIGTERM, signal.SIGKILL):
            if p.poll() is not None:
                break
            try:
                os.killpg(p.pid, s)
                p.wait(timeout=wait)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                pass
        try:
            os.killpg(p.pid, signal.SIGKILL)  # what it may have left behind
        except (ProcessLookupError, PermissionError):
            pass

    def limit(self):
        return max(1200, 6 * self.now["secs"])

    def program(self, name, cmd, duo=False, env=None):
        rc, text = self.call(name, cmd, self.env(duo, env), self.limit())
        return judge(name, rc, text) + (self.last(text),)

    @staticmethod
    def last(text):
        v = [x.strip() for x in text.splitlines() if x.strip()]
        return v[-1][:160] if v else "no output"

    # -- the tests
    def offline(self, name):
        rc, text = self.call(name, ["bash", os.path.join(ROOT, ".github", "ci", "run.sh"), "python"], self.env(False), 1800)
        n = len(re.findall(r"^passed: ", text, re.M))
        bad = [x for x in text.splitlines() if x.startswith("FAILED: ")]
        return PASS if rc == 0 and n and not bad else FAIL, bad or ([] if rc == 0 and n else [f"exit code {rc}, {n} passed"]), [], f"{n} test files passed"

    def logits(self, name, path, duo, keep=True):
        """The logits of a fixed text by every way the engine computes them: a prompt, single tokens, windows of 2 to 16 of which a part is
        kept, as drafting does. Twice, which must agree."""
        d = []
        for k in (1, 2):
            with tempfile.TemporaryDirectory(dir=self.out) as tmp:
                f = os.path.join(tmp, "l.f32")
                rc, text = self.call(f"{name}-{k}" if k > 1 else name, [os.path.join(self.build, "duo_dump"), path, os.path.join(self.out, "a.tokens"), f, "6000", "90"], self.env(duo, {"NEO_DUMP_WIN": "16"}),
                                     self.limit())
                if rc != 0:
                    return FAIL, [f"run {k}: exit code {rc}: {self.last(text)}"], [], ""
                try:
                    d.append(digest(f))
                except ValueError as e:
                    return FAIL, [f"run {k}: {e}"], [], ""
            if not keep:
                return d[0]
        self.values[name] = d[0]
        if d[0]["sha256"] != d[1]["sha256"]:
            return FAIL, [f"the same run twice gives other numbers: {show_distance(distance(*d))}"], [], ""
        return PASS, [], [], f"{len(d[0]['rows'])} rows, twice the same bits, {d[0]['sha256'][:12]}"

    def lengths(self, name, path, duo):
        """Prompts of about 150 lengths, so that the last piece of a step has every size that takes another kernel: alone, in a second slot, beside a
        conversation that writes, behind a restored one. Once as it is and once with everything that kernels leave out filled with numbers
        that are none: the same logits, or something reads what nobody wrote (found that way before 1.2.0: a crash, or silently wrong answers)."""
        got = []
        for k, stale in enumerate(("0", "1")):
            f = os.path.join(self.out, f"{name}-{k}.txt")
            rc, text = self.call(f"{name}-{k + 1}" if k else name, [os.path.join(self.build, "len_dump"), path, os.path.join(self.out, "long.tokens"), f, "--step", "7168" if duo else "2048"],
                                 self.env(duo, {"NEO_DEBUG_STALE": stale}), self.limit())
            try:
                with open(f, encoding="utf-8") as h:
                    got.append(h.read().splitlines())
                os.remove(f)
            except OSError:
                got.append([])
            if rc != 0:
                last = got[-1][-1] if got[-1] else "nothing"
                return FAIL, [f"{'with what is left out made invalid' if k else 'as it is'}: exit code {rc} after {len(got[-1])} prompts (the last good one: {last}): {self.last(text)}"], [], ""
        a, b = got
        bad = [f"{x}  |  with what is left out made invalid: {y.rsplit(':', 1)[-1].strip()}" for x, y in zip(a, b) if x != y]
        if len(a) != len(b) or len(a) < 100:
            bad.append(f"{len(a)} and {len(b)} prompts: not a whole run")
        kinds = {w: {x.split(" ", 1)[1].rsplit(":", 1)[0]: x.rsplit(":", 1)[1] for x in a if x.startswith(w + " ")} for w in ("plain", "restored")}
        off = [k for k, v in kinds["restored"].items() if kinds["plain"].get(k, v) != v]
        if off or not kinds["restored"]:
            bad.append(f"behind a restored conversation the result differs for: {', '.join(off[:6]) or 'none was tried'}")
        self.values[name] = hashlib.sha256("\n".join(a).encode()).hexdigest()
        return FAIL if bad else PASS, bad, [], f"{len(a)} prompts, nothing reads what is not written, {self.values[name][:12]}"

    def ppl(self, name, path, duo, text, batch, chunk):
        cmd = [os.path.join(self.build, "neo_cli"), path, "--tokens", os.path.join(self.out, text + ".tokens"), "--ppl", str(chunk), "--ctx", str(max(1024, chunk)), "--batch", str(batch)]
        rc, out = self.call(name, cmd, self.env(duo, {"NEO_KV_STREAM": "0"}), self.limit())
        m = re.search(r"^ppl ([\d.]+|-?nan|inf)", out, re.M)
        if rc != 0 or not m or not re.match(r"[\d.]+$", m[1]):
            return FAIL, [f"exit code {rc}: {self.last(out)}"], [], ""
        self.values[name] = float(m[1])
        return PASS, [], [], f"perplexity {m[1]}"

    def step_sizes(self, name, path, duo):
        """Steps of 2 to 16 tokens, as drafting writes them, against single tokens: the same text, every token's distribution compared, with the memory laid out as in
        use (the perplexities above run with a small batch, where it is not). Until 31 December 2026 nothing did this, and steps of 4 tokens were wrong for a day."""
        exe, bad, shown, vals = os.path.join(self.build, "path_kl"), [], [], {}
        with tempfile.TemporaryDirectory(dir=self.out) as tmp:
            ref = os.path.join(tmp, "ref.f32")
            for w in (1, 2, 3, 4, 5, 6, 7, 8, 12, 16):
                cmd = [exe, path, os.path.join(self.out, "a.tokens"), "--win", str(w), "--chunk", "1024", "--chunks", "2", "--ref-write" if w == 1 else "--ref", ref]
                rc, out = self.call(name if w == 1 else f"{name}-{w}", cmd, self.env(duo), self.limit())
                m = re.search(r"KL mean ([\d.e+-]+)", out)
                if rc != 0 or (w > 1 and not m):
                    return FAIL, [f"steps of {w}: exit code {rc}: {self.last(out)}"], [], ""
                if w > 1:
                    vals[w] = float(m[1])
                    shown.append(f"{w}: {vals[w]:.3f}")
                    if not vals[w] <= LIMITS["step_kl"]:
                        bad.append(f"steps of {w} tokens differ from single ones by {vals[w]:.3f} (mean KL); allowed {LIMITS['step_kl']}")
        self.values[name] = vals
        return FAIL if bad else PASS, bad, [], "mean KL against single tokens, by step size: " + ", ".join(shown)

    def streaming(self, name, path, duo):
        """With a context that does not fit, a card keeps the newest tokens and reads older ones from system memory: another way through the attention, the draft layer's too. Forced here
        with a small context. Until 31 December 2026 no test went there, and two cards with 1M of context crashed at the first answer behind 8,704 tokens."""
        on = {"NEO_KV_STREAM": "1", "NEO_KV_ALL": "0", "NEO_KV_WINDOW": "3072"}  # with steps of 512: the newest 3,072 tokens, and few places for older ones
        bad, shown, rate = [], [], []
        with tempfile.TemporaryDirectory(dir=self.out) as tmp:
            ref = os.path.join(tmp, "ref.f32")
            for w in (0, 1, 3, 4, 5, 8):  # 0: single tokens with everything on the card
                cmd = [os.path.join(self.build, "path_kl"), path, os.path.join(self.out, "a.tokens"), "--win", str(max(w, 1)), "--chunk", "4096", "--chunks", "1", "--batch", "512",
                       "--ref" if w else "--ref-write", ref]
                rc, out = self.call(f"{name}-{w}", cmd, self.env(duo, on if w else {"NEO_KV_STREAM": "0"}), self.limit())
                m = re.search(r"KL mean ([\d.e+-]+)", out)
                if rc != 0 or (w and not m):
                    return FAIL, [f"steps of {w or 1}{' with older tokens streamed' if w else ''}: exit code {rc}: {self.last(out)}"], [], ""
                if w:
                    if "K/V streaming" not in out:
                        return FAIL, ["nothing was streamed: the test does not test what it should"], [], ""
                    shown.append(f"{w}: {float(m[1]):.3f}")
                    if not float(m[1]) <= LIMITS["step_kl"]:
                        bad.append(f"steps of {w} tokens with older ones streamed differ by {float(m[1]):.3f} (mean KL); allowed {LIMITS['step_kl']}")
            with open(os.path.join(self.out, "long.tokens"), encoding="utf-8") as f:
                few = f.read().split()[:6000]
            p = os.path.join(tmp, "few.tokens")
            with open(p, "w", encoding="utf-8") as f:
                f.write(" ".join(few))
            for k, e in enumerate(({"NEO_KV_STREAM": "0"}, on)):
                rc, out = self.call(f"{name}-drafts-{k}", [os.path.join(self.build, "neo_cli"), path, "--tokens", p, "--gen", "400", "--spec", "--mtp", "--ctx", "8192", "--batch", "512", "--no-prompt-logits"],
                                    self.env(duo, e), self.limit())
                m = re.search(r"mtp (\d+) steps (\d+) acc", out)
                if rc != 0 or not m or not int(m[1]):
                    return FAIL, [f"drafting{' with older tokens streamed' if k else ''}: exit code {rc}: {self.last(out)}"], [], ""
                rate.append(int(m[2]) / int(m[1]))
        shown.append(f"drafts accepted a step {rate[0]:.2f}, streamed {rate[1]:.2f}")
        if rate[1] < 0.7 * rate[0]:
            bad.append(f"drafts are accepted less often with older tokens streamed: {rate[1]:.2f} a step for {rate[0]:.2f}")
        return FAIL if bad else PASS, bad, [], "mean KL against single tokens without streaming, by step size: " + ", ".join(shown)

    def spread(self, name, m):
        bad, shown = [], []
        for x in "ab":
            v = {b: self.values.get(f"{m}-ppl-{x}-steps{b}") for b in (512, 4, 12, 16)}
            if None in v.values():
                return FAIL, [f"text {x}: not every perplexity was measured"], [], ""
            s = 100 * (max(v.values()) / min(v.values()) - 1)
            shown.append(f"text {x}: {s:.2f}%")
            if s > LIMITS["spread_percent"]:
                bad.append(f"text {x}: {s:.2f}% between steps of " + ", ".join(f"{b} ({p})" for b, p in v.items()) + f"; allowed {LIMITS['spread_percent']}%")
        return FAIL if bad else PASS, bad, [], "between reading and writing " + ", ".join(shown)

    def one_or_two(self, name):
        if "one-logits" not in self.values:
            return FAIL, ["the logits of one card are missing"], [], ""
        d = self.logits(name, self.a.one, True, keep=False)
        if isinstance(d, tuple):
            return d
        self.values[name] = d
        x = distance(self.values["one-logits"], d)
        return (PASS, [], [], show_distance(x)) if close_enough(x) else (FAIL, [f"one card against two linked ones: {show_distance(x)}"], [], "")

    def start(self, name, path, duo, slots, ctx, park, img=False, calibrate=False):
        self.stop()
        e = {"NEO_PARK_GB": str(park), "NEO_SNAP_SPLIT": "1"}
        if calibrate:
            e["NEO_CALIBRATE"] = "1"
        env = self.env(bool(duo), e)
        env.pop("NEO_DUO", None)  # the server sets it itself
        srv = [os.path.join(ROOT, "server", "multi_gpu_server.py" if duo else "neo_server.py"), path] + (["--gpus", "0+1" if duo is True else "0,1"] if duo else [])
        cmd = [self.py, "-B", *srv, "--port", str(self.a.port), "--ctx", str(ctx), "--slots", str(slots), "--lib", os.path.join(self.build, "libneo.so")]
        if self.a.mmproj:
            cmd += ["--mmproj", self.a.mmproj]
        self.srv_log = os.path.join(self.logs, name + ".log")
        with open(self.srv_log, "w", encoding="utf-8") as f:
            f.write("$ " + " ".join(cmd) + "\n")
            f.flush()
            self.server = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, cwd=ROOT, start_new_session=True)
        t0 = time.time()
        while time.time() - t0 < 900:
            if self.server.poll() is not None:
                return FAIL, [f"the server ended while loading: {self.last(open(self.srv_log, encoding='utf-8', errors='replace').read())}"], [], ""
            try:
                urllib.request.urlopen(self.url + "/health", timeout=3).read()
                return PASS, [], [], f"ready after {time.time() - t0:.0f} s, {slots} slot{'s' if slots > 1 else ''}, {ctx // 1024}K"
            except OSError:
                time.sleep(1)
        self.stop()
        return FAIL, ["the server was not ready after 15 minutes"], [], ""

    def stop(self):
        if self.server:
            self.kill(self.server, 60)
            self.server = None

    def up(self):
        """Why there is no server to test, or None."""
        if not self.server:
            return "no server: it did not start"
        if self.server.poll() is not None:
            return f"the server ended by itself (exit code {self.server.returncode}), see {os.path.basename(self.srv_log)}"

    def live(self, name, script, *args, sdk=False):
        if sdk and not self.a.sdk_python:
            return SKIP, ["needs the OpenAI and Anthropic packages: --sdk-python (see --help)"], [], ""
        if self.up():
            return FAIL, [self.up()], [], ""
        rc, text = self.call(name, [self.a.sdk_python if sdk else self.py, "-B", os.path.join(ROOT, script), self.url, *args], self.env(True), self.limit())
        s, bad, known = judge(name, rc, text)
        if self.up():
            s, bad = FAIL, bad + [self.up()]
        return s, bad, known, self.last(text)

    def no_images(self, name):
        return SKIP, ["needs the image projector: --mmproj"], [], ""

    def ask(self, content, n, **more):
        b = dict({"model": "x", "messages": [{"role": "user", "content": content}], "max_tokens": n, "temperature": 0, "seed": 1}, **more)
        r = urllib.request.Request(self.url + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=3600) as f:
            return json.load(f)["choices"][0]["message"].get("content") or ""

    def needle(self, name):
        if self.up():
            return FAIL, [self.up()], [], ""
        hay, bad = open(os.path.join(HERE, "texts", "ctx-text.txt"), encoding="utf-8").read()[:100000], []
        with open(os.path.join(self.logs, name + ".log"), "w", encoding="utf-8") as log:
            for d, code in ((0.1, "AMBER-FALCON-7316"), (0.5, "COPPER-HERON-2958"), (0.9, "INDIGO-LYNX-4407")):
                cut = hay.rfind("\n", 0, int(len(hay) * d)) + 1
                q = (f"<document>\n{hay[:cut]}\nNote for the reader: the vault access code is {code}. Remember it.\n{hay[cut:]}\n</document>\n\n"
                     "What is the vault access code mentioned in the document? Reply with the code only.")
                try:
                    got = self.ask(q, 40, reasoning_effort="off")
                except Exception as e:  # noqa: BLE001
                    got = repr(e)
                print(f"{'ok  ' if code in got else 'FAIL'} at {d:.0%}: {got!r}", file=log)
                if code not in got:
                    bad.append(f"the code at {d:.0%} of a 30K-token document was not found: {got[:80]!r}")
        return FAIL if bad else PASS, bad, [], f"{3 - len(bad)} of 3 found in 30K tokens"

    def known(self, name):
        if self.up():
            return FAIL, [self.up()], [], ""
        import variants
        right, n = 0, 0
        with open(os.path.join(HERE, "known_answers.json"), encoding="utf-8") as f:
            qs = json.load(f)
        with open(os.path.join(self.logs, name + ".log"), "w", encoding="utf-8") as log:
            for q in qs:
                try:
                    got = self.ask(q["prompt"] + variants.ASK, 16384, reasoning_effort="xhigh", top_k=1)
                except Exception as e:  # noqa: BLE001
                    return FAIL, [f"{q['id']}: {e!r}"], [], ""
                ok = variants.right(got, q["answer"])
                right, n = right + ok, n + 1
                print(f"{q['id']} {'right' if ok else 'WRONG'}: {got[-200:]!r}", file=log, flush=True)
        self.values[name] = {"right": right, "of": n}
        low = 0.8 * n  # a first bar of its own; the comparison with the reference is the strict one
        return PASS if right >= low else FAIL, [] if right >= low else [f"only {right} of {n} right"], [], f"{right} of {n} right"

    def speed(self, name, path):
        if self.up():
            return FAIL, [self.up()], [], ""
        v, tmp = {}, os.path.join(self.out, "tmp.json")
        steps = [("read", ["ctx_speed.py", self.url, tmp, "2048", "8192", "32768"]),
                 ("write", ["mixes.py", self.url, path, tmp, "write", "--n", "1,2", "--depths", "0,16000"]),
                 ("both", ["mixes.py", self.url, path, tmp, "mix", "--readers", "1", "--writers", "1", "--size", "60000"])]
        for k, cmd in steps:
            rc, text = self.call(f"{name}-{k}", [self.py, "-B", os.path.join(HERE, cmd[0]), *cmd[1:]], self.env(True), 2400)
            if rc != 0:
                return FAIL, [f"{k}: exit code {rc}: {self.last(text)}"], [], ""
            with open(tmp, encoding="utf-8") as f:
                j = json.load(f)
            if k == "read":
                v.update({f"read {r['target']}": r["prompt_tok_s"] for r in j})
                v["write after 32768"] = j[-1]["decode_tok_s"]
            elif k == "write":
                for r in j["result"]:
                    v[f"write, {r['n']} at once, {'short prompts' if (r['depth'] if r['n'] == 1 else r['depth'][0]) < 1000 else '16K of context'}"] = r.get("total") or 0
            else:
                v["read while one writes"], v["write while one reads"] = j["result"]["read_total"], j["result"]["write_total"]
        os.remove(tmp)
        self.values[name] = {k: round(x, 1) for k, x in v.items()}
        zero = [f"{k}: nothing measured" for k, x in v.items() if not x] + self.slower(name)
        return FAIL if zero else PASS, zero, [], f"reads {v['read 32768']:.0f}, writes {v['write, 1 at once, short prompts']:.0f} tokens/s"

    def alone(self, name, path):
        """One conversation at once, as most people run it: a model's fast paths for that are others than those for several. Three rounds, the middle one counts."""
        if self.up():
            return FAIL, [self.up()], [], ""
        rounds, tmp = [], os.path.join(self.out, "tmp.json")
        for i in range(3):
            rc, text = self.call(f"{name}-{i + 1}", [self.py, "-B", os.path.join(HERE, "mixes.py"), self.url, path, tmp, "write", "--n", "1", "--depths", "0"], self.env(True), 1200)
            if rc != 0:
                return FAIL, [f"exit code {rc}: {self.last(text)}"], [], ""
            with open(tmp, encoding="utf-8") as f:
                rounds.append(json.load(f)["result"][0].get("total") or 0)
        os.remove(tmp)
        v = sorted(rounds)[1]
        self.values[name] = {"write, one conversation": round(v, 1)}
        bad = ([] if v else ["nothing measured"]) + self.slower(name)
        return FAIL if bad else PASS, bad, [], f"writes {v:.0f} tokens/s"

    def slower(self, name):
        """What is slower than in the last release (tests/speed_release.json), on the same card with the same power limit and the same model file. Anything else is not judged."""
        try:
            with open(os.path.join(ROOT, "tests", "speed_release.json"), encoding="utf-8") as f:
                old = json.load(f)
        except OSError:
            return []
        return slower_than(old, self.info, name, self.values.get(name, {}))

    # -- around the tests
    def gpus(self):
        q = "index,name,driver_version,vbios_version,power.limit,clocks.max.sm,clocks.max.memory,ecc.mode.current,ecc.errors.uncorrected.volatile.total,temperature.gpu,pcie.link.gen.current,pcie.link.width.current,memory.used"
        rows = [x.split(", ") for x in out_of(["nvidia-smi", "--query-gpu=" + q, "--format=csv,noheader,nounits"]).splitlines()]
        return [dict(zip(q.split(","), r)) for r in rows if r[0] in self.cards]

    def about(self):
        a, cpu = self.a, ""
        try:
            cpu = re.search(r"model name\s*:\s*(.*)", open("/proc/cpuinfo").read())[1]
        except (OSError, TypeError):
            pass
        mem = round(a.memory or meminfo("MemTotal"))
        say("Hashing the model files and the build, so that both sides can see that they tested the same ...")
        models = {}
        for k, p in (("one", a.one), ("two", a.two), ("mmproj", a.mmproj)):
            if p:
                models[k] = [{"file": os.path.basename(f), "bytes": os.path.getsize(f), "sha256": sha(f, os.path.basename(f))} for f in splits(p)]
        git = lambda *x: out_of(["git", "-C", ROOT, *x])  # noqa: E731
        exes = ("libneo.so", "neo_cli", "duo_dump", "len_dump", "path_kl", "test_slots", "test_restore", "test_store_sizes", "test_logprobs", "test_multi_ctx", "test_shared_store")
        return {"format": FORMAT, "started": time.strftime("%Y-%m-%d %H:%M"), "version": open(os.path.join(ROOT, "VERSION")).read().strip(), "commit": git("rev-parse", "HEAD"),
                "changed_files": [x[3:] for x in git("status", "--porcelain").splitlines() if not x[3:].startswith("full-test")] if git("rev-parse", "HEAD") else ["unknown: not a git checkout"],
                "diff_sha256": hashlib.sha256(git("diff", "HEAD").encode()).hexdigest(), "script_sha256": sha(os.path.abspath(__file__)),
                "tests_sha256": self.tests_hash(), "build": {x: sha(os.path.join(self.build, x)) for x in exes}, "models": models, "gpus": self.gpus(), "cpu": cpu,
                "memory_gb": mem, "kernel": os.uname().release, "limits": LIMITS, "settings": {"ngram": self.ngram, "park_gb": self.park, "kept": {k: os.environ[k] for k in a.keep if k in os.environ}}}

    def tests_hash(self):
        """One hash over JUDGES."""
        h = hashlib.sha256()
        fs = [f for d in JUDGES for f in glob.glob(os.path.join(ROOT, d)) if os.path.isfile(f)]
        for f in sorted(fs):
            h.update(os.path.relpath(f, ROOT).encode() + open(f, "rb").read())
        return h.hexdigest()

    def problems(self):
        """What must be right before hours are spent."""
        a, bad = self.a, []
        for k in ("one", "two"):
            p = getattr(a, k)
            if p:
                bad += [f"--{k}: {f} is missing" for f in splits(p) if not os.path.isfile(f)]
        if a.mmproj and not os.path.isfile(a.mmproj):
            bad.append(f"--mmproj: {a.mmproj} is missing")
        need = ["libneo.so", "neo_cli", "duo_dump", "len_dump", "path_kl", "test_slots", "test_restore", "test_store_sizes", "test_logprobs", "test_multi_ctx", "test_shared_store"]
        gone = [x for x in need if not os.path.isfile(os.path.join(self.build, x))]
        if gone:
            bad.append(f"--build {a.build}: {', '.join(gone)} missing; build them with engine/build.sh")
        if not self.py or subprocess.run([self.py, "-c", "import tokenizers"], stderr=subprocess.DEVNULL).returncode:
            bad.append("no Python with the server's packages: run ./neo setup, or name one with --python")
        if a.sdk_python and subprocess.run([a.sdk_python, "-c", "import openai, anthropic, pydantic"], stderr=subprocess.DEVNULL).returncode:
            bad.append(f"--sdk-python {a.sdk_python}: openai, anthropic and pydantic are not all installed there")
        g = self.gpus()
        if len(self.cards) < 2 or len(g) < 2:
            bad.append(f"--cards {a.cards}: two cards are needed, nvidia-smi shows {len(g)} of them")
        bad += [f"card {x['index']} is in use ({x['memory.used']} MiB): stop what runs there" for x in g if x["memory.used"].isdigit() and int(x["memory.used"]) > 300]
        try:
            urllib.request.urlopen(self.url + "/health", timeout=2)
            bad.append(f"something already answers on port {a.port}: choose another with --port")
        except OSError:
            pass
        if (a.memory or meminfo("MemAvailable")) < 9:
            bad.append(f"only {meminfo('MemAvailable'):.0f} GB of memory are free: 9 are needed; close other programs")
        s = os.statvfs(os.path.dirname(self.out))
        if s.f_bavail * s.f_frsize < 5 << 30:
            bad.append("less than 5 GB of free disk space")
        return bad

    def texts(self):
        """The token files, from the repository's text with the model's own tokenizer."""
        code = ("import sys; sys.path.insert(0, sys.argv[1]); import neo_server as s\n"
                "t = s.build_tokenizer(s.read_gguf_kv(sys.argv[2]))[0]\n"
                "x = open(sys.argv[3], encoding='utf-8').read(); e = lambda y: t.encode(y, add_special_tokens=False).ids\n"
                "h = len(x) // 2\n"
                "for k, y in (('a', x[:h]), ('b', x[h:])):\n"
                "    v = e(y[:120000])[:24576]; assert len(v) > 20000, len(v); open(f'{sys.argv[4]}/{k}.tokens', 'w').write(' '.join(map(str, v)))\n"
                "v = e(x[:220000])[:48000]; assert len(v) > 40000, len(v); open(sys.argv[4] + '/long.tokens', 'w').write(' '.join(map(str, v)))\n"
                "open(sys.argv[4] + '/prompts.ids', 'w').write(''.join(' '.join(map(str, e(x[i * 40000:i * 40000 + 200 * (i + 1)]))) + '\\n' for i in range(8)))\n")
        r = subprocess.run([self.py, "-B", "-c", code, os.path.join(ROOT, "server"), self.a.one or self.a.two, os.path.join(HERE, "texts", "ctx-text.txt"), self.out],
                           stderr=subprocess.PIPE, text=True, env=self.env(False))
        if r.returncode:
            raise SystemExit("The texts could not be made into tokens: " + r.stderr[-400:])
        return {k: sha(os.path.join(self.out, k)) for k in ("a.tokens", "b.tokens", "long.tokens", "prompts.ids")}

    def save(self, final=False):
        r = dict(self.info, results=self.results, values=self.values, seconds=round(self.done_s), verdict=self.verdict(final))
        tmp = os.path.join(self.out, "report.json.new")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(r, f, indent=1)
        os.replace(tmp, os.path.join(self.out, "report.json"))
        return r

    def verdict(self, final):
        s = [r["status"] for r in self.results]
        return FAIL if FAIL in s else "INCOMPLETE" if not final or SKIP in s or self.partial else PASS

    def agreed(self, secs):
        """Says what this is, and asks: most people who find this script want ./neo test or ./neo bench."""
        banner("THIS IS NOT THE BENCHMARK. It is the full test, for people who changed Neo's code.",
               ["to see that your installation works:  ./neo test", "to measure its speed:                 ./neo bench", "",
                f"It uses cards {self.a.cards} completely for about {human(secs)} or longer, and gigabytes of memory.",
                "It checks every part of Neo after a change or a port to another card.",
                "An unchanged Neo from a release has passed it already: there is no need to run it."], SKIP)
        if self.a.yes or self.a.resume:
            return True
        if not sys.stdin.isatty():
            say("Nothing was started. To start it without a question:  --yes")
            return False
        try:
            if input("Start the full test? Type yes: ").strip().lower() == "yes":
                return True
        except EOFError:
            pass
        say("Nothing was started.")
        return False

    def run(self):
        a, all_tests = self.a, self.tests()
        want = a.only.split(",") if a.only else list(PARTS)
        unknown = set(want) - set(PARTS) - {t["name"] for t in all_tests}
        if unknown:
            raise SystemExit(f"--only: {', '.join(sorted(unknown))}: the parts are {', '.join(PARTS)}; single tests by the names in the report, a server's with its start (two-start,two-api)")
        tests = [t for t in all_tests if t["part"] in want or t["name"] in want]
        self.partial = len(tests) < len(all_tests)
        total = sum(self.seconds(t) for t in tests)
        say(paint(f"{len(tests)} tests, about {human(total * 0.85)} to {human(total * (1.3 if self.ngram == 'ram' else 1.6))}", "bold") + f" (cards {a.faster:g}x as fast as a P100; --faster changes that)")
        say(f"  n-gram table from {'memory' if self.ngram == 'ram' else 'the drive'}, {self.park} GB for conversations that are set aside")
        for p in PARTS:
            v = [t for t in tests if t["part"] == p]
            if not v:
                continue
            say(f"  {p:9s} {len(v):3d} tests  about {human(sum(self.seconds(t) for t in v))}")
        if a.estimate:
            return 0
        bad = self.problems()
        if bad:
            banner("CANNOT START", bad)
            return 1
        if not self.agreed(total):
            return 2
        old = {}
        if a.resume and os.path.exists(os.path.join(self.out, "report.json")):
            with open(os.path.join(self.out, "report.json"), encoding="utf-8") as f:
                old = json.load(f)
        elif os.path.exists(os.path.join(self.out, "report.json")):
            os.rename(self.out, self.out + time.strftime("-until-%Y%m%d-%H%M%S"))
        os.makedirs(self.logs, exist_ok=True)
        self.info = self.about()
        self.info["texts"] = self.texts()
        same = old and all(old.get(k) == self.info[k] for k in ("build", "models", "texts", "tests_sha256", "script_sha256", "commit", "diff_sha256", "limits", "settings"))
        if old and not same:
            say(paint("The build, the models, the settings or the tests are not those of the earlier run: everything runs again.", KNOWN))
        before = {r["name"]: r for r in old.get("results", []) if r["status"] in (PASS, KNOWN)} if same else {}
        self.values = {k: v for k, v in old.get("values", {}).items() if k in before}
        left, spent, planned = total, 0.0, 0.0
        for i, t in enumerate(tests, 1):
            self.now, est, name = t, self.seconds(t), t["name"]
            starts = "-start" in name
            again = name in before and not (starts and any(x["name"] not in before for x in self.group(tests, i - 1)))
            if again:
                self.results.append(dict(before[name], resumed=True))
                left -= est
                continue
            pace = spent / planned if planned > 300 else 1.0
            say(f"[{i}/{len(tests)}] {name:32s} " + paint(f"about {human(est * pace)}; all of it about {human(left * pace)} more", "dim"))
            t0 = time.time()
            if t["needs"] == "":
                st, fails, known, note = SKIP, ["no model file for it was given"], [], ""
            else:
                try:
                    st, fails, known, note = t["f"](name)
                except KeyboardInterrupt:
                    raise
                except Exception as e:  # noqa: BLE001 - the others still count
                    st, fails, known, note = FAIL, [f"the test itself broke: {type(e).__name__}: {e}"], [], ""
            secs = time.time() - t0
            log = os.path.join(self.logs, name + ".log")
            self.results.append({"name": name, "part": t["part"], "status": st, "seconds": round(secs, 1), "failed": fails, "known": known, "note": note,
                                 "log_sha256": sha(log) if os.path.exists(log) and not starts else None})
            spent, planned, left = spent + secs, planned + est, left - est
            self.done_s += secs
            say(f"      {paint(' ' + st + ' ', st)} {human(secs)}  {note}")
            for x, why in known:
                say("      " + paint(f"known: {x[:110]} ({why})", KNOWN))
            if st == FAIL:
                banner(f"FAILED: {name}", [x[:180] for x in fails[:8]] + [f"log: {os.path.relpath(log, os.getcwd())}"])
            elif st == SKIP:
                say("      " + paint("; ".join(fails), SKIP))
            self.save()
        self.stop()
        g = self.gpus()
        ecc = [x for x, y in zip(g, self.info["gpus"]) if x["ecc.errors.uncorrected.volatile.total"] != y["ecc.errors.uncorrected.volatile.total"]]
        st = FAIL if ecc or len(g) < 2 else PASS
        self.info["gpus_after"] = g
        self.results.append({"name": "cards-afterwards", "part": "engine", "status": st, "seconds": 0, "known": [], "log_sha256": None,
                             "failed": [f"card {x['index']}: new memory errors" for x in ecc] + ([] if len(g) > 1 else ["a card is gone"]),
                             "note": "no new memory errors; " + ", ".join(f"{x['temperature.gpu']} C" for x in g)})
        return self.finish(self.save(final=True))

    @staticmethod
    def group(tests, i):
        """The tests that use the server that test i starts."""
        v = []
        for t in tests[i + 1:]:
            if "-start" in t["name"] or t["part"] not in ("server", "speed"):
                break
            v.append(t)
        return v

    def finish(self, r):
        md = markdown(r)
        with open(os.path.join(self.out, "report.md"), "w", encoding="utf-8") as f:
            f.write(md)
        gpu = re.sub(r"[^A-Za-z0-9]+", "-", r["gpus"][0]["name"]).strip("-")
        tar = os.path.join(os.path.dirname(self.out), f"full-test-{gpu}-{time.strftime('%Y%m%d-%H%M')}.tar.gz")
        pack(self.out, tar)
        bad = [x for x in r["results"] if x["status"] == FAIL]
        skipped = [x for x in r["results"] if x["status"] == SKIP]
        n = sum(x["status"] in (PASS, KNOWN) for x in r["results"])
        tail = [f"report: {os.path.relpath(os.path.join(self.out, 'report.md'), os.getcwd())}", f"send this file: {os.path.relpath(tar, os.getcwd())}"]
        if bad:
            banner(f"{len(bad)} OF {len(r['results'])} TESTS FAILED: this port is NOT ready", [f"{x['name']}: {(x['failed'] or [''])[0][:140]}" for x in bad] + tail)
        elif r["verdict"] != PASS:
            banner(f"INCOMPLETE: {n} tests passed, but not everything was run", [f"{x['name']}: {x['failed'][0]}" for x in skipped] + (["only some parts were asked for"] if self.partial else []) + tail, SKIP)
        else:
            banner(f"ALL {n} TESTS PASSED in {human(r['seconds'])}", tail + ["next: the comparison with a P100's report of the same model files (compare)"], PASS)
        return {PASS: 0, FAIL: 1}.get(r["verdict"], 2)


# ---------------------------------------------------------------- the reports

def markdown(r):
    n = {s: sum(x["status"] == s for x in r["results"]) for s in (PASS, KNOWN, FAIL, SKIP)}
    v = {PASS: "PASSED", FAIL: "FAILED"}.get(r["verdict"], r["verdict"])
    o = [f"# Full test of Project Neo: {v}", "", f"{n[PASS]} passed, **{n[FAIL]} failed**, {n[KNOWN]} with known misses only, {n[SKIP]} not run. {human(r['seconds'])}, started {r['started']}.", ""]
    bad = [x for x in r["results"] if x["status"] == FAIL]
    if bad:
        o += ["## Failures", ""]
        for x in bad:
            o += [f"### {x['name']}", ""] + [f"- `{y[:300]}`" for y in x["failed"]] + [f"- log: `logs/{x['name']}.log`", ""]
    if n[SKIP]:
        o += ["## Not run", ""] + [f"- {x['name']}: {'; '.join(x['failed'])}" for x in r["results"] if x["status"] == SKIP] + [""]
    if n[KNOWN]:
        o += ["## Known misses", "", "These also happen on the P100; they judge the model's wording.", ""] + [f"- {x['name']}: {why}" for x in r["results"] for _, why in x["known"]] + [""]
    o += ["## What was tested", "", "| | |", "| --- | --- |", f"| version | {r['version']}, commit `{r['commit'][:12] or 'unknown'}`, {len(r['changed_files'])} files changed and not committed |"]
    o += [f"| card {g['index']} | {g['name']}, driver {g['driver_version']}, {g['power.limit']} W, {g['clocks.max.sm']} MHz, PCIe {g['pcie.link.gen.current']} x{g['pcie.link.width.current']}, ECC {g['ecc.mode.current']} |" for g in r["gpus"]]
    o += [f"| computer | {r['cpu']}, {r['memory_gb']} GB, Linux {r['kernel']}; n-gram table from {'memory' if r['settings']['ngram'] == 'ram' else 'the drive'} |"]
    o += [f"| model, {'one card' if k == 'one' else 'two cards' if k == 'two' else k} | {f['file']}, `{f['sha256'][:16]}` |" for k, v in r["models"].items() for f in v]
    o += [f"| libneo.so | `{r['build']['libneo.so'][:16]}` |", f"| the tests | `{r['tests_sha256'][:16]}` |", ""]
    for part in PARTS:
        rows = [x for x in r["results"] if x["part"] == part]
        if rows:
            o += [f"## {part.capitalize()}", "", "| test | | time | |", "| --- | --- | ---: | --- |"]
            o += [f"| {x['name']} | {'**FAIL**' if x['status'] == FAIL else x['status']}{' (earlier run)' if x.get('resumed') else ''} | {human(x['seconds'])} | {(x['note'] or '').replace('|', '/')} |" for x in rows] + [""]
    for m in ("one", "two"):
        s = {**r["values"].get(f"{m}-speed", {}), **r["values"].get(f"{m}-alone", {})}
        if s:
            o += [f"## Speed, {'one card' if m == 'one' else 'two linked cards'}", "", "| tokens per second | |", "| --- | ---: |"] + [f"| {k} | {x:,.1f} |" for k, x in s.items()] + [""]
    return "\n".join(o)


def pack(folder, tar):
    """The reports and logs in one file, without this computer's name, user and folders."""
    hide = [(os.path.realpath(ROOT), "<neo>"), (ROOT, "<neo>"), (os.path.expanduser("~"), "~"), (os.uname().nodename, "<host>")]
    user = os.environ.get("USER") or ""
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(tar, "w:gz") as t:
            for d, _, fs in os.walk(folder):
                for f in sorted(fs):
                    if not f.endswith((".log", ".json", ".md")):
                        continue
                    with open(os.path.join(d, f), encoding="utf-8", errors="replace") as h:
                        s = h.read()
                    for a, b in hide:
                        if len(a) > 2:
                            s = s.replace(a, b)
                    s = re.sub(r"(/home|/media|/run/media)/[^/\s\"']+", r"\1/<user>", s)
                    if len(user) > 3:
                        s = re.sub(rf"\b{re.escape(user)}\b", "<user>", s)
                    p = os.path.join(tmp, "x")
                    with open(p, "w", encoding="utf-8") as h:
                        h.write(s)
                    t.add(p, os.path.join("full-test", os.path.relpath(os.path.join(d, f), folder)), filter=lambda i: (setattr(i, "uname", ""), setattr(i, "gname", ""), setattr(i, "uid", 0), setattr(i, "gid", 0), i)[-1])


def read_report(p):
    if p.endswith(".gz"):
        with tarfile.open(p) as t:
            return json.load(t.extractfile("full-test/report.json"))  # read, never unpacked
    with open(os.path.join(p, "report.json") if os.path.isdir(p) else p, encoding="utf-8") as f:
        return json.load(f)


def compare(a, b, out=""):
    """a: the port's report, b: the reference's."""
    rows, L = [], LIMITS

    def row(what, ok, x, y, note=""):
        rows.append((what, ok, str(x), str(y), note))
    names = [r["gpus"][0]["name"] for r in (a, b)]
    same_card = names[0] == names[1]
    for r, who in ((a, "port"), (b, "reference")):
        row(f"the {who}'s own report", r["verdict"] == PASS, r["verdict"], "", ", ".join(x["name"] for x in r["results"] if x["status"] == FAIL))
    row("the same tests", a["tests_sha256"] == b["tests_sha256"], a["tests_sha256"][:12], b["tests_sha256"][:12], "the port changed a test or a text" if a["tests_sha256"] != b["tests_sha256"] else "")
    row("the same script", a["script_sha256"] == b["script_sha256"], a["script_sha256"][:12], b["script_sha256"][:12])
    row("the same limits", a["limits"] == b["limits"] == L, "", "")
    row("everything committed", not a["changed_files"], f"{len(a['changed_files'])} files not", "", ", ".join(a["changed_files"][:5]))
    have = [x["name"] for x in b["results"] if x["status"] in (PASS, KNOWN)]
    mine = {x["name"]: x["status"] for x in a["results"]}
    gone = [x for x in have if x not in mine]
    row("every test of the reference was run", not gone, f"{len(have) - len(gone)}", len(have), ", ".join(gone[:6]))
    more = [x["name"] for x in a["results"] if x["status"] == KNOWN and next((y["status"] for y in b["results"] if y["name"] == x["name"]), None) == PASS]
    row("known misses that the reference does not have", True, len(more), "", (", ".join(more) + ": read these logs") if more else "")
    for m, label in (("one", "one card"), ("two", "two cards")):
        x, y = ([f["sha256"] for f in r["models"].get(m, [])] for r in (a, b))
        ok = bool(x) and x == y
        row(f"the same model file, {label}", ok, a["models"].get(m, [{"file": "none"}])[0]["file"][-40:], b["models"].get(m, [{"file": "none"}])[0]["file"][-40:],
            "" if ok else "the accuracy cannot be compared")
        if not ok:
            continue
        for k in (f"{m}-logits",) + (("one-model-one-or-two-cards",) if m == "one" else ()):
            p, q = a["values"].get(k), b["values"].get(k)
            if not p or not q:
                row(k, False, "measured" if p else "missing", "measured" if q else "missing")
                continue
            d = distance(q, p)
            row(k, d["same_bits"] if same_card else close_enough(d), p["sha256"][:12], q["sha256"][:12], show_distance(d) + (" (must be the same bits)" if same_card else ""))
        p, q = (r["values"].get(f"{m}-lengths") for r in (a, b))
        row(f"{m}-lengths", bool(p and q) and (p == q or not same_card), (p or "missing")[:12], (q or "missing")[:12], "" if same_card else "(the bits are not compared between different cards)")
        for k in sorted(k for k in set(a["values"]) | set(b["values"]) if k.startswith(f"{m}-ppl-")):
            p, q = a["values"].get(k), b["values"].get(k)
            if p is None or q is None:
                row(k, False, p, q, "missing")
                continue
            d = 100 * (p / q - 1)
            row(k, p == q if same_card else abs(d) <= L["ppl_percent"], p, q, f"{d:+.2f}%")
        p, q = (r["values"].get(f"{m}-known-answers") for r in (a, b))
        if p and q:
            row(f"{m}-known-answers", p["right"] >= q["right"] - L["known_answers_less"], f"{p['right']} of {p['of']}", f"{q['right']} of {q['of']}")
        else:
            row(f"{m}-known-answers", False, "", "", "missing")
        p, q = ({**r["values"].get(f"{m}-speed", {}), **r["values"].get(f"{m}-alone", {})} for r in (a, b))
        for k in q:
            if k not in p:
                row(f"{label}: {k}", False, "missing", q[k])
                continue
            d = 100 * (p[k] / q[k] - 1) if q[k] else 0
            row(f"{label}: {k}", not same_card or d >= L["speed_percent"], f"{p[k]:,.0f}", f"{q[k]:,.0f}", f"{d:+.0f}% tokens/s" + ("" if same_card else " (not judged)"))
    bad = [r for r in rows if not r[1]]
    md = [f"# {'ACCEPTED' if not bad else 'NOT ACCEPTED'}: {names[0]} against {names[1]}", "",
          (f"{len(rows)} points agree." if not bad else f"**{len(bad)} of {len(rows)} points do not agree:** " + "; ".join(r[0] for r in bad)), "",
          "Same kind of card: the bits must be the same." if same_card else f"Different cards: perplexity within {L['ppl_percent']}%, {L['top1_percent']:.0f}% the same first choice, mean KL to {L['kl_mean']}.", "",
          "| | | port | reference | |", "| --- | --- | ---: | ---: | --- |"]
    md += [f"| {w} | {'ok' if ok else '**NO**'} | {x} | {y} | {n} |" for w, ok, x, y, n in rows]
    for w, ok, x, y, n in rows:
        say(f"{paint(' ok ', PASS) if ok else paint(' NO ', FAIL)} {w:44s} {x:>24s} {y:>24s}  {n}")
    if out:
        with open(out, "w", encoding="utf-8") as f:
            f.write("\n".join(md) + "\n")
    banner("ACCEPTED: the port agrees with the reference" if not bad else f"NOT ACCEPTED: {len(bad)} of {len(rows)} points do not agree", [f"{r[0]}: {r[4] or r[2]}"[:150] for r in bad], FAIL if bad else PASS)
    return 1 if bad else 0


# ---------------------------------------------------------------- does it notice failures?

def slower_than(old, info, name, values):
    card = lambda x: [(g["name"], round(float(g["power.limit"]))) for g in x["gpus"]][:2 if name.startswith("two") else 1]  # noqa: E731
    model = lambda x: [f["sha256"] for f in x["models"].get(name[:3], [])]  # noqa: E731
    if card(old) != card(info) or not model(old) or model(old) != model(info):
        return []
    was = old["values"].get(name, {})
    return [f"{k}: {x:,.1f} tokens/s, {old['version']} had {was[k]:,.1f} ({100 * (x / was[k] - 1):+.1f}%)" for k, x in values.items() if was.get(k) and 100 * (x / was[k] - 1) < LIMITS["release_percent"]]


def keep_speed(report, out):
    """After a release's own run: its speeds are what the next version is judged by."""
    values = {k: v for k, v in report["values"].items() if k.endswith(("-speed", "-alone"))}
    if not values:
        raise SystemExit("this report has no speed part")
    d = {"version": report["version"], "gpus": [{k: g[k] for k in ("name", "power.limit")} for g in report["gpus"]], "models": report["models"], "values": values}
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(d, f, indent=1)
    say(f"{out}: the speeds of {d['version']}")
    return 0


def selftest():
    bad = 0

    def ok(c, what):
        nonlocal bad
        bad += not c
        say(("ok    " if c else "FAIL  ") + what)
    ok(judge("one-api", 0, "ok   a\nall good")[0] == PASS, "a test that passes")
    ok(judge("one-api", 1, "ok   a\nFAIL  b  wrong")[:2] == (FAIL, ["FAIL  b  wrong"]), "a check that fails")
    ok(judge("one-api", 0, "FAIL  b")[0] == FAIL, "a test that says FAIL but ends with 0")
    ok(judge("one-snapshots", 1, "a: read 5 of 9 tokens, from scratch 9: DIFFERENT (400 tokens)")[0] == FAIL, "an answer that differs")
    ok(judge("one-snapshots", 0, "a: read 5 of 9 tokens, from scratch 9: DIFFERENT (400 tokens)")[0] == FAIL, "an answer that differs, but the test ends with 0")
    ok(judge("one-slots-exact", -11, "ok")[0] == FAIL, "a crash")
    ok(judge("one-slots-exact", None, "ok")[1] == ["ran out of time"], "a test that hangs")
    k = "FAIL  control tokens in the assistant's own history 'x'"
    ok(judge("two-special", 1, k + "\n1 FAILED")[0] == KNOWN, "a known miss alone")
    ok(judge("two-special", 1, k + "\nFAIL  another\n2 FAILED")[0] == FAIL, "a known miss with a new one")
    ok(judge("two-api", 1, k)[0] == FAIL, "a known miss, but in another test")
    ok(judge("two-special", -6, k)[0] == FAIL, "a known miss, then a crash")
    ok(judge("two-special", 1, k + "\nTraceback (most recent call last):")[0] == FAIL, "a known miss, then an exception")
    def like(power=175, sha="a", v=100.0):
        return {"version": "1", "gpus": [{"name": "P", "power.limit": power}] * 2, "models": {"one": [{"sha256": sha}]}, "values": {"one-alone": {"w": v}}}
    ok(len(slower_than(like(), like(), "one-alone", {"w": 93.0})) == 1, "slower than the last release")
    ok(not slower_than(like(), like(), "one-alone", {"w": 95.0}), "as fast as the last release, but for noise")
    ok(not slower_than(like(), like(power=250), "one-alone", {"w": 50.0}) and not slower_than(like(), like(sha="b"), "one-alone", {"w": 50.0}), "another card or model file: not judged")
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x.f32")

        def write(f):
            with open(p, "wb") as h:
                for r in range(3):
                    a = array.array("f", bytes(4 * VOCAB))
                    for i in range(40):
                        a[1000 * i + r] = f(r, i)
                    a.tofile(h)
            return digest(p)
        a = write(lambda r, i: 20 - i)
        b = write(lambda r, i: 20 - i + 1e-3 * (i % 3))
        c = write(lambda r, i: 20 - (i ^ 1))
        ok(distance(a, a)["same_bits"] and distance(a, a)["kl_max"] < 1e-9, "the same logits")
        ok(not distance(a, b)["same_bits"] and close_enough(distance(a, b)), f"rounding differences are allowed: {show_distance(distance(a, b))}")
        ok(not close_enough(distance(a, c)), f"wrong logits are not: {show_distance(distance(a, c))}")
        try:
            write(lambda r, i: float("nan"))
            ok(False, "logits that are not numbers")
        except ValueError:
            ok(True, "logits that are not numbers")
        g = [{"name": "Card A", "index": "0"}]
        rep = lambda **k: dict({"verdict": PASS, "gpus": g, "tests_sha256": "t", "script_sha256": "s", "limits": LIMITS, "changed_files": [], "results": [{"name": "x", "status": PASS}],  # noqa: E731
                                "models": {m: [{"file": m, "sha256": m}] for m in ("one", "two")},
                                "values": {"one-logits": a, "two-logits": a, "one-model-one-or-two-cards": a, "one-ppl-a": 2.0, "two-ppl-a": 2.0, "one-lengths": "h", "two-lengths": "h", "one-known-answers": {"right": 28, "of": 30},
                                           "two-known-answers": {"right": 28, "of": 30}}}, **k)
        base, B = rep(), [{"name": "Card B", "index": "0"}]
        val = lambda **k: dict(base["values"], **{x.replace("_", "-"): y for x, y in k.items()})  # noqa: E731
        quiet = open(os.devnull, "w")
        for what, r, want in (("the same report", base, 0), ("another card, rounding differences", rep(gpus=B, values=val(one_logits=b)), 0),
                              ("the same card, rounding differences", rep(values=val(one_logits=b)), 1), ("another card, wrong logits", rep(gpus=B, values=val(two_logits=c)), 1),
                              ("perplexity 1% off", rep(gpus=B, values=val(one_ppl_a=2.02)), 1), ("other results for some prompt length", rep(values=val(two_lengths="i")), 1), ("the lengths not tried", rep(gpus=B, values={k: v for k, v in base["values"].items() if k != "one-lengths"}), 1),
                              ("a perplexity missing", rep(gpus=B, values={k: v for k, v in base["values"].items() if k != "two-ppl-a"}), 1),
                              ("five fewer known answers", rep(gpus=B, values=val(two_known_answers={"right": 23, "of": 30})), 1), ("another model file", rep(models={}), 1),
                              ("a changed test", rep(tests_sha256="u"), 1), ("a test left out", rep(results=[]), 1), ("a failed report", rep(verdict=FAIL), 1),
                              ("changes that are not committed", rep(changed_files=["a"]), 1)):
            keep, sys.stdout = sys.stdout, quiet
            try:
                got = compare(r, base)
            finally:
                sys.stdout = keep
            ok(got == want, f"compare: {what}: {'accepted' if want == 0 else 'not accepted'}")
    banner("THE SCRIPT ITSELF IS BROKEN" if bad else "the script notices what it should", [], FAIL if bad else PASS)
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--one", default="", help="the model for one card: IQ3_XXS, its first file")
    r.add_argument("--two", default="", help="the model for two linked cards: UD-Q4_K_XL by Unsloth, its first file")
    r.add_argument("--mmproj", default="", help="the image projector")
    r.add_argument("--cards", default="0,1", help="two cards, as nvidia-smi numbers them")
    r.add_argument("--build", default=os.path.join(ROOT, "engine", "build"))
    r.add_argument("--out", default=os.path.join(os.getcwd(), "full-test"))
    r.add_argument("--python", default="", help="the Python with the server's packages (default: the one ./neo setup made)")
    r.add_argument("--sdk-python", default="", help="a Python with openai, anthropic and pydantic")
    r.add_argument("--port", type=int, default=8197)
    r.add_argument("--ngram", default="auto", choices=["auto", "ram", "ssd"], help="where the n-gram table is read from (auto: memory if it fits)")
    r.add_argument("--memory", type=float, default=0, help="GB of memory to reckon with, if less than the computer has")
    r.add_argument("--faster", type=float, default=1.65, help="how much faster than P100s the cards are, for the time estimate (V100: 1.65)")
    r.add_argument("--keep", default="", help="NEO_* variables to pass on, with commas; all others are removed, so that the defaults are tested")
    r.add_argument("--only", default="")
    r.add_argument("--resume", action="store_true")
    r.add_argument("--estimate", action="store_true")
    r.add_argument("--yes", action="store_true", help="start without asking")
    c = sub.add_parser("compare")
    c.add_argument("port")
    c.add_argument("reference")
    c.add_argument("--out", default="")
    k = sub.add_parser("keep-speed", help="a release's report: its speeds are what later versions are judged by (tests/speed_release.json)")
    k.add_argument("report")
    sub.add_parser("selftest")
    a = ap.parse_args()
    if a.cmd == "selftest":
        return selftest()
    if a.cmd == "keep-speed":
        return keep_speed(read_report(a.report), os.path.join(ROOT, "tests", "speed_release.json"))
    if a.cmd == "compare":
        return compare(read_report(a.port), read_report(a.reference), a.out)
    a.keep = [x for x in a.keep.split(",") if x]
    for k in ("one", "two", "mmproj"):
        if getattr(a, k):
            setattr(a, k, os.path.abspath(getattr(a, k)))
    sys.path.insert(0, HERE)
    k = Check(a)
    try:
        return k.run()
    except KeyboardInterrupt:
        banner("STOPPED", ["go on later with the same command and --resume"], SKIP)
        return 2
    finally:
        k.stop()
        if k.child:
            k.kill(k.child)


if __name__ == "__main__":
    sys.exit(main())
