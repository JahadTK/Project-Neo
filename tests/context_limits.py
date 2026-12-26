#!/usr/bin/env python3
"""context_limits.py: do the longest contexts that setup offers still load? For people who change the engine: more kernel code or a new buffer
takes memory of the card, and a table entry that is a few MiB too high makes an installation refuse to start.

Starts the server once for every entry of the tables in setup/neolib/fit.py (model, precision of the index, number of conversations), as an
installation does it, and notes whether it loads, what is left free, or which limit the engine names. Needs empty cards; about 20 seconds an entry.

  python3 tests/context_limits.py --python VENV/bin/python --lib engine/build/libneo.so --one IQ3_XXS.gguf [--iq2s IQ2_S.gguf]
                                  [--two Q4_K_XL.gguf] [--mmproj MMPROJ.gguf] [--cards 0,1] [--port 8197] [--only one,iq2s,small,pair,stream]

one, iq2s: a 16 GB card; small: the same card held to 12 GB; pair: two linked cards; stream: the large model on one card.
Exit code 0: everything loads. It stops only what it started.
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "setup"))
sys.dont_write_bytecode = True
from neolib import fit  # noqa: E402


def load(a, cards, model, bits, slots, ctx, vram, log):
    """(True, MiB left free), (False, the engine's limit) or (False, the last line of the log)."""
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=cards, NEO_KV_STREAM="1", NEO_NGRAM="ssd", NEO_NGRAM_WARM="0",
               NEO_PARK_GB="0", NEO_CALIBRATE="0", NEO_ARITH_PROBE="0", NEO_INDEX_BITS=bits, PYTHONDONTWRITEBYTECODE="1")
    draft = [f for f in os.listdir(os.path.join(ROOT, "engine", "data")) if "draft" in f]
    if draft:
        env.update(NEO_DRAFT_VOCAB="65536", NEO_DRAFT_SET=os.path.join(ROOT, "engine", "data", draft[0]))
    if vram:
        env["NEO_TEST_VRAM"] = str(vram)
    pair = "," in cards
    cmd = [a.python, "-B", os.path.join(ROOT, "server", "multi_gpu_server.py" if pair else "neo_server.py"), model] + (["--gpus", "0+1"] if pair else []) + [
        "--port", str(a.port), "--ctx", str(ctx), "--slots", str(slots), "--lib", os.path.abspath(a.lib)] + (["--mmproj", a.mmproj] if a.mmproj else [])
    with open(log, "w") as f:
        p = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
    end, got = time.time() + 400, None
    while time.time() < end and not got:
        time.sleep(0.4)
        s = open(log, errors="replace").read()
        m = re.search(r"(\d+) MiB of \d+ MiB left free", s)
        if m:
            got = True, int(m[1])
        elif p.poll() is not None or re.search(r"up to \d+ tokens|would fit|Traceback", s):
            time.sleep(1)
            s = open(log, errors="replace").read()
            m = re.search(r"up to (\d+) tokens", s) or re.search(r"context of (\d+) tokens would fit", s)
            got = False, int(m[1]) if m else (s.strip().splitlines() or ["no output"])[-1][:160]
    p.terminate()
    try:
        p.wait(60)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
    return got or (False, "no answer after 400 s")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--lib", default=os.path.join(ROOT, "engine", "build", "libneo.so"))
    for x in ("one", "iq2s", "two", "mmproj"):
        p.add_argument("--" + x)
    p.add_argument("--cards", default="0,1")
    p.add_argument("--port", type=int, default=8197)
    p.add_argument("--only", default="one,iq2s,small,pair,stream")
    a = p.parse_args()
    first = a.cards.split(",")[0]
    sets = {"one": (a.one, first, fit.MOST, 0), "iq2s": (a.iq2s, first, fit.MOST_OF["iq2s"], 0), "small": (a.one, first, fit.MOST_SMALL, 12190),
            "pair": (a.two, a.cards, fit.MOST_PAIR["q4"], 0), "stream": (a.two, first, fit.MOST_STREAM["q4"], 0)}
    bad = done = 0
    log = os.path.join(tempfile.mkdtemp(prefix="neo-limits-"), "server.log")
    for name in a.only.split(","):
        model, cards, table, vram = sets[name]
        if not model or (name == "pair" and "," not in cards):
            print(f"{name}: not run (no model or no second card given)")
            continue
        for bits in table:
            for n, ctx in table[bits].items():
                ok, x = load(a, cards, model, bits, n, ctx, vram, log)
                done, bad = done + 1, bad + (not ok)
                print(f"{'ok   ' if ok else 'FAIL '} {name}: {n} at once with {ctx} tokens each, {bits} bits: " + (
                    f"loads, {x} MiB left" if ok else f"does not load; the engine says {x}"), flush=True)
    print(f"{done} entries, {bad} too high" if bad else f"{done} entries, all load")
    return 1 if bad or not done else 0


if __name__ == "__main__":
    sys.exit(main())
