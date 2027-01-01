r"""Project Neo 1.3.0's charts, drawn from bench/results-1.3.0 (bench/matrix.py; 31 Dec 2026) with v100_charts.py's drawings.

    python bench/charts/v130_charts.py [models context writing balance engines llama cover]        (into docs/images, or NEO_CHART_OUT if set)

What was not measured again is read from bench/results-1.2.0, and the chart says so. The chart of several cards with a copy each stays 1.2.0's.
Needs Pillow and the Windows fonts bench_themes.py names (or BENCH_FONTS).
"""

import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import v100_charts as v  # noqa: E402
import v120_charts as w  # noqa: E402  (its results for what was not measured again)

NEW, old_load = os.path.join(HERE, "..", "results-1.3.0"), w.load
v.MODEL = [("q4", "Q4_K_XL"), ("ista", "IQ3_XXS"), ("iq2s", "IQ2_S")]
OLD = set()


def load(name):
    p = os.path.join(NEW, name + ".json")
    if not os.path.exists(p):
        OLD.add(name)
        return old_load(name)
    with open(p, encoding="utf-8") as f:
        return json.load(f)


client0 = v.client


def client(setup):
    """As before; of the pair with Q4_K_XL the mean of three runs, one of them by itself (pair-benchmark.txt)."""
    c = client0(setup)
    if setup == "q4_0+1":
        a, b = load(setup + "-one")["client"]
        with open(os.path.join(NEW, "pair-benchmark.txt"), encoding="utf-8") as f:
            one = {k: float(n) for k, n in re.findall(r"^Neo 1.3.0 (fresh|edit py|edit md|long read|long, write) ([\d.]+)", f.read(), re.M)}
        c = {k: v.mean([a[k], b[k], one[k]]) for k in a}
    return c


v.load, v.client, v.against = load, client, lambda which: []
DATE = {"24 Dec 2026": "31 Dec 2026", "Version 1.0.0": "Version 1.3.0", "Project Neo 1.0.0": "Project Neo 1.3.0", "Four builds": "Three builds", "ISTA-DASLab, UkisAI (Swift)": "ISTA-DASLab",
        "With 13K to 17K tokens of context": "With 12K to 19K tokens of context", "at 14K tokens of context": "at 19K tokens of context (1.2.0: 13K)"}


def new(x):
    if isinstance(x, dict):
        return {k: new(y) for k, y in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(new(y) for y in x)
    if isinstance(x, str):
        for a, b in DATE.items():
            x = x.replace(a, b)
    return x


def draw(spec, name):
    """The series of a setup that was not measured again carry 1.2.0 in the legend."""
    spec = new(spec)
    setup = {"IQ3_XXS, two cards as one": "ista_0+1", "IQ3_XXS, one card": "ista_0", "Q4_K_XL, two cards as one": "q4_0+1"}
    for k, label in spec["legend"].items():
        if label in setup and any(o.startswith(setup[label] + "-") for o in OLD):
            spec["legend"][k] = label + " (1.2.0)"
    OLD.clear()
    draw0(spec, name)


draw0 = w.draw0
v.draw, v.COVER = draw, new("Version 1.0.0, 24 Dec 2026, stock clocks, 175 W. Three cards: 1.2.0.")


def engines():
    neo = client("q4_0+1")
    with open(os.path.join(NEW, "pair-benchmark.txt"), encoding="utf-8") as f:
        x = {k: float(n) for k, n in re.findall(r"^404 Engine 1.1 (fresh|edit py|edit md|long read|long, write) ([\d.]+)", f.read(), re.M)}

    def says(k):
        r = neo[k] / x[k]
        return "about even" if abs(r - 1) < .02 else f"Neo {r:.2f}x" if r > 1 else f"404 {1 / r:.2f}x"
    row = lambda k, l, s: {"label": l, "sub": f"{s} · {says(k)}", "values": [["a", neo[k]], ["b", x[k]]]}
    draw({"title": "Qwen4-35B-A3B on two Tesla P100s", "subtitle": "Project Neo against 404 Engine on the same two cards, with the same model file",
          "sections": [{"name": "Writing", "unit": "tokens / s", "rows": [row(*t) for t in v.WHAT]}, {"name": "Reading", "unit": "tokens / s", "rows": [row("long read", "A 39K-token prompt", "read rate")]}],
          "legend": {"a": "Project Neo 1.3.0, 2 cards", "b": "404 Engine 1.1, 2 cards"},
          "details": [["Model", "Unsloth UD-Q4_K_XL, 24.7 GB"], ["Clocks / power", "stock 1328 MHz, 175 W limit"], ["Drafting", "on in both, checked by the model"], ["Conversations", "one at a time"], ["Context", "64K"],
                      ["Benchmark", "Scream-P100's bench.py"], ["Runs", "Neo three (reading two), 404 one"], ["404 Engine", "1.1 (16c75cb), measured 31 Dec 2026"]],
          "notes": [v.MACHINE + " 24 Dec 2026.", "404 Engine: its own two-card profile. Greedy answers. Newer versions may be faster."]}, "neo-vs-2card.png")


if __name__ == "__main__":
    ALL = {"models": v.models, "context": v.context, "writing": v.writing, "balance": v.balance, "engines": engines, "llama": v.llama, "cover": v.cover}
    for name in sys.argv[1:] or ALL:
        ALL[name]()
