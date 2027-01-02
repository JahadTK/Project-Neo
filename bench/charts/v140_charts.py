r"""Project Neo 1.4.0's charts, drawn from bench/results-1.4.0 (bench/matrix.py; 2 Jan 2027) with v100_charts.py's drawings.

    python bench/charts/v140_charts.py [onecard models context writing balance engines llama cover]        (into docs/images, or NEO_CHART_OUT if set)

"onecard" is new: one card before and after. The chart of several cards with a copy each stays 1.2.0's.
Needs Pillow and the Windows fonts bench_themes.py names (or BENCH_FONTS).
"""

import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import v100_charts as v  # noqa: E402
import v120_charts as w  # noqa: E402  (its three cards with a copy each, which the cover shows)

draw0 = w.draw0
NEW, OLD, OLDER = (os.path.join(HERE, "..", f"results-{x}") for x in ("1.4.0", "1.3.0", "1.2.0"))

AGAIN = set()


def load(name, where=NEW):
    if where == NEW and not os.path.exists(os.path.join(NEW, name + ".json")):  # the small files with two conversations at once: not measured again
        AGAIN.add(name.split("-")[0])
        where = OLDER
    with open(os.path.join(where, name + ".json"), encoding="utf-8") as f:
        return json.load(f)


def client(setup, where=NEW):
    """Of the two rounds, reading is the first one's (the second finds the prompt already read), writing the second one's (the n-gram table is then in memory)."""
    a, b = load(setup + "-one", where)["client"]
    return dict(b, **{"long read": a["long read"]})


v.load, v.client, v.against = load, client, lambda which: []
v.MODEL = [("q4", "Q4_K_XL"), ("ista", "IQ3_XXS"), ("swift", "Swift IQ3_XXS"), ("iq2s", "IQ2_S")]
DATE = {"24 Dec 2026": "2 Jan 2027", "Version 1.0.0": "Version 1.4.0", "Project Neo 1.0.0": "Project Neo 1.4.0", "With 13K to 17K tokens of context": "With 12K to 19K tokens of context",
        "at 14K tokens of context": "at 19K tokens of context (1.2.0: 13K)"}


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
    """A setup that was not measured again carries 1.2.0 in the legend."""
    spec = new(spec)
    setup = {"IQ3_XXS, two cards as one": "ista_0+1", "IQ3_XXS, one card": "ista_0"}
    for k, label in spec["legend"].items():
        if setup.get(label) in AGAIN:
            spec["legend"][k] = label + " (1.2.0)"
    AGAIN.clear()
    draw0(spec, name)


v.draw = draw
v.COVER = "Version 1.4.0, 2 Jan 2027, stock clocks, 175 W. Three cards: 1.2.0."


def onecard():
    """One card, before and after: each row with its change."""
    s = [("q4", "Q4_K_XL", OLD), ("ista", "IQ3_XXS", OLD), ("swift", "Swift IQ3_XXS", OLDER), ("iq2s", "IQ2_S", OLD)]
    n, o = {m: client(m + "_0") for m, _, _ in s}, {m: client(m + "_0", w) for m, _, w in s}
    rows = lambda k: [{"label": l, "sub": (lambda c: "about even" if abs(c) < .5 else f"{c:+.0f}%")(n[m][k] / o[m][k] * 100 - 100) + (" against 1.2.0" if w == OLDER else ""), "values": [["a", n[m][k]], ["b", o[m][k]]]} for m, l, w in s]
    draw({"title": "One Tesla P100: 1.4.0 against 1.3.0", "subtitle": "Qwen4-35B-A3B in four files, one conversation, the whole model on one 16 GB card (Q4_K_XL: partly in system memory)",
          "sections": [{"name": "Writing fresh text", "unit": "tokens / s", "rows": rows("fresh")}, {"name": "Writing after a 39K-token prompt", "unit": "tokens / s", "rows": rows("long, write")},
                       {"name": "Editing a code file", "unit": "tokens / s", "rows": rows("edit py")}, {"name": "Reading a 39K-token prompt", "unit": "tokens / s", "rows": rows("long read")}],
          "legend": {"a": "Project Neo 1.4.0", "b": "1.3.0 (Swift: 1.2.0)"},
          "details": [["Card", "Tesla P100-PCIE-16GB, x16"], ["Clocks / power", "stock 1328 MHz, 175 W limit"], ["Conversations", "one at a time (slots = 1)"], ["Context", "64K, int8 K/V"], ["Drafting", "MTP + lookup, checked by the model"],
                      ["Benchmark", "Scream-P100's bench.py, greedy"], ["System RAM", "92 GB, n-gram table in memory"], ["Runs", "one of each, 31 Dec and 2 Jan"]],
          "notes": [v.MACHINE + " 2 Jan 2027.", "Reading uses the same kernels as 1.3.0."]}, "neo-one-card.png")


def engines():
    neo = client("q4_0+1")
    with open(os.path.join(OLD, "pair-benchmark.txt"), encoding="utf-8") as f:
        x = {k: float(n) for k, n in re.findall(r"^404 Engine 1.1 (fresh|edit py|edit md|long read|long, write) ([\d.]+)", f.read(), re.M)}

    def says(k):
        r = neo[k] / x[k]
        return "about even" if abs(r - 1) < .02 else f"Neo {r:.2f}x" if r > 1 else f"404 {1 / r:.2f}x"
    row = lambda k, l, s: {"label": l, "sub": f"{s} · {says(k)}", "values": [["a", neo[k]], ["b", x[k]]]}
    draw({"title": "Qwen4-35B-A3B on two Tesla P100s", "subtitle": "Project Neo against 404 Engine on the same two cards, with the same model file",
          "sections": [{"name": "Writing", "unit": "tokens / s", "rows": [row(*t) for t in v.WHAT]}, {"name": "Reading", "unit": "tokens / s", "rows": [row("long read", "A 39K-token prompt", "read rate")]}],
          "legend": {"a": "Project Neo 1.4.0, 2 cards", "b": "404 Engine 1.1, 2 cards"},
          "details": [["Model", "Unsloth UD-Q4_K_XL, 24.7 GB"], ["Clocks / power", "stock 1328 MHz, 175 W limit"], ["Drafting", "on in both, checked by the model"], ["Conversations", "one at a time"], ["Context", "64K"],
                      ["Benchmark", "Scream-P100's bench.py"], ["Runs", "one each"], ["404 Engine", "1.1 (16c75cb), measured 31 Dec 2026"]],
          "notes": [v.MACHINE + " 2 Jan 2027.", "404 Engine: its own two-card profile, measured two days earlier. Greedy answers. Newer versions may be faster."]}, "neo-vs-2card.png")


if __name__ == "__main__":
    ALL = {"onecard": onecard, "models": v.models, "context": v.context, "writing": v.writing, "balance": v.balance, "engines": engines, "llama": v.llama, "cover": v.cover}
    for name in sys.argv[1:] or ALL:
        ALL[name]()
