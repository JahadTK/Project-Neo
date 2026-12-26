r"""Project Neo 1.2.0's charts, drawn from bench/results-1.2.0 (bench/matrix.py, bench/cards.py; 26 Dec 2026) with v100_charts.py's drawings.

    python bench/charts/v120_charts.py [models context writing balance engines llama scaling cover]        (into docs/images, or NEO_CHART_OUT if set)

The figures of the other engines are those of 1.0.0's charts, with their dates. Needs Pillow and the Windows fonts bench_themes.py names (or BENCH_FONTS).
"""

import json
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import v100_charts as v  # noqa: E402

v.RES = os.path.join(HERE, "..", "results-1.2.0")
v.MODEL = [("q4", "Q4_K_XL"), ("ista", "IQ3_XXS"), ("iq2s", "IQ2_S")]
v.against = lambda which: []  # 1.0.0's three runs against 0.11.1
load0 = v.load


def load(name):
    """A result file; of the two setups that were measured four times, the median of each figure."""
    x = load0(name)
    if name == "ista_0-one":
        runs = [x] + [load0(f"ista_0-one-{r}") for r in (2, 3, 4)]
        x["client"] = [{k: statistics.median(r["client"][i][k] for r in runs) for k in x["client"][i]} for i in range(2)]
        for i, t in enumerate(x["reads"]):
            t["prompt_tok_s"] = statistics.median(r["reads"][i]["prompt_tok_s"] for r in runs)
    if name == "q4_0+1-one":  # and three runs in pair-benchmark-exact.txt ("new7": 1.2.0's steps); the one answer after the long read varies the most
        with open(os.path.join(v.RES, "pair-benchmark-exact.txt"), encoding="utf-8") as f:
            runs = [{k: float(n) for k, n in re.findall(r"(fresh|edit py|edit md|long read|long, write) ([\d.]+)", ln)} for ln in f if ln.startswith("new7")]
        assert len(runs) == 3
        a, b = x["client"]
        a["long read"] = statistics.median([a["long read"]] + [r["long read"] for r in runs])
        for k in ("fresh", "edit py", "edit md", "long, write"):
            b[k] = statistics.median([b[k]] + [r[k] for r in runs])
    return x


v.load = load
DATE = {"24 Dec 2026": "26 Dec 2026", "Version 1.0.0": "Version 1.2.0", "Project Neo 1.0.0": "Project Neo 1.2.0", "Four builds": "Three builds", "ISTA-DASLab, UkisAI (Swift)": "ISTA-DASLab"}


def new(x):
    """A chart's description with this version's name and date."""
    if isinstance(x, dict):
        return {k: new(y) for k, y in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(new(y) for y in x)
    if isinstance(x, str):
        for a, b in DATE.items():
            x = x.replace(a, b)
    return x


draw0 = v.draw
v.COVER = new(v.COVER)
v.draw = lambda spec, name: draw0(new(spec), name)


def cards(case):
    """bench/cards.py was run once for each number of cards."""
    out = []
    for n in (1, 2, 3):
        with open(os.path.join(v.RES, f"cards{n}-{case}.json"), encoding="utf-8") as f:
            x = json.load(f)["summary"]
        out.append((n, x.get("decode_per_request") or x.get("read_per_prompt"), x.get("sum_decode") or x.get("sum_read")))
    return out


v.cards = cards


def scaling():
    def rows(case):
        c, what = cards(case), "prompt" if case == "read" else "conversation"
        return [{"label": f"{n} card{'s' if n > 1 else ''}, {n} {what}{'s' if n > 1 else ''} at once", "sub": f"{t / c[0][2]:.2f}x one card", "values": [["a", e], ["b", t]]} for n, e, t in c]
    v.draw({"title": "Copies of one model: the cards add up", "subtitle": "IQ3_XXS with a complete copy on each card, so every answer and every prompt keeps its speed",
            "sections": [{"name": "Fresh text, greedy", "unit": "tokens / s", "rows": rows("fresh")}, {"name": "Reading a fresh 60K-token prompt on every card", "unit": "tokens / s", "rows": rows("read")}],
            "legend": {"a": "rate of each conversation or prompt", "b": "sum of the rates, all cards together"},
            "details": [["Version", "Project Neo 1.2.0"], ["Cards", "Tesla P100-PCIE-16GB, x16 / x16 / x8"], ["Context", "64K per card, int8 K/V"], ["Writing rate", "tokens / time writing them"],
                        ["Reading rate", "tokens / time reading them"], ["Sum", "tokens / common window"]],
            "notes": [v.MACHINE + " 26 Dec 2026.", "The common window runs from the last card's start to the first one's end: all cards are writing in it, or all are reading, never both."]}, "neo-unity-scaling.png")


if __name__ == "__main__":
    ALL = {"models": v.models, "context": v.context, "writing": v.writing, "balance": v.balance, "engines": v.engines, "llama": v.llama, "scaling": scaling, "cover": v.cover}
    for name in sys.argv[1:] or ALL:
        ALL[name]()
