r"""Project Neo Unity release images: 1) the cover (docs/images/neo-unity-cover.png), 2) the speed breakdown on one card
against llama.cpp (neo-unity-speed.png), 3) how the cards add up (neo-unity-scaling.png), 4) a conversation moved between
cards (neo-unity-handover.png).

    python bench/charts/unity_charts.py          (writes into docs/images, or NEO_CHART_OUT if set)

Numbers: measured on Gup-Server, 3x P100, stock clocks, 12 Dec 2026; the one-card figures are the A/B against 0.4.0
(docs/UNITY-PLAN.md section 12). Needs Pillow and the Windows fonts Georgia and Consolas (or set BENCH_FONTS).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_themes as bt  # noqa: E402
import neo_cover as nc  # noqa: E402

OUT = os.environ.get("NEO_CHART_OUT", os.path.join(HERE, "..", "..", "docs", "images"))
os.makedirs(OUT, exist_ok=True)
LINK = "github.com/JahadTK/Project-Neo"

# Project Neo Unity 0.5.0 on one card: the A/B against 0.4.0, mean of two runs each (docs/UNITY-PLAN.md section 12)
neo = dict(fresh=101.1, py=157.7, md=164.5, read=919.7, write=86.7, p2k=854.5, p8k=918.3)
# llama.cpp d264076, same card and model file (8 Dec; bench.py; ctx_speed 2K/8K prompt)
llama = dict(fresh=44.4, py=57.7, md=62.0, read=395, write=33.1, p2k=522, p8k=506)

# How the cards add up, 320-token answers, 64K context, 12 Dec 2026. Each row says how many conversations ran at once,
# which is not the same as the number of cards: the point is throughput, so the 1-card row has several conversations
# queued on it, and the per-answer time shows the queueing.
#
# "together" is tokens divided by wall time, prompt reading included: an aggregate throughput, NOT the decode rate.
# The decode rate is what the server reports per request (timings.predicted_per_second, about 98 here) and what the
# speed chart advertises (bench.py fresh text, about 101). The two must not be mixed in one table.
scale = [
    dict(cards=1, conv=1, together=93.9, per=3.41, tok=98.4),
    dict(cards=1, conv=3, together=92.3, per=6.89, tok=98.1),
    dict(cards=2, conv=2, together=185.4, per=3.45, tok=97.8),
    dict(cards=3, conv=3, together=275.1, per=3.46, tok=98.0),
]
# one conversation on each of three cards: the cards add nothing to a single request, as expected
one_conv = [dict(cards=3, conv=1, together=93.3, per=3.43, tok=98.0)]
# more conversations than cards (6 at once), which makes them wait their turn
scale6 = [dict(cards=2, conv=6, together=180.7, per=6.96, tok=97.5),
          dict(cards=3, conv=6, together=271.9, per=5.27, tok=97.4)]
# a conversation parked on a busy card, continued on a free one (12 Dec 2026)
move = [dict(tokens=50000, ms=7.1), dict(tokens=250000, ms=35.4)]


def x(a, b):
    return f"{a / b:.1f}x"


# ---- 1) cover: the scaling story, since that is what this version adds
try:
    nc.OUT = OUT
    nc.cover_unity(scale, move, LINK)
    os.replace(os.path.join(OUT, "cover-unity.png"), os.path.join(OUT, "neo-unity-cover.png"))
except Exception as e:  # noqa: BLE001 - the cover is optional, the tables are not
    print(f"cover skipped: {e}")

details = [["Model", "ISTA GSQ-RCO IQ3_XXS, 3.25 bpw"],
           ["Benchmark", "upstream's bench.py, 1 slot"],
           ["Clocks / power", "stock 1328 MHz, 175 W limit"],
           ["Drafting", "MTP + lookup, checked by the model"],
           ["VRAM", "every weight on the card"],
           ["N-gram table", "41 GB BF16 in RAM, shared by all cards"],
           ["Context / KV cache", "64K to 768K / int8"],
           ["Several cards", "one copy per card, one port"],
           ["Conversations", "move between cards in 7-35 ms"]]

# ---- 2) full speed breakdown vs llama.cpp, one card
W = [("fresh", "Fresh text", "12 answers of 300 tokens"), ("py", "Code edits", "a .py file repeated"),
     ("md", "Doc edits", "a .md file repeated"), ("write", "Writing after the long read", "the answer to the 39K prompt")]
R = [("read", "A 39K-token prompt", f"first token {38844 / neo['read']:.0f} s"),
     ("p8k", "An 8K-token prompt", "read rate"), ("p2k", "A 2K-token prompt", "read rate")]
spec = {"theme": "stripes", "title": "Qwen4-35B-A3B on one Tesla P100",
        "subtitle": "Project Neo Unity against llama.cpp on the same card",
        "sections": [{"name": "Writing", "unit": "tokens / s",
                      "rows": [{"label": l, "sub": f"{s} · {x(neo[k], llama[k])}", "values": [["a", neo[k]], ["c", llama[k]]]}
                               for k, l, s in W]},
                     {"name": "Reading", "unit": "tokens / s",
                      "rows": [{"label": l, "sub": f"{s} · {x(neo[k], llama[k])}", "values": [["a", neo[k]], ["c", llama[k]]]}
                               for k, l, s in R]}],
        "legend": {"a": "Project Neo Unity, 1 card", "c": "llama.cpp d264076 (MTP drafting)"},
        "details": details,
        "notes": ["1x Tesla P100-PCIE-16GB (x16), Core i9-7900X, 92 GB DDR4. Project Neo: mean of two alternating passes against 0.4.0, 12 Dec 2026, warm.",
                  "llama.cpp measured on 8 Dec on the same card and model file. Greedy answers; Project Neo's loop guard off."],
        "link": LINK}
bt.render(spec, os.path.join(OUT, "neo-unity-speed.png"))

# ---- 3) how the cards add up. One series per row, so the two kinds of run are separate sections rather than two
# colours in one row (a bar's colour is its position in the row, and one number per bar is the honest picture).
def conv(n):
    return f"{n} conversation{'s' if n > 1 else ''}"


def row(s):
    """Two bars per row, both in tokens/s so they share a scale honestly: the decode rate one answer is written at, and
    the throughput of the whole server. The cards do not change the first and multiply the second."""
    return {"label": f"{s['cards']} card{'s' if s['cards'] > 1 else ''}, {conv(s['conv'])} at once",
            "sub": f"{s['per']:.1f} s per answer",
            "values": [["a", s["tok"]], ["b", s["together"]]]}


rows = [row(s) for s in scale]
rows1 = [row(s) for s in one_conv]
rows6 = [row(s) for s in scale6]
spec3 = {"theme": "stripes", "title": "One model, one port, the cards you have",
         "subtitle": "Qwen4-35B-A3B: each card keeps a complete copy, so every answer keeps its speed and the cards add up (measured on three)",
         "sections": [{"name": "Several conversations at once", "unit": "tokens / s", "rows": rows},
                      {"name": "One conversation: the cards add nothing", "unit": "tokens / s", "rows": rows1},
                      {"name": "More conversations than cards", "unit": "tokens / s", "rows": rows6}],
         "legend": {"a": "decode rate: what one answer is written at",
                    "b": "throughput: all conversations together"},
         "details": [["Model", "ISTA GSQ-RCO IQ3_XXS, 3.25 bpw"],
                     ["Cards", "Tesla P100-PCIE-16GB, x16 / x16 / x8"],
                     ["Context", "64K per card, int8 K/V"],
                     ["Answers", "320 tokens each, greedy"],
                     ["Scaling", f"{scale[3]['together'] / scale[1]['together']:.2f}x on three cards"],
                     ["Decode rate", f"{scale[0]['tok']:.0f} tokens/s on 1, 2 or 3 cards"],
                     ["Throughput", f"{scale[3]['together']:.0f} tokens/s on 3 cards, {scale[1]['together']:.0f} on 1"],
                     ["Why", "a request never spans cards"],
                     ["N-gram table", "41 GB, shared, counted once"],
                     ["Port", "one address for every card"]],
         "notes": ["Gup-Server: Core i9-7900X, 92 GB DDR4, three P100s (the third on x8). 12 Dec 2026, stock clocks, 175 W.",
                   "Decode rate: what one answer is written at. Throughput: every conversation's tokens over the wall time, prompt reading included."],
         "link": LINK}
bt.render(spec3, os.path.join(OUT, "neo-unity-scaling.png"))

# ---- 4) a conversation moved between cards
rows4 = [{"label": f"{m['tokens']:,} tokens", "sub": f"moved in {m['ms']:.0f} ms · nothing read again",
          "values": [["a", m["ms"]]]} for m in move]
spec4 = {"theme": "stripes", "title": "A conversation moves to a free card",
         "subtitle": "Parked on a card that is busy with another conversation, continued on a free one",
         "sections": [{"name": "Time to move", "unit": "milliseconds", "better": "lower", "rows": rows4}],
         "legend": {"a": "the move itself (the answer is the same either way)"},
         "details": [["Model", "ISTA GSQ-RCO IQ3_XXS, 3.25 bpw"],
                     ["Cards", "2x Tesla P100-PCIE-16GB"],
                     ["Context", "768K per card, int8 K/V"],
                     ["What moves", "pages of K/V and the recurrent state"],
                     ["Read again", "none: every token reused"],
                     ["Answer", "identical to the card that parked it"],
                     ["Falls back to", "reading the prompt again, if it was evicted"],
                     ["Store", "one for all cards, pinned memory"]],
         "notes": ["Gup-Server, 12 Dec 2026. Reading 250,000 tokens again would take about 4.5 minutes at 920 tokens/s.",
                   "The move is a list of pages handed to the other card; no weights and no text are copied."],
         "link": LINK}
bt.render(spec4, os.path.join(OUT, "neo-unity-handover.png"))

# ---- 5) one card against two, for context: the 2-card engines split one request over both cards
mean = lambda a, b: (a + b) / 2
tk = dict(fresh=mean(149.6, 149.5), py=mean(308.6, 307.4), md=mean(333.7, 332.3), read=mean(1886, 1881), write=mean(131.6, 131.2))
q4e = dict(fresh=mean(158.4, 158.3), py=mean(321.2, 320.4), md=mean(339.3, 339.0), read=mean(2125, 2107), write=mean(129.0, 128.9))


def r3(k, lab, sub):
    return {"label": lab, "sub": f"{sub} · {neo[k] / tk[k] * 100:.0f}% / {neo[k] / q4e[k] * 100:.0f}%",
            "values": [["a", neo[k]], ["b", tk[k]], ["c", q4e[k]]]}


sh = [neo[k] / (z[k] / 2) for z in (tk, q4e) for k in ("fresh", "py", "md", "write")]
spec5 = {"theme": "stripes", "title": "One Tesla P100 against two",
         "subtitle": "Project Neo on one card; TK-P100 and Scream-P100 q4e split over two (sub-lines: Neo as a share of each)",
         "sections": [{"name": "Writing", "unit": "tokens / s", "rows": [r3(*r) for r in W]},
                      {"name": "Reading", "unit": "tokens / s", "rows": [r3("read", "A 39K-token prompt", "read rate")]}],
         "legend": {"a": "Project Neo Unity, 1 card, IQ3_XXS", "b": "TK-P100, 2 cards, UD-Q4_K_XL",
                    "c": "Scream-P100 q4e, 2 cards, UD-Q4_K_XL"},
         "details": [["Project Neo", "1 card, ISTA IQ3_XXS 3.25 bpw"], ["TK-P100 2abc900", "2 cards, 2-card profile"],
                     ["Scream-P100 q4e bdb2f60", "2 cards, one-chat profile"],
                     ["Benchmark", "upstream's bench.py, 1 slot"], ["Clocks / power", "stock 1328 MHz, 175 W"],
                     ["Why two files", "the 2-card engines can't load IQ3_XXS"],
                     ["Per card (writing)", f"Neo is {min(sh) * 100:.0f}-{max(sh) * 100:.0f}% of the others"],
                     ["Context / KV", "64K / int8 (Neo)"], ["Run order", "one engine at a time"]],
         "notes": ["Tesla P100-PCIE-16GB (x16/x16), Core i9-7900X, 92 GB DDR4. Project Neo 12 Dec 2026; TK-P100 and q4e 9 Dec 2026.",
                   "The 2-card engines split one request across both cards, which makes each request faster; Project Neo keeps a whole copy on each card, which makes more requests at once faster instead."],
         "link": LINK}
bt.render(spec5, os.path.join(OUT, "neo-vs-2card.png"))
print("written to", OUT)
