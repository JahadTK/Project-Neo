r"""Project Neo release images: 1) the cover (docs/images/neo-cover.png, neo_cover.cover_a), 2) the speed breakdown
against llama.cpp on the same card (neo-speed.png), 3) one card against two (neo-vs-2card.png: TK-P100 and
Scream-P100 q4e on two cards, UD-Q4_K_XL). Numbers: clean A/B through the server on one card, warm, 11 Dec 2026.

    python bench/charts/release_charts.py          (writes into docs/images, or NEO_CHART_OUT if set)

Needs Pillow (pip install pillow) and the Windows fonts Georgia and Consolas (georgia.ttf, georgiab.ttf, georgiai.ttf,
consola.ttf, consolab.ttf). They are read from C:\Windows\Fonts; elsewhere set BENCH_FONTS to a folder holding them."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_themes as bt  # noqa: E402
import neo_cover as nc  # noqa: E402

OUT = os.environ.get("NEO_CHART_OUT", os.path.join(HERE, "..", "..", "docs", "images"))
os.makedirs(OUT, exist_ok=True)
LINK = "github.com/JahadTK/Project-Neo"

# Project Neo, 11 Dec 2026: bench.py, mean of two runs; cold reads for the 2K and 8K prompts
neo = dict(fresh=101.0, py=156.7, md=164.9, read=930, write=85.4, p2k=841, p8k=936)
# the same build set up for a 768K context
big = dict(fresh=102.9, py=156.6, md=164.5, read=930, write=87.0, p2k=838, p8k=937)
# llama.cpp d264076, same card and model file (8 Dec; bench.py; ctx_speed 2K/8K prompt)
llama = dict(fresh=44.4, py=57.7, md=62.0, read=395, write=33.1, p2k=522, p8k=506)
mean = lambda a, b: (a + b) / 2
tk = dict(fresh=mean(149.6, 149.5), py=mean(308.6, 307.4), md=mean(333.7, 332.3), read=mean(1886, 1881), write=mean(131.6, 131.2))
q4e = dict(fresh=mean(158.4, 158.3), py=mean(321.2, 320.4), md=mean(339.3, 339.0), read=mean(2125, 2107), write=mean(129.0, 128.9))


def x(a, b):
    return f"{a / b:.1f}x"


# ---- 1) cover, style A, final numbers, no draft marker
nc.neo = dict(fresh=neo["fresh"], py=neo["py"], md=neo["md"], read=neo["read"], write=neo["write"])
nc.llama = llama
nc.preview = lambda d, W, H: None
nc.OUT = OUT
nc.LINK = LINK
nc.cover_a()
os.replace(os.path.join(OUT, "cover-a-stats.png"), os.path.join(OUT, "neo-cover.png"))

details = [["Model", "ISTA GSQ-RCO IQ3_XXS, 3.25 bpw"], ["Benchmark", "upstream's bench.py, 1 slot"],
           ["Clocks / power", "stock 1328 MHz, 175 W limit"],
           ["Drafting", "MTP + lookup, checked by the model"], ["VRAM", "every weight on the card"],
           ["N-gram table", "41 GB BF16 in RAM (mmap)"],
           ["Context / KV cache", "64K to 768K / int8"], ["Perplexity", "= llama.cpp's, within noise"],
           ["Long context", "needle test 4/4 at 750K tokens"]]

# ---- 2) full speed breakdown vs llama.cpp
W = [("fresh", "Fresh text", "12 answers of 300 tokens"), ("py", "Code edits", "a .py file repeated"),
     ("md", "Doc edits", "a .md file repeated"), ("write", "Writing after the long read", "the answer to the 39K prompt")]
R = [("read", "A 39K-token prompt", f"first token {38844 / neo['read']:.0f} s"),
     ("p8k", "An 8K-token prompt", "read rate"), ("p2k", "A 2K-token prompt", "read rate")]
spec = {"theme": "stripes", "title": "Qwen4-35B-A3B on one Tesla P100",
        "subtitle": "Project Neo against llama.cpp on the same card",
        "sections": [{"name": "Writing", "unit": "tokens / s",
                      "rows": [{"label": l, "sub": f"{s} · {x(neo[k], llama[k])}", "values": [["a", neo[k]], ["b", big[k]], ["c", llama[k]]]}
                               for k, l, s in W]},
                     {"name": "Reading", "unit": "tokens / s",
                      "rows": [{"label": l, "sub": f"{s} · {x(neo[k], llama[k])}", "values": [["a", neo[k]], ["b", big[k]], ["c", llama[k]]]}
                               for k, l, s in R]}],
        "legend": {"a": "Project Neo, 64K context", "b": "Project Neo, 768K context", "c": "llama.cpp d264076 (MTP drafting), 64K"},
        "details": details,
        "notes": ["1x Tesla P100-PCIE-16GB (x16), Core i9-7900X, 92 GB DDR4. Project Neo: mean of two clean passes, 11 Dec 2026, warm.",
                  "llama.cpp measured on 8 Dec on the same card and model file. Greedy answers; Project Neo's loop guard off."],
        "link": LINK}
bt.render(spec, os.path.join(OUT, "neo-speed.png"))


# ---- 3) one card against two
def r3(k, lab, sub):
    return {"label": lab, "sub": f"{sub} · {neo[k] / tk[k] * 100:.0f}% / {neo[k] / q4e[k] * 100:.0f}%",
            "values": [["a", neo[k]], ["b", tk[k]], ["c", q4e[k]]]}


sh = [neo[k] / (z[k] / 2) for z in (tk, q4e) for k in ("fresh", "py", "md", "write")]
spec3 = {"theme": "stripes", "title": "One Tesla P100 against two",
         "subtitle": "Project Neo on one card; TK-P100 and Scream-P100 q4e split over two (sub-lines: Neo as a share of each)",
         "sections": [{"name": "Writing", "unit": "tokens / s", "rows": [r3(*r) for r in W]},
                      {"name": "Reading", "unit": "tokens / s", "rows": [r3("read", "A 39K-token prompt", "read rate")]}],
         "legend": {"a": "Project Neo, 1 card, IQ3_XXS", "b": "TK-P100, 2 cards, UD-Q4_K_XL",
                    "c": "Scream-P100 q4e, 2 cards, UD-Q4_K_XL"},
         "details": [["Project Neo", "1 card, ISTA IQ3_XXS 3.25 bpw"], ["TK-P100 2abc900", "2 cards, 2-card profile"],
                     ["Scream-P100 q4e bdb2f60", "2 cards, one-chat profile"],
                     ["Benchmark", "upstream's bench.py, 1 slot"], ["Clocks / power", "stock 1328 MHz, 175 W"],
                     ["Why two files", "the 2-card engines can't load IQ3_XXS"],
                     ["Per card (writing)", f"Neo is {min(sh) * 100:.0f}-{max(sh) * 100:.0f}% of the others"],
                     ["Context / KV", "64K / int8 (Neo)"], ["Run order", "one engine at a time"]],
         "notes": ["Tesla P100-PCIE-16GB (x16/x16), Core i9-7900X, 92 GB DDR4. Project Neo 11 Dec 2026; TK-P100 and q4e 9 Dec 2026.",
                   "The 2-card engines are tensor-split across both cards; Project Neo uses one, and leaves the other free."],
         "link": LINK}
bt.render(spec3, os.path.join(OUT, "neo-vs-2card.png"))
print("per-card", round(min(sh) * 100), round(max(sh) * 100))
