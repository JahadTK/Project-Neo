r"""Project Neo's charts for the wiki: 1) one card against llama.cpp (neo-unity-speed.png), 2) a conversation moved between cards
(neo-unity-handover.png), 3) one card against two (neo-vs-2card.png), 4) Swift against ISTA (neo-swift.png). The cover and
the scaling chart are drawn by v090_charts.py.

    python bench/charts/unity_charts.py          (writes into docs/images, or NEO_CHART_OUT if set)

Numbers: the test machine, stock clocks. One card: 0.10.1, 16 Dec 2026, mean of three runs; the move: 0.5.0, 12 Dec; Swift: 0.5.1,
14 Dec; the other engines: 8 and 9 Dec. Needs Pillow and the Windows fonts Georgia and Consolas (or set BENCH_FONTS).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_themes as bt  # noqa: E402

OUT = os.environ.get("NEO_CHART_OUT", os.path.join(HERE, "..", "..", "docs", "images"))
os.makedirs(OUT, exist_ok=True)
LINK = "github.com/JahadTK/Project-Neo"

# Project Neo 0.10.1 on one card: bench.py (fresh, edit, long) and cold prompts of 2K and 8K, mean of three runs with a fresh server each
neo = dict(fresh=108.3, py=192.4, md=198.6, read=1015.9, write=84.7, p2k=953.6, p8k=1013.4)
# llama.cpp d264076, same card and model file (8 Dec; bench.py; ctx_speed 2K/8K prompt)
llama = dict(fresh=44.4, py=57.7, md=62.0, read=395, write=33.1, p2k=522, p8k=506)

# a conversation parked on a busy card, continued on a free one (12 Dec 2026)
move = [dict(tokens=50000, ms=7.1), dict(tokens=250000, ms=35.4)]


def x(a, b):
    return f"{a / b:.1f}x"


details = [["Model", "ISTA GSQ-RCO IQ3_XXS, 3.25 bpw"],
           ["Version", "Project Neo 0.10.1"],
           ["Clocks / power", "stock 1328 MHz, 175 W limit"],
           ["Drafting", "MTP + lookup, checked by the model"],
           ["VRAM", "every weight on the card"],
           ["N-gram table", "41 GB BF16 in RAM, shared by all cards"],
           ["Context / KV cache", "64K / int8"],
           ["Benchmark", "upstream's bench.py"],
           ["llama.cpp", "d264076, measured 8 Dec 2026"]]

# ---- 1) full speed breakdown vs llama.cpp, one card
W = [("fresh", "Fresh text", "12 answers of 300 tokens"), ("py", "Code edits", "a .py file repeated"),
     ("md", "Doc edits", "a .md file repeated"), ("write", "Writing after the long read", "the answer to the 39K prompt")]
R = [("read", "A 39K-token prompt", f"first token {38844 / neo['read']:.0f} s"),
     ("p8k", "An 8K-token prompt", "read rate"), ("p2k", "A 2K-token prompt", "read rate")]
spec = {"theme": "stripes", "title": "Qwen4-35B-A3B on one Tesla P100",
        "subtitle": "Project Neo against llama.cpp on the same card",
        "sections": [{"name": "Writing", "unit": "tokens / s",
                      "rows": [{"label": l, "sub": f"{s} · {x(neo[k], llama[k])}", "values": [["a", neo[k]], ["c", llama[k]]]}
                               for k, l, s in W]},
                     {"name": "Reading", "unit": "tokens / s",
                      "rows": [{"label": l, "sub": f"{s} · {x(neo[k], llama[k])}", "values": [["a", neo[k]], ["c", llama[k]]]}
                               for k, l, s in R]}],
        "legend": {"a": "Project Neo, 1 card", "c": "llama.cpp d264076 (MTP drafting)"},
        "details": details,
        "notes": ["1x Tesla P100-PCIE-16GB (x16), Core i9-7900X, 92 GB DDR4. Project Neo 0.10.1: mean of three runs, 16 Dec 2026, warm.",
                  "llama.cpp measured on 8 Dec on the same card and model file. Greedy answers; Project Neo's loop guard off."],
        "link": LINK}
bt.render(spec, os.path.join(OUT, "neo-unity-speed.png"))

# ---- 2) a conversation moved between cards
rows4 = [{"label": f"{m['tokens']:,} tokens", "sub": "nothing read again",
          "values": [["a", m["ms"]]]} for m in move]
spec4 = {"theme": "stripes", "title": "A conversation moves to a free card",
         "subtitle": "Parked on a card that is busy with another conversation, continued on a free one",
         "sections": [{"name": "Time to move", "unit": "milliseconds", "suffix": " ms", "better": "lower", "rows": rows4}],
         "legend": {"a": "the move itself (the answer is the same either way)"},
         "details": [["Model", "ISTA GSQ-RCO IQ3_XXS, 3.25 bpw"],
                     ["Cards", "2x Tesla P100-PCIE-16GB"],
                     ["Context", "768K per card, int8 K/V"],
                     ["What moves", "pages of K/V and the recurrent state"],
                     ["Read again", "none: every token reused"],
                     ["Answer", "identical to the card that parked it"],
                     ["Falls back to", "reading it again, if evicted"],
                     ["Store", "one for all cards, pinned memory"]],
         "notes": ["Test machine, 12 Dec 2026. Project Neo 0.5.0. Reading 250,000 tokens again would take about 4 minutes.",
                   "The move is a list of pages handed to the other card; no weights and no text are copied."],
         "link": LINK}
bt.render(spec4, os.path.join(OUT, "neo-unity-handover.png"))

# ---- 3) one card against two, for context: the 2-card engines split one request over both cards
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
         "legend": {"a": "Project Neo, 1 card, IQ3_XXS", "b": "TK-P100, 2 cards, UD-Q4_K_XL",
                    "c": "Scream-P100 q4e, 2 cards, UD-Q4_K_XL"},
         "details": [["Project Neo 0.10.1", "1 card, ISTA IQ3_XXS 3.25 bpw"], ["TK-P100 2abc900", "2 cards, 2-card profile"],
                     ["Scream-P100 q4e bdb2f60", "2 cards, one-chat profile"],
                     ["Benchmark", "upstream's bench.py, 1 slot"], ["Clocks / power", "stock 1328 MHz, 175 W"],
                     ["Why two files", "the 2-card engines can't load IQ3_XXS"],
                     ["Per card (writing)", f"Neo is {min(sh) * 100:.0f}-{max(sh) * 100:.0f}% of the others"],
                     ["Context / KV", "64K / int8 (Neo)"], ["Run order", "one engine at a time"]],
         "notes": ["Tesla P100-PCIE-16GB (x16/x16), Core i9-7900X, 92 GB DDR4. Project Neo 16 Dec 2026; TK-P100 and q4e 9 Dec 2026.",
                   "The 2-card engines split one request over both cards; Project Neo uses one, and leaves the other free for more conversations."],
         "link": LINK}
bt.render(spec5, os.path.join(OUT, "neo-vs-2card.png"))
# ---- 4) Swift against ISTA, one card (GPU 0), same settings, 14 Dec 2026 (bench/variants.py, bench/cards.py,
# neo_cli --ppl). Thinking: 54 reasoning-on prompts (the 24 of hesitation_prompts.json, the 30 of known_answers.json),
# greedy, reasoning xhigh; tokens counted with the model's tokenizer. Speed: mean of two clean runs each.
sw = dict(r_mean=795.3, r_med=192, a_mean=521.9, secs=12.7, fresh=100.8, long=93.2, ppl1=2.1832, ppl2=3.3216, right=30)
ia = dict(r_mean=850.8, r_med=236, a_mean=643.1, secs=14.4, fresh=101.3, long=94.6, ppl1=2.2014, ppl2=3.3893, right=30)


def pct(k):
    d = (sw[k] / ia[k] - 1) * 100
    return f"{d:+.1f}% for Swift" if abs(d) < 2 else f"{d:+.0f}% for Swift"


def vr(k, lab, sub):
    return {"label": lab, "sub": f"{sub} · {pct(k)}", "values": [["a", sw[k]], ["b", ia[k]]]}


spec6 = {"theme": "stripes", "title": "Swift against ISTA on one Tesla P100",
         "subtitle": "The two model files setup offers: same engine, same n-gram table, same card and settings",
         "sections": [{"name": "Thinking: 54 prompts with reasoning on", "unit": "tokens", "better": "lower",
                       "rows": [vr("r_mean", "Reasoning, mean", "per answer"), vr("r_med", "Reasoning, median", "per answer"),
                                vr("a_mean", "The answer after it, mean", "per answer")]},
                      {"name": "Time to the whole answer", "unit": "seconds, mean of 54", "suffix": " s", "better": "lower",
                       "rows": [vr("secs", "Reasoning and answer", "greedy, one at a time")]},
                      {"name": "Decode rate", "unit": "tokens / s",
                       "rows": [vr("fresh", "Fresh text", "12 answers of 300 tokens"), vr("long", "A long answer", "2,048 tokens")]},
                      {"name": "Perplexity", "unit": "512-token chunks", "better": "lower",
                       "rows": [vr("ppl1", "llama.cpp ggml-cuda source", "18,870 tokens scored"),
                                vr("ppl2", "Vim's version9.txt", "25,500 tokens scored")]}],
         "legend": {"a": "Swift (UkisAI), IQ3_XXS", "b": "ISTA-DASLab, IQ3_XXS"},
         "details": [["Prompts", "24 open tasks + 30 with known answers"],
                     ["Known answers right", f"{sw['right']} / 30 Swift, {ia['right']} / 30 ISTA"],
                     ["Shorter reasoning", "Swift on 34 of 54 prompts"],
                     ["Open tasks", "reasoning 1,579 vs 1,731 tokens"],
                     ["Known-answer tasks", "reasoning 169 vs 146 tokens"],
                     ["Per prompt, Swift / ISTA", "median 0.95, geometric mean 0.82"],
                     ["Sampling", "greedy, reasoning effort xhigh"],
                     ["Cut off at the limit", "none of either (16K)"],
                     ["Version", "Project Neo 0.5.1, one P100, 64K"]],
         "notes": ["Test machine: Core i9-7900X, 92 GB DDR4. 14 Dec 2026, stock clocks, 175 W, nothing else running. Its makers report",
                   "about half the thinking on their benchmarks; on these prompts Swift reasoned 7% less on average, and answered 12% sooner."],
         "link": LINK}
bt.render(spec6, os.path.join(OUT, "neo-swift.png"))
print("written to", OUT)
