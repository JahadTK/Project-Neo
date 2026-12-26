r"""Project Neo 1.0.0's charts, drawn from the result files in bench/results-1.0.0 (bench/matrix.py, bench/cards.py; 24 Dec 2026).

    python bench/charts/v100_charts.py [NAME ...]        (writes into docs/images, or NEO_CHART_OUT if set)

models    neo-models.png               every model on one card and on two as one
context   wiki/neo-context.png         one conversation that grows to 900K tokens
writing   wiki/neo-slots-writing.png   one to four conversations writing at once
balance   wiki/neo-slots-balance.png   reading and writing at the same time
engines   neo-vs-2card.png             two cards: against two other engines with the same model file
llama     neo-unity-speed.png          one card against llama.cpp
scaling   neo-unity-scaling.png        copies on one, two and three cards
cover     neo-unity-cover.png          the README's cover
images    wiki/neo-image-encode.png    encoding a picture on the card and on the processor
swift     neo-swift.png                Swift against ISTA
handover  neo-unity-handover.png       a conversation moved between cards
Needs Pillow and the Windows fonts bench_themes.py names (or BENCH_FONTS).
"""
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_themes as bt  # noqa: E402
import neo_cover as nc  # noqa: E402

OUT = os.environ.get("NEO_CHART_OUT", os.path.join(HERE, "..", "..", "docs", "images"))
RES = os.path.join(HERE, "..", "results-1.0.0")
LINK = "github.com/JahadTK/Project-Neo"
MACHINE = "Core i9-7900X, 92 GB DDR4, Tesla P100-PCIE-16GB at stock clocks, 175 W; nothing else running."
MODEL = [("q4", "Q4_K_XL"), ("ista", "IQ3_XXS"), ("swift", "Swift IQ3_XXS"), ("iq2s", "IQ2_S")]


def load(name):
    with open(os.path.join(RES, name + ".json"), encoding="utf-8") as f:
        return json.load(f)


def mean(v):
    v = [x for x in v if x]
    return sum(v) / len(v)


def client(setup):
    """bench.py's five figures: fresh, edit py, edit md, long read, long, write. Of the two rounds, reading is the first one's (the second finds the
    prompt already read) and writing the second one's (the n-gram table is then in memory, as in earlier measurements)."""
    a, b = load(setup + "-one")["client"]
    r = [dict(b, **{"long read": a["long read"]})]
    if setup == "ista_0":  # and the three runs alternating with 0.11.1
        r += against("new")
    return {k: mean([x[k] for x in r]) for k in r[0]}


def against(which):
    """The runs of the comparison with 0.11.1: "old" or "new"."""
    out = []
    for n in (1, 2, 3):
        with open(os.path.join(RES, f"{which}{n}.txt"), encoding="utf-8") as f:
            v = dict((k, float(x)) for k, x in re.findall(r"^(fresh|edit py|edit md|long read|long, write)\s+([\d.]+)", f.read(), re.M))
        out.append(v)
    return out


def write_totals(setup):
    """[(conversations, tokens a second together)] with short prompts, and at 12K to 17K tokens."""
    w = load(setup + "-four")["write"]
    half = len(w) // 2
    return [x["total"] for x in w[:half]], [x["total"] for x in w[half:]]


def both(setup, balance, part="two", readers=1):
    x = next(x for x in load(f"{setup}-{part}")["both"][balance] if x["readers"] == readers)
    return x["read_total"], x["write_total"]


def draw(spec, name):
    p = os.path.join(OUT, *name.split("/"))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    bt.render(dict({"theme": "stripes", "link": LINK}, **spec), p)
    print("wrote", p)


def models():
    one, two = {m: client(m + "_0") for m, _ in MODEL}, {m: client(m + "_0+1") for m, _ in MODEL}

    def rows(k):
        return [{"label": n, "sub": f"two cards: {two[m][k] / one[m][k]:.1f}x one", "values": [["a", two[m][k]], ["b", one[m][k]]]} for m, n in MODEL]
    draw({"title": "Four builds of one model, on one card or two",
          "subtitle": "Qwen4-35B-A3B on Tesla P100s: two linked cards each hold half of the model and both work on every token",
          "sections": [{"name": "Writing fresh text", "unit": "tokens / s", "rows": rows("fresh")},
                       {"name": "Editing a code file", "unit": "tokens / s", "rows": rows("edit py")},
                       {"name": "Reading a 39K-token prompt", "unit": "tokens / s", "rows": rows("long read")}],
          "legend": {"a": "two cards as one", "b": "one card"},
          "details": [["Version", "Project Neo 1.0.0"], ["Q4_K_XL", "24.7 GB, Unsloth UD-Q4_K_XL"], ["IQ3_XXS", "15.5 GB, ISTA-DASLab, UkisAI (Swift)"], ["IQ2_S", "13.4 GB, ISTA-DASLab"],
                      ["Q4_K_XL on one card", "a part streamed from system memory"], ["Conversations", "one at a time"], ["Context", "64K, int8 K/V"], ["Drafting", "MTP + lookup, checked by the model"],
                      ["Benchmark", "bench.py: greedy, 12 x 300 tokens"], ["Cards", "PCIe x16 / x16"]],
          "notes": [MACHINE + " 24 Dec 2026."]}, "neo-models.png")


def context():
    s = [("a", "q4_0+1"), ("b", "ista_0+1"), ("c", "ista_0")]
    g = {k: load(x + "-long")["grow"] for k, x in s}
    n = len(g["a"])
    lab = ["32K", "128K", "256K", "512K", "900K"]
    row = lambda i, k: {"label": f"at {lab[i]} tokens", "sub": "", "values": [[c, g[c][i][k]] for c, _ in s]}
    draw({"title": "One conversation, up to 900K tokens", "subtitle": "The document grows step by step; each step is read on top of what is there",
          "sections": [{"name": "Reading the next part, up to that length", "unit": "tokens / s", "rows": [row(i, "read") for i in range(n)]},
                       {"name": "Writing the answer there", "unit": "tokens / s", "rows": [row(i, "write") for i in range(n)]}],
          "legend": {"a": "Q4_K_XL, two cards as one", "b": "IQ3_XXS, two cards as one", "c": "IQ3_XXS, one card"},
          "details": [["Version", "Project Neo 1.0.0"], ["Context", "1M, one conversation"], ["Index", "16 bits"], ["Older text", "read from system memory"], ["Text", "prose, documentation and code"],
                      ["Answers", "300 tokens, greedy"]],
          "notes": [MACHINE + " 24 Dec 2026, one run.", "The speed of a step is that of its new tokens: from 512K to 900K, for example."]}, "wiki/neo-context.png")


def writing():
    s = [("a", "q4_0+1"), ("b", "ista_0+1"), ("c", "ista_0")]
    w = {k: write_totals(x) for k, x in s}
    row = lambda i, d: {"label": f"{i + 1} conversation{'s' if i else ''}", "sub": "", "values": [[c, w[c][d][i]] for c, _ in s]}
    draw({"title": "One to four conversations writing at once", "subtitle": "All of them together; each writes another text",
          "sections": [{"name": "Short prompts", "unit": "tokens / s together", "rows": [row(i, 0) for i in range(4)]},
                       {"name": "With 13K to 17K tokens of context", "unit": "tokens / s together", "rows": [row(i, 1) for i in range(4)]}],
          "legend": {"a": "Q4_K_XL, two cards as one", "b": "IQ3_XXS, two cards as one", "c": "IQ3_XXS, one card"},
          "details": [["Version", "Project Neo 1.0.0"], ["Context", "128K each"], ["Texts", "two code, two prose"], ["Answers", "greedy, the same as alone"]],
          "notes": [MACHINE + " 24 Dec 2026.", "The first text is code, which drafting speeds up most; the second is prose. So the sum depends on the texts as well."]}, "wiki/neo-slots-writing.png")


def balance():
    s = [("a", "q4_0+1"), ("b", "ista_0+1"), ("c", "ista_0")]
    names = [("writing", "balance = writing"), ("balanced", "balance = balanced"), ("reading", "balance = reading")]
    v = {(c, b): both(x, b) for c, x in s for b, _ in names}
    row = lambda b, lab, i: {"label": lab, "sub": "the default" if b == "balanced" else "", "values": [[c, v[c, b][i]] for c, _ in s]}
    draw({"title": "Reading and writing at the same time", "subtitle": "One conversation reads a 50K-token prompt while another one writes",
          "sections": [{"name": "The prompt is read at", "unit": "tokens / s", "rows": [row(b, lab, 0) for b, lab in names]},
                       {"name": "Meanwhile the other answer is written at", "unit": "tokens / s", "rows": [row(b, lab, 1) for b, lab in names]}],
          "legend": {"a": "Q4_K_XL, two cards as one", "b": "IQ3_XXS, two cards as one", "c": "IQ3_XXS, one card"},
          "details": [["Version", "Project Neo 1.0.0"], ["Conversations at once", "two (slots = 2)"], ["The writer", "at 14K tokens of context"], ["The setting", "balance, applies at once"]],
          "notes": [MACHINE + " 24 Dec 2026."]}, "wiki/neo-slots-balance.png")


COVER = "Version 1.0.0, 24 Dec 2026, stock clocks, 175 W."
WHAT = [("fresh", "Fresh text", "12 answers of 300 tokens"), ("edit py", "Code edits", "a .py file repeated"), ("edit md", "Doc edits", "a .md file repeated"),
        ("long, write", "Writing after the long read", "the answer to the 39K prompt")]


def engines():
    neo = client("q4_0+1")
    tk = {"fresh": 149.6, "edit py": 308.0, "edit md": 333.0, "long read": 1883.5, "long, write": 131.4}       # TK-P100 2abc900, 9 Dec
    scream = {"fresh": 158.5, "edit py": 325.0, "edit md": 344.0, "long read": 2183.0, "long, write": 129.3}  # Scream-P100 a1e6ca2, 22 Dec
    row = lambda k, l, s: {"label": l, "sub": f"{s} · {neo[k] / scream[k] * 100 - 100:+.0f}% / {neo[k] / tk[k] * 100 - 100:+.0f}%", "values": [["a", neo[k]], ["b", scream[k]], ["c", tk[k]]]}
    draw({"title": "The same model file on two Tesla P100s", "subtitle": "UD-Q4_K_XL with one conversation; each engine splits it over both cards (sub-lines: Neo against each)",
          "sections": [{"name": "Writing", "unit": "tokens / s", "rows": [row(*w) for w in WHAT]}, {"name": "Reading", "unit": "tokens / s", "rows": [row("long read", "A 39K-token prompt", "read rate")]}],
          "legend": {"a": "Project Neo 1.0.0", "b": "Scream-P100 a1e6ca2", "c": "TK-P100 2abc900"},
          "details": [["Model", "Unsloth UD-Q4_K_XL, 24.7 GB"], ["Cards", "2x P100-PCIE-16GB, x16 / x16"], ["Benchmark", "Scream-P100's own bench.py, 1 slot"], ["Clocks / power", "stock 1328 MHz, 175 W"],
                      ["Scream-P100", "measured 22 Dec 2026"], ["TK-P100", "measured 9 Dec 2026"], ["Context", "64K"], ["Run order", "one engine at a time"]],
          "notes": [MACHINE + " Project Neo 24 Dec 2026.", "Newer versions of the other engines may be faster."]}, "neo-vs-2card.png")


def llama():
    neo = client("ista_0")
    r = {x["target"]: x["prompt_tok_s"] for x in load("ista_0-one")["reads"]}
    ll = {"fresh": 44.4, "edit py": 57.7, "edit md": 62.0, "long read": 395, "long, write": 33.1}
    f = lambda l, s, a, b: {"label": l, "sub": f"{s} · {a / b:.1f}x", "values": [["a", a], ["c", b]]}
    draw({"title": "Qwen4-35B-A3B on one Tesla P100", "subtitle": "Project Neo against llama.cpp on the same card, with the same model file",
          "sections": [{"name": "Writing", "unit": "tokens / s", "rows": [f(l, s, neo[k], ll[k]) for k, l, s in WHAT]},
                       {"name": "Reading", "unit": "tokens / s", "rows": [f("A 39K-token prompt", f"first token {38844 / neo['long read']:.0f} s", neo["long read"], ll["long read"]),
                                                                        f("An 8K-token prompt", "read rate", r[8192], 506), f("A 2K-token prompt", "read rate", r[2048], 522)]}],
          "legend": {"a": "Project Neo 1.0.0, 1 card", "c": "llama.cpp d264076 (MTP drafting)"},
          "details": [["Model", "ISTA GSQ-RCO IQ3_XXS, 3.25 bpw"], ["Clocks / power", "stock 1328 MHz, 175 W limit"], ["Drafting", "MTP + lookup, checked by the model"], ["N-gram table", "41 GB BF16 in RAM"],
                      ["Context / KV cache", "64K / int8"], ["Benchmark", "Scream-P100's bench.py"], ["llama.cpp", "d264076, measured 8 Dec 2026"]],
          "notes": [MACHINE + " Project Neo 24 Dec 2026.", "llama.cpp was measured on 8 Dec on the same card; a newer version may be faster. Greedy answers."]}, "neo-unity-speed.png")


def cards(case):
    """[(cards, rate of each, sum)] of bench/cards.py's runs, the mean of the rounds."""
    out = []
    for n in (1, 2, 3):
        r = [load(os.path.splitext(os.path.basename(p))[0])["summary"] for p in sorted(glob.glob(os.path.join(RES, f"cards{n}-*-{case}.json")))]
        out.append((n, mean([x.get("decode_per_request") or x.get("read_per_prompt") for x in r]), mean([x.get("sum_decode") or x.get("sum_read") for x in r])))
    return out


def scaling():
    def rows(case):
        v = cards(case)
        what = "prompt" if case == "read" else "conversation"
        return [{"label": f"{n} card{'s' if n > 1 else ''}, {n} {what}{'s' if n > 1 else ''} at once", "sub": f"{t / v[0][2]:.2f}x one card", "values": [["a", e], ["b", t]]} for n, e, t in v]
    v = cards("fresh")
    draw({"title": "Copies of one model: the cards add up", "subtitle": "IQ3_XXS with a complete copy on each card, so every answer and every prompt keeps its speed",
          "sections": [{"name": "Fresh text, greedy", "unit": "tokens / s", "rows": rows("fresh")}, {"name": "The same at the model's own sampling (1.0 / 0.95 / 20)", "unit": "tokens / s", "rows": rows("defaults")},
                       {"name": "Reading a fresh 60K-token prompt on every card", "unit": "tokens / s", "rows": rows("read")}],
          "legend": {"a": "rate of each conversation or prompt", "b": "sum of the rates, all cards together"},
          "details": [["Version", "Project Neo 1.0.0"], ["Cards", "Tesla P100-PCIE-16GB, x16 / x16 / x8"], ["Context", "64K per card, int8 K/V"], ["Writing rate", "tokens / time writing them"],
                      ["Reading rate", "tokens / time reading them"], ["Sum", "tokens / common window"], ["Three cards", f"{v[2][2]:.0f} tokens/s written"], ["Runs", "two, mean"]],
          "notes": [MACHINE + " 24 Dec 2026.", "The common window runs from the last card's start to the first one's end: all cards are writing in it, or all are reading, never both."]}, "neo-unity-scaling.png")


def cover():
    W, H = 1600, 806
    im, d = nc.canvas(W, H)
    F, SB, S, MB, M = nc.F, nc.SB, nc.S, nc.MB, nc.M
    q, i, three = client("q4_0+1"), client("ista_0"), cards("fresh")[2]
    d.text((100, 58), "Project Neo", font=F(SB, 72), fill=nc.INK)
    d.text((104, 154), "Qwen4-35B-A3B on the Tesla P100s you have: an engine written from scratch, any model on any card, one address", font=F(S, 25), fill=nc.GREY)
    stats = [("Two cards as one", f"{q['fresh']:.0f}", "tokens/s written, Q4_K_XL, one answer", f"reads {q['long read']:,.0f} tokens/s"),
             ("One card", f"{i['fresh']:.0f}", "tokens/s written, IQ3_XXS, one answer", f"reads {i['long read']:,.0f} tokens/s"),
             ("Three cards", f"{three[2]:.0f}", "tokens/s written, a copy of IQ3_XXS each", "three answers at once")]
    x0, gap = 70, 30
    cw = (W - 70 - 36 - 2 * gap) // 3
    for k, (name, v, unit, ref) in enumerate(stats):
        x = x0 + k * (cw + gap)
        nc.card(d, (x, 246, x + cw, 566))
        d.text((x + 34, 276), name, font=F(SB, 30), fill=nc.HEAD)
        d.text((x + 30, 326), v, font=F(MB, 96), fill=nc.RED)
        d.text((x + 34, 444), unit, font=F(S, 21), fill=nc.GREY)
        d.text((x + 34, 490), ref, font=F(M, 21), fill=nc.INK)
    for k, t in enumerate(("Four builds of the model from 13 to 25 GB, side by side on the cards you choose; the 12 GB P100 works too. Up to 1M tokens of context.",
                           "Fresh text, greedy, prompt reading left out; drafting on, answers checked by the model. OpenAI and Anthropic APIs, tool calls, images, a web page.",
                           COVER)):
        d.text((100, 602 + 34 * k), t, font=F(S, 21), fill=nc.GREY)
    nc.link_card(d, W, 716)
    nc.preview(d, W, H)
    os.makedirs(OUT, exist_ok=True)
    im.save(os.path.join(OUT, "neo-unity-cover.png"))
    print("wrote the cover")


# seconds to encode a picture: (its size, what it is scaled to, tokens, on a card, on the processor with AVX-512). Measured for 0.11.1; the encoder is the same
PICTURES = [("320 x 240", "as it is", 80, 0.19, 1.7), ("640 x 480", "as it is", 300, 0.33, 4.4), ("768 x 576", "as it is", 432, 0.44, 6.8),
            ("1024 x 768", "scaled to 800 x 576", 450, 0.61, 7.1), ("1920 x 400", "scaled to 1536 x 320", 480, 0.54, 7.7)]


def images():
    old, bt.fmt = bt.fmt, lambda v: "-" if v is None else f"{v:.2f}" if v < 1 else f"{v:.1f}"
    draw({"title": "Reading an image", "subtitle": "Seconds to encode a picture, by its size: on the card that reads the prompt, and on the processor",
          "sections": [{"name": "Encode time", "unit": "seconds", "suffix": " s", "better": "lower",
                        "rows": [{"label": im, "sub": f"{tok} tokens, {how}", "values": [["a", card], ["b", cpu]]} for im, how, tok, card, cpu in PICTURES]}],
          "legend": {"a": "on a Tesla P100 (the default)", "b": "on the processor, AVX-512"},
          "details": [["Processor", "Intel i9-7900X, 10 cores"], ["Card", "Tesla P100-PCIE-16GB, PCIe x16"], ["Cap", "480 tokens a picture"], ["VRAM", "none of the text model's"],
                      ["Projector", "BF16 as released"], ["Setting", "image_encoder"]],
          "notes": ["One image at a time. The time grows with the tokens an image becomes (one per 32 x 32 pixels), not with",
                    "its file size; an image is read once per conversation and kept while the conversation goes on."]}, "wiki/neo-image-encode.png")
    bt.fmt = old


def variants(m):
    """bench/variants.py's answers of a model, without the texts."""
    with open(os.path.join(RES, f"variants-{m}.jsonl"), encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f)}


def swift():
    import statistics as st
    sw, ia = variants("swift"), variants("ista")
    ids = sorted(set(sw) & set(ia))
    v = {k: [f(st.mean if k != "med" else st.median, d) for d in (sw, ia)] for k, f in {
        "mean": lambda a, d: a(d[i]["reasoning_tokens"] for i in ids), "med": lambda a, d: a(d[i]["reasoning_tokens"] for i in ids),
        "ans": lambda a, d: a(d[i]["answer_tokens"] for i in ids), "secs": lambda a, d: a(d[i]["secs"] for i in ids)}.items()}
    one = [client(m + "_0") for m in ("swift", "ista")]
    for k in ("fresh", "edit py"):
        v[k] = [x[k] for x in one]
    for k, t in (("ppl1", "ggml-cuda-12"), ("ppl2", "vim9")):
        v[k] = []
        for m in ("swift", "ista"):
            with open(os.path.join(RES, f"ppl-{m}-{t}-512.txt"), encoding="utf-8") as f:
                v[k].append(float(re.search(r"ppl ([\d.]+)", f.read()).group(1)))
    kind = lambda d, k: [d[i] for i in ids if d[i]["kind"] == k]
    think = lambda d, k: f"{st.mean(r['reasoning_tokens'] for r in kind(d, k)):,.0f}"
    ratio = [sw[i]["reasoning_tokens"] / ia[i]["reasoning_tokens"] for i in ids if ia[i]["reasoning_tokens"]]

    def row(k, lab, sub):
        d = 100 * v[k][0] / v[k][1] - 100
        return {"label": lab, "sub": f"{sub} · {d:+.{1 if abs(d) < 2 else 0}f}% for Swift", "values": [["a", v[k][0]], ["b", v[k][1]]]}
    draw({"title": "Swift against ISTA on one Tesla P100", "subtitle": "The two IQ3_XXS files: same engine, same n-gram table, same card and settings",
          "sections": [{"name": f"Thinking: {len(ids)} prompts with reasoning on", "unit": "tokens", "better": "lower",
                        "rows": [row("mean", "Reasoning, mean", "per answer"), row("med", "Reasoning, median", "per answer"), row("ans", "The answer after it, mean", "per answer")]},
                       {"name": "Time to the whole answer", "unit": f"seconds, mean of {len(ids)}", "suffix": " s", "better": "lower", "rows": [row("secs", "Reasoning and answer", "greedy, one at a time")]},
                       {"name": "Writing", "unit": "tokens / s", "rows": [row("fresh", "Fresh text", "12 answers of 300 tokens"), row("edit py", "Editing a code file", "bench.py")]},
                       {"name": "Perplexity", "unit": "512-token chunks", "better": "lower",
                        "rows": [row("ppl1", "llama.cpp ggml-cuda source", "18,870 tokens scored"), row("ppl2", "Vim's version9.txt", "25,500 tokens scored")]}],
          "legend": {"a": "Swift (UkisAI), IQ3_XXS", "b": "ISTA-DASLab, IQ3_XXS"},
          "details": [["Prompts", f"{len(kind(sw, 'open'))} open tasks + {len(kind(sw, 'known'))} with known answers"],
                      ["Known answers right", " , ".join(f"{sum(r['right'] for r in kind(d, 'known'))} / {len(kind(d, 'known'))} {n}" for d, n in ((sw, "Swift"), (ia, "ISTA"))).replace(" ,", ",")],
                      ["Shorter reasoning", f"Swift on {sum(r < 1 for r in ratio)} of {len(ratio)} prompts"],
                      ["Open tasks", f"reasoning {think(sw, 'open')} vs {think(ia, 'open')} tokens"], ["Known-answer tasks", f"reasoning {think(sw, 'known')} vs {think(ia, 'known')} tokens"],
                      ["Per prompt, Swift / ISTA", f"median {st.median(ratio):.2f}, geometric mean {st.geometric_mean(ratio):.2f}"], ["Sampling", "greedy, reasoning effort xhigh"],
                      ["Cut off at 16K tokens", f"{sum(r['finish'] == 'length' for r in sw.values())} Swift, {sum(r['finish'] == 'length' for r in ia.values())} ISTA"], ["Version", "Project Neo 1.0.0, 64K context"]],
          "notes": [MACHINE + " 24 Dec 2026."]}, "neo-swift.png")


def handover():
    rows = load("handover")
    draw({"title": "A conversation moves to a free card", "subtitle": "Parked on a card that is busy with another conversation, continued on a free one",
          "sections": [{"name": "Time to move", "unit": "milliseconds", "suffix": " ms", "better": "lower",
                        "rows": [{"label": f"{r['tokens']:,} tokens", "sub": f"{r['read_again']} new tokens read, no old ones", "values": [["a", r["ms"]]]} for r in rows]}],
          "legend": {"a": "the move itself (the answer is the same either way)"},
          "details": [["Model", "IQ3_XXS, a copy on each card"], ["Cards", "2x Tesla P100-PCIE-16GB"], ["Context", "768K per card, int8 K/V"], ["What moves", "pages of K/V and the recurrent state"],
                      ["Falls back to", "reading it again, if evicted"], ["Store", "one for all cards, pinned memory"], ["Version", "Project Neo 1.0.0"]],
          "notes": [MACHINE.split(",")[0] + ", 24 Dec 2026. The move is a list of pages handed to the other card; no weights and no text are copied."]}, "neo-unity-handover.png")


ALL = {f.__name__: f for f in (models, context, writing, balance, engines, llama, scaling, cover, images, swift, handover)}
if __name__ == "__main__":
    for name in sys.argv[1:] or ALL:
        ALL[name]()
