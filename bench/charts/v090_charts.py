"""Project Neo 0.9.0: the README's two images, from the 0.9.0 release measurements (0.8.0 measured in the same runs).

  python bench/charts/v090_charts.py      (Pillow, and the fonts bench_themes.py names; NEO_CHART_OUT for the folder)

docs/images/neo-unity-cover.png    the cover: what one card and three cards write, and how fast a prompt is read
docs/images/neo-unity-scaling.png  how the cards add up, one to three

Numbers (15 Dec 2026, the test machine: Core i9-7900X, 92 GB DDR4, three Tesla P100-PCIE-16GB, stock clocks, 175 W):
- several cards: bench/cards.py, a fresh several-card server per run, two runs per card count, greedy, 64K context. Per
  request: generated tokens over the time spent generating them (prompt reading excluded). Sum: every token generated
  inside the common decode window (from the last first token to the first last token), over the window's length.
- prompt reading on several cards: bench/cards.py --case read, a fresh prompt of about 60K tokens on every card at the same
  moment, two prompts per run, three runs per card count. Each prompt's rate: its tokens over the time spent reading them.
  Sum: the tokens all cards read inside the common reading window (from the last card's start to the first one's end), over
  the window's length.
- prompt reading on the cover: fresh prompts of about 4K, 15K and 64K tokens, four runs each, one card.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_themes as bt  # noqa: E402
import neo_cover as nc  # noqa: E402

OUT = os.environ.get("NEO_CHART_OUT", os.path.join(HERE, "..", "..", "docs", "images"))
LINK = "github.com/JahadTK/Project-Neo"

cards = {
    "fresh": [dict(cards=1, per=108.4, sum=108.2), dict(cards=2, per=108.6, sum=216.9), dict(cards=3, per=108.6, sum=325.0)],
    "read": [dict(cards=1, per=1050.8, sum=1050.8), dict(cards=2, per=1049.5, sum=2099.4), dict(cards=3, per=1044.6, sum=3135.1)],
}
before = {"fresh": [107.9, 217.1, 323.7], "read": [895.8, 1798.8, 2667.7]}  # 0.8.0, same runs, same method
reading = dict(p4k=1033.2, p15k=1045.9, p64k=1051.9)
before_reading = dict(p4k=897.4, p15k=895.9, p64k=894.1)


def cover():
    W, H = 1600, 780
    im, d = nc.canvas(W, H)
    F, SB, S, MB, M = nc.F, nc.SB, nc.S, nc.MB, nc.M
    d.text((100, 58), "Project Neo", font=F(SB, 72), fill=nc.INK)
    d.text((104, 154), "Qwen4-35B-A3B on the Tesla P100s you have: an engine written from scratch, one port for every card",
           font=F(S, 25), fill=nc.GREY)
    f = cards["fresh"]
    one, three = f[0], f[-1]
    b = before_reading
    stats = [("Three cards", f"{three['sum']:.0f}", "tokens/s written, three conversations at once",
              f"{three['sum'] / one['sum']:.2f}x one card"),
             ("One card", f"{one['per']:.0f}", "tokens/s written, one conversation",
              f"0.8.0: {before['fresh'][0]:.0f}"),
             ("Reading", f"{reading['p64k']:.0f}", "tokens/s, a fresh 64K-token prompt",
              f"0.8.0: {b['p64k']:.0f}")]
    x0, gap = 70, 30
    cw = (W - 70 - 36 - 2 * gap) // 3
    for i, (name, v, unit, ref) in enumerate(stats):
        x = x0 + i * (cw + gap)
        nc.card(d, (x, 246, x + cw, 566))
        d.text((x + 34, 276), name, font=F(SB, 30), fill=nc.HEAD)
        d.text((x + 30, 326), v, font=F(MB, 96), fill=nc.RED)
        d.text((x + 34, 444), unit, font=F(S, 21), fill=nc.GREY)
        d.text((x + 34, 490), ref, font=F(M, 21), fill=nc.INK)
    d.text((100, 602), "3.25-bit GGUF (ISTA GSQ-RCO IQ3_XXS, or UkisAI's Swift), every weight in VRAM on each card - 16 GB each, up to 1M context",
           font=F(S, 21), fill=nc.GREY)
    d.text((100, 636), "Writing speeds with prompt reading left out; drafting on, answers checked by the model. OpenAI and Anthropic APIs.",
           font=F(S, 21), fill=nc.GREY)
    nc.link_card(d, W, 690)
    nc.preview(d, W, H)
    os.makedirs(OUT, exist_ok=True)
    im.save(os.path.join(OUT, "neo-unity-cover.png"))


def crow(s, case):
    one = cards[case][0]["sum"]
    n = s["cards"]
    what = "conversation" if case == "fresh" else "prompt"
    return {"label": f"{n} card{'s' if n > 1 else ''}, {n} {what}{'s' if n > 1 else ''} at once",
            "sub": f"{s['sum'] / n:.{1 if case == 'fresh' else 0}f} per card · {s['sum'] / one:.2f}x one card · 0.8.0: {before[case][n - 1]:.0f}",
            "values": [["a", s["per"]], ["b", s["sum"]]]}


def scaling():
    spec = {"theme": "stripes", "title": "One model, one port, the cards you have",
            "subtitle": "Qwen4-35B-A3B: each card keeps a complete copy, so every answer and every prompt keeps its speed, and the rates add up",
            "sections": [{"name": "Fresh text: 12 answers of 300 tokens", "unit": "tokens / s", "rows": [crow(s, "fresh") for s in cards["fresh"]]},
                         {"name": "Prompt reading: a fresh 60K-token prompt on every card", "unit": "tokens / s", "rows": [crow(s, "read") for s in cards["read"]]}],
            "legend": {"a": "rate of each conversation or prompt",
                       "b": "sum of the rates, all cards together"},
            "details": [["Version", "0.9.0"],
                        ["Model", "ISTA GSQ-RCO IQ3_XXS, 3.25 bpw"],
                        ["Cards", "Tesla P100-PCIE-16GB, x16 / x16 / x8"],
                        ["Context", "64K per card, int8 K/V"],
                        ["Prompts", "the same on every card, greedy"],
                        ["Writing rate", "tokens / time writing them"],
                        ["Reading rate", "tokens / time reading them"],
                        ["Sum", "tokens / common window"],
                        ["Three cards", f"{cards['fresh'][2]['sum']:.0f} tokens/s written, {cards['read'][2]['sum']:.0f} read"],
                        ["Runs", "writing: two, reading: three, mean"]],
            "notes": ["Test machine: Core i9-7900X, 92 GB DDR4, three P100s (the third on x8). 15-16 Dec 2026, stock clocks, 175 W, nothing else running.",
                      "The common window runs from the last card's start to the first one's end: all cards are writing in it, or all are reading, never both."],
            "link": LINK}
    bt.render(spec, os.path.join(OUT, "neo-unity-scaling.png"))


if __name__ == "__main__":
    cover()
    scaling()
    print("wrote", os.path.join(OUT, "neo-unity-cover.png"), "and neo-unity-scaling.png")
