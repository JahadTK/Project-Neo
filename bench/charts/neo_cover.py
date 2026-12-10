r"""Project Neo cover images in the stripes/card style of bench_themes.py. cover_a() is the README cover
(docs/images/neo-cover.png, written by release_charts.py); run this file directly to draw all three layouts
(A: stat cards, B: bars, C: banner) into NEO_CHART_OUT (default bench/charts/out).

Needs Pillow and the Windows fonts Georgia and Consolas (georgia.ttf, georgiab.ttf, consola.ttf, consolab.ttf); set
BENCH_FONTS to the folder holding them if it is not C:\Windows\Fonts. Numbers: tok/s on one P100, round-5 build
(Project Neo) and llama.cpp d264076 on the same card and model file."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image, ImageDraw  # noqa: E402
from bench_themes import F, text_w  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("NEO_CHART_OUT", os.path.join(HERE, "out"))

STRIPE_A, STRIPE_B = (12, 10, 17), (17, 14, 24)
INK, GREY, HEAD = (238, 234, 244), (160, 154, 176), (204, 140, 214)
RED, ORCHID, PERI = (228, 88, 104), (196, 118, 208), (122, 116, 200)
BORDER = (44, 38, 58)
SB, S, M, MB = "georgiab.ttf", "georgia.ttf", "consola.ttf", "consolab.ttf"
LINK = "github.com/JahadTK/Project-Neo"

neo = dict(fresh=90.9, py=142.6, md=151.8, read=673, write=63.8)
llama = dict(fresh=44.4, py=57.7, md=62.0, read=395, write=33.1)


def canvas(W, H):
    im = Image.new("RGB", (W, H), STRIPE_A)
    d = ImageDraw.Draw(im)
    band = 26
    for k in range(-H, W + H, 2 * band):
        d.polygon([(k, 0), (k + band, 0), (k + band - H, H), (k - H, H)], fill=STRIPE_B)
    return im, d


def card(d, box, r=18):
    d.rounded_rectangle(box, radius=r, fill=STRIPE_A, outline=BORDER, width=3)


def link_card(d, W, y):
    f = F(SB, 20)
    w = text_w(d, LINK, f)
    d.rounded_rectangle((W - 36 - w - 56, y, W - 36, y + 52), radius=14, fill=STRIPE_A, outline=BORDER, width=3)
    d.text((W - 36 - w - 28, y + 13), LINK, font=f, fill=HEAD)


def preview(d, W, H):
    if not os.environ.get("NEO_PREVIEW"):  # NEO_PREVIEW=1 marks the images as drafts
        return
    f = F("arialbd.ttf", 22)
    msg = "DRAFT - last known numbers"
    d.text((70, H - 50), msg, font=f, fill=(200, 30, 30))


# ---- A: hero with three big stat cards
def cover_a():
    W, H = 1600, 760
    im, d = canvas(W, H)
    d.text((100, 60), "Project Neo", font=F(SB, 76), fill=INK)
    d.text((104, 158), "Qwen4-35B-A3B on a single Tesla P100, with an engine written from scratch for it",
           font=F(S, 26), fill=GREY)
    stats = [("Writing", neo["fresh"], "tok/s, fresh text", llama["fresh"]),
             ("Code edits", neo["py"], "tok/s, with drafting", llama["py"]),
             ("Reading", neo["read"], "tok/s, a 39K-token prompt", llama["read"])]
    x0, gap, cw = 70, 30, (W - 70 - 36 - 2 * 30) // 3
    for i, (name, v, unit, ref) in enumerate(stats):
        x = x0 + i * (cw + gap)
        card(d, (x, 250, x + cw, 560))
        d.text((x + 34, 280), name, font=F(SB, 30), fill=HEAD)
        d.text((x + 30, 330), f"{v:.0f}" if v >= 100 else f"{v:.1f}", font=F(MB, 96), fill=RED)
        d.text((x + 34, 448), unit, font=F(S, 21), fill=GREY)
        d.text((x + 34, 494), f"llama.cpp, same card: {ref:g}", font=F(M, 21), fill=INK)
    d.text((100, 596), "3.25-bit GGUF (ISTA GSQ-RCO IQ3_XXS), every weight in VRAM - 16 GB, 64K context, int8 K/V",
           font=F(S, 21), fill=GREY)
    link_card(d, W, 640)
    preview(d, W, H)
    os.makedirs(OUT, exist_ok=True)
    im.save(os.path.join(OUT, "cover-a-stats.png"))


# ---- B: compact bars against llama.cpp on the same card
def cover_b():
    W, H = 1600, 820
    im, d = canvas(W, H)
    d.text((100, 56), "Project Neo", font=F(SB, 64), fill=INK)
    d.text((104, 138), "one Tesla P100, Qwen4-35B-A3B, against llama.cpp on the same card", font=F(S, 24), fill=GREY)
    card(d, (70, 200, W - 36, 650))
    rows = [("Fresh text", "fresh"), ("Code edits", "py"), ("Doc edits", "md"), ("Writing after a 39K read", "write")]
    xb, xr = 520, W - 160
    vmax = max(neo["md"], llama["md"])
    y = 236
    for lab, k in rows:
        d.text((100, y + 10), lab, font=F(SB, 24), fill=INK)
        d.text((100, y + 42), f"{neo[k] / llama[k]:.1f}x", font=F(S, 19), fill=GREY)
        for j, (v, col) in enumerate(((neo[k], RED), (llama[k], ORCHID))):
            yy = y + 6 + j * 34
            x1 = xb + (xr - xb) * v / vmax
            d.rectangle((xb, yy, x1, yy + 26), fill=col)
            d.line((x1, yy - 4, x1, yy + 30), fill=INK, width=2)
            d.text((x1 + 10, yy - 1), f"{v:.0f}" if v >= 100 else f"{v:.1f}", font=F(MB if j == 0 else M, 22), fill=INK)
        y += 100
    d.text((100, 610), "tokens / s, higher is better", font=F(S, 18), fill=GREY)
    for i, (lab, col) in enumerate((("Project Neo", RED), ("llama.cpp d264076", ORCHID))):
        x = 100 + i * 300
        d.rectangle((x, 676, x + 30, 696), fill=col)
        d.text((x + 42, 672), lab, font=F(S, 21), fill=INK)
    link_card(d, W, 712)
    preview(d, W, H)
    os.makedirs(OUT, exist_ok=True)
    im.save(os.path.join(OUT, "cover-b-bars.png"))


# ---- C: wide banner, numbers inline
def cover_c():
    W, H = 1600, 520
    im, d = canvas(W, H)
    card(d, (70, 60, W - 36, 400), r=24)
    d.text((110, 92), "Project Neo", font=F(SB, 70), fill=INK)
    d.text((114, 182), "Qwen4-35B-A3B on one Tesla P100. Built for this card, nothing borrowed.", font=F(S, 25), fill=GREY)
    items = [(neo["fresh"], "tok/s writing"), (neo["md"], "tok/s editing"), (neo["read"], "tok/s reading"),
             (16, "GB, all of it")]
    x = 110
    for v, lab in items:
        s = f"{v:.0f}" if v >= 100 or v == 16 else f"{v:.1f}"
        d.text((x, 248), s, font=F(MB, 64), fill=RED)
        d.text((x + 2, 330), lab, font=F(S, 20), fill=INK)
        x += 350
    link_card(d, W, 424)
    preview(d, W, H)
    os.makedirs(OUT, exist_ok=True)
    im.save(os.path.join(OUT, "cover-c-banner.png"))


if __name__ == "__main__":
    cover_a(); cover_b(); cover_c()
    print(OUT)
