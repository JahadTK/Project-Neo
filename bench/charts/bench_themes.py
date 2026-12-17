"""Benchmark result images for the engine READMEs, one theme per branch, in print styles (no dark gradients, glow or
rounded pills). A chart is a JSON spec:

{"theme": "datasheet" | "graphpaper" | "swiss" | "broadsheet" | "bauhaus",
 "title": "...", "subtitle": "...",
 "sections": [{"name": "Decode", "unit": "tokens / s", "better": "higher",
               "rows": [{"label": "1 stream", "sub": "400-token answer",
                         "values": [["ours", 92.1], ["llama.cpp", 41.0]]}]}],
 "legend": {"ours": "our engine, 1 card", "llama.cpp": "llama.cpp b..."},
 "settings": ["FNX_...=1 ...", "..."], "notes": ["...", "..."], "preview": false}

The first series of each row is "ours" (the accent colour); the others are drawn in the theme's neutral tones.
Usage: bench_themes.py SPEC.json OUT.png
Needs Pillow (pip install pillow) and the Windows fonts named below (or set BENCH_FONTS to a folder holding them).
Project Neo's images use the "stripes" theme only: Georgia (georgia, georgiab, georgiai) and Consolas (consola,
consolab).
"""
import json
import os
import sys

from PIL import Image, ImageDraw, ImageFont

FONTS = os.environ.get("BENCH_FONTS", r"C:\Windows\Fonts")


def F(name, size, variation=None):
    f = ImageFont.truetype(os.path.join(FONTS, name), size)
    if variation:
        try:
            f.set_variation_by_name(variation)
        except Exception:
            pass
    return f


def fmt(v):
    if v is None:
        return "-"
    if isinstance(v, int):
        return f"{v:,}" if v >= 10000 else str(v)
    if v < 5:  # perplexities and other small ratios: their differences are in the third and fourth decimal
        return f"{v:.4f}"
    return f"{v:.0f}" if v >= 200 else f"{v:.1f}"


def text_w(d, s, f):
    return d.textlength(s, font=f)


def hatch(d, box, colour, step=7, width=1):
    x0, y0, x1, y1 = box
    for k in range(int(x0 - (y1 - y0)), int(x1), step):
        a = (max(k, x0), y1 - max(0, max(k, x0) - k))
        b = (min(k + (y1 - y0), x1), y1 - (min(k + (y1 - y0), x1) - k))
        d.line([a, b], fill=colour, width=width)


def measure(spec):
    rows = sum(len(s["rows"]) for s in spec["sections"])
    series = max((len(r["values"]) for s in spec["sections"] for r in s["rows"]), default=1)
    return rows, series


# ---------------------------------------------------------------- shared layout
def row_h(r, th):
    n = len(r["values"])
    return max(th["bar_h"] * n + th["bar_gap"] * (n - 1), th.get("label_h", 0) if r.get("sub") else 0)


SUFFIX = ""  # after every value of the section being drawn: its "suffix", a short unit such as " ms"


def layout(spec, d, th, W):
    """Draw sections as horizontal bars; returns the y after the last row."""
    global SUFFIX
    y = th["top"]
    x_label, x_bar, x_end = th["x_label"], th["x_bar"], W - th["right"]
    for sec in spec["sections"]:
        if th.get("card"):                       # optional box behind the whole section, drawn first
            rows_h = sum(row_h(r, th) + th["row_gap"] for r in sec["rows"]) - th["row_gap"]
            pad = th.get("card_pad", 24)
            th["card"](d, y, y + 2 * pad + th["section_h"] + rows_h)
            y += pad
        SUFFIX = sec.get("suffix", "")
        y = th["section"](d, sec, y)
        scale = max((v for r in sec["rows"] for _, v in r["values"] if v is not None), default=1) * 1.08
        for r in sec["rows"]:
            h = row_h(r, th)
            th["row_label"](d, r, x_label, y, h)
            for i, (name, v) in enumerate(r["values"]):
                yy = y + i * (th["bar_h"] + th["bar_gap"])
                w = 0 if v is None else (x_end - 90 - x_bar) * v / scale
                th["bar"](d, (x_bar, yy, x_bar + w, yy + th["bar_h"]), i, v, name)
            y += h + th["row_gap"]
        if th.get("card"):
            y += th.get("card_pad", 24) - th["row_gap"]
        y += th["section_gap"]
    return y


# ---------------------------------------------------------------- theme: datasheet (engineering data sheet, print)
def theme_datasheet(spec):
    W = 1600
    paper, ink, faint, accent = (244, 241, 234), (24, 24, 24), (150, 146, 138), (217, 72, 15)
    narrow_b, narrow, mono = "ARIALNB.TTF", "ARIALN.TTF", "consola.ttf"
    rows, series = measure(spec)
    H = spec.get("_H", 3200)
    im = Image.new("RGB", (W, H), paper)
    d = ImageDraw.Draw(im)
    # frame and title block, like a data sheet header
    d.rectangle((40, 40, W - 40, H - 40), outline=ink, width=3)
    d.line((40, 150, W - 40, 150), fill=ink, width=2)
    d.text((70, 58), spec["title"].upper(), font=F(narrow_b, 46), fill=ink)
    d.text((70, 112), spec["subtitle"], font=F(narrow, 22), fill=(70, 70, 70))
    tag = "DATA SHEET"
    d.rectangle((W - 300, 40, W - 40, 150), outline=ink, width=2)
    d.text((W - 270, 62), tag, font=F(narrow_b, 30), fill=ink)
    d.text((W - 270, 104), spec.get("sheet_id", ""), font=F(mono, 20), fill=(70, 70, 70))

    def section(d, sec, y):
        d.text((70, y), sec["name"].upper(), font=F(narrow_b, 28), fill=ink)
        unit = f'{sec["unit"]}  ({sec.get("better", "higher")} is better)'
        d.text((70 + text_w(d, sec["name"].upper(), F(narrow_b, 28)) + 20, y + 7), unit, font=F(narrow, 20), fill=faint)
        d.line((70, y + 42, W - 70, y + 42), fill=ink, width=1)
        return y + 60

    def row_label(d, r, x, y, h):
        d.text((x, y), r["label"], font=F(narrow_b, 23), fill=ink)
        if r.get("sub"):
            d.text((x, y + 28), r["sub"], font=F(narrow, 18), fill=faint)

    def bar(d, box, i, v, name):
        x0, y0, x1, y1 = box
        if v is None:
            d.text((x0, y0 + 1), "not measured", font=F(narrow, 19), fill=faint)
            return
        if i == 0:
            d.rectangle(box, fill=accent)
        else:
            d.rectangle(box, outline=ink, width=1)
            hatch(d, box, ink)
        d.text((x1 + 10, y0 - 1), fmt(v), font=F(mono, 21) if i else F("consolab.ttf", 21), fill=ink)

    th = dict(top=180, x_label=70, x_bar=470, right=70, bar_h=24, bar_gap=6, row_gap=22, section_gap=26,
              section=section, row_label=row_label, bar=bar)
    y = layout(spec, d, th, W)
    # legend
    x = 70
    for i, (k, lab) in enumerate(spec.get("legend", {}).items()):
        box = (x, y + 4, x + 34, y + 22)
        (d.rectangle(box, fill=accent) if i == 0 else (d.rectangle(box, outline=ink), hatch(d, box, ink, 5)))
        d.text((x + 44, y), lab, font=F(narrow, 20), fill=ink)
        x += 60 + text_w(d, lab, F(narrow, 20)) + 40
    y += 46
    if spec.get("settings"):
        d.rectangle((70, y, W - 70, y + 24 + 34 * len(spec["settings"])), outline=ink, width=1)
        d.text((86, y + 8), "SETTINGS", font=F(narrow_b, 18), fill=faint)
        for i, s in enumerate(spec["settings"]):
            d.text((200, y + 8 + i * 34), s, font=F(mono, 20), fill=ink)
        y += 40 + 34 * len(spec["settings"])
    for i, n in enumerate(spec.get("notes", [])):
        d.text((70, y + i * 28), n, font=F(narrow, 19), fill=(80, 80, 80))
    return im, y + 28 * len(spec.get("notes", []))


# ---------------------------------------------------------------- theme: slate (serif plot on a plain slate ground)
def theme_graphpaper(spec):
    W = 1600
    # near-black diagonal stripes with a violet cast; cool white ink, orchid headings; series colours from one
    # rose-violet family: ours rose red, then orchid, periwinkle and blush
    stripe_a, stripe_b = (12, 10, 17), (17, 14, 24)
    paper, ink, grey, head = stripe_a, (238, 234, 244), (160, 154, 176), (204, 140, 214)
    series_cols = [(228, 88, 104), (196, 118, 208), (122, 116, 200), (232, 168, 182)]
    blue = series_cols[0]
    serif_b, serif, mono = "georgiab.ttf", "georgia.ttf", "consola.ttf"
    rows, series = measure(spec)
    H = spec.get("_H", 3200)
    im = Image.new("RGB", (W, H), paper)
    d = ImageDraw.Draw(im)
    band = 26                                    # stripe width along x, at 45 degrees
    for k in range(-H, W + H, 2 * band):
        d.polygon([(k, 0), (k + band, 0), (k + band - H, H), (k - H, H)], fill=stripe_b)
    d.text((100, 50), spec["title"], font=F(serif_b, 42), fill=ink)
    d.text((100, 104), spec["subtitle"], font=F(serif, 21), fill=grey)

    def section(d, sec, y):
        d.text((100, y), sec["name"], font=F(serif_b, 28), fill=head)
        d.text((100, y + 36), f'{sec["unit"]}, {sec.get("better", "higher")} is better', font=F(serif, 18), fill=grey)
        return y + 72

    def row_label(d, r, x, y, h):
        d.text((x, y), r["label"], font=F(serif_b, 22), fill=ink)
        if r.get("sub"):
            d.text((x, y + 28), r["sub"], font=F(serif, 17), fill=grey)

    def bar(d, box, i, v, name):
        x0, y0, x1, y1 = box
        if v is None:
            d.text((x0, y0 + 1), "not measured", font=F(serif, 18), fill=grey)
            return
        col = series_cols[min(i, 3)]
        d.rectangle(box, fill=col)
        d.line((x1, y0 - 4, x1, y1 + 4), fill=ink, width=2)   # a tick at the value, as plotted by hand
        d.text((x1 + 10, y0 - 1), fmt(v) + SUFFIX, font=F("consolab.ttf" if i == 0 else mono, 21), fill=ink)

    # every section sits on a rounded card: the darker ground inside, the lighter stripe colour as its border
    card_x0, card_x1, card_r = 70, W - 36, 18
    card_border = tuple(spec.get("card_border", (44, 38, 58)))   # a few shades above stripe_b so it reads on the stripes

    def card(d, y0, y1):
        d.rounded_rectangle((card_x0, y0, card_x1, y1), radius=card_r, fill=stripe_a, outline=card_border, width=3)

    th = dict(top=160, x_label=100, x_bar=470, right=60, bar_h=24, bar_gap=6, row_gap=20, section_gap=22,
              section=section, row_label=row_label, bar=bar, card=card, card_pad=24, section_h=72, label_h=50)
    y = layout(spec, d, th, W)
    x = 100
    for i, (k, lab) in enumerate(spec.get("legend", {}).items()):
        col = series_cols[min(i, 3)]
        d.rectangle((x, y + 4, x + 30, y + 22), fill=col)
        d.text((x + 40, y), lab, font=F(serif, 19), fill=ink)
        x += 80 + text_w(d, lab, F(serif, 19))
    y += 48
    # "details": [[key, value], ...] - the run's particulars (draft acceptance, context, KV, load, VRAM, ...) in a
    # three-column grid under a hairline, keys in the heading colour, values in ink
    details = spec.get("details", [])
    if details:
        cols, col_w = 3, (W - 160) // 3
        nrow = (len(details) + cols - 1) // cols
        card(d, y, y + 24 + 38 + 54 * nrow + 14)
        y += 24
        d.text((100, y), "Run details", font=F(serif_b, 22), fill=head)
        y += 38
        for n, (k, v) in enumerate(details):
            cx, cy = 100 + (n % cols) * col_w, y + (n // cols) * 54
            d.text((cx, cy), k, font=F(serif, 16), fill=grey)
            d.text((cx, cy + 20), str(v), font=F(mono, 20), fill=ink)
        y += 54 * nrow + 14 + 22
    for i, s in enumerate(spec.get("settings", [])):
        d.text((100, y + i * 34), s, font=F(mono, 20), fill=ink)
    y += 34 * len(spec.get("settings", [])) + 14
    notes = spec.get("notes", [])
    for i, n in enumerate(notes):
        d.text((100, y + i * 28), n, font=F("georgiai.ttf", 18), fill=grey)
    y_end = y + 28 * len(notes)
    # spec "link": the project's address on its own small card, bottom right, in the same card style as the sections
    link = spec.get("link")
    if link:
        lf = F(serif_b, 20)
        lw = text_w(d, link, lf)
        y0 = y_end + 10
        d.rounded_rectangle((card_x1 - lw - 56, y0, card_x1, y0 + 52), radius=14, fill=stripe_a, outline=card_border, width=3)
        d.text((card_x1 - lw - 28, y0 + 13), link, font=lf, fill=head)
        y_end = y0 + 52
    return im, y_end


# ---------------------------------------------------------------- theme: swiss (international typographic poster)
def theme_swiss(spec):
    W = 1600
    white, black, red, mid = (255, 255, 255), (0, 0, 0), (227, 6, 19), (150, 150, 150)
    rows, series = measure(spec)
    H = spec.get("_H", 3200)
    im = Image.new("RGB", (W, H), white)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 36, H), fill=red)
    big = F("bahnschrift.ttf", 76, "Bold")
    d.text((90, 50), spec["title"], font=big, fill=black)
    d.text((92, 150), spec["subtitle"], font=F("bahnschrift.ttf", 24, "Light"), fill=black)
    d.line((90, 205, W - 70, 205), fill=black, width=4)

    def section(d, sec, y):
        d.text((90, y), sec["name"].upper(), font=F("bahnschrift.ttf", 30, "Bold"), fill=red)
        d.text((90, y + 40), f'{sec["unit"]} / {sec.get("better", "higher")} is better',
               font=F("bahnschrift.ttf", 19, "Light"), fill=black)
        return y + 82

    def row_label(d, r, x, y, h):
        d.text((x, y), r["label"], font=F("bahnschrift.ttf", 25, "SemiBold"), fill=black)
        if r.get("sub"):
            d.text((x, y + 30), r["sub"], font=F("bahnschrift.ttf", 18, "Light"), fill=black)

    def bar(d, box, i, v, name):
        x0, y0, x1, y1 = box
        if v is None:
            d.text((x0, y0), "not measured", font=F("bahnschrift.ttf", 19, "Light"), fill=mid)
            return
        d.rectangle(box, fill=red if i == 0 else (black if i == 1 else mid))
        d.text((x1 + 12, y0 - 4), fmt(v), font=F("bahnschrift.ttf", 26, "Bold" if i == 0 else "Regular"), fill=black)

    th = dict(top=240, x_label=90, x_bar=500, right=60, bar_h=26, bar_gap=6, row_gap=22, section_gap=30,
              section=section, row_label=row_label, bar=bar)
    y = layout(spec, d, th, W)
    x = 90
    for i, (k, lab) in enumerate(spec.get("legend", {}).items()):
        d.rectangle((x, y + 6, x + 26, y + 24), fill=red if i == 0 else (black if i == 1 else mid))
        d.text((x + 36, y), lab, font=F("bahnschrift.ttf", 20), fill=black)
        x += 80 + text_w(d, lab, F("bahnschrift.ttf", 20))
    y += 50
    d.line((90, y, W - 70, y), fill=black, width=2)
    y += 16
    for i, s in enumerate(spec.get("settings", [])):
        d.text((90, y + i * 34), s, font=F("consola.ttf", 20), fill=black)
    y += 34 * len(spec.get("settings", [])) + 12
    for i, n in enumerate(spec.get("notes", [])):
        d.text((90, y + i * 28), n, font=F("bahnschrift.ttf", 18, "Light"), fill=black)
    return im, y + 28 * len(spec.get("notes", []))


# ---------------------------------------------------------------- theme: broadsheet (newspaper markets page)
def theme_broadsheet(spec):
    W = 1600
    paper, ink, green, grey, rule = (241, 238, 228), (28, 26, 22), (46, 77, 58), (138, 132, 120), (90, 86, 78)
    rows, series = measure(spec)
    H = spec.get("_H", 3200)
    im = Image.new("RGB", (W, H), paper)
    d = ImageDraw.Draw(im)
    d.line((60, 44, W - 60, 44), fill=ink, width=4)
    d.line((60, 52, W - 60, 52), fill=ink, width=1)
    d.text((60, 66), spec["title"], font=F("georgiab.ttf", 50), fill=ink)
    d.text((62, 132), spec["subtitle"], font=F("georgiai.ttf", 22), fill=rule)
    d.line((60, 176, W - 60, 176), fill=ink, width=1)
    d.text((W - 60 - text_w(d, spec.get("dateline", ""), F("georgia.ttf", 18)), 24), spec.get("dateline", ""),
           font=F("georgia.ttf", 18), fill=rule)

    def section(d, sec, y):
        d.text((60, y), sec["name"].upper(), font=F("georgiab.ttf", 24), fill=ink)
        d.text((60 + text_w(d, sec["name"].upper(), F("georgiab.ttf", 24)) + 16, y + 4),
               f'{sec["unit"]}, {sec.get("better", "higher")} is better', font=F("georgiai.ttf", 18), fill=grey)
        d.line((60, y + 38, W - 60, y + 38), fill=rule, width=1)
        return y + 56

    def row_label(d, r, x, y, h):
        d.text((x, y), r["label"], font=F("georgiab.ttf", 22), fill=ink)
        if r.get("sub"):
            d.text((x, y + 28), r["sub"], font=F("georgiai.ttf", 17), fill=grey)

    def bar(d, box, i, v, name):
        x0, y0, x1, y1 = box
        if v is None:
            d.text((x0, y0), "not measured", font=F("georgiai.ttf", 18), fill=grey)
            return
        d.rectangle(box, fill=green if i == 0 else (grey if i == 1 else (190, 184, 170)))
        d.text((x1 + 10, y0 - 1), fmt(v), font=F("georgiab.ttf" if i == 0 else "georgia.ttf", 21), fill=ink)

    th = dict(top=200, x_label=60, x_bar=480, right=60, bar_h=24, bar_gap=6, row_gap=20, section_gap=26,
              section=section, row_label=row_label, bar=bar)
    y = layout(spec, d, th, W)
    x = 60
    for i, (k, lab) in enumerate(spec.get("legend", {}).items()):
        d.rectangle((x, y + 4, x + 30, y + 22), fill=green if i == 0 else (grey if i == 1 else (190, 184, 170)))
        d.text((x + 40, y), lab, font=F("georgia.ttf", 19), fill=ink)
        x += 80 + text_w(d, lab, F("georgia.ttf", 19))
    y += 46
    d.line((60, y, W - 60, y), fill=rule, width=1)
    y += 14
    for i, s in enumerate(spec.get("settings", [])):
        d.text((60, y + i * 34), s, font=F("cour.ttf", 20), fill=ink)
    y += 34 * len(spec.get("settings", [])) + 12
    for i, n in enumerate(spec.get("notes", [])):
        d.text((60, y + i * 28), n, font=F("georgiai.ttf", 18), fill=rule)
    return im, y + 28 * len(spec.get("notes", []))


# ---------------------------------------------------------------- theme: bauhaus (primary blocks on cream)
def theme_bauhaus(spec):
    W = 1600
    cream, black, blue, yellow, red, grey = (240, 234, 218), (20, 20, 20), (30, 72, 160), (240, 190, 30), (200, 40, 40), (120, 116, 108)
    rows, series = measure(spec)
    H = spec.get("_H", 3200)
    im = Image.new("RGB", (W, H), cream)
    d = ImageDraw.Draw(im)
    d.rectangle((W - 260, 0, W, 200), fill=yellow)
    d.ellipse((W - 210, 40, W - 90, 160), fill=red)
    d.rectangle((0, 0, 60, 200), fill=blue)
    d.text((100, 52), spec["title"], font=F("bahnschrift.ttf", 60, "Bold"), fill=black)
    d.text((102, 132), spec["subtitle"], font=F("bahnschrift.ttf", 22), fill=black)
    d.rectangle((100, 200, W - 300, 208), fill=black)

    def section(d, sec, y):
        d.rectangle((100, y + 4, 124, y + 28), fill=blue)
        d.text((136, y - 2), sec["name"].upper(), font=F("bahnschrift.ttf", 30, "Bold"), fill=black)
        d.text((136, y + 38), f'{sec["unit"]}, {sec.get("better", "higher")} is better', font=F("bahnschrift.ttf", 19, "Light"), fill=grey)
        return y + 82

    def row_label(d, r, x, y, h):
        d.text((x, y), r["label"], font=F("bahnschrift.ttf", 24, "SemiBold"), fill=black)
        if r.get("sub"):
            d.text((x, y + 30), r["sub"], font=F("bahnschrift.ttf", 18, "Light"), fill=grey)

    def bar(d, box, i, v, name):
        x0, y0, x1, y1 = box
        if v is None:
            d.text((x0, y0), "not measured", font=F("bahnschrift.ttf", 19, "Light"), fill=grey)
            return
        d.rectangle(box, fill=blue if i == 0 else (black if i == 1 else grey))
        d.text((x1 + 12, y0 - 3), fmt(v), font=F("bahnschrift.ttf", 24, "Bold" if i == 0 else "Regular"), fill=black)

    th = dict(top=240, x_label=100, x_bar=510, right=60, bar_h=26, bar_gap=6, row_gap=22, section_gap=30,
              section=section, row_label=row_label, bar=bar)
    y = layout(spec, d, th, W)
    x = 100
    for i, (k, lab) in enumerate(spec.get("legend", {}).items()):
        d.rectangle((x, y + 6, x + 26, y + 24), fill=blue if i == 0 else (black if i == 1 else grey))
        d.text((x + 36, y), lab, font=F("bahnschrift.ttf", 20), fill=black)
        x += 80 + text_w(d, lab, F("bahnschrift.ttf", 20))
    y += 50
    for i, s in enumerate(spec.get("settings", [])):
        d.text((100, y + i * 34), s, font=F("consola.ttf", 20), fill=black)
    y += 34 * len(spec.get("settings", [])) + 12
    for i, n in enumerate(spec.get("notes", [])):
        d.text((100, y + i * 28), n, font=F("bahnschrift.ttf", 18, "Light"), fill=grey)
    return im, y + 28 * len(spec.get("notes", []))


THEMES = {"datasheet": theme_datasheet, "graphpaper": theme_graphpaper, "stripes": theme_graphpaper, "swiss": theme_swiss,
          "broadsheet": theme_broadsheet, "bauhaus": theme_bauhaus}


def render(spec, out):
    _, y_end = THEMES[spec["theme"]](dict(spec))
    pad = {"datasheet": 70, "graphpaper": 60, "stripes": 60, "swiss": 70, "broadsheet": 60, "bauhaus": 70}[spec["theme"]]
    im, _ = THEMES[spec["theme"]](dict(spec, _H=int(y_end + pad + (40 if spec.get("preview") else 0))))
    if spec.get("preview"):
        d = ImageDraw.Draw(im)
        f = F("arialbd.ttf", 26)
        msg = "PREVIEW - placeholder numbers"
        d.text((im.width - 60 - d.textlength(msg, font=f), im.height - 70), msg, font=f, fill=(200, 30, 30))
    im.save(out)


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as fh:
        render(json.load(fh), sys.argv[2])
    print(sys.argv[2])
