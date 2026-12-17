"""Project Neo 0.10.0: several conversations on one card, for the wiki's Several-Conversations page.

  python bench/charts/v0100_charts.py      (Pillow, and the fonts bench_themes.py names; NEO_CHART_OUT for the folder)

docs/images/wiki/neo-slots-writing.png   one to four conversations writing at once
docs/images/wiki/neo-slots-balance.png   reading and writing at the same time, for each balance setting

Numbers (16 Dec 2026, one Tesla P100, 0.10.0 and its development builds, three rounds each, mean; greedy, default drafting).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_themes as bt  # noqa: E402

OUT = os.environ.get("NEO_CHART_OUT", os.path.join(HERE, "..", "..", "docs", "images", "wiki"))
LINK = "github.com/JahadTK/Project-Neo"

# everyone writes: (all together, each) with short prompts and at 14K to 18K tokens of context; longest pause in ms
short = [(129.3, "129"), (140.2, "89 and 52"), (147.6, "59, 34, 55"), (148.4, "48, 28, 45, 28")]
deep = [(108.1, "108"), (120.0, "71 and 50"), (130.1, "47, 33, 50"), (130.6, "38, 26, 40, 27")]
# reading / writing, all together, for balance = writing, balanced, reading; then each at balanced. 1 + 1 and 1 + 3 are from
# development builds, the others from 0.10.0 (2 + 2 was measured on both: within 1.5%)
mixes = [("1 reads, 1 writes", (426, 656, 865), (76.1, 46.5, 20.2), "two conversations", "two conversations"),
         ("1 reads, 2 write", (431, 667, 874), (66.8, 44.9, 20.0), "three conversations", "balanced: 28 and 17 each"),
         ("2 read, 1 writes", (426, 667, 876), (67.0, 41.4, 18.4), "balanced: 333 each", "three conversations"),
         ("1 reads, 3 write", (430, 661, 867), (77.0, 48.4, 21.3), "four conversations", "balanced: 20, 11 and 17 each"),
         ("2 read, 2 write", (432, 672, 877), (66.8, 44.3, 19.8), "balanced: 336 each", "balanced: 28 and 17 each"),
         ("3 read, 1 writes", (427, 665, 877), (66.4, 41.5, 18.0), "balanced: 222 each", "four conversations")]
KEYS = ("a", "b", "c")


def writing():
    rows = [{"label": f"{i + 1} conversation{'s' if i else ''}", "sub": f"each: {a[1]} | {b[1]}", "values": [["a", a[0]], ["b", b[0]]]}
            for i, (a, b) in enumerate(zip(short, deep))]
    bt.render({"theme": "stripes", "title": "Several conversations on one card: everyone writes",
               "subtitle": "Qwen4-35B-A3B on one Tesla P100: up to four answers written side by side instead of one after the other",
               "sections": [{"name": "Writing, all conversations together", "unit": "tokens / s", "rows": rows}],
               "legend": {"a": "short prompts", "b": "at 14K to 18K tokens of context"},
               "details": [["Version", "0.10.0, development build"], ["Card", "one Tesla P100-PCIE-16GB"], ["Setting", "slots = 4"],
                           ["Context", "64K each, int8 K/V"], ["Measured", "only while all of them write"], ["Longest pause, short", "26 / 45 / 66 / 80 ms"],
                           ["Answers", "up to 700 tokens, greedy"], ["Runs", "three each, mean"]],
               "notes": ["Every conversation gets the same number of steps, so one whose drafts are accepted more often writes faster.",
                         "Test machine: Core i9-7900X, 92 GB DDR4. 16 Dec 2026, stock clocks, 175 W."],
               "link": LINK}, os.path.join(OUT, "neo-slots-writing.png"))


def balance():
    def rows(k, sub):
        out = []
        for m in mixes:
            if m[k] is None:
                continue
            out.append({"label": m[0], "sub": m[sub], "values": [[key, v] for key, v in zip(KEYS, m[k])]})
        return out
    bt.render({"theme": "stripes", "title": "Reading and writing at the same time, on one card",
               "subtitle": "Fresh 60K-token prompts are read while other conversations go on writing; the balance setting says who goes first",
               "sections": [{"name": "Prompt reading, all readers together", "unit": "tokens / s", "rows": rows(1, 3)},
                            {"name": "Writing, all writers together", "unit": "tokens / s", "rows": rows(2, 4)}],
               "legend": {"a": "writing first", "b": "balanced (default)", "c": "reading first"},
               "details": [["Version", "0.10.0"], ["Card", "one Tesla P100-PCIE-16GB"], ["Context", "80K each, int8 K/V"],
                           ["Reading alone", "1,041 tokens/s (four at once: 1,052)"], ["Writing alone", "90 to 112 tokens/s"], ["Writers' context", "15K to 19K tokens"],
                           ["Two conversations", "slots = 2"], ["Three and four", "slots = 4, prompts in turns"], ["Runs", "three each, mean"]],
               "notes": ["Measured only while the mix holds. 1 + 1 and 1 + 3 were measured on development builds; 2 + 2 on both, within 1.5%.",
                         "Test machine: Core i9-7900X, 92 GB DDR4. 16 Dec 2026, stock clocks, 175 W."],
               "link": LINK}, os.path.join(OUT, "neo-slots-balance.png"))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    writing()
    balance()
    print("wrote neo-slots-writing.png and neo-slots-balance.png to", OUT)
