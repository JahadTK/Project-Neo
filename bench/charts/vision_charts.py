r"""Image input, for the wiki (not the README): 1) the encoder's time against image size, AVX-512 and AVX2
(neo-image-encode.png), 2) its agreement with llama.cpp (neo-image-agreement.png).

    python bench/charts/vision_charts.py          (writes into docs/images/wiki, or NEO_CHART_OUT if set)

Numbers: measured on the test machine during the 0.6.0 work, 14 Dec 2026 (i9-7900X, 10 cores, one image at a time, the
480-token cap; the encoder's threads default to the physical cores). Agreement: 11 images with "Describe this image.", 48
answer positions each, greedy, no reasoning; KL is the mean per position of llama.cpp's distribution against the engine's.
A: Neo's encoder rows into Neo's text model; B: llama.cpp's encoder rows into Neo's text model (the text model alone).
The final embeddings: llama.cpp given an exact fp32 copy of the projector and plain attention, the engine with its
reference switch that copies llama.cpp's two fp16 shortcuts. Needs Pillow and the Windows fonts Georgia and Consolas.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_themes as bt  # noqa: E402

OUT = os.environ.get("NEO_CHART_OUT", os.path.join(HERE, "..", "..", "docs", "images", "wiki"))
os.makedirs(OUT, exist_ok=True)
LINK = "github.com/JahadTK/Project-Neo"

# encode time in seconds: (image, as read, tokens, AVX-512, AVX2)
ENCODE = [("320 x 240", "as it is", 80, 0.76, 0.83),
          ("768 x 576", "as it is", 432, 5.8, 6.7),
          ("1024 x 768", "scaled to 800 x 576", 450, 6.1, 7.1),
          ("1920 x 400", "scaled to 1536 x 320", 480, 6.7, 7.8),
          ("400 x 1920", "scaled to 320 x 1536", 480, 6.8, 7.6)]

# KL mean per answer position against llama.cpp, and greedy top-1 agreement of 48: (image, tokens, KL A, KL B, top-1 A, top-1 B)
KL = [("Photo: a newspaper's front page", 300, 0.017, 0.022, 47, 46),
      ("Photo: maple leaves", 464, 0.013, 0.016, 46, 46),
      ("Illustration: a raccoon", 464, 0.033, 0.022, 46, 46),
      ("Screenshot: source code", 459, 0.009, 0.009, 45, 46),
      ("Screenshot: a cloud console", 459, 0.039, 0.045, 45, 44),
      ("Screenshot: CI checks", 464, 0.006, 0.006, 48, 47),
      ("Screenshot: a scanner program", 112, 0.032, 0.032, 43, 43),
      ("Chart: processor load", 279, 0.018, 0.018, 44, 44),
      ("Chart: a benchmark image", 460, 0.015, 0.018, 44, 45),
      ("Diagram: a VXLAN network", 455, 0.020, 0.017, 46, 45),
      ("Diagram: tunnel flows", 464, 0.012, 0.007, 44, 45)]
TEXT_KL = 0.023  # the same answer as plain text, no image: the text model's own distance to llama.cpp (44 of 48 top-1)

# final embeddings, strict comparison: (image, relative RMS difference)
EMB = [("Photo, 640 x 480", 2.7e-3), ("Photo, 928 x 512", 4.3e-4), ("Photo, 928 x 512 (second)", 5.2e-4),
       ("Chart, 992 x 288", 4.4e-4), ("Chart, 736 x 640", 7.3e-4), ("Diagram, 1120 x 416", 2.6e-4), ("Program window, 192 x 64", 1.8e-4)]

details = [["Processor", "Intel i9-7900X, 10 cores, AVX-512"],
           ["Threads", "one per physical core (default)"],
           ["Cap", "480 tokens a picture"],
           ["Encoder", "on the processor, inside the server"],
           ["Projector", "BF16 as released, read exactly"],
           ["Cards used", "none"]]

spec = {"theme": "stripes", "title": "Reading an image",
        "subtitle": "Project Neo's image encoder on the processor: seconds per picture, by its size",
        "sections": [{"name": "Encode time", "unit": "seconds", "suffix": " s", "better": "lower",
                      "rows": [{"label": im, "sub": f"{tok} tokens, {how}",
                                "values": [["a", a5], ["b", a2]]} for im, how, tok, a5, a2 in ENCODE]}],
        "legend": {"a": "AVX-512 kernels", "b": "AVX2 kernels"},
        "details": details,
        "notes": ["One image at a time. The time grows with the tokens an image becomes (one per 32 x 32 pixels), not with",
                  "its file size; an image is read once per conversation and kept while the conversation goes on.",
                  "While two cards write answers, an encode takes about 30% longer, and the cards lose no speed."],
        "link": LINK}
bt.fmt = lambda v: "-" if v is None else f"{v:.2f}" if v < 1 else f"{v:.1f}"  # seconds, as measured
bt.render(spec, os.path.join(OUT, "neo-image-encode.png"))

spec = {"theme": "stripes", "title": "Images, against llama.cpp",
        "subtitle": "How far Project Neo's answers about a picture are from llama.cpp's, per answer token",
        "sections": [{"name": "Answers: KL divergence from llama.cpp", "unit": "nats per answer token, mean of 48", "better": "lower",
                      "rows": [{"label": im, "sub": f"{tok} tokens · same top token {ta} and {tb} of 48",
                                "values": [["a", ka], ["b", kb]]} for im, tok, ka, kb, ta, tb in KL] +
                              [{"label": "Plain text: no image",
                                "values": [["a", TEXT_KL]]}]},
                     {"name": "The encoder's output: difference from llama.cpp's", "unit": "relative RMS, in units of 0.0001",
                      "better": "lower",
                      "rows": [{"label": im, "values": [["a", round(v * 1e4, 1)]]} for im, v in EMB]}],
        "legend": {"a": "Project Neo's encoder", "b": "llama.cpp's encoder, into Neo's text model"},
        "notes": ["With an image, Neo is as close to llama.cpp as it is on text alone. The encoder's output differs by",
                  "fp32 rounding (cosine 0.99999636 to 0.99999998), when llama.cpp is given an exact fp32 copy of the projector",
                  "and Neo copies its two fp16 shortcuts; with the BF16 file as released, llama.cpp rounds to BF16 (cosine 0.9996+)."],
        "link": LINK}
bt.fmt = lambda v: "-" if v is None else f"{v:.3f}" if v < 1 else f"{v:.1f}"  # nats; units of 0.0001
bt.render(spec, os.path.join(OUT, "neo-image-agreement.png"))
