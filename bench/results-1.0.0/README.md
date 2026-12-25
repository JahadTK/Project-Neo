Measurements of Project Neo 1.0.0, 24 December 2026 (Tesla P100-PCIE-16GB, stock clocks, 175 W; Core i9-7900X, 92 GB DDR4; nothing else running).

- `MODEL_CARDS-PART.json`: `bench/matrix.py`. `one`: one conversation; `two`, `four`: that many at once; `long`: one that grows to 900K tokens; `deep2`, `deep4`: several long ones.
- `old1.txt` to `new3.txt` and their `.json` files: 0.11.1 and 1.0.0 alternating on one card (Scream-P100's `bench.py`, and `bench/cards.py`).
- `cardsN-RUN-CASE.json`: `bench/cards.py` with a copy of the model on each of N cards.
- `ppl-MODEL-TEXT-CHUNK.txt`: `neo_cli --ppl` (Q4_K_XL on two cards, the others on one); `ppl-pair-...`: those others on two cards.
- `variants-MODEL.jsonl`: `bench/variants.py`, without the texts. `handover.json`: `bench/handover.py`.

`bench/charts/v100_charts.py` draws the charts from these files.
