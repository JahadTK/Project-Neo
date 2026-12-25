# Project Neo Unity: one model on several cards, one port (docs/UNITY-PLAN.md).
#
# Every card gets its own complete replica of the model, so a request runs on one card at full single-card speed and the
# cards add throughput rather than splitting one answer. The cards share one conversation store, so a conversation parked
# on one card can be resumed on another in ~20-50 ms instead of being read again.
#
# This file only sets up the cards; the HTTP side, the tokenizer and the request path are neo_server's, unchanged.
#
#   multi_gpu_server.py MODEL.gguf --gpus 0,1,2 [--port 8094] [--ctx 65536] [--lib PATH] [neo_server options]
#   multi_gpu_server.py MODEL.gguf --gpus 0+1 [...]: cards 0 and 1 work as one, for a model too large for one card
#   multi_gpu_server.py MODEL.gguf --no-load [...]: no card at start; cards are added by hand (./neo load, the web page)
#
# NEO_GPUS does the same as --gpus (server/run_unity.sh sets it).
import argparse
import ctypes
import os
import sys
import threading

import pool
import neo_server


def parse_gpus(text):
    """'0,1,2' -> ([0, 1, 2], None); '0+1' (two cards as one) -> ([0], {0: 1}). Cards are the numbers nvidia-smi shows
    (CUDA_DEVICE_ORDER=PCI_BUS_ID)."""
    out, pairs, seen = [], {}, set()
    for part in text.replace(" ", "").split(","):
        if not part:
            continue
        both = part.split("+")
        if len(both) > 2 or not all(x.isdigit() for x in both):
            raise SystemExit(f"--gpus: '{part}' is not a card number (give them as 0,1,2, or as 0+1 for two cards that work as one)")
        for n in map(int, both):
            if n in seen:
                raise SystemExit(f"--gpus: card {n} is listed twice")
            seen.add(n)
        out.append(int(both[0]))
        if len(both) == 2:
            pairs[int(both[0])] = int(both[1])
    if not out:
        raise SystemExit("--gpus: at least one card is needed")
    if pairs and len(pairs) != len(out):
        raise SystemExit("--gpus: either every card works alone (0,1,2) or all work in pairs (0+1)")
    return out, pairs or None


def main():
    # --gpus is ours; everything else belongs to neo_server, so its --help stays the truth for the rest
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--gpus", default=os.environ.get("NEO_GPUS", ""))
    ap.add_argument("--no-load", action="store_true")  # load_at_start = off
    known, rest = ap.parse_known_args()
    gpus, pairs = parse_gpus(known.gpus) if known.gpus or not known.no_load else ([], None)
    if known.no_load:
        gpus, pairs = [], None if pairs is None else {}  # whether cards work in pairs has to be known: they share one conversation store
    # one card works too: it is the same server, which can then take more cards while it runs (neo_server.add_card)
    sys.argv = [sys.argv[0], *rest]
    neo_server.main(gpus=gpus, load=not known.no_load, pairs=pairs)


if __name__ == "__main__":
    main()
