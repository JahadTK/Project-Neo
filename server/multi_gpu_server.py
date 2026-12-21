# Project Neo Unity: one model on several cards, one port (docs/UNITY-PLAN.md).
#
# Every card gets its own complete replica of the model, so a request runs on one card at full single-card speed and the
# cards add throughput rather than splitting one answer. The cards share one conversation store, so a conversation parked
# on one card can be resumed on another in ~20-50 ms instead of being read again.
#
# This file only sets up the cards; the HTTP side, the tokenizer and the request path are neo_server's, unchanged.
#
#   multi_gpu_server.py MODEL.gguf --gpus 0,1,2 [--port 8094] [--ctx 65536] [--lib PATH] [neo_server options]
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
    """'0,1,2' -> [0, 1, 2]. Cards are the numbers nvidia-smi shows (CUDA_DEVICE_ORDER=PCI_BUS_ID)."""
    out = []
    for part in text.replace(" ", "").split(","):
        if not part:
            continue
        if not part.isdigit():
            raise SystemExit(f"--gpus: '{part}' is not a card number (give them as 0,1,2)")
        n = int(part)
        if n in out:
            raise SystemExit(f"--gpus: card {n} is listed twice")
        out.append(n)
    if not out:
        raise SystemExit("--gpus: at least one card is needed")
    return out


def main():
    # --gpus is ours; everything else belongs to neo_server, so its --help stays the truth for the rest
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--gpus", default=os.environ.get("NEO_GPUS", ""))
    ap.add_argument("--no-load", action="store_true")  # load_at_start = off
    known, rest = ap.parse_known_args()
    gpus = [] if known.no_load else parse_gpus(known.gpus)
    # one card works too: it is the same server, which can then take more cards while it runs (neo_server.add_card)
    sys.argv = [sys.argv[0], *rest]
    neo_server.main(gpus=gpus, load=not known.no_load)


if __name__ == "__main__":
    main()
