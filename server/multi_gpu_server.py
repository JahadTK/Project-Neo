# Project Neo Unity: one model on several cards, one port (docs/UNITY-PLAN.md).
#
# Every card gets its own complete replica of the model, so a request runs on one card at full single-card speed and the
# cards add throughput rather than splitting one answer. The cards share one conversation store, so a conversation parked
# on one card can be resumed on another in ~20-50 ms instead of being read again.
#
# This file only sets up the cards; the HTTP side, the tokenizer and the request path are solo_server's, unchanged.
#
#   multi_gpu_server.py MODEL.gguf --gpus 0,1,2 [--port 8094] [--ctx 65536] [--lib PATH] [solo_server options]
#
# NEO_GPUS does the same as --gpus (server/run_unity.sh sets it).
import argparse
import ctypes
import os
import sys
import threading

import pool
import solo_server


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
    # --gpus is ours; everything else belongs to solo_server, so its --help stays the truth for the rest
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--gpus", default=os.environ.get("NEO_GPUS", ""))
    known, rest = ap.parse_known_args()
    gpus = parse_gpus(known.gpus)
    if len(gpus) < 2:
        sys.exit("multi_gpu_server: two cards or more are needed; for one card use server/solo_server.py")
    sys.argv = [sys.argv[0], *rest]
    solo_server.main(gpus=gpus)


if __name__ == "__main__":
    main()
