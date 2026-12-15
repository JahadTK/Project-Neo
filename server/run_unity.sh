#!/bin/bash
# run_unity.sh [CTX] [GPUS] [PORT] [extra server args]: Project Neo Unity multi-GPU server.
# GPUS: comma-separated GPU indices (e.g., 0,1,2). Each GPU runs one worker thread.
# All workers share the same model file and n-gram table (memory-mapped).
CTX=${1:-65536}; GPUS=${2:-0}; PORT=${3:-8094}; shift 3 2>/dev/null || shift $#
D=$(cd "$(dirname "$0")" && pwd)
# a SOLO_X of the user's (the names before 0.8.0, honoured in 0.8 and 0.9) counts as NEO_X before the defaults below; the
# server notes it in its log
for v in ${!SOLO_@}; do n=NEO_${v#SOLO_}; [ -n "${!n+x}" ] || export "$n=${!v}"; done
N=$(python3 -B "$D/../setup/neo_cli.py" _paths 2>/dev/null)   # model, python, library, n-gram source
M=${NEO_MODEL:-$(sed -n 1p <<< "$N")}
M=${M:-$HOME/models/Qwen4-35B-A3B-GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}
[ -f "$M" ] || { echo "model not found: $M (set NEO_MODEL, or run ./neo setup)" >&2; exit 1; }
[ -e "${M/-00001-of-00002.gguf/-00002-of-00002.gguf}" ] || {
  echo "n-gram table not found as split 2 next to $M (see the README, or run ./neo setup)" >&2; exit 1; }
PYTHON=${PYTHON:-$(sed -n 2p <<< "$N")}
if [ -z "$NEO_LIB" ]; then
  NEO_LIB=$(sed -n 3p <<< "$N")
  [ -f "$NEO_LIB" ] || NEO_LIB=$D/../engine/build/libneo.so
  [ -f "$NEO_LIB" ] || { echo "the engine is not built: run ./neo setup, or engine/build.sh" >&2; exit 1; }
fi
export NEO_NGRAM=${NEO_NGRAM:-$(sed -n 4p <<< "$N")}
[ "$NEO_NGRAM" = ssd ] && export NEO_NGRAM_WARM=0
export CUDA_DEVICE_ORDER=PCI_BUS_ID
# MTP draft head: the 64K tokens Qwen4 itself generates most
export NEO_DRAFT_SET=${NEO_DRAFT_SET-$D/../engine/data/draft_set_qwen4.txt} NEO_DRAFT_VOCAB=${NEO_DRAFT_VOCAB:-65536}
export NEO_KV_STREAM=${NEO_KV_STREAM:-1}
# Multi-GPU: pass GPU list to the server
export NEO_GPUS="$GPUS"
exec "${PYTHON:-python3}" "$D/multi_gpu_server.py" "$M" --port "$PORT" --ctx "$CTX" --lib "$NEO_LIB"   --reasoning-effort xhigh "$@"
