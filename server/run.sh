#!/bin/bash
# run.sh [CTX] [GPU] [PORT] [extra server args]: Project Neo's OpenAI-compatible server on one P100.
#   NEO_MODEL  the IQ3_XXS GGUF, split 1; the BF16 n-gram table must sit next to it as split 2 (see the README)
#   PYTHON     the Python with the server's packages (default python3)
CTX=${1:-65536}; GPU=${2:-0}; PORT=${3:-8094}; shift 3 2>/dev/null
D=$(cd "$(dirname "$0")" && pwd)
M=${NEO_MODEL:-$HOME/models/Qwen4-35B-A3B-GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}
[ -f "$M" ] || { echo "model not found: $M (set NEO_MODEL)" >&2; exit 1; }
[ -e "${M/-00001-of-00002.gguf/-00002-of-00002.gguf}" ] || {
  echo "n-gram table not found as split 2 next to $M (see the README)" >&2; exit 1; }
export CUDA_VISIBLE_DEVICES=$GPU
# MTP draft head: the 64K tokens Qwen4 itself generates most (bench/draft_corpus.py, draft_set.py); SOLO_DRAFT_SET= (empty)
# falls back to token ids 0..SOLO_DRAFT_VOCAB-1
export SOLO_DRAFT_SET=${SOLO_DRAFT_SET-$D/../engine/data/draft_set_qwen4.txt} SOLO_DRAFT_VOCAB=${SOLO_DRAFT_VOCAB:-65536}
exec "${PYTHON:-python3}" "$D/solo_server.py" "$M" --port "$PORT" --ctx "$CTX" \
  --reasoning-effort xhigh "$@"
