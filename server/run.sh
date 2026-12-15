#!/bin/bash
# run.sh [CTX] [GPU] [PORT] [extra server args]: the server by hand, in the foreground. (./neo start does this for you,
# with checks and in the background.) What is not given comes from a ./neo setup in this folder, if there was one:
#   NEO_MODEL  the IQ3_XXS GGUF, split 1; the BF16 n-gram table must sit next to it as split 2 (see the README)
#   PYTHON     the Python with the server's packages
#   NEO_LIB    the engine library (without ./neo setup: engine/build/libneo.so, what engine/build.sh makes)
CTX=${1:-65536}; GPU=${2:-0}; PORT=${3:-8094}; shift 3 2>/dev/null || shift $#
D=$(cd "$(dirname "$0")" && pwd)
# a SOLO_X of the user's (the names before 0.8.0, honoured in 0.8 and 0.9) counts as NEO_X before the defaults below; the
# server notes it in its log
for v in ${!SOLO_@}; do n=NEO_${v#SOLO_}; [ -n "${!n+x}" ] || export "$n=${!v}"; done
N=$(python3 -B "$D/../setup/neo_cli.py" _paths 2>/dev/null)   # model, python, library, where the n-gram table is read from
M=${NEO_MODEL:-$(sed -n 1p <<< "$N")}
M=${M:-$HOME/models/Qwen4-35B-A3B-GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}
[ -f "$M" ] || { echo "model not found: $M (set NEO_MODEL, or run ./neo setup)" >&2; exit 1; }
[ -e "${M/-00001-of-00002.gguf/-00002-of-00002.gguf}" ] || {
  echo "n-gram table not found as split 2 next to $M (see the README, or run ./neo setup)" >&2; exit 1; }
PYTHON=${PYTHON:-$(sed -n 2p <<< "$N")}
if [ -z "$NEO_LIB" ]; then
  NEO_LIB=$(sed -n 3p <<< "$N")   # the one that belongs to this version; engine/build may hold an older one
  [ -f "$NEO_LIB" ] || NEO_LIB=$D/../engine/build/libneo.so
  [ -f "$NEO_LIB" ] || { echo "the engine is not built: run ./neo setup, or engine/build.sh" >&2; exit 1; }
fi
# NEO_NGRAM=ssd reads the n-gram table from the drive instead of keeping it in memory
export NEO_NGRAM=${NEO_NGRAM:-$(sed -n 4p <<< "$N")}
[ "$NEO_NGRAM" = ssd ] && export NEO_NGRAM_WARM=0
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU   # the numbers nvidia-smi shows
# MTP draft head: the 64K tokens Qwen4 itself generates most (bench/draft_corpus.py, draft_set.py); NEO_DRAFT_SET= (empty)
# falls back to token ids 0..NEO_DRAFT_VOCAB-1
export NEO_DRAFT_SET=${NEO_DRAFT_SET-$D/../engine/data/draft_set_qwen4.txt} NEO_DRAFT_VOCAB=${NEO_DRAFT_VOCAB:-65536}
export NEO_KV_STREAM=${NEO_KV_STREAM:-1}  # older K/V in system memory; conversations can be set aside
exec "${PYTHON:-python3}" "$D/neo_server.py" "$M" --port "$PORT" --ctx "$CTX" --lib "$NEO_LIB" \
  --reasoning-effort xhigh "$@"
