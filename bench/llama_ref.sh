#!/bin/bash
# llama_ref.sh [CTX] [GPU] [PORT] [UBATCH]: the stock llama.cpp reference server for Project Neo (one P100).
# Upstream llama.cpp (d264076 for the README numbers) built for sm_60 with CUDA 12.6; LLAMA_CPP_BIN is its build/bin.
# IQ3_XXS GSQ-RCO build with the BF16 n-gram table as its second file (NEO_MODEL, see the README), int8 (q8_0) K/V,
# flash attention, reasoning effort xhigh, MTP drafting from the file's blk.40, sampling as ISTA's evaluation guide
# (temperature 1.0, top-p 1.0, top-k off, min-p 0). Settings: bench/env.sh.
. "$(dirname "$0")/env.sh"
CTX=${1:-65536}; GPU=${2:-0}; PORT=${3:-8094}; UB=${4:-512}
[ -n "$LLAMA_CPP_BIN" ] || { echo "set LLAMA_CPP_BIN to llama.cpp's build/bin" >&2; exit 1; }
neo_need "$NEO_MODEL" "$LLAMA_CPP_BIN/llama-server"
export LD_LIBRARY_PATH=$LLAMA_CPP_BIN:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export CUDA_VISIBLE_DEVICES=$GPU
exec "$LLAMA_CPP_BIN/llama-server" --model "$NEO_MODEL" --host localhost --port "$PORT" --alias qwen4-35b-a3b \
  -ngl 99 --ctx-size "$CTX" --parallel 1 --ubatch-size "$UB" --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 \
  --jinja --reasoning on --reasoning-effort xhigh \
  --spec-type draft-mtp --spec-draft-n-max 3 \
  --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 --metrics
