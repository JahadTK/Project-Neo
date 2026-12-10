#!/bin/bash
# ppl.sh GPU TREE: perplexity of one build on the ggml-cuda-12 and vim9 token files ($NEO_DATA/NAME.tokens.cut),
# 512-token chunks, batch 16. Settings: bench/env.sh.
. "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES=$1; E=$2/engine/build/solo_cli
for t in ggml-cuda-12 vim9; do
  P=$NEO_DATA/$t
  neo_need "$NEO_MODEL" "$P.tokens.cut"
  echo "$t: $("$E" "$NEO_MODEL" --tokens "$P.tokens.cut" --ppl 512 --ctx 1024 --batch 16 2>&1 | tail -1)"
done
