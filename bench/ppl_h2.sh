#!/bin/bash
# ppl_h2.sh GPU TREE: perplexity through the prompt GEMM (batch 512), fp32 GEMM (SOLO_GEMM_H2=0) vs half2 GEMM
# (SOLO_GEMM_H2=1), on $NEO_DATA/{ggml-cuda-12,vim9}.tokens.cut. Settings: bench/env.sh.
. "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES=$1; E=$2/engine/build/solo_cli
neo_need "$NEO_MODEL" "$NEO_DATA/ggml-cuda-12.tokens.cut" "$NEO_DATA/vim9.tokens.cut"
for h in 0 1; do
for t in ggml-cuda-12 vim9; do
  P=$NEO_DATA/$t
  echo "h2=$h $t: $(SOLO_GEMM_H2=$h "$E" "$NEO_MODEL" --tokens "$P.tokens.cut" --ppl 512 --ctx 1024 --batch 512 2>&1 | grep -v "^solo:" | tail -1)"
done; done
