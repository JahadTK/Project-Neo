#!/bin/bash
# kl_h2.sh GPU TREE: half2 prompt GEMM vs fp32 GEMM: logits KL/top-1 on the 113-token prompt (all positions,
# then 200 greedy tokens) and at ~8K (vim9 tokens 7936..8191 scored after a 7936-token prefix), batch 512.
# Results in $KL_OUT (default $NEO_OUT/kl). Settings: bench/env.sh.
. "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES=$1; E=$2/engine/build/solo_cli; C=$2/engine/tools/cmp_logits.py
O=${KL_OUT:-$NEO_OUT/kl}; mkdir -p "$O"
neo_need "$NEO_MODEL" "$NEO_DATA/p1_q8_ub1.tokens" "$NEO_DATA/vim9_8k.tokens"
for h in 0 1; do
  SOLO_GEMM_H2=$h "$E" "$NEO_MODEL" --tokens "$NEO_DATA/p1_q8_ub1.tokens" --gen 200 --out "$O/p113_h$h" --ctx 4096 --batch 512 2>&1 | grep -v "^solo:" | tail -2
  SOLO_GEMM_H2=$h "$E" "$NEO_MODEL" --tokens "$NEO_DATA/vim9_8k.tokens" --skip 7936 --gen 200 --out "$O/p8k_h$h" --ctx 16384 --batch 512 2>&1 | grep -v "^solo:" | tail -2
done
echo "113: $("$PYTHON" "$C" "$O/p113_h0" "$O/p113_h1" | tr "\n" " ")"
echo "8K: $("$PYTHON" "$C" "$O/p8k_h0" "$O/p8k_h1" | tr "\n" " ")"
