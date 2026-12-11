#!/bin/bash
# h2_kl.sh GPU TREE: 113-token prompt in 16-token windows plus 200 greedy tokens; fp32 vs half2 logits (cmp_logits.py).
# Results in $NEO_OUT/h2/. Settings: bench/env.sh.
set -u
. "$(dirname "$0")/env.sh"
E=$2/engine/build/solo_cli
O=$NEO_OUT/h2; mkdir -p "$O"
export CUDA_VISIBLE_DEVICES=$1
TK=$NEO_DATA/p1_q8_ub1.tokens
neo_need "$NEO_MODEL" "$TK"
for minc in 2 1; do
  SOLO_HALF2=0 "$E" "$NEO_MODEL" --tokens "$TK" --gen 200 --out "$O/kl_fp32" --ctx 4096 --batch 16 2>&1 | tail -1
  SOLO_HALF2=1 SOLO_HALF2_MINC=$minc "$E" "$NEO_MODEL" --tokens "$TK" --gen 200 --out "$O/kl_h2_m$minc" --ctx 4096 --batch 16 2>&1 | tail -1
  echo "half2 minc=$minc vs fp32: $("$PYTHON" "$2/engine/tools/cmp_logits.py" "$O/kl_fp32" "$O/kl_h2_m$minc" | tr '\n' ' ')" | tee -a "$O/kl.txt"
done
