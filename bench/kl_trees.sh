#!/bin/bash
# kl_trees.sh GPU TREE_A TREE_B OUTDIR: logits KL/top-1 of two builds (defaults) on the 113-token prompt (+200 greedy)
# and at ~8K (vim9 tokens 7936..8191 after a 7936-token prefix), batch 512. Settings: bench/env.sh.
. "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES=$1; O=$4; mkdir -p "$O"; C=$3/engine/tools/cmp_logits.py
neo_need "$NEO_MODEL" "$NEO_DATA/p1_q8_ub1.tokens" "$NEO_DATA/vim9_8k.tokens"
for t in a b; do
  T=$2; [ $t = b ] && T=$3
  "$T/engine/build/solo_cli" "$NEO_MODEL" --tokens "$NEO_DATA/p1_q8_ub1.tokens" --gen 200 --out "$O/p113_$t" --ctx 4096 --batch 512 2>&1 | grep -v "^solo:" | tail -1
  "$T/engine/build/solo_cli" "$NEO_MODEL" --tokens "$NEO_DATA/vim9_8k.tokens" --skip 7936 --gen 200 --out "$O/p8k_$t" --ctx 16384 --batch 512 2>&1 | grep -v "^solo:" | tail -1
done
echo "113: $("$PYTHON" "$C" "$O/p113_a" "$O/p113_b" | tr "\n" " ")"
echo "8K: $("$PYTHON" "$C" "$O/p8k_a" "$O/p8k_b" | tr "\n" " ")"
