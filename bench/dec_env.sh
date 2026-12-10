#!/bin/bash
# dec_env.sh GPU OUTDIR TREE "ENV_A" "ENV_B" [ROUNDS]: plain decode (113-token prompt + 200 greedy tokens) of one tree
# under two environment settings, A B A B, on one card. Prints decode tok/s and whether the tokens match A1.
# Settings: bench/env.sh.
set -u
. "$(dirname "$0")/env.sh"
G=$1; O=$2; TR=$3; EA=$4; EB=$5; R=${6:-2}
TK=$NEO_DATA/p1_q8_ub1.tokens
neo_need "$NEO_MODEL" "$TK"
mkdir -p "$O"
export CUDA_VISIBLE_DEVICES=$G
for n in $(seq 1 "$R"); do
  for t in A B; do
    e=$EA; [ $t = B ] && e=$EB
    r=$(env $e "$TR/engine/build/solo_cli" "$NEO_MODEL" --tokens "$TK" --gen 200 --out "$O/$t$n" --ctx 4096 --no-prompt-logits 2>&1 | grep -E "^decode|rows differ|error" | tr "\n" " ")
    same=$(cmp -s "$O/A1.gen" "$O/$t$n.gen" && echo same || echo DIFF)
    echo "$t run $n: $r tokens-vs-A1: $same"
  done
done
