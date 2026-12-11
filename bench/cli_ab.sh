#!/bin/bash
# cli_ab.sh TREE GPU ROUNDS OUT "ENV1;ENV2;.." [BATCH]: solo_cli prompt speed (the 8K vim9 tokens) per environment (K=V
# sets separated by ;), alternating; generated ids compared with the first environment's. TOK: another token file;
# GEN, CTX: tokens to generate, context; XA: extra solo_cli arguments. Settings: bench/env.sh.
. "$(dirname "$0")/env.sh"
T=$1; G=$2; R=$3; O=$4; IFS=';' read -ra ES <<< "$5"; B=${6:-1024}
TOK=${TOK:-$NEO_DATA/vim9_8k.tokens}
neo_need "$NEO_MODEL" "$TOK"
export CUDA_VISIBLE_DEVICES=$G; mkdir -p "$O"
for n in $(seq 1 "$R"); do i=0; for e in "${ES[@]}"; do
  env $e "$T/engine/build/solo_cli" "$NEO_MODEL" --tokens "$TOK" --no-prompt-logits --gen "${GEN:-64}" $XA \
    --out "$O/e$i" --ctx "${CTX:-16384}" --batch "$B" > "$O/e$i.log" 2>&1
  same=$(cmp -s "$O/e0.gen" "$O/e$i.gen" && echo same-gen || echo DIFF-gen)
  echo "run $n [$e] $(grep -iE 'tok/s|t/s' "$O/e$i.log" | tr '\n' ' ') $same"
  i=$((i+1))
done; done
