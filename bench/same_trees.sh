#!/bin/bash
# same_trees.sh GPU TREE_A TREE_B OUTDIR [BATCH ...]: two builds must give the same bits. Prompt logits (cmp) and greedy
# text without drafting, and 1,000 greedy tokens with MTP + lookup drafting (SOLO_CALIBRATE=0), per batch size.
# ENV_B="A=1 B=2": extra environment for tree B. PROMPTS: names of token files $NEO_DATA/NAME.tokens.
# Settings: bench/env.sh.
. "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES=$1 SOLO_CALIBRATE=0; A=$2; B=$3; O=$4; shift 4; mkdir -p "$O"
export SOLO_DRAFT_SET=$B/engine/data/draft_set_qwen4.txt SOLO_DRAFT_VOCAB=65536
CTX=${CTX:-49152}
neo_need "$NEO_MODEL"
for b in ${@:-2048 1024}; do
  for p in ${PROMPTS:-p1_q8_ub1 vim9_8k}; do
    TK=$NEO_DATA/$p.tokens; neo_need "$TK"
    n=$(wc -w < "$TK"); skip=$(( n > 2000 ? n - 1000 : 0 ))
    for t in a b; do
      T=$A; X=; [ $t = b ] && { T=$B; X=$ENV_B; }
      env $X "$T/engine/build/solo_cli" "$NEO_MODEL" --tokens "$TK" --skip $skip --gen 60 --ctx "$CTX" --batch "$b" \
        --out "$O/l$t" > "$O/l$t.log" 2>&1 || echo "FAILED $p $t"
      env $X "$T/engine/build/solo_cli" "$NEO_MODEL" --tokens "$TK" --gen 1000 --ctx "$CTX" --batch "$b" \
        --no-prompt-logits --spec --mtp --out "$O/s$t" > "$O/s$t.log" 2>&1 || echo "FAILED $p $t"
    done
    cmp "$O/la.logits" "$O/lb.logits" && l="logits identical ($(stat -c %s "$O/lb.logits") B)" || l="LOGITS DIFFER"
    cmp "$O/la.gen" "$O/lb.gen" && g="greedy identical" || g="GREEDY DIFFERS"
    cmp "$O/sa.gen" "$O/sb.gen" && s="drafted greedy identical" || s="DRAFTED DIFFERS"
    echo "batch $b $p: $l; $g; $s"
    grep -h 'prompt:\|decode:' "$O/sa.log" "$O/sb.log"
    rm -f "$O"/*.logits
  done
done
