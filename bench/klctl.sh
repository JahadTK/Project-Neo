#!/bin/bash
# klctl.sh GPU TREE: how far apart the prompt logits of one build are under its GEMM switches (cmp_logits.py), on the
# 113-token and the 8K prompt. Reference: NEO_ETINY=0. Cases: ETINY=8 (the default); all newer GEMM switches off; two
# fp32 regroupings as controls (NEO_GDN2=0, NEO_ATTN_S=0); and the fp32 GEMM for scale. Results in $NEO_OUT/klctl/.
# Settings: bench/env.sh.
. "$(dirname "$0")/env.sh"
G=$1; T=$2; O=$NEO_OUT/klctl; mkdir -p "$O"
neo_need "$NEO_MODEL" "$NEO_DATA/p1_q8_ub1.tokens" "$NEO_DATA/vim9_8k.tokens"
export CUDA_VISIBLE_DEVICES=$G
run() {  # NAME "ENV"
  env $2 "$T/engine/build/neo_cli" "$NEO_MODEL" --tokens "$NEO_DATA/p1_q8_ub1.tokens" --gen 8 --out "$O/p113_$1" \
    --ctx 4096 --batch 512 > "$O/$1.log" 2>&1
  env $2 "$T/engine/build/neo_cli" "$NEO_MODEL" --tokens "$NEO_DATA/vim9_8k.tokens" --skip 7936 --gen 8 \
    --out "$O/p8k_$1" --ctx 16384 --batch 512 >> "$O/$1.log" 2>&1
  [ "$1" = ref ] || for p in p113 p8k; do
    echo "$p [$2] $("$PYTHON" "$T/engine/tools/cmp_logits.py" "$O/${p}_ref" "$O/${p}_$1" | head -1)"
  done
}
run ref NEO_ETINY=0
run tiny NEO_ETINY=8
run allold "NEO_ETINY=0 NEO_GN_L=0 NEO_GN_D64=0 NEO_GN_SM=16 NEO_D2L=0"
run gdn "NEO_ETINY=0 NEO_GDN2=0"
run attn "NEO_ETINY=0 NEO_ATTN_S=0"
run fp32 "NEO_ETINY=0 NEO_GEMM_H2=0"
