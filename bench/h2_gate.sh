#!/bin/bash
# h2_gate.sh GPU TREE TEXT...: perplexity at --batch 16 (windows go through the matvec path) for three settings of one
# build: base (fp32, GDN unfused), gdn (fp32, GDN fused), half2 (GDN fused + SOLO_HALF2=1). TEXT names a token file
# $NEO_DATA/TEXT.tokens (e.g. ggml-cuda-12, vim9). Results in $NEO_OUT/h2/. Settings: bench/env.sh.
set -u
. "$(dirname "$0")/env.sh"
G=$1; T=$2; shift 2
E=$T/engine/build/solo_cli
O=$NEO_OUT/h2; mkdir -p "$O"
neo_need "$NEO_MODEL"
export CUDA_VISIBLE_DEVICES=$G
for t in "$@"; do
  P=$NEO_DATA/$t
  [ -f "$P.tokens.cut" ] || head -n 512000 "$P.tokens" > "$P.tokens.cut"
  for v in base gdn half2; do
    case $v in base) env="SOLO_FUSED_GDN=0 SOLO_HALF2=0";; gdn) env="SOLO_FUSED_GDN=1 SOLO_HALF2=0";; half2) env="SOLO_FUSED_GDN=1 SOLO_HALF2=1";; esac
    echo "$t $v: $(env $env "$E" "$NEO_MODEL" --tokens "$P.tokens.cut" --ppl 512 --ctx 1024 --batch 16 2>&1 | tail -1)" | tee -a "$O/ppl.txt"
  done
done
