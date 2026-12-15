#!/bin/bash
# ref_stages.sh MODEL MMPROJ IMAGE OUT [MAX_TOKENS]: encode IMAGE with llama.cpp (dump_tensors) and with ours (test_vision),
# dumping every stage, then compare them (ref_compare.py).
#   DUMP  the dump_tensors binary (built against llama.cpp's libmtmd)
#   BUILD our build directory (default ../build)
#   PY    python with numpy
#   REF_MMPROJ  another projector file for the reference (an F32 copy, so it computes in fp32); REF_FLAGS e.g. --no-fa
set -e
MODEL=$1 MMPROJ=$2 IMG=$3 OUT=$4 MAXT=${5:-480}
HERE=$(cd "$(dirname "$0")" && pwd)
BUILD=${BUILD:-$HERE/../build}
PY=${PY:-python3}
NAMES=patch_bias,inp_pos_emb,kqv_out-0,ffn_inp-0,norm_b-27,ffn_gelu,node_822
for i in $(seq 0 26); do NAMES=$NAMES,layer_out-$i; done
mkdir -p "$OUT/ref" "$OUT/ours"
CUDA_VISIBLE_DEVICES= "$DUMP" "$MODEL" "${REF_MMPROJ:-$MMPROJ}" "$OUT/ref" --file "$IMG" --max-tokens "$MAXT" $REF_FLAGS --names "$NAMES" > "$OUT/ref/log.txt" 2>&1
SOLO_VIS_DUMP="$OUT/ours" SOLO_VISION_MAX_TOKENS=$MAXT "$BUILD/test_vision" "$MMPROJ" "$IMG" > "$OUT/ours/log.txt" 2>&1
grep -h "encoded" "$OUT/ref/log.txt" || true
grep -h "^image" "$OUT/ours/log.txt" || true
"$PY" "$HERE/ref_compare.py" "$OUT/ref" "$OUT/ours" --json "$OUT/compare.json"
