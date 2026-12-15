#!/bin/bash
# ref_lm.sh MODEL MMPROJ REF_MMPROJ IMAGE PROMPT.txt OUT [GEN]: one image prompt through llama.cpp (ref_mtmd) and through
# the engine (solo_cli --image-rows), then compare (ref_lm_compare.py). The engine runs three ways:
#   ours-A  our encoder's rows, fed llama.cpp's answer tokens (logits compared position by position)
#   ours-B  llama.cpp's rows, the same (the text model alone)
#   ours-free  our rows, its own greedy answer
#   REFMTMD ref_mtmd binary; BUILD our build directory; PY python with numpy; the GPU from CUDA_VISIBLE_DEVICES
set -e
MODEL=$1 MMPROJ=$2 REF_MM=$3 IMG=$4 PROMPT=$5 OUT=$6 GEN=${7:-48}
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python3}
MAXT=${MAXT:-480}
mkdir -p "$(dirname "$OUT")"
"$REFMTMD" "$MODEL" "$REF_MM" "$IMG" "$PROMPT" "$OUT.ref" --gen "$GEN" --max-tokens "$MAXT" > "$OUT.ref.log" 2>&1
SOLO_VISION_MAX_TOKENS=$MAXT "$BUILD/test_vision" "$MMPROJ" "$IMG" --dump "$OUT.ours.embd" > "$OUT.enc.log" 2>&1
export SOLO_KV_STREAM=1
C="$BUILD/solo_cli $MODEL --tokens $OUT.ref.tokens --image-meta $OUT.ref.meta --gen $GEN --ctx 8192"
$C --image-rows "$OUT.ours.embd" --force "$OUT.ref.gen" --out "$OUT.ours-A" > "$OUT.ours-A.log" 2>&1
$C --image-rows "$OUT.ref.embd" --force "$OUT.ref.gen" --out "$OUT.ours-B" > "$OUT.ours-B.log" 2>&1
$C --image-rows "$OUT.ours.embd" --out "$OUT.ours-free" > "$OUT.ours-free.log" 2>&1
"$REFMTMD" --detok "$MODEL" "$OUT.ours-free.gen" > "$OUT.ours-free.txt" 2>/dev/null
echo "image $(basename "$IMG"): $(cat "$OUT.ref.meta")"
echo "A (our encoder):     $("$PY" "$HERE/ref_lm_compare.py" "$OUT.ref" "$OUT.ours-A" | tr '\n' ' ')"
echo "B (llama.cpp rows):  $("$PY" "$HERE/ref_lm_compare.py" "$OUT.ref" "$OUT.ours-B" | tr '\n' ' ')"
echo "llama.cpp: $(tr '\n' ' ' < "$OUT.ref.txt")"
echo "ours:      $(tr '\n' ' ' < "$OUT.ours-free.txt")"
