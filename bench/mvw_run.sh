#!/bin/bash
# mvw_run.sh BUILD CARD OUT TENSOR... : bench_mvw of each tensor on one card, SM clocks logged alongside.
#   OUT/<tensor>.csv   the timings;  OUT/<tensor>.bin   the outputs (for mvw_cmp.py);  OUT/clocks.csv
# MODEL defaults to NEO_MODEL (see bench/env.sh), else the Qwen4 IQ3_XXS model's first part under ~/models. REPS default 300.
set -e
B=$1; CARD=$2; OUT=$3; shift 3
MODEL=${MODEL:-${NEO_MODEL:-$HOME/models/Qwen4-35B-A3B-GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}}
REPS=${REPS:-300}
mkdir -p "$OUT"
nvidia-smi -i "$CARD" --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu --format=csv,noheader -lms 250 > "$OUT/clocks.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null' EXIT
# warm-up (clocks ramp up on the first second of load): one discarded pass of the first tensor
CUDA_VISIBLE_DEVICES=$CARD "$B/bench_mvw" "$MODEL" "$1" 100 > /dev/null
for t in "$@"; do
  CUDA_VISIBLE_DEVICES=$CARD "$B/bench_mvw" "$MODEL" "$t" "$REPS" "$OUT/$t.bin" > "$OUT/$t.csv"
  cat "$OUT/$t.csv"
done
kill $SMI 2>/dev/null || true
awk -F', ' '{gsub(/ MHz/,"",$2); if ($2+0 > 1000) {n++; s+=$2; if (min==""||$2<min) min=$2; if ($2>max) max=$2}} END {printf "SM clock under load: %d samples, mean %.0f, min %d, max %d MHz\n", n, s/n, min, max}' "$OUT/clocks.csv"
