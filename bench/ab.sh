#!/bin/bash
# ab.sh TAG_A TREE_A TAG_B TREE_B [ROUNDS] [GPU] [PORT]: speed A/B of two Project Neo builds on ONE card, alternating
# A B A B. Each run: a fresh server (loop guard off), bench.py with TESTS (default fresh), then ctx_speed 2K and 8K
# unless NOCTX is set. Results in $NEO_OUT/ab/TAG-runN.*  Settings: bench/env.sh.
set -u
. "$(dirname "$0")/env.sh"
A=$1; TA=$2; B=$3; TB=$4; R=${5:-2}; GPU=${6:-0}; PORT=${7:-8094}
TESTS=${TESTS:-fresh}
OUT=$NEO_OUT/ab; mkdir -p "$OUT"
run() {
  local tag=$1 tree=$2 n=$3
  neo_start "$tree" "$GPU" "$PORT" SOLO_LOOP_GUARD=off || exit 1
  neo_bench "$PORT" "$TESTS" "$OUT/$tag-run$n-bench.json"
  if [ -z "${NOCTX:-}" ]; then
    "$PYTHON" "$tree/bench/ctx_speed.py" "http://localhost:$PORT" "$OUT/$tag-run$n-ctx.json" 2048 8192 \
      > "$OUT/$tag-run$n-ctx.log" 2>&1
  fi
  neo_stop
  local nums
  nums=$(tr -d '\n' < "$OUT/$tag-run$n-bench.json" | grep -oE '"(tok_s|read_tok_s|write_tok_s|edit_py|edit_md|py|md)": [0-9.]+' | tr '\n' ' ')
  echo "$tag run $n [$TESTS]: $nums | $(tr '\n' ' ' < "$OUT/$tag-run$n-ctx.log" 2>/dev/null)"
}
for n in $(seq 1 "$R"); do
  run "$A" "$TA" "$n"
  run "$B" "$TB" "$n"
done
