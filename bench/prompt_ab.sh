#!/bin/bash
# prompt_ab.sh TAG_A TREE_A TAG_B TREE_B GPU PORT: prompt-reading A/B (A B A B), a fresh server per run; ctx_speed at
# 2K, 8K, 39K right after start (cold: first requests after load) then again (warm). Results $NEO_OUT/ab/TAG-pabN.*
# Settings: bench/env.sh.
set -u
. "$(dirname "$0")/env.sh"
A=$1; TA=$2; B=$3; TB=$4; GPU=$5; PORT=$6
OUT=$NEO_OUT/ab; mkdir -p "$OUT"
run() {
  neo_start "$2" "$GPU" "$PORT" SOLO_LOOP_GUARD=off || exit 1
  sleep 20
  "$PYTHON" "$2/bench/ctx_speed.py" "http://localhost:$PORT" "$OUT/$1-pab$3.json" 2048 8192 39000 2048 8192 39000 \
    > "$OUT/$1-pab$3.log" 2>&1
  neo_stop
  echo "$1 run $3: $("$PYTHON" "$2/bench/pab_line.py" "$OUT/$1-pab$3.json")"
}
for n in 1 2; do run "$A" "$TA" $n; run "$B" "$TB" $n; done
