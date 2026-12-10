#!/bin/bash
# gate_h2p.sh GPU PORT TAG=TREE ...: server precision gates for each build: needle (~34K tokens), long answers and,
# with GPQA=1, a 3-question GPQA probe (needs a Hugging Face login: the dataset is gated). Used for the half2 prompt
# GEMM (a half2 build against the fp32 one). Results in $NEO_OUT/gates/. Settings: bench/env.sh.
. "$(dirname "$0")/env.sh"
G=$1; P=$2; shift 2
O=$NEO_OUT/gates; mkdir -p "$O"
for v in "$@"; do
  n=${v%%=*}; t=${v#*=}
  neo_start "$t" "$G" "$P" || exit 1
  echo "== $n"
  "$PYTHON" "$t/bench/needle.py" "http://localhost:$P" "$O/needle_$n.txt"
  "$PYTHON" "$t/bench/long_answers.py" "http://localhost:$P" "$O/long_$n.txt"
  [ -n "${GPQA:-}" ] && "$PYTHON" "$t/bench/gpqa_probe.py" "http://localhost:$P" 3 "$O/gpqa_$n.json" 2>&1 | tail -6
  neo_stop
done
echo GATES_DONE
