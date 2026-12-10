#!/bin/bash
# coldstart.sh TREE GPU PORT: SOLO_NGRAM_WARM cold-start check. Each run evicts both model files from the page cache
# (posix_fadvise DONTNEED, no root needed), starts a fresh server with SOLO_NGRAM_WARM=1 or 0 (loop guard off), and runs
# bench.py fresh right away (the first requests after a cold load), then once more (warm). Order: 1 0 1 0.
# Results $NEO_OUT/ab/cold-warm{0,1}-runN.*  Settings: bench/env.sh.
. "$(dirname "$0")/env.sh"
T=$1; GPU=$2; PORT=$3
M2=${NEO_MODEL/-00001-of-00002.gguf/-00002-of-00002.gguf}
neo_need "$NEO_MODEL" "$M2"
OUT=$NEO_OUT/ab; mkdir -p "$OUT"; n=0
evict() {
  "$PYTHON" - "$NEO_MODEL" "$M2" <<'EOF'
import os, sys
for p in sys.argv[1:]:
    fd = os.open(os.path.realpath(p), os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)
EOF
  free -g | awk 'NR==2{print "page cache after evict: " $6 " GB"}'
}
for w in 1 0 1 0; do
  n=$((n + 1))
  evict
  t0=$(date +%s.%N)
  neo_start "$T" "$GPU" "$PORT" SOLO_NGRAM_WARM=$w SOLO_LOOP_GUARD=off || exit 1
  t1=$(date +%s.%N)
  for k in 1 2; do
    neo_bench "$PORT" fresh "$OUT/cold-warm$w-run$n-$k.json"
  done
  neo_stop
  echo "warm=$w run $n: ready after $(echo "$t1 - $t0" | bc) s; first: $(grep -oE '"tok_s": [0-9.]+' "$OUT/cold-warm$w-run$n-1.json" | head -1); second: $(grep -oE '"tok_s": [0-9.]+' "$OUT/cold-warm$w-run$n-2.json" | head -1)"
done
