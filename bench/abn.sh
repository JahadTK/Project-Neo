#!/bin/bash
# abn.sh ROUNDS GPU PORT TAG=TREE[:ENV=V,ENV=V] ...: speed A/B/C... of Project Neo variants on ONE card, the variants
# alternating within each round. Each run: fresh server (with the variant's env), bench.py with TESTS (default
# fresh,edit,long), then the server's cumulative draft stats (/stats). Results in $NEO_OUT/ab/TAG-runN.*
# Settings: bench/env.sh.
set -u
. "$(dirname "$0")/env.sh"
R=$1; GPU=$2; PORT=$3; shift 3
TESTS=${TESTS:-fresh,edit,long}
OUT=$NEO_OUT/ab; mkdir -p "$OUT"
for n in $(seq 1 "$R"); do
  for v in "$@"; do
    tag=${v%%=*}; rest=${v#*=}; tree=${rest%%:*}; envs=""; [ "$rest" != "$tree" ] && envs=${rest#*:}
    sets=(); IFS=, read -ra kv <<< "$envs"; for e in "${kv[@]}"; do [ -n "$e" ] && sets+=("$e"); done
    neo_start "$tree" "$GPU" "$PORT" "${sets[@]}" || exit 1
    neo_bench "$PORT" "$TESTS" "$OUT/$tag-run$n-bench.json"
    st=$(curl -s "localhost:$PORT/stats")
    neo_stop
    nums=$(tr -d '\n' < "$OUT/$tag-run$n-bench.json" | grep -oE '"(tok_s|read_tok_s|write_tok_s|py|md)": [0-9.]+' | tr '\n' ' ')
    echo "$tag run $n: $nums | $st"
  done
done
