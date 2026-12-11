#!/bin/bash
# xe_all.sh TREE GPU "LAYERS" "TS": the decode expert kernels, original layout against D2L (bench_xe), for each layer and
# window size. Settings: bench/env.sh.
. "$(dirname "$0")/env.sh"
neo_need "$NEO_MODEL"
export CUDA_VISIBLE_DEVICES=$2
for l in $3; do for t in $4; do
  "$1/engine/build/bench_xe" "$NEO_MODEL" "$l" "$t" 0 2>&1 | grep -E "^layer|ref|D2L|max|rror" | grep -v "^solo"
done; done
