#!/bin/bash
# env.sh: shared settings for the bench scripts (sourced, not run). Every value can be set from the environment.
#
#   NEO_MODEL     the IQ3_XXS GGUF, split 1 (Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf). The BF16 n-gram
#                 table must sit next to it as split 2 (...-IQ3_XXS-00002-of-00002.gguf); see the README.
#   PYTHON        the Python that runs the bench and server scripts (default python3)
#   CUDA_HOME     CUDA 12.x toolkit (default /usr/local/cuda-12.6)
#   BENCH_PY      upstream Scream-P100's bench/bench.py (the speed test all the README numbers come from)
#   STRATA_DIR    the Strata v0.2.9 checkout that bench.py reads its texts from (bench.py --strata-dir)
#   LLAMA_CPP_BIN llama.cpp's build/bin (llama-server, llama-perplexity), for the reference runs
#   NEO_DATA      token and text files of the precision gates (default ~/neo-data):
#                   p1_q8_ub1.tokens   token ids of bench/texts/prompt1.txt (engine/build/ref_llama MODEL
#                                      --text bench/texts/prompt1.txt --ctk q8_0 --ub 1 --out p1_q8_ub1)
#                   vim9_8k.tokens     the first 8192 tokens of vim9.txt
#                   ggml-cuda-12.txt   the files in bench/texts/ggml-cuda-12.files, concatenated in that order
#                                      (llama.cpp ggml/src/ggml-cuda/, commit d264076)
#                   vim9.txt           Vim's runtime/doc/version9.txt
#                   NAME.tokens        token ids of NAME.txt, one per line (engine/build/ref_llama MODEL --text
#                                      NAME.txt --tokenize-only --out NAME); NAME.tokens.cut the first 512000 of them
#   NEO_OUT       where results go (default ~/neo-work)

NEO_MODEL=${NEO_MODEL:-$HOME/models/Qwen4-35B-A3B-GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}
PYTHON=${PYTHON:-python3}
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.6}
BENCH_PY=${BENCH_PY:-}
STRATA_DIR=${STRATA_DIR:-}
LLAMA_CPP_BIN=${LLAMA_CPP_BIN:-}
NEO_DATA=${NEO_DATA:-$HOME/neo-data}
NEO_OUT=${NEO_OUT:-$HOME/neo-work}
export NEO_MODEL PYTHON CUDA_HOME BENCH_PY STRATA_DIR LLAMA_CPP_BIN NEO_DATA NEO_OUT

neo_need() {  # neo_need FILE...: stop with a message if a file is missing
  for f in "$@"; do
    [ -e "$f" ] || { echo "missing: $f (see bench/env.sh)" >&2; exit 1; }
  done
}

# neo_start TREE GPU PORT [ENV=VALUE ...]: start TREE's server in the background (context NEO_CTX, default 65536), wait
# until it answers
neo_start() {
  local tree=$1 gpu=$2 port=$3; shift 3
  env "$@" bash "$tree/server/run.sh" "${NEO_CTX:-65536}" "$gpu" "$port" > "${NEO_SERVER_LOG:-/dev/null}" 2>&1 &
  NEO_PID=$!
  for _ in $(seq 1 "${NEO_WAIT:-300}"); do
    sleep 1
    curl -s "localhost:$port/health" | grep -q true && return 0
    kill -0 "$NEO_PID" 2>/dev/null || break
  done
  echo "server in $tree did not come up on port $port" >&2
  return 1
}

neo_stop() {
  kill "$NEO_PID" 2>/dev/null
  wait "$NEO_PID" 2>/dev/null
  sleep 3
}

# neo_bench PORT TESTS OUT.json: upstream bench.py against the server on PORT (log next to OUT)
neo_bench() {
  [ -n "$BENCH_PY" ] && [ -n "$STRATA_DIR" ] || { echo "set BENCH_PY and STRATA_DIR (see bench/env.sh)" >&2; exit 1; }
  "$PYTHON" "$BENCH_PY" --strata-dir "$STRATA_DIR" --url "http://localhost:$1" --tests "$2" --model qwen4-35b-a3b \
    --out "$3" > "${3%.json}.log" 2>&1
}
