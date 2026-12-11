#!/bin/bash
# ppl_compare.sh TEXT_PREFIX [CHUNKS] [CTK]: perplexity of llama.cpp (llama-perplexity) and Project Neo (solo_cli
# --ppl) on the same token file, 512-token chunks, the second half of each chunk scored (llama-perplexity's method).
# TEXT_PREFIX.txt is the text, TEXT_PREFIX.tokens its ids (ref_llama --tokenize-only). Needs LLAMA_CPP_BIN.
# Settings: bench/env.sh.
set -u
. "$(dirname "$0")/env.sh"
T=$1; CH=${2:-1000}; CTK=${3:-q8_0}
[ -n "$LLAMA_CPP_BIN" ] || { echo "set LLAMA_CPP_BIN to llama.cpp's build/bin" >&2; exit 1; }
neo_need "$NEO_MODEL" "$T.txt" "$T.tokens" "$LLAMA_CPP_BIN/llama-perplexity"
E=$(dirname "$0")/../engine/build
export LD_LIBRARY_PATH=$LLAMA_CPP_BIN:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export CUDA_VISIBLE_DEVICES=${GPU:-0}
"$LLAMA_CPP_BIN/llama-perplexity" -m "$NEO_MODEL" -f "$T.txt" -c 512 -b 512 -ub 512 -ngl 99 -fa on -ctk "$CTK" -ctv "$CTK" \
  --chunks "$CH" 2>&1 | grep -E "Final estimate|^\[" | tail -3 > "$T.llama-$CTK.txt"
head -n $((CH * 512)) "$T.tokens" > "$T.tokens.cut"
KV=""; [ "$CTK" = f16 ] && KV=--f16kv
"$E/solo_cli" "$NEO_MODEL" --tokens "$T.tokens.cut" --ppl 512 --ctx 1024 --batch 512 $KV 2>&1 | tail -2 > "$T.solo-$CTK.txt"
echo "llama.cpp: $(tail -1 "$T.llama-$CTK.txt")"
echo "neo:       $(tail -1 "$T.solo-$CTK.txt")"
