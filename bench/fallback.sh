#!/bin/bash
# fallback.sh TREE GPU PORT: start-up with other programs holding VRAM (hold_vram.py) and with explicit batch sizes. Each
# case must either start (and answer, with the batch it names) or end with one clear message. Settings: bench/env.sh.
. "$(dirname "$0")/env.sh"
T=$1; G=$2; P=$3; B=$(cd "$(dirname "$0")" && pwd)
O=$NEO_OUT/fallback; mkdir -p "$O"
export NEO_SERVER_LOG=$O/server.log
try() {  # LEAVE CTX [ENV=V ...]: LEAVE MiB left free (0: the whole card)
  local leave=$1 ctx=$2 hold=; shift 2
  echo "--- free $([ "$leave" = 0 ] && echo all || echo "$leave MiB"), context $ctx $*"
  if [ "$leave" != 0 ]; then
    CUDA_VISIBLE_DEVICES=$G "$PYTHON" "$B/hold_vram.py" "$leave" & hold=$!
    sleep 4
  fi
  if NEO_CTX=$ctx neo_start "$T" "$G" "$P" "$@" 2>/dev/null; then
    grep -E "ready|instead of" "$NEO_SERVER_LOG"
    "$PYTHON" "$B/ctx_speed.py" "http://localhost:$P" "$O/speed.json" 5000
    curl -s "localhost:$P/stats"; echo
  else
    grep -i "cannot start" "$NEO_SERVER_LOG" || tail -3 "$NEO_SERVER_LOG"
  fi
  neo_stop
  [ -n "$hold" ] && { kill "$hold"; wait "$hold" 2>/dev/null; }
  sleep 2
}
try 0 65536
try 16000 65536
try 15700 65536
try 15500 65536
try 15300 65536
try 14000 65536
try 15700 65536 SOLO_BATCH=2048
try 0 98304 SOLO_BATCH=2048
try 0 131072
try 0 8192
try 14900 8192
try 0 200000 SOLO_BATCH=2048
try 0 200000 SOLO_BATCH=1024
