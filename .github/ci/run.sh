#!/bin/bash
# .github/ci/run.sh STEP: the tests that need no card, as GitHub runs them (.github/workflows/tests.yml); also by hand, from
# the top of a clone:
#   python     the server's packages as ./neo setup installs them (pinned pip, hashed requirements), then the tests of
#              setup, the pool, tool calls, images (offline), the Anthropic and Responses APIs, the update check, the web page's figures, how the server
#              ends and the NEO_* names
#   pin        setup/engine.json belongs to this source (the release file was made from this very code)
#   constrain  the CPU-only constraint library (engine, NEO_CPU_ONLY) and test_constrain.py on the real tokenizer
#   engine     the toolchain of setup/toolchain-linux-64.lock and the release engine built with it (no card needed)
# PYTHON: the Python to use (default python3). CMAKE: CMake for the constraint library (default cmake). JOBS (default 4).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
PY=${PYTHON:-python3}
JOBS=${JOBS:-4}
CI=$ROOT/.ci
mkdir -p "$CI"
export NEO_INSTALL=$ROOT NO_COLOR=1   # neolib keeps its downloads and folders in $ROOT/.neo, as ./neo setup does

venv_python() {
  "$PY" -I -B - 1>&2 <<'P'
import os, sys
sys.path.insert(0, os.path.join(os.environ["NEO_INSTALL"], "setup"))
from neolib import engine
engine.packages()
print(engine.python(), file=sys.stderr)
open(os.path.join(os.environ["NEO_INSTALL"], ".ci/python"), "w").write(engine.python())
P
  cat "$CI/python"
}

run() {  # run NAME CMD...: one test, its output, and the verdict
  echo "::group::$1"
  local rc=0
  "${@:2}" || rc=$?
  echo "::endgroup::"
  if [ $rc -ne 0 ]; then echo "FAILED: $1 (exit $rc)"; FAILED+=("$1"); else echo "passed: $1"; fi
}
FAILED=()

case "${1:-}" in
python)
  "$PY" -c 'import sys; print("Python", sys.version.split()[0])'
  VPY=$(venv_python)
  run setup "$PY" -B setup/tests/test_setup.py
  run full_test "$PY" -B tests/full_test.py selftest
  run pool "$VPY" -B server/tests/test_pool.py
  run tool_calls "$VPY" -B server/tests/test_tool_calls.py
  run images "$VPY" -B server/tests/test_images.py
  run anthropic "$VPY" -B server/tests/test_anthropic.py
  run responses "$VPY" -B server/tests/test_responses.py
  run updates "$VPY" -B server/tests/test_updates.py
  run stop "$VPY" -B server/tests/test_stop.py
  run monitor "$VPY" -B server/tests/test_monitor.py
  run front "$VPY" -B server/tests/test_front.py
  run fleet "$VPY" -B server/tests/test_fleet.py
  run http "$VPY" -B server/tests/test_http.py
  run env_names "$VPY" -B server/tests/test_env_names.py
  run security "$VPY" -B server/tests/test_security.py
  ;;
pin)
  run pin "$PY" -I -B - <<'P'
import json, os, sys
sys.path.insert(0, os.path.join(os.environ["NEO_INSTALL"], "setup"))
from neolib import conf, engine
m, v = engine.manifest(), conf.version()
problems = []
if m.get("version") != v:
    problems.append(f"setup/engine.json is for version {m.get('version')}, VERSION says {v}")
if m.get("source") != engine.source_id():
    problems.append("setup/engine.json was pinned for other engine source (release/pack.sh pins it)")
if not m.get("base", "").endswith("/v" + v):
    problems.append(f"setup/engine.json's address is not version {v}'s release")
print("\n".join(problems) or f"setup/engine.json belongs to this source ({v}, {m['sha256'][:16]}...)")
sys.exit(1 if problems else 0)
P
  ;;
constrain)
  VPY=$(venv_python)
  CM=${CMAKE:-cmake}
  run build "$CM" -S engine -B engine/build-cpu -DNEO_CPU_ONLY=ON -DCMAKE_BUILD_TYPE=Release
  run compile "$CM" --build engine/build-cpu -j "$JOBS" --target neo_constrain bench_constrain test_iq1s test_files
  run "IQ1_S as IQ1_M" engine/build-cpu/test_iq1s
  run "damaged files" engine/build-cpu/test_files
  run tokenizer "$VPY" -B .github/ci/tokenizer.py "$CI/tokenizer.gguf"
  run constrain "$VPY" -B server/tests/test_constrain.py "$CI/tokenizer.gguf" engine/build-cpu/libneo_constrain.so
  ;;
engine)
  run toolchain "$PY" -I -B - <<'P'
import os, sys
sys.path.insert(0, os.path.join(os.environ["NEO_INSTALL"], "setup"))
from neolib import engine
print("toolchain:", engine.toolchain())
P
  run build bash engine/build_release.sh "$ROOT/.neo/toolchain" "$CI/engine" "$JOBS"
  L=$CI/engine/libneo.so
  run "no local paths" bash -c "! strings -a '$L' | grep -E '/home/|/root/|/run/media|/mnt/|/github/|/runner/' | head -3 | grep ."
  run "loads, with the server's functions" "$PY" -I -B - "$L" <<'P'
import ctypes, os, re, sys
calls = sorted(set(re.findall(r"\bL\.(neo_\w+)\.argtypes", open("server/neo_server.py").read())))
try:
    L = ctypes.CDLL(sys.argv[1])  # no card is needed to load it; libcuda is opened only when a model is
except OSError as e:
    if "libcuda" not in str(e):
        raise
    print("skipped: this machine has no NVIDIA driver to load it against"); sys.exit(0)
missing = [f for f in calls if not hasattr(L, f)]
print(f"{len(calls)} functions, missing: {missing or 'none'}"); sys.exit(1 if missing else 0)
P
  OD=$(command -v objdump || echo "$ROOT/.neo/toolchain/bin/x86_64-conda-linux-gnu-objdump")
  G=$("$OD" -T "$L" | grep -oE 'GLIBC_[0-9.]+' | sort -Vu | tail -1)
  echo "highest glibc symbol: $G"
  run "runs on glibc 2.17 and newer" test "$(printf '%s\nGLIBC_2.17\n' "$G" | sort -V | tail -1)" = GLIBC_2.17
  ;;
*)
  sed -n '2,10p' "$0"; exit 2 ;;
esac
if [ ${#FAILED[@]} -gt 0 ]; then echo "failed: ${FAILED[*]}"; exit 1; fi
echo "all passed"
