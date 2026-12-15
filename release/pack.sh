#!/bin/bash
# release/pack.sh OUT_DIR [TOOLCHAIN]: builds the ready-made engine for the version in VERSION, packs it for the GitHub
# release v<VERSION>, and pins its SHA-256 and the hash of the engine source in setup/engine.json. Commit that file, tag
# v<VERSION>, and upload the .tar.gz to that release. TOOLCHAIN: a folder made from setup/toolchain-linux-64.lock
# (default .neo/toolchain, which ./neo setup --build creates). JOBS: compile jobs (default 4).
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$1"; OUT=$(cd "$1" && pwd); T=${2:-$ROOT/.neo/toolchain}
V=$(cat "$ROOT/VERSION")
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
bash "$ROOT/engine/build_release.sh" "$T" "$W" "${JOBS:-4}" > "$OUT/build.log" 2>&1 || { tail -20 "$OUT/build.log"; exit 1; }
L=$W/libneo.so
if strings -a "$L" | grep -E "/home/|/root/|/run/media|/mnt/|$USER@" | head -3 | grep .; then echo "the library holds paths of this computer" >&2; exit 1; fi
echo "highest glibc symbol: $(objdump -T "$L" | grep -oE 'GLIBC_[0-9.]+' | sort -Vu | tail -1); libstdc++ symbols needed: $(objdump -T "$L" | grep -cE 'UND.*(GLIBCXX|CXXABI)' || true)"
D=neo-engine-$V-linux-x86_64
mkdir "$W/$D"; cp "$L" "$ROOT/release/NOTICE.txt" "$ROOT/LICENSE" "$W/$D/"
ln -s libneo.so "$W/$D/libsolo_api.so"  # its name before 0.8.0, for 0.8 and 0.9
tar -C "$W" --sort=name --owner=0 --group=0 --numeric-owner --mtime=@0 -cf - "$D" | gzip -9n > "$OUT/$D.tar.gz"
cp "$W/neo_cli" "$OUT/"
python3 -I - "$ROOT" "$OUT/$D.tar.gz" "$V" <<'P'
import hashlib, json, os, sys
root, f, v = sys.argv[1:]
sys.path.insert(0, os.path.join(root, "setup")); sys.dont_write_bytecode = True
from neolib import engine
m = {"version": v, "file": os.path.basename(f), "size": os.path.getsize(f), "sha256": hashlib.sha256(open(f, "rb").read()).hexdigest(),
     "source": engine.source_id(root), "base": f"https://github.com/JahadTK/Project-Neo/releases/download/v{v}"}
open(os.path.join(root, "setup/engine.json"), "w").write(json.dumps(m, indent=1) + "\n")
print(json.dumps(m, indent=1))
P
