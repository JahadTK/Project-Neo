#!/bin/bash
# build_release.sh TOOLCHAIN OUT_DIR [JOBS]: the self-contained engine library, from the source next to this script.
# TOOLCHAIN is the folder made from setup/toolchain-linux-64.lock (nvcc 12.6.85, gcc 13, CMake; glibc 2.17 headers), so
# the result runs on any x86-64 Linux with glibc 2.17 or newer. ./neo setup --build runs this; so does release/pack.sh.
set -e
T=$(cd "$1" && pwd); OUT=$2; J=${3:-4}
SRC=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
# built from a copy with a fixed name, so that the library carries no path of this computer
W=$(mktemp -d /tmp/neo-build.XXXXXX); trap 'rm -rf "$W"' EXIT
cp -r "$SRC/src" "$SRC/tools" "$SRC/tests" "$SRC/third_party" "$SRC/CMakeLists.txt" "$W/"
# conda-forge's gcc adds its own folder as a library search path to everything it links; not wanted here
sed -i 's| *%{!static:-rpath [^}]*}||' "$T"/lib/gcc/x86_64-conda-linux-gnu/*/specs
unset CFLAGS CXXFLAGS LDFLAGS NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS CPATH LIBRARY_PATH
export PATH=$T/bin:/usr/bin:/bin
G=$T/bin/x86_64-conda-linux-gnu-
cmake -G Ninja -S "$W" -B "$W/b" -DCMAKE_BUILD_TYPE=Release -DNEO_PORTABLE=ON -DLLAMA_DIR= -DCMAKE_SKIP_RPATH=ON \
  -DCMAKE_CUDA_COMPILER="$T/bin/nvcc" -DCMAKE_CUDA_HOST_COMPILER="${G}g++" -DCMAKE_CXX_COMPILER="${G}g++" -DCMAKE_C_COMPILER="${G}gcc" \
  -DCMAKE_CUDA_ARCHITECTURES=60 -DCUDAToolkit_ROOT="$T/targets/x86_64-linux"
nice cmake --build "$W/b" -j "$J" --target solo_api solo_cli
"${G}strip" --strip-unneeded -o "$OUT/libsolo_api.so" "$W/b/libsolo_api.so"
"${G}strip" -o "$OUT/solo_cli" "$W/b/solo_cli"
