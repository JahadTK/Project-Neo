#!/bin/bash
# build.sh [BUILD_DIR]: configure and build the engine (CUDA 12.x, a host compiler CUDA accepts, sm_60).
#   CUDA_HOME    CUDA 12.x toolkit (default /usr/local/cuda-12.6; CUDA 13 dropped sm_60)
#   CUDAHOSTCXX  host C++ compiler for nvcc and the C++ sources (default g++-13; CUDA 12.6 accepts gcc up to 13)
#   CMAKE        cmake 3.24 or newer (default cmake)
#   LLAMA_DIR    optional llama.cpp source+build tree, for the reference tools (test_quant, ref_llama)
set -e
cd "$(dirname "$0")"
B=${1:-build}
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.6}
CXX_HOST=${CUDAHOSTCXX:-g++-13}
CMAKE=${CMAKE:-cmake}
if [ ! -f "$B/CMakeCache.txt" ]; then
  "$CMAKE" -S . -B "$B" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCMAKE_CUDA_HOST_COMPILER="$CXX_HOST" \
    -DCMAKE_CXX_COMPILER="$CXX_HOST" -DCMAKE_C_COMPILER="${CC:-${CXX_HOST/g++/gcc}}" \
    -DCMAKE_CUDA_ARCHITECTURES=60 ${LLAMA_DIR:+-DLLAMA_DIR="$LLAMA_DIR"}
fi
"$CMAKE" --build "$B" -j "$(nproc)"
