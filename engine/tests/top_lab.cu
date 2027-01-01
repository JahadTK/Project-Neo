// top_lab: top8_block (mix.cuh) against top8: 40,000 rows of 256 scores, many with equal ones, some with NaN or all the same: the same picks, the same weights
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "../src/dequant.cuh"
#include "../src/dot.cuh"
#include "../src/q8l.cuh"
#include "../src/hctail.cuh"
#include "../src/hctail2.cuh"
#include "../src/mix.cuh"
using namespace neo::hct;
__global__ void __launch_bounds__(640, 1) k_new(const unsigned long long* w, unsigned* err, int* ids, float* ew) { top8_block(w + blockIdx.x * 256, 7, err, ids + blockIdx.x * 8, ew + blockIdx.x * 8); }
__global__ void __launch_bounds__(640, 1) k_old(const unsigned long long* w, unsigned* err, int* ids, float* ew) { if (threadIdx.x < 32) top8(w + blockIdx.x * 256, 7, err, ids + blockIdx.x * 8, ew + blockIdx.x * 8); }
int main() {
    const int R = 40000; std::vector<unsigned long long> h(R * 256); unsigned s = 1; auto rnd = [&] { return s = s * 1664525u + 1013904223u, s >> 8; };
    for (int r = 0; r < R; ++r) for (int i = 0; i < 256; ++i) {
        const int kind = r % 5; float v = ((int)(rnd() % 2000001) - 1000000) * 1e-5f;
        if (kind == 1) v = (float)(int)(rnd() % 400) * .05f; if (kind == 2) v = (float)(rnd() % 12); if (kind == 3) v = r % 2 ? 1.f : -2.f; if (kind == 4 && rnd() % 90 == 0) v = NAN;
        unsigned b; memcpy(&b, &v, 4); h[r * 256 + i] = b | 7ull << 32;
    }
    unsigned long long* w; unsigned* err; int* id[2]; float* ew[2]; cudaMalloc(&w, h.size() * 8), cudaMemcpy(w, h.data(), h.size() * 8, cudaMemcpyHostToDevice), cudaMalloc(&err, 4), cudaMemset(err, 0, 4);
    for (int k = 0; k < 2; ++k) cudaMalloc(&id[k], R * 32), cudaMalloc(&ew[k], R * 32);
    k_old<<<R, 640>>>(w, err, id[0], ew[0]), k_new<<<R, 640>>>(w, err, id[1], ew[1]);
    std::vector<int> a(R * 8), b(R * 8); std::vector<unsigned> x(R * 8), y(R * 8); cudaMemcpy(a.data(), id[0], R * 32, cudaMemcpyDeviceToHost), cudaMemcpy(b.data(), id[1], R * 32, cudaMemcpyDeviceToHost), cudaMemcpy(x.data(), ew[0], R * 32, cudaMemcpyDeviceToHost), cudaMemcpy(y.data(), ew[1], R * 32, cudaMemcpyDeviceToHost);
    int bad[5] = {}, bw[5] = {}; for (int i = 0; i < R * 8; ++i) bad[i / 8 % 5] += a[i] != b[i], bw[i / 8 % 5] += x[i] != y[i];
    printf("picks that differ: plain %d, some equal %d, many equal %d, all equal %d, with NaN %d; weights: %d %d %d %d %d%s\n", bad[0], bad[1], bad[2], bad[3], bad[4], bw[0], bw[1], bw[2], bw[3], bw[4], cudaGetLastError() ? " (error)" : "");
}
