// att_lab: the attention's launch of a short window (k_att_tile) alone on one card, without and with the queries made in it (PRE), 1 to 3 tokens: us in chains of 12, and with -DSTAMPS when the blocks
// have come where (us after the first block's start, the median and the last block)
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <vector>
#include "warm.h"
#include <cuda_fp16.h>
#include "../src/dequant.cuh"
#include "../src/dot.cuh"
#include "../src/q8l.cuh"
#include "../src/idxkey.cuh"
#include "../src/ops.h"
#ifndef TILEFILE
#define TILEFILE "../src/atttile.cuh"
#endif
namespace neo { namespace {
constexpr int HD = 256;
__device__ __forceinline__ int kvs_code(const KVView&, int p) { return p; }
__device__ __forceinline__ const block_q8_0* kvs_row(const KVView& kv, int c, int, int val) { return (const block_q8_0*)(val ? kv.v : kv.k) + (size_t)c * 8; }
#ifdef STAMPS
__device__ unsigned long long at_ts[56 * 8];
#define AT_STAMP(k) if (threadIdx.x == 0) { unsigned long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); at_ts[blockIdx.x * 8 + k] = t_; }
#endif
#include TILEFILE
}}
using namespace neo;
int main(int argc, char** argv) {
    warm_up(2.5);
    constexpr int SETS = 12, CELLS = 2100;
    unsigned s = 1; auto rnd = [&] { return s = s * 1664525u + 1013904223u, s >> 8; };
    auto fl = [&](size_t n) { std::vector<float> f(n); for (auto& v : f) v = ((int)(rnd() % 2001) - 1000) * 1e-3f; float* d; cudaMalloc(&d, n * 4); cudaMemcpy(d, f.data(), n * 4, cudaMemcpyHostToDevice); return d; };
    std::vector<uint8_t> h((size_t)CELLS * 272); for (size_t b = 0; b < h.size(); b += 34) { *(uint16_t*)&h[b] = 0x1c00; for (int i = 2; i < 34; ++i) h[b + i] = (uint8_t)(int8_t)((int)(rnd() % 200) - 100); }
    KVView kv[SETS]; for (auto& k : kv) { uint8_t *a, *b; cudaMalloc(&a, h.size()), cudaMalloc(&b, h.size()); cudaMemcpy(a, h.data(), h.size(), cudaMemcpyHostToDevice), cudaMemcpy(b, h.data(), h.size(), cudaMemcpyHostToDevice); k.k = a, k.v = b; }
    float *q = fl(3 * 8 * HD), *qf = fl(3 * 16 * HD), *kin = fl(3 * HD), *vin = fl(3 * HD), *qn = fl(HD), *kn = fl(HD), *rope = fl(1024 * HD), *part; cudaMalloc(&part, 3 * 8 * 56 * 264 * 4);
    cudaEvent_t a, b; cudaEventCreate(&a), cudaEventCreate(&b); int* dpos; cudaMalloc(&dpos, 64);
    for (int cells : {300, 1000}) {
        auto go = [&](auto nt, auto pre) {
            constexpr int NT = decltype(nt)::value; constexpr bool P = decltype(pre)::value;
            int hp[12]; for (int k = 0; k < 4; ++k) for (int t = 0; t < 3; ++t) hp[3 * k + t] = cells + t;
            cudaMemcpy(dpos, hp, 48, cudaMemcpyHostToDevice);
            AttPre p; p.qf = qf, p.kin = kin, p.vin = vin, p.qn = qn, p.kn = kn, p.dpos = dpos, p.max_T = 3, p.n_rot = 256, p.eps = 1e-6f, p.base = 1e6f, p.rope = rope;
            float best = 1e9f;
            for (int r = 0; r < 30; ++r) {
                cudaEventRecord(a); for (int i = 0; i < SETS; ++i) k_att_tile<NT, false, P><<<56, TL_W * 32>>>(q, kv[i], part, dpos + 9, .0625f, p);
                cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b); best = std::min(best, ms * 1e3f / SETS);
            }
            printf("%4d cells, %d tokens%s: %.1f us", cells, NT, P ? ", with its queries" : "", best);
#ifdef STAMPS
            unsigned long long t[56 * 8]; cudaMemcpyFromSymbol(t, at_ts, sizeof(t)); unsigned long long z = ~0ull; for (int i = 0; i < 56; ++i) z = std::min(z, t[8 * i]);
            for (int k = 0; k < 8; ++k) { std::vector<double> v; for (int i = 0; i < 56; ++i) if (t[8 * i + k] >= z) v.push_back((t[8 * i + k] - z) * 1e-3); std::sort(v.begin(), v.end()); if (!v.empty()) printf("  [%d] %.1f %.1f", k, v[v.size() / 2], v.back()); }
#endif
            printf("\n"); if (cudaGetLastError() != cudaSuccess) printf("error\n");
        };
        using T = std::true_type; using F = std::false_type;
        go(std::integral_constant<int, 1>{}, F{}), go(std::integral_constant<int, 1>{}, T{}), go(std::integral_constant<int, 2>{}, F{}), go(std::integral_constant<int, 2>{}, T{}), go(std::integral_constant<int, 3>{}, F{}), go(std::integral_constant<int, 3>{}, T{});
    }
}
