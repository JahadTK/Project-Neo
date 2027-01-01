// rec_lab: the recurrence's launch (k_rec) alone on one card, 1 to 4 tokens, with 0 to 2 accepted tokens of the window before. The matrix from another place of the memory each time. us, sum of the results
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
#include "../src/hctail.cuh"
#include "../src/hctail2.cuh"
#include "../src/mix.cuh"
#include "../src/ops.h"
#ifndef RECFILE
#define RECFILE "../src/rec.cuh"
#endif
namespace neo { namespace {
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }
constexpr int SD = 128, GO_N = 2048, GO_H = 16, GO_B = 56;
#ifdef STAMPS
__device__ unsigned long long go_ts[56 * 8];
#define go_stamp(k) if (threadIdx.x == 0) { unsigned long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); go_ts[blockIdx.x * 8 + k] = t_; }
#else
#define go_stamp(k)
#endif
#define go_stamp_any(k)
#include RECFILE
}}
using namespace neo;
int main(int argc, char**) {  // any argument: the rows go into the second card's memory, as in a step
    warm_up(2.5);
    constexpr int SETS = 12, C = 2 * 4 * SD + GO_H * SD; const int nkh = 4;
    unsigned s = 1; auto rnd = [&] { return s = s * 1664525u + 1013904223u, s >> 8; };
    auto fl = [&](size_t n, float a) { std::vector<float> f(n); for (auto& v : f) v = a * ((int)(rnd() % 2001) - 1000) * 1e-3f; float* d; cudaMalloc(&d, n * 4); cudaMemcpy(d, f.data(), n * 4, cudaMemcpyHostToDevice); return d; };
    std::vector<uint8_t> h((size_t)2048 * 2176); for (size_t b = 0; b < h.size(); b += 272) { for (int i = 0; i < 256; ++i) h[b + i] = (uint8_t)(int8_t)((int)(rnd() % 61) - 30); for (int i = 0; i < 8; ++i) ((unsigned short*)&h[b + 256])[i] = 0x1400 + rnd() % 256; }
    uint8_t* W; cudaMalloc(&W, h.size() * SETS); for (int i = 0; i < SETS; ++i) cudaMemcpy(W + i * h.size(), h.data(), h.size(), cudaMemcpyHostToDevice);
    float *qkv = fl(8 * C, 1.f), *x = fl(8 * 2048, 1.f), *wba = fl(32 * 2048, .02f), *dt = fl(16, 1.f), *sa = fl(16, 1.f), *st0 = fl((size_t)16 * SD * SD, 1.f), *st = fl((size_t)16 * SD * SD * SETS, 1.f), *z = fl(8 * 2048, 1.f), *nw = fl(128, 1.f), *lb = fl(8 * 16, .5f), *lg = fl(8 * 16, .1f), *y = fl(8 * 2048, 0.f), *bo = fl(128, 0.f), *go_ = fl(128, 0.f);
    unsigned long long *words, *mail; cudaMalloc(&words, 5 * 8 * 2048 * 8), cudaMemset(words, 0, 5 * 8 * 2048 * 8); if (argc > 1) { cudaSetDevice(1); cudaMalloc(&mail, 65536); cudaSetDevice(0); cudaDeviceEnablePeerAccess(1, 0); } else cudaMalloc(&mail, 8 * 2048 * 8); unsigned* err; cudaMalloc(&err, 4), cudaMemset(err, 0, 4); unsigned tag = 0;
    cudaEvent_t a, b; cudaEventCreate(&a), cudaEventCreate(&b);
    const int hold = getenv("HOLD") ? atoi(getenv("HOLD")) : 4000;
    const size_t h_size = h.size();
    auto go = [&](auto nt, int ln) {
        constexpr int NT = decltype(nt)::value; std::vector<float> v; double sum = 0;
        const bool cold = argc > 2;  // (then one launch at a time; else chains of 12, the time of one)
        for (int r = 0; r < 12 * 20; ++r) {
            const bool first = cold || r % 12 == 0, last = cold || r % 12 == 11;
            float* const S = st + (size_t)(r % SETS) * 16 * SD * SD;
            if (first) { for (int i = 0; i < SETS; ++i) cudaMemcpy(st + (size_t)i * 16 * SD * SD, st0, (size_t)16 * SD * SD * 4, cudaMemcpyDeviceToDevice); cudaDeviceSynchronize(); }
            if (argc > 2) {  // two arguments: other programs in between, so that this one's code is not at hand
#define OT(n) if (n != NT) k_rec<float, n><<<GO_B, 512>>>(qkv, x, wba, dt, sa, st, z, 2048, nw, nkh, 2048, 1e-6f, 0, bo, go_, GdnLazy{}, W, 2176, y, words, mail, ++tag, 5 | MAIL4, err, 4000);
                OT(5) OT(6) OT(7) OT(8) OT(1) OT(2) OT(3) OT(4)
                cudaMemcpy(S, st0, (size_t)16 * SD * SD * 4, cudaMemcpyDeviceToDevice); cudaDeviceSynchronize();
            }
            GdnLazy lz; lz.c = qkv, lz.b = lb, lz.g = lg, lz.n = ln;
            if (first) { if (!cold) k_warm<<<56, 640>>>((float*)err + 0); cudaEventRecord(a); }
            k_rec<float, NT><<<GO_B, 512>>>(qkv, x, wba, dt, sa, S, z, 2048, nw, nkh, 2048, 1e-6f, 0, bo, go_, lz, W + (r % SETS) * h.size(), 2176, y, words, mail, ++tag, 5 | MAIL4, err, hold);
            if (!last) continue;
            cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b); if (r >= 48) v.push_back(ms * 1000 / (cold ? 1 : 12));
        }
#ifdef STAMPS
        {
            unsigned long long h[56 * 8]; double a_[8][4] = {}; const int R = 200;
            for (int r = 0; r < R; ++r) {
                for (int q = 0; q < 6; ++q) { GdnLazy lz; lz.c = qkv, lz.b = lb, lz.g = lg, lz.n = ln; k_rec<float, NT><<<GO_B, 512>>>(qkv, x, wba, dt, sa, st + (size_t)(q % SETS) * 16 * SD * SD, z, 2048, nw, nkh, 2048, 1e-6f, 0, bo, go_, lz, W + ((r * 6 + q) % SETS) * h_size, 2176, y, words, mail, ++tag, 5 | MAIL4, err, hold); }
                cudaDeviceSynchronize(); cudaMemcpyFromSymbol(h, go_ts, sizeof h); unsigned long long z0 = ~0ull; for (int b = 0; b < 56; ++b) z0 = std::min(z0, h[b * 8]);
                for (int k = 0; k < 6; ++k) for (int g = 0; g < 2; ++g) { double lo = 1e30, hi = 0; for (int b = g ? 32 : 0; b < (g ? 56 : 32); ++b) { const double t = (double)(long long)(h[b * 8 + k] - z0) * 1e-3; lo = std::min(lo, t), hi = std::max(hi, t); } a_[k][2 * g] += lo / R, a_[k][2 * g + 1] += hi / R; }
            }
            printf("\n %d tokens | blocks with a state: gates %.1f-%.1f steps %.1f-%.1f staged %.1f-%.1f multiplied %.1f-%.1f | the others: staged %.1f-%.1f multiplied %.1f-%.1f sent %.1f-%.1f |", NT, a_[1][0], a_[1][1], a_[2][0], a_[2][1], a_[3][0], a_[3][1], a_[4][0], a_[4][1], a_[3][2], a_[3][3], a_[4][2], a_[4][3], a_[5][2], a_[5][3]);
        }
#endif
        std::vector<float> o(NT * 2048); cudaMemcpy(o.data(), y, o.size() * 4, cudaMemcpyDeviceToHost); for (float q : o) sum += std::fabs(q);
        unsigned e; cudaMemcpy(&e, err, 4, cudaMemcpyDeviceToHost); std::sort(v.begin(), v.end()); printf(" %6.2f", v[v.size() / 2]); if (e) printf("(err)"); cudaError_t c = cudaGetLastError(); if (c) printf("(%s)", cudaGetErrorString(c)); return sum;
    };
    for (int ln = 0; ln < 3; ++ln) {
#ifdef LONG  // 4 to 8 tokens
        printf("%d accepted: ", ln); { const double z[4] = {go(std::integral_constant<int, 4>{}, ln), go(std::integral_constant<int, 5>{}, ln), go(std::integral_constant<int, 6>{}, ln), go(std::integral_constant<int, 8>{}, ln)}; printf("   sums %.9g %.9g %.9g %.9g\n", z[0], z[1], z[2], z[3]); } continue;
#endif
        printf("%d accepted: ", ln); double q[4] = {go(std::integral_constant<int, 1>{}, ln), go(std::integral_constant<int, 2>{}, ln), go(std::integral_constant<int, 3>{}, ln), go(std::integral_constant<int, 4>{}, ln)};
        printf("   sums %.7g %.7g %.7g %.7g\n", q[0], q[1], q[2], q[3]);
    }
}
