// stay_lab: a chain of dependent matrix products x[i + 1] = f(W[i] x[i]) as launches in turn, and as one launch that stays on the card and goes from product to product: a
// block that is done asks for its first rows of the next one at once and waits only for the values it needs. NC copies of every value for groups of blocks.
// Values carry the product's number. The gate for the design "a step is one launch". usage: stay_lab [products]
#include "../src/util.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
using namespace neo;
constexpr int K = 2048, NM = 24, NB = 56;
typedef unsigned long long u64;
__device__ __forceinline__ u64 vol(const u64* p) {
    u64 v;
    asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(p));
    return v;
}
// NW warps, each takes every (56 NW)-th row, the next one on its way; products n0 .. n0 + n - 1; x: [4 in turn][NC][K]
template <int NW, int NC>
__global__ void __launch_bounds__(NW * 32, 1) k_stay(const uint4* __restrict__ W0, size_t stride, int M, u64* xw, int n0, int n) {
    __shared__ float xs[K];
    const int lane = threadIdx.x & 31, w = blockIdx.x * NW + (threadIdx.x >> 5), step = NB * NW;
    constexpr int N4 = K / 16 / 32;
    uint4 q[N4];
    auto row = [&](int i, int r) {
        const uint4* p = W0 + stride * (i % NM) + (size_t)min(r, M - 1) * (K / 16) + lane;
#pragma unroll
        for (int j = 0; j < N4; ++j) q[j] = __ldcg(p + 32 * j);
    };
    row(n0, w);
#pragma unroll 1
    for (int i = n0; i < n0 + n; ++i) {
        const u64* const x = xw + (size_t)(i % 4) * NC * K + (size_t)(blockIdx.x % NC) * K;
        const unsigned tag = i + 1;
#pragma unroll 1
        for (int k = threadIdx.x; k < K; k += NW * 32) {
            const int e = k % M;
            u64 v = vol(x + e);
            for (int c = 0; (unsigned)(v >> 32) != tag && c < 1 << 24; ++c) v = vol(x + e);
            const int b = k & 15, l = (k >> 4) & 31, j = k >> 9;
            xs[((b >> 2) * N4 + j) * 128 + l * 4 + (b & 3)] = __uint_as_float((unsigned)v);
        }
        __syncthreads();
        u64* const y = xw + (size_t)((i + 1) % 4) * NC * K;
#pragma unroll 1
        for (int r = w; r < M; r += step) {
            uint4 c[N4];
#pragma unroll
            for (int j = 0; j < N4; ++j) c[j] = q[j];
            if (r + step < M) row(i, r + step);
            else if (i + 1 < n0 + n) row(i + 1, w);
            float s = 0.f;
#pragma unroll
            for (int j = 0; j < N4; ++j) {
                const unsigned cw[4] = {c[j].x, c[j].y, c[j].z, c[j].w};
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const float4 v = *(const float4*)&xs[(g * N4 + j) * 128 + lane * 4];
                    const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                    for (int b = 0; b < 4; ++b) s = fmaf((float)(int)(signed char)(cw[g] >> (8 * b)), vv[b], s);
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            const float f = s * 2e-4f;
            const u64 o = (u64)(tag + 1) << 32 | __float_as_uint(f / (1.f + fabsf(f)) + 1e-3f * (r % 7));
            if (lane < NC && r < K) y[(size_t)lane * K + r] = o;
        }
        __syncthreads();
    }
}
int main(int argc, char** argv) {
    const int n = argc > 1 ? atoi(argv[1]) : 160, MM = 8192;  // products a step, as a step's launches
    std::vector<unsigned char> h((size_t)NM * MM * K);
    unsigned s = 1;
    for (auto& c : h) s = s * 1664525u + 1013904223u, c = s >> 24;
    uint8_t* W;
    CK(cudaMalloc(&W, h.size())); CK(cudaMemcpy(W, h.data(), h.size(), cudaMemcpyHostToDevice));
    u64* x;
    constexpr size_t XN = (size_t)4 * 8 * K;
    CK(cudaMalloc(&x, XN * 8));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    auto run = [&](const char* name, auto k, int NC, int M, int per) {  // per: products a launch
        float best = 1e9f; double sum = 0;
        for (int rep = 0; rep < 12; ++rep) {
            std::vector<u64> hx(XN, 0);
            for (int c = 0; c < NC; ++c) for (int i = 0; i < K; ++i) { const float f = std::sin(i * .37f); unsigned u; memcpy(&u, &f, 4); hx[(size_t)c * K + i] = 1ull << 32 | u; }
            CK(cudaMemcpy(x, hx.data(), XN * 8, cudaMemcpyHostToDevice));
            CK(cudaEventRecord(a));
            for (int i = 0; i < n; i += per) k((const uint4*)W, (size_t)MM * K / 16, M, x, i, std::min(per, n - i));
            CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
            float ms; CK(cudaEventElapsedTime(&ms, a, b)); if (rep > 3) best = std::min(best, ms);
            CK(cudaMemcpy(hx.data(), x, XN * 8, cudaMemcpyDeviceToHost));
            sum = 0; for (int i = 0; i < std::min(K, M); ++i) { const unsigned u = (unsigned)hx[(size_t)(n % 4) * NC * K + i]; float f; memcpy(&f, &u, 4); sum += f; }
        }
        printf("  %-34s %6.2f us a product (sum %.6f)\n", name, best * 1e3 / n, sum); fflush(stdout);
    };
#define KS(NW, NC) [&](const uint4* w, size_t st, int M, u64* x_, int i0, int c) { k_stay<NW, NC><<<NB, NW * 32>>>(w, st, M, x_, i0, c); }
    for (int M : {512, 1024, 2048, 4096, 6144}) {
        printf("%d x %d rows, %.1f MB, a chain of %d\n", K, M, K * M / 1e6, n);
        run("a launch each, 1 copy", KS(20, 1), 1, M, 1);
        run("a launch each, 7 copies", KS(20, 7), 7, M, 1);
        run("4 in a launch", KS(20, 7), 7, M, 4);
        run("all in one launch, 1 copy", KS(20, 1), 1, M, n);
        run("all in one launch, 7 copies", KS(20, 7), 7, M, n);
    }
    CK(cudaGetLastError());
}
