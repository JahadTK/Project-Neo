// over_lab: what overlapping dependent launches can bring. A chain of matrix products x[i + 1] = f(W[i] x[i]), each a launch of 56 blocks: one after the
// other in one stream, or taken in turn by two streams, where a launch loads its first weights and then waits for its input, whose values carry the
// number of the launch that wrote them (as the mail between two cards does, duo.h). usage: over_lab [iters]
#include "../src/util.h"

#include <cmath>
#include <cstdio>
#include <vector>
using namespace neo;

constexpr int K = 2048, NM = 24;
typedef unsigned long long u64;
__device__ __forceinline__ u64 vol(const u64* p) {
    u64 v;
    asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(p));
    return v;
}
// NW warps a block, each takes every (56 NW)-th row; AH rows' weights are under way ahead of the one in use
// the other way: plain values, and a word that says the launch before is done: its last block writes it, NC copies 128 bytes apart
constexpr int NC = 8;
struct Done { unsigned count[32], flag[NC * 32]; };
__device__ __forceinline__ void await(const Done* d, unsigned num) {
    if (threadIdx.x == 0)
        for (int n = 0; (int)(*(const volatile unsigned*)&d->flag[blockIdx.x % NC * 32] - num) < 0 && n < 1 << 24; ++n) {}
    __syncthreads();
    __threadfence();
}
__device__ __forceinline__ void finished(Done* d, unsigned num) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(&d->count[0], 1u) % gridDim.x == gridDim.x - 1)
            for (int i = 0; i < NC; ++i) *(volatile unsigned*)&d->flag[i * 32] = num;
    }
}
template <int NW, int AH, bool D = false>
__global__ void __launch_bounds__(NW * 32, 2) k_mv(const uint4* __restrict__ W, int M, const u64* x, u64* y, unsigned tag, Done* done = nullptr) {
    __shared__ float xs[K];
    const int lane = threadIdx.x & 31, w = blockIdx.x * NW + (threadIdx.x >> 5), step = gridDim.x * NW;
    constexpr int N4 = K / 16 / 32;  // 16-byte words of a row a lane has
    uint4 q[AH][N4];
#pragma unroll
    for (int a = 0; a < AH; ++a)
#pragma unroll
        for (int i = 0; i < N4; ++i) q[a][i] = __ldcg(W + (size_t)min(w + a * step, M - 1) * (K / 16) + 32 * i + lane);
    if (D) await(done, tag - 1);
    for (int i = threadIdx.x; i < K; i += NW * 32) {
        const int e = i % M;  // fewer rows than values: they are used again
        u64 v = D ? (u64)__ldcg((const unsigned*)x + e) : vol(x + e);
        if (!D)
            for (int n = 0; (unsigned)(v >> 32) != tag && n < 1 << 24; ++n) v = vol(x + e);
        // laid out so that neighbouring lanes read neighbouring words: value 16 (32 j + l) + b at [b / 4][j][l].b % 4
        const int b = i & 15, l = (i >> 4) & 31, j = i >> 9;
        xs[((b >> 2) * N4 + j) * 128 + l * 4 + (b & 3)] = __uint_as_float((unsigned)v);
    }
    __syncthreads();
    int a = 0;
    for (int r = w; r < M; r += step) {
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < N4; ++j) {
            const uint4 c = q[0][j];
            const unsigned cw[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const float4 v = *(const float4*)&xs[(g * N4 + j) * 128 + lane * 4];
                const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int b = 0; b < 4; ++b) s = fmaf((float)(int)(signed char)(cw[g] >> (8 * b)), vv[b], s);
            }
        }
#pragma unroll
        for (int k = 0; k + 1 < AH; ++k)
#pragma unroll
            for (int j = 0; j < N4; ++j) q[k][j] = q[k + 1][j];
#pragma unroll
        for (int j = 0; j < N4; ++j) q[AH - 1][j] = __ldcg(W + (size_t)min(r + AH * step, M - 1) * (K / 16) + 32 * j + lane);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) {
            const float f = s * 2e-4f;
            const float g = f / (1.f + fabsf(f)) + 1e-3f * (r % 7);
            if (D) ((float*)y)[r] = g;
            else y[r] = (u64)(tag + 1) << 32 | __float_as_uint(g);
        }
        ++a;
    }
    if (D) finished(done, tag);
}

int main(int argc, char** argv) {
    const int iters = argc > 1 ? atoi(argv[1]) : 4000;
    const int MM = 8192;
    std::vector<unsigned char> h((size_t)NM * MM * K);
    unsigned s = 1;
    for (auto& c : h) s = s * 1664525u + 1013904223u, c = s >> 24;
    uint8_t* W;
    CK(cudaMalloc(&W, h.size())); CK(cudaMemcpy(W, h.data(), h.size(), cudaMemcpyHostToDevice));
    u64* x[4];
    for (auto& p : x) CK(cudaMalloc(&p, MM * 8));
    Done* done;
    CK(cudaMalloc(&done, sizeof(Done)));
    cudaStream_t st[2];
    for (auto& c : st) CK(cudaStreamCreateWithFlags(&c, cudaStreamNonBlocking));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    auto run = [&](const char* name, auto kernel, int nt, int M, int ns, bool dep, bool plain = false) {
        CK(cudaMemsetAsync(done, 0, sizeof(Done), st[0]));
        std::vector<u64> hx(MM);
        for (int i = 0; i < MM; ++i) { const float f = std::sin(i * .37f); unsigned u; memcpy(&u, &f, 4); if (plain) ((unsigned*)hx.data())[i] = u; else hx[i] = 1ull << 32 | u; }
        for (auto p : x) CK(cudaMemsetAsync(p, 0, MM * 8, st[0]));
        CK(cudaMemcpyAsync(x[0], hx.data(), MM * 8, cudaMemcpyHostToDevice, st[0]));
        if (!dep) for (int k = 1; k < 4; ++k) CK(cudaMemcpyAsync(x[k], hx.data(), MM * 8, cudaMemcpyHostToDevice, st[0]));
        CK(cudaDeviceSynchronize());
        const double t0 = now_s();
        for (int i = 0; i < iters; ++i)
            if (dep) kernel(st[i % ns], (const uint4*)(W + (size_t)(i % NM) * MM * K), M, x[i % 4], x[(i + 1) % 4], (unsigned)(1 + i));
            else kernel(st[i % ns], (const uint4*)(W + (size_t)(i % NM) * MM * K), M, x[i % ns], x[2 + i % ns], 1u);
        CK(cudaDeviceSynchronize());
        const double us = (now_s() - t0) * 1e6 / iters;
        std::vector<u64> o(MM);
        CK(cudaMemcpy(o.data(), x[iters % 4], MM * 8, cudaMemcpyDeviceToHost));
        double sum = 0;
        for (int i = 0; i < K; ++i) { const unsigned u = plain ? ((unsigned*)o.data())[i] : (unsigned)o[i]; float f; memcpy(&f, &u, 4); sum += f; }
        printf("%-34s %4d rows (%4.1f MB), %s, %d stream%s: %6.2f us a launch, %3.0f GB/s%s", name, M, M * K / 1e6, dep ? "a chain  " : "unrelated", ns, ns > 1 ? "s" : " ", us, M * K / us / 1e3, dep ? "" : "\n");
        if (dep) printf("  (sum %.6f)\n", sum);
        fflush(stdout);
    };
#define KN(NW, AH) [&](cudaStream_t s_, const uint4* w_, int m_, const u64* a_, u64* b_, unsigned t_) { k_mv<NW, AH><<<56, NW * 32, 0, s_>>>(w_, m_, a_, b_, t_); }
#define KD(NW, AH) [&](cudaStream_t s_, const uint4* w_, int m_, const u64* a_, u64* b_, unsigned t_) { k_mv<NW, AH, true><<<56, NW * 32, 0, s_>>>(w_, m_, a_, b_, t_, done); }
    const int it = iters;
    run("warm-up", KN(10, 1), 320, 8192, 1, true);
    for (int M : {512, 1024, 2048, 4096, 8192}) {
        run("in turn", KN(10, 1), 320, M, 1, true);
        run("in turn, plain values", KD(10, 1), 320, M, 1, true, true);
        run("overlapping, numbered values", KN(10, 1), 320, M, 2, true);
        run("overlapping, a word when done", KD(10, 1), 320, M, 2, true, true);
    }
    CK(cudaGetLastError());
}
