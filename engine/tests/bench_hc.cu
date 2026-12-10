// Project Neo microbenchmark: why the hc up+mix kernel takes ~17 us in the decode pipeline vs ~8 us in bench_q8l.
// A copy of the real k_q8l_hc_up_mix (ops.cu) with its real prologue (sum of P split-K partials, silu) and epilogue
// (4 xn reads, sigmoids), timed with 40 weight matrices in rotation (L2-cold like decode), plus variants:
//   P = 8 vs 1, prologue removed, epilogue removed, xn/part L2-cold (rotated), a preceding L2-thrashing kernel,
//   a preceding dependent producer of `part` (like the down_inject matvec), and grid sizes.
// usage: bench_hc   (run under nvprof --print-gpu-trace for per-kernel durations as in the pipeline)
#include "../src/dequant.cuh"
#include "../src/q8l.cuh"
#include "../src/util.h"

#include <cstdio>
#include <vector>

using namespace solo;

constexpr int NE = 2048, NM = 40, NR = 260;
constexpr size_t RB = 272, MB = (size_t)4 * NE * RB;

__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

// MODE 0: real kernel; 1: no prologue (lo = part row 0 directly); 2: no epilogue (g written raw)
template <int MODE>
__global__ void __launch_bounds__(256) kReal(const uint8_t* __restrict__ Wup, size_t rb, const float* __restrict__ part,
                                             int P, int nr, int has_inject, const float* __restrict__ xn,
                                             float* __restrict__ mixed, float* __restrict__ inject, int n_embd) {
    __shared__ __align__(16) float lo[256];
    const int t = blockIdx.y, lane = threadIdx.x & 31, hf = lane >> 4;
    const int i0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 2;
    Q8Lw w[2][2];
#pragma unroll
    for (int cc = 0; cc < 2; ++cc)
#pragma unroll
        for (int k = 0; k < 2; ++k)
            q8l_load256(Wup + (size_t)((hf + 2 * k) * n_embd + min(i0 + cc, n_embd - 1)) * rb, lane, w[cc][k]);
    auto li = [&](int j) {
        float v = 0.f;
        for (int p = 0; p < P; ++p) v += part[((size_t)p * gridDim.y + t) * nr + j];
        return v;
    };
    if (MODE == 1) lo[threadIdx.x] = part[threadIdx.x];
    else lo[threadIdx.x] = silu(li(threadIdx.x) * 0.25f);
    if (MODE != 1 && has_inject && blockIdx.x == 0 && threadIdx.x < 4) inject[t * 4 + threadIdx.x] = li(256 + threadIdx.x) * 0.25f;
    __syncthreads();
    float xv[16];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float4 v = *(const float4*)(lo + 16 * (lane & 15) + 4 * k);
        xv[4 * k] = v.x; xv[4 * k + 1] = v.y; xv[4 * k + 2] = v.z; xv[4 * k + 3] = v.w;
    }
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
        float g0 = q8l_dot(w[cc][0], xv), g1 = q8l_dot(w[cc][1], xv);
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            g0 += __shfl_xor_sync(0xffffffffu, g0, o);
            g1 += __shfl_xor_sync(0xffffffffu, g1, o);
        }
        const float o0 = __shfl_xor_sync(0xffffffffu, g0, 16), o1 = __shfl_xor_sync(0xffffffffu, g1, 16);
        const int i = i0 + cc;
        if (lane == 0 && i < n_embd) {
            const float gs[4] = {g0, o0, g1, o1};
            if (MODE == 2) {
                mixed[(size_t)t * n_embd + i] = gs[0] + gs[1] + gs[2] + gs[3];
            } else {
                const size_t b = (size_t)t * 4 * n_embd + i;
                float acc = xn[b] * sigm(gs[0]);
                for (int s = 1; s < 4; ++s) acc += xn[b + s * n_embd] * sigm(gs[s]);
                mixed[(size_t)t * n_embd + i] = acc * 0.25f;
            }
        }
    }
}

// streams n16 16-byte words (L2 thrash: 16 MB > 4 MB L2)
__global__ void kThrash(const uint4* __restrict__ p, size_t n16, float* out) {
    uint32_t a = 0;
    for (size_t i = blockIdx.x * 256 + threadIdx.x; i < n16; i += (size_t)gridDim.x * 256) {
        const uint4 v = p[i];
        a ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (a == 0x12345678u) out[0] = 1.f;
}

// a producer of part like the down_inject split-K matvec tail: 8 parts x 260 values written by few blocks
__global__ void kProduce(float* part, int n, float v) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) part[i] = v + (i & 7) * 1e-3f;
}

__global__ void kSpin(float* p, int n) {
    float v = threadIdx.x;
    for (int i = 0; i < n; ++i) v = fmaf(v, 1.0000001f, 0.5f);
    if (v == 1.2345f) p[0] = v;
}

template <class F>
static float timeit(F f, int it = 400) {
    for (int i = 0; i < 40; ++i) f(i);
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a);
    for (int i = 0; i < it; ++i) f(i);
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms;
    cudaEventElapsedTime(&ms, a, b);
    CK(cudaGetLastError());
    return ms * 1000 / it;
}

int main(int argc, char** argv) {
    const int it = argc > 1 ? atoi(argv[1]) : 400;
    uint8_t* W;
    CK(cudaMalloc(&W, MB * NM));
    std::vector<uint8_t> h(MB * NM);
    for (size_t i = 0; i < h.size(); ++i) h[i] = (uint8_t)(i * 2654435761u >> 13);
    for (size_t r = 0; r < (size_t)4 * NE * NM; ++r)
        for (int k = 0; k < 8; ++k) {
            h[r * RB + 256 + 2 * k] = 0x00;
            h[r * RB + 257 + 2 * k] = 0x20;
        }
    CK(cudaMemcpy(W, h.data(), h.size(), cudaMemcpyHostToDevice));
    const int P = 8;
    float *part, *xn, *mixed, *inject, *out;
    CK(cudaMalloc(&part, (size_t)NM * P * NR * 4));
    CK(cudaMalloc(&xn, (size_t)NM * 4 * NE * 4));
    CK(cudaMalloc(&mixed, NE * 4));
    CK(cudaMalloc(&inject, 64));
    CK(cudaMalloc(&out, 64));
    std::vector<float> hf((size_t)NM * 4 * NE, 0.01f);
    CK(cudaMemcpy(xn, hf.data(), hf.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(part, hf.data(), (size_t)NM * P * NR * 4, cudaMemcpyHostToDevice));
    uint4* th;
    const size_t TH = (size_t)16 << 20;
    CK(cudaMalloc(&th, TH));
    CK(cudaMemset(th, 1, TH));
    {
        const double t0 = now_s();
        while (now_s() - t0 < 3.0) {
            kSpin<<<224, 256>>>(out, 200000);
            CK(cudaDeviceSynchronize());
        }
    }
    const dim3 g(NE / 16, 1);
    auto real = [&](int i, int p, bool cold_act) {
        const int a = cold_act ? i % NM : 0;
        kReal<0><<<g, 256>>>(W + (i % NM) * MB, RB, part + (size_t)a * P * NR, p, NR, 1, xn + (size_t)a * 4 * NE, mixed,
                             inject, NE);
    };
    printf("all times us per launch (events, %d launches; weights rotated over %d matrices = L2-cold)\n", it, NM);
    printf("real P=8                    %7.2f\n", timeit([&](int i) { real(i, 8, false); }, it));
    printf("real P=1                    %7.2f\n", timeit([&](int i) { real(i, 1, false); }, it));
    printf("real P=8, xn/part rotated   %7.2f\n", timeit([&](int i) { real(i, 8, true); }, it));
    printf("no prologue                 %7.2f\n", timeit([&](int i) {
        kReal<1><<<g, 256>>>(W + (i % NM) * MB, RB, part, 8, NR, 1, xn, mixed, inject, NE); }, it));
    printf("no epilogue                 %7.2f\n", timeit([&](int i) {
        kReal<2><<<g, 256>>>(W + (i % NM) * MB, RB, part, 8, NR, 1, xn, mixed, inject, NE); }, it));
    printf("weights hot (1 matrix)      %7.2f\n", timeit([&](int i) {
        kReal<0><<<g, 256>>>(W, RB, part, 8, NR, 1, xn, mixed, inject, NE); }, it));
    const float tt = timeit([&](int) { kThrash<<<224, 256>>>(th, TH / 16, out); }, it / 4);
    const float tp = timeit([&](int i) { kThrash<<<224, 256>>>(th, TH / 16, out); real(i, 8, false); }, it / 4);
    printf("thrash 16 MB alone          %7.2f\n", tt);
    printf("thrash + real (difference)  %7.2f\n", tp - tt);
    const float tq = timeit([&](int) { kProduce<<<8, 256>>>(part, P * NR, 0.01f); }, it);
    const float tqp = timeit([&](int i) { kProduce<<<8, 256>>>(part, P * NR, 0.01f); real(i, 8, false); }, it);
    printf("producer alone              %7.2f\n", tq);
    printf("producer + real (difference)%7.2f\n", tqp - tq);
    return 0;
}
