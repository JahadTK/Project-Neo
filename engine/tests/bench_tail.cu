// Project Neo microbenchmark (round 7): the decode hc chain as three kernels (k_hc_post_norm + k_q8l_mv1<2,2> +
// k_q8l_hc_up_mix, copies of the real ones) vs the persistent k_hc_tail (hctail.cuh). Random Q8L weights, 40 sets in
// rotation (L2-cold like decode). Checks bit-identity (res, xn, mixed, inject) for T = 1..16 against the three kernels
// (for T > 1 the reference runs the one-column matvec per column) and times both with events.
// usage: bench_tail [iters]
#define HCT_TS
#include "../src/hctail.cuh"
#include "../src/util.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>

using namespace neo;
static int g_dbg = 0;

constexpr int NE = 2048, NM = 40, NR = 260, KD = 4 * NE;
constexpr size_t RBUP = 272, RBDI = (size_t)KD / 256 * 272;
constexpr size_t MUP = (size_t)4 * NE * RBUP, MDI = (size_t)NR * RBDI;

__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float block_sum(float v) {
    __shared__ float sh[32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    const int nw = blockDim.x >> 5;
    v = lane < nw ? sh[lane] : 0.f;
    return warp_sum(v);
}

__global__ void __launch_bounds__(512) k_hc_post_norm(float* __restrict__ res, const float* __restrict__ out,
                                                      const float* __restrict__ inject, const float* __restrict__ w,
                                                      float* __restrict__ xn, int n_embd, float eps) {
    const int ts = blockIdx.x, t = ts / 4, s = ts % 4;
    float* x = res + (size_t)ts * n_embd;
    const float* ot = out + (size_t)t * n_embd;
    const float wi = sigm(inject[t * 4 + s]) * 2.0f;
    constexpr int PT = 8;
    float v[PT];
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < PT; ++k) {
        const int i = threadIdx.x + 512 * k;
        if (i < n_embd) {
            v[k] = x[i] + ot[i] * wi;
            x[i] = v[k];
            ss += v[k] * v[k];
        }
    }
    ss = block_sum(ss);
    const float scale = rsqrtf(ss / n_embd + eps);
    const float* ws = w + (size_t)s * n_embd;
    float* o = xn + (size_t)ts * n_embd;
#pragma unroll
    for (int k = 0; k < PT; ++k) {
        const int i = threadIdx.x + 512 * k;
        if (i < n_embd) o[i] = (v[k] * scale) * ws[i];
    }
}

// k_q8l_mv1<2,2> (P > 1 branch), part written at part[(p * ldp_cols + col) * nr + row]
__global__ void __launch_bounds__(128) k_mv1(const uint8_t* __restrict__ W, size_t rb, int nr, const float* __restrict__ x,
                                             float* __restrict__ part, int P, int ncols, int col) {
    constexpr int R = 2, CPP = 2;
    const int lane = threadIdx.x & 31;
    const int u = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int ng = (nr + R - 1) / R;
    if (u >= ng * P) return;
    const int p = u / ng, g = u % ng;
    Q8Lw w[CPP][R];
#pragma unroll
    for (int k = 0; k < CPP; ++k)
#pragma unroll
        for (int r = 0; r < R; ++r) q8l_load(W + (size_t)min(g * R + r, nr - 1) * rb, p * CPP + k, lane, w[k][r]);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
#pragma unroll
    for (int k = 0; k < CPP; ++k) {
        float xv[16];
        q8l_x(x, p * CPP + k, lane, false, xv);
#pragma unroll
        for (int r = 0; r < R; ++r) acc[r] += q8l_dot(w[k][r], xv);
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = acc[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        const int row = g * R + r;
        if (lane == 0 && row < nr) part[((size_t)p * ncols + col) * nr + row] = v;
    }
}

__global__ void __launch_bounds__(256) k_q8l_hc_up_mix(const uint8_t* __restrict__ Wup, size_t rb, const float* __restrict__ part,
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
    lo[threadIdx.x] = silu(li(threadIdx.x) * 0.25f);
    if (has_inject && blockIdx.x == 0 && threadIdx.x < 4) inject[t * 4 + threadIdx.x] = li(256 + threadIdx.x) * 0.25f;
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
            const size_t b = (size_t)t * 4 * n_embd + i;
            float acc = xn[b] * sigm(gs[0]);
            for (int s = 1; s < 4; ++s) acc += xn[b + s * n_embd] * sigm(gs[s]);
            mixed[(size_t)t * n_embd + i] = acc * 0.25f;
        }
    }
}

__global__ void k_pref(const char* __restrict__ p, size_t nlines) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < nlines; i += (size_t)gridDim.x * blockDim.x)
    {
        uint32_t v;
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p + i * 32));
        if (v == 0x9e3779b9u) asm volatile("trap;");
    }
}
__global__ void k_spin(long long cyc) {
    const long long t0 = clock64();
    while (clock64() - t0 < cyc) {
    }
}

static uint16_t f2h(float f) {  // positive normal range only
    uint32_t b;
    memcpy(&b, &f, 4);
    const int e = (int)((b >> 23) & 255) - 127 + 15;
    return (uint16_t)((e << 10) | ((b >> 13) & 1023));
}
static void fill_q8l(std::vector<uint8_t>& v, size_t rows, size_t rb, float sc) {
    v.resize(rows * rb);
    for (size_t r = 0; r < rows; ++r)
        for (size_t sb = 0; sb < rb / 272; ++sb) {
            uint8_t* p = v.data() + r * rb + sb * 272;
            for (int i = 0; i < 256; ++i) p[i] = (uint8_t)(rand() & 255);
            for (int i = 0; i < 8; ++i) {
                const uint16_t h = f2h(sc * (0.5f + (rand() % 1000) / 1000.f));
                memcpy(p + 256 + 2 * i, &h, 2);
            }
        }
}
static std::vector<float> rnd(size_t n, float a) {
    std::vector<float> v(n);
    for (auto& x : v) x = a * ((rand() % 20001) / 10000.f - 1.f);
    return v;
}
template <class T>
static T* up(const std::vector<T>& v) {
    T* d;
    CK(cudaMalloc(&d, v.size() * sizeof(T)));
    CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
template <class T>
static std::vector<T> down(const T* d, size_t n) {
    std::vector<T> v(n);
    CK(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

int main(int argc, char** argv) {
    const int iters = argc > 1 ? atoi(argv[1]) : 2000;
    g_dbg = argc > 2 ? atoi(argv[2]) : 0;
    int nsm = 0;
    CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0));
    std::vector<uint8_t> hup, hdi;
    fill_q8l(hup, (size_t)4 * NE * NM, RBUP, 2e-3f);
    fill_q8l(hdi, (size_t)NR * NM, RBDI, 2e-4f);
    uint8_t* dup = up(hup);
    uint8_t* ddi = up(hdi);
    const int TM = 16;
    auto hres = rnd((size_t)TM * KD, 1.f), hout = rnd((size_t)TM * NE, 1.f), hinj = rnd(TM * 4, 1.f);
    auto hnw = rnd((size_t)4 * NE, 1.f);
    float *res[2], *xn[2], *mixed[2], *inj[2], *part[2];
    for (int k = 0; k < 2; ++k) {
        res[k] = up(hres);
        xn[k] = up(std::vector<float>((size_t)TM * KD, 0.f));
        mixed[k] = up(std::vector<float>((size_t)TM * NE, 0.f));
        inj[k] = up(hinj);
        part[k] = up(std::vector<float>((size_t)8 * TM * NR, 0.f));
    }
    float* out = up(hout);
    float* nw = up(hnw);
    unsigned long long* bar;
    CK(cudaMalloc(&bar, 128));
    CK(cudaMemset(bar, 0, 128));
    const float eps = 1e-6f;
    cudaStream_t st = 0;

    auto ref = [&](int T, int m, int k) {
        k_hc_post_norm<<<T * 4, 512, 0, st>>>(res[k], out, inj[k], nw, xn[k], NE, eps);
        const int ng = NR / 2, units = ng * 8;
        for (int t = 0; t < T; ++t)
            k_mv1<<<(units + 3) / 4, 128, 0, st>>>(ddi + m * MDI, RBDI, NR, xn[k] + (size_t)t * KD, part[k], 8, T, t);
        k_q8l_hc_up_mix<<<dim3(NE / 16, T), 256, 0, st>>>(dup + m * MUP, RBUP, part[k], 8, NR, 1, xn[k], mixed[k], inj[k], NE);
    };
    auto fused = [&](int T, int m, int k) {
        hc_tail_launch(ddi + m * MDI, RBDI, dup + m * MUP, RBUP, res[k], out, inj[k], nw, xn[k], part[k], mixed[k],
                       inj[k], 2, NR, eps, bar, T, nsm, st);
    };
    // correctness: 3 chained steps (inject feeds back), T = 1..16
    bool allok = true;
    for (int T = 1; T <= TM; ++T) {
        for (int k = 0; k < 2; ++k) {
            CK(cudaMemcpy(res[k], hres.data(), hres.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(inj[k], hinj.data(), hinj.size() * 4, cudaMemcpyHostToDevice));
        }
        for (int step = 0; step < 3; ++step) {
            ref(T, step, 0);
            fused(T, step, 1);
        }
        CK(cudaDeviceSynchronize());
        int bad = 0;
        auto cmp = [&](const float* a, const float* b, size_t n, const char* nm) {
            auto x = down(a, n), y = down(b, n);
            int d = 0;
            for (size_t i = 0; i < n; ++i) d += memcmp(&x[i], &y[i], 4) != 0;
            if (d) printf("  T=%d %s: %d of %zu differ (e.g. %g vs %g)\n", T, nm, d, n, x[0], y[0]);
            bad += d;
        };
        cmp(res[0], res[1], (size_t)T * KD, "res");
        cmp(xn[0], xn[1], (size_t)T * KD, "xn");
        cmp(mixed[0], mixed[1], (size_t)T * NE, "mixed");
        cmp(inj[0], inj[1], (size_t)T * 4, "inject");
        printf("T=%d: %s\n", T, bad ? "MISMATCH" : "bit-identical");
        allok &= bad == 0;
    }
    // timing
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (int T : {1, 2, 3, 4, 5, 6, 8, 12, 16}) {
        float ms[2];
        for (int v = 0; v < 2; ++v) {
            for (int i = 0; i < 200; ++i) v ? fused(T, i % NM, 1) : ref(T, i % NM, 0);
            cudaEventRecord(e0, st);
            for (int i = 0; i < iters; ++i) v ? fused(T, i % NM, 1) : ref(T, i % NM, 0);
            cudaEventRecord(e1, st);
            CK(cudaEventSynchronize(e1));
            cudaEventElapsedTime(&ms[v], e0, e1);
        }
        printf("T=%d: three kernels %.2f us, k_hc_tail %.2f us per chain (%.2fx)\n", T, 1e3 * ms[0] / iters,
               1e3 * ms[1] / iters, ms[0] / ms[1]);
    }
    // what an L2 prefetch of the weights during an earlier latency-bound kernel would give (filler: a ~10 us spin)
    for (int T : {1, 4}) {
        float ms[3];
        for (int v = 0; v < 3; ++v) {
            auto one = [&](int i) {
                const int m = i % NM;
                if (v >= 1) k_pref<<<56, 640, 0, st>>>((const char*)(ddi + m * MDI), MDI / 32);
                if (v >= 2) k_pref<<<56, 640, 0, st>>>((const char*)(dup + m * MUP), MUP / 32);
                k_spin<<<1, 32, 0, st>>>(13000);
                fused(T, m, 1);
            };
            for (int i = 0; i < 200; ++i) one(i);
            cudaEventRecord(e0, st);
            for (int i = 0; i < iters; ++i) one(i);
            cudaEventRecord(e1, st);
            CK(cudaEventSynchronize(e1));
            cudaEventElapsedTime(&ms[v], e0, e1);
        }
        printf("T=%d: spin+tail %.2f us, prefetch di+spin+tail %.2f, prefetch di+up+spin+tail %.2f\n", T,
               1e3 * ms[0] / iters, 1e3 * ms[1] / iters, 1e3 * ms[2] / iters);
    }
    {
        unsigned long long h[64 * 8];
        for (int T : {1, 4}) {
            for (int i = 0; i < 50; ++i) fused(T, i % NM, 1);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpyFromSymbol(h, hct::g_ts, sizeof(h)));
            unsigned long long t0 = ~0ull;
            for (int b = 0; b < nsm; ++b) t0 = std::min(t0, h[b * 8]);
            double mx[7] = {0}, mn[7];
            for (int k = 0; k < 7; ++k) mn[k] = 1e30;
            for (int b = 0; b < nsm; ++b)
                for (int k = 0; k < 7; ++k) {
                    const double v = (double)(h[b * 8 + k] - t0) * 1e-3;
                    mx[k] = std::max(mx[k], v);
                    mn[k] = std::min(mn[k], v);
                }
            printf("T=%d stamps (us, min..max over blocks): start %.2f..%.2f | A %.2f..%.2f | bar1 %.2f..%.2f | B %.2f..%.2f"
                   " | bar2 %.2f..%.2f | lo %.2f..%.2f\n",
                   T, mn[0], mx[0], mn[1], mx[1], mn[2], mx[2], mn[3], mx[3], mn[4], mx[4], mn[5], mx[5], mn[6], mx[6]);
        }
    }
    CK(cudaGetLastError());
    printf("%s\n", allok ? "ALL OK" : "SOME MISMATCH");
    return 0;
}
