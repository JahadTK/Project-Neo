// Project Neo: the decode hc chain in one persistent launch (round 7, NEO_HC_TAIL).
//
// Replaces k_hc_post_norm (or k_hc_norm) + the down_inject matvec (k_q8l_mv1<2,2>, split-K P = 8) + k_q8l_hc_up_mix
// for windows of T <= 8 tokens: one block per SM, three phases separated by grid barriers:
//   A  blocks 0..4T-1: res[t][s] += out[t] * 2 sigmoid(inject[t][s]) (mode 2), xn = rms_norm(res) * w (modes 1, 2)
//   B  warp u < 130 * 8: rows 2g, 2g+1 of down_inject, 512-value chunks 2p, 2p+1, all T columns -> part[p][t][row]
//   C  warp u < 1024: lo = silu(sum_p part / 4), inject = sum_p part[256 + s] / 4, gate = up . lo, mixed = mean_s xn
//      * sigmoid(gate) for output columns 2u, 2u+1 of every token
// Every warp issues its weight loads for B and C before phase A, so the 4.5 MB of weights stream in while the
// residual update and the norm run. Arithmetic per output is the same expression sequence as the three kernels at
// T = 1 (bit-identical); for T > 1 the down_inject sums follow the T = 1 grouping per column (the separate path used
// the generic multi-column matvec): an fp32 regrouping.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>

#include "q8l.cuh"
#include "util.h"

namespace neo {
namespace hct {
__device__ __forceinline__ uint32_t __reduce_xor_sync_fallback(uint32_t a) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a ^= __shfl_xor_sync(0xffffffffu, a, o);
    return a;
}
#ifdef HCT_TS
__device__ unsigned long long g_ts[64 * 8];
__device__ __forceinline__ void ts_(int k) {
    if (threadIdx.x == 0) {
        unsigned long long t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        g_ts[blockIdx.x * 8 + k] = t;
    }
}
#define TS(k) ts_(k)
#else
#define TS(k)
#endif

constexpr int E = 2048, NLO = 256, KDI = 4 * E, P = 8, NWARP = 20, NTHR = NWARP * 32;

__device__ __forceinline__ float sigm_(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu_(float x) { return x / (1.0f + expf(-x)); }
// The same without a jump (Q): 1.f / d has a way for rare numbers that is called, and in front of a call a warp waits for all it has asked for. The card's reciprocal, one step of Newton's, and for
// the quotient its remainder: the division's own quick way, so the same bits as without Q (a step's size must not show in a token, conversations share steps). e^80: both ways, no larger d. Q is for
// steps of 1 and 2 tokens: in wider ones the compiler then keeps more at hand than there are registers
__device__ __forceinline__ float rcq_(float d) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    return fmaf(r, fmaf(-d, r, 1.0f), r);
}
template <bool Q>
__device__ __forceinline__ float sigq_(float x) {
    const float d = 1.0f + expf(fminf(-x, 80.f));
    return Q ? rcq_(d) : 1.0f / d;
}
template <bool Q>
__device__ __forceinline__ float silq_(float x) {
    const float d = 1.0f + expf(fminf(-x, 80.f));
    if (!Q) return x / d;
    const float r = rcq_(d), a = __fmul_rn(x, r);
    return fmaf(r, fmaf(-d, a, x), a);
}
__device__ __forceinline__ float wsum_(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ unsigned long long ld_vol(const unsigned long long* p) {
    unsigned long long v;
    asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(p));
    return v;
}
// grid barrier: all blocks resident (grid <= SM count, one block per SM); arrival is a 32-bit atomicInc wrapping at
// gridDim.x-1 (so it resets itself and works across calls with different grid sizes), release is a separate 64-bit
// generation word 64 bytes away so waiting polls do not contend with arrivals' atomics.
__device__ __forceinline__ void gbar(unsigned long long* ctr) {
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned long long gen = ld_vol(ctr + 8);
        __threadfence();
        const unsigned nb = gridDim.x;
        const unsigned old = atomicInc((unsigned*)ctr, nb - 1u);
        if (old == nb - 1u) {
            __threadfence();
            asm volatile("st.volatile.global.u64 [%0], %1;" ::"l"(ctr + 8), "l"(gen + 1));
            __threadfence();
        } else {
            unsigned int backoff = 32;
            while (ld_vol(ctr + 8) == gen) {
                unsigned long long t0, t1;
                asm volatile("mov.u64 %0, %%clock64;" : "=l"(t0));
                do {
                    asm volatile("mov.u64 %0, %%clock64;" : "=l"(t1));
                } while (t1 - t0 < backoff);
                if (backoff < 256) backoff <<= 1;
            }
            __threadfence();
        }
    }
    __syncthreads();
}
// the 512-thread block_sum of ops.cu, with warps 16+ of this block contributing nothing (same additions)
__device__ __forceinline__ float bsum512(float v, float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = wsum_(v);
    __syncthreads();
    if (lane == 0 && w < 16) sh[w] = v;
    __syncthreads();
    v = lane < 16 ? sh[lane] : 0.f;
    return wsum_(v);
}
__device__ __forceinline__ void x16l1(const float* p, float (&xv)[16]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 v = __ldg((const float4*)p + i);  // L1: xn is final after barrier 1 (fence invalidates L1)
        xv[4 * i] = v.x;
        xv[4 * i + 1] = v.y;
        xv[4 * i + 2] = v.z;
        xv[4 * i + 3] = v.w;
    }
}

// mode 0: xn already holds the norm; 1: xn = norm(res); 2: post then norm. nr = 260 (inject rows) or 256.
// RX (two cards, mode 2): out holds this card's half; the first blocks add the other's, which comes by mail while the weights load
// W: the activations staged so that neighbouring lanes read neighbouring addresses, and each weight decoded once for up to 4 (B) or all (C)
// tokens; the same bits
// From 8 tokens on there are several groups, and the weights have to last over the loop: with the card's byte converter (sw_dot's CVT) the registers did not do, 352 bytes a thread
// lay in memory, and the launch took half as long again
#ifndef HCT_CVT_TO
#define HCT_CVT_TO 8
#endif
template <int N> struct HcN {
    static constexpr int value = N;
};
template <int NT, bool RX, bool W>
__global__ void __launch_bounds__(NTHR, 1)
    k_hc_tail(const uint8_t* __restrict__ Wdi, size_t rbdi, const uint8_t* __restrict__ Wup, size_t rbup,
              float* __restrict__ res, const float* __restrict__ out, const float* __restrict__ inject_in,
              const float* __restrict__ nw, float* __restrict__ xn, float* __restrict__ part,
              float* __restrict__ mixed, float* __restrict__ inject_out, int mode, int nr, float eps,
              unsigned long long* __restrict__ bar, const unsigned long long* mail, unsigned tag, unsigned* err) {
    __shared__ float sh[32];
    // xs (phase B) and lo (phase C) are never live together (barrier 2 between them): one buffer, so that 16 tokens fit
    constexpr int XC = NT < 4 ? NT : 4, NXS = 2 * XC * 1024, NLS = NT * NLO;
    __shared__ __align__(16) float su[NXS > NLS ? NXS : NLS];
    float(*lo)[NLO] = reinterpret_cast<float(*)[NLO]>(su);
    float(*xs)[XC][1024] = reinterpret_cast<float(*)[XC][1024]>(su);
    TS(0);
    __shared__ float xqs[W ? NWARP : 1][8 * NT];  // the epilogue's xn values of each warp
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int gw = blockIdx.x * NWARP + (threadIdx.x >> 5);
    const int ng = (nr + 1) / 2;
    const bool hasB = gw < ng * P;
    const int gwb = min(gw, ng * P - 1);
    const int pB = gwb / ng, gB = gwb % ng;
    const bool hasC = gw < E / 2;
    const int i0 = min(gw, E / 2 - 1) * 2, hf = lane >> 4;
    // phase A's inputs first (blocks past 4T read block 0's rows, unused), so A does not wait for the weights
    const bool isA = mode && blockIdx.x < NT * 4;
    const int ts = isA ? blockIdx.x : 0, t_a = ts / 4, s_a = ts % 4;
    float* xa = res + (size_t)ts * E;
    const float* oa = out + (size_t)t_a * E;
    const float wi = mode == 2 ? sigm_(inject_in[t_a * 4 + s_a]) * 2.0f : 0.f;
    float v[4];
    if (threadIdx.x < 512) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = threadIdx.x + 512 * k;
            v[k] = mode == 2 && !RX ? xa[i] + oa[i] * wi : xa[i];
        }
    }
    const bool rx = RX && isA && threadIdx.x < 512;
    const int irx = rx ? t_a * E + 512 * s_a + threadIdx.x : 0;  // the value of out this thread completes
    float own = 0.f;
    unsigned long long got = 0;
    if (rx) own = __ldcg(out + irx), got = ld_vol(mail + irx);
    Q8Lw wb[2][2], wc[2][2];
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int r = 0; r < 2; ++r) q8l_load(Wdi + (size_t)min(gB * 2 + r, nr - 1) * rbdi, pB * 2 + k, lane, wb[k][r]);
    // the up weights are only loaded after phase B; start their lines into L2 now, while the down weights stream in
    if constexpr (!RX) {
        const size_t bytes = (size_t)4 * E * rbup, lines = (bytes + 127) / 128;
        const size_t stride = (size_t)gridDim.x * blockDim.x;
        for (size_t l = (size_t)blockIdx.x * blockDim.x + threadIdx.x; l < lines; l += stride)
            asm volatile("prefetch.global.L2 [%0];" ::"l"(Wup + l * 128));
    }
    auto loadC = [&]() {
        if (!hasC) return;
#pragma unroll
        for (int cc = 0; cc < 2; ++cc)
#pragma unroll
            for (int k = 0; k < 2; ++k)
                q8l_load256(Wup + (size_t)((hf + 2 * k) * E + min(i0 + cc, E - 1)) * rbup, lane, wc[cc][k]);
    };
#ifndef HCT_CMODE
#define HCT_CMODE 0
#endif
    // when the up weights are requested: T = 1 at the start; T > 1 (registers) after barrier 1 (CMODE 1) or phase B (0)
    constexpr bool CEARLY = NT == 1;
    if (CEARLY) loadC();

    if (RX) {
        if (rx) {
            for (unsigned n = 0; (unsigned)(got >> 32) != tag; ++n) {
                if (n > 40000000u || (!(~n & 0xffff) && *(volatile unsigned*)err)) {  // about a minute: the other card's program is gone; at once after one such wait
                    *err = tag;
                    break;
                }
                got = ld_vol(mail + irx);
            }
            const_cast<float*>(out)[irx] = own + __uint_as_float((unsigned)got);
        }
        gbar(bar);
        if (rx)
#pragma unroll
            for (int k = 0; k < 4; ++k) v[k] = v[k] + __ldcg(oa + threadIdx.x + 512 * k) * wi;
    }

    // ---- A
    if (isA) {
        float ss = 0.f;
        if (threadIdx.x < 512) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (mode == 2) xa[threadIdx.x + 512 * k] = v[k];
                ss += v[k] * v[k];
            }
        }
        ss = bsum512(ss, sh);
        const float scale = rsqrtf(ss / E + eps);
        const float* ws = nw + (size_t)s_a * E;
        float* o = xn + (size_t)ts * E;
        if (threadIdx.x < 512) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i = threadIdx.x + 512 * k;
                o[i] = (v[k] * scale) * ws[i];
            }
        }
    }
    // more token-streams than blocks (T > 14 on 56 SMs): the first blocks take a second one, the same expressions
    if (mode && NT * 4 > (int)gridDim.x && blockIdx.x + gridDim.x < NT * 4) {
        const int ts2 = blockIdx.x + gridDim.x, t2 = ts2 / 4, s2 = ts2 % 4;
        float* xb = res + (size_t)ts2 * E;
        const float* ob = out + (size_t)t2 * E;
        const float wj = mode == 2 ? sigm_(inject_in[t2 * 4 + s2]) * 2.0f : 0.f;
        float u[4];
        float ss = 0.f;
        if (threadIdx.x < 512) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i = threadIdx.x + 512 * k;
                u[k] = mode == 2 ? xb[i] + ob[i] * wj : xb[i];
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (mode == 2) xb[threadIdx.x + 512 * k] = u[k];
                ss += u[k] * u[k];
            }
        }
        ss = bsum512(ss, sh);
        const float scale = rsqrtf(ss / E + eps);
        const float* ws = nw + (size_t)s2 * E;
        float* o = xn + (size_t)ts2 * E;
        if (threadIdx.x < 512) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i = threadIdx.x + 512 * k;
                o[i] = (u[k] * scale) * ws[i];
            }
        }
    }
    TS(1);
    gbar(bar);
    TS(2);
    if (!CEARLY && HCT_CMODE == 1) loadC();

    // ---- B: the block's warps need one or two chunk pairs (pB = pb0 or pb0 + 1); stage only those slots
    const int pb0 = (blockIdx.x * NWARP) / ng;
    const int pb1 = min(P - 1, ((blockIdx.x + 1) * NWARP - 1) / ng);
    const int nslot = pb0 < P && pb1 >= pb0 ? pb1 - pb0 + 1 : 0;
    // W: the loops over groups of 4 tokens stay loops. Unrolled, this kernel's code (75 KB at 16 tokens) pushes that of the others out of the
    // instruction cache, and they start later
    if (W) {
        auto group = [&](int t0, auto cn) {
            constexpr int NC = decltype(cn)::value, NP = sw_np1<NC>();
#pragma unroll 1
            for (int idx = threadIdx.x; idx < nslot * NC * 256; idx += NTHR) {
                const int slot = idx / (NC * 256), rem = idx % (NC * 256), c = rem / 256, q = rem % 256, pp = pb0 + slot;
                if (pp < P) *(float4*)&xs[slot][c][4 * (q / 128 * 128 + 32 * (q % 4) + q % 128 / 4)] = __ldcg((const float4*)(xn + (size_t)(t0 + c) * KDI + 1024 * pp) + q);
            }
            __syncthreads();
            if (hasB) {
                const float4(&xf)[XC][256] = *reinterpret_cast<const float4(*)[XC][256]>(&xs[pB - pb0]);
                float acc[2][NP];
#pragma unroll
                for (int r = 0; r < 2; ++r) {
#pragma unroll
                    for (int c = 0; c < NP; ++c) acc[r][c] = 0.f;
#pragma unroll
                    for (int k = 0; k < 2; ++k) sw_dot<NC, NP, (NT < HCT_CVT_TO)>(wb[k][r], xf, 128 * k + lane, 32, acc[r]);
                    const float v = sw_sum<NP>(acc[r], lane);
                    const int row = gB * 2 + r, c = lane / (32 / NP);
                    if (lane % (32 / NP) == 0 && c < NC && row < nr) part[((size_t)pB * NT + t0 + c) * nr + row] = v;
                }
            }
            __syncthreads();
        };
#pragma unroll 1
        for (int t0 = 0; t0 < NT / 4 * 4; t0 += 4) group(t0, HcN<4>{});
        if constexpr (NT % 4) group(NT / 4 * 4, HcN<NT % 4>{});
    } else
#pragma unroll
    for (int t0 = 0; t0 < NT; t0 += 4) {
        constexpr int NC = NT < 4 ? NT : 4;
        const int nt = NT - t0 < NC ? NT - t0 : NC;
        for (int idx = threadIdx.x; idx < nslot * nt * 256; idx += NTHR) {
            const int slot = idx / (nt * 256), rem = idx % (nt * 256), c = rem / 256, q = rem % 256;
            const int pp = pb0 + slot;
            if (pp < P)
                *(float4*)&xs[slot][c][4 * q] = __ldcg((const float4*)(xn + (size_t)(t0 + c) * KDI + 1024 * pp) + q);
        }
        __syncthreads();
        if (hasB) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (c < nt) {
                    const float* xr = &xs[pB - pb0][c][0];
                    float acc[2] = {0.f, 0.f};
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        float xv[16];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float4 v = *(const float4*)(xr + 512 * k + 16 * lane + 4 * i);
                            xv[4 * i] = v.x;
                            xv[4 * i + 1] = v.y;
                            xv[4 * i + 2] = v.z;
                            xv[4 * i + 3] = v.w;
                        }
#pragma unroll
                        for (int r = 0; r < 2; ++r) acc[r] += q8l_dot(wb[k][r], xv);
                    }
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const float v = wsum_(acc[r]);
                        const int row = gB * 2 + r;
                        if (lane == 0 && row < nr) part[((size_t)pB * NT + t0 + c) * nr + row] = v;
                    }
                }
            }
        }
        __syncthreads();
    }
    if (!CEARLY && HCT_CMODE == 0) loadC();
    // the epilogue's xn values (final since barrier 1): value v = 8 t + 2 s + cc in lane v % 32, slot v / 32
    constexpr int NQ = (8 * NT + 31) / 32;
    float xq[NQ];
    if (hasC) {
#pragma unroll
        for (int j = 0; j < NQ; ++j) {
            const int v = 32 * j + lane, t = min(v / 8, NT - 1), sq = (v % 8) / 2, cq = v % 2;
            xq[j] = __ldcg(xn + (size_t)t * 4 * E + sq * E + i0 + cq);
        }
        if (W)
#pragma unroll
            for (int j = 0; j < NQ; ++j)
                if (32 * j + lane < 8 * NT) xqs[wid][32 * j + lane] = xq[j];
    }
    TS(3);
    gbar(bar);
    TS(4);

    // ---- C
    for (int idx = threadIdx.x; idx < NT * 64; idx += NTHR) {
        const int t = idx / 64, j4 = (idx % 64) * 4;
        float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
#pragma unroll
        for (int p = 0; p < P; ++p) {
            const float4 a = __ldcg((const float4*)(part + ((size_t)p * NT + t) * nr + j4));
            v0 += a.x, v1 += a.y, v2 += a.z, v3 += a.w;
        }
        const float4 ov = make_float4(silu_(v0 * 0.25f), silu_(v1 * 0.25f), silu_(v2 * 0.25f), silu_(v3 * 0.25f));
        *(float4*)&lo[t][W ? (j4 / 4 % 4 * 16 + j4 / 16) * 4 : j4] = ov;
    }
    if (nr > NLO && blockIdx.x == 0 && threadIdx.x < NT * 4) {
        const int t = threadIdx.x / 4, j = NLO + threadIdx.x % 4;
        float v = 0.f;
        for (int p = 0; p < P; ++p) v += __ldcg(part + ((size_t)p * NT + t) * nr + j);
        inject_out[threadIdx.x] = v * 0.25f;
    }
    __syncthreads();
    TS(5);
    if (!hasC) return;
    if (W) {  // four tokens at a time, all four rows of this warp at once: an activation is read once and nothing waits in registers
        const float4(&lf)[NT][64] = *reinterpret_cast<const float4(*)[NT][64]>(su);
        const int l16 = lane & 15;
        float d[4];
        uint32_t q[4][4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const Q8Lw& w = wc[r >> 1][r & 1];
            d[r] = __half2float(__ushort_as_half((unsigned short)w.d));
            q[r][0] = w.q.x ^ 0x80808080u, q[r][1] = w.q.y ^ 0x80808080u, q[r][2] = w.q.z ^ 0x80808080u, q[r][3] = w.q.w ^ 0x80808080u;
        }
        auto group = [&](int t0, auto cn) {
            constexpr int NC = decltype(cn)::value, NP = sw_np1<NC>();
            const int tl = l16 / (16 / NP);  // the token of the group whose sums this lane gets
            const bool head = lane < 16 && lane % (16 / NP) == 0;
            float a0[4][NC], a1[4][NC];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float f[4][4];
#pragma unroll
                for (int r = 0; r < 4; ++r)
#pragma unroll
                    for (int k = 0; k < 4; ++k) f[r][k] = __uint_as_float(__byte_perm(q[r][i], 0x4B000000u, 0x7440 + k)) - 8388736.0f;
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                        const float4 v = lf[t0 + c][16 * i + l16];
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            a0[r][c] = fmaf(f[r][2], v.z, fmaf(f[r][0], v.x, i ? a0[r][c] : 0.f));
                            a1[r][c] = fmaf(f[r][3], v.w, fmaf(f[r][1], v.y, i ? a1[r][c] : 0.f));
                        }
                    }
            }
            float g[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                float a[NP];
#pragma unroll
                for (int c = 0; c < NP; ++c) a[c] = c < NC ? 0.f + d[r] * (a0[r][c] + a1[r][c]) : 0.f;
                g[r] = sw_sum<NP, 8>(a, lane);
            }
#pragma unroll
            for (int cc = 0; cc < 2; ++cc) {
                const float o0 = __shfl_xor_sync(0xffffffffu, g[2 * cc], 16), o1 = __shfl_xor_sync(0xffffffffu, g[2 * cc + 1], 16);
                float xs4[4];
#pragma unroll
                for (int sq = 0; sq < 4; ++sq) xs4[sq] = xqs[wid][8 * min(t0 + tl, NT - 1) + 2 * sq + cc];
                if (head && tl < NC) {
                    const float gs[4] = {g[2 * cc], o0, g[2 * cc + 1], o1};
                    float acc = xs4[0] * sigm_(gs[0]);
#pragma unroll
                    for (int sq = 1; sq < 4; ++sq) acc += xs4[sq] * sigm_(gs[sq]);
                    mixed[(size_t)(t0 + tl) * E + i0 + cc] = acc * 0.25f;
                }
            }
        };
#pragma unroll 1
        for (int t0 = 0; t0 < NT / 4 * 4; t0 += 4) group(t0, HcN<4>{});
        if constexpr (NT % 4) group(NT / 4 * 4, HcN<NT % 4>{});
        return;
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float xv[16];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 v = *(const float4*)(&lo[t][16 * (lane & 15) + 4 * k]);
            xv[4 * k] = v.x;
            xv[4 * k + 1] = v.y;
            xv[4 * k + 2] = v.z;
            xv[4 * k + 3] = v.w;
        }
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
            float g0 = q8l_dot(wc[cc][0], xv), g1 = q8l_dot(wc[cc][1], xv);
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                g0 += __shfl_xor_sync(0xffffffffu, g0, o);
                g1 += __shfl_xor_sync(0xffffffffu, g1, o);
            }
            const float o0 = __shfl_xor_sync(0xffffffffu, g0, 16), o1 = __shfl_xor_sync(0xffffffffu, g1, 16);
            float xs4[4];
#pragma unroll
            for (int sq = 0; sq < 4; ++sq) xs4[sq] = __shfl_sync(0xffffffffu, xq[t / 4], (8 * t + 2 * sq + cc) % 32);
            const int i = i0 + cc;
            if (lane == 0) {
                const float gs[4] = {g0, o0, g1, o1};
                float acc = xs4[0] * sigm_(gs[0]);
                for (int sq = 1; sq < 4; ++sq) acc += xs4[sq] * sigm_(gs[sq]);
                mixed[(size_t)t * E + i] = acc * 0.25f;
            }
        }
    }
}

}  // namespace hct

// host launcher: grid <= SM count (56 on the P100), one resident block per SM. bar: 128 zeroed device bytes.
inline void hc_tail_launch(const uint8_t* Wdi, size_t rbdi, const uint8_t* Wup, size_t rbup, float* res,
                           const float* out, const float* inject_in, const float* nw, float* xn, float* part,
                           float* mixed, float* inject_out, int mode, int nr, float eps, unsigned long long* bar, int T,
                           int nsm, cudaStream_t st, const unsigned long long* mail = nullptr, unsigned tag = 0, unsigned* err = nullptr) {
    static const int won = env_int("NEO_HC_WIN", 2);  // from this many tokens on (0: never)
    const bool win = won && T >= won;
    // blocks 52-55 have no phase B or C work (1040 and 1024 warps need 52 blocks): do not launch them, they only add
    // duplicate up-weight loads and barrier arrivals. T >= 14 needs 56 phase A streams; the 16-token path uses all.
    const int nblk = (!mail && nsm >= 52) ? std::min(nsm, std::max(52, T * 4)) : nsm;
#define HCT(n)                                                                                                     \
    case n:                                                                                                        \
        (win ? hct::k_hc_tail<n, false, true> : hct::k_hc_tail<n, false, false>)<<<nblk, hct::NTHR, 0, st>>>(Wdi, rbdi, Wup, rbup, res, out, inject_in, nw, xn, part, mixed, \
                                                     inject_out, mode, nr, eps, bar, nullptr, 0, nullptr);        \
        break;
#define HCR(n)                                                                                                     \
    case n:                                                                                                        \
        (win ? hct::k_hc_tail<n, true, true> : hct::k_hc_tail<n, true, false>)<<<nblk, hct::NTHR, 0, st>>>(Wdi, rbdi, Wup, rbup, res, out, inject_in, nw, xn, part, mixed, \
                                                           inject_out, mode, nr, eps, bar, mail, tag, err);        \
        break;
    if (mail) {
        switch (T) { HCR(1) HCR(2) HCR(3) HCR(4) HCR(5) HCR(6) HCR(7) HCR(8) }
        return;
    }
#undef HCR
    switch (T) {
        HCT(1) HCT(2) HCT(3) HCT(4) HCT(5) HCT(6) HCT(7) HCT(8)
        HCT(9) HCT(10) HCT(11) HCT(12) HCT(13) HCT(14) HCT(15) HCT(16)
    }
#undef HCT
}

}  // namespace neo
