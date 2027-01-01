// Project Neo: the hc chain of k_hc_tail (hctail.cuh) with its two matrices halved between two cards (duo.h), for windows whose block
// output comes as this card's half in `out` and the other's by mail:
//   A  res += out + the other card's half, xn = norm(res), all four streams on both cards
//   B  down_inject: the sums over this card's two streams of xn; they cross, v = both halves (an fp32 regrouping of k_hc_tail's)
//   C  gate and mix for this card's 1,024 columns of every token; they cross too
// What crosses goes through mailboxes (value | round << 32). In the receiving card's memory (RD: the rows, BD: what the mixer itself
// exchanges) every block that needs a value waits for it there itself; but a card writes slowly into the other's memory. In system
// memory looking takes a trip over the bus, so one block collects each value and the others read it behind a barrier.
#pragma once
#include "hctail.cuh"

namespace neo {
namespace hct {
__device__ __forceinline__ float mail_get(const unsigned long long* p, unsigned tag, unsigned* err, unsigned long long w) {
    for (unsigned n = 0; (unsigned)(w >> 32) != tag; ++n) {
        if (n > 40000000u || (!(~n & 0xffff) && *(volatile unsigned*)err)) {  // about a minute: the other card's program is gone; at once after one such wait
            *err = tag;
            break;
        }
        w = ld_vol(p);
    }
    return __uint_as_float((unsigned)w);
}
__device__ __forceinline__ unsigned long long mail_word(float v, unsigned tag) { return __float_as_uint(v) | (unsigned long long)tag << 32; }

constexpr int HC2 = E / 2, NRM = 260;  // columns a card mixes; rows of down_inject at most
// W: a decoded weight serves all tokens (2 to 4 of them); the same sums, the same bits
template <int NT, bool RD, bool BD, bool W>
__global__ void __launch_bounds__(NTHR, 1)
    k_hc_tail2(const uint8_t* __restrict__ Wdi, size_t rbdi, const uint8_t* __restrict__ Wup, size_t rbup, float* res, float* out,
               const float* inject_in, const float* __restrict__ nw, float* xn, float* part, float* mixed, float* inject_out, int nr,
               float eps, unsigned long long* bar, const unsigned long long* mail, unsigned long long* mine,
               const unsigned long long* other, unsigned tag, unsigned* err, int rank) {
    __shared__ float sh[32];
    constexpr int XC = NT < 4 ? NT : 4, NXS = 2 * XC * 1024, NLS = NT * NLO;
    // [k][lane] float4s: neighbouring lanes read neighbouring addresses, so that no two are in one bank
    __shared__ __align__(16) float su[NXS > NLS ? NXS : NLS];
    __shared__ float ms[NT][NWARP];
    static_assert(!W || (NT >= 2 && NT <= 4), "2 to 4 tokens");
    float(*lo)[NLO] = reinterpret_cast<float(*)[NLO]>(su);
    float4(*xs)[XC][256] = reinterpret_cast<float4(*)[XC][256]>(su);  // [chunk pair][column][chunk, k, lane]
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5, gw = blockIdx.x * NWARP + wi, tid = threadIdx.x;
    const bool hasB = gw < nr * (P / 2), hasC = gw < HC2;
    const int pB = min(gw, nr * (P / 2) - 1) / nr, rB = min(gw, nr * (P / 2) - 1) % nr;  // chunk pair of this card's half; row
    const int i0 = rank * HC2 + min(gw, HC2 - 1), hf = lane >> 4;
    Q8Lw wb[2], wc[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) q8l_load(Wdi + (size_t)rB * rbdi, (rank * (P / 2) + pB) * 2 + k, lane, wb[k], hasB);
    auto loadC = [&]() {
#pragma unroll
        for (int k = 0; k < 2; ++k) q8l_load256(Wup + (size_t)((hf + 2 * k) * E + i0) * rbup, lane, wc[k], hasC);
    };
    constexpr bool CEARLY = NT <= 2;
    if (CEARLY) loadC();

    if (!RD) {
        for (int ts = blockIdx.x; ts < NT * 4; ts += gridDim.x)
            if (tid < 512) {
                const int i = ts * 512 + tid;
                out[i] = __ldcg(out + i) + mail_get(mail + i, tag, err, 0ull);
            }
        gbar(bar);
    }

    // ---- A
    for (int ts = blockIdx.x; ts < NT * 4; ts += gridDim.x) {
        const int t = ts / 4, s = ts % 4;
        float* x = res + (size_t)ts * E;
        const float* o = out + (size_t)t * E;
        const float w = sigm_(inject_in[t * 4 + s]) * 2.0f;
        const unsigned long long* m = mail + (size_t)t * E;
        unsigned long long got[4];
        float v[4], y[4], ss = 0.f;
        if (tid < 512) {
#pragma unroll
            for (int k = 0; k < 4; ++k) got[k] = RD ? ld_vol(m + tid + 512 * k) : 0ull, y[k] = __ldcg(o + tid + 512 * k), v[k] = __ldcg(x + tid + 512 * k);
#pragma unroll
            for (int k = 0; k < 4; ++k) v[k] = v[k] + (RD ? y[k] + mail_get(m + tid + 512 * k, tag, err, got[k]) : y[k]) * w;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                x[tid + 512 * k] = v[k];
                ss += v[k] * v[k];
            }
        }
        ss = bsum512(ss, sh);
        const float scale = rsqrtf(ss / E + eps);
        if (tid < 512)
#pragma unroll
            for (int k = 0; k < 4; ++k) xn[(size_t)ts * E + tid + 512 * k] = (v[k] * scale) * nw[(size_t)s * E + tid + 512 * k];
        __syncthreads();
    }
    gbar(bar);

    // ---- B: a block's warps need at most two chunk pairs
    const int pb0 = (blockIdx.x * NWARP) / nr;
#pragma unroll
    for (int t0 = 0; t0 < NT; t0 += 4) {
        constexpr int NC = NT < 4 ? NT : 4;
        const int nt = NT - t0 < NC ? NT - t0 : NC;
        for (int idx = tid; idx < 2 * nt * 256; idx += NTHR) {
            const int slot = idx / (nt * 256), rem = idx % (nt * 256), c = rem / 256, q = rem % 256, pp = pb0 + slot;
            if (pp < P / 2) xs[slot][c][(q & 128) + (q & 3) * 32 + ((q & 127) >> 2)] = __ldcg((const float4*)(xn + (size_t)(t0 + c) * KDI + 1024 * (rank * (P / 2) + pp)) + q);
        }
        __syncthreads();
        if (hasB && W) {
            constexpr int NP = sw_np1<NC>();
            float acc[NP];
#pragma unroll
            for (int c = 0; c < NP; ++c) acc[c] = 0.f;
#pragma unroll
            for (int k = 0; k < 2; ++k) sw_dot<NC, NP>(wb[k], xs[pB - pb0], 128 * k + lane, 32, acc);
            const float v = sw_sum<NP>(acc, lane);
            const int c = lane / (32 / NP);
            if (lane % (32 / NP) == 0 && c < NC) part[((size_t)pB * NT + c) * nr + rB] = v;
        }
        if (hasB && !W) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (c < nt) {
                    const float4* xr = &xs[pB - pb0][c][0];
                    float acc = 0.f;
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        float xv[16];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float4 v = xr[128 * k + 32 * i + lane];
                            xv[4 * i] = v.x, xv[4 * i + 1] = v.y, xv[4 * i + 2] = v.z, xv[4 * i + 3] = v.w;
                        }
                        acc += q8l_dot(wb[k], xv);
                    }
                    const float v = wsum_(acc);
                    if (lane == 0) part[((size_t)pB * NT + t0 + c) * nr + rB] = v;
                }
            }
        }
        __syncthreads();
    }
    if (!CEARLY) loadC();
    constexpr int NQ = (4 * NT + 31) / 32;  // xn of this warp's column: value 4 t + s in lane (4 t + s) % 32
    float xq[NQ];
#pragma unroll
    for (int j = 0; j < NQ; ++j) {
        const int v = min(32 * j + lane, 4 * NT - 1);
        xq[j] = ldf_if(xn + (size_t)v * E + i0, hasC);
    }
    gbar(bar);
    // this card's half of the sums goes to the other; the halves are added by every block for itself (BD) or once, into li
    float* const li = part + (size_t)(P / 2) * NT * nr;
    auto half = [&](int i) {
        float h = 0.f;
#pragma unroll
        for (int p = 0; p < P / 2; ++p) h += __ldcg(part + (size_t)p * NT * nr + i);
        return h;
    };
    for (int i = blockIdx.x * NTHR + tid; i < NT * nr; i += gridDim.x * NTHR) {
        const float h = half(i);
        mine[i] = mail_word(h, tag);
        if (!BD) li[i] = h + mail_get(other + i, tag, err, 0ull);
    }
    if (!BD) gbar(bar);
    auto whole = [&](int i) { return BD ? half(i) + mail_get(other + i, tag, err, 0ull) : __ldcg(li + i); };

    // ---- C
    for (int q = tid; q < NT * NLO; q += NTHR) {
        const int i = (q / NLO) * nr + q % NLO;
        lo[q / NLO][((q >> 2) & 3) * 64 + ((q % NLO) >> 4) * 4 + (q & 3)] = silu_(whole(i) * 0.25f);
    }
    if (nr > NLO && blockIdx.x == 0 && tid < NT * 4) {
        const int i = (tid / 4) * nr + NLO + tid % 4;
        inject_out[tid] = whole(i) * 0.25f;
    }
    __syncthreads();
    if (hasC && W) {
        constexpr int NP = sw_np1<NT>();
        const float4(&lf)[NT][64] = *reinterpret_cast<const float4(*)[NT][64]>(su);
        const int l16 = lane & 15, t = l16 / (16 / NP);  // the token whose sums this lane gets
        float g[2];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            float a[NP];
#pragma unroll
            for (int c = 0; c < NP; ++c) a[c] = 0.f;
            sw_dot<NT, NP>(wc[k], lf, l16, 16, a);
            g[k] = sw_sum<NP, 8>(a, lane);
        }
        const float o0 = __shfl_xor_sync(0xffffffffu, g[0], 16), o1 = __shfl_xor_sync(0xffffffffu, g[1], 16);
        float x4[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) x4[s] = __shfl_sync(0xffffffffu, xq[0], (4 * t + s) % 32);
        if (lane < 16 && l16 % (16 / NP) == 0 && t < NT) {
            const float gs[4] = {g[0], o0, g[1], o1};
            float acc = x4[0] * sigm_(gs[0]);
#pragma unroll
            for (int s = 1; s < 4; ++s) acc += x4[s] * sigm_(gs[s]);
            ms[t][wi] = acc * 0.25f;
        }
    }
    if (hasC && !W) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float xv[16];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float4 v = *(const float4*)(&lo[t][64 * k + 4 * (lane & 15)]);
                xv[4 * k] = v.x, xv[4 * k + 1] = v.y, xv[4 * k + 2] = v.z, xv[4 * k + 3] = v.w;
            }
            float g0 = q8l_dot(wc[0], xv), g1 = q8l_dot(wc[1], xv);
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                g0 += __shfl_xor_sync(0xffffffffu, g0, o);
                g1 += __shfl_xor_sync(0xffffffffu, g1, o);
            }
            const float o0 = __shfl_xor_sync(0xffffffffu, g0, 16), o1 = __shfl_xor_sync(0xffffffffu, g1, 16);
            float x4[4];
#pragma unroll
            for (int s = 0; s < 4; ++s) x4[s] = __shfl_sync(0xffffffffu, xq[t / 8], (4 * t + s) % 32);
            if (lane == 0) {
                const float gs[4] = {g0, o0, g1, o1};
                float acc = x4[0] * sigm_(gs[0]);
#pragma unroll
                for (int s = 1; s < 4; ++s) acc += x4[s] * sigm_(gs[s]);
                ms[t][wi] = acc * 0.25f;
            }
        }
    }
    __syncthreads();
    const unsigned long long *const ob = other + 16 * NRM;
    unsigned long long* const mb = mine + 16 * NRM;
    if (tid < NT * NWARP) {
        const int t = tid / NWARP, c = blockIdx.x * NWARP + tid % NWARP;
        if (c < HC2) {
            const float m = ms[t][tid % NWARP];
            const int i = t * HC2 + c;
            mb[i] = mail_word(m, tag);
            mixed[(size_t)t * E + rank * HC2 + c] = m;
            mixed[(size_t)t * E + (1 - rank) * HC2 + c] = mail_get(ob + i, tag, err, 0ull);
        }
    }
}

// k_hc_tail2 for wide windows (n <= 16 tokens): a decoded weight serves all tokens, products in fp16 pairs (q8l.cuh), sums spread over
// the lanes. One chunk pair of down_inject a block. (Plain values with a flag per 16 are half the bytes, but took longer: the flushes
// before the flags and looking for them.) NT: 4, 8 or 16 columns are computed, for up to so many tokens; a token's result is the same
template <int NT>
__global__ void __launch_bounds__(NTHR, 1)
    k_hc_tail3(const uint8_t* __restrict__ Wdi, size_t rbdi, const uint8_t* __restrict__ Wup, size_t rbup, float* res, float* out,
               const float* inject_in, const float* __restrict__ nw, float* xn, float* part, float* mixed, float* inject_out, int nr, int n,
               float eps, unsigned long long* bar, const unsigned long long* mail, unsigned long long* mine,
               const unsigned long long* other, unsigned tag, unsigned* err, int rank) {
    __shared__ uint4 xs[NT][128];  // 8 values each, [token][chunk][half k][lane] (neighbouring lanes, neighbouring banks): B: the chunk pair, C: lo
    __shared__ float xi[NT][4], ms[NT][NWARP], sh[32];
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5, gw = blockIdx.x * NWARP + wi, tid = threadIdx.x;
    const int per = gridDim.x / (P / 2), pB = blockIdx.x / per, rows = (nr + per - 1) / per, rB = (blockIdx.x % per) * rows + wi;
    const bool hasB = pB < P / 2 && wi < rows && rB < nr, hasC = gw < HC2;
    const int i0 = rank * HC2 + min(gw, HC2 - 1), hf = lane >> 4;
    Q8Lw wb[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) q8l_load(Wdi + (size_t)min(rB, nr - 1) * rbdi, (rank * (P / 2) + min(pB, P / 2 - 1)) * 2 + k, lane, wb[k], hasB);

    // ---- 0: the other card's rows
    for (int ts = blockIdx.x; ts < n * 4; ts += gridDim.x) {
        const int i = ts * 512 + tid;
        if (tid < 512) out[i] = __ldcg(out + i) + mail_get(mail + i, tag, err, 0ull);
    }
    gbar(bar);

    // ---- A
    for (int ts = blockIdx.x; ts < n * 4; ts += gridDim.x) {
        const int t = ts / 4, s = ts % 4;
        float* x = res + (size_t)ts * E;
        const float* o = out + (size_t)t * E;
        const float w = sigm_(inject_in[t * 4 + s]) * 2.0f;
        float v[4], ss = 0.f;
        if (tid < 512) {
#pragma unroll
            for (int k = 0; k < 4; ++k) v[k] = __ldcg(x + tid + 512 * k) + __ldcg(o + tid + 512 * k) * w;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                x[tid + 512 * k] = v[k];
                ss += v[k] * v[k];
            }
        }
        ss = bsum512(ss, sh);
        const float scale = rsqrtf(ss / E + eps);
        if (tid < 512)
#pragma unroll
            for (int k = 0; k < 4; ++k) xn[(size_t)ts * E + tid + 512 * k] = (v[k] * scale) * nw[(size_t)s * E + tid + 512 * k];
        __syncthreads();
    }
    gbar(bar);

    // ---- B
    auto xh = [&](const float* p, float& back) { return q8l_xh(__ldcg((const float4*)(p + 8 * lane)), __ldcg((const float4*)(p + 8 * lane) + 1), back); };
    if (pB < P / 2)
        for (int u = wi; u < n * 4; u += NWARP) {
            float back;
            xs[u / 4][64 * (u % 4 / 2) + ((lane & 1) << 5) + 16 * (u % 2) + (lane >> 1)] = xh(xn + (size_t)(u / 4) * KDI + 1024 * (rank * (P / 2) + pB) + 256 * (u % 4), back);
            if (lane == 0) xi[u / 4][u % 4] = back;
        }
    __syncthreads();
    if (hasB) {
        half2 f[2][8];
        float acc[NT];
#pragma unroll
        for (int k = 0; k < 2; ++k) q8l_h2(wb[k].q, f[k]);
        const float d0 = __half2float(__ushort_as_half((unsigned short)wb[0].d)), d1 = __half2float(__ushort_as_half((unsigned short)wb[1].d));
#pragma unroll
        for (int c = 0; c < NT; ++c)
            acc[c] = q8l_dot_h(f[0], xs[c][lane], xs[c][32 + lane]) * (d0 * xi[c][hf]) +
                     q8l_dot_h(f[1], xs[c][64 + lane], xs[c][96 + lane]) * (d1 * xi[c][2 + hf]);
        rs_stage<NT / 2, 16>(acc, lane);
        float v = acc[0];
#pragma unroll
        for (int o = 16 / NT; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        const int c = lane / (32 / NT);
        if (lane % (32 / NT) == 0 && c < n) part[((size_t)pB * n + c) * nr + rB] = v;
    }
    Q8Lw wc[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) q8l_load256(Wup + (size_t)((hf + 2 * k) * E + i0) * rbup, lane, wc[k], hasC);
    // this column's xn, streams hf and hf + 2, of the token whose gates this lane gets
    const int l16 = lane & 15, tq = l16 / (16 / NT);
    float xq[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) xq[k] = ldf_if(xn + ((size_t)min(tq, n - 1) * 4 + hf + 2 * k) * E + i0, hasC);
    gbar(bar);
    float* const li = part + (size_t)(P / 2) * n * nr;
    for (int i = blockIdx.x * NTHR + tid; i < n * nr; i += gridDim.x * NTHR) {
        float h = 0.f;
#pragma unroll
        for (int p = 0; p < P / 2; ++p) h += __ldcg(part + (size_t)p * n * nr + i);
        mine[i] = mail_word(h, tag);
        li[i] = h + mail_get(other + i, tag, err, 0ull);
    }
    gbar(bar);

    // ---- C
    if (wi < n) {  // lo of token wi
        float v[8], back;
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = silu_(__ldcg(li + (size_t)wi * nr + 8 * lane + k) * 0.25f);
        xs[wi][((lane & 1) << 4) + (lane >> 1)] = q8l_xh(make_float4(v[0], v[1], v[2], v[3]), make_float4(v[4], v[5], v[6], v[7]), back);
        if (lane == 0) xi[wi][0] = back;
    }
    if (nr > NLO && blockIdx.x == 0 && tid < n * 4) inject_out[tid] = __ldcg(li + (size_t)(tid / 4) * nr + NLO + tid % 4) * 0.25f;
    __syncthreads();
    if (hasC) {
        half2 f[2][8];
        float w[2 * NT];  // [token][stream hf, hf + 2]
        const float d[2] = {__half2float(__ushort_as_half((unsigned short)wc[0].d)), __half2float(__ushort_as_half((unsigned short)wc[1].d))};
#pragma unroll
        for (int k = 0; k < 2; ++k) q8l_h2(wc[k].q, f[k]);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const uint4 a = xs[t][l16], b = xs[t][16 + l16];
            const float s = xi[t][0];
#pragma unroll
            for (int k = 0; k < 2; ++k) w[2 * t + k] = q8l_dot_h(f[k], a, b) * (d[k] * s);
        }
        // over the 16 lanes of a half: 16 tokens: lane tq keeps token tq's two gates; fewer: 8 / NT lanes keep one, the next ones the other
        rs_stage<NT, 8>(w, lane);
        if constexpr (NT < 16) {
            constexpr int O = 8 / NT;
#pragma unroll
            for (int o = O / 2; o > 0; o >>= 1) w[0] += __shfl_xor_sync(0xffffffffu, w[0], o);
            w[1] = __shfl_xor_sync(0xffffffffu, w[0], O);
        }
        float m = xq[0] * sigm_(w[0]) + xq[1] * sigm_(w[1]);
        m += __shfl_xor_sync(0xffffffffu, m, 16);
        if (lane < 16 && l16 % (16 / NT) == 0 && tq < n) ms[tq][wi] = m * 0.25f;
    }
    __syncthreads();
    const int t = tid / NWARP, c = blockIdx.x * NWARP + tid % NWARP;
    if (tid < n * NWARP && c < HC2) {
        const float m = ms[t][tid % NWARP];
        const int i = 16 * NRM + t * HC2 + c;
        mine[i] = mail_word(m, tag);
        mixed[(size_t)t * E + rank * HC2 + c] = m;
        mixed[(size_t)t * E + (1 - rank) * HC2 + c] = mail_get(other + i, tag, err, 0ull);
    }
}
}  // namespace hct
constexpr size_t HC_BOX = 16 * (hct::NRM + hct::HC2);  // words of a mailbox
}  // namespace neo
