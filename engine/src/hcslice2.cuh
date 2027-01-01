// Project Neo: the mixer of short windows on two linked cards, each block with a slice of the columns. It stands in for k_hc_tail2 (hctail2.cuh), whose blocks
// meet five times and whose code (24 KB) has to be fetched while they wait. Here a value carries the launch's number and is used as soon as it is there, and
// loops stay loops. A block has 5 half units (16 columns) of this card's two streams and 5 of the other two:
//   1  the other card's half of a block's output is fetched once and added; the slice of the residual with it; its squares go out, a sum for each stream
//   2  every block makes the norms itself; the slice times norm and weights
//   3  first matrix, this card's two streams: the slice's part of every row goes out; a block adds up a few rows from all parts, exchanges the sums with
//      the other card and gives the values back in COPIES copies
//   4  second matrix: one of this card's 1,024 columns a warp; the halves of the mixed rows cross
// The residual is written in place at the end: a block that has the values of 3 knows that all blocks have given their parts, and with that have read.
#pragma once
#include "hctail2.cuh"

namespace neo {
namespace hct {
constexpr int S2B = 56, S2H = 5, S2C = 4, S2T = 5;  // blocks, half units a side, copies, most tokens
constexpr size_t S2_FULL = 0, S2_SQ = S2_FULL + S2T * E, S2_PART = S2_SQ + S2T * 4 * S2B, S2_LO = S2_PART + (size_t)S2B * S2T * NRM, S2_WORDS = S2_LO + S2C * S2T * NLO;
__device__ __forceinline__ ulonglong2 vol2(const unsigned long long* p) {
    ulonglong2 v;
    asm volatile("ld.volatile.global.v2.u64 {%0, %1}, [%2];" : "=l"(v.x), "=l"(v.y) : "l"(p));
    return v;
}
// for lanes that need nothing: words that say they are there, and no look at memory
__device__ __forceinline__ ulonglong2 vol2_if(const unsigned long long* p, unsigned tag, bool is) {
    ulonglong2 v;
    asm volatile("{ .reg .pred q; setp.ne.s32 q, %4, 0; mov.b64 %0, %3; mov.b64 %1, %3; @q ld.volatile.global.v2.u64 {%0, %1}, [%2]; }"
                 : "=&l"(v.x), "=&l"(v.y) : "l"(p), "l"((unsigned long long)tag << 32), "r"((int)is));
    return v;
}
__device__ __forceinline__ float wf(unsigned long long v) { return __uint_as_float((unsigned)v); }

template <int NT>
__global__ void __launch_bounds__(NTHR, 1)
    k_hc_slice2(const uint8_t* __restrict__ Wdi, size_t rbdi, const uint8_t* __restrict__ Wup, size_t rbup, float* res, const float* __restrict__ out, const float* inject_in,
                const float* __restrict__ nw, unsigned long long* wd, float* mixed, float* inject_out, int nr, float eps, const unsigned long long* mail,
                unsigned long long* mine, const unsigned long long* other, unsigned tag, unsigned* err, int rank) {
    constexpr int NX = NT <= 3 ? NT : 0, NS = sw_np1<NT>();
    static_assert(NT <= 4, "a warp's sums");
    __shared__ __align__(16) float4 xs[NT][4][S2H], lo[NT][64];
    __shared__ float hs[NT][2][S2H], sw[NT * 4][2], scs[NT * 4], ms[NT][NWARP], sm[NWARP];
    TS(0);
    unsigned long long *const full = wd + S2_FULL, *const sq = wd + S2_SQ, *const part = wd + S2_PART, *const lov = wd + S2_LO;
    const int b = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, l16 = lane & 15, hf = lane >> 4;
    const int h0 = b * 256 / S2B, nh = (b + 1) * 256 / S2B - h0;  // half units of a side: h >> 7 is the stream of the two
    // ---- the few values everything waits for
    const int f0 = b * (NT * E) / S2B, fi = f0 + tid;
    const bool fetch = fi < (b + 1) * (NT * E) / S2B;
    const int g = min(tid, 40 * NT - 1), gt = g / 40, sd = g % 40 / 20, gh = min(g % 20 / 4, nh - 1), h = h0 + gh, gs = (sd ^ rank) * 2 + (h >> 7), gi = (h & 127) * 4 + g % 4;
    const bool has = tid < 40 * NT && g % 20 / 4 < nh;
    const int col = b * NWARP + wid, ci = rank * HC2 + min(col, HC2 - 1), v4 = min(lane, 4 * NT - 1);  // v4: value 4 t + s of this warp's column
    float mine_out = 0.f;
    unsigned long long got = 0;
    if (fetch) mine_out = __ldcg(out + fi), got = ld_vol(mail + fi);
    const float4 vr = ldf4_if((const float4*)(res + (size_t)(gt * 4 + gs) * E) + gi, has), vn = ldf4_if((const float4*)(nw + (size_t)gs * E) + gi, has);
    const float qr = ldf_if(res + (size_t)v4 * E + ci, col < HC2), qn = ldf_if(nw + (size_t)(v4 & 3) * E + ci, col < HC2);
    const float wi = sigm_(ldf_if(inject_in + gt * 4 + gs, has)) * 2.0f, qw = sigm_(__ldcg(inject_in + v4)) * 2.0f;
    // ---- first matrix: 6 rows a warp x 5 half units, 3 rounds, the next one always on its way
    const int lh = lane % S2H, lr = lane / S2H, uh = rank * 256 + h0 + min(lh, nh - 1);
    auto down = [&](int k, uint4& q, uint32_t& d) {
        const int row = (wid + k * NWARP) * 6 + lr;
        const bool is = lr < 6 && row < nr && lh < nh;
        const uint8_t* p = Wdi + (size_t)row * rbdi + (size_t)(uh >> 4) * 272;
        q = q8l_ld128(p + (uh & 15) * 16, is), d = q8l_ld16(p + 256 + 2 * ((uh & 15) >> 1), is);
    };
    uint4 qnx;
    uint32_t dnx;
    down(0, qnx, dnx);
    // ---- 1
    if (fetch) full[fi] = mail_word(mine_out + mail_get(mail + fi, tag, err, got), tag);
    const unsigned long long *const fo = full + (size_t)gt * E + gi * 4, *const fq = full + (size_t)(v4 >> 2) * E + ci;
    ulonglong2 o0 = vol2_if(fo, tag, has), o1 = vol2_if(fo + 2, tag, has);
    const unsigned long long oq = col < HC2 ? ld_vol(fq) : (unsigned long long)tag << 32;
    const float4 v = make_float4(vr.x + mail_get(fo, tag, err, o0.x) * wi, vr.y + mail_get(fo + 1, tag, err, o0.y) * wi, vr.z + mail_get(fo + 2, tag, err, o1.x) * wi,
                                 vr.w + mail_get(fo + 3, tag, err, o1.y) * wi);
    const float qv = (qr + mail_get(fq, tag, err, oq) * qw) * qn;
    {
        float a = has ? fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w))) : 0.f;
#pragma unroll
        for (int o = 2; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (tid < 40 * NT && g % 4 == 0) hs[gt][sd][g % 20 / 4] = a;
    }
    __syncthreads();
    if (tid < 4 * NT) {
        const int t = tid >> 2, s = tid & 3, side = (s >> 1) ^ rank;
        float a = 0.f;
#pragma unroll
        for (int k = 0; k < S2H; ++k)
            if (k < nh && ((h0 + k) >> 7) == (s & 1)) a += hs[t][side][k];
        sq[(size_t)tid * S2B + b] = mail_word(a, tag);
    }
    TS(1);
    // the second matrix's rows of this warp's column: streams hf + 2 k
    uint4 qu[2];
    uint32_t du[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const uint8_t* p = Wup + (size_t)((hf + 2 * k) * E + ci) * rbup;
        qu[k] = q8l_ld128(p + 16 * l16, col < HC2), du[k] = q8l_ld16(p + 256 + 2 * (l16 >> 1), col < HC2);
    }
    // ---- 2: a warp adds up half of a norm's 56 sums
#pragma unroll 1
    for (int k = wid; k < NT * 8; k += NWARP) {
        const int c = (k & 1) * 32 + lane;
        const unsigned long long* p = sq + (size_t)(k >> 1) * S2B + min(c, S2B - 1);
        const float a = wsum_(c < S2B ? mail_get(p, tag, err, ld_vol(p)) : 0.f);
        if (lane == 0) sw[k >> 1][k & 1] = a;
    }
    __syncthreads();
    if (tid < 4 * NT) scs[tid] = rsqrtf((sw[tid][0] + sw[tid][1]) / E + eps);
    __syncthreads();
    if (tid < 40 * NT && !sd) {  // a block with 4 half units has zeros in the fifth: what lay there need not be a number, and 0 times that is not 0
        const float s = has ? scs[gt * 4 + gs] : 0.f;
        xs[gt][g & 3][g % 20 / 4] = has ? make_float4(v.x * vn.x * s, v.y * vn.y * s, v.z * vn.z * s, v.w * vn.w * s) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    const float xq = qv * scs[v4];
    __syncthreads();
    TS(2);
    // ---- 3
    float4 xr[NX ? NX : 1][4];
#pragma unroll
    for (int t = 0; t < NX; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) xr[t][i] = xs[t][i][lh];
#pragma unroll 1
    for (int k = 0; k < 3; ++k) {
        const int row = (wid + k * NWARP) * 6 + lr;
        const uint4 q = qnx;
        const float d = lr < 6 && lh < nh ? __half2float(__ushort_as_half((unsigned short)dnx)) : 0.f;
        if (k < 2) down(k + 1, qnx, dnx);
        float f[16];
        sw_q8(q, f);
        auto dot = [&](auto&& x) {
            float a = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 y = x(i);
                a = fmaf(f[4 * i + 3], y.w, fmaf(f[4 * i + 2], y.z, fmaf(f[4 * i + 1], y.y, fmaf(f[4 * i], y.x, a))));
            }
            return a * d;
        };
        auto give = [&](int t, float a) {
            const float a4 = __shfl_down_sync(0xffffffffu, a, 4);
            a += __shfl_down_sync(0xffffffffu, a, 1);
            a += __shfl_down_sync(0xffffffffu, a, 2) + a4;
            if (lh == 0 && lr < 6 && row < nr) part[((size_t)b * NT + t) * NRM + row] = mail_word(a, tag);
        };
        float ac[NX ? NX : 1];
#pragma unroll
        for (int t = 0; t < NX; ++t) ac[t] = dot([&](int i) { return xr[t][i]; });
#pragma unroll
        for (int t = 0; t < NX; ++t) give(t, ac[t]);
        if (!NX)
#pragma unroll 1
            for (int t = 0; t < NT; ++t) give(t, dot([&](int i) { return xs[t][i][lh]; }));
    }
    TS(3);
    {  // a warp a value: the 56 parts of it. One warp then sends all of the block's sums at once (single words take several times as long over the bus),
       // fetches the other card's, and the copies go out a warp each
        const int n0 = b * nr * NT / S2B, nn = (b + 1) * nr * NT / S2B - n0;
        static_assert((NRM * NT + S2B - 1) / S2B <= NWARP, "a value a warp");
        if (wid < nn) {
            const int i = n0 + wid, r = i % nr, t = i / nr;
            const unsigned long long *p = part + ((size_t)lane * NT + t) * NRM + r, *p2 = part + ((size_t)min(lane + 32, S2B - 1) * NT + t) * NRM + r;
            const unsigned long long w1 = ld_vol(p), w2 = ld_vol(p2);
            const float a = wsum_(mail_get(p, tag, err, w1) + (lane + 32 < S2B ? mail_get(p2, tag, err, w2) : 0.f));
            if (lane == 0) sm[wid] = a;
        }
        __syncthreads();
        if (lane < nn && wid < S2C) {
            const int i = n0 + lane, r = i % nr, t = i / nr;
            const float a = sm[lane];
            if (wid == 0) mine[i] = mail_word(a, tag);
            const float x = (a + mail_get(other + i, tag, err, 0ull)) * 0.25f;
            if (r < NLO) lov[((size_t)wid * NT + t) * NLO + r] = mail_word(silu_(x), tag);
            else if (wid == 0) inject_out[t * 4 + r - NLO] = x;
        }
    }
    TS(4);
    {
        const unsigned long long* const lp = lov + (size_t)(b % S2C) * NT * NLO;
#pragma unroll 1
        for (int i = tid; i < NT * NLO; i += NTHR) {
            const int j = i & 255;
            ((float*)lo[i >> 8])[(j / 4 % 4 * 16 + j / 16) * 4 + j % 4] = mail_get(lp + i, tag, err, ld_vol(lp + i));
        }
    }
    __syncthreads();
    TS(5);
    if (has) *((float4*)(res + (size_t)(gt * 4 + gs) * E) + gi) = v;
    // ---- 4
    if (col < HC2) {
        const int t = l16 / (16 / NS);
        float g2[2];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            Q8Lw w;
            w.q = qu[k], w.d = du[k];
            float a[NS];
#pragma unroll
            for (int c = 0; c < NS; ++c) a[c] = 0.f;
            sw_dot<NT, NS>(w, lo, l16, 16, a);
            g2[k] = sigm_(sw_sum<NS, 8>(a, lane));
        }
        float m = g2[0] * __shfl_sync(0xffffffffu, xq, (4 * t + hf) & 31) + g2[1] * __shfl_sync(0xffffffffu, xq, (4 * t + hf + 2) & 31);
        m += __shfl_xor_sync(0xffffffffu, m, 16);
        if (lane < 16 && l16 % (16 / NS) == 0 && t < NT) ms[t][wid] = m * 0.25f;
    }
    __syncthreads();
    if (tid < NT * NWARP) {
        const int t = tid / NWARP, c = b * NWARP + tid % NWARP, i = t * HC2 + c;
        if (c < HC2) {
            const float m = ms[t][tid % NWARP];
            mine[16 * NRM + i] = mail_word(m, tag);
            mixed[(size_t)t * E + rank * HC2 + c] = m;
            mixed[(size_t)t * E + (1 - rank) * HC2 + c] = mail_get(other + 16 * NRM + i, tag, err, 0ull);
        }
    }
    TS(6);
}
}  // namespace hct
}  // namespace neo
