// Project Neo: the mixer of short windows on two linked cards with ONE trip over the bus: each card has both matrices whole and makes the whole mixer itself; only the
// other card's half of the last block output comes by mail. One block an SM: 8 slices of 256 columns (the same ones in all four streams), 7 blocks a slice:
//   1  every block of a slice makes its residual itself: a warp a token and stream. Their squares go to the 8 blocks (one a slice) with the same m
//   2  first matrix: a block has 37 of its rows, the slice's columns. The products need no norm: it is a factor of a stream's sum and is applied at the end
//   3  the 8 parts of a sum come together in the same 8 blocks; the values go out in 7 copies, one for every 8 blocks
//   4  second matrix: a block has 37 of its slice's columns
// Values carry the launch's number. The compiler waits for every load on its way before a loop that waits, so warps that wait have not asked for weights yet, and those that
// have stand at the block's barrier. No idle lane loads anything (q8l.cuh).
#pragma once
#include "hcslice2.cuh"
#include "mailput.cuh"

namespace neo {
namespace hct {
constexpr int MX_T = 8, MX_B = 56, MX_S = 8, MX_M = 7;  // most tokens, blocks, slices, blocks a slice
constexpr size_t MX_SQ = 0, MX_PART = MX_SQ + (size_t)MX_M * MX_T * 4 * 2 * MX_S, MX_LO = MX_PART + (size_t)MX_S * MX_T * 260, MX_WORDS = MX_LO + (size_t)MX_M * MX_T * 260;
// The draft layer's input: its matrix (Q8L, 2,048 x 4,096) on [the token's embedding | a stream of the residual], for all four streams of 1 to 4 tokens. The first half is the same for
// a token's streams, so it is multiplied once. Two blocks share 73 rows, a half of the embedding's and of the residual's columns each; their sums stay apart (f0, f1) for k_mix.
// eh: k_mtp_prep4's rows, [token][stream][embedding 2,048 | residual 2,048]
template <int NT>
__global__ void __launch_bounds__(NTHR, 1) k_mtp_in(const uint8_t* __restrict__ W, size_t rb, const float* __restrict__ eh, float* __restrict__ f0, float* __restrict__ f1) {
    constexpr int NX = 5 * NT, GB = 28;  // columns: the tokens' embeddings, then the streams
    __shared__ uint4 xs[NX][2][64];
    __shared__ float xi[NX][2][2], val[4 * NT][80];
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5, hf = lane >> 4, p = blockIdx.x & 1, g = blockIdx.x >> 1, r0 = g * E / GB, nr = (g + 1) * E / GB - r0;
    struct Part {
        Q8Lw q[4];
    };
    auto ask = [&](int i, Part& o) {
        const uint8_t* const w = W + (size_t)(r0 + i) * rb;
#pragma unroll
        for (int k = 0; k < 4; ++k) q8l_load(w, (k >> 1) * 4 + 2 * p + (k & 1), lane, o.q[k], i < nr);
    };
    Part a, b;
#pragma unroll 1
    for (int u = wi; u < 4 * NX; u += NWARP) {
        const int c = u >> 2, k = u >> 1 & 1, h = u & 1, t = c < NT ? c : (c - NT) >> 2, s = c < NT ? 0 : (c - NT) & 3;
        const float4* const q = (const float4*)(eh + ((size_t)t * 4 + s) * 2 * E + (c < NT ? 0 : E) + 1024 * p + 512 * k + 256 * h + 8 * lane);
        const float4 x0 = __ldcg(q), x1 = __ldcg(q + 1);
        float back;
        xs[c][k][((lane & 1) << 5) + 16 * h + (lane >> 1)] = q8l_xh(x0, x1, back);
        if (lane == 0) xi[c][k][h] = back;
    }
    ask(wi, a);
    __syncthreads();
    auto one = [&](const Part& o, int i) {
        float v[32];
#pragma unroll
        for (int c = 0; c < 32; ++c) v[c] = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            half2 f[8];
            q8l_h2(o.q[k].q, f);
            const float d = __half2float(__ushort_as_half((unsigned short)o.q[k].d));
#pragma unroll
            for (int c = k < 2 ? 0 : NT; c < (k < 2 ? NT : NX); ++c) v[c] += q8l_dot_h(f, xs[c][k & 1][lane], xs[c][k & 1][32 + lane]) * (d * xi[c][k & 1][hf]);
        }
        rs_stage<16, 16>(v, lane);
        const float y = v[0], e = __shfl_sync(0xffffffffu, y, lane >= NT ? (lane - NT) >> 2 : 0);
        if (lane >= NT && lane < NX && i < nr) val[lane - NT][i] = y + e;
    };
#pragma unroll 1
    for (int i = wi; i < nr; i += 2 * NWARP) {
        ask(i + NWARP, b);
        one(a, i);
        ask(i + 2 * NWARP, a);
        one(b, i + NWARP);
    }
    __syncthreads();
#pragma unroll 1
    for (int i = tid; i < 4 * NT * 80; i += NTHR)
        if (i % 80 < nr) (p ? f1 : f0)[(size_t)(i / 80) * E + r0 + i % 80] = val[i / 80][i % 80];
}
#ifdef WH_STAMPS  // tests: when each block came where, for the last 64 launches
__device__ unsigned long long mx_ts[64][56][8];
#define WT(k) if (threadIdx.x == 0) { unsigned long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); mx_ts[tag & 63][blockIdx.x][k] = t_; }
#else
#define WT(k)
#endif

// What a recurrent layer does behind its mixer, in the same launch (J): its input matrix on the mixed rows, the convolution of the first C results and the copy for a later
// commit (k_reduce_front). A warp takes whole rows of the matrix, so there are no partial sums. The mixed values come to all blocks as plain words in a buffer full of a
// pattern that no result has (HOLE); two such buffers in turn, each launch fills one and clears the other
// An attention layer: its query, key and value matrices (W, W1, W2: rows [0, n1), [n1, n2), [n2, nr)), no convolution (C = 0)
struct MixJoin {
    const uint8_t *W = nullptr, *W1 = nullptr, *W2 = nullptr;
    size_t rb = 0;
    int lt = 0;  // W's type, one card (mixls.cuh)
    int nr = 0, n1 = 0, n2 = 0, ldy = 0, C = 0, commit = 0, before = 0;  // before: what the launch that filled the buffer to be cleared has in it (mx_fill)
    float *y = nullptr, *y1 = nullptr, *y2 = nullptr, *px = nullptr, *state = nullptr, *out = nullptr;
    const float* w = nullptr;
    float *mx = nullptr, *old = nullptr;
    // the draft layer's first mixer: the residual is the sum of these two (rows of all four streams), nothing comes from the other card and nothing from res
    const float *f0 = nullptr, *f1 = nullptr;
    // before the experts, instead of W: k_route's work (route.cuh), windows up to 4 tokens: the router's rows and the shared expert's scalar gate (fp32), its gate and up rows (Q8L)
    // wr: the gate and the router's 256 rows as bf16 (4,096 bytes a row)
    const uint8_t *wr = nullptr, *Wg = nullptr, *Wu = nullptr;
    size_t rbg = 0;
    int he = 256;  // rows of the shared expert's gate and up: half of them on two cards, 512 on one (mxr_more)
    float *h = nullptr, *sg = nullptr, *ew = nullptr;
    int* ids = nullptr;
    unsigned long long* words = nullptr;  // the scores, value | rtag << 32
    unsigned rtag = 0;
    int hold = 0, hold2 = 0;  // clocks that warps without anything urgent wait before they ask for the first matrix, for what comes behind the mixer
    float* old4 = nullptr;  // rows that come as 4-byte values (mailput.cuh): the buffer of the round before, to be cleared
};
constexpr uint32_t MX_HOLE = 0xffffffffu;
constexpr int MXJ_COPIES = 4;
constexpr size_t MXJ_SET = (size_t)MXJ_COPIES * MX_T * E;
constexpr int mx_fill(int T, bool wide) { return wide ? T : 2 * T; }  // k_mix's WIDE form passes the mixed rows on in fp16: half the bytes
// four mixed values that came as fp16, a pattern that no value has for those that are not there yet
__device__ __forceinline__ uint2 mx_vol2h(const unsigned short* p, bool is) {
    uint2 v;
    asm volatile("{ .reg .pred q; setp.ne.s32 q, %3, 0; mov.b32 %0, 0; mov.b32 %1, 0;\n@q ld.volatile.global.v2.u32 {%0, %1}, [%2]; }" : "=&r"(v.x), "=&r"(v.y) : "l"(p), "r"((int)is));
    return v;
}
__device__ __forceinline__ bool mx_hole(uint2 v) { return ((v.x & 0xffffu) == 0xffffu) | (v.x >= 0xffff0000u) | ((v.y & 0xffffu) == 0xffffu) | (v.y >= 0xffff0000u); }
__device__ __forceinline__ uint2 mx_get2(const unsigned short* p, uint2 v, unsigned tag, unsigned* err) {
    for (unsigned n = 0; mx_hole(v); ++n) {
        if (n > 1u << 24) {
            *err = tag;
            break;
        }
        v = mx_vol2h(p, true);
    }
    return v;
}
__device__ __forceinline__ uint4 mx_vol4(const float* p) {
    uint4 v;
    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ float4 mx_get(const float* p, uint4 v, unsigned tag, unsigned* err) {
    for (unsigned n = 0; v.x == MX_HOLE || v.y == MX_HOLE || v.z == MX_HOLE || v.w == MX_HOLE; ++n) {
        if (n > 1u << 24) {
            *err = tag;
            break;
        }
        v = mx_vol4(p);
    }
    return make_float4(__uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z), __uint_as_float(v.w));
}

__device__ __forceinline__ uint4 mx_vol4_if(const float* p, bool is) {
    uint4 v;
    asm volatile("{ .reg .pred q; setp.ne.s32 q, %5, 0; mov.b32 %0, 0; mov.b32 %1, 0; mov.b32 %2, 0; mov.b32 %3, 0;\n"
                 "@q ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4]; }" : "=&r"(v.x), "=&r"(v.y), "=&r"(v.z), "=&r"(v.w) : "l"(p), "r"((int)is));
    return v;
}
// k_route behind the mixer. A warp has half a row of the router (bf16) or a row of the shared expert's gate or up, a lane 32 or 64 values: the registers in which the other form keeps its
// first row (Row). They are asked for before the reduced vector is waited for
constexpr int MXR_E = 256;
struct Row {
    Q8Lw q[4];
};
__device__ __forceinline__ void mxr_ask(const MixJoin& jn, int b, int lane, int wi, Row& o, bool is) {
    const int q0 = b * 257 / MX_B, nq = (b + 1) * 257 / MX_B - q0, h0 = b * MXR_E / MX_B, nh = (b + 1) * MXR_E / MX_B - h0;
    const bool fp = wi < 10;
    const int g = wi - 10;
    const uint8_t* const p = jn.wr + (size_t)(q0 + (wi >> 1)) * 4096 + 2048 * (wi & 1) + 32 * lane;
    const uint8_t* const sb = (g & 1 ? jn.Wu : jn.Wg) + (size_t)(h0 + (g >> 1)) * jn.rbg;
    const bool onf = is && fp && (wi >> 1) < nq, on8 = is && !fp && (g >> 1) < nh;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint8_t* const s8 = sb + (2 * k + (lane >> 4)) * 272;
        o.q[k].q = q8l_ld128(fp ? p + 1024 * (k >> 1) + 16 * (k & 1) : s8 + 16 * (lane & 15), onf || on8);
        o.q[k].d = q8l_ld16(s8 + 256 + 2 * ((lane & 15) >> 1), on8);
    }
}
// where: the 16-byte pieces' address and that of its scale. Every warp gets one, the ones without a row the first rows once more: a load that only some make has the compiler wait for all loads
// at the next use of any
template <bool ONE>
__device__ __forceinline__ void mxr_at(const MixJoin& jn, int b, int lane, int wi, int k, const uint8_t*& q, const uint8_t*& d) {
    const int q0 = b * 257 / MX_B, nq = (b + 1) * 257 / MX_B - q0, h0 = b * (ONE ? jn.he : MXR_E) / MX_B, nh = (b + 1) * (ONE ? jn.he : MXR_E) / MX_B - h0;
    if (wi < 10) {
        const int i = wi >> 1;
        q = d = jn.wr + (size_t)(q0 + (i < nq ? i : 0)) * 4096 + 2048 * (wi & 1) + 32 * lane + 1024 * (k >> 1) + 16 * (k & 1);
    } else {
        const int g = wi - 10, i = g >> 1;
        const uint8_t* const s8 = (g & 1 ? jn.Wu : jn.Wg) + (size_t)(h0 + (i < nh ? i : 0)) * jn.rbg + (2 * k + (lane >> 4)) * 272;
        q = s8 + 16 * (lane & 15), d = s8 + 256 + 2 * ((lane & 15) >> 1);
    }
}
// k_router_topk by one warp, 8 scores a lane: the largest eight times over (equal ones: the lower number first). The weights are a softmax over all 256, divided by the sum of the eight,
// so the sum over all goes out of it
__device__ __forceinline__ void top8(const unsigned long long* words, unsigned tag, unsigned* err, int* ids, float* w) {
    const int lane = threadIdx.x & 31;
    unsigned long long g[8];
    float v[8], sv = 0.f;
    int si = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) g[i] = ld_vol(words + 32 * i + lane);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = mail_get(words + 32 * i + lane, tag, err, g[i]);
#pragma unroll 1
    for (int k = 0; k < 8; ++k) {
        float m = v[0];
        int at = 0;
#pragma unroll
        for (int i = 1; i < 8; ++i) at = v[i] > m ? i : at, m = fmaxf(m, v[i]);
        const int id = 32 * at + lane;
        float bm = m;
        int bi = id;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, bm, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            const bool t = (om > bm) | ((om == bm) & (oi < bi));
            bm = t ? om : bm, bi = t ? oi : bi;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = (bi == id) & (i == at) ? -INFINITY : v[i];
        if (lane == k) sv = bm, si = bi;
    }
    const float most = __shfl_sync(0xffffffffu, sv, 0);
    const float ex = lane < 8 ? expf(sv - most) : 0.f;
    const float a = wsum_(ex);
    if (lane < 8) ids[lane] = si, w[lane] = ex / a;
}
// how many of the 4 N numbers from p on are larger than v. A short loop with four counts: code that runs once is fetched at four clocks an instruction, and one count would be a chain
template <int N>
__device__ __forceinline__ int larger(const float4* p, float v) {
    int a = 0, b = 0, c = 0, d = 0;
#pragma unroll 1
    for (int j = 0; j < N; j += 2) {
        const float4 o = p[j], q = p[j + 1];
        a += o.x > v, b += o.y > v, c += o.z > v, d += o.w > v;
        a += q.x > v, b += q.y > v, c += q.z > v, d += q.w > v;
    }
    return a + b + (c + d);
}
// The same picks and weights by the whole block (the card waits for them: 2.8 us by one warp, eight rounds in a chain): eight warps rank their 32 scores each, then the 64 that can still be among the
// best eight are ranked against each other. Equal numbers get the same rank and leave a place empty: then top8 does it
__device__ __forceinline__ void top8_block(const unsigned long long* words, unsigned tag, unsigned* err, int* ids, float* w) {
    __shared__ __align__(16) float all[256], best[64];
    __shared__ int who[64], pick[8], tie, got[2];
    __shared__ float top[8];
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5;
    if (tid < 64) who[tid] = -1, pick[tid & 7] = -1;
    if (tid == 0) tie = 0;
    if (tid < 256) all[tid] = mail_get(words + tid, tag, err, ld_vol(words + tid));
    __syncthreads();
    if (tid < 256) {
        const float v = all[tid];
        const int r = larger<8>((const float4*)all + 8 * wi, v);
        if (r < 8) best[8 * wi + r] = v, who[8 * wi + r] = tid;
        if (__popc(__ballot_sync(0xffffffffu, r < 8)) != 8) tie = 1;  // two for the last place
    }
    __syncthreads();
    if (tid < 64) {
        const float v = best[tid];
        const int r = who[tid] < 0 ? 0 : larger<16>((const float4*)best, v);
        if (who[tid] < 0) tie = 1;
        else if (r < 8) top[r] = v, pick[r] = who[tid];
        got[wi] = __popc(__ballot_sync(0xffffffffu, r < 8));
    }
    __syncthreads();
    if (wi) return;
    if (__any_sync(0xffffffffu, tie || got[0] + got[1] != 8 || pick[lane & 7] < 0)) {
        top8(words, tag, err, ids, w);
        return;
    }
    const float ex = lane < 8 ? expf(top[lane] - top[0]) : 0.f, a = wsum_(ex);
    if (lane < 8) ids[lane] = pick[lane], w[lane] = ex / a;
}
// xf: the mixed rows, [token][values 4 j .. of lane l's 16 in the k-th 512: 128 j + 32 k + l]
// the same bits, but the compiler does not know: what is decoded from them stays in the loop it is written in
__device__ __forceinline__ uint4 mx_veil(const uint4& q) {
    uint4 z;
    asm volatile("mov.b32 %0, %4; mov.b32 %1, %5; mov.b32 %2, %6; mov.b32 %3, %7;" : "=&r"(z.x), "=&r"(z.y), "=&r"(z.z), "=&r"(z.w) : "r"(q.x), "r"(q.y), "r"(q.z), "r"(q.w));
    return z;
}
// more than 4 tokens: four values as fp16 in 8 bytes, so that all tokens' rows fit into the block's memory at once; a lane multiplies in fp32. They are normed values times a norm's weights,
// far from fp16's end
struct MxHalf4 {
    uint2 v;
    __device__ __forceinline__ operator float4() const {
        const half2 a = *(const half2*)&v.x, b = *(const half2*)&v.y;
        return make_float4(__low2float(a), __high2float(a), __low2float(b), __high2float(b));
    }
};
// One card has twice the rows of the shared expert: a block's sixth to tenth go to the warps of the router's rows, behind them
__device__ __forceinline__ void mxr_more(const MixJoin& jn, int b, int lane, int wi, Row& o) {
    const int h0 = b * jn.he / MX_B, nh = (b + 1) * jn.he / MX_B - h0, i = 5 + (wi >> 1);
    const bool is = wi < 10 && i < nh;
    const uint8_t* const row = (wi & 1 ? jn.Wu : jn.Wg) + (size_t)(h0 + i) * jn.rbg;
#pragma unroll
    for (int k = 0; k < 4; ++k) q8l_load(row, k, lane, o.q[k], is);
}
template <int NT, int NP, bool AGAIN, bool ONE, class F4>  // AGAIN: called in a loop over groups of tokens
__device__ __forceinline__ void mxr_run(const MixJoin& jn, int b, int tid, const Row& w, const Row& more, const F4 (&xf)[NT][512], int t0, int nt) {
    __shared__ float val[NT][NWARP + (ONE ? 10 : 0)];
    const int lane = tid & 31, wi = tid >> 5, q0 = b * 257 / MX_B, nq = (b + 1) * 257 / MX_B - q0, h0 = b * (ONE ? jn.he : MXR_E) / MX_B, nh = (b + 1) * (ONE ? jn.he : MXR_E) / MX_B - h0;
    float v[NP];
#pragma unroll
    for (int c = 0; c < NP; ++c) v[c] = 0.f;
    if (wi < 10) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint4 z4 = AGAIN ? mx_veil(w.q[k].q) : w.q[k].q;
            const uint32_t u[4] = {z4.x, z4.y, z4.z, z4.w};
            float f[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) f[2 * i] = __uint_as_float(u[i] << 16), f[2 * i + 1] = __uint_as_float(u[i] & 0xffff0000u);
            const int at = 32 * (2 * (wi & 1) + (k >> 1)) + lane + 256 * (k & 1);
#pragma unroll
            for (int c = 0; c < NT; ++c) {
                const float4 y = xf[c][at], z = xf[c][at + 128];
                const float a = fmaf(f[3], y.w, fmaf(f[2], y.z, fmaf(f[1], y.y, f[0] * y.x)));
                v[c] = fmaf(f[7], z.w, fmaf(f[6], z.z, fmaf(f[5], z.y, fmaf(f[4], z.x, v[c])))) + a;
            }
        }
    } else {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            Q8Lw z = w.q[k];
            if (AGAIN) z.q = mx_veil(z.q);
            sw_dot<NT, NP>(z, xf, 32 * k + lane, 128, v);
        }
    }
    {
        const float a = sw_sum<NP>(v, lane);
        const int c = lane / (32 / NP);
        if (lane % (32 / NP) == 0 && c < NT) val[c][wi] = a;
    }
    if (ONE && wi < 10) {
#pragma unroll
        for (int c = 0; c < NP; ++c) v[c] = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) sw_dot<NT, NP>(more.q[k], xf, 32 * k + lane, 128, v);
        const float a = sw_sum<NP>(v, lane);
        const int c = lane / (32 / NP);
        if (lane % (32 / NP) == 0 && c < NT) val[c][NWARP + wi] = a;
    }
    __syncthreads();
    unsigned long long* const words = jn.words;
    const unsigned tag = jn.rtag;
    constexpr int SH = ONE ? 5 : 4;
    if (tid < nt << SH) {
        const int v0 = tid >> SH, c = t0 + v0, i = tid & ((1 << SH) - 1);
        if (i < nq) {
            const float s = val[v0][2 * i] + val[v0][2 * i + 1];
            if (q0 + i) words[c * MXR_E + q0 + i - 1] = mail_word(s, tag);
            else jn.sg[c] = s;
        } else if (i >= 8 && i - 8 < nh)
            jn.h[(size_t)c * (ONE ? jn.he : MXR_E) + h0 + i - 8] = silq_<true>(val[v0][10 + 2 * (i - 8)]) * val[v0][11 + 2 * (i - 8)];
    }
}

// The same for more than 4 tokens. The rows of both kinds become fp16 pairs in the same registers, so that there is one block of products: a layer's code has to stay under 128 KB.
// The quants are taken as q / 128, the values as they come (normed ones, below 60): 8 products stay far from fp16's end
template <int NT, int NP>
__device__ __forceinline__ void mxr_wide(const MixJoin& jn, int b, int tid, const Row& w, const MxHalf4 (&xf)[NT][512]) {
    __shared__ float val[NT][NWARP];
    const int lane = tid & 31, wi = tid >> 5, q0 = b * 257 / MX_B, nq = (b + 1) * 257 / MX_B - q0, h0 = b * MXR_E / MX_B, nh = (b + 1) * MXR_E / MX_B - h0;
    const bool fp = wi < 10;
    float v[NP];
#pragma unroll
    for (int c = 0; c < NP; ++c) v[c] = 0.f;
#pragma unroll 1
    for (int k = 0; k < 4; ++k) {
        const uint4 z = k == 0 ? w.q[0].q : k == 1 ? w.q[1].q : k == 2 ? w.q[2].q : w.q[3].q;
        const uint32_t sd = k == 0 ? w.q[0].d : k == 1 ? w.q[1].d : k == 2 ? w.q[2].d : w.q[3].d;
        half2 f[8];
        if (fp) {  // 8 weights of a lane
            const uint32_t u[4] = {z.x, z.y, z.z, z.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) f[i] = __floats2half2_rn(__uint_as_float(u[i] << 16), __uint_as_float(u[i] & 0xffff0000u)), f[4 + i] = __float2half2_rn(0.f);
        } else {
            q8l_h2(z, f);
#pragma unroll
            for (int i = 0; i < 8; ++i) f[i] = __hmul2(f[i], __float2half2_rn(0x1p-7f));
        }
        const float d = fp ? 1.f : 128.f * __half2float(__ushort_as_half((unsigned short)sd));
        const int at = fp ? 32 * (2 * (wi & 1) + (k >> 1)) + lane + 256 * (k & 1) : 32 * k + lane;
#pragma unroll
        for (int c = 0; c < NT; ++c) {
            half2 t = __hmul2(f[0], *(const half2*)&xf[c][at].v.x);
            t = __hfma2(f[1], *(const half2*)&xf[c][at].v.y, t);
#pragma unroll
            for (int i = 1; i < 4; ++i) {
                const uint2 x = xf[c][(at + 128 * i) & 511].v;
                t = __hfma2(f[2 * i], *(const half2*)&x.x, t), t = __hfma2(f[2 * i + 1], *(const half2*)&x.y, t);
            }
            v[c] = fmaf(__low2float(t) + __high2float(t), d, v[c]);
        }
    }
    {
        const float a = sw_sum<NP>(v, lane);
        const int c = lane / (32 / NP);
        if (lane % (32 / NP) == 0 && c < NT) val[c][wi] = a;
    }
    __syncthreads();
    if (tid < NT * 16) {
        const int c = tid >> 4, i = tid & 15;
        if (i < nq) {
            const float s = val[c][2 * i] + val[c][2 * i + 1];
            if (q0 + i) jn.words[c * MXR_E + q0 + i - 1] = mail_word(s, jn.rtag);
            else jn.sg[c] = s;
        } else if (i >= 8 && i - 8 < nh)
            jn.h[(size_t)c * MXR_E + h0 + i - 8] = silq_<true>(val[c][10 + 2 * (i - 8)]) * val[c][11 + 2 * (i - 8)];
    }
}

// four weights of a word against four values of every token
template <int NT>
__device__ __forceinline__ void mx_mul(uint32_t q, const float4 (&x)[NT], float (&a)[NT]) {
    uint32_t u;
    asm volatile("mov.b32 %0, %1;" : "=r"(u) : "r"(q));  // here and not earlier: 16 converted weights a row would wait in registers
    const float f0 = sw_i2f<0>(u), f1 = sw_i2f<1>(u), f2 = sw_i2f<2>(u), f3 = sw_i2f<3>(u);
#pragma unroll
    for (int t = 0; t < NT; ++t) a[t] = fmaf(f3, x[t].w, fmaf(f2, x[t].z, fmaf(f1, x[t].y, fmaf(f0, x[t].x, a[t]))));
}
__device__ __forceinline__ uint32_t mx_word(const uint4& q, int i) { return i == 0 ? q.x : i == 1 ? q.y : i == 2 ? q.z : q.w; }
__device__ __forceinline__ float mx_scale(const Q8Lw& w) { return __half2float(__ushort_as_half((unsigned short)w.d)); }
// two rows' sums
#include "mixls.cuh"
template <int NP>
struct RowSums {
    float v[2 * NP];
};
// EX: several conversations share steps (Scratch::exact), and a token's result must not depend on how many others the launch has: the wide form's products and always the same tree of
// sums (NP), for 2 to 8 tokens
// ONE: one card's form (mixj.cu). Its recurrent layers have their input matrix in a lane-sliced format (jn.lt, mixls.cuh), which takes J's place; still one kernel for all mixers of a step:
// a copy of the mixer for each format had its code fetched anew in every layer, 6 us
template <int NT, bool EX, int ONE = 0>  // 2: one card's draft layer (J, with all its rows). 0 has nothing of the others': two cards lost 1.3 % to what they did not use
__global__ void __launch_bounds__(NTHR, 1)
    k_mix(const uint8_t* __restrict__ Wdi, size_t rbdi, const uint8_t* __restrict__ Wup, size_t rbup, float* res, const float* __restrict__ out, const float* inject_in,
          const float* __restrict__ nw, unsigned long long* wd, float* __restrict__ mixed, float* inject_out, int nr, float eps, const unsigned long long* mail, unsigned tag, unsigned* err, MixJoin jn) {
    const bool J = ONE != 1 && jn.W != nullptr, F = ONE != 2 && jn.wr != nullptr, LT = ONE == 1 && jn.lt != 0;  // one kernel for both: the code of a layer has to stay under the card's 128 KB
    constexpr int NP = EX ? 8 : sw_np1<NT>();
    // more than 4 tokens: what comes behind the mixer lies in the place of its activations
    constexpr bool WIDE = NT > 4 || EX;
    static_assert(!ONE || !WIDE, "fp32 only");
    // and their products are fp16 pairs, as in k_hc_tail3, which this stands in for: xh, lh (scales xhi, lhi); the mean over the streams takes the fp32 values (xk: this block's columns)
    __shared__ __align__(16) float4 xs[WIDE ? 1 : 2 * NT][WIDE ? 1 : 256], lo[WIDE ? 1 : NT][WIDE ? 1 : 64];
    constexpr int NF = NT;  // F: all tokens at once, in fp32 up to 4, else in fp16
    using F4 = std::conditional_t<WIDE, MxHalf4, float4>;
    __shared__ __align__(16) uint4 pool[WIDE ? NT : 1][256];  // 4 KB a token: xh 2 KB, lh 0.5, xk 0.6; then, when the mixer is through, the mixed rows (xq)
    uint4(&xh)[NT][4][32] = *reinterpret_cast<uint4(*)[NT][4][32]>(&pool[0][0]);
    uint4(&lh)[NT][32] = *reinterpret_cast<uint4(*)[NT][32]>(&pool[0][0] + 128 * NT);
    float(&xk)[NT][4][40] = *reinterpret_cast<float(*)[NT][4][40]>(&pool[0][0] + 160 * NT);
    __shared__ float xhi[WIDE ? NT : 1][4], lhi[WIDE ? NT : 1][2];  // xs: [token][128 k + 32 i + lane]: stream (lane >> 4) + 2 k, columns 16 (lane & 15) + 4 i ..
    __shared__ float scs[NT * 4], ms[NT][40];
    const int b = blockIdx.x, sl = b % MX_S, m = b / MX_S, tid = threadIdx.x, lane = tid & 31, wi = tid >> 5, l16 = lane & 15, hf = lane >> 4;
    unsigned long long *const sq = wd + MX_SQ + (size_t)m * NT * 4 * 2 * MX_S, *const part = wd + MX_PART, *const lov = wd + MX_LO;
    WT(0);
    const int r0 = m * nr / MX_M, nrow = (m + 1) * nr / MX_M - r0, c0 = m * 256 / MX_M, ncol = (m + 1) * 256 / MX_M - c0;
    Q8Lw w[2][2];
    // two rows of the first matrix a warp
    auto down = [&]() {
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int k = 0; k < 2; ++k)
                q8l_load256(Wdi + (size_t)(r0 + wi + r * NWARP) * rbdi + (size_t)((hf + 2 * k) * 8 + sl) * 272, lane, w[r][k], wi + r * NWARP < nrow);
    };
    // ---- 1
    const bool fresh = jn.f0 != nullptr;
    const int c8 = 256 * sl + 8 * lane;
    // 8 columns of piece u (stream u & 3 of token u >> 2): the residual with the last block's output, as it is from here on
    // factor(): made when everything has been asked for: a division may jump, and in front of a jump a warp waits for all it has asked for
    auto piece = [&](int u, auto factor, float4& v0, float4& v1) {
        const int t = u >> 2;
        const float* const rp = (fresh ? jn.f0 : res) + (size_t)u * E + c8;
        const float4 a = __ldcg((const float4*)rp), c = __ldcg((const float4*)rp + 1);
        const float *const op = (fresh ? jn.f1 + (size_t)wi * E : out + (size_t)t * E) + c8;
        const float4 oa = __ldcg((const float4*)op), oc = __ldcg((const float4*)op + 1);
        float4 ma = make_float4(0.f, 0.f, 0.f, 0.f), mc = ma;
        if (!fresh) {  // 4-byte values only: a second way to receive them is 6 KB of code that every layer carries (128 KB is all the card keeps at hand)
            const float* const p4 = (const float*)mail + (size_t)t * E + c8;
            const uint4 g0 = mx_vol4(p4), g1 = mx_vol4(p4 + 4);
            ma = mx_get(p4, g0, tag, err), mc = mx_get(p4 + 4, g1, tag, err);
        }
        const float f = factor();
        v0 = make_float4(a.x + (oa.x + ma.x) * f, a.y + (oa.y + ma.y) * f, a.z + (oa.z + ma.z) * f, a.w + (oa.w + ma.w) * f);
        v1 = make_float4(c.x + (oc.x + mc.x) * f, c.y + (oc.y + mc.y) * f, c.z + (oc.z + mc.z) * f, c.w + (oc.w + mc.w) * f);
    };
    float4 v0, v1;
    auto stage = [&](int u) {
        const int t = u >> 2, s = u & 3;
        const float4* const np = (const float4*)(nw + (size_t)s * E + c8);
        const float4 na = __ldcg(np), nc = __ldcg(np + 1);
        const float in = ldf_if(inject_in + u, !fresh);
        float f = 1.f;
        piece(u, [&]() { return f = fresh ? 1.f : sigq_<true>(in) * 2.0f; }, v0, v1);
        // columns 8 lane .. + 7 of the slice: 16 (lane >> 1) + 8 (lane & 1)
        const float4 z0 = make_float4(v0.x * na.x, v0.y * na.y, v0.z * na.z, v0.w * na.w), z1 = make_float4(v1.x * nc.x, v1.y * nc.y, v1.z * nc.z, v1.w * nc.w);
        const int at = 128 * (s >> 1) + 16 * (s & 1) + (lane >> 1) + 64 * (lane & 1);
        xs[t][at] = z0, xs[t][at + 32] = z1;
        const float q = wsum_(fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w))) + fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, v1.w * v1.w))));
        if (lane == 0) sq[u * MX_S + sl] = mail_word(q, tag);
    };
    // 2 to 4 tokens: a warp half the slice's columns of a token, 4 a lane, all four streams: what is the same for the streams is asked for once. (One token: a warp a stream, as warps are left over)
    constexpr bool PAIR = !WIDE && NT >= 2;
    float4 vs[4];
    // more than 4 tokens: a warp two streams of a token, 8 columns a lane, and keeps them until they can be written
    if constexpr (WIDE) {
        if (wi < 2 * NT) {
            const int t = wi >> 1, s0 = 2 * (wi & 1);
            float4 n4[4], o0 = make_float4(0.f, 0.f, 0.f, 0.f), o1 = o0, g4 = o0;
            uint4 m0 = make_uint4(0u, 0u, 0u, 0u), m1 = m0;
            const float *const r4 = (fresh ? jn.f0 : res) + ((size_t)t * 4 + s0) * E + c8, *const p4 = (const float*)mail + (size_t)t * E + c8, *const op = out + (size_t)t * E + c8;
            if (!fresh) o0 = __ldcg((const float4*)op), o1 = __ldcg((const float4*)op + 1), g4 = __ldcg((const float4*)inject_in + t), m0 = mx_vol4(p4), m1 = mx_vol4(p4 + 4);
#pragma unroll
            for (int i = 0; i < 4; ++i) vs[i] = __ldcg((const float4*)(r4 + (size_t)(i >> 1) * E) + (i & 1)), n4[i] = __ldcg((const float4*)(nw + (size_t)(s0 + (i >> 1)) * E + c8) + (i & 1));
            if (!fresh) {
                const float f[2] = {sigq_<true>(s0 ? g4.z : g4.x) * 2.0f, sigq_<true>(s0 ? g4.w : g4.y) * 2.0f};
                const float4 y0 = mx_get(p4, m0, tag, err), y1 = mx_get(p4 + 4, m1, tag, err);
                const float4 a0 = make_float4(o0.x + y0.x, o0.y + y0.y, o0.z + y0.z, o0.w + y0.w), a1 = make_float4(o1.x + y1.x, o1.y + y1.y, o1.z + y1.z, o1.w + y1.w);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 a = i & 1 ? a1 : a0;
                    const float g = f[i >> 1];
                    vs[i] = make_float4(vs[i].x + a.x * g, vs[i].y + a.y * g, vs[i].z + a.z * g, vs[i].w + a.w * g);
                }
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int s = s0 + i;
                const float4 a = vs[2 * i], c = vs[2 * i + 1], na = n4[2 * i], nc = n4[2 * i + 1];
                const float4 z0 = make_float4(a.x * na.x, a.y * na.y, a.z * na.z, a.w * na.w), z1 = make_float4(c.x * nc.x, c.y * nc.y, c.z * nc.z, c.w * nc.w);
                float back;
                xh[t][s][((lane & 1) << 4) + (lane >> 1)] = q8l_xh(z0, z1, back);
                if (lane == 0) xhi[t][s] = back;
                const float e[8] = {z0.x, z0.y, z0.z, z0.w, z1.x, z1.y, z1.z, z1.w};
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int j = 8 * lane + k - c0;
                    if (j >= 0 && j < ncol) xk[t][s][j] = e[k];
                }
                const float q = wsum_(fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, a.w * a.w))) + fmaf(c.x, c.x, fmaf(c.y, c.y, fmaf(c.z, c.z, c.w * c.w))));
                if (lane == 0) sq[(t * 4 + s) * MX_S + sl] = mail_word(q, tag);
            }
        }
    } else if constexpr (!PAIR) {
        if (wi < 4 * NT) stage(wi);
        if (wi + NWARP < 4 * NT) stage(wi + NWARP);
    } else if (wi < 2 * NT) {
        const int t = wi >> 1, h = wi & 1, c4 = 256 * sl + 128 * h + 4 * lane;
        float4 n4[4], o4 = make_float4(0.f, 0.f, 0.f, 0.f), g4 = make_float4(0.f, 0.f, 0.f, 0.f);
        uint4 m4 = make_uint4(0u, 0u, 0u, 0u);
        const float *const r4 = (fresh ? jn.f0 : res) + (size_t)t * 4 * E + c4, *const p4 = (const float*)mail + (size_t)t * E + c4;
        if (!fresh) o4 = __ldcg((const float4*)(out + (size_t)t * E + c4)), g4 = __ldcg((const float4*)inject_in + t), m4 = mx_vol4(p4);
#pragma unroll
        for (int s = 0; s < 4; ++s) vs[s] = __ldcg((const float4*)(r4 + (size_t)s * E)), n4[s] = __ldcg((const float4*)(nw + (size_t)s * E + c4));
        if (fresh) {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float4 y = __ldcg((const float4*)(jn.f1 + ((size_t)t * 4 + s) * E + c4));
                vs[s] = make_float4(vs[s].x + y.x, vs[s].y + y.y, vs[s].z + y.z, vs[s].w + y.w);
            }
        } else {
            const float g[4] = {g4.x, g4.y, g4.z, g4.w};
            float f[4];
#pragma unroll
            for (int s = 0; s < 4; ++s) f[s] = sigq_<true>(g[s]) * 2.0f;
            const float4 y = mx_get(p4, m4, tag, err);
            const float a[4] = {o4.x + y.x, o4.y + y.y, o4.z + y.z, o4.w + y.w};
#pragma unroll
            for (int s = 0; s < 4; ++s) vs[s] = make_float4(vs[s].x + a[0] * f[s], vs[s].y + a[1] * f[s], vs[s].z + a[2] * f[s], vs[s].w + a[3] * f[s]);
        }
        float q[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float4 v = vs[s];
            xs[t][128 * (s >> 1) + 16 * (s & 1) + ((32 * h + lane) >> 2) + 32 * (lane & 3)] = make_float4(v.x * n4[s].x, v.y * n4[s].y, v.z * n4[s].z, v.w * n4[s].w);
            q[s] = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
        }
        rs_stage<2, 16>(q, lane);  // lanes 8 s ..: stream s
        float e = q[0];
#pragma unroll
        for (int o = 4; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
        if (!(lane & 7)) sq[((t * 4 + (lane >> 3)) * MX_S + sl) * 2 + h] = mail_word(e, tag);
    }
    down();
    __syncthreads();
    WT(1);
    // ---- 2
    float a[2][2][NP];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int k = 0; k < 2; ++k) {
#pragma unroll
            for (int c = 0; c < NP; ++c) a[r][k][c] = 0.f;
            if constexpr (WIDE) {
                half2 f[8];
                q8l_h2(w[r][k].q, f);
                const float d = __half2float(__ushort_as_half((unsigned short)w[r][k].d));
#pragma unroll
                for (int c = 0; c < NT; ++c) a[r][k][c] = q8l_dot_h(f, xh[c][hf + 2 * k][l16], xh[c][hf + 2 * k][16 + l16]) * (d * xhi[c][hf + 2 * k]);
            }
        }
    if constexpr (!WIDE) {  // the two rows read x once
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            float b[2][NT];
#pragma unroll
            for (int c = 0; c < NT; ++c) b[0][c] = b[1][c] = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float4 x[NT];
#pragma unroll
                for (int c = 0; c < NT; ++c) x[c] = xs[c][128 * k + lane + 32 * i];
#pragma unroll
                for (int r = 0; r < 2; ++r) mx_mul<NT>(mx_word(w[r][k].q, i), x, b[r]);
            }
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const float d = mx_scale(w[r][k]);
#pragma unroll
                for (int c = 0; c < NT; ++c) a[r][k][c] = d * b[r][c];
            }
        }
    }
    constexpr int SP = PAIR ? 2 * MX_S : MX_S;  // pieces of a stream's sum of squares
    if (tid < NT * 4 * SP) {
        float q = mail_get(sq + tid, tag, err, ld_vol(sq + tid));
#pragma unroll
        for (int o = SP / 2; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
        if (tid % SP == 0) scs[tid / SP] = rsqrtf(q / E + eps);
    }
    __syncthreads();
    WT(2);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        float q[NP];
#pragma unroll
        for (int c = 0; c < NP; ++c) q[c] = c < NT ? a[r][0][c] * scs[c * 4 + hf] + a[r][1][c] * scs[c * 4 + hf + 2] : 0.f;
        const float v = sw_sum<NP>(q, lane);
        const int c = lane / (32 / NP), row = wi + r * NWARP;
        if (lane % (32 / NP) == 0 && c < NT && row < nrow) part[((size_t)c * nr + r0 + row) * MX_S + sl] = mail_word(v, tag);
    }
    WT(3);
    // ---- 3: this block's share of the sums of its 8 blocks, 8 lanes each
    {
        const int all = nrow * NT, i0 = sl * all / MX_S, ni = (sl + 1) * all / MX_S - i0;
#pragma unroll 1
        for (int i = tid >> 3; i < ni; i += NTHR / 8) {
            const int c = (i0 + i) / nrow, row = r0 + (i0 + i) % nrow;
            const unsigned long long* const p = part + ((size_t)c * nr + row) * MX_S + (tid & 7);
            float v = mail_get(p, tag, err, ld_vol(p));
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            v *= 0.25f;
            if (row < NLO) {
                if ((tid & 7) < MX_M) lov[((size_t)(tid & 7) * NT + c) * NLO + row] = mail_word(silq_<true>(v), tag);
            } else if ((tid & 7) == 0) inject_out[c * 4 + row - NLO] = v;
        }
    }
    WT(4);
    // the second matrix: two columns a warp
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int k = 0; k < 2; ++k)
            q8l_load256(Wup + (size_t)((hf + 2 * k) * E + 256 * sl + c0 + wi + r * NWARP) * rbup, lane, w[r][k], wi + r * NWARP < ncol);
    // the matrix behind the mixer: rows of this block, one a warp at a time; the warps that wait for nothing below ask for their first one now
    const bool hold = !WIDE && wi >= 4 * NT;
    const int f0 = J ? b * jn.nr / MX_B : 0, nf = J ? (b + 1) * jn.nr / MX_B - f0 : 0, at0 = WIDE ? wi : hold ? wi - 4 * NT : wi + NWARP - 4 * NT;
    Row n0, n1;
    auto ask = [&](int i, bool is, Row& o) {
        const int row = f0 + i, b1 = row >= jn.n1, b2 = row >= jn.n2;
        const uint8_t* const p = (b2 ? jn.W2 : b1 ? jn.W1 : jn.W) + (size_t)(row - (b2 ? jn.n2 : b1 ? jn.n1 : 0)) * jn.rb;
#pragma unroll
        for (int k = 0; k < 4; ++k) q8l_load(p, k, lane, o.q[k], is && i < nf);
    };
    // up to 4 tokens: a warp works on two rows at a time (they read the mixed rows once), a quarter of both after the other: the next quarter is asked for when one has come, into the other set
    // (n0's registers: quarters a = [0], [1] and b = [2], [3], a row each. The router's row lies in the same ones)
    Q8Lw(&qa)[2] = *reinterpret_cast<Q8Lw(*)[2]>(&n0.q[0]);
    Q8Lw(&qb)[2] = *reinterpret_cast<Q8Lw(*)[2]>(&n0.q[2]);
    const unsigned at_q = hf * 272 + 16 * l16, at_d = hf * 272 + 256 + 2 * (l16 >> 1);
    auto row_at = [&](int i) {
        const int row = f0 + i, b1 = row >= jn.n1, b2 = row >= jn.n2;
        return (b2 ? jn.W2 : b1 ? jn.W1 : jn.W) + (unsigned)(row - (b2 ? jn.n2 : b1 ? jn.n1 : 0)) * 2176u;
    };
    const int over = nf % (2 * NWARP), rest = over <= 5 ? over : 0, full = nf - rest;  // rows by whole warps, and the few behind them
    auto quarter = [&](auto kk, int i, bool is, Q8Lw (&u)[2]) {  // of rows i and i + 1
        constexpr int k = decltype(kk)::value;
        is &= i < full;
        const bool two = is && i + 1 < full;
        const uint8_t *const p = row_at(i), *const q = row_at(i + 1);
        u[0].q = q8l_ld128_if<544 * k>(p + at_q, is), u[0].d = q8l_ld16_if<544 * k>(p + at_d, is);
        u[1].q = q8l_ld128_if<544 * k>(q + at_q, two), u[1].d = q8l_ld16_if<544 * k>(q + at_d, two);
    };
    auto quart = [&](int k, int i, Q8Lw (&u)[2]) {
        const bool is = i < full, two = i + 1 < full;
        const uint8_t *const p = row_at(i) + 544 * k, *const q = row_at(i + 1) + 544 * k;
        u[0].q = q8l_ld128_if<0>(p + at_q, is), u[0].d = q8l_ld16_if<0>(p + at_d, is);
        u[1].q = q8l_ld128_if<0>(q + at_q, two), u[1].d = q8l_ld16_if<0>(q + at_d, two);
    };
    const std::integral_constant<int, 0> c0_; const std::integral_constant<int, 1> c1_; const std::integral_constant<int, 2> c2_; const std::integral_constant<int, 3> c3_;
    // the warps that look for the reduced vector below ask after it: a warp waits for all it has asked for before it looks
    if (WIDE && tid < NT * 64) {  // two warps a token, a scale each
        const int t = wi >> 1, h = wi & 1;
        const unsigned long long* const p = lov + (size_t)m * NT * NLO + t * NLO + 128 * h + 4 * lane;
        const ulonglong2 g0 = vol2(p), g1 = vol2(p + 2);
        const float v[4] = {mail_get(p, tag, err, g0.x), mail_get(p + 1, tag, err, g0.y), mail_get(p + 2, tag, err, g1.x), mail_get(p + 3, tag, err, g1.y)};
        float mx = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
        for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        const int e = mx > 0.f && mx < INFINITY ? min(max(131 - (int)((__float_as_uint(mx) >> 23) & 255), -100), 100) : 0;  // as q8l_xh
        const float sc = __uint_as_float((uint32_t)(127 + e) << 23);
        const half2 h0 = __floats2half2_rn(v[0] * sc, v[1] * sc), h1 = __floats2half2_rn(v[2] * sc, v[3] * sc);
        ((uint2*)&lh[t][16 * (lane >> 1 & 1) + 8 * h + (lane >> 2)])[lane & 1] = make_uint2(*(const uint32_t*)&h0, *(const uint32_t*)&h1);
        if (lane == 0) lhi[t][h] = __uint_as_float((uint32_t)(127 - e) << 23);
    }
    if (!WIDE && tid < NT * 128) {
        const int i = 2 * tid, j = i & 255;
        const unsigned long long* const p = lov + (size_t)m * NT * NLO + i;
        const ulonglong2 g = vol2(p);
        float* const o = (float*)lo[i >> 8] + (j / 4 % 4 * 16 + j / 16) * 4 + j % 4;
        o[0] = mail_get(p, tag, err, g.x), o[1] = mail_get(p + 1, tag, err, g.y);
    }
    __syncthreads();
    WT(5);
    // every block has given its part of the sums, so it has read what it needs of the residual: it can be written in place, by one block of the seven
    if constexpr (PAIR) {
        if (wi < 2 * NT && lane % MX_M == m)
#pragma unroll
            for (int s = 0; s < 4; ++s) *(float4*)(res + ((size_t)(wi >> 1) * 4 + s) * E + 256 * sl + 128 * (wi & 1) + 4 * lane) = vs[s];
    } else if constexpr (WIDE) {
        if (wi < 2 * NT && lane % MX_M == m)
#pragma unroll
            for (int i = 0; i < 4; ++i) *((float4*)(res + ((size_t)(wi >> 1) * 4 + 2 * (wi & 1) + (i >> 1)) * E + c8) + (i & 1)) = vs[i];
    } else
#pragma unroll 1
    for (int u = wi; u < 4 * NT; u += NWARP) {
        if (lane % MX_M != m) continue;
        float* const rp = res + (size_t)u * E + c8;
        *(float4*)rp = v0, *((float4*)rp + 1) = v1;
    }
    if (F && WIDE) mxr_ask(jn, b, lane, wi, n0, true);
    if constexpr (!WIDE) {
        // The first weights of what comes behind the mixer: a router's row, or a quarter each of two rows of the matrix and the next quarter. The memory has nothing else to do during the second products.
        // The barrier has seen the mixer's own weights in, but the compiler counts all loads of a warp with one counter and may have lost count: then the products would wait for what is asked for
        // here. So these addresses take a 0 that is made of the weights, and every warp makes the same loads whatever comes behind (a load under a condition is one it cannot count)
        uint32_t z = 0;
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int k = 0; k < 2; ++k) z |= w[r][k].q.x | w[r][k].d;
        asm volatile("and.b32 %0, %0, %1;" : "+r"(z) : "r"((uint32_t)jn.before >> 16));
        if (LT) ls_first(jn.W + (size_t)ls_row(b, wi) * jn.rb + z, jn.lt, lane, n0);  // into the same registers
        else {
        const uint8_t *const p0 = J ? row_at(2 * at0) : Wup, *const p1 = J ? row_at(2 * at0 + 1) : Wup;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint8_t *const p = (k & 1 ? p1 : p0) + 544 * (k >> 1), *q = p + at_q, *d = p + at_d;
            if (F) mxr_at<ONE == 1>(jn, b, lane, wi, k, q, d);
            n0.q[k].q = q8l_ld128(q + z), n0.q[k].d = q8l_ld16(d + z);
        }
        }
    }
    // ---- 4
    if constexpr (!WIDE) {
        // both columns and both of the lane's streams together: the reduced vector is read once, the 4 NP sums are added up over the half warp so that a lane ends with one of them (or some lanes
        // with the same), and there is one gate to make and not four
        float b[2][2][NT], v[4 * NP];
#pragma unroll
        for (int c = 0; c < NT; ++c) b[0][0][c] = b[0][1][c] = b[1][0][c] = b[1][1][c] = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float4 x[NT];
#pragma unroll
            for (int c = 0; c < NT; ++c) x[c] = lo[c][16 * i + l16];
#pragma unroll
            for (int r = 0; r < 2; ++r)
#pragma unroll
                for (int k = 0; k < 2; ++k) mx_mul<NT>(mx_word(w[r][k].q, i), x, b[r][k]);
        }
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const float d = mx_scale(w[r][k]);
#pragma unroll
                for (int c = 0; c < NP; ++c) v[(2 * r + k) * NP + c] = c < NT ? d * b[r][k][c] : 0.f;
            }
        rs_stage<2 * NP, 8>(v, lane);
        float g = v[0];
#pragma unroll
        for (int o = 2 / NP; o; o >>= 1) g += __shfl_xor_sync(0xffffffffu, g, o);
        constexpr int PER = 4 / NP;  // lanes with the same sum
        const int it = l16 / PER, r = it / (2 * NP), k = it / NP & 1, t = it % NP, j = c0 + wi + r * NWARP;
        const bool is = t < NT && wi + r * NWARP < ncol;
        g = sigq_<true>(g);
        const int at = 128 * k + 32 * (j % 16 / 4) + 16 * hf + j / 16;
        float y = is ? g * ((const float*)&xs[WIDE ? 0 : t][WIDE ? 0 : at])[j % 4] * scs[t * 4 + hf + 2 * k] : 0.f;
        y += __shfl_xor_sync(0xffffffffu, y, 4);
        y += __shfl_xor_sync(0xffffffffu, y, 16);
        if (is && !hf && !k && l16 % PER == 0) ms[t][wi + r * NWARP] = y * 0.25f;
    } else {
        // the same with fp16 pairs and 32 sums: two for every lane of the half warp
        float v[4 * NP];
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                half2 f[8];
                q8l_h2(w[r][k].q, f);
                const float d = mx_scale(w[r][k]);
#pragma unroll
                for (int c = 0; c < NP; ++c) v[(2 * r + k) * NP + c] = c < NT ? q8l_dot_h(f, lh[c < NT ? c : 0][l16], lh[c < NT ? c : 0][16 + l16]) * (d * lhi[c < NT ? c : 0][l16 >> 3]) : 0.f;
            }
        rs_stage<2 * NP, 8>(v, lane);
        static_assert(NP == 8, "two sums a lane");
        const int r = l16 >> 3, k = l16 >> 2 & 1, j = wi + r * NWARP;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int t = 2 * (l16 & 3) + i;
            const bool is = t < NT && j < ncol;
            float y = is ? sigq_<true>(v[i]) * xk[is ? t : 0][hf + 2 * k][is ? j : 0] * scs[(is ? t : 0) * 4 + hf + 2 * k] : 0.f;
            y += __shfl_xor_sync(0xffffffffu, y, 4);
            y += __shfl_xor_sync(0xffffffffu, y, 16);
            if (is && !hf && !k) ms[t][j] = y * 0.25f;
        }
    }
    __syncthreads();
    // the block's columns leave together, a row of them at a time (single words took ten times as many trips)
#pragma unroll 1
    for (int i = tid; i < (J || F || LT ? 1 + MXJ_COPIES : 1) * NT * 40; i += NTHR) {
        const int j = i % 40, c = i / 40 % NT, to = i / 40 / NT;
        const size_t at = 256 * sl + c0 + j;
        if (j >= ncol) continue;
        if (WIDE && to) ((unsigned short*)jn.mx)[((size_t)(to - 1) * NT + c) * E + at] = __half_as_ushort(__float2half_rn(ms[c][j]));
        else (to ? jn.mx + ((size_t)(to - 1) * NT + c) * E : mixed + (size_t)c * E)[at] = ms[c][j];
    }
    // (1 and 2 tokens: here, in front of the mixed rows' way across the card. Earlier they stand in front of the mixer's second matrix; with more tokens its products give them the time)
    // The buffers of the launch before are filled with their patterns again: here, where most warps have nothing to do, and by all blocks alike, 512 bytes a warp. (At the end a few blocks did it, 10 KB
    // each, with the card waiting)
#pragma unroll 1
    for (int n = wi * MX_B + b; n < jn.before * MXJ_COPIES * (E / 256); n += NWARP * MX_B) ((uint4*)jn.old)[n * 32 + lane] = make_uint4(MX_HOLE, MX_HOLE, MX_HOLE, MX_HOLE);
    if (tag & MAIL4 && !jn.f0)
#pragma unroll 1
        for (int n = wi * MX_B + b; n < MX_T * (E / 128); n += NWARP * MX_B) ((uint4*)jn.old4)[n * 32 + lane] = make_uint4(MAIL_HOLE, MAIL_HOLE, MAIL_HOLE, MAIL_HOLE);
    if (J && wi < 4 * rest) {  // a quarter of a leftover row, in the registers of the mixer's own weights
        const uint8_t* const p = row_at(full + (wi >> 2)) + 544 * (wi & 3);
        w[0][0].q = q8l_ld128(p + at_q), w[0][0].d = q8l_ld16(p + at_d);
    }
    if (F) {
        if constexpr (ONE == 1) mxr_more(jn, b, lane, wi, n1);
        // the mixed rows of all blocks, a lane 4 values at a time; the mixer is through with xs and pool
        F4(&xf)[NF][512] = *reinterpret_cast<F4(*)[NF][512]>(WIDE ? (void*)pool : (void*)xs);
        constexpr int NL = (NF * 512 + NTHR - 1) / NTHR;
        if constexpr (WIDE) {
            uint2 g[NL];
            const unsigned short* const mp = (const unsigned short*)jn.mx + (size_t)(b % MXJ_COPIES) * NT * E;
#pragma unroll
            for (int k = 0; k < NL; ++k) g[k] = mx_vol2h(mp + 4 * (tid + k * NTHR), tid + k * NTHR < NT * 512);
#pragma unroll
            for (int k = 0; k < NL; ++k) {
                const int i = tid + k * NTHR, j = i & 511;
                const uint2 v = mx_get2(mp + 4 * i, g[k], tag, err);
                if (i < NT * 512) xf[i >> 9][(j & 3) * 128 + (j >> 2)].v = v;
            }
            WT(6);
            __syncthreads();
            mxr_wide<NT, NP>(jn, b, tid, n0, xf);
        } else
#pragma unroll 1
        for (int t0 = 0; t0 < NT; t0 += NF) {
            const int nt = min(NT - t0, NF);
            uint4 g[NL];
            const float* const mp = jn.mx + ((size_t)(b % MXJ_COPIES) * NT + t0) * E;
#pragma unroll
            for (int k = 0; k < NL; ++k) g[k] = mx_vol4_if(mp + 4 * (tid + k * NTHR), tid + k * NTHR < nt * 512);
#pragma unroll
            for (int k = 0; k < NL; ++k) {
                const int i = tid + k * NTHR, j = i & 511;
                const float4 v = mx_get(mp + 4 * i, g[k], tag, err);
                if (i < nt * 512) *(float4*)&xf[i >> 9][(j & 3) * 128 + (j >> 2)] = v;
            }
            WT(6);
            __syncthreads();
            mxr_run<NF, NP, (NT > NF), ONE == 1>(jn, b, tid, n0, n1, xf, t0, nt);
            if (NT > NF) __syncthreads();
        }
        if (b < NT) top8_block(jn.words + b * MXR_E, jn.rtag, err, jn.ids + b * 8, jn.ew + b * 8);
        WT(7);
    }
    if constexpr (ONE == 1) {
        if (LT) ls_behind<NT>(jn, b, tid, n0, *reinterpret_cast<uint4(*)[NT][LX][32]>(xs), tag, err);
        return;
    }
    if (J) {
        // ---- the mixed rows as fp16 pairs (k_q8l_win's), 256 values a piece, by the warps that have no rows of the matrix on their way
        uint4(&xq)[NT][4][64] = *reinterpret_cast<uint4(*)[NT][4][64]>(WIDE ? (void*)pool : (void*)xs);  // [token][512 columns][half, lane]; the mixer is through with xs
        __shared__ float xi[NT][4][2], val[NT][ONE ? 168 : 112];  // (one card's draft layer has all 9,216 rows)
#pragma unroll 1
        for (int u = wi; u < 4 * NT; u += NWARP) {
            const int c = u >> 2, k = u & 3;
            float4 x0, x1, x2, x3;
            if constexpr (WIDE) {
                const unsigned short* const p = (const unsigned short*)jn.mx + ((size_t)(b % MXJ_COPIES) * NT + c) * E + 512 * k + 8 * lane;
                const uint2 g0 = mx_vol2h(p, true), g1 = mx_vol2h(p + 4, true), g2 = mx_vol2h(p + 256, true), g3 = mx_vol2h(p + 260, true);
                x0 = MxHalf4{mx_get2(p, g0, tag, err)}, x1 = MxHalf4{mx_get2(p + 4, g1, tag, err)}, x2 = MxHalf4{mx_get2(p + 256, g2, tag, err)}, x3 = MxHalf4{mx_get2(p + 260, g3, tag, err)};
            } else {
                const float* const p = jn.mx + ((size_t)(b % MXJ_COPIES) * NT + c) * E + 512 * k + 8 * lane;
                const uint4 g0 = mx_vol4(p), g1 = mx_vol4(p + 4), g2 = mx_vol4(p + 256), g3 = mx_vol4(p + 260);
                x0 = mx_get(p, g0, tag, err), x1 = mx_get(p + 4, g1, tag, err), x2 = mx_get(p + 256, g2, tag, err), x3 = mx_get(p + 260, g3, tag, err);
            }
            float back;
            const int at = ((lane & 1) << 5) + (lane >> 1);
            xq[c][k][at] = q8l_xh(x0, x1, back);
            if (lane == 0) xi[c][k][0] = back;
            xq[c][k][at + 16] = q8l_xh(x2, x3, back);
            if (lane == 0) xi[c][k][1] = back;
        }
        if (WIDE) quarter(c0_, 2 * at0, true, qa), quarter(c1_, 2 * at0, true, qb);
        __syncthreads();
        // Rows behind the last full round, when there are few (4,608 rows: 2 or 3 a block): a warp each would multiply for four round trips with all others waiting. So a warp takes a quarter of one of
        // them, before its own, and the four sums meet in shared memory
        __shared__ float lv[NT][5][4];
        if (wi < 4 * rest) {
            const int k = wi & 3;
            half2 f[8];
            q8l_h2(w[0][0].q, f);
            const float d = mx_scale(w[0][0]);
            float q[NP];
#pragma unroll
            for (int c = 0; c < NP; ++c) q[c] = c < NT ? q8l_dot_h(f, xq[c < NT ? c : 0][k][lane], xq[c < NT ? c : 0][k][32 + lane]) * (d * xi[c < NT ? c : 0][k][hf]) : 0.f;
            const float v = sw_sum<NP>(q, lane);
            const int c = lane / (32 / NP);
            if (lane % (32 / NP) == 0 && c < NT) lv[c][wi >> 2][k] = v;
        }
        {
            auto part = [&](auto kk, const Q8Lw (&u)[2], RowSums<NP>& a) {
                const int k = kk;
                half2 f[2][8];
                float d[2];
#pragma unroll
                for (int r = 0; r < 2; ++r) q8l_h2(u[r].q, f[r]), d[r] = mx_scale(u[r]);
#pragma unroll
                for (int c = 0; c < NT; ++c) {
                    const uint4 xa = xq[c][k][lane], xb = xq[c][k][32 + lane];
                    const float s = xi[c][k][hf];
#pragma unroll
                    for (int r = 0; r < 2; ++r) a.v[r * NP + c] = fmaf(q8l_dot_h(f[r], xa, xb) * s, d[r], a.v[r * NP + c]);
                }
            };
#pragma unroll 1
            for (int i = 2 * at0; i < full; i += 2 * NWARP) {
                RowSums<NP> a;
#pragma unroll
                for (int c = 0; c < 2 * NP; ++c) a.v[c] = 0.f;
                const int n = i + 2 * NWARP;
                if constexpr (WIDE) {  // two quarters written out, not four: less code
#pragma unroll 1
                    for (int h = 0; h < 4; h += 2) {
                        const int g = h ? n : i, k = h ? 0 : 2;
                        part(h, qa, a);
                        quart(k, g, qa), part(h + 1, qb, a);
                        quart(k + 1, g, qb);
                    }
                } else {
                part(c0_, qa, a);
                quarter(c2_, i, true, qa), part(c1_, qb, a);
                quarter(c3_, i, true, qb), part(c2_, qa, a);
                quarter(c0_, n, true, qa), part(c3_, qb, a);
                quarter(c1_, n, true, qb);
                }
                rs_stage<NP, 16>(a.v, lane);
                float v = a.v[0];
#pragma unroll
                for (int o = 8 / NP; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                constexpr int PER = 16 / NP;
                const int it = lane / PER, r = it / NP, c = it % NP;
                if (lane % PER == 0 && c < NT && i + r < full) val[c][i + r] = v;
            }
        }
        // what the convolution needs, a thread a row
        const bool cv = tid < nf && f0 + tid < jn.C;
        const float* const sp = jn.state + f0 + tid;
        const float4 cw = ldf4_if((const float4*)jn.w + f0 + tid, cv);
        float s0 = ldf_if(sp, cv), s1 = ldf_if(sp + jn.C, cv), s2 = ldf_if(sp + 2 * jn.C, cv);
        __syncthreads();
        if (tid < nf) {
            const int row = f0 + tid;
#pragma unroll (WIDE ? 1 : NT)
            for (int c = 0; c < NT; ++c) {
                const float x = tid < full ? val[c][tid] : lv[c][tid - full][0] + lv[c][tid - full][1] + (lv[c][tid - full][2] + lv[c][tid - full][3]);
                if (!cv) {
                    if (row < jn.n1) jn.y[(size_t)c * jn.ldy + row] = x;
                    else if (row < jn.n2) jn.y1[(size_t)c * (jn.n2 - jn.n1) + row - jn.n1] = x;
                    else jn.y2[(size_t)c * (jn.nr - jn.n2) + row - jn.n2] = x;
                    continue;
                }
                float a = 0.f;
                a += s0 * cw.x;
                a += s1 * cw.y;
                a += s2 * cw.z;
                a += x * cw.w;
                jn.out[(size_t)c * jn.C + row] = a / (1.0f + expf(-a));
                if (jn.px) jn.px[(size_t)c * jn.C + row] = x;
                s0 = s1, s1 = s2, s2 = x;
            }
            if (cv && jn.commit) jn.state[row] = s0, jn.state[jn.C + row] = s1, jn.state[2 * jn.C + row] = s2;
        }
    }
}
}  // namespace hct
}  // namespace neo
