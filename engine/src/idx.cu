// Project Neo: the QSA indexer (block selection for long context), after llama.cpp's build_qsa_sel and
// llama_memory_hybrid_idx (src/models/qwen4exp.cpp, src/llama-memory-hybrid-idx.cpp, MIT, commit d264076).
// Differences, all at equal or higher precision: llama.cpp caches the raw indexer keys in the K cache type
// (q8_0 here); this engine keeps the raw keys of the open block and the pooled keys in fp32.
#include "ops.h"
#include "util.h"
#include "mrope.cuh"
#include "bscan.cuh"
#include "pkfmt.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <vector>

namespace neo {

namespace {

constexpr int ID = 128;  // indexer head dim

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float bsum128(float v) {  // 128 threads
    __shared__ float sh[4];
    v = wsum(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    return sh[0] + sh[1] + sh[2] + sh[3];
}

// pooled keys: block b in group b / 1024 at pk + (b / 1024) * kst bytes (pkfmt.h). BITS: how they are stored
template <int BITS>
__device__ __forceinline__ const uint8_t* pk_at(const uint8_t* pk, int b, size_t kst) {
    return pk + (size_t)(b >> 10) * kst + (size_t)(b & 1023) * pk_key_bytes(BITS);
}
template <int BITS>
__device__ __forceinline__ float pk_scale(const uint8_t* pk, int b, size_t kst) {
    return BITS == 8 ? *(const float*)(pk + (size_t)(b >> 10) * kst + PK_SCALES + (size_t)(b & 1023) * 4) : 1.f;
}
// values d .. d + 3 (d a multiple of 4) of the key at k, sc its scale
template <int BITS>
__device__ __forceinline__ float4 pk_load4(const uint8_t* k, int d, float sc) {
    if (BITS == 32) return *(const float4*)(k + (size_t)d * 4);
    if (BITS == 16) {
        const uint2 h = *(const uint2*)(k + (size_t)d * 2);
        const float2 x = __half22float2(*(const __half2*)&h.x), y = __half22float2(*(const __half2*)&h.y);
        return make_float4(x.x, x.y, y.x, y.y);
    }
    const char4 c = *(const char4*)(k + d);
    return make_float4((float)c.x * sc, (float)c.y * sc, (float)c.z * sc, (float)c.w * sc);
}
// 128 threads, one value each: the key of block b
template <int BITS>
__device__ __forceinline__ void pk_store(uint8_t* pk, int b, size_t kst, int d, float x) {
    uint8_t* k = (uint8_t*)pk_at<BITS>(pk, b, kst);
    if (BITS == 32) {
        ((float*)k)[d] = x;
    } else if (BITS == 16) {
        ((__half*)k)[d] = __float2half_rn(x);
    } else {  // the largest value becomes 127
        __shared__ float mx[4];
        float m = fabsf(x);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        __syncthreads();
        if ((d & 31) == 0) mx[d >> 5] = m;
        __syncthreads();
        const float sc = fmaxf(fmaxf(mx[0], mx[1]), fmaxf(mx[2], mx[3])) / 127.f;
        ((signed char*)k)[d] = sc > 0.f ? (signed char)rintf(x / sc) : 0;
        if (d == 0) *(float*)&pk[(size_t)(b >> 10) * kst + PK_SCALES + (size_t)(b & 1023) * 4] = sc;
    }
}

// rms-normalize x (one value per thread of 128) times w, then neox rope of the first n_rot dims at pos
__device__ float norm_rope(float x, const float* w, int d, int pos, float eps, float base, int n_rot) {
    __shared__ float buf[ID];
    const float ss = bsum128(x * x);
    x = (x * rsqrtf(ss / ID + eps)) * w[d];
    buf[d] = x;
    __syncthreads();
    const int half = n_rot / 2;
    if (d < n_rot) {
        const int i = d < half ? d : d - half;
        const float theta = (float)pos * powf(powf(base, -2.0f / n_rot), (float)i);
        const float c = cosf(theta), s = sinf(theta);
        const float x0 = buf[i], x1 = buf[i + half];
        x = d < half ? x0 * c - x1 * s : x0 * s + x1 * c;
    }
    __syncthreads();
    return x;
}

// the same, with the position of each pair taken from the token's four (see mrope_pos)
__device__ float norm_rope4(float x, const float* w, int d, const Pos4& p, const int* sect, float eps, float base, int n_rot) {
    __shared__ float buf[ID];
    const float ss = bsum128(x * x);
    x = (x * rsqrtf(ss / ID + eps)) * w[d];
    buf[d] = x;
    __syncthreads();
    const int half = n_rot / 2;
    if (d < n_rot) {
        const int i = d < half ? d : d - half;
        const float theta = (float)mrope_pos(p, i, sect) * powf(powf(base, -2.0f / n_rot), (float)i);
        const float c = cosf(theta), s = sinf(theta);
        const float x0 = buf[i], x1 = buf[i + half];
        x = d < half ? x0 * c - x1 * s : x0 * s + x1 * c;
    }
    __syncthreads();
    return x;
}

template <int BITS>
__global__ void k_idx_pool(const float* __restrict__ kraw, const float* __restrict__ ring, uint8_t* __restrict__ pk, size_t kst,
                           const float* __restrict__ w, const int* __restrict__ dpos, int T, float eps, float base, int n_rot,
                           int max_T, const int* dpos_all, int max_ctx, int s0, int s1, int s2, int s3) {
    const int pos0 = dpos[3 * max_T];  // the sequential position of the window's first token
    const int sect[4] = {s0, s1, s2, s3};
    const int b_hi = (pos0 + T - 4) >= 0 ? (pos0 + T - 4) / 4 : -1;
    const int b = pos0 / 4 + blockIdx.x;
    if (b > b_hi) return;
    const int d = threadIdx.x;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int p = 4 * b + i;
        v[i] = p >= pos0 ? kraw[(size_t)(p - pos0) * ID + d] : ring[(p % 8) * ID + d];
    }
    const float mean = (((v[0] + v[1]) + v[2]) + v[3]) * 0.25f;
    // A pooled key is rotated to the M-RoPE position of its first member, cell 4*b (llama.cpp: planes t, y, x, t of that
    // cell). Text-only all of them are 4*b, which is exactly what this did before M-RoPE.
    const int f = 4 * b;
    const Pos4 p4{dpos_all[f], dpos_all[max_ctx + f], dpos_all[2 * max_ctx + f], f};
    pk_store<BITS>(pk, b, kst, d, norm_rope4(mean, w, d, p4, sect, eps, base, n_rot));
}

__global__ void k_idx_ring(const float* __restrict__ kraw, float* __restrict__ ring, const int* __restrict__ dpos, int T, int max_T) {
    const int pos0 = dpos[3 * max_T];
    const int d = threadIdx.x;
    for (int p = max(pos0, pos0 + T - 8); p < pos0 + T; ++p) ring[(p % 8) * ID + d] = kraw[(size_t)(p - pos0) * ID + d];
}

__global__ void k_idx_q(float* __restrict__ q, const float* __restrict__ w, const int* __restrict__ dpos, float eps, float base, int n_rot,
                        int max_T, int s0, int s1, int s2, int s3) {
    const int t = blockIdx.x, h = blockIdx.y, heads = gridDim.y;
    const int d = threadIdx.x;
    const int sect[4] = {s0, s1, s2, s3};
    const Pos4 p4{dpos[t], dpos[max_T + t], dpos[2 * max_T + t], dpos[3 * max_T + t]};
    float* r = q + ((size_t)t * heads + h) * ID;
    const float x = norm_rope4(r[d], w, d, p4, sect, eps, base, n_rot);
    r[d] = x;
}

// score[t][b] = sum_h relu(q_th . pk_b) / sqrt(128), b < nv_t; one warp per (t, b), 4 dims per lane
template <int BITS>
__global__ void k_idx_score(const float* __restrict__ q, const uint8_t* __restrict__ pk, size_t kst, float* __restrict__ sc,
                            const int* __restrict__ dpos, int t1, int heads, int nvmax, int max_T) {
    const int pos0 = dpos[3 * max_T] + t1;
    const int t = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int nv = (pos0 + t + 1) / 4;
    float qv[4][4];
    for (int h = 0; h < heads && h < 4; ++h) {
        const float4 f = *(const float4*)(q + ((size_t)t * heads + h) * ID + lane * 4);
        qv[h][0] = f.x; qv[h][1] = f.y; qv[h][2] = f.z; qv[h][3] = f.w;
    }
    const float wgt = 1.0f / sqrtf((float)ID);
    const int nwarp = gridDim.x * (blockDim.x >> 5);
    for (int b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); b < nv; b += nwarp) {
        const float4 k = pk_load4<BITS>(pk_at<BITS>(pk, b, kst), lane * 4, pk_scale<BITS>(pk, b, kst));
        float s = 0.f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            float dd = qv[h][0] * k.x + qv[h][1] * k.y + qv[h][2] * k.z + qv[h][3] * k.w;
            dd = wsum(dd);
            s += fmaxf(dd, 0.f) * wgt;
        }
        if (lane == 0) sc[(size_t)t * nvmax + b] = s;
    }
}

// Prompt version (windows of 17+ tokens): the same scores as a tiled product, 32 tokens x 4 heads against 128 blocks per
// block of threads, 16 dims per stage, two stage buffers. A thread owns 2 tokens (8 query rows) and 8 blocks. fp32; the
// 128 products of a score are added in dim order instead of as 32 lane sums (a regrouping).
template <int BITS>
__global__ void __launch_bounds__(256, 1) k_idx_score_t(const float* __restrict__ q, const uint8_t* __restrict__ pk, size_t kst,
                                                        float* __restrict__ sc, const int* __restrict__ dpos, int t1, int T,
                                                        int nvmax, int max_T) {
    constexpr int DS = 16, SP = DS + 4, RQ = 8, RK = 8, NX = 16, NY = 16;  // SP: the uint4 of neighbour rows on other banks
    const int pos0 = dpos[3 * max_T] + t1, t0 = blockIdx.y * 32, b0 = blockIdx.x * 128, tid = threadIdx.x;
    if (b0 >= (pos0 + min(T, t0 + 32)) / 4) return;
    __shared__ __align__(16) float Q[2][128][SP], P[2][128][SP];
    const int tx = tid % NX, ty = tid / NX;  // blocks tx + 16 j, query rows 8 ty + i (tokens 2 ty, 2 ty + 1)
    float acc[RQ][RK];
#pragma unroll
    for (int i = 0; i < RQ; ++i)
#pragma unroll
        for (int j = 0; j < RK; ++j) acc[i][j] = 0.f;
    const bool hi = tid >= 128;  // values 8-15 of a stage's 16 dims
    const int row = tid & 127;
    const bool qok = t0 + row / 4 < T, kok = b0 + row < nvmax;
    const float* qs = q + ((size_t)(qok ? t0 * 4 + row : 0)) * ID + 8 * hi;
    const uint8_t* ks = pk_at<BITS>(pk, kok ? b0 + row : 0, kst);
    const float ksc = pk_scale<BITS>(pk, kok ? b0 + row : 0, kst);
    float4 a0, a1, c0, c1;
    auto load = [&](int d) {
        a0 = *(const float4*)(qs + d), a1 = *(const float4*)(qs + d + 4);
        c0 = pk_load4<BITS>(ks, 8 * hi + d, ksc), c1 = pk_load4<BITS>(ks, 8 * hi + d + 4, ksc);
    };
    auto store = [&](int b) {
        *(float4*)&Q[b][row][8 * hi] = a0, *(float4*)&Q[b][row][8 * hi + 4] = a1;
        *(float4*)&P[b][row][8 * hi] = c0, *(float4*)&P[b][row][8 * hi + 4] = c1;
    };
    load(0);
    store(0);
    __syncthreads();
    for (int s = 0; s < ID / DS; ++s) {
        const int b = s & 1;
        load(s + 1 < ID / DS ? (s + 1) * DS : 0);
#pragma unroll
        for (int e = 0; e < DS; e += 2) {
            float2 kv[RK];
#pragma unroll
            for (int j = 0; j < RK; ++j) kv[j] = *(const float2*)&P[b][tx + NX * j][e];
#pragma unroll
            for (int i = 0; i < RQ; ++i) {
                const float2 qv = *(const float2*)&Q[b][RQ * ty + i][e];
#pragma unroll
                for (int j = 0; j < RK; ++j) acc[i][j] = fmaf(qv.x, kv[j].x, acc[i][j]);
#pragma unroll
                for (int j = 0; j < RK; ++j) acc[i][j] = fmaf(qv.y, kv[j].y, acc[i][j]);
            }
        }
        store(b ^ 1);
        __syncthreads();
    }
    const float wgt = 1.0f / sqrtf((float)ID);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int t = t0 + 2 * ty + u, nv = t < T ? (pos0 + t + 1) / 4 : 0;
#pragma unroll
        for (int j = 0; j < RK; ++j) {
            const int b = b0 + tx + NX * j;
            float s = 0.f;
#pragma unroll
            for (int h = 0; h < 4; ++h) s += fmaxf(acc[4 * u + h][j], 0.f) * wgt;
            if (b < nv) sc[(size_t)t * nvmax + b] = s;
        }
    }
}

// The `top` best of n entries (radix select on the non-negative float bits; ties: the lower index first), all 1,024 threads:
// get(i, &u) gives entry i's bits or false, emit(rank, i, u) receives the taken ones, ranks in index order. Returns their count.
template <class G, class E>
__device__ __forceinline__ int select_top(int n, int top, G get, E emit) {
    __shared__ int hist[256];
    __shared__ unsigned sh_prefix;
    __shared__ int sh_rem;
    unsigned prefix = 0, mask = 0;
    int rem = top;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        for (int b = threadIdx.x; b < n; b += blockDim.x) {
            unsigned u;
            if (get(b, &u) && (u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 255], 1);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int cum = 0, dgt = 0;
            for (int d = 255; d >= 0; --d) {
                if (cum + hist[d] >= rem) {
                    dgt = d;
                    break;
                }
                cum += hist[d];
            }
            sh_prefix = prefix | ((unsigned)dgt << shift);
            sh_rem = rem - cum;
        }
        __syncthreads();
        prefix = sh_prefix;
        rem = sh_rem;
        mask |= 255u << shift;
        __syncthreads();
    }
    const unsigned thr = prefix;
    int base = 0, eq_seen = 0;
    for (int b0 = 0; b0 < n; b0 += blockDim.x) {
        const int b = b0 + threadIdx.x;
        unsigned u = 0;
        const bool ok = b < n && get(b, &u);
        const int is_eq = ok && u == thr;
        int eq_tot;
        const int eq_before = bscan(is_eq, &eq_tot);
        const int take = ok && (u > thr || (is_eq && eq_seen + eq_before < rem));
        int tot;
        const int pos = bscan(take, &tot);
        if (take) emit(base + pos, b, u);
        base += tot;
        eq_seen += eq_tot;
    }
    return base;
}

// select_top's result, faster, for n <= 1,024 R entries: all of them stay in registers (select_top reads them again in each of its five
// passes), and a first count over 1,024 even steps of the largest value, which spreads the entries over the counters (select_top's
// first digit, the exponent, puts nearly all in a few, one atomic after the other), leaves a handful for the exact passes.
// get(i) gives entry i's value, >= 0, or -1 for none.
template <int NB>  // the counter in which the rem-th entry from the top lies; rem becomes its rank in there, *in what is in there
__device__ __forceinline__ int find_bin(const int* hist, int& rem, int* in) {
    __shared__ int ws[32], res[3];
    const int tid = threadIdx.x, lane = tid & 31;
    int v = tid < NB ? hist[tid] : 0;
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) ws[tid >> 5] = v;
    __syncthreads();
    if (tid == 0) {
        int cum = 0, w = NB / 32 - 1;
        for (; w > 0 && cum + ws[w] < rem; --w) cum += ws[w];
        int d = 32 * w + 31;
        for (; d > 32 * w && cum + hist[d] < rem; --d) cum += hist[d];
        res[0] = d, res[1] = rem - cum, res[2] = hist[d];
    }
    __syncthreads();
    const int d = res[0];
    rem = res[1], *in = res[2];
    __syncthreads();
    return d;
}
template <int R, class G, class E>
__device__ __forceinline__ int select_top_r(int n, int top, G get, E emit) {
    __shared__ int hist[1024];
    __shared__ float wm[32];
    const int tid = threadIdx.x, lane = tid & 31;
    float v[R], mx = 0.f;
#pragma unroll
    for (int r = 0; r < R; ++r) v[r] = tid + 1024 * r < n ? get(tid + 1024 * r) : -1.f;
#pragma unroll
    for (int r = 0; r < R; ++r) mx = fmaxf(mx, v[r]);
#pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) wm[tid >> 5] = mx;
    hist[tid] = 0;
    __syncthreads();
    mx = wm[lane];
#pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const float sc = mx > 0.f ? fminf(1023.f / mx, 1e38f) : 0.f;  // step(v) never falls as v grows
    auto step = [&](float x) { return min((int)(x * sc), 1023); };
#pragma unroll
    for (int r = 0; r < R; ++r)
        if (v[r] >= 0.f) atomicAdd(&hist[step(v[r])], 1);
    __syncthreads();
    int rem = top, in;
    const int d0 = find_bin<1024>(hist, rem, &in);
    unsigned prefix = 0, mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const unsigned u = __float_as_uint(v[r]);
            if (v[r] >= 0.f && step(v[r]) == d0 && (u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 255], 1);
        }
        __syncthreads();
        prefix |= (unsigned)find_bin<256>(hist, rem, &in) << shift;
        mask |= 255u << shift;
    }
    // everything above the threshold, and of what equals it the first rem in index order
    const float thr = __uint_as_float(prefix);
    const bool ties = in != rem;
    int base = 0, eq_seen = 0;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (1024 * r >= n) break;
        int take = v[r] >= thr;
        if (ties) {
            int eq_tot;
            const int eq_before = bscan(v[r] == thr, &eq_tot);
            take = v[r] > thr || (v[r] == thr && eq_seen + eq_before < rem);
            eq_seen += eq_tot;
        }
        int tot;
        const int pos = bscan(take, &tot);
        if (take) emit(base + pos, tid + 1024 * r, __float_as_uint(v[r]));
        base += tot;
    }
    return base;
}

// the selected blocks' cells ascending, then the tail
__device__ __forceinline__ void put_block(int* cl, int r, int b) {
    cl[4 * r] = 4 * b;
    cl[4 * r + 1] = 4 * b + 1;
    cl[4 * r + 2] = 4 * b + 2;
    cl[4 * r + 3] = 4 * b + 3;
}
__device__ __forceinline__ void put_tail(int* cl, int* ncell, int p, int nv, int top) {
    const int ntail = (p + 1) % 4;
    if (threadIdx.x < ntail) cl[4 * top + threadIdx.x] = 4 * nv + threadIdx.x;
    if (threadIdx.x == 0) *ncell = 4 * top + ntail;
}

// one block per token; sc, cells, ncell start at token t1 of the chunk
__global__ void __launch_bounds__(1024) k_idx_select(const float* __restrict__ sc, int* __restrict__ cells, int* __restrict__ ncell,
                                                     const int* __restrict__ dpos, int t1, int stride, int top, int lmax, int max_T) {
    const int t = blockIdx.x, p = dpos[3 * max_T] + t1 + t, nv = (p + 1) / 4;
    if (nv <= top) {
        if (threadIdx.x == 0) ncell[t] = -1;
        return;
    }
    const float* s = sc + (size_t)t * stride;
    int* cl = cells + (size_t)t * lmax;
    select_top(nv, top, [&](int i, unsigned* u) { *u = __float_as_uint(fmaxf(s[i], 0.f)); return true; },
               [&](int r, int i, unsigned) { put_block(cl, r, i); });
    put_tail(cl, ncell + t, p, nv, top);
}

// k_idx_select with select_top_r
template <int R>
__global__ void __launch_bounds__(1024) k_idx_select_r(const float* __restrict__ sc, int* __restrict__ cells, int* __restrict__ ncell,
                                                       const int* __restrict__ dpos, int t1, int stride, int top, int lmax, int max_T) {
    const int t = blockIdx.x, p = dpos[3 * max_T] + t1 + t, nv = (p + 1) / 4;
    if (nv <= top) {
        if (threadIdx.x == 0) ncell[t] = -1;
        return;
    }
    const float* s = sc + (size_t)t * stride;
    int* cl = cells + (size_t)t * lmax;
    select_top_r<R>(nv, top, [&](int i) { return fmaxf(s[i], 0.f); }, [&](int r, int i, unsigned) { put_block(cl, r, i); });
    put_tail(cl, ncell + t, p, nv, top);
}

// The same selection spread over the card, for decode windows in a long context. Level 1, grid (tiles, T): the best `top` of each
// tile of TS blocks, as (bits, block) pairs in block order, -1 = none. Level 2, one block per token: the best of those. The
// best `top` overall are among their tiles' best, and the lower index still wins ties.
constexpr int TS = 8192;
__global__ void __launch_bounds__(1024) k_idx_sel1(const float* __restrict__ sc, int2* __restrict__ cand, const int* __restrict__ dpos,
                                                   int stride, int top, int max_T) {
    const int g = blockIdx.x, t = blockIdx.y, nv = (dpos[3 * max_T] + t + 1) / 4, n = max(0, min(TS, nv - g * TS));
    const float* s = sc + (size_t)t * stride + g * TS;
    int2* c = cand + ((size_t)t * gridDim.x + g) * top;
    const int k = select_top(n, top, [&](int i, unsigned* u) { *u = __float_as_uint(fmaxf(s[i], 0.f)); return true; },
                             [&](int r, int i, unsigned u) { c[r] = make_int2((int)u, g * TS + i); });
    for (int i = threadIdx.x; i < top; i += 1024)
        if (i >= k) c[i] = make_int2(0, -1);
}
__global__ void __launch_bounds__(1024) k_idx_sel2(const int2* __restrict__ cand, int tiles, int* __restrict__ cells,
                                                   int* __restrict__ ncell, const int* __restrict__ dpos, int top, int lmax, int max_T) {
    const int t = blockIdx.x, p = dpos[3 * max_T] + t, nv = (p + 1) / 4;
    if (nv <= top) {
        if (threadIdx.x == 0) ncell[t] = -1;
        return;
    }
    const int2* c = cand + (size_t)t * tiles * top;
    int* cl = cells + (size_t)t * lmax;
    select_top(tiles * top, top, [&](int i, unsigned* u) { const int2 x = c[i]; *u = (unsigned)x.x; return x.y >= 0; },
               [&](int r, int i, unsigned) { put_block(cl, r, c[i].y); });
    put_tail(cl, ncell + t, p, nv, top);
}

// test: scores on a coarse grid, so that many blocks tie at the cut
__global__ void k_coarse(const float* __restrict__ s, float* __restrict__ o, size_t n, float step) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) o[i] = floorf(s[i] / step) * step;
}

// test (NEO_SEL_CHECK): the one-block selection on the same scores must give the same lists; counts threshold ties
void idx_sel_check(const float* scores, int nv, const int* cl, const int* nc, const int* dpos, int T, int top, int lmax, int max_T, cudaStream_t st) {
    static thread_local int *d = nullptr, *dn = nullptr;
    static thread_local long calls = 0, rows = 0, ties = 0, tied_rows = 0;
    if (!d) {
        CK(cudaMalloc(&d, (size_t)16 * lmax * 4));
        CK(cudaMalloc(&dn, 64));
    }
    k_idx_select<<<T, 1024, 0, st>>>(scores, d, dn, dpos, 0, nv, top, lmax, max_T);
    std::vector<int> a((size_t)T * lmax), b(a.size()), na(T), nb(T);
    std::vector<float> s((size_t)T * nv);
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy(a.data(), cl, a.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b.data(), d, b.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(na.data(), nc, T * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(nb.data(), dn, T * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(s.data(), scores, s.size() * 4, cudaMemcpyDeviceToHost));
    for (int t = 0; t < T; ++t) {
        if (na[t] != nb[t]) throw std::runtime_error("selection check: counts differ");
        if (na[t] < 0) continue;
        for (int i = 0; i < na[t]; ++i)
            if (a[(size_t)t * lmax + i] != b[(size_t)t * lmax + i]) throw std::runtime_error(fmt("selection check: token %d cell %d differs", t, i));
        float lowest = 1e30f;
        for (int i = 0; i < top; ++i) lowest = std::min(lowest, std::max(0.f, s[(size_t)t * nv + a[(size_t)t * lmax + 4 * i] / 4]));
        long in = 0, all = 0;
        for (int i = 0; i < top; ++i) in += std::max(0.f, s[(size_t)t * nv + a[(size_t)t * lmax + 4 * i] / 4]) == lowest;
        const int last = nv - 1;  // blocks every token of the window sees, except the newest few
        for (int i = 0; i < last - 4; ++i) all += std::max(0.f, s[(size_t)t * nv + i]) == lowest;
        ++rows;
        if (all > in) ++tied_rows, ties += all - in;
    }
    if (++calls % 1000 == 0)
        fprintf(stderr, "selection check: %ld calls, %ld token lists identical, %ld of them with ties at the cut (%ld blocks left out)%c", calls, rows, tied_rows, ties, 10);
}

}  // namespace

int pk_bits() {
    static const int bits = [] {
        const int b = env_int("NEO_INDEX_BITS", 32);
        if (b != 32 && b != 16 && b != 8) throw std::runtime_error(fmt("NEO_INDEX_BITS=%d: must be 32, 16 or 8", b));
        return b;
    }();
    return bits;
}
// runs f<BITS> for the process's bits
#define PK_BITS(BITS, ...)                                  \
    switch (pk_bits()) {                                    \
        case 8: { constexpr int BITS = 8; __VA_ARGS__; break; }   \
        case 16: { constexpr int BITS = 16; __VA_ARGS__; break; } \
        default: { constexpr int BITS = 32; __VA_ARGS__; }        \
    }

void idx_pool(const float* kraw, float* ring, uint8_t* pk, size_t kst, const float* k_norm, const int* dpos, int T, float eps,
              float rope_base, int n_rot, int max_T, const int* dpos_all, int max_ctx, const int* sect, cudaStream_t st) {
    // a chunk of T tokens completes at most T/4 + 1 blocks; blocks past the last complete one return at once
    PK_BITS(B, (k_idx_pool<B><<<T / 4 + 1, ID, 0, st>>>(kraw, ring, pk, kst, k_norm, dpos, T, eps, rope_base, n_rot, max_T, dpos_all, max_ctx,
                                                        sect[0], sect[1], sect[2], sect[3])))
    k_idx_ring<<<1, ID, 0, st>>>(kraw, ring, dpos, T, max_T);
}

void idx_select(float* q, const float* q_norm, const uint8_t* pk, size_t kst, float* scores, size_t score_cap, int nvmax, int* cells, int* ncell,
                const int* dpos, int pos0, int T, int heads, int top_blocks, int lmax, float eps, float rope_base, int n_rot,
                int max_T, const int* sect, cudaStream_t st) {
    if (heads != 4) throw std::runtime_error("indexer: 4 heads expected");
    k_idx_q<<<dim3(T, heads), ID, 0, st>>>(q, q_norm, dpos, eps, rope_base, n_rot, max_T, sect[0], sect[1], sect[2], sect[3]);
    const int nv = pos0 >= 0 ? std::min(nvmax, (pos0 + T) / 4 + 1) : nvmax;  // blocks in use: the score rows' length
    const int wb = 8;  // warps per block
    const int gx = std::min(std::max(1, (nv + wb - 1) / wb), 256);
    static const int tiled = env_int("NEO_IDX_T", 1);  // 0 = the one-warp-per-(token, block) kernel for prompts too
    static const int two = env_int("NEO_IDX_SEL2", 2 * TS);  // two-level selection for windows from this many blocks on (0 = off)
    const size_t fit = score_cap / nv;
    const int n = fit >= (size_t)T ? T : (int)(fit / 32 * 32);
    if (n < 1) throw std::runtime_error("indexer: score scratch too small");
    for (int t1 = 0; t1 < T; t1 += n) {
        const int m = std::min(n, T - t1);
        const float* qq = q + (size_t)t1 * heads * ID;
        int *cl = cells + (size_t)t1 * lmax, *nc = ncell + t1;
        if (tiled && T > 16) {
            PK_BITS(B, (k_idx_score_t<B><<<dim3((nv + 127) / 128, (m + 31) / 32), 256, 0, st>>>(qq, pk, kst, scores, dpos, t1, m, nv, max_T)))
        } else {
            PK_BITS(B, (k_idx_score<B><<<dim3(gx, m), wb * 32, 0, st>>>(qq, pk, kst, scores, dpos, t1, heads, nv, max_T)))
        }
        const int tiles = (nv + TS - 1) / TS;
        const size_t so = ((size_t)T * nv + 3) / 4 * 4;
        if (two > 0 && nv >= two && n == T && T <= 16 && so + (size_t)T * tiles * top_blocks * 2 <= score_cap) {
            int2* cand = (int2*)(scores + so);
            k_idx_sel1<<<dim3(tiles, T), 1024, 0, st>>>(scores, cand, dpos, nv, top_blocks, max_T);
            k_idx_sel2<<<T, 1024, 0, st>>>(cand, tiles, cl, nc, dpos, top_blocks, lmax, max_T);
            static const int chk = env_int("NEO_SEL_CHECK", 0);  // test: both selections on the same scores
            if (chk) {
                idx_sel_check(scores, nv, cl, nc, dpos, T, top_blocks, lmax, max_T, st);
                // the same on rounded copies of the scores (3 steps), which tie at the cut nearly always
                static float* co = nullptr;
                static int2* ca = nullptr;
                static int *c2 = nullptr, *n2 = nullptr;
                if (!co) {
                    CK(cudaMalloc(&co, (size_t)16 * nvmax * 4));
                    CK(cudaMalloc(&ca, (size_t)16 * (nvmax / TS + 1) * top_blocks * 8));
                    CK(cudaMalloc(&c2, (size_t)16 * lmax * 4));
                    CK(cudaMalloc(&n2, 64));
                }
                for (float step : {0.01f, 0.25f, 4.f}) {
                    k_coarse<<<256, 256, 0, st>>>(scores, co, (size_t)T * nv, step);
                    k_idx_sel1<<<dim3(tiles, T), 1024, 0, st>>>(co, ca, dpos, nv, top_blocks, max_T);
                    k_idx_sel2<<<T, 1024, 0, st>>>(ca, tiles, c2, n2, dpos, top_blocks, lmax, max_T);
                    idx_sel_check(co, nv, c2, n2, dpos, T, top_blocks, lmax, max_T, st);
                }
            }
        } else {
            static const int reg = env_int("NEO_IDX_REG", 1);  // 0: k_idx_select
            auto pick = [&](const float* sc, int* c, int* n1) {
                if (reg && nv <= 4096) k_idx_select_r<4><<<m, 1024, 0, st>>>(sc, c, n1, dpos, t1, nv, top_blocks, lmax, max_T);
                else if (reg && nv <= 8192) k_idx_select_r<8><<<m, 1024, 0, st>>>(sc, c, n1, dpos, t1, nv, top_blocks, lmax, max_T);
                else if (reg && nv <= 16384) k_idx_select_r<16><<<m, 1024, 0, st>>>(sc, c, n1, dpos, t1, nv, top_blocks, lmax, max_T);
                else k_idx_select<<<m, 1024, 0, st>>>(sc, c, n1, dpos, t1, nv, top_blocks, lmax, max_T);
            };
            pick(scores, cl, nc);
            static const int chk = env_int("NEO_SEL_CHECK", 0);  // test, windows: against k_idx_select, also on rounded scores, which tie at the cut
            if (chk && T <= 16) {
                static thread_local float* co = nullptr;
                static thread_local int *c2 = nullptr, *n2 = nullptr;
                if (!co) {
                    CK(cudaMalloc(&co, (size_t)16 * nvmax * 4));
                    CK(cudaMalloc(&c2, (size_t)16 * lmax * 4));
                    CK(cudaMalloc(&n2, 64));
                }
                idx_sel_check(scores, nv, cl, nc, dpos, T, top_blocks, lmax, max_T, st);
                for (float step : {0.01f, 0.25f, 4.f}) {
                    k_coarse<<<256, 256, 0, st>>>(scores, co, (size_t)T * nv, step);
                    pick(co, c2, n2);
                    idx_sel_check(co, nv, c2, n2, dpos, T, top_blocks, lmax, max_T, st);
                }
            }
        }
    }
}

}  // namespace neo
