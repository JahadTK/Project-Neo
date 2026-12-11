// Project Neo: the QSA indexer (block selection for long context), after llama.cpp's build_qsa_sel and
// llama_memory_hybrid_idx (src/models/qwen4exp.cpp, src/llama-memory-hybrid-idx.cpp, MIT, commit d264076).
// Differences, all at equal or higher precision: llama.cpp caches the raw indexer keys in the K cache type
// (q8_0 here); this engine keeps the raw keys of the open block and the pooled keys in fp32.
#include "ops.h"
#include "util.h"

namespace solo {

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

__global__ void k_idx_pool(const float* __restrict__ kraw, const float* __restrict__ ring, float* __restrict__ pk,
                           const float* __restrict__ w, const int* __restrict__ dpos, int T, float eps, float base, int n_rot) {
    const int pos0 = *dpos;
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
    pk[(size_t)b * ID + d] = norm_rope(mean, w, d, 4 * b, eps, base, n_rot);
}

__global__ void k_idx_ring(const float* __restrict__ kraw, float* __restrict__ ring, const int* __restrict__ dpos, int T) {
    const int pos0 = *dpos;
    const int d = threadIdx.x;
    for (int p = max(pos0, pos0 + T - 8); p < pos0 + T; ++p) ring[(p % 8) * ID + d] = kraw[(size_t)(p - pos0) * ID + d];
}

__global__ void k_idx_q(float* __restrict__ q, const float* __restrict__ w, const int* __restrict__ dpos, float eps, float base, int n_rot) {
    const int t = blockIdx.x, h = blockIdx.y, heads = gridDim.y;
    const int d = threadIdx.x;
    float* r = q + ((size_t)t * heads + h) * ID;
    const float x = norm_rope(r[d], w, d, *dpos + t, eps, base, n_rot);
    r[d] = x;
}

// score[t][b] = sum_h relu(q_th . pk_b) / sqrt(128), b < nv_t; one warp per (t, b), 4 dims per lane
__global__ void k_idx_score(const float* __restrict__ q, const float* __restrict__ pk, float* __restrict__ sc,
                            const int* __restrict__ dpos, int heads, int nvmax) {
    const int pos0 = *dpos;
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
        const float4 k = *(const float4*)(pk + (size_t)b * ID + lane * 4);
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
__global__ void __launch_bounds__(256, 1) k_idx_score_t(const float* __restrict__ q, const float* __restrict__ pk,
                                                        float* __restrict__ sc, const int* __restrict__ dpos, int T,
                                                        int nvmax) {
    constexpr int DS = 16, SP = DS + 4, RQ = 8, RK = 8, NX = 16, NY = 16;  // SP: the uint4 of neighbour rows on other banks
    const int pos0 = *dpos, t0 = blockIdx.y * 32, b0 = blockIdx.x * 128, tid = threadIdx.x;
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
    const float* ks = pk + (size_t)(kok ? b0 + row : 0) * ID + 8 * hi;
    float4 a0, a1, c0, c1;
    auto load = [&](int d) {
        a0 = *(const float4*)(qs + d), a1 = *(const float4*)(qs + d + 4);
        c0 = *(const float4*)(ks + d), c1 = *(const float4*)(ks + d + 4);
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

// exclusive scan of one int per thread over the block (1024 threads); returns the total in *tot
__device__ int bscan(int v, int* tot) {
    __shared__ int ws[32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    __syncthreads();
    if (lane == 31) ws[w] = x;
    __syncthreads();
    if (w == 0) {
        int z = ws[lane];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, z, o);
            if (lane >= o) z += y;
        }
        ws[lane] = z;
    }
    __syncthreads();
    const int before = (w ? ws[w - 1] : 0) + x - v;
    *tot = ws[31];
    __syncthreads();
    return before;
}

// top `top` blocks of each token by score (radix select on the non-negative float bits; ties: lower block first),
// then the cell list: the selected blocks' cells ascending, then the tail
__global__ void __launch_bounds__(1024) k_idx_select(const float* __restrict__ sc, int* __restrict__ cells,
                                                     int* __restrict__ ncell, const int* __restrict__ dpos, int nvmax, int top, int lmax) {
    const int pos0 = *dpos;
    const int t = blockIdx.x;
    const int p = pos0 + t;
    const int nv = (p + 1) / 4;
    if (nv <= top) {
        if (threadIdx.x == 0) ncell[t] = -1;
        return;
    }
    const float* s = sc + (size_t)t * nvmax;
    __shared__ int hist[256];
    __shared__ unsigned sh_prefix;
    __shared__ int sh_rem;
    unsigned prefix = 0, mask = 0;
    int rem = top;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        for (int b = threadIdx.x; b < nv; b += blockDim.x) {
            const unsigned u = __float_as_uint(fmaxf(s[b], 0.f));
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 255], 1);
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
    int* cl = cells + (size_t)t * lmax;
    int base = 0, eq_seen = 0;
    for (int b0 = 0; b0 < nv; b0 += blockDim.x) {
        const int b = b0 + threadIdx.x;
        const unsigned u = b < nv ? __float_as_uint(fmaxf(s[b], 0.f)) : 0u;
        const int is_eq = b < nv && u == thr;
        int eq_tot;
        const int eq_before = bscan(is_eq, &eq_tot);
        const int take = b < nv && (u > thr || (is_eq && eq_seen + eq_before < rem));
        int tot;
        const int pos = bscan(take, &tot);
        if (take) {
            const int o = (base + pos) * 4;
            cl[o] = 4 * b;
            cl[o + 1] = 4 * b + 1;
            cl[o + 2] = 4 * b + 2;
            cl[o + 3] = 4 * b + 3;
        }
        base += tot;
        eq_seen += eq_tot;
    }
    const int ntail = (p + 1) % 4;
    if (threadIdx.x < ntail) cl[4 * top + threadIdx.x] = 4 * nv + threadIdx.x;
    if (threadIdx.x == 0) ncell[t] = 4 * top + ntail;
}

}  // namespace

void idx_pool(const float* kraw, float* ring, float* pk, const float* k_norm, const int* dpos, int T, float eps,
              float rope_base, int n_rot, cudaStream_t st) {
    // a chunk of T tokens completes at most T/4 + 1 blocks; blocks past the last complete one return at once
    k_idx_pool<<<T / 4 + 1, ID, 0, st>>>(kraw, ring, pk, k_norm, dpos, T, eps, rope_base, n_rot);
    k_idx_ring<<<1, ID, 0, st>>>(kraw, ring, dpos, T);
}

// nvmax: row stride of scores (blocks of the longest context)
void idx_select(float* q, const float* q_norm, const float* pk, float* scores, int nvmax, int* cells, int* ncell,
                const int* dpos, int T, int heads, int top_blocks, int lmax, float eps, float rope_base, int n_rot,
                cudaStream_t st) {
    if (heads != 4) throw std::runtime_error("indexer: 4 heads expected");
    k_idx_q<<<dim3(T, heads), ID, 0, st>>>(q, q_norm, dpos, eps, rope_base, n_rot);
    const int wb = 8;  // warps per block
    const int gx = std::min(std::max(1, (nvmax + wb - 1) / wb), 256);
    static const int tiled = env_int("SOLO_IDX_T", 1);  // 0 = the one-warp-per-(token, block) kernel for prompts too
    if (tiled && T > 16)
        k_idx_score_t<<<dim3((nvmax + 127) / 128, (T + 31) / 32), 256, 0, st>>>(q, pk, scores, dpos, T, nvmax);
    else
        k_idx_score<<<dim3(gx, T), wb * 32, 0, st>>>(q, pk, scores, dpos, heads, nvmax);
    k_idx_select<<<T, 1024, 0, st>>>(scores, cells, ncell, dpos, nvmax, top_blocks, lmax);
}

}  // namespace solo
