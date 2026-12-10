// Project Neo microbenchmark: lane-sliced (LS) weight layouts for the decode kernels, on real tensors of the model.
// usage: bench_ls MODEL.gguf
//
// LS layout: a row is cut into slices of 64 consecutive values; a row chunk of L slices (L = min(32, K/64)) is read
// by L lanes, lane l taking slice l. Each slice's bytes are stored as word regions: word j of slice l at
// chunk + (j*L + l)*4, so every load of the warp is coalesced and a lane gets only its own values. The activations
// of the lane's slice stay in registers. The encodings are lossless re-arrangements of the original blocks, the same
// size (Q5_K: 44 bytes per slice; IQ3_S: 27.5 bytes per slice).
//   Q5L: words 0-9 the 64 5-bit quants densely (value w at bit 5w), word 10 = sc0 | m0<<6 | sc1<<12 | m1<<18 |
//        byte (slice%4) of the super-block's (d, dmin) << 24.
//   I3L: words 0-3 + u16 region H: 16 9-bit grid indices (group j at bit 9j); words 4-5 the sign planes (word 4 bit
//        8k+7-t = sign of value 4t+k, t < 8; word 5 the same for t = 8..15); u8 region: the two 4-bit scales; u16
//        region per 4 slices: d.
// Checks: every value decoded from LS equals the engine's dequantization bit for bit; dots vs the engine kernels.
#ifndef Q5MODE
#define Q5MODE 0
#endif
#ifndef I3MODE
#define I3MODE 0
#endif
#define SOLO_NO_I3L
#include "../src/dequant.cuh"
#include "../src/gguf.h"
#include "../src/matvec.h"
#include "../src/ops.h"
#include "../src/util.h"

#include <algorithm>
#include <cmath>
#include <type_traits>
#include <random>
#include <vector>

using namespace solo;

__device__ __forceinline__ uint32_t ldcg(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t ldcg16(const uint16_t* p) {
    unsigned short v;
    asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t ldcg8(const uint8_t* p) {
    unsigned short v;
    asm volatile("ld.global.cg.u8 %0, [%1];" : "=h"(v) : "l"(p));
    return v & 0xff;
}

constexpr uint32_t MAGICU = 0x4B000000u;
constexpr float MAGICF = 8388608.0f;
// PTX prmt with the sign-replicate bit of the selector (CUDA's __byte_perm ignores that bit)
#define prmt(a, b, sel) ([&] { uint32_t r_; asm("prmt.b32 %0, %1, %2, " #sel ";" : "=r"(r_) : "r"(a), "r"(b)); return r_; }())
// (w & m) | 2^23 as a float, one LOP3 (nvcc otherwise splits it into an AND and an OR with immediates)
__device__ __forceinline__ float mfl(uint32_t w, uint32_t m) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(w), "r"(m), "r"(MAGICU));
    return __uint_as_float(r);
}

// ------------------------------------------------------------------ packing (one thread per (row, slice))
__global__ void k_pack_q5l(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int K, long nrows) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const int ns = K / 64;
    if (t >= nrows * ns) return;
    const long r = t / ns;
    const int i = (int)(t % ns), L = min(32, ns), c = i / L, l = i % L, g = i % 4;
    const size_t rb = (size_t)K / 256 * 176;
    const uint8_t* b = src + r * rb + (size_t)(i / 4) * 176;
    uint32_t q[11] = {0};
    for (int w = 0; w < 64; ++w) {
        const uint32_t v = ((b[48 + 32 * g + w % 32] >> (4 * (w / 32))) & 0xF) | (((b[16 + w % 32] >> (2 * g + w / 32)) & 1) << 4);
        const int bit = 5 * w;
        q[bit / 32] |= v << (bit % 32);
        if (bit % 32 > 27) q[bit / 32 + 1] |= v >> (32 - bit % 32);
    }
    uint8_t sc0, m0, sc1, m1;
    k4_scale_min(2 * g, b + 4, sc0, m0);
    k4_scale_min(2 * g + 1, b + 4, sc1, m1);
    const uint32_t D = sc0 | (m0 << 6) | (sc1 << 12) | (m1 << 18) | ((uint32_t)b[g] << 24);
    uint32_t* base = (uint32_t*)(dst + r * rb + (size_t)c * 44 * L);
    for (int j = 0; j < 10; ++j) base[j * L + l] = q[j];
    base[10 * L + l] = D;
}

__global__ void k_pack_i3l(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int K, long nrows) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const int ns = K / 64;
    if (t >= nrows * ns) return;
    const long r = t / ns;
    const int i = (int)(t % ns), L = min(32, ns), c = i / L, l = i % L, g = i % 4;
    const size_t rb = (size_t)K / 256 * 110;
    const uint8_t* b = src + r * rb + (size_t)(i / 4) * 110;
    const uint8_t *qs = b + 2, *qh = b + 66, *sg = b + 74, *scl = b + 106;
    uint32_t st[5] = {0}, s0 = 0, s1 = 0;
    for (int j = 0; j < 16; ++j) {
        const int ib = 2 * g + j / 8, l2 = j % 8;
        const uint32_t idx = qs[8 * ib + l2] | (((qh[ib] >> l2) & 1) << 8);
        const int bit = 9 * j;
        st[bit / 32] |= idx << (bit % 32);
        if (bit % 32 > 23) st[bit / 32 + 1] |= idx >> (32 - bit % 32);
        for (int k = 0; k < 4; ++k) {
            const uint32_t s = (sg[4 * ib + l2 / 2] >> ((l2 % 2) * 4 + k)) & 1;
            const int t8 = j % 8;
            if (j < 8) s0 |= s << (8 * k + 7 - t8);
            else s1 |= s << (8 * k + 7 - t8);
        }
    }
    uint8_t* base = dst + r * rb + (size_t)c * 55 * L / 2;
    uint32_t* wv = (uint32_t*)base;
    for (int j = 0; j < 4; ++j) wv[j * L + l] = st[j];
    wv[4 * L + l] = s0;
    wv[5 * L + l] = s1;
    ((uint16_t*)(base + 24 * L))[l] = (uint16_t)st[4];
    base[26 * L + l] = scl[g];
    if (g == 0) ((uint16_t*)(base + 27 * L))[l / 4] = *(const uint16_t*)b;
}

// ------------------------------------------------------------------ exact decode of 8 values from LS (checks)
__global__ void k_dq_q5l(const uint8_t* __restrict__ W, int K, float* __restrict__ out) {
    const long r = blockIdx.y;
    const int k8 = blockIdx.x * blockDim.x + threadIdx.x;
    if (k8 >= K / 8) return;
    const int ns = K / 64, L = min(32, ns), i = k8 / 8, c = i / L, l = i % L, g = i % 4;
    const size_t rb = (size_t)K / 256 * 176;
    const uint32_t* base = (const uint32_t*)(W + r * rb + (size_t)c * 44 * L);
    uint32_t q[11];
    for (int j = 0; j < 10; ++j) q[j] = base[j * L + l];
    q[10] = 0;
    uint32_t dd = 0;
    for (int k = 0; k < 4; ++k) dd |= (base[10 * L + (l & ~3) + k] >> 24) << (8 * k);
    const uint32_t D = base[10 * L + l];
    const half2 dm = *(const half2*)&dd;
    for (int e = 0; e < 8; ++e) {
        const int w = (k8 % 8) * 8 + e, bit = 5 * w;
        const uint32_t v = (uint32_t)((((uint64_t)q[bit / 32 + 1] << 32) | q[bit / 32]) >> (bit % 32)) & 31;
        const int sb = w / 32;
        const uint32_t sc = (D >> (12 * sb)) & 63, m = (D >> (12 * sb + 6)) & 63;
        // llama.cpp: d1 = d * sc, m1 = dmin * m, y = d1 * q - m1
        const float d1 = __low2float(dm) * sc, m1 = __high2float(dm) * m;
        out[r * K + 8 * k8 + e] = d1 * v - m1;
    }
}

__global__ void k_dq_i3l(const uint8_t* __restrict__ W, int K, float* __restrict__ out) {
    const long r = blockIdx.y;
    const int k8 = blockIdx.x * blockDim.x + threadIdx.x;
    if (k8 >= K / 8) return;
    const int ns = K / 64, L = min(32, ns), i = k8 / 8, c = i / L, l = i % L;
    const size_t rb = (size_t)K / 256 * 110;
    const uint8_t* base = W + r * rb + (size_t)c * 55 * L / 2;
    const uint32_t* wv = (const uint32_t*)base;
    uint64_t st[3];
    uint32_t sw[6];
    for (int j = 0; j < 4; ++j) sw[j] = wv[j * L + l];
    sw[4] = ((const uint16_t*)(base + 24 * L))[l];
    sw[5] = 0;
    const uint32_t s0 = wv[4 * L + l], s1 = wv[5 * L + l];
    const uint32_t scb = base[26 * L + l];
    const float d = __half2float(((const __half*)(base + 27 * L))[l / 4]);
    (void)st;
    for (int e = 0; e < 8; ++e) {
        const int w = (k8 % 8) * 8 + e, j = w / 4, k = w % 4, bit = 9 * j;
        const uint32_t idx = (uint32_t)((((uint64_t)sw[bit / 32 + 1] << 32) | sw[bit / 32]) >> (bit % 32)) & 511;
        const uint32_t grid = iq3s_grid[idx];
        const uint32_t sgn = ((j < 8 ? s0 : s1) >> (8 * k + 7 - j % 8)) & 1;
        const int sb = w / 32;
        // engine/llama.cpp: d = (float)x->d * (1 + 2*sc); v = d * grid * (+-1)
        const float db = d * (1 + 2 * ((scb >> (4 * sb)) & 0xf));
        out[r * K + 8 * k8 + e] = db * ((grid >> (8 * k)) & 0xff) * (sgn ? -1.f : 1.f);
    }
}

// ------------------------------------------------------------------ Q5L matvec, single column
// x slice of the lane in registers for the warp's lifetime: chunk c fixed per warp. R rows per step; the next step's
// words are loaded into a second register buffer before the current step is computed.
// Denormal decode: (win & (31 << 5k)) read as a float is q * 2^(5k) * 2^-149 exactly; with x scaled by 2^100 the FFMA
// computes q x 2^(5k-49) with the same single rounding as q x (power-of-two scaling is exact for normal results). One
// accumulator per field position k; the sums are scaled back by 2^(49-5k).
__device__ __forceinline__ float q5l_row(const uint32_t (&q)[11], const float* xs, float sx0, float sx1, int lane) {
    const uint32_t D = q[10];
    const uint32_t b = D >> 24;
    const uint32_t o1 = __shfl_xor_sync(0xffffffffu, b, 1);
    const uint32_t p = (lane & 1) ? (o1 | (b << 8)) : (b | (o1 << 8));
    const uint32_t o2 = __shfl_xor_sync(0xffffffffu, p, 2);
    const uint32_t dd = (lane & 2) ? (o2 | (p << 16)) : (p | (o2 << 16));
    const float d = __half2float(__ushort_as_half((unsigned short)(dd & 0xffff)));
    const float dmin = __half2float(__ushort_as_half((unsigned short)(dd >> 16)));
    float s4[2][4] = {};
#pragma unroll
    for (int wi = 0; wi < 16; ++wi) {
        const int bit = 20 * wi, wd = bit / 32, sh = bit % 32;
        const uint32_t win = sh == 0 ? q[wd] : __funnelshift_r(q[wd], wd + 1 < 10 ? q[wd + 1] : 0u, sh);
#pragma unroll
        for (int k = 0; k < 4; ++k)
            s4[wi / 8][k] = fmaf(__uint_as_float(win & (31u << (5 * k))), xs[4 * wi + k], s4[wi / 8][k]);
    }
    float s[2];
#pragma unroll
    for (int h = 0; h < 2; ++h)
        s[h] = (s4[h][0] * 0x1p49f + s4[h][1] * 0x1p44f) + (s4[h][2] * 0x1p39f + s4[h][3] * 0x1p34f);
    const float d1a = d * (float)(D & 63), m1a = dmin * (float)((D >> 6) & 63);
    const float d1b = d * (float)((D >> 12) & 63), m1b = dmin * (float)((D >> 18) & 63);
    return d1a * s[0] - m1a * sx0 + (d1b * s[1] - m1b * sx1);
}

#ifndef Q5MINB
#define Q5MINB 1
#endif
template <int R>
__global__ void __launch_bounds__(128, Q5MINB) k_mv_q5l(const uint8_t* __restrict__ W, int K, int M, const float* __restrict__ x,
                                                float* __restrict__ part) {
    const int lane = threadIdx.x & 31;
    const int nch = K / 2048;
    const int gw = blockIdx.x * 4 + (threadIdx.x >> 5), nw = gridDim.x * 4;
    const int c = gw % nch;
    const size_t rb = (size_t)K / 256 * 176;
    float xs[64];
    {
        const float4* xp = (const float4*)(x + (size_t)c * 2048 + lane * 64);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float4 v = __ldg(xp + i);
            xs[4 * i] = v.x; xs[4 * i + 1] = v.y; xs[4 * i + 2] = v.z; xs[4 * i + 3] = v.w;
        }
    }
    float sx0 = 0.f, sx1 = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        sx0 += xs[i];
        sx1 += xs[32 + i];
    }
#pragma unroll
    for (int i = 0; i < 64; ++i) xs[i] *= 0x1p100f;
    const int stride = nw / nch, ng = (M + R - 1) / R;
    int rg = gw / nch;
    if (rg >= ng) return;
    uint32_t q[2][R][11];
    auto load = [&](uint32_t (&dst)[R][11], int g) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = min(g * R + r, M - 1);
            const uint32_t* base = (const uint32_t*)(W + (size_t)row * rb + (size_t)c * 44 * 32);
#pragma unroll
            for (int j = 0; j < 11; ++j) dst[r][j] = ldcg(base + j * 32 + lane);
        }
    };
    load(q[0], rg);
    while (true) {
#pragma unroll
        for (int ph = 0; ph < 2; ++ph) {
            const int nx = rg + stride;
            if (nx < ng) load(q[ph ^ 1], nx);
#pragma unroll
            for (int r = 0; r < R; ++r) {
#if Q5MODE == 2
                float v = __uint_as_float(q[ph][r][0] ^ q[ph][r][1] ^ q[ph][r][2] ^ q[ph][r][3] ^ q[ph][r][4] ^ q[ph][r][5] ^ q[ph][r][6] ^ q[ph][r][7] ^ q[ph][r][8] ^ q[ph][r][9] ^ q[ph][r][10]) * xs[0];
#else
                float v = q5l_row(q[ph][r], xs, sx0, sx1, lane);
#endif
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                const int row = rg * R + r;
                if (lane == 0 && row < M) part[(size_t)c * M + row] = v;
            }
            rg = nx;
            if (rg >= ng) return;
        }
    }
}

__global__ void k_sum_parts(const float* __restrict__ part, int P, int M, float* __restrict__ y) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= M) return;
    float s = 0.f;
    for (int p = 0; p < P; ++p) s += part[(size_t)p * M + r];
    y[r] = s;
}

// ------------------------------------------------------------------ I3L dot of one slice
__device__ __forceinline__ uint32_t i3_win(const uint32_t (&w)[6], int bit) {  // 32 bits from bit position `bit`
    if (bit < 0) return w[0] << (-bit);
    const int wd = bit / 32, sh = bit % 32;
    return sh == 0 ? w[wd] : __funnelshift_r(w[wd], w[wd + 1], sh);
}

// s0/s1: sums of (+-grid) * x over the slice's two 32-value sub-blocks
__device__ __forceinline__ void i3l_dot(const uint32_t (&w)[6], const uint32_t s0w, const uint32_t s1w,
                                        const uint32_t* __restrict__ gT, const float* xs, float& s0, float& s1) {
    float acc[2][4] = {};
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint32_t off = i3_win(w, 9 * j - 2) & 0x7FCu;
#if I3MODE == 1
        const uint32_t g = off * 0x01010101u;
#else
        const uint32_t g = *(const uint32_t*)((const uint8_t*)gT + off);
#endif
        const uint32_t m = ((j < 8 ? s0w : s1w) << (j % 8)) & 0x80808080u;  // sign of value 4j+k at bit 8k+7
        // byte k of the grid word as the low byte of a denormal, its sign bit as bit 31: +-g 2^-149 exactly
        float* s = acc[j / 8];
        s[0] = fmaf(__uint_as_float(prmt(g, m, 0x4880)), xs[4 * j], s[0]);
        s[1] = fmaf(__uint_as_float(prmt(g, m, 0x5881)), xs[4 * j + 1], s[1]);
        s[2] = fmaf(__uint_as_float(prmt(g, m, 0x6882)), xs[4 * j + 2], s[2]);
        s[3] = fmaf(__uint_as_float(prmt(g, m, 0x7883)), xs[4 * j + 3], s[3]);
    }
    s0 = (acc[0][0] + acc[0][1]) + (acc[0][2] + acc[0][3]);
    s1 = (acc[1][0] + acc[1][1]) + (acc[1][2] + acc[1][3]);
}

struct I3Slice {
    uint32_t w[6];  // w[0..3] index stream, w[4] = H (16 bits), w[5] = 0
    uint32_t s0, s1, sc, d;
};

__device__ __forceinline__ void i3l_load(const uint8_t* __restrict__ chunk, int L, int l, I3Slice& s) {
    const uint32_t* wv = (const uint32_t*)chunk;
#pragma unroll
    for (int j = 0; j < 4; ++j) s.w[j] = ldcg(wv + j * L + l);
    s.s0 = ldcg(wv + 4 * L + l);
    s.s1 = ldcg(wv + 5 * L + l);
    s.w[4] = ldcg16((const uint16_t*)(chunk + 24 * L) + l);
    s.w[5] = 0;
    s.sc = ldcg8(chunk + 26 * L + l);
    s.d = ldcg16((const uint16_t*)(chunk + 27 * L) + l / 4);
}

__device__ __forceinline__ float i3l_slice(const I3Slice& s, const uint32_t* gT, const float* xs) {
    float a = 0.f, b = 0.f;
#if I3MODE == 2
    a = __uint_as_float(s.w[0] ^ s.w[1] ^ s.w[2] ^ s.w[3] ^ s.w[4]) * xs[0];
    b = __uint_as_float(s.s0 ^ s.s1) * xs[1];
#else
    i3l_dot(s.w, s.s0, s.s1, gT, xs, a, b);
#endif
    const float d = __half2float(__ushort_as_half((unsigned short)s.d));
    // d * (1 + 2 sc) as llama.cpp computes the block scale, then the reordered sum
    const float db0 = d * (float)(1 + 2 * (s.sc & 15)), db1 = d * (float)(1 + 2 * (s.sc >> 4));
    return (db0 * a + db1 * b) * 0x1p49f;  // the slices' x are scaled by 2^100
}

__device__ __forceinline__ float siluf(float v) { return v / (1.f + __expf(-v)); }

// gate+up, T tokens x 8 slots, K = 2048 (L = 32): unit = (slot, R rows); h[slot][row] = silu(g) * u
template <int R>
__global__ void __launch_bounds__(128) k_gu_i3l(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu, int M,
                                                const float* __restrict__ x, const int* __restrict__ ids,
                                                float* __restrict__ h, int nslots) {
    __shared__ uint32_t gT[512];
    for (int i = threadIdx.x; i < 512; i += blockDim.x) gT[i] = iq3s_grid[i];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int gw = blockIdx.x * 4 + (threadIdx.x >> 5), nw = gridDim.x * 4;
    const size_t rb = 880;
    const int upr = M / R, nunits = nslots * upr;
    float xs[64];
    int cur_t = -1;
    int u = gw;
    if (u >= nunits) return;
    I3Slice sg[2][R], su[2][R];
    auto load = [&](I3Slice (&a)[R], I3Slice (&b)[R], int uu) {
        const int ts = uu / upr, r0 = (uu % upr) * R;
        const int e = ids[ts];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const size_t ro = ((size_t)e * M + r0 + r) * rb;
            i3l_load(Wg + ro, 32, lane, a[r]);
            i3l_load(Wu + ro, 32, lane, b[r]);
        }
    };
    load(sg[0], su[0], u);
    while (true) {
#pragma unroll
        for (int ph = 0; ph < 2; ++ph) {
            const int nx = u + nw;
            if (nx < nunits) load(sg[ph ^ 1], su[ph ^ 1], nx);
            const int ts = u / upr, r0 = (u % upr) * R, t = ts / 8;
            if (t != cur_t) {
                const float4* xp = (const float4*)(x + (size_t)t * 2048 + lane * 64);
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const float4 v = __ldg(xp + i);
                    xs[4 * i] = v.x * 0x1p100f; xs[4 * i + 1] = v.y * 0x1p100f; xs[4 * i + 2] = v.z * 0x1p100f; xs[4 * i + 3] = v.w * 0x1p100f;
                }
                cur_t = t;
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float g = i3l_slice(sg[ph][r], gT, xs), uu = i3l_slice(su[ph][r], gT, xs);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    g += __shfl_xor_sync(0xffffffffu, g, o);
                    uu += __shfl_xor_sync(0xffffffffu, uu, o);
                }
                if (lane == 0) h[(size_t)ts * M + r0 + r] = siluf(g) * uu;
            }
            u = nx;
            if (u >= nunits) return;
        }
    }
}

// down, K = 512 (L = 8, 4 rows per warp step): unit = (slot, 4R rows); per-slot outputs ys[slot][row]
template <int R>
__global__ void __launch_bounds__(128) k_dn_i3l(const uint8_t* __restrict__ Wd, int M, const float* __restrict__ h,
                                                const int* __restrict__ ids, float* __restrict__ ys, int nslots) {
    __shared__ uint32_t gT[512];
    for (int i = threadIdx.x; i < 512; i += blockDim.x) gT[i] = iq3s_grid[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, q = lane / 8, l = lane % 8;
    const int gw = blockIdx.x * 4 + (threadIdx.x >> 5), nw = gridDim.x * 4;
    const size_t rb = 220;
    const int upr = M / (4 * R), nunits = nslots * upr;
    int u = gw;
    if (u >= nunits) return;
    I3Slice s[2][R];
    auto load = [&](I3Slice (&a)[R], int uu) {
        const int ts = uu / upr, r0 = (uu % upr) * 4 * R;
        const int e = ids[ts];
#pragma unroll
        for (int r = 0; r < R; ++r) i3l_load(Wd + ((size_t)e * M + r0 + 4 * r + q) * rb, 8, l, a[r]);
    };
    load(s[0], u);
    while (true) {
#pragma unroll
        for (int ph = 0; ph < 2; ++ph) {
            const int nx = u + nw;
            if (nx < nunits) load(s[ph ^ 1], nx);
            const int ts = u / upr, r0 = (u % upr) * 4 * R;
            float xs[64];
            const float4* xp = (const float4*)(h + (size_t)ts * 512 + l * 64);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float4 v = __ldg(xp + i);
                xs[4 * i] = v.x * 0x1p100f; xs[4 * i + 1] = v.y * 0x1p100f; xs[4 * i + 2] = v.z * 0x1p100f; xs[4 * i + 3] = v.w * 0x1p100f;
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float v = i3l_slice(s[ph][r], gT, xs);
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                if (l == 0) ys[(size_t)ts * M + r0 + 4 * r + q] = v;
            }
            u = nx;
            if (u >= nunits) return;
        }
    }
}

__global__ void k_combine(const float* __restrict__ ys, const float* __restrict__ w, float* __restrict__ y, int M, int T) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (r >= M) return;
    float a = 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) a += ys[((size_t)t * 8 + s) * M + r] * w[t * 8 + s];
    y[(size_t)t * M + r] = a;
}

// ------------------------------------------------------------------ host
static DW upload(const GTensor& t) {
    uint8_t* d;
    CK(cudaMalloc(&d, t.nbytes + 256));
    CK(cudaMemcpy(d, t.data, t.nbytes, cudaMemcpyHostToDevice));
    DW w;
    w.type = t.type;
    w.K = t.ne[0];
    w.M = t.ne[1];
    w.E = t.ne[2];
    w.d = d;
    w.row_bytes = row_bytes(t.type, t.ne[0]);
    return w;
}

__global__ void k_spin(float* p, int n) {
    float v = threadIdx.x;
    for (int i = 0; i < n; ++i) v = fmaf(v, 1.0000001f, 0.5f);
    if (v == 1.2345f) p[0] = v;
}

template <class F>
static float timeit(F f, int it = 200) {
    for (int i = 0; i < 50; ++i) f();
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a);
    for (int i = 0; i < it; ++i) f();
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms;
    cudaEventElapsedTime(&ms, a, b);
    CK(cudaGetLastError());
    return ms * 1000 / it;
}

static uint8_t* pack(const DW& w, int which) {
    const long rows = w.M * w.E;
    const size_t bytes = rows * w.row_bytes;
    uint8_t* d;
    CK(cudaMalloc(&d, bytes + 256));
    const long n = rows * (w.K / 64);
    if (which == 5) k_pack_q5l<<<(unsigned)((n + 255) / 256), 256>>>(w.d, d, (int)w.K, rows);
    else k_pack_i3l<<<(unsigned)((n + 255) / 256), 256>>>(w.d, d, (int)w.K, rows);
    CK(cudaDeviceSynchronize());
    return d;
}

static void check_exact(const DW& w, const uint8_t* ls, int which, long rows) {
    float *a, *b;
    CK(cudaMalloc(&a, rows * w.K * 4));
    CK(cudaMalloc(&b, rows * w.K * 4));
    dequant_rows(w, 0, rows, a, 0);
    dim3 g((unsigned)((w.K / 8 + 127) / 128), (unsigned)rows);
    if (which == 5) k_dq_q5l<<<g, 128>>>(ls, (int)w.K, b);
    else k_dq_i3l<<<g, 128>>>(ls, (int)w.K, b);
    CK(cudaDeviceSynchronize());
    std::vector<uint32_t> ha(rows * w.K), hb(rows * w.K);
    CK(cudaMemcpy(ha.data(), a, ha.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hb.data(), b, hb.size() * 4, cudaMemcpyDeviceToHost));
    long bad = 0;
    for (size_t i = 0; i < ha.size(); ++i) bad += ha[i] != hb[i];
    printf("  exact check (%ld rows x %lld): %ld values differ\n", rows, (long long)w.K, bad);
    cudaFree(a);
    cudaFree(b);
}

static double maxrel(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        num = std::max(num, (double)std::fabs(a[i] - b[i]));
        den = std::max(den, (double)std::fabs(a[i]));
    }
    return num / den;
}

int main(int argc, char** argv) {
    GGUF g(argv[1]);
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> hx(16 * 8192);
    for (auto& v : hx) v = nd(rng);
    float *x, *y, *y2, *part;
    CK(cudaMalloc(&x, hx.size() * 4));
    CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&y, (size_t)16 * 248320 * 4));
    CK(cudaMalloc(&y2, (size_t)16 * 248320 * 4));
    CK(cudaMalloc(&part, (size_t)16 * 248320 * 4));
    matvec_init();
    {  // bring the clocks up
        const double t0 = now_s();
        while (now_s() - t0 < 3.0) {
            k_spin<<<224, 256>>>(y, 200000);
            CK(cudaDeviceSynchronize());
        }
    }

    // ---- dense Q5_K
    for (const char* nm : {"blk.10.attn_qkv_gate.weight", "blk.10.ssm_out.weight", "blk.12.attn_qkv_gate.weight"}) {
        const GTensor* t = g.tensor(nm);
        if (!t || t->type != T_Q5_K) continue;
        DW w = upload(*t);
        uint8_t* ls = pack(w, 5);
        printf("%s Q5_K K=%lld M=%lld\n", nm, (long long)w.K, (long long)w.M);
        check_exact(w, ls, 5, std::min<long>(w.M, 512));
        const int M = (int)w.M, K = (int)w.K, nch = K / 2048;
        const double bytes = (double)M * w.row_bytes;
        const float te = timeit([&] { matvec(w, x, y, 1, M, 0, 0); });
        printf("  engine k_matvec_p      %7.1f us %6.1f GB/s\n", te, bytes / te / 1e3);
        for (int blocks : {112, 224, 448}) {
            auto run = [&](auto Rc) {
                constexpr int R = decltype(Rc)::value;
                const int bl = blocks / nch * nch;
                const float tl = timeit([&] {
                    k_mv_q5l<R><<<bl, 128>>>(ls, K, M, x, part);
                    if (nch > 1) k_sum_parts<<<(M + 255) / 256, 256>>>(part, nch, M, y2);
                });
                if (nch == 1) CK(cudaMemcpy(y2, part, M * 4, cudaMemcpyDeviceToDevice));
                std::vector<float> a(M), b(M);
                CK(cudaMemcpy(a.data(), y, M * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(b.data(), y2, M * 4, cudaMemcpyDeviceToHost));
                printf("  Q5L R=%d blocks=%3d    %7.1f us %6.1f GB/s  maxdiff/max %.2e\n", R, bl, tl, bytes / tl / 1e3,
                       maxrel(a, b));
            };
            run(std::integral_constant<int, 1>());
            run(std::integral_constant<int, 2>());
            run(std::integral_constant<int, 4>());
        }
        cudaFree((void*)w.d);
        cudaFree(ls);
    }

    // ---- experts IQ3_S
    int il = -1;
    for (int l = 0; l < 41 && il < 0; ++l) {
        const GTensor* t = g.tensor(fmt("blk.%d.ffn_gate_exps.weight", l));
        const GTensor* t2 = g.tensor(fmt("blk.%d.ffn_down_exps.weight", l));
        if (t && t2 && t->type == T_IQ3_S && t2->type == T_IQ3_S) il = l;
    }
    printf("experts: layer %d (IQ3_S gate/up/down)\n", il);
    DW gw = upload(g.need(fmt("blk.%d.ffn_gate_exps.weight", il))), uw = upload(g.need(fmt("blk.%d.ffn_up_exps.weight", il))),
       dw = upload(g.need(fmt("blk.%d.ffn_down_exps.weight", il)));
    uint8_t *gls = pack(gw, 3), *uls = pack(uw, 3), *dls = pack(dw, 3);
    check_exact(gw, gls, 3, 1024);
    check_exact(dw, dls, 3, 4096);
    for (int T : {1, 4}) {
        std::vector<int> ids(T * 8);
        std::vector<float> wts(T * 8);
        for (int t = 0; t < T; ++t) {
            std::vector<int> p(256);
            for (int i = 0; i < 256; ++i) p[i] = i;
            std::shuffle(p.begin(), p.end(), rng);
            for (int k = 0; k < 8; ++k) {
                ids[t * 8 + k] = p[k];
                wts[t * 8 + k] = 0.05f + 0.02f * k;
            }
        }
        int* dids;
        float *dwt, *h, *h2, *ys;
        CK(cudaMalloc(&dids, ids.size() * 4));
        CK(cudaMalloc(&dwt, wts.size() * 4));
        CK(cudaMalloc(&h, T * 8 * 512 * 4));
        CK(cudaMalloc(&h2, T * 8 * 512 * 4));
        CK(cudaMalloc(&ys, T * 8 * 2048 * 4));
        CK(cudaMemcpy(dids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dwt, wts.data(), wts.size() * 4, cudaMemcpyHostToDevice));
        std::vector<int> u(ids);
        std::sort(u.begin(), u.end());
        const int nu = (int)(std::unique(u.begin(), u.end()) - u.begin());
        const double gub = (double)nu * 2 * gw.expert_bytes(), db = (double)nu * dw.expert_bytes();
        const float te1 = timeit([&] { moe_gate_up(gw, uw, x, dids, h, T, 8, 0); });
        printf(" T=%d engine gate+up %7.1f us %6.1f GB/s\n", T, te1, gub / te1 / 1e3);
        for (int blocks : {112, 224, 448}) {
            auto run = [&](auto Rc) {
                constexpr int R = decltype(Rc)::value;
                const float tl = timeit([&] { k_gu_i3l<R><<<blocks, 128>>>(gls, uls, 512, x, dids, h2, T * 8); });
                std::vector<float> a(T * 8 * 512), b(T * 8 * 512);
                CK(cudaMemcpy(a.data(), h, a.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(b.data(), h2, b.size() * 4, cudaMemcpyDeviceToHost));
                printf("   I3L gate+up R=%d blocks=%3d %7.1f us %6.1f GB/s maxdiff/max %.2e\n", R, blocks, tl, gub / tl / 1e3,
                       maxrel(a, b));
            };
            run(std::integral_constant<int, 1>());
            run(std::integral_constant<int, 2>());
        }
        // down, from the engine's h
        const float te2 = timeit([&] { moe_down(dw, h, dids, dwt, y, T, 8, 0); });
        printf(" T=%d engine down    %7.1f us %6.1f GB/s\n", T, te2, db / te2 / 1e3);
        for (int blocks : {112, 224, 448}) {
            auto run = [&](auto Rc) {
                constexpr int R = decltype(Rc)::value;
                const float tl = timeit([&] {
                    k_dn_i3l<R><<<blocks, 128>>>(dls, 2048, h, dids, ys, T * 8);
                    k_combine<<<dim3(8, T), 256>>>(ys, dwt, y2, 2048, T);
                });
                std::vector<float> a(T * 2048), b(T * 2048);
                CK(cudaMemcpy(a.data(), y, a.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(b.data(), y2, b.size() * 4, cudaMemcpyDeviceToHost));
                printf("   I3L down R=%d blocks=%3d    %7.1f us %6.1f GB/s maxdiff/max %.2e\n", R, blocks, tl, db / tl / 1e3,
                       maxrel(a, b));
            };
            run(std::integral_constant<int, 1>());
            run(std::integral_constant<int, 2>());
            run(std::integral_constant<int, 4>());
        }
    }
    return 0;
}
