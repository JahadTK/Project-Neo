// Project Neo: I3L, a lane-sliced re-arrangement of IQ3_S expert matrices made at load (same bytes, same values).
//
// A row is cut into slices of 64 values (a quarter super-block); a chunk of L = min(32, K/64) slices is read by L
// lanes, lane l taking slice l (T_I3L: K % 2048 == 0, L = 32; T_I3L8: K = 512, L = 8). Chunk layout (27.5 L bytes):
//   words 0-3 (word j of slice l at chunk + (j L + l) 4) and a u16 at chunk + 24 L + 2 l: the slice's 16 9-bit grid
//   indices, group t (values 4t..4t+3) at bit 9t;
//   words 4-5: sign planes, word 4 bit 8k+7-t = sign of value 4t+k for t < 8, word 5 the same for t = 8..15;
//   byte at chunk + 26 L + l: the two 4-bit scales of the slice's 32-value halves;
//   u16 at chunk + 27 L + 2 (l / 4): the super-block's fp16 d.
// dq8 decodes exactly the values of dq8<T_IQ3_S> (same expression); every row is compared bit for bit at load.
// The decode kernels (ops.cu) read the grid bytes as denormal floats (the sign moved in with a PRMT), times
// activations scaled by 2^100 (2^40 when a slice holds |x| >= 2^27), so they need -ftz=false like ls.cuh.
#pragma once
#ifndef LDW  // how weights are loaded: "" through the SM's own cache, ".cg" past it. A sector (32 bytes) that a warp reads in two halves crosses the chip twice with .cg: experts 72 against 57 us
#define LDW ""
#endif

#if defined(__CUDA_ARCH__) && defined(__USE_FAST_MATH__)
#error "i3l.cuh kernels read grid values as denormals: do not build with --use_fast_math (-ftz=true)"
#endif

namespace neo {

template <> struct QT<T_I3L> { static constexpr int BLK = 256, BYTES = 110; };
template <> struct QT<T_I3L8> { static constexpr int BLK = 256, BYTES = 110; };

template <int L>
__device__ __forceinline__ void i3l_dq8(const uint8_t* __restrict__ row, int sb, int j, float* v) {
    const int i = sb * 4 + j / 8, c = i / L, l = i % L, j8 = j % 8;
    const uint8_t* base = row + (size_t)c * (55 * L / 2);
    const uint32_t* wv = (const uint32_t*)base;
    uint32_t sw[6];
#pragma unroll
    for (int k = 0; k < 4; ++k) sw[k] = wv[k * L + l];
    sw[4] = ((const uint16_t*)(base + 24 * L))[l];
    sw[5] = 0;
    const uint32_t sg = wv[(j8 < 4 ? 4 : 5) * L + l];
    const uint32_t scb = base[26 * L + l];
    const float d = __half2float(((const __half*)(base + 27 * L))[l / 4]) * (1 + 2 * ((scb >> (4 * (j8 / 4))) & 0xf));
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int t = 2 * j8 + h, bit = 9 * t;
        const uint32_t idx = (uint32_t)((((uint64_t)sw[bit / 32 + 1] << 32) | sw[bit / 32]) >> (bit % 32)) & 511;
        const uint32_t gv = __ldg(iq3s_grid + idx);
        const uint8_t* grid = (const uint8_t*)&gv;
#pragma unroll
        for (int k = 0; k < 4; ++k)
            v[4 * h + k] = d * grid[k] * ((sg >> (8 * k + 7 - t % 8)) & 1 ? -1.f : 1.f);
    }
}
template <> __device__ __forceinline__ void dq8<T_I3L>(const uint8_t* __restrict__ row, int sb, int j, float* v) {
    i3l_dq8<32>(row, sb, j, v);
}
template <> __device__ __forceinline__ void dq8<T_I3L8>(const uint8_t* __restrict__ row, int sb, int j, float* v) {
    i3l_dq8<8>(row, sb, j, v);
}

// IQ3_S rows (src) -> I3L rows (dst); one thread per slice
namespace {
__global__ void k_pack_i3l(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int K, long nrows, int l8) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const int ns = K / 64;
    if (t >= nrows * ns) return;
    const long r = t / ns;
    const int i = (int)(t % ns), L = l8 ? 8 : min(32, ns), c = i / L, l = i % L, g = i % 4;
    const size_t rb = (size_t)K / 256 * 110;
    const uint8_t* b = src + r * rb + (size_t)(i / 4) * 110;
    const uint8_t *qs = b + 2, *qh = b + 66, *sg = b + 74, *scl = b + 106;
    uint32_t st[5] = {0, 0, 0, 0, 0}, s0 = 0, s1 = 0;
    for (int j = 0; j < 16; ++j) {
        const int ib = 2 * g + j / 8, l2 = j % 8;
        const uint32_t idx = qs[8 * ib + l2] | (((qh[ib] >> l2) & 1) << 8);
        const int bit = 9 * j;
        st[bit / 32] |= idx << (bit % 32);
        if (bit % 32 > 23) st[bit / 32 + 1] |= idx >> (32 - bit % 32);
        for (int k = 0; k < 4; ++k) {
            const uint32_t s = (sg[4 * ib + l2 / 2] >> ((l2 % 2) * 4 + k)) & 1;
            if (j < 8) s0 |= s << (8 * k + 7 - j % 8);
            else s1 |= s << (8 * k + 7 - j % 8);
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
}  // namespace

// every value of rows [0, nrows): dq8<T_IQ3_S>(a) vs dq8<LT>(b), bit for bit; mismatches counted in *bad
template <int LT>
__global__ void k_check_i3l(const uint8_t* __restrict__ a, const uint8_t* __restrict__ b, int K, long nrows,
                            unsigned* bad) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const int n8 = K / 8;
    if (t >= nrows * n8) return;
    const long r = t / n8;
    const int k8 = (int)(t % n8);
    const size_t rb = (size_t)K / 256 * 110;
    float va[8], vb[8];
    dq8<T_IQ3_S>(a + r * rb, k8 / 32, k8 % 32, va);
    dq8<LT>(b + r * rb, k8 / 32, k8 % 32, vb);
    unsigned n = 0;
#pragma unroll
    for (int e = 0; e < 8; ++e) n += __float_as_uint(va[e]) != __float_as_uint(vb[e]);
    if (n) atomicAdd(bad, n);
}

// ---------------------------------------------------------------- decode kernels' slice dot
__device__ __forceinline__ uint32_t i3l_prmt(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}
__device__ __forceinline__ uint32_t i3_win(const uint32_t (&w)[6], int bit) {  // 32 bits from bit position `bit`
    if (bit < 0) return w[0] << (-bit);
    const int wd = bit / 32, sh = bit % 32;
    return sh == 0 ? w[wd] : __funnelshift_r(w[wd], w[wd + 1], sh);
}

struct I3Slice {
    uint32_t w[6];  // w[0..3] index stream, w[4] = the u16 tail, w[5] = 0
    uint32_t s0, s1, sc, d;
};

__device__ __forceinline__ uint32_t i3_ldcg(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global" LDW ".u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t i3_ldcg16(const uint16_t* p) {
    unsigned short v;
    asm volatile("ld.global" LDW ".u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t i3_ldcg8(const uint8_t* p) {
    unsigned short v;
    asm volatile("ld.global" LDW ".u8 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}

template <int L>
__device__ __forceinline__ void i3l_load(const uint8_t* __restrict__ chunk, int l, I3Slice& s) {
    const uint32_t* wv = (const uint32_t*)chunk;
#pragma unroll
    for (int j = 0; j < 4; ++j) s.w[j] = i3_ldcg(wv + j * L + l);
    s.s0 = i3_ldcg(wv + 4 * L + l);
    s.s1 = i3_ldcg(wv + 5 * L + l);
    s.w[4] = i3_ldcg16((const uint16_t*)(chunk + 24 * L) + l);
    s.w[5] = 0;
    s.sc = i3_ldcg8(chunk + 26 * L + l);
    s.d = i3_ldcg16((const uint16_t*)(chunk + 27 * L) + l / 4);
}

// sum over the slice of value * x, with xs = x * 2^E (E = 100, or 40 if big): each grid byte as the low byte of a
// denormal with its sign at bit 31 (+-g 2^-149 exactly); the slice's two 32-value halves in separate sums, times
// their block scales d (1 + 2 sc) as llama.cpp forms them, then 2^(149 - E) back (exact).
__device__ __forceinline__ float i3l_slice(const I3Slice& s, const uint32_t* __restrict__ gT, const float* xs,
                                           float back) {
    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint32_t off = i3_win(s.w, 9 * j - 2) & 0x7FCu;
        const uint32_t g = *(const uint32_t*)((const uint8_t*)gT + off);
        const uint32_t m = ((j < 8 ? s.s0 : s.s1) << (j % 8)) & 0x80808080u;  // sign of value 4j+k at bit 8k+7
        float* a = acc[j / 8];
        a[0] = fmaf(__uint_as_float(i3l_prmt(g, m, 0x4880)), xs[4 * j], a[0]);
        a[1] = fmaf(__uint_as_float(i3l_prmt(g, m, 0x5881)), xs[4 * j + 1], a[1]);
        a[2] = fmaf(__uint_as_float(i3l_prmt(g, m, 0x6882)), xs[4 * j + 2], a[2]);
        a[3] = fmaf(__uint_as_float(i3l_prmt(g, m, 0x7883)), xs[4 * j + 3], a[3]);
    }
    const float s0 = (acc[0][0] + acc[0][1]) + (acc[0][2] + acc[0][3]);
    const float s1 = (acc[1][0] + acc[1][1]) + (acc[1][2] + acc[1][3]);
    const float d = __half2float(__ushort_as_half((unsigned short)s.d));
    const float db0 = d * (float)(1 + 2 * (s.sc & 15)), db1 = d * (float)(1 + 2 * (s.sc >> 4));
    return (db0 * s0 + db1 * s1) * back;
}

// the lane's 64 activations, scaled by 2^100 (2^40 if any |x| >= 2^27); returns the factor back, 2^49 or 2^109
__device__ __forceinline__ float i3l_x64(const float* __restrict__ p, float* xs) {
    const float4* xp = (const float4*)p;
    float mx = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float4 v = __ldg(xp + i);
        xs[4 * i] = v.x; xs[4 * i + 1] = v.y; xs[4 * i + 2] = v.z; xs[4 * i + 3] = v.w;
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    const bool big = mx >= 0x1p27f;
    const float sc = big ? 0x1p40f : 0x1p100f;
#pragma unroll
    for (int i = 0; i < 64; ++i) xs[i] *= sc;
    return big ? 0x1p109f : 0x1p49f;
}

}  // namespace neo
