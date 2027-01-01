// Project Neo: k_gemmC, the prompt GEMM with few instructions besides the products (NEO_GN_C). Included after gemml.cuh.
//
// What limits k_gemmL is the number of instructions an SM issues: of its time, waiting at the stage barriers is about 3%,
// while 280 instructions per stage and thread are neither products, nor the fp32 flush, nor operand loads. Here:
// - every block is one per SM: 256 threads with 8x8 register tiles. Dense matrices: 128 rows x 128 tokens. Expert
//   matrices: 256 rows x 64 tokens, with the token columns a partial tile does not fill left out 8 at a time;
// - all threads stage the same amount of weights and of activations, so no warp waits for another at the barrier;
// - the operands of the next 4 k are loaded while the second pair of the current 4 is multiplied, and the products of a stage
//   are straight-line code: the compiler waits for every outstanding load at a branch;
// - a stage row carries its scale and min (a token row its activation sum and scale) behind its 32 values: one base
//   address per thread and kind. Rows past M and tokens past the tile compute on row 0 / the first token; the outputs are
//   not stored, so nothing is masked;
// - outputs leave 4 rows per store.
// Arithmetic: the same decoded values, fp16 partial sums, flush periods, fp32 additions and split-K boundaries in the same
// order as k_gemmL (bit-identical outputs).
#pragma once

namespace neo {

template <int T> __host__ __device__ constexpr bool gc_dense() { return ls_type<T>() || T == T_Q8L; }
// K-quant experts in their file layout (the halves of two cards, duo.h): expert tiles; rows of 16-byte aligned blocks
template <int T> __host__ __device__ constexpr bool gc_kq() { return T == T_Q4_K || T == T_Q5_K || T == T_Q6_K; }

// 8 nibbles (value e at bit 4 e) -> 4 fp16 pairs. The byte e0 | e1 << 4 under the exponent byte 0x66 in both halves, masked:
// the bits of 1536 + e0 and 1536 + 16 e1. Times (1, 1/16) minus (1536, 96): exactly (e0, e1).
__device__ __forceinline__ void gc_f4x8(uint32_t w, uint32_t* o) {
    const uint32_t mu = 0x2c003c00u, su = 0xd600e600u;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t u = __byte_perm(w, 0x66666666u, 0x4040 + 0x0101 * p) & 0xfff0ff0fu;
        const half2 h = __hfma2(*(const half2*)&u, *(const half2*)&mu, *(const half2*)&su);
        o[p] = *(const uint32_t*)&h;
    }
}
// 16 5-bit fields of the 80 bits (w0, w1, w2) -> 8 pairs, the same way: 1536 + e0 and 1024 + 32 e1
__device__ __forceinline__ void gc_f5x16(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t* o) {
    const uint32_t mu = 0x28003c00u, su = 0xd000e600u;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int b = 10 * p;
        const uint32_t x = b < 32 ? __funnelshift_r(w0, w1, b & 31) : b < 64 ? __funnelshift_r(w1, w2, b & 31) : (w2 >> (b & 31));
        const uint32_t u = (__byte_perm(x, 0u, 0x1010) & 0x03e0001fu) | 0x64006600u;
        const half2 h = __hfma2(*(const half2*)&u, *(const half2*)&mu, *(const half2*)&su);
        o[p] = *(const uint32_t*)&h;
    }
}

// What a thread loads for one stage (32 values of its row: k = 32 (2 i + ph), half ph of slice i): dense types, the 16 values
// of its half h; expert types, all 32. Everything a stage needs is loaded by that stage's own code, one stage ahead: the
// compiler waits for outstanding loads at every branch, so loads for more than one stage would stall at the loop's end.
// No arithmetic on loaded values here (it would wait for them too).
struct GcRaw {
    uint4 w;  // packed values
    uint4 a;  // scale fields
    uint32_t s;
    uint4 w2, h, h2;  // K-quants: the second 16 bytes, the high bits
};
template <int T>
__device__ __forceinline__ void gc_load(const uint8_t* __restrict__ row, int i, int ph, int h, GcRaw& r) {
    if constexpr (h_type<T>()) {  // the fields of the base type (below) where half.cuh puts them
        constexpr int B = h_base<T>();
        const uint8_t* s = row + 16 * i;
        if constexpr (B == T_2SL) {
            r.w.x = __ldg((const uint32_t*)s + 2 + ph);
            r.w.y = __ldg((const uint32_t*)(ph ? row + 64 + 4 * i : s + 12));
            r.w.z = __ldg((const uint32_t*)s + ph);
            r.s = __ldg((const uint16_t*)(row + 64 + 4 * i) + 1);
        } else {
            const uint2 v = __ldg((const uint2*)s + ph);
            r.w.x = v.x, r.w.y = v.y;
            if constexpr (B == T_3XXL) r.w.z = __ldg((const uint32_t*)(row + 64 + 8 * i) + ph);
            if constexpr (B == T_2XSL) r.s = __ldg((const uint16_t*)(row + 64) + i);
            if constexpr (B == T_I3L8) {
                r.w.z = __ldg((const uint16_t*)(ph ? row + 96 + 2 * i : s + 8));
                r.w.w = __ldg((const uint32_t*)(row + 64 + 8 * i) + ph);  // signs
                r.s = __ldg(row + 104 + i);
            }
        }
        r.a.x = __ldg((const uint16_t*)(row + h_doff<B>()));
    } else if constexpr (T == T_Q8L) {
        const uint8_t* b = row + (i >> 2) * 272;
        r.w = __ldg((const uint4*)(b + 64 * (i & 3) + 32 * ph + 16 * h));
        r.s = __ldg((const uint16_t*)(b + 256) + 2 * (i & 3) + ph);
    } else if constexpr (ls_type<T>()) {
        const int l = i & 31;
        const uint8_t* base = row + (i >> 5) * ls_chunk_bytes<T>();
        constexpr int NW = T == T_Q5L ? 10 : T == T_Q6L ? 12 : 8;
        // Q5L: 80 bits per 16 values, the odd half starts in the middle of word 2
        const uint32_t* wv = (const uint32_t*)base + (ph * (NW / 2) + (T == T_Q6L ? 3 : 2) * h) * 32 + l;
        r.w.x = __ldg(wv);
        r.w.y = __ldg(wv + 32);
        if constexpr (NW > 8) r.w.z = __ldg(wv + 64);
        if constexpr (T == T_Q4L || T == T_Q5L) {
            const uint32_t* sv = (const uint32_t*)base + NW * 32;
            r.s = __ldg(sv + l);
            r.a = __ldg((const uint4*)(sv + (l & ~3)));
        } else if constexpr (T == T_Q6L) {
            r.s = __ldg((const uint32_t*)base + 12 * 32 + l);
            r.a.x = __ldg((const uint16_t*)(base + 13 * 128) + l / 4);
        } else {
            const uint16_t* aux = (const uint16_t*)(base + 8 * 128);
            const uint2 a4 = __ldg((const uint2*)(aux + (l & ~3)));
            r.s = __ldg(aux + l);
            r.a.x = a4.x, r.a.y = a4.y;
        }
    } else if constexpr (gc_kq<T>()) {
        const int g = i & 3;
        const uint8_t* b = row + (i >> 2) * (T == T_Q6_K ? 210 : T == T_Q5_K ? 176 : 144);
        const uint4* q = (const uint4*)(b + (T == T_Q6_K ? 64 * (g >> 1) + 32 * ph : (T == T_Q5_K ? 48 : 16) + 32 * g));
        r.w = __ldg(q), r.w2 = __ldg(q + 1);
        if constexpr (T != T_Q4_K) {
            const uint4* h = (const uint4*)(b + (T == T_Q6_K ? 128 + 32 * (g >> 1) : 16));
            r.h = __ldg(h), r.h2 = __ldg(h + 1);
        }
        if constexpr (T == T_Q6_K) r.a.x = __ldg((const uint16_t*)(b + 208)), r.a.y = __ldg((const uint32_t*)(b + 192) + g);
        else r.a = __ldg((const uint4*)b);
        r.s = g;
    } else if constexpr (d2_type<T>()) {
        const int l = i & 7;
        const uint8_t* c = row + (i >> 3) * d2_chunk<T>();
        const uint32_t* wv = (const uint32_t*)c + l;
        if constexpr (T == T_2SL) {  // 8 sign bytes in 2 words; 8 10-bit indices from bit 0 of word 2; the scales above them
            r.w.x = __ldg(wv + 16 + 8 * ph);
            r.w.y = __ldg(wv + 24 + 8 * ph);
            r.w.z = __ldg(wv + 8 * ph);
            r.s = __ldg((const uint16_t*)(wv + 32) + 1);
        } else {
            r.w.x = __ldg(wv + 16 * ph);
            r.w.y = __ldg(wv + 16 * ph + 8);
            if constexpr (T == T_3XXL) r.w.z = __ldg(wv + 32 + 8 * ph);
            if constexpr (T == T_2XSL) r.s = __ldg((const uint16_t*)(c + 128) + l);
        }
        r.a.x = __ldg((const uint16_t*)(c + d2_doff<T>()) + (l >> 2));
    } else if constexpr (T == T_IQ1_M) {  // a file type: 8-value indices (11 bits, 3 of them with a shift bit in qh), 4 u16 of scales
        const uint8_t* x = row + (i >> 2) * 56;
        const int ib = 2 * (i & 3) + ph;
        r.w.x = __ldg((const uint32_t*)x + ib);
        r.w.y = __ldg((const uint16_t*)(x + 32) + ib);
        const uint2 sc = __ldg((const uint2*)(x + 48));
        r.a.x = sc.x, r.a.y = sc.y;
        r.s = ib;
    } else {  // I3L, I3L8: 8 9-bit indices from bit 72 ph, so from bit 8 ph of word 2 ph
        constexpr int L = T == T_I3L ? 32 : 8;
        const int l = i % L;
        const uint8_t* c = row + (i / L) * (55 * L / 2);
        const uint32_t* wv = (const uint32_t*)c + l;
        r.w.x = __ldg(wv + 2 * ph * L);
        r.w.y = __ldg(wv + (2 * ph + 1) * L);
        r.w.z = __ldg(ph ? (const uint16_t*)(c + 24 * L) + l : (const uint16_t*)(wv + 2 * L));
        r.w.w = __ldg(wv + (4 + ph) * L);  // signs
        r.s = __ldg(c + 26 * L + l);
        r.a.x = __ldg((const uint16_t*)(c + 27 * L) + l / 4);
    }
}
// dense: the thread's 16 values as fp16 pairs
template <int T>
__device__ __forceinline__ void gc_dec(const uint4& w, int h, uint4& v0, uint4& v1, const uint32_t* __restrict__ xt) {
    uint32_t u[8];
    if constexpr (T == T_Q8L) {
        gn_s8x8(w.x, w.y, u);
        gn_s8x8(w.z, w.w, u + 4);
    } else if constexpr (T == T_Q4L) {
        gc_f4x8(w.x, u);
        gc_f4x8(w.y, u + 4);
    } else if constexpr (T == T_I4L) {  // two values per byte through the table of fp16 pairs
#pragma unroll
        for (int p = 0; p < 8; ++p) u[p] = xt[((p < 4 ? w.x : w.y) >> (8 * (p & 3))) & 255];
    } else if constexpr (T == T_Q5L) {
        const int sh = 16 * h;
        gc_f5x16(__funnelshift_r(w.x, w.y, sh), __funnelshift_r(w.y, w.z, sh), w.z >> sh, u);
    } else {
        gn_f6x16(w.x, w.y, w.z, u);
#pragma unroll
        for (int p = 0; p < 8; ++p) u[p] = gn_upair(u[p] - 0x00200020u);
    }
    v0 = make_uint4(u[0], u[1], u[2], u[3]);
    v1 = make_uint4(u[4], u[5], u[6], u[7]);
}
// dense: what thread half h stores: the scale d (h = 0) or the min m (h = 1); Q6L: the scale of its own 16 values
template <int T>
__device__ __forceinline__ float gc_dm(const GcRaw& r, int ph, int h) {
    if constexpr (T == T_Q8L) return gn_h(r.s);
    else if constexpr (T == T_Q4L || T == T_Q5L) {
        const uint32_t dd = __byte_perm(__byte_perm(r.a.x, r.a.y, 0x0073), __byte_perm(r.a.z, r.a.w, 0x0073), 0x5410);
        return gn_h(dd >> (16 * h)) * (uint8_t)((r.s >> (12 * ph + 6 * h)) & 63);
    } else if constexpr (T == T_Q6L) {
        return gn_h(r.a.x) * (int8_t)(r.s >> (8 * (2 * ph + h)));
    } else {
        const uint32_t dbits = ((r.a.x >> 12) & 0xF) | ((r.a.x >> 28) << 4) | (((r.a.y >> 12) & 0xF) << 8) | ((r.a.y >> 28) << 12);
        return gn_h(dbits) * ((int)((r.s >> (6 * ph)) & 63) - 32);
    }
}
template <bool A16>
__device__ __forceinline__ void gc_store(char* p, const uint4& v) {
    if constexpr (A16) {
        *(uint4*)p = v;
    } else {
        ((uint2*)p)[0] = make_uint2(v.x, v.y);
        ((uint2*)p)[1] = make_uint2(v.z, v.w);
    }
}
// D2L tables, smaller than gl_tab_load's: the fp16 values of 2 codes per entry (16 entries) instead of 4 (256)
template <int T> __host__ __device__ constexpr int gc_tab_words() {
    return T == T_IQ1_M ? 1 : gl_g2<T>() ? qtab_grid_words<T>() / 4 + 16 + 32 + (T == T_2SL ? 0 : 32) : gl_tab_words<T>();
}
template <int T>
__device__ __forceinline__ GlTab gc_tab_load(uint32_t* sm) {
    if constexpr (!gl_g2<T>()) return gl_tab_load<T>(sm);
    GlTab tb;
    constexpr int N = qtab_grid_words<T>() / 2;  // grid entries of 8 values
    const int tid = threadIdx.x;
    const uint2* src = (const uint2*)qtab_grid_src<T>();
    for (int i = tid; i < N; i += blockDim.x) {
        const uint2 v = __ldg(src + i);
        uint32_t a = (v.x >> 4) & 0x03030303u, b = (v.y >> 4) & 0x03030303u;  // 8, 25, 43 -> 0, 1, 2
        a = (a | (a >> 6) | (a >> 12) | (a >> 18)) & 255;
        b = (b | (b >> 6) | (b >> 12) | (b >> 18)) & 255;
        ((uint16_t*)sm)[i] = (uint16_t)(a | (b << 8));
    }
    auto f = [](int c) { return c == 0 ? 0x4800u : c == 1 ? 0x4E40u : 0x5160u; };  // fp16 8, 25, 43
    if (tid < 16) sm[N / 2 + tid] = f(tid & 3) | (f(tid >> 2) << 16);
    if (tid < 16)  // the fp16 sign bits of 4 values
        ((uint2*)(sm + N / 2 + 16))[tid] = make_uint2(((tid & 1) << 15) | ((uint32_t)(tid & 2) << 30), ((tid & 4) << 13) | ((uint32_t)(tid & 8) << 28));
    if constexpr (T != T_2SL)
        if (tid < 128) ((uint8_t*)(sm + N / 2 + 48))[tid] = ksigns_iq2xs[tid];
    tb.g2 = (const uint16_t*)sm;
    tb.g = sm + N / 2;
    tb.sx = (const uint2*)(sm + N / 2 + 16);
    tb.ks = (const uint8_t*)(sm + N / 2 + 48);
    return tb;
}
// experts: the values 16 hh .. 16 hh + 15 of the stage as fp16 pairs, and their scale
template <int T>
__device__ __forceinline__ void ge_dec(const GcRaw& r, int ph, int hh, uint4& v0, uint4& v1, float& d, const GlTab& tb, const QTab& qt) {
    if constexpr (d2_type<T>()) {
        uint32_t n;  // the 4-bit scale
        if constexpr (T == T_2XXL) n = r.w.y >> 28;
        else if constexpr (T == T_3XXL) n = r.w.z >> 28;
        else n = (r.s >> (8 * ph + 4 * hh)) & 15;
        d = gn_h(r.a.x) * (0.5f + n) * (T == T_3XXL ? 0.5f : 0.25f);
        uint32_t lo = 0, hi = 0;
        if constexpr (T == T_2SL) lo = __funnelshift_r(r.w.x, r.w.y, 8 * ph), hi = r.w.y >> (8 * ph);  // 40 bits
#pragma unroll
        for (int e = 0; e < 2; ++e) {  // groups of 8 values
            const int t = 2 * hh + e;
            uint32_t ix, sg;
            if constexpr (T == T_2XXL) ix = (r.w.x >> (8 * t)) & 255, sg = (r.w.y >> (7 * t)) & 127;
            else if constexpr (T == T_2XSL) {
                const uint32_t w = (hh ? r.w.y : r.w.x) >> (16 * e);
                ix = w & 511, sg = (w >> 9) & 127;
            } else if constexpr (T == T_2SL) {
                ix = (t < 3 ? lo >> (10 * t) : __funnelshift_r(lo, hi, 30)) & 1023, sg = (r.w.z >> (8 * t)) & 255;
            } else ix = (hh ? r.w.y : r.w.x) >> (16 * e), sg = (r.w.z >> (7 * t)) & 127;
            if constexpr (T != T_2SL) sg = tb.ks[sg];
            uint4 v;
            if constexpr (gl_g2<T>()) {
                const uint32_t c = tb.g2[ix];
                const uint2 a = tb.sx[sg & 15], b = tb.sx[sg >> 4];
                v = make_uint4(tb.g[c & 15] ^ a.x, tb.g[(c >> 4) & 15] ^ a.y, tb.g[(c >> 8) & 15] ^ b.x, tb.g[c >> 12] ^ b.y);
            } else {
                v = gn_grid8(tb.g[ix & 255], tb.g[(ix >> 8) & 255], sg);
            }
            if (e) v1 = v;
            else v0 = v;
        }
    } else if constexpr (gc_kq<T>()) {  // d: the scale, or for a type with a min the scale (hh = 0) and the min (hh = 1)
        const int g = r.s;
        const uint4 w = hh ? r.w2 : r.w, h = hh ? r.h2 : r.h;
        const uint32_t ws[4] = {w.x, w.y, w.z, w.w}, hs[4] = {h.x, h.y, h.z, h.w};
        const uint32_t cu = T == T_Q6_K ? 0x66206620u : 0x66006600u;  // 1536, and Q6_K's 32
        uint32_t o[8];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t b;
            if constexpr (T == T_Q4_K) b = (ws[k] >> (4 * ph)) & 0x0f0f0f0fu;
            else if constexpr (T == T_Q5_K) b = ((ws[k] >> (4 * ph)) & 0x0f0f0f0fu) | (((hs[k] >> (2 * g + ph)) & 0x01010101u) << 4);
            else b = ((ws[k] >> (4 * (g & 1))) & 0x0f0f0f0fu) | (((hs[k] >> (4 * (g & 1) + 2 * ph)) & 0x03030303u) << 4);
#pragma unroll
            for (int p = 0; p < 2; ++p) {  // the bits of 1536 + value
                const uint32_t u = __byte_perm(b, 0x66666666u, p ? 0x4342 : 0x4140);
                const half2 f = __hsub2(*(const half2*)&u, *(const half2*)&cu);
                o[2 * k + p] = *(const uint32_t*)&f;
            }
        }
        v0 = make_uint4(o[0], o[1], o[2], o[3]);
        v1 = make_uint4(o[4], o[5], o[6], o[7]);
        if constexpr (T == T_Q6_K) {
            d = gn_h(r.a.x) * (int8_t)(r.a.y >> (8 * (2 * ph + hh)));
        } else {
            const int j = 2 * g + ph;  // 6-bit scale (hh = 0) or min (hh = 1) of 32 values
            const uint32_t u = hh ? r.a.z : r.a.y;
            const uint32_t sc = j < 4 ? (u >> (8 * j)) & 63 : ((r.a.w >> (8 * (j - 4) + 4 * hh)) & 15) | (((u >> (8 * (j - 4) + 6)) & 3) << 4);
            d = gn_h(hh ? r.a.x >> 16 : r.a.x & 0xffff) * sc;
        }
    } else if constexpr (T == T_IQ1_M) {  // as dqi: q = 8 g - 7 or 8 g - 9, g the grid's nibbles; d exact
        const uint32_t a = r.a.x, b = r.a.y, ib16 = 2 * r.s + hh;
        const uint32_t su = ((a >> 12) & 0xf) | ((a >> 24) & 0xf0) | ((b >> 4) & 0xf00) | ((b >> 16) & 0xf000);
        const uint32_t n = ((ib16 & 8 ? b : a) >> ((ib16 & 4) * 4 + 3 * (ib16 & 3))) & 7;
        d = gn_h(su) * (2 * n + 1) * 0.125f;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const uint32_t h = r.w.y >> (8 * hh + 4 * e);
            const uint32_t g = __ldg(iq1s_grid_gpu + (((r.w.x >> (16 * hh + 8 * e)) & 255) | ((h & 7) << 8)));
            const uint32_t cu = h & 8 ? 0x66096609u : 0x66076607u;  // 1536 + 9, 1536 + 7
            uint32_t o[4];
#pragma unroll
            for (int p = 0; p < 4; ++p) {  // 1536 + 8 g in both halves
                const uint32_t t = __byte_perm(g, 0u, p & 1 ? 0x4342 : 0x4140);
                const uint32_t u = ((p < 2 ? t << 3 : t >> 1) & 0x00780078u) | 0x66006600u;
                const half2 f = __hsub2(*(const half2*)&u, *(const half2*)&cu);
                o[p] = *(const uint32_t*)&f;
            }
            if (e) v1 = make_uint4(o[0], o[1], o[2], o[3]);
            else v0 = make_uint4(o[0], o[1], o[2], o[3]);
        }
    } else {
        d = gn_h(r.a.x) * (1 + 2 * ((r.s >> (4 * ph)) & 0xf));
        const uint32_t a = hh ? r.w.y : r.w.x, b = hh ? r.w.z : r.w.y;
        const int sh = 8 * ph + 4 * hh;
        const uint32_t v = __funnelshift_r(a, b, sh), v2 = __funnelshift_r(a, b, sh + 18);  // indices 0-1, 2-3
        uint32_t p[8];
#pragma unroll
        for (int g = 0; g < 4; ++g)
            gn_i3_group(qt.g[((g < 2 ? v : v2) >> (9 * (g & 1))) & 511], r.w.w << (4 * hh + g), p[2 * g], p[2 * g + 1]);
        v0 = make_uint4(p[0], p[1], p[2], p[3]);
        v1 = make_uint4(p[4], p[5], p[6], p[7]);
    }
}

// Expert types with long chunks and K = 2048 (gate and up of T_I3L8, T_3XXL, T_2SL): a chunk's 8 slices share their sectors,
// and what 56 blocks of 256 rows have in use between two slices no longer fits the L2 cache, so loading slice by slice reads
// every sector from memory 8 times. Here N = 4 slices (8 stages) come at a time, and N neighbouring lanes ask for the same
// words of one row together: lane a loads slice a of the N rows, ge_swap hands every lane the N slices of its own row.
template <int N>
struct GeRaw {
    uint32_t w[N][6], p[N / 2], q, d;  // the slices' words; their 16-bit and 8-bit fields; the fp16 scale they share
};
template <int T, int N>
__device__ __forceinline__ void ge_load(const uint8_t* __restrict__ row, size_t rb, int i, GeRaw<N>& r) {
    constexpr bool D2 = d2_type<T>();
    constexpr int L = T == T_I3L ? 32 : 8;
    const int l = i % L, a = threadIdx.x & (N - 1);
    const uint8_t* ch = row + (i / L) * (D2 ? d2_chunk<T>() : 55 * L / 2);
    const uint32_t* wv = (const uint32_t*)ch + l;
    const uint16_t* hv = (const uint16_t*)(ch + (D2 ? 128 : 24 * L)) + l;
#pragma unroll
    for (int j = 0; j < (D2 ? d2_words<T>() : 6); ++j)
#pragma unroll
        for (int n = 0; n < N; ++n)
            r.w[n][j] = __ldg((const uint32_t*)((const uint8_t*)wv + (n - a) * (long)rb) + j * L + a);
    if constexpr (!D2 || T == T_2XSL)
#pragma unroll
        for (int n = 0; n < N / 2; ++n) r.p[n] = __ldg((const uint32_t*)(hv + 2 * n));
    if constexpr (!D2) r.q = __ldg((const uint32_t*)(ch + 26 * L + l));
    r.d = __ldg((const uint16_t*)(ch + (D2 ? d2_doff<T>() : 27 * L)) + (l >> 2));
}
// lane a holds slice a of the N neighbouring rows (w[n]: row n); after it, slice n of its own row
template <int T, int N>
__device__ __forceinline__ void ge_swap(GeRaw<N>& r) {
#pragma unroll
    for (int o = 1; o < N; o <<= 1) {
        const bool odd = threadIdx.x & o;
#pragma unroll
        for (int n = 0; n < N; ++n)
            if (!(n & o))
#pragma unroll
                for (int j = 0; j < (d2_type<T>() ? d2_words<T>() : 6); ++j) {
                    const uint32_t a = r.w[n][j], b = r.w[n + o][j], g = __shfl_xor_sync(0xffffffffu, odd ? a : b, o);
                    r.w[n][j] = odd ? g : a;
                    r.w[n + o][j] = odd ? b : g;
                }
    }
}
template <int T, int N>
__device__ __forceinline__ void ge_next(GeRaw<N>& r) {  // the next slice takes the first one's place
#pragma unroll
    for (int n = 0; n + 1 < N; ++n)
#pragma unroll
        for (int j = 0; j < (d2_type<T>() ? d2_words<T>() : 6); ++j) r.w[n][j] = r.w[n + 1][j];
    r.p[0] = __funnelshift_r(r.p[0], r.p[1], 16);
    r.p[1] >>= 16;
    r.q >>= 8;
}
// what gc_load gives for stage ph of the first slice
template <int T, int N>
__device__ __forceinline__ void ge_stage(const GeRaw<N>& g, int ph, GcRaw& r) {
    const uint32_t* w = g.w[0];
    r.a.x = g.d;
    if constexpr (T == T_2SL) {
        r.w.x = ph ? w[3] : w[2], r.w.y = ph ? w[4] : w[3], r.w.z = ph ? w[1] : w[0], r.s = w[4] >> 16;
    } else if constexpr (d2_type<T>()) {
        r.w.x = ph ? w[2] : w[0], r.w.y = ph ? w[3] : w[1], r.s = g.p[0];
        if constexpr (T == T_3XXL) r.w.z = ph ? w[5] : w[4];
    } else {
        r.w.x = ph ? w[2] : w[0], r.w.y = ph ? w[3] : w[1], r.w.z = ph ? g.p[0] : w[2], r.w.w = ph ? w[5] : w[4], r.s = g.q;
    }
}

// The two fp16 halves of a partial sum, added in fp32. SUM16 (two linked cards, NEO_FP16_READ_PAIR): by one instruction instead of three, which rounds
// the sum to fp16 on the way, as each of the 16 products before it is rounded. No such sum comes near fp16's limit (docs/notes-speed.md)
template <bool SUM16>
__device__ __forceinline__ float gc_add(const half2& v) {
    if constexpr (SUM16) {
        float r;
        asm("{ .reg .f16 l, u, s; mov.b32 {l, u}, %1; add.f16 s, l, u; cvt.f32.f16 %0, s; }" : "=f"(r) : "r"(*(const uint32_t*)&v));
        return r;
    } else return __low2float(v) + __high2float(v);
}

// N = 0: a stage's weights are loaded for that stage alone; 4: GeRaw
template <int T0, int N, bool SUM16>
__global__ void __launch_bounds__(256, 1) k_gemmC(const uint8_t* __restrict__ W, size_t rb, size_t eb, int K, int M,
                                                  const __half* __restrict__ Xh, const float* __restrict__ sinv,
                                                  const float* __restrict__ xs16, const int* __restrict__ xrow,
                                                  float* __restrict__ Y, int ldy, const int* __restrict__ yrow,
                                                  const GTile* __restrict__ tiles, const int* __restrict__ ntiles, int mode,
                                                  float* __restrict__ part, size_t pstride, int swapxy) {
    constexpr int T = h_base<T0>();  // a half (half.cuh) differs in gc_load only
    constexpr bool DENSE = gc_dense<T>(), MIN = gh_min<T>();
    constexpr int FL = gn_flush<T>();
    constexpr int BM = DENSE ? 128 : 256, BT = DENSE ? 128 : 64, RM = 8, RT = 8, NTX = BT / RT, NTY = BM / RM;
    // bytes of a stage row: 32 fp16 values, then two floats: (d, m or the second d) / (sum, scale). 80 keeps 16-byte stores;
    // a block may use 48 KB of shared memory, which 256 + 64 rows of 72 bytes leave 3 KB of for the tables.
    constexpr int RB = 72;
    constexpr int XO = BM * RB, SB = (BM + BT) * RB;
    constexpr bool NOTAB = DENSE || gc_kq<T>();
    static_assert(2 * SB + (NOTAB ? (T == T_I4L ? 1024 : 4) : gc_tab_words<T>() * 4) <= 48 * 1024, "shared memory");
    static_assert(NTX * NTY == 256 && !(MIN && FL == 16), "tile");
    int tix = swapxy ? blockIdx.x : blockIdx.y, rix = swapxy ? blockIdx.y : blockIdx.x;
    if (swapxy > 1) {
        // dense: groups of swapxy token tiles, whose activations stay in the L2 cache while all row tiles go over them
        const int nt = gridDim.x, nr = gridDim.y, full = nt / swapxy, id = blockIdx.y * nt + blockIdx.x, g = min(id / (swapxy * nr), full);
        const int w = g < full ? swapxy : nt - full * swapxy, o = id - g * swapxy * nr;
        rix = o / w, tix = g * swapxy + o % w;
    }
    if (tix >= *ntiles) return;
    const GTile tl = tiles[tix];
    const int m0 = rix * BM;
    __shared__ __align__(16) char sm[2 * SB];
    __shared__ __align__(16) uint32_t tabs[NOTAB ? 1 : gc_tab_words<T>()];
    __shared__ uint32_t i4t[T == T_I4L ? 256 : 1];
    const int tid = threadIdx.x;
    QTab tb;
    GlTab tg;
    if constexpr (d2_type<T>()) tg = gc_tab_load<T>(tabs);
    else if constexpr (!NOTAB && T != T_IQ1_M) tb = qtab_load<T>(tabs);
    if constexpr (T == T_I4L) i4t[tid] = gn_pair(kvalues_iq4nl[tid & 15], kvalues_iq4nl[tid >> 4]);
    const int tx = tid % NTX, ty = tid / NTX;
    half2 ah[RM][RT];
    float acc[RM][RT];
#pragma unroll
    for (int i = 0; i < RM; ++i)
#pragma unroll
        for (int j = 0; j < RT; ++j) acc[i][j] = 0.f;
    // staging: a weight row per 2 threads (dense) or 1; an activation row per 2 threads or 4
    const int wrow = tid % BM, wh = tid / BM;
    const uint8_t* wr = W + (size_t)tl.e * eb + (size_t)(m0 + wrow < M ? m0 + wrow : 0) * rb;
    constexpr int XT = 256 / BT, XN = 4 / XT;  // threads per token row, 8-value units per thread
    const int xtok = tid / XT, xp = tid % XT;
    const int xi = tl.start + (xtok < tl.cnt ? xtok : 0), xrr = xrow ? xrow[xi] : xi;
    const __half* xsl = Xh + (size_t)xrr * K + xp * XN * 8;
    const float* sil = sinv + (size_t)xrr * (K / 256);
    const float* sml = xs16 + (size_t)xrr * (K / 16);
    char* const wst = sm + wrow * RB + 32 * wh;
    char* const wsd = sm + wrow * RB + 64 + 4 * wh;
    char* const xst = sm + XO + xtok * RB + 16 * XN * xp;
    char* const xsd = sm + XO + xtok * RB + 64 + 4 * (xp & 1);
    uint4 xv[XN];
    float2 xsm = make_float2(0.f, 0.f);
    float xsi = 0.f;
    GcRaw raw;
    auto load = [&](int k) {  // everything of the stage k .. k + 31
        const uint4* p = (const uint4*)(xsl + k);
#pragma unroll
        for (int u = 0; u < XN; ++u) xv[u] = __ldg(p + u);
        if constexpr (MIN) xsm = __ldg((const float2*)(sml + (k >> 4)));
        xsi = __ldg(sil + (k >> 8));
        if constexpr (N == 0) gc_load<T0>(wr, k >> 6, (k >> 5) & 1, wh, raw);
    };
    constexpr int NS = N ? 2 * N : 1;  // stages per load
    constexpr int NL = 4;
    static_assert(N == 0 || (N == NL && !DENSE), "slices per load");
    GeRaw<NL> win;
    auto put = [&](int k, int bo) {  // decoded and stored into the buffer at bo
        const int ph = (k >> 5) & 1;
        if constexpr (N > 0) ge_stage<T, NL>(win, ph, raw);
#pragma unroll
        for (int hh = 0; hh < (DENSE ? 1 : 2); ++hh) {
            uint4 v0, v1;
            float d;
            if constexpr (DENSE) {
                gc_dec<T>(raw.w, wh, v0, v1, i4t);
                d = gc_dm<T>(raw, ph, wh);
            } else {
                ge_dec<T>(raw, ph, hh, v0, v1, d, tg, tb);
            }
            gc_store<false>(wst + bo + 32 * hh, v0);
            gc_store<false>(wst + bo + 32 * hh + 16, v1);
            if (DENSE || FL == 16 || gc_kq<T>() || hh == 0) *(float*)(wsd + bo + 4 * hh) = d;
        }
#pragma unroll
        for (int u = 0; u < XN; ++u) gc_store<false>(xst + bo + 16 * u, xv[u]);
        if (!MIN) *(float*)(xsd + bo) = xsi;  // (the sum slot is not read)
        else *(float*)(xsd + bo) = (xp & 1) ? xsi : xsm.x + xsm.y;
    };
    const int kb = (int)((long)K / 128 * blockIdx.z / gridDim.z) * 128, ke = (int)((long)K / 128 * (blockIdx.z + 1) / gridDim.z) * 128;
    load(kb);
    if constexpr (N > 0) ge_load<T, NL>(wr, rb, kb >> 6, win);
    __syncthreads();  // the tables
    if constexpr (N > 0) ge_swap<T, NL>(win);
    put(kb, 0);
    __syncthreads();
    int sb[RT];  // bits of the scale the accumulators of column j are in
#pragma unroll
    for (int j = 0; j < RT; ++j) sb[j] = 0x3f800000;
    // RTE token columns and RME row groups computed (the others hold no tokens / no rows of the matrix)
    auto loop = [&](auto rte, auto rme) {
        constexpr int RTE = decltype(rte)::value, RME = decltype(rme)::value;
        int bo = 0;
        int k = kb;
        do {
#pragma unroll
            for (int part = N ? 0 : 1; part < 2; ++part) {  // the window's stages but the last, then the last one: its own code
                const bool LAST = part == 1;
                int z = LAST ? 1 : NS - 1;
                do {
                    if ((k & 255) == 0 || k == kb)
#pragma unroll
                        for (int j = 0; j < RTE; ++j) {
                            const int nb = __float_as_int(*(const float*)(sm + bo + XO + 68 + RB * (tx + NTX * j)));
                            const float f = __int_as_float(sb[j] - nb + 0x3f800000);  // old scale / new scale, both powers of two
                            sb[j] = nb;
#pragma unroll
                            for (int i = 0; i < RME; ++i) acc[i][j] *= f;
                        }
                    const int kn = k + 32 < ke ? k + 32 : kb;
                    load(kn);
                    if (N > 0 && LAST) ge_load<T, NL>(wr, rb, kn >> 6, win);  // every slice is decoded by now
                    const char *xb = sm + XO + RB * tx + bo, *wb = sm + RB * ty + bo;
                    uint2 xq[RTE], wq[RME];
                    auto ld = [&](int o) {
#pragma unroll
                        for (int j = 0; j < RTE; ++j) xq[j] = *(const uint2*)(xb + NTX * j * RB + o);
#pragma unroll
                        for (int i = 0; i < RME; ++i) wq[i] = *(const uint2*)(wb + NTY * i * RB + o);
                    };
                    auto flush = [&](int h) {
#pragma unroll
                        for (int i = 0; i < RME; ++i) {
                            const float d = *(const float*)(wb + NTY * i * RB + 64 + 4 * h);
#pragma unroll
                            for (int j = 0; j < RTE; ++j) acc[i][j] = fmaf(d, gc_add<SUM16>(ah[i][j]), acc[i][j]);
                        }
                    };
                    // one step of 4 k (two k pairs); FIRST opens a flush period
                    auto step = [&](auto gc) {
                        constexpr int g = decltype(gc)::value;
                        constexpr bool FIRST = g == 0 || (FL == 16 && g == 4);
#pragma unroll
                        for (int i = 0; i < RME; ++i)
#pragma unroll
                            for (int j = 0; j < RTE; ++j) {
                                const half2 w = *(const half2*)&wq[i].x, x = *(const half2*)&xq[j].x;
                                ah[i][j] = FIRST ? __hmul2(w, x) : __hfma2(w, x, ah[i][j]);
                            }
                        uint32_t xy[RTE], wy[RME];
#pragma unroll
                        for (int j = 0; j < RTE; ++j) xy[j] = xq[j].y;
#pragma unroll
                        for (int i = 0; i < RME; ++i) wy[i] = wq[i].y;
                        if (g < 7) ld(8 * g + 8);
#pragma unroll
                        for (int i = 0; i < RME; ++i)
#pragma unroll
                            for (int j = 0; j < RTE; ++j) ah[i][j] = __hfma2(*(const half2*)&wy[i], *(const half2*)&xy[j], ah[i][j]);
                        if (FL == 16 && g == 3) flush(0);
                    };
                    ld(0);
                    step(std::integral_constant<int, 0>{});
                    step(std::integral_constant<int, 1>{});
                    step(std::integral_constant<int, 2>{});
                    step(std::integral_constant<int, 3>{});
                    step(std::integral_constant<int, 4>{});
                    step(std::integral_constant<int, 5>{});
                    step(std::integral_constant<int, 6>{});
                    step(std::integral_constant<int, 7>{});
                    if constexpr (MIN) {
                        float xm[RTE];
#pragma unroll
                        for (int j = 0; j < RTE; ++j) xm[j] = *(const float*)(xb + NTX * j * RB + 64);
#pragma unroll
                        for (int i = 0; i < RME; ++i) {
                            const float2 dm = *(const float2*)(wb + NTY * i * RB + 64);
#pragma unroll
                            for (int j = 0; j < RTE; ++j)
                                acc[i][j] = fmaf(-dm.y, xm[j], fmaf(dm.x, gc_add<SUM16>(ah[i][j]), acc[i][j]));
                        }
                    } else {
                        flush(FL == 16 ? 1 : 0);
                    }
                    bo = SB - bo;
                    if (!LAST)
                        if ((kn & 63) == 0) ge_next<T, NL>(win);
                    if constexpr (N > 0)
                        if (LAST) ge_swap<T, NL>(win);
                    put(kn, bo);
                    __syncthreads();
                    k += 32;
                } while (--z);
            }
        } while (k < ke);
    };
    using R8 = std::integral_constant<int, 8>;
    if constexpr (DENSE) {
        if (T == T_Q8L && M - m0 <= NTY) loop(R8{}, std::integral_constant<int, 1>{});  // hc down_inject: 260 rows
        else if (tl.cnt <= 4 * NTX) loop(std::integral_constant<int, 4>{}, R8{});
        else if (tl.cnt <= 6 * NTX) loop(std::integral_constant<int, 6>{}, R8{});
        else loop(R8{}, R8{});
    } else {
        if (tl.cnt <= 2 * NTX) loop(std::integral_constant<int, 2>{}, R8{});
        else if (tl.cnt <= 3 * NTX) loop(std::integral_constant<int, 3>{}, R8{});
        else if (tl.cnt <= 4 * NTX) loop(std::integral_constant<int, 4>{}, R8{});
        else if (tl.cnt <= 5 * NTX) loop(std::integral_constant<int, 5>{}, R8{});
        else if (tl.cnt <= 6 * NTX) loop(std::integral_constant<int, 6>{}, R8{});
        else if (tl.cnt <= 7 * NTX) loop(std::integral_constant<int, 7>{}, R8{});
        else loop(R8{}, R8{});
    }
#pragma unroll
    for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int i = 0; i < RM; ++i) acc[i][j] *= __int_as_float(sb[j]);
    // outputs through the stage buffers, CT tokens at a time, 4 rows per store
    constexpr int SROW = BM + 4, CT = DENSE ? 64 : 32, RC = CT / NTX;  // RC: register columns per round
    static_assert((size_t)CT * SROW * 4 <= sizeof(sm), "output staging");
    float* const S = (float*)sm;
    float* const dst = gridDim.z > 1 ? part + (size_t)blockIdx.z * pstride : Y;
    const bool add = mode && gridDim.z == 1;
    const bool v4 = (((size_t)dst | ((size_t)ldy * 4)) & 15) == 0;
#pragma unroll
    for (int c = 0; c < BT / CT; ++c) {
        if (c * CT >= tl.cnt) break;
#pragma unroll
        for (int j = 0; j < RC; ++j)
#pragma unroll
            for (int i = 0; i < RM; ++i) S[(tx + NTX * j) * SROW + ty + NTY * i] = acc[i][c * RC + j];
        __syncthreads();
        for (int idx = tid; idx < CT * BM / 4; idx += 256) {
            const int t = idx / (BM / 4), r = 4 * (idx % (BM / 4)), tk = c * CT + t;
            if (tk >= tl.cnt || m0 + r >= M) continue;
            const int yr = yrow ? yrow[tl.start + tk] : tl.start + tk;
            float* d = dst + (size_t)yr * ldy + m0 + r;
            const float4 v = *(const float4*)(S + t * SROW + r);
            if (v4 && !add && m0 + r + 4 <= M) {
                *(float4*)d = v;
            } else {
                const float e[4] = {v.x, v.y, v.z, v.w};
                for (int q = 0; q < 4 && m0 + r + q < M; ++q) d[q] = add ? d[q] + e[q] : e[q];
            }
        }
        __syncthreads();
    }
}

}  // namespace neo
