// Project Neo: k_qsa_attend_c, sparse prompt attention with fewer instructions and shared-memory reads per product
// (NEO_ATTN_C). Used for windows of 17+ tokens with cell lists and the int8 cache; output as k_qsa_attend_s (ops.cu).
//
// k_qsa_attend_s is bound by its shared-memory reads (2 heads x 2 keys, then 4 heads x 2 dims per thread: every product's
// operands are read again for 2 to 4 products) and by nine 2-byte loads per 16 cache values. Here a block is 64 threads, four to
// an SM, for one token and the 8 query heads of one KV head:
// - scores: a thread takes 4 heads x 2 keys of one 32-value block, its query values in registers (128 of them); the 8 partial
//   dots of each score are added by recursive halving, so a thread ends with one score instead of 8 copies of 8;
// - values: a thread keeps 8 heads x 4 output values;
// - cache rows: a thread decodes one 34-byte block of one row, from three 16-byte loads that cover it;
// - the loads of the next tile of 8 keys, and the addresses of the one after, are issued unconditionally before a tile is used
//   (the compiler waits for outstanding loads at every branch).
// Arithmetic: the same products in the same order: per score 8 fma chains over 32 values, added as a binary tree, times the
// scale; the softmax update per 256 keys; acc += p v in key order. Bit-identical to k_qsa_attend_s.
#include "attnc.h"
#include "util.h"

#include <cuda_fp16.h>

namespace neo {
namespace {

constexpr int HD = 256, SC = 256, RB = HD / 32 * 34;  // bytes of a cache row: 8 blocks of an fp16 scale and 32 int8

__device__ __forceinline__ float sel(bool c, float a, float b) { return c ? a : b; }

template <bool S_, int NK = 2>  // NK: K/V heads in the cache: 2, or 1 with the heads halved between two cards (duo.h)
__global__ void __launch_bounds__(64, 4) k_qsa_attend_c(const float* __restrict__ q, KVView kv, float* __restrict__ part,
                                                        const int* __restrict__ dpos, int T, int n_head, float scale,
                                                        const int* __restrict__ cells, const int* __restrict__ ncell, int lmax, int t1) {
    const int kvh = blockIdx.x, c = blockIdx.y, t = t1 + blockIdx.z, tid = threadIdx.x;
    __shared__ __align__(16) float buf[8][HD];  // a tile of 8 K or V rows; block b of 32 values rotated by 4 b values
    __shared__ __align__(16) float S[SC][8];    // scores, then probabilities, [key][head]
    const int nl = ncell[t];  // -1: no list, every cell up to the token's
    const int* cl = cells + (size_t)t * lmax;
    const int pos0 = *dpos;
    const int limit = nl >= 0 ? nl : pos0 + t + 1;
    const int chunk = (pos0 + max(T, 16) + (int)gridDim.y - 1) / (int)gridDim.y;
    const int p0 = c * chunk, p1 = min(limit, p0 + chunk);
    const int hh = tid >> 5, kp = (tid >> 3) & 3, ds = tid & 7, row = tid >> 3;
    const size_t rw = (size_t)t * n_head + kvh * 8;
    float acc[8][4];
#pragma unroll
    for (int h = 0; h < 8; ++h)
#pragma unroll
        for (int d = 0; d < 4; ++d) acc[h][d] = 0.f;
    float M[4], L[4];  // of heads 4 hh .. + 3
#pragma unroll
    for (int h = 0; h < 4; ++h) M[h] = -INFINITY, L[h] = 0.f;

    if (p0 < p1) {
        float4 qr[4][8];
#pragma unroll
        for (int h = 0; h < 4; ++h)
#pragma unroll
            for (int i = 0; i < 8; ++i) qr[h][i] = __ldg((const float4*)(q + (rw + 4 * hh + h) * HD + ds * 32) + i);
        uint32_t rot[8];  // values 4 i .. of block ds in a row of buf
#pragma unroll
        for (int i = 0; i < 8; ++i) rot[i] = (ds * 32 + ((4 * i + 4 * ds) & 31)) * 4;
        // the block of 34 bytes this thread decodes: qs from byte q0 of the row on, in three 16-byte pieces
        const int q0 = 34 * ds + 2, o = q0 & 15, third = ds == 7 ? 0 : 2;  // block 7's values are the row's last two pieces
        const bool o8 = o & 8, o4 = o & 4;
        const int o2 = (o & 2) * 8;
        const int lob = S_ ? kv.lo - kv.lo % kv.ring : 0;

        // row addresses, one load at a time: cell of the list, its slot, the row
        struct Raw {
            uint4 a, b, c;
            uint32_t d;
        };
        auto cell = [&](int k) {  // keys past the end: the last one's row (their scores are not used)
            return __ldg(cl + (nl >= 0 ? min(k + row, p1 - 1) : 0));
        };
        auto listed = [&](int k, int p) { return nl >= 0 ? p : min(k + row, p1 - 1); };  // no list: the cell is the index
        auto slot = [&](int p) { return S_ ? __ldg(kv.slot + (p >> 2)) : 0; };
        auto addr = [&](int p, int s, int val) {
            const uint8_t* b = (const uint8_t*)(val ? kv.v : kv.k);
            long off;
            if (S_) {
                int m = p - lob;
                m = m >= kv.ring ? m - kv.ring : m;
                const bool ring = p >= kv.lo, stg = s & KVS_STAGE;
                const int n = ring ? m >> 2 : (s & ~KVS_STAGE);
                const uint8_t* e = stg ? (val ? kv.sv : kv.sk) : (val ? kv.cv : kv.ck);
                const int st = !ring && !stg ? (int)kv.cstep : NK * KVS_HEAD;  // |cstep| is a block or two
                b = ring ? b : e;
                off = (long)n * st + ((ring ? m : p) & 3) * (NK * RB);
            } else {
                off = (long)p * (NK * RB);
            }
            return b + off + kvh * RB;
        };
        auto load = [&](const uint8_t* r, Raw& w) {
            const uint4* s = (const uint4*)r + (q0 >> 4);
            w.a = __ldg(s);
            w.b = __ldg(s + 1);
            w.c = __ldg(s + third);
            w.d = __ldg((const uint16_t*)(r + q0 - 2));
        };
        // the 32 values times their scale, exact as before: (32768 + u) d - (32768 + 128) d with u = q + 128
        auto store = [&](const Raw& w) {
            const uint32_t x[12] = {w.a.x, w.a.y, w.a.z, w.a.w, w.b.x, w.b.y, w.b.z, w.b.w, w.c.x, w.c.y, w.c.z, w.c.w};
            uint32_t y[10], z[9];
#pragma unroll
            for (int i = 0; i < 10; ++i) y[i] = o8 ? x[i + 2] : x[i];
#pragma unroll
            for (int i = 0; i < 9; ++i) z[i] = o4 ? y[i + 1] : y[i];
            const float d = __half2float(__ushort_as_half((unsigned short)w.d)), e = d * -32896.f;
            char* bp = (char*)buf[row];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t u = __funnelshift_r(z[i], z[i + 1], o2) ^ 0x80808080u;
                *(float4*)(bp + rot[i]) = make_float4(fmaf(__uint_as_float(__byte_perm(u, 0x47000000u, 0x7404)), d, e),
                                                      fmaf(__uint_as_float(__byte_perm(u, 0x47000000u, 0x7414)), d, e),
                                                      fmaf(__uint_as_float(__byte_perm(u, 0x47000000u, 0x7424)), d, e),
                                                      fmaf(__uint_as_float(__byte_perm(u, 0x47000000u, 0x7434)), d, e));
            }
        };
        for (int s0 = p0; s0 < p1; s0 += SC) {
            const int ns = min(SC, p1 - s0);
#pragma unroll 1
            for (int val = 0; val < 2; ++val) {  // K: scores and the softmax update; V: the sums
                // this thread's row of the tiles to come: cell and slot one tile ahead, the cell two ahead
                Raw raw;
                int c0 = cell(s0), c1 = cell(s0 + 8), c2 = cell(s0 + 16);
                c0 = listed(s0, c0), c1 = listed(s0 + 8, c1), c2 = listed(s0 + 16, c2);
                load(addr(c0, slot(c0), val), raw);
                int s1 = slot(c1);
                const int dv = tid >> 3, od = dv * 32 + ((4 * (tid & 7) + 4 * dv) & 31);  // values: this thread's 4 of a row
                int k = 0;
                do {
                    __syncthreads();
                    store(raw);
                    __syncthreads();
                    // everything below is straight-line code up to the next store
                    load(addr(c1, s1, val), raw);
                    const int s2 = slot(c2), c3 = cell(s0 + k + 24);
                    if (val == 0) {
                        const char *a = (const char*)buf[2 * kp], *b = a + HD * 4;
                        float sc[2][4];  // [key][head]
#pragma unroll
                        for (int h = 0; h < 4; ++h) sc[0][h] = sc[1][h] = 0.f;
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float4 u = *(const float4*)(a + rot[i]), v = *(const float4*)(b + rot[i]);
#pragma unroll
                            for (int h = 0; h < 4; ++h) {
                                const float4 w = qr[h][i];
                                sc[0][h] = fmaf(w.w, u.w, fmaf(w.z, u.z, fmaf(w.y, u.y, fmaf(w.x, u.x, sc[0][h]))));
                                sc[1][h] = fmaf(w.w, v.w, fmaf(w.z, v.z, fmaf(w.y, v.y, fmaf(w.x, v.x, sc[1][h]))));
                            }
                        }
                        // recursive halving over the 8 blocks, in the order of the butterfly (1, 2, 4)
                        const bool b0 = ds & 1, b1 = ds & 2, b2 = ds & 4;
                        float e[4], f[2];
#pragma unroll
                        for (int h = 0; h < 4; ++h) {
                            const float g = __shfl_xor_sync(0xffffffffu, sel(b0, sc[0][h], sc[1][h]), 1);
                            e[h] = sel(b0, sc[1][h], sc[0][h]) + g;
                        }
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const float g = __shfl_xor_sync(0xffffffffu, sel(b1, e[h], e[2 + h]), 2);
                            f[h] = sel(b1, e[2 + h], e[h]) + g;
                        }
                        const float g = __shfl_xor_sync(0xffffffffu, sel(b2, f[0], f[1]), 4);
                        const float s = (sel(b2, f[1], f[0]) + g) * scale;
                        const int kk = k + 2 * kp + b0;
                        S[kk][4 * hh + 2 * b1 + b2] = kk < ns ? s : -INFINITY;
                    } else {
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const float4 v = *(const float4*)&buf[j][od];
                            const float4 pa = *(const float4*)&S[k + j][0], pb = *(const float4*)&S[k + j][4];
                            const float p[8] = {pa.x, pa.y, pa.z, pa.w, pb.x, pb.y, pb.z, pb.w};
#pragma unroll
                            for (int h = 0; h < 8; ++h) {
                                acc[h][0] = fmaf(p[h], v.x, acc[h][0]);
                                acc[h][1] = fmaf(p[h], v.y, acc[h][1]);
                                acc[h][2] = fmaf(p[h], v.z, acc[h][2]);
                                acc[h][3] = fmaf(p[h], v.w, acc[h][3]);
                            }
                        }
                    }
                    c1 = c2, s1 = s2, c2 = listed(s0 + k + 24, c3);
                    k += 8;
                } while (k < ns);
                __syncthreads();
                if (val == 0) {  // softmax update, as k_qsa_attend_s: warp hh does heads 4 hh .. + 3, lane l the keys l, l + 32, ..
                    const int lane = tid & 31;
                    float mx[4], ps[4], mn[4], cr[4];
#pragma unroll
                    for (int h = 0; h < 4; ++h) mx[h] = -INFINITY, ps[h] = 0.f;
                    const int nr = (ns + 7) & ~7;
                    for (int j = lane; j < nr; j += 32) {
                        const float4 v = *(const float4*)&S[j][4 * hh];
                        mx[0] = fmaxf(mx[0], v.x), mx[1] = fmaxf(mx[1], v.y), mx[2] = fmaxf(mx[2], v.z), mx[3] = fmaxf(mx[3], v.w);
                    }
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
#pragma unroll
                        for (int r = 16; r > 0; r >>= 1) mx[h] = fmaxf(mx[h], __shfl_xor_sync(0xffffffffu, mx[h], r));
                        mn[h] = fmaxf(M[h], mx[h]);
                    }
                    for (int j = lane; j < nr; j += 32) {
                        float4 v = *(const float4*)&S[j][4 * hh];
                        v.x = expf(v.x - mn[0]), v.y = expf(v.y - mn[1]), v.z = expf(v.z - mn[2]), v.w = expf(v.w - mn[3]);
                        *(float4*)&S[j][4 * hh] = v;
                        ps[0] += v.x, ps[1] += v.y, ps[2] += v.z, ps[3] += v.w;
                    }
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
#pragma unroll
                        for (int r = 16; r > 0; r >>= 1) ps[h] += __shfl_xor_sync(0xffffffffu, ps[h], r);
                        cr[h] = expf(M[h] - mn[h]);
                        L[h] = L[h] * cr[h] + ps[h];
                        M[h] = mn[h];
                    }
                    if (lane == 0) *(float4*)&buf[0][4 * hh] = make_float4(cr[0], cr[1], cr[2], cr[3]);
                    __syncthreads();
                    const float4 ca = *(const float4*)&buf[0][0], cb = *(const float4*)&buf[0][4];
                    const float cc[8] = {ca.x, ca.y, ca.z, ca.w, cb.x, cb.y, cb.z, cb.w};
#pragma unroll
                    for (int h = 0; h < 8; ++h)
#pragma unroll
                        for (int d = 0; d < 4; ++d) acc[h][d] *= cc[h];
                }
            }
        }
    }
    const int nch = gridDim.y;
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        float* o = part + ((rw + h) * nch + c) * (HD + 2);
        o[2 + 4 * tid] = acc[h][0];
        o[3 + 4 * tid] = acc[h][1];
        o[4 + 4 * tid] = acc[h][2];
        o[5 + 4 * tid] = acc[h][3];
    }
    if ((tid & 31) < 4) {
        const int h = tid & 3;
        float* o = part + ((rw + 4 * hh + h) * nch + c) * (HD + 2);
        o[0] = h == 0 ? M[0] : h == 1 ? M[1] : h == 2 ? M[2] : M[3];
        o[1] = h == 0 ? L[0] : h == 1 ? L[1] : h == 2 ? L[2] : L[3];
    }
}

}  // namespace

void qsa_attend_c(const float* q, const KVView& kv, float* part, const int* dpos, int T, int n_head, int n_kv, int nch, float scale,
                  const int* cells, const int* ncell, int lmax, int t1, int t2, cudaStream_t st) {
    const dim3 g(n_kv, nch, t2 - t1);
    if (kv.ring > 0 && n_kv == 1) k_qsa_attend_c<true, 1><<<g, 64, 0, st>>>(q, kv, part, dpos, T, n_head, scale, cells, ncell, lmax, t1);
    else if (kv.ring > 0) k_qsa_attend_c<true><<<g, 64, 0, st>>>(q, kv, part, dpos, T, n_head, scale, cells, ncell, lmax, t1);
    else if (n_kv == 1) k_qsa_attend_c<false, 1><<<g, 64, 0, st>>>(q, kv, part, dpos, T, n_head, scale, cells, ncell, lmax, t1);
    else k_qsa_attend_c<false><<<g, 64, 0, st>>>(q, kv, part, dpos, T, n_head, scale, cells, ncell, lmax, t1);
    CK(cudaGetLastError());
}

}  // namespace neo
