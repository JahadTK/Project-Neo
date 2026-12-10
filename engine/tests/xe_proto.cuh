// Project Neo: prototype decode expert kernels (I3L), included by bench_xe.cu.
#pragma once

// slice dot as i3l_slice, written out for the prototypes
__device__ __forceinline__ float xe_slice(const I3Slice& s, const uint32_t* __restrict__ gT, const float* xs) {
    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint32_t off = i3_win(s.w, 9 * j - 2) & 0x7FCu;
        const uint32_t g = *(const uint32_t*)((const uint8_t*)gT + off);
        const uint32_t m = ((j < 8 ? s.s0 : s.s1) << (j % 8)) & 0x80808080u;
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
    return db0 * s0 + db1 * s1;
}

// V1: k_gu_i3l with contiguous unit ranges per warp, tunable rows per unit R, warps per block NW and min blocks
template <int R, int NW, int MINB, int MODE = 0>
__global__ void __launch_bounds__(NW * 32, MINB) k_xgu1(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                                                        size_t rb, int M, const float* __restrict__ x,
                                                        const int* __restrict__ ids, float* __restrict__ h,
                                                        int nslots, int per_warp) {
    __shared__ uint32_t gT[512];
    for (int i = threadIdx.x; i < 512; i += blockDim.x) gT[i] = iq3s_grid[i];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int gw = blockIdx.x * NW + (threadIdx.x >> 5);
    const int upr = M / R, nunits = nslots * upr;
    int u = gw * per_warp;
    const int uend = min(u + per_warp, nunits);
    if (u >= uend) return;
    float xs[64];
    float back = 0.f;
    int cur_t = -1;
    I3Slice sg[2][R], su[2][R];
    auto load = [&](I3Slice (&a)[R], I3Slice (&b)[R], int uu) {
        const int ts = uu / upr, r0 = (uu % upr) * R;
        const int e = ids[ts];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const size_t ro = ((size_t)e * M + r0 + r) * rb;
            if (MODE == 2) {
                const uint32_t z = (uint32_t)(ro * 2654435761u) ^ lane;
#pragma unroll
                for (int k = 0; k < 6; ++k) { a[r].w[k] = z * (k + 3); b[r].w[k] = z * (k + 5); }
                a[r].w[5] = b[r].w[5] = 0;
                a[r].s0 = b[r].s0 = z; a[r].s1 = b[r].s1 = ~z; a[r].sc = b[r].sc = z & 255; a[r].d = b[r].d = 0x3c00;
            } else {
                i3l_load<32>(Wg + ro, lane, a[r]);
                i3l_load<32>(Wu + ro, lane, b[r]);
            }
        }
    };
    load(sg[0], su[0], u);
    while (true) {
#pragma unroll
        for (int ph = 0; ph < 2; ++ph) {
            const int nx = u + 1;
            if (nx < uend) load(sg[ph ^ 1], su[ph ^ 1], nx);
            const int ts = u / upr, r0 = (u % upr) * R, t = ts / 8;
            if (t != cur_t) {
                back = i3l_x64(x + (size_t)t * 2048 + lane * 64, xs);
                cur_t = t;
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float g, uu;
                if (MODE == 1) {
                    uint32_t z = 0, z2 = 0;
#pragma unroll
                    for (int k = 0; k < 6; ++k) { z ^= sg[ph][r].w[k]; z2 ^= su[ph][r].w[k]; }
                    z ^= sg[ph][r].s0 ^ sg[ph][r].s1 ^ sg[ph][r].sc ^ sg[ph][r].d;
                    z2 ^= su[ph][r].s0 ^ su[ph][r].s1 ^ su[ph][r].sc ^ su[ph][r].d;
                    g = __uint_as_float(z & 0x3fffffff); uu = __uint_as_float(z2 & 0x3fffffff);
                } else {
                    g = xe_slice(sg[ph][r], gT, xs); uu = xe_slice(su[ph][r], gT, xs);
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    g += __shfl_xor_sync(0xffffffffu, g, o);
                    uu += __shfl_xor_sync(0xffffffffu, uu, o);
                }
                g *= back;
                uu *= back;
                if (lane == 0) h[(size_t)ts * M + r0 + r] = g / (1.f + expf(-g)) * uu;
            }
            u = nx;
            if (u >= uend) return;
        }
    }
}

template <int R, int NW, int MINB, int MODE = 0>
static void run_xgu1(const DW& g, const DW& u, const float* x, const int* ids, float* h, int T, int blocks) {
    const int nslots = T * 8, nunits = nslots * (int)g.M / R;
    const int nw = blocks * NW;
    const int per = (nunits + nw - 1) / nw;
    k_xgu1<R, NW, MINB, MODE><<<blocks, NW * 32>>>(g.d, u.d, g.row_bytes, (int)g.M, x, ids, h, nslots, per);
}

// V2: x of the block's token staged in shared memory (scaled, [group j][lane][4]), no register double buffer, few
// registers for occupancy. grid = (blocks per token, T). unit = (slot of the token, R rows).
template <int R, int NW, int MINB, int NACC, int MODE = 0>
__global__ void __launch_bounds__(NW * 32, MINB) k_xgu2(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                                                        size_t rb, int M, const float* __restrict__ x,
                                                        const int* __restrict__ ids, float* __restrict__ h,
                                                        int per_warp) {
    __shared__ uint32_t gT[512];
    __shared__ float4 xsh[16 * 32];
    __shared__ float smax[NW];
    const int t = blockIdx.y, lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    for (int i = threadIdx.x; i < 512; i += blockDim.x) gT[i] = iq3s_grid[i];
    const float* xt = x + (size_t)t * 2048;
    float mx = 0.f;
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        const float4 v = __ldg((const float4*)xt + i);
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) smax[wi] = mx;
    __syncthreads();
    mx = smax[0];
#pragma unroll
    for (int i = 1; i < NW; ++i) mx = fmaxf(mx, smax[i]);
    const bool big = mx >= 0x1p27f;
    const float sc = big ? 0x1p40f : 0x1p100f, back = big ? 0x1p109f : 0x1p49f;
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        float4 v = __ldg((const float4*)xt + i);  // value 4i..4i+3 = lane l = i / 16, group j = i % 16
        v.x *= sc; v.y *= sc; v.z *= sc; v.w *= sc;
        xsh[(i % 16) * 32 + i / 16] = v;
    }
    __syncthreads();
    const int upr = M / R, nunits = 8 * upr;
    int u = (blockIdx.x * NW + wi) * per_warp;
    const int uend = min(u + per_warp, nunits);
    for (; u < uend; ++u) {
        const int ts = t * 8 + u / upr, r0 = (u % upr) * R;
        const int e = ids[ts];
        I3Slice sg[R], su[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const size_t ro = ((size_t)e * M + r0 + r) * rb;
            if (MODE & 1) {
                const uint32_t z = (uint32_t)(ro * 2654435761u) ^ lane;
#pragma unroll
                for (int k = 0; k < 6; ++k) { sg[r].w[k] = z * (k + 3); su[r].w[k] = z * (k + 5); }
                sg[r].w[5] = su[r].w[5] = 0;
                sg[r].s0 = su[r].s0 = z; sg[r].s1 = su[r].s1 = ~z; sg[r].sc = su[r].sc = z & 255; sg[r].d = su[r].d = 0x3c00;
            } else {
                i3l_load<32>(Wg + ro, lane, sg[r]);
                i3l_load<32>(Wu + ro, lane, su[r]);
            }
        }
        float acc[2 * R][2][NACC];
#pragma unroll
        for (int q = 0; q < 2 * R; ++q)
#pragma unroll
            for (int hh = 0; hh < 2; ++hh)
#pragma unroll
                for (int k = 0; k < NACC; ++k) acc[q][hh][k] = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float4 xv = xsh[j * 32 + lane];
#pragma unroll
            for (int q = 0; q < 2 * R; ++q) {
                const I3Slice& s = q < R ? sg[q] : su[q - R];
                const uint32_t off = i3_win(s.w, 9 * j - 2) & 0x7FCu;
                const uint32_t g = (MODE & 2) ? off * 0x01010101u : *(const uint32_t*)((const uint8_t*)gT + off);
                const uint32_t m = ((j < 8 ? s.s0 : s.s1) << (j % 8)) & 0x80808080u;
                float* a = acc[q][j / 8];
                if (MODE & 4) {
                    a[0 % NACC] = fmaf(__uint_as_float(g ^ m), xv.x, a[0 % NACC]);
                    a[1 % NACC] = fmaf(__uint_as_float(g + m), xv.y, a[1 % NACC]);
                    a[2 % NACC] = fmaf(__uint_as_float(g - m), xv.z, a[2 % NACC]);
                    a[3 % NACC] = fmaf(__uint_as_float(g | m), xv.w, a[3 % NACC]);
                    continue;
                }
                a[0 % NACC] = fmaf(__uint_as_float(i3l_prmt(g, m, 0x4880)), xv.x, a[0 % NACC]);
                a[1 % NACC] = fmaf(__uint_as_float(i3l_prmt(g, m, 0x5881)), xv.y, a[1 % NACC]);
                a[2 % NACC] = fmaf(__uint_as_float(i3l_prmt(g, m, 0x6882)), xv.z, a[2 % NACC]);
                a[3 % NACC] = fmaf(__uint_as_float(i3l_prmt(g, m, 0x7883)), xv.w, a[3 % NACC]);
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float v[2];
#pragma unroll
            for (int gu = 0; gu < 2; ++gu) {
                const I3Slice& s = gu == 0 ? sg[r] : su[r];
                float s0 = acc[gu * R + r][0][0], s1 = acc[gu * R + r][1][0];
#pragma unroll
                for (int k = 1; k < NACC; ++k) { s0 += acc[gu * R + r][0][k]; s1 += acc[gu * R + r][1][k]; }
                const float d = __half2float(__ushort_as_half((unsigned short)s.d));
                v[gu] = d * (float)(1 + 2 * (s.sc & 15)) * s0 + d * (float)(1 + 2 * (s.sc >> 4)) * s1;
            }
            // pair reduction: lanes < 16 keep gate, >= 16 keep up after the first exchange
            const bool hi = lane & 16;
            float keep = hi ? v[1] : v[0], send = hi ? v[0] : v[1];
            keep += __shfl_xor_sync(0xffffffffu, send, 16);
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) keep += __shfl_xor_sync(0xffffffffu, keep, o);
            const float other = __shfl_xor_sync(0xffffffffu, keep, 16);
            if (lane == 0) {
                const float g = keep * back, uu = other * back;
                h[(size_t)ts * M + r0 + r] = g / (1.f + expf(-g)) * uu;
            }
        }
    }
}

template <int R, int NW, int MINB, int NACC, int MODE = 0>
static void run_xgu2(const DW& g, const DW& u, const float* x, const int* ids, float* h, int T, int bpt) {
    const int nunits = 8 * (int)g.M / R;
    const int nw = bpt * NW;
    const int per = (nunits + nw - 1) / nw;
    k_xgu2<R, NW, MINB, NACC, MODE><<<dim3(bpt, T), NW * 32>>>(g.d, u.d, g.row_bytes, (int)g.M, x, ids, h, per);
}

// calibration: read the 8 experts' gate+up bytes with 16-byte loads, xor-reduce (best-case streaming for this size)
__global__ void __launch_bounds__(256) k_stream(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                                                size_t eb, const int* __restrict__ ids, float* out) {
    const int n16 = (int)(eb / 16);
    uint32_t z = 0;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const uint4* g = (const uint4*)(Wg + (size_t)ids[s] * eb);
        const uint4* u = (const uint4*)(Wu + (size_t)ids[s] * eb);
        for (int i = blockIdx.x * 256 + threadIdx.x; i < n16; i += gridDim.x * 256) {
            uint4 a, b;
            asm("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "l"(g + i));
            asm("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w) : "l"(u + i));
            z ^= a.x ^ a.y ^ a.z ^ a.w ^ b.x ^ b.y ^ b.z ^ b.w;
        }
    }
    if (z == 0x12345678u) out[0] = 1.f;
}
__global__ void k_nop(float* out) { if (threadIdx.x == 1000) out[0] = 1.f; }

template <class TF, class CF>
static void xe_variants_gu(const DW& gl, const DW& ul, const float* x, const int* d_ids, float* h, float* h2, int T,
                           int NS, unsigned mask, TF& timeit, CF& cmp, double bytes) {
    auto rep = [&](const char* name, float t) {
        printf("  gu %-28s %6.1f us %4.0f GB/s\n", name, t, bytes / t / 1e3);
        cmp(h, h2, (size_t)T * 8 * 512);
    };
    if (mask & 4) {
        for (int blocks : {112, 224, 448}) {
            char nm[64];
            snprintf(nm, 64, "NOCOMPUTE R2 NW4 b%d", blocks);
            rep(nm, timeit([&](int s) { run_xgu1<2, 4, 1, 1>(gl, ul, x, d_ids + s * T * 8, h2, T, blocks); }));
            snprintf(nm, 64, "NOLOAD R2 NW4 b%d", blocks);
            rep(nm, timeit([&](int s) { run_xgu1<2, 4, 1, 2>(gl, ul, x, d_ids + s * T * 8, h2, T, blocks); }));
        }
    }
    if (mask & 32) {
        rep("nop kernel", timeit([&](int s) { k_nop<<<112, 256>>>(h2); }));
        for (int b : {112, 224, 448, 896}) {
            char nm[64]; snprintf(nm, 64, "stream b%d", b);
            rep(nm, timeit([&](int s) { k_stream<<<b, 256>>>(gl.d, ul.d, gl.expert_bytes(), d_ids + s * T * 8, h2); }));
        }
    }
    if (mask & 16) {
#define XG2M(MODE) { char nm[64]; snprintf(nm, 64, "xgu2 R1 NW8 bpt112 mode%d", MODE);         rep(nm, timeit([&](int s) { run_xgu2<1, 8, 4, 1, MODE>(gl, ul, x, d_ids + s * T * 8, h2, T, 112); })); }
        XG2M(0) XG2M(1) XG2M(2) XG2M(3) XG2M(4) XG2M(5) XG2M(7) XG2M(6)
    }
    if (mask & 8) {
#define XG2(R, NW, MB, NA, B) { char nm[64]; snprintf(nm, 64, "xgu2 R%d NW%d mb%d acc%d bpt%d", R, NW, MB, NA, B);         rep(nm, timeit([&](int s) { run_xgu2<R, NW, MB, NA>(gl, ul, x, d_ids + s * T * 8, h2, T, B); })); }
        XG2(1, 8, 4, 1, 112) XG2(1, 16, 2, 1, 56) XG2(1, 16, 2, 1, 112) XG2(1, 32, 1, 1, 56) XG2(2, 16, 1, 1, 56) XG2(2, 16, 1, 1, 112)
    }
    if (mask & 2) {
        for (int blocks : {112, 168, 224, 336, 448}) {
            char nm[64];
            snprintf(nm, 64, "xgu1 R2 NW4 b%d", blocks);
            rep(nm, timeit([&](int s) { run_xgu1<2, 4, 1>(gl, ul, x, d_ids + s * T * 8, h2, T, blocks); }));
        }
        for (int blocks : {112, 224, 448}) {
            char nm[64];
            snprintf(nm, 64, "xgu1 R1 NW4 b%d", blocks);
            rep(nm, timeit([&](int s) { run_xgu1<1, 4, 1>(gl, ul, x, d_ids + s * T * 8, h2, T, blocks); }));
        }
        for (int blocks : {56, 112, 224}) {
            char nm[64];
            snprintf(nm, 64, "xgu1 R4 NW4 b%d", blocks);
            rep(nm, timeit([&](int s) { run_xgu1<4, 4, 1>(gl, ul, x, d_ids + s * T * 8, h2, T, blocks); }));
        }
    }
}

// down V2 (I3L8, K = 512): block = token t (grid.y) x row range; h[t][8][512] scaled into shared ([slot][j][l] float4).
// unit = 4 rows; lane = (row q = lane / 8, slice l = lane % 8); slots in groups of SG (loads of a group issued together).
template <int NW, int MINB, int SG>
__global__ void __launch_bounds__(NW * 32, MINB) k_xdn2(const uint8_t* __restrict__ Wd, size_t rb, int M,
                                                        const float* __restrict__ h, const int* __restrict__ ids,
                                                        const float* __restrict__ w, float* __restrict__ y,
                                                        int per_warp) {
    __shared__ uint32_t gT[512];
    __shared__ float4 xsh[8 * 16 * 8];
    __shared__ float smax[NW];
    const int t = blockIdx.y, lane = threadIdx.x & 31, wi = threadIdx.x >> 5, q = lane / 8, l = lane % 8;
    for (int i = threadIdx.x; i < 512; i += blockDim.x) gT[i] = iq3s_grid[i];
    const float* ht = h + (size_t)t * 4096;
    float mx = 0.f;
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
        const float4 v = __ldg((const float4*)ht + i);
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) smax[wi] = mx;
    __syncthreads();
    mx = smax[0];
#pragma unroll
    for (int i = 1; i < NW; ++i) mx = fmaxf(mx, smax[i]);
    const bool big = mx >= 0x1p27f;
    const float sc = big ? 0x1p40f : 0x1p100f, back = big ? 0x1p109f : 0x1p49f;
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
        // float4 i: slot s = i / 128, value 4 (i % 128) = slice l = (i % 128) / 16, group j = i % 16
        float4 v = __ldg((const float4*)ht + i);
        v.x *= sc; v.y *= sc; v.z *= sc; v.w *= sc;
        const int s = i / 128, ll = (i % 128) / 16, j = i % 16;
        xsh[(s * 16 + j) * 8 + ll] = v;
    }
    __syncthreads();
    float wt[8];
    int eo[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) { wt[s] = w[t * 8 + s]; eo[s] = ids[t * 8 + s]; }
    const int nunits = M / 4;
    int u = (blockIdx.x * NW + wi) * per_warp;
    const int uend = min(u + per_warp, nunits);
    for (; u < uend; ++u) {
        const int r = u * 4 + q;
        float acc = 0.f;
#pragma unroll
        for (int s0 = 0; s0 < 8; s0 += SG) {
            I3Slice sl[SG];
#pragma unroll
            for (int k = 0; k < SG; ++k) i3l_load<8>(Wd + ((size_t)eo[s0 + k] * M + r) * rb, l, sl[k]);
#pragma unroll
            for (int k = 0; k < SG; ++k) {
                const I3Slice& s = sl[k];
                float a0 = 0.f, a1 = 0.f;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float4 xv = xsh[((s0 + k) * 16 + j) * 8 + l];
                    const uint32_t off = i3_win(s.w, 9 * j - 2) & 0x7FCu;
                    const uint32_t g = *(const uint32_t*)((const uint8_t*)gT + off);
                    const uint32_t m = ((j < 8 ? s.s0 : s.s1) << (j % 8)) & 0x80808080u;
                    float& a = j < 8 ? a0 : a1;
                    a = fmaf(__uint_as_float(i3l_prmt(g, m, 0x4880)), xv.x, a);
                    a = fmaf(__uint_as_float(i3l_prmt(g, m, 0x5881)), xv.y, a);
                    a = fmaf(__uint_as_float(i3l_prmt(g, m, 0x6882)), xv.z, a);
                    a = fmaf(__uint_as_float(i3l_prmt(g, m, 0x7883)), xv.w, a);
                }
                const float d = __half2float(__ushort_as_half((unsigned short)s.d));
                float v = d * (float)(1 + 2 * (s.sc & 15)) * a0 + d * (float)(1 + 2 * (s.sc >> 4)) * a1;
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                acc = fmaf(v * back, wt[s0 + k], acc);
            }
        }
        if (l == 0) y[(size_t)t * M + r] = acc;
    }
}

template <int NW, int MINB, int SG>
static void run_xdn2(const DW& d, const float* h, const int* ids, const float* w, float* y, int T, int bpt) {
    const int nunits = (int)d.M / 4;
    const int nw = bpt * NW;
    const int per = (nunits + nw - 1) / nw;
    k_xdn2<NW, MINB, SG><<<dim3(bpt, T), NW * 32>>>(d.d, d.row_bytes, (int)d.M, h, ids, w, y, per);
}

// down V3: unit = 1 row; lane = (slot s = lane / 4, part p = lane % 4) takes slices 2p, 2p+1 of slot s's row.
// h staged as [slice l][group j][slot s] float4 (the 8 lanes of one part read 128 contiguous bytes).
template <int NW, int MINB, int PF>
__global__ void __launch_bounds__(NW * 32, MINB) k_xdn3(const uint8_t* __restrict__ Wd, size_t rb, int M,
                                                        const float* __restrict__ h, const int* __restrict__ ids,
                                                        const float* __restrict__ w, float* __restrict__ y,
                                                        int per_warp) {
    __shared__ uint32_t gT[512];
    __shared__ float4 xsh[8 * 16 * 8];
    __shared__ float smax[NW];
    const int t = blockIdx.y, lane = threadIdx.x & 31, wi = threadIdx.x >> 5, s = lane >> 2, p = lane & 3;
    for (int i = threadIdx.x; i < 512; i += blockDim.x) gT[i] = iq3s_grid[i];
    const float* ht = h + (size_t)t * 4096;
    float mx = 0.f;
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
        const float4 v = __ldg((const float4*)ht + i);
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) smax[wi] = mx;
    __syncthreads();
    mx = smax[0];
#pragma unroll
    for (int i = 1; i < NW; ++i) mx = fmaxf(mx, smax[i]);
    const bool big = mx >= 0x1p27f;
    const float sc = big ? 0x1p40f : 0x1p100f, back = big ? 0x1p109f : 0x1p49f;
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
        float4 v = __ldg((const float4*)ht + i);
        v.x *= sc; v.y *= sc; v.z *= sc; v.w *= sc;
        const int ss = i / 128, ll = (i % 128) / 16, j = i % 16;
        xsh[(ll * 16 + j) * 8 + ss] = v;
    }
    __syncthreads();
    const float wt = w[t * 8 + s] * back;
    const uint8_t* base = Wd + (size_t)ids[t * 8 + s] * M * rb;
    int u = (blockIdx.x * NW + wi) * per_warp;
    const int uend = min(u + per_warp, M);
    if (u >= uend) return;
    I3Slice sl[2][2];
    auto load = [&](I3Slice (&a)[2], int r) {
        i3l_load<8>(base + (size_t)r * rb, 2 * p, a[0]);
        i3l_load<8>(base + (size_t)r * rb, 2 * p + 1, a[1]);
    };
    load(sl[0], u);
    while (true) {
#pragma unroll
        for (int ph = 0; ph < 2; ++ph) {
            const int nx = u + 1;
            if (PF && nx < uend) load(sl[ph ^ 1], nx);
            if (!PF && ph == 1) load(sl[1], u);
            const I3Slice(&cs)[2] = sl[PF ? ph : (ph & 0)];
            float v = 0.f;
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const I3Slice& sv = PF ? sl[ph][k] : sl[0][k];
                const int l = 2 * p + k;
                float a0 = 0.f, a1 = 0.f;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float4 xv = xsh[(l * 16 + j) * 8 + s];
                    const uint32_t off = i3_win(sv.w, 9 * j - 2) & 0x7FCu;
                    const uint32_t g = *(const uint32_t*)((const uint8_t*)gT + off);
                    const uint32_t m = ((j < 8 ? sv.s0 : sv.s1) << (j % 8)) & 0x80808080u;
                    float& a = j < 8 ? a0 : a1;
                    a = fmaf(__uint_as_float(i3l_prmt(g, m, 0x4880)), xv.x, a);
                    a = fmaf(__uint_as_float(i3l_prmt(g, m, 0x5881)), xv.y, a);
                    a = fmaf(__uint_as_float(i3l_prmt(g, m, 0x6882)), xv.z, a);
                    a = fmaf(__uint_as_float(i3l_prmt(g, m, 0x7883)), xv.w, a);
                }
                const float d = __half2float(__ushort_as_half((unsigned short)sv.d));
                v += d * (float)(1 + 2 * (sv.sc & 15)) * a0 + d * (float)(1 + 2 * (sv.sc >> 4)) * a1;
            }
            (void)cs;
            v *= wt;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) y[(size_t)t * M + u] = v;
            u = nx;
            if (u >= uend) return;
            if (!PF) { load(sl[0], u); }
        }
    }
}

template <int NW, int MINB, int PF>
static void run_xdn3(const DW& d, const float* h, const int* ids, const float* w, float* y, int T, int bpt) {
    const int nw = bpt * NW;
    const int per = ((int)d.M + nw - 1) / nw;
    k_xdn3<NW, MINB, PF><<<dim3(bpt, T), NW * 32>>>(d.d, d.row_bytes, (int)d.M, h, ids, w, y, per);
}

// down V4: lane = (group g = lane / 8, slice l = lane % 8); SPLIT groups share a row and split its 8 slots
// (8 / SPLIT slots per lane, all loaded at once); unit = 4 / SPLIT rows. h staged as in V2 ([slot][j][l]).
template <int NW, int MINB, int SPLIT>
__global__ void __launch_bounds__(NW * 32, MINB) k_xdn4(const uint8_t* __restrict__ Wd, size_t rb, int M,
                                                        const float* __restrict__ h, const int* __restrict__ ids,
                                                        const float* __restrict__ w, float* __restrict__ y,
                                                        int per_warp) {
    constexpr int NS = 8 / SPLIT, RU = 4 / SPLIT;
    __shared__ uint32_t gT[512];
    __shared__ float4 xsh[8 * 16 * 8];
    __shared__ float smax[NW];
    const int t = blockIdx.y, lane = threadIdx.x & 31, wi = threadIdx.x >> 5, gq = lane / 8, l = lane % 8;
    const int rq = gq / SPLIT, sh = gq % SPLIT;  // row within the unit, slot share
    for (int i = threadIdx.x; i < 512; i += blockDim.x) gT[i] = iq3s_grid[i];
    const float* ht = h + (size_t)t * 4096;
    float mx = 0.f;
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
        const float4 v = __ldg((const float4*)ht + i);
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) smax[wi] = mx;
    __syncthreads();
    mx = smax[0];
#pragma unroll
    for (int i = 1; i < NW; ++i) mx = fmaxf(mx, smax[i]);
    const bool big = mx >= 0x1p27f;
    const float sc = big ? 0x1p40f : 0x1p100f, back = big ? 0x1p109f : 0x1p49f;
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
        float4 v = __ldg((const float4*)ht + i);
        v.x *= sc; v.y *= sc; v.z *= sc; v.w *= sc;
        const int ss = i / 128, ll = (i % 128) / 16, j = i % 16;
        xsh[(ss * 16 + j) * 8 + ll] = v;
    }
    __syncthreads();
    float wt[NS];
    const uint8_t* eb[NS];
#pragma unroll
    for (int k = 0; k < NS; ++k) {
        const int s = sh * NS + k;
        wt[k] = w[t * 8 + s] * back;
        eb[k] = Wd + (size_t)ids[t * 8 + s] * M * rb;
    }
    const int nunits = M / RU;
    int u = (blockIdx.x * NW + wi) * per_warp;
    const int uend = min(u + per_warp, nunits);
    for (; u < uend; ++u) {
        const int r = u * RU + rq;
        I3Slice sl[NS];
#pragma unroll
        for (int k = 0; k < NS; ++k) i3l_load<8>(eb[k] + (size_t)r * rb, l, sl[k]);
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < NS; ++k) {
            const I3Slice& sv = sl[k];
            const int s = sh * NS + k;
            float a0 = 0.f, a1 = 0.f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float4 xv = xsh[(s * 16 + j) * 8 + l];
                const uint32_t off = i3_win(sv.w, 9 * j - 2) & 0x7FCu;
                const uint32_t g = *(const uint32_t*)((const uint8_t*)gT + off);
                const uint32_t m = ((j < 8 ? sv.s0 : sv.s1) << (j % 8)) & 0x80808080u;
                float& a = j < 8 ? a0 : a1;
                a = fmaf(__uint_as_float(i3l_prmt(g, m, 0x4880)), xv.x, a);
                a = fmaf(__uint_as_float(i3l_prmt(g, m, 0x5881)), xv.y, a);
                a = fmaf(__uint_as_float(i3l_prmt(g, m, 0x6882)), xv.z, a);
                a = fmaf(__uint_as_float(i3l_prmt(g, m, 0x7883)), xv.w, a);
            }
            const float d = __half2float(__ushort_as_half((unsigned short)sv.d));
            const float v = d * (float)(1 + 2 * (sv.sc & 15)) * a0 + d * (float)(1 + 2 * (sv.sc >> 4)) * a1;
            acc = fmaf(v, wt[k], acc);
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 1);
        acc += __shfl_xor_sync(0xffffffffu, acc, 2);
        acc += __shfl_xor_sync(0xffffffffu, acc, 4);
        if (SPLIT >= 2) acc += __shfl_xor_sync(0xffffffffu, acc, 8);
        if (SPLIT >= 4) acc += __shfl_xor_sync(0xffffffffu, acc, 16);
        if (l == 0 && sh == 0) y[(size_t)t * M + r] = acc;
    }
}

// down V5 (V4 with the first unit's weights requested before the h staging, one h read, next unit prefetched): lane = (group g = lane / 8, slice l = lane % 8); SPLIT groups share a row and split its 8 slots
// (8 / SPLIT slots per lane, all loaded at once); unit = 4 / SPLIT rows. h staged as in V2 ([slot][j][l]).
template <int NW, int MINB, int SPLIT>
__global__ void __launch_bounds__(NW * 32, MINB) k_xdn5(const uint8_t* __restrict__ Wd, size_t rb, int M,
                                                        const float* __restrict__ h, const int* __restrict__ ids,
                                                        const float* __restrict__ w, float* __restrict__ y,
                                                        int per_warp) {
    constexpr int NS = 8 / SPLIT, RU = 4 / SPLIT;
    __shared__ uint32_t gT[512];
    __shared__ float4 xsh[8 * 16 * 8];
    __shared__ float smax[NW];
    const int t = blockIdx.y, lane = threadIdx.x & 31, wi = threadIdx.x >> 5, gq = lane / 8, l = lane % 8;
    const int rq = gq / SPLIT, sh = gq % SPLIT;  // row within the unit, slot share
    float wt[NS];
    const uint8_t* eb[NS];
#pragma unroll
    for (int k = 0; k < NS; ++k) {
        const int s = sh * NS + k;
        wt[k] = w[t * 8 + s];
        eb[k] = Wd + (size_t)ids[t * 8 + s] * M * rb;
    }
    const int nunits = M / RU;
    int u = (blockIdx.x * NW + wi) * per_warp;
    const int uend = min(u + per_warp, nunits);
    I3Slice sl[2][NS];
    auto load = [&](I3Slice (&a)[NS], int uu) {
        const int r = uu * RU + rq;
#pragma unroll
        for (int k = 0; k < NS; ++k) i3l_load<8>(eb[k] + (size_t)r * rb, l, a[k]);
    };
    if (u < uend) load(sl[0], u);
    for (int i = threadIdx.x; i < 512; i += blockDim.x) gT[i] = iq3s_grid[i];
    const float* ht = h + (size_t)t * 4096;
    constexpr int PER = 1024 / (NW * 32) > 0 ? 1024 / (NW * 32) : 1;
    float4 hv[PER];
    float mx = 0.f;
#pragma unroll
    for (int c = 0; c < PER; ++c) {
        const int i = threadIdx.x + c * NW * 32;
        if (i < 1024) {
            hv[c] = __ldg((const float4*)ht + i);
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(hv[c].x), fabsf(hv[c].y)), fmaxf(fabsf(hv[c].z), fabsf(hv[c].w))));
        }
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) smax[wi] = mx;
    __syncthreads();
    mx = smax[0];
#pragma unroll
    for (int i = 1; i < NW; ++i) mx = fmaxf(mx, smax[i]);
    const bool big = mx >= 0x1p27f;
    const float sc = big ? 0x1p40f : 0x1p100f, back = big ? 0x1p109f : 0x1p49f;
#pragma unroll
    for (int c = 0; c < PER; ++c) {
        const int i = threadIdx.x + c * NW * 32;
        if (i < 1024) {
            float4 v = hv[c];
            v.x *= sc; v.y *= sc; v.z *= sc; v.w *= sc;
            const int ss = i / 128, ll = (i % 128) / 16, j = i % 16;
            xsh[(ss * 16 + j) * 8 + ll] = v;
        }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < NS; ++k) wt[k] *= back;
    if (u >= uend) return;
    while (true) {
#pragma unroll
    for (int ph = 0; ph < 2; ++ph) {
        const int r = u * RU + rq;
        if (u + 1 < uend) load(sl[ph ^ 1], u + 1);
        I3Slice (&cur)[NS] = sl[ph];
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < NS; ++k) {
            const I3Slice& sv = cur[k];
            const int s = sh * NS + k;
            float a0 = 0.f, a1 = 0.f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float4 xv = xsh[(s * 16 + j) * 8 + l];
                const uint32_t off = i3_win(sv.w, 9 * j - 2) & 0x7FCu;
                const uint32_t g = *(const uint32_t*)((const uint8_t*)gT + off);
                const uint32_t m = ((j < 8 ? sv.s0 : sv.s1) << (j % 8)) & 0x80808080u;
                float& a = j < 8 ? a0 : a1;
                a = fmaf(__uint_as_float(i3l_prmt(g, m, 0x4880)), xv.x, a);
                a = fmaf(__uint_as_float(i3l_prmt(g, m, 0x5881)), xv.y, a);
                a = fmaf(__uint_as_float(i3l_prmt(g, m, 0x6882)), xv.z, a);
                a = fmaf(__uint_as_float(i3l_prmt(g, m, 0x7883)), xv.w, a);
            }
            const float d = __half2float(__ushort_as_half((unsigned short)sv.d));
            const float v = d * (float)(1 + 2 * (sv.sc & 15)) * a0 + d * (float)(1 + 2 * (sv.sc >> 4)) * a1;
            acc = fmaf(v, wt[k], acc);
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 1);
        acc += __shfl_xor_sync(0xffffffffu, acc, 2);
        acc += __shfl_xor_sync(0xffffffffu, acc, 4);
        if (SPLIT >= 2) acc += __shfl_xor_sync(0xffffffffu, acc, 8);
        if (SPLIT >= 4) acc += __shfl_xor_sync(0xffffffffu, acc, 16);
        if (l == 0 && sh == 0) y[(size_t)t * M + r] = acc;
        if (++u >= uend) return;
    }
    }
}

template <int NW, int MINB, int SPLIT>
static void run_xdn5(const DW& d, const float* h, const int* ids, const float* w, float* y, int T, int bpt) {
    const int nunits = (int)d.M * SPLIT / 4;
    const int nw = bpt * NW;
    const int per = (nunits + nw - 1) / nw;
    k_xdn5<NW, MINB, SPLIT><<<dim3(bpt, T), NW * 32>>>(d.d, d.row_bytes, (int)d.M, h, ids, w, y, per);
}

template <int NW, int MINB, int SPLIT>
static void run_xdn4(const DW& d, const float* h, const int* ids, const float* w, float* y, int T, int bpt) {
    const int nunits = (int)d.M * SPLIT / 4;
    const int nw = bpt * NW;
    const int per = (nunits + nw - 1) / nw;
    k_xdn4<NW, MINB, SPLIT><<<dim3(bpt, T), NW * 32>>>(d.d, d.row_bytes, (int)d.M, h, ids, w, y, per);
}

// generic (any dotq type) gate/up with x staged in shared ([sb][half][lane] float4), grid (BPT, T), contiguous units
// per warp, raw rows staged per warp in shared as in k_moe_gate_up, next unit prefetched into registers.
template <int TG, int NW, int MINB>
__global__ void __launch_bounds__(NW * 32, MINB) k_xg_gu(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                                                         size_t rbg, size_t rbu, int M, const float* __restrict__ x,
                                                         const int* __restrict__ ids, float* __restrict__ h,
                                                         int per_warp) {
    constexpr int RW = (sb_bytes<TG>() * 8 / 4 + 31) / 32;
    __shared__ __align__(16) uint32_t sm[NW][2][RW * 32];
    __shared__ __align__(16) uint32_t tabs[qtab_words<TG>() > 0 ? qtab_words<TG>() : 1];
    __shared__ float4 xsh[8 * 2 * 32];
    const QTab tb = qtab_load<TG>(tabs);
    const int t = blockIdx.y, lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    const float* xt = x + (size_t)t * 2048;
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        // float4 i = values 4i..: sb = i / 64, lane = (i % 64) / 2, half = i % 2
        xsh[((i / 64) * 2 + i % 2) * 32 + (i % 64) / 2] = __ldg((const float4*)xt + i);
    }
    __syncthreads();
    const int words = (int)(rbg / 4);
    uint32_t rg[RW], ru[RW];
    auto fetch = [&](int u) {
        const int ts = t * 8 + u / M, r = u % M;
        const int e = ids[ts];
        const uint32_t* sg = (const uint32_t*)(Wg + ((size_t)e * M + r) * rbg);
        const uint32_t* su = (const uint32_t*)(Wu + ((size_t)e * M + r) * rbu);
#pragma unroll
        for (int k = 0; k < RW; ++k) {
            const int w = lane + 32 * k;
            if (w < words) {
                rg[k] = __ldg(sg + w);
                ru[k] = __ldg(su + w);
            }
        }
    };
    int u = (blockIdx.x * NW + wi) * per_warp;
    const int uend = min(u + per_warp, 8 * M);
    if (u >= uend) return;
    fetch(u);
    while (true) {
        __syncwarp();
#pragma unroll
        for (int k = 0; k < RW; ++k) {
            sm[wi][0][lane + 32 * k] = rg[k];
            sm[wi][1][lane + 32 * k] = ru[k];
        }
        __syncwarp();
        const int cur = u;
        ++u;
        if (u < uend) fetch(u);
        const int ts = t * 8 + cur / M, r = cur % M;
        float ag[1] = {0.f}, au[1] = {0.f};
#pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            float xv[1][8];
            const float4 a = xsh[(sb * 2) * 32 + lane], b = xsh[(sb * 2 + 1) * 32 + lane];
            xv[0][0] = a.x; xv[0][1] = a.y; xv[0][2] = a.z; xv[0][3] = a.w;
            xv[0][4] = b.x; xv[0][5] = b.y; xv[0][6] = b.z; xv[0][7] = b.w;
            dotq<TG, 1>((const uint8_t*)sm[wi][0], sb, lane, xv, ag, tb);
            dotq<TG, 1>((const uint8_t*)sm[wi][1], sb, lane, xv, au, tb);
        }
        const bool hi = lane & 16;
        float keep = hi ? au[0] : ag[0];
        keep += __shfl_xor_sync(0xffffffffu, hi ? ag[0] : au[0], 16);
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) keep += __shfl_xor_sync(0xffffffffu, keep, o);
        const float other = __shfl_xor_sync(0xffffffffu, keep, 16);
        if (lane == 0) h[(size_t)ts * M + r] = keep / (1.f + expf(-keep)) * other;
        if (u >= uend) break;
    }
}
template <int TG, int NW, int MINB>
static void run_xg_gu(const DW& g, const DW& u, const float* x, const int* ids, float* h, int T, int bpt) {
    const int nw = bpt * NW, per = (8 * (int)g.M + nw - 1) / nw;
    k_xg_gu<TG, NW, MINB><<<dim3(bpt, T), NW * 32>>>(g.d, u.d, g.row_bytes, u.row_bytes, (int)g.M, x, ids, h, per);
}
// denormal dot for the IQ2 family and IQ3_XXS: grid bytes as denormals with the sign moved in by a PRMT, times
// activations scaled by 2^E (same products as dotq, scaled by 2^(E-149)); sm8 = sign-mask table (uint2 per sign
// byte, or per ksigns index): sign of weight k (k < 4) at bit 8k+7 of .x, weights 4..7 in .y
template <int T> __host__ __device__ constexpr bool xd_type() {
    return T == T_IQ2_XXS || T == T_IQ2_XS || T == T_IQ2_S || T == T_IQ3_XXS;
}
__device__ __forceinline__ uint32_t xd_spread4(uint32_t v) {
    return ((v & 1) << 7) | ((v & 2) << 14) | ((v & 4) << 21) | ((v & 8) << 28);
}
template <int T> __device__ __forceinline__ void xd_mask_load(uint2* sm8) {
    constexpr int N = T == T_IQ2_S ? 256 : 128;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const uint32_t b = T == T_IQ2_S ? (uint32_t)i : (uint32_t)ksigns_iq2xs[i];
        sm8[i] = make_uint2(xd_spread4(b & 15), xd_spread4(b >> 4));
    }
}
template <int T>
__device__ __forceinline__ void dotd(const uint8_t* __restrict__ b, int s, int lane, const float (&xv)[8], float& acc,
                                     const QTab& tb, const uint2* __restrict__ sm8) {
    const int il = lane % 4, ib = lane / 4;
    float d;
    uint32_t g0, g1, si;
    if constexpr (T == T_IQ2_XXS) {
        const block_iq2_xxs* x = (const block_iq2_xxs*)b + s;
        const uint16_t* q2 = x->qs + 4 * ib;
        const uint2 gv = ((const uint2*)tb.g)[((const uint8_t*)q2)[il]];
        const uint32_t aux32 = q2[2] | (q2[3] << 16);
        d = (float)x->d * (0.5f + (aux32 >> 28)) * 0.25f;
        si = (aux32 >> 7 * il) & 127;
        g0 = gv.x; g1 = gv.y;
    } else if constexpr (T == T_IQ2_XS) {
        const block_iq2_xs* x = (const block_iq2_xs*)b + s;
        const uint16_t qv = x->qs[4 * ib + il];
        const uint2 gv = ((const uint2*)tb.g)[qv & 511];
        d = (float)x->d * (0.5f + ((x->scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
        si = qv >> 9;
        g0 = gv.x; g1 = gv.y;
    } else if constexpr (T == T_IQ2_S) {
        const block_iq2_s* x = (const block_iq2_s*)b + s;
        const uint2 gv = ((const uint2*)tb.g)[x->qs[4 * ib + il] | ((x->qh[ib] << (8 - 2 * il)) & 0x300)];
        d = (float)x->d * (0.5f + ((x->scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
        si = x->qs[QK_K / 8 + 4 * ib + il];
        g0 = gv.x; g1 = gv.y;
    } else {
        const block_iq3_xxs* x = (const block_iq3_xxs*)b + s;
        const uint8_t* q3 = x->qs + 8 * ib;
        const uint16_t* gas = (const uint16_t*)(x->qs + QK_K / 4) + 2 * ib;
        g0 = tb.g[q3[2 * il + 0]];
        g1 = tb.g[q3[2 * il + 1]];
        const uint32_t aux32 = gas[0] | (gas[1] << 16);
        d = (float)x->d * (0.5f + (aux32 >> 28)) * 0.5f;
        si = (aux32 >> 7 * il) & 127;
    }
    const uint2 m = sm8[si];
    float a = 0.f;
    a = fmaf(__uint_as_float(i3l_prmt(g0, m.x, 0x4880)), xv[0], a);
    a = fmaf(__uint_as_float(i3l_prmt(g0, m.x, 0x5881)), xv[1], a);
    a = fmaf(__uint_as_float(i3l_prmt(g0, m.x, 0x6882)), xv[2], a);
    a = fmaf(__uint_as_float(i3l_prmt(g0, m.x, 0x7883)), xv[3], a);
    a = fmaf(__uint_as_float(i3l_prmt(g1, m.y, 0x4880)), xv[4], a);
    a = fmaf(__uint_as_float(i3l_prmt(g1, m.y, 0x5881)), xv[5], a);
    a = fmaf(__uint_as_float(i3l_prmt(g1, m.y, 0x6882)), xv[6], a);
    a = fmaf(__uint_as_float(i3l_prmt(g1, m.y, 0x7883)), xv[7], a);
    acc = fmaf(d, a, acc);
}

template <int TG, int NW, int MINB>
__global__ void __launch_bounds__(NW * 32, MINB) k_xd_gu(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                                                         size_t rbg, size_t rbu, int M, const float* __restrict__ x,
                                                         const int* __restrict__ ids, float* __restrict__ h,
                                                         int per_warp) {
    constexpr int RW = (sb_bytes<TG>() * 8 / 4 + 31) / 32;
    __shared__ __align__(16) uint32_t sm[NW][2][RW * 32];
    __shared__ __align__(16) uint32_t tabs[qtab_words<TG>()];
    __shared__ uint2 sm8[256];
    __shared__ float4 xsh[8 * 2 * 32];
    __shared__ float smax[NW];
    const QTab tb = qtab_load<TG>(tabs);
    xd_mask_load<TG>(sm8);
    const int t = blockIdx.y, lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    const float* xt = x + (size_t)t * 2048;
    float mx = 0.f;
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        const float4 v = __ldg((const float4*)xt + i);
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) smax[wi] = mx;
    __syncthreads();
    mx = smax[0];
    for (int i = 1; i < NW; ++i) mx = fmaxf(mx, smax[i]);
    const bool big = mx >= 0x1p27f;
    const float sc = big ? 0x1p40f : 0x1p100f, back = big ? 0x1p109f : 0x1p49f;
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        float4 v = __ldg((const float4*)xt + i);
        v.x *= sc; v.y *= sc; v.z *= sc; v.w *= sc;
        xsh[((i / 64) * 2 + i % 2) * 32 + (i % 64) / 2] = v;
    }
    __syncthreads();
    const int words = (int)(rbg / 4);
    uint32_t rg[RW], ru[RW];
    auto fetch = [&](int u) {
        const int ts = t * 8 + u / M, r = u % M;
        const int e = ids[ts];
        const uint32_t* sg = (const uint32_t*)(Wg + ((size_t)e * M + r) * rbg);
        const uint32_t* su = (const uint32_t*)(Wu + ((size_t)e * M + r) * rbu);
#pragma unroll
        for (int k = 0; k < RW; ++k) {
            const int w = lane + 32 * k;
            if (w < words) {
                rg[k] = __ldg(sg + w);
                ru[k] = __ldg(su + w);
            }
        }
    };
    int u = (blockIdx.x * NW + wi) * per_warp;
    const int uend = min(u + per_warp, 8 * M);
    if (u >= uend) return;
    fetch(u);
    while (true) {
        __syncwarp();
#pragma unroll
        for (int k = 0; k < RW; ++k) {
            sm[wi][0][lane + 32 * k] = rg[k];
            sm[wi][1][lane + 32 * k] = ru[k];
        }
        __syncwarp();
        const int cur = u;
        ++u;
        if (u < uend) fetch(u);
        const int ts = t * 8 + cur / M, r = cur % M;
        float ag = 0.f, au = 0.f;
#pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            float xv[8];
            const float4 a = xsh[(sb * 2) * 32 + lane], b = xsh[(sb * 2 + 1) * 32 + lane];
            xv[0] = a.x; xv[1] = a.y; xv[2] = a.z; xv[3] = a.w;
            xv[4] = b.x; xv[5] = b.y; xv[6] = b.z; xv[7] = b.w;
            dotd<TG>((const uint8_t*)sm[wi][0], sb, lane, xv, ag, tb, sm8);
            dotd<TG>((const uint8_t*)sm[wi][1], sb, lane, xv, au, tb, sm8);
        }
        const bool hi = lane & 16;
        float keep = hi ? au : ag;
        keep += __shfl_xor_sync(0xffffffffu, hi ? ag : au, 16);
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) keep += __shfl_xor_sync(0xffffffffu, keep, o);
        const float other = __shfl_xor_sync(0xffffffffu, keep, 16);
        if (lane == 0) {
            const float g = keep * back;
            h[(size_t)ts * M + r] = g / (1.f + expf(-g)) * (other * back);
        }
        if (u >= uend) break;
    }
}
template <int TG, int NW, int MINB>
static void run_xd_gu(const DW& g, const DW& u, const float* x, const int* ids, float* h, int T, int bpt) {
    const int nw = bpt * NW, per = (8 * (int)g.M + nw - 1) / nw;
    k_xd_gu<TG, NW, MINB><<<dim3(bpt, T), NW * 32>>>(g.d, u.d, g.row_bytes, u.row_bytes, (int)g.M, x, ids, h, per);
}

template <int TG, class TF, class CF>
static void xg_try(const DW& g, const DW& u, const float* x, const int* d_ids, float* h, float* h2, int T, TF& timeit,
                   CF& cmp, double bytes) {
    auto rep = [&](const char* name, float t) {
        printf("  gu %-28s %6.1f us %4.0f GB/s\n", name, t, bytes / t / 1e3);
        cmp(h, h2, (size_t)T * 8 * 512);
    };
#define XG(NW, MB, B) { char nm[64]; snprintf(nm, 64, "xg_gu NW%d mb%d bpt%d", NW, MB, B); \
        rep(nm, timeit([&](int s) { run_xg_gu<TG, NW, MB>(g, u, x, d_ids + s * T * 8, h2, T, B); })); }
    XG(16, 1, 56)
    if constexpr (xd_type<TG>()) {
#define XD(NW, MB, B) { char nm[64]; snprintf(nm, 64, "xd_gu NW%d mb%d bpt%d", NW, MB, B); \
        rep(nm, timeit([&](int s) { run_xd_gu<TG, NW, MB>(g, u, x, d_ids + s * T * 8, h2, T, B); })); }
        XD(16, 1, 56) XD(8, 2, 112) XD(8, 2, 56)
    }
}
static void xg_variants(const DW& g, const DW& u, const float* x, const int* d_ids, float* h, float* h2, int T,
                        auto& timeit, auto& cmp, double bytes) {
    switch (g.type) {
        case T_IQ2_S: xg_try<T_IQ2_S>(g, u, x, d_ids, h, h2, T, timeit, cmp, bytes); break;
        case T_IQ2_XS: xg_try<T_IQ2_XS>(g, u, x, d_ids, h, h2, T, timeit, cmp, bytes); break;
        case T_IQ2_XXS: xg_try<T_IQ2_XXS>(g, u, x, d_ids, h, h2, T, timeit, cmp, bytes); break;
        case T_IQ3_XXS: xg_try<T_IQ3_XXS>(g, u, x, d_ids, h, h2, T, timeit, cmp, bytes); break;
        case T_IQ3_S: xg_try<T_IQ3_S>(g, u, x, d_ids, h, h2, T, timeit, cmp, bytes); break;
        default: break;
    }
}

template <class TF, class CF>
static void xe_variants_dn(const DW& dl, const float* h, const int* d_ids, const float* d_w, float* y, float* y2, int T,
                           int NS, unsigned mask, TF& timeit, CF& cmp, double bytes) {
    auto rep = [&](const char* name, float t) {
        printf("  dn %-28s %6.1f us %4.0f GB/s\n", name, t, bytes / t / 1e3);
        cmp(y, y2, (size_t)T * 2048);
    };
    if (mask & 512) {
#define XD5(NW, MB, SP, B) { char nm[64]; snprintf(nm, 64, "xdn5 NW%d mb%d split%d bpt%d", NW, MB, SP, B);         rep(nm, timeit([&](int s) { run_xdn5<NW, MB, SP>(dl, h, d_ids + s * T * 8, d_w + s * T * 8, y2, T, B); })); }
        XD5(16, 2, 4, 56) XD5(8, 4, 4, 112) XD5(8, 3, 4, 112) XD5(16, 2, 2, 56) XD5(8, 4, 2, 112) XD5(4, 8, 4, 224)
        XD5(16, 1, 4, 56) XD5(32, 1, 4, 56)
    }
    if (mask & 256) {
#define XD4(NW, MB, SP, B) { char nm[64]; snprintf(nm, 64, "xdn4 NW%d mb%d split%d bpt%d", NW, MB, SP, B);         rep(nm, timeit([&](int s) { run_xdn4<NW, MB, SP>(dl, h, d_ids + s * T * 8, d_w + s * T * 8, y2, T, B); })); }
        XD4(16, 2, 2, 56) XD4(16, 2, 4, 56) XD4(16, 2, 2, 112) XD4(16, 2, 4, 112) XD4(8, 4, 4, 112) XD4(8, 4, 4, 224)
        XD4(32, 1, 4, 56) XD4(8, 4, 2, 112)
        rep("xdn4 prologue only NW16 b56", timeit([&](int s) { k_xdn4<16, 2, 4><<<dim3(56, T), 512>>>(dl.d, dl.row_bytes, (int)dl.M, h, d_ids + s * T * 8, d_w + s * T * 8, y2, 0); }));
        rep("xdn4 prologue only NW8 b112", timeit([&](int s) { k_xdn4<8, 4, 4><<<dim3(112, T), 256>>>(dl.d, dl.row_bytes, (int)dl.M, h, d_ids + s * T * 8, d_w + s * T * 8, y2, 0); }));
    }
    if (mask & 128) {
#define XD3(NW, MB, PF, B) { char nm[64]; snprintf(nm, 64, "xdn3 NW%d mb%d pf%d bpt%d", NW, MB, PF, B);         rep(nm, timeit([&](int s) { run_xdn3<NW, MB, PF>(dl, h, d_ids + s * T * 8, d_w + s * T * 8, y2, T, B); })); }
        XD3(16, 2, 1, 56) XD3(16, 2, 1, 112) XD3(8, 4, 1, 112) XD3(8, 4, 1, 224) XD3(32, 1, 1, 56)
    }
    if (mask & 64) {
#define XD2(NW, MB, SG, B) { char nm[64]; snprintf(nm, 64, "xdn2 NW%d mb%d sg%d bpt%d", NW, MB, SG, B);         rep(nm, timeit([&](int s) { run_xdn2<NW, MB, SG>(dl, h, d_ids + s * T * 8, d_w + s * T * 8, y2, T, B); })); }
        XD2(4, 6, 4, 224) XD2(16, 2, 2, 56) XD2(16, 2, 4, 56) XD2(16, 1, 4, 56) XD2(32, 1, 2, 56) XD2(16, 2, 2, 112) XD2(16,2,4,112)
    }
}
