// Project Neo: windows of several tokens with whole IQ2 / IQ3 experts (one card), included by ops.cu after halfk.cuh. The tokens of a window
// share experts (16 tokens of an edit: 128 pairs of a token and an expert, about 55 different experts), and k_xf_* / k_xe_* decode a row again
// for every pair. Here the pairs are grouped by expert (k_gw_tiles) and a decoded row serves up to GW_C of them. The products, their
// order and the tree of the lanes' sums in k_gw_gu are those of k_xf_gu / k_xe_gu, so its results have the same bits.
constexpr int GW_C = 4, GW_NW = 16, GW_DW = 16;  // pairs of a tile; warps a block of the gate/up and of the down kernel

template <int T> __host__ __device__ constexpr bool gw_type() { return T == T_I3L8 || d2_type<T>(); }

struct GwTile {
    int e, n, p[GW_C];  // the expert, its pairs here (t * 8 + slot)
};
struct GwList {
    int n, taken;      // tiles; jobs handed out
    float sc[16];      // by token: the factor its activations get, 2^100, or 2^40 if it holds |x| >= 2^27 (xe_stage_scale)
    GwTile tile[128];
};

// block 0: the list of a window's pairs, sorted by expert; block 1 + t: token t's factor
__global__ void __launch_bounds__(128) k_gw_tiles(const int* __restrict__ ids, int np, const float* __restrict__ x, GwList* __restrict__ out) {
    __shared__ int id[128], order[128], first[128];
    const int p = threadIdx.x;
    if (blockIdx.x) {
        const int t = blockIdx.x - 1;
        const float4* const xp = (const float4*)(x + (size_t)t * 2048);
        bool big = false;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 v = __ldg(xp + 128 * i + p);
            big |= fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))) >= 0x1p27f;
        }
        const bool any = __syncthreads_or(big);
        if (p == 0) out->sc[t] = any ? 0x1p40f : 0x1p100f;
        return;
    }
    id[p] = p < np ? ids[p] : 1 << 20;
    first[p] = 0;
    __syncthreads();
    int less = 0, rank = 0, same = 0;
    for (int q = 0; q < np; ++q) {
        less += id[q] < id[p];
        same += id[q] == id[p];
        rank += id[q] == id[p] && q < p;
    }
    const int at = less + rank;
    const bool head = p < np && rank % GW_C == 0;
    if (p < np) order[at] = p, first[at] = head;
    __syncthreads();
    int n = 0, all = 0;
    for (int q = 0; q < np; ++q) n += first[q] && q < at, all += first[q];
    if (head) {
        GwTile tl;
        tl.e = id[p], tl.n = min(GW_C, same - rank);
#pragma unroll
        for (int k = 0; k < GW_C; ++k) tl.p[k] = order[min(at + k, np - 1)];
        out->tile[n] = tl;
    }
    if (p == 0) out->n = all, out->taken = 0;
}

// xf_slice / xe_slice2 + xe_scale2 for NR rows (a gate and its up row: one read of the activations serves both) and NC columns: xv(c, j) are
// the 4 activations j of column c
template <int T, int NC, int NR, int NP, class R, class XF>
__device__ __forceinline__ void gw_slice(const R (&r)[NR], const uint32_t* __restrict__ gT, const uint2* __restrict__ sm8, XF xv, float (&s)[NR][NP]) {
    constexpr bool I3 = T == T_I3L8;
    constexpr int GS = I3 || T == T_2XXL || T == T_3XXL ? 4 : 2;  // groups of 8 values a scale
#pragma unroll
    for (int b0 = 0; b0 < 8; b0 += GS) {
        const int b = I3 ? 4 - b0 : b0;  // xe_scale2 is compiled to d0 a0 + (d1 a1): the second half first
        float a[NR][NC];
#pragma unroll
        for (int t = b; t < b + GS; ++t) {
            uint2 g[NR], m[NR];
#pragma unroll
            for (int q = 0; q < NR; ++q) {
                if constexpr (I3) {
                    g[q].x = *(const uint32_t*)((const uint8_t*)gT + (i3_win(r[q].w, 18 * t - 2) & 0x7FCu));
                    g[q].y = *(const uint32_t*)((const uint8_t*)gT + (i3_win(r[q].w, 18 * t + 7) & 0x7FCu));
                    const uint32_t sg = t < 4 ? r[q].s0 : r[q].s1;  // the sign of value k at bit 8 k + 7
                    m[q].x = sg << (2 * (t % 4)), m[q].y = sg << (2 * (t % 4) + 1);
                } else {
                    const uint32_t ix = d2_idx<T>(r[q], t);
                    if constexpr (T == T_3XXL) g[q] = make_uint2(gT[ix & 255], gT[ix >> 8]);
                    else g[q] = ((const uint2*)gT)[ix];
                    m[q] = sm8[d2_sgn<T>(r[q], t)];
                }
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float v[NR][4];
#pragma unroll
                for (int q = 0; q < NR; ++q) {
                    const uint32_t gg = h ? g[q].y : g[q].x, mm = (h ? m[q].y : m[q].x) & 0x80808080u;
                    v[q][0] = __uint_as_float(i3l_prmt(gg, mm, 0x4880)), v[q][1] = __uint_as_float(i3l_prmt(gg, mm, 0x5881));
                    v[q][2] = __uint_as_float(i3l_prmt(gg, mm, 0x6882)), v[q][3] = __uint_as_float(i3l_prmt(gg, mm, 0x7883));
                }
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const float4 x = xv(c, 2 * t + h);
#pragma unroll
                    for (int q = 0; q < NR; ++q)
                        a[q][c] = fmaf(v[q][3], x.w, fmaf(v[q][2], x.z, fmaf(v[q][1], x.y, fmaf(v[q][0], x.x, t == b && !h ? 0.f : a[q][c]))));
                }
            }
        }
#pragma unroll
        for (int q = 0; q < NR; ++q) {
            float d;
            if constexpr (I3) d = __half2float(__ushort_as_half((unsigned short)r[q].d)) * (float)(1 + 2 * ((r[q].sc >> b) & 15));
            else d = d2_scale<T>(r[q], b / 2);
#pragma unroll
            for (int c = 0; c < NC; ++c) s[q][c] = b0 == 0 ? d * a[q][c] : fmaf(d, a[q][c], s[q][c]);
        }
    }
}
template <class F> __device__ __forceinline__ void gw_width(int n, F& f) {
    if (n == 1) f(KwN<1>{});
    else if (n == 2) f(KwN<2>{});
    else if (n == 3) f(KwN<3>{});
    else f(KwN<4>{});
}
template <int T, class R>
__device__ __forceinline__ void gw_load(const uint8_t* __restrict__ row, int l, R& r) {
    if constexpr (T == T_I3L8) i3l_load<8>(row + (l >> 3) * 220, l & 7, r);
    else d2_load<T, true>(row, l, r);
}
template <int T> __host__ __device__ constexpr int gw_sb() { return T == T_I3L8 ? 110 : sb_bytes<T>(); }

// gate/up, K = 2048, M = 512: h[pair][row]. A job: 1 / PARTS of the rows for a tile; a block asks for its next job while it works on one
template <int T>
__global__ void __launch_bounds__(GW_NW * 32, 1) k_gw_gu(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu, const float* __restrict__ x,
                                                         GwList* __restrict__ list, float* __restrict__ h, int PARTS) {
    constexpr int M = 512, RB = 8 * gw_sb<T>();
    const int RP = M / PARTS, NU = RP / GW_NW;
    __shared__ __align__(16) uint32_t gT[hk_gw<T>()];
    __shared__ uint2 sm8[T == T_I3L8 ? 1 : 256];
    __shared__ float4 xsh[GW_C][512];
    __shared__ float sback[GW_C];
    __shared__ int pr[GW_C], sj;
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5, jobs = list->n * PARTS;
    int next = 0;
    if (threadIdx.x == 0) next = atomicAdd(&list->taken, 1);
    hk_tables<T>(gT, sm8);
    for (;;) {
        if (threadIdx.x == 0) sj = next;
        __syncthreads();
        const int j = sj;
        if (j >= jobs) return;
        if (threadIdx.x == 0) next = atomicAdd(&list->taken, 1);
        const GwTile* const tp = &list->tile[j / PARTS];
        const int e = tp->e, n = tp->n;
        const int u0 = (j % PARTS) * RP + wi;
        typename HkRaw<T>::type rw[2];
        auto fetch = [&](int u) {
            const size_t o = (size_t)(uint32_t)(e * M + u) * RB;
            gw_load<T>(Wg + o, lane, rw[0]);
            gw_load<T>(Wu + o, lane, rw[1]);
        };
        fetch(u0);
        // warps CW c .. CW c + CW - 1 stage column c, each thread FL times 4 values
        constexpr int CW = GW_NW / GW_C, CT = CW * 32, FL = 512 / CT;
        const int c = wi / CW, k = threadIdx.x % CT;
        if (c < n) {
            const int pc = tp->p[c];
            const float sc = list->sc[pc / 8];
            const float4* const xp = (const float4*)(x + (size_t)(pc / 8) * 2048);
            if (k == 0) pr[c] = pc, sback[c] = sc == 0x1p40f ? 0x1p109f : 0x1p49f;
            float4 v[FL];
#pragma unroll
            for (int f = 0; f < FL; ++f) v[f] = __ldg(xp + f * CT + k);
#pragma unroll
            for (int f = 0; f < FL; ++f) {
                const int i = f * CT + k;
                xsh[c][(i % 16) * 32 + i / 16] = make_float4(v[f].x * sc, v[f].y * sc, v[f].z * sc, v[f].w * sc);
            }
        }
        __syncthreads();
        auto rows = [&](auto w) {
            constexpr int NC = decltype(w)::value, NP = NC == 3 ? 4 : NC;
            auto xv = [&](int cc, int jj) { return xsh[cc][jj * 32 + lane]; };
            const int cc = lane / (32 / NP);
            // the lanes' sums, in the order 16, 8, 4, 2, 1 as in k_xf_gu; lane keeps column cc's
            auto sum = [&](float (&a)[NP]) {
                rs_stage<NP / 2, 16>(a, lane);
                float v = a[0];
#pragma unroll
                for (int o = 16 / NP; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                return v;
            };
            for (int i = 0; i < NU; ++i) {
                const int u = u0 + i * GW_NW;
                float a[2][NP];
                if constexpr (NC == 3) a[0][3] = a[1][3] = 0.f;
                const typename HkRaw<T>::type cur[2] = {rw[0], rw[1]};
                if (i + 1 < NU) fetch(u + GW_NW);
                gw_slice<T, NC>(cur, gT, sm8, xv, a);
                const float vg = sum(a[0]), vu = sum(a[1]);
                if (lane % (32 / NP) == 0 && cc < n) {
                    const float back = sback[cc];
                    h[(size_t)pr[cc] * M + u] = silu(vg * back) * (vu * back);
                }
            }
        };
        gw_width(n, rows);
        __syncthreads();
    }
}

// down, K = 512, M = 2048: yp[pair][row]; lane = (row q = lane / 8, slice l = lane % 8). The jobs go on where the gate/up kernel's ended: from = its
// parts << 16 | its blocks (each took one job too many), -1 if it did not run
template <int T>
__global__ void __launch_bounds__(GW_DW * 32, 2) k_gw_dn(const uint8_t* __restrict__ Wd, const float* __restrict__ h, GwList* __restrict__ list, int from,
                                                         float* __restrict__ yp, int PARTS) {
    constexpr int M = 2048, RB = 2 * gw_sb<T>();
    const int RP = M / PARTS, NU = RP / (4 * GW_DW);
    __shared__ __align__(16) uint32_t gT[hk_gw<T>()];
    __shared__ uint2 sm8[T == T_I3L8 ? 1 : 256];
    __shared__ float4 xsh[GW_C][128];
    __shared__ float smax[GW_DW], sback[GW_C];
    __shared__ int pr[GW_C], sj;
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5, l = lane % 8, all = list->n, jobs = all * PARTS;
    from = from < 0 ? 0 : all * (from >> 16) + (from & 0xffff);
    int next = 0;
    if (threadIdx.x == 0) next = atomicAdd(&list->taken, 1);
    hk_tables<T>(gT, sm8);
    for (;;) {
        if (threadIdx.x == 0) sj = next - from;
        __syncthreads();
        const int j = sj;
        if (j >= jobs) return;
        if (threadIdx.x == 0) next = atomicAdd(&list->taken, 1);
        const GwTile* const tp = &list->tile[j / PARTS];
        const int e = tp->e, n = tp->n;
        const int r0 = (j % PARTS) * RP + 4 * wi + lane / 8;
        typename HkRaw<T>::type rw[1];
        auto fetch = [&](int r) {
            const uint8_t* row = Wd + (size_t)(uint32_t)(e * M + r) * RB;
            if constexpr (T == T_I3L8) i3l_load<8>(row, l, rw[0]);
            else d2_load<T, true>(row, l, rw[0]);
        };
        fetch(r0);
        const int c = wi / 4, k = threadIdx.x % 128;
        const bool mine = c < n;
        float4 v;
        if (mine) {
            const int pc = tp->p[c];
            if (k == 0) pr[c] = pc;
            v = __ldg((const float4*)(h + (size_t)pc * 512) + k);
            float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            if (lane == 0) smax[wi] = mx;
        }
        __syncthreads();
        if (mine) {
            float mx = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) mx = fmaxf(mx, smax[4 * c + i]);
            const bool big = mx >= 0x1p27f;
            const float sc = big ? 0x1p40f : 0x1p100f;
            if (k == 0) sback[c] = big ? 0x1p109f : 0x1p49f;
            xsh[c][(k % 16) * 8 + k / 16] = make_float4(v.x * sc, v.y * sc, v.z * sc, v.w * sc);
        }
        __syncthreads();
        auto rows = [&](auto w) {
            constexpr int NC = decltype(w)::value, NP = NC == 3 ? 4 : NC;
            auto xv = [&](int cc, int jj) { return xsh[cc][jj * 8 + l]; };
            const int cc = l / (8 / NP);
            for (int i = 0; i < NU; ++i) {
                const int r = r0 + i * 4 * GW_DW;
                float a[1][NP];
                if constexpr (NC == 3) a[0][3] = 0.f;
                const typename HkRaw<T>::type cur[1] = {rw[0]};
                if (i + 1 < NU) fetch(r + 4 * GW_DW);
                gw_slice<T, NC>(cur, gT, sm8, xv, a);
                rs_stage<NP / 2, 4>(a[0], lane);
                float v = a[0][0];
#pragma unroll
                for (int o = 4 / NP; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (l % (8 / NP) == 0 && cc < n) yp[(size_t)pr[cc] * M + r] = v * sback[cc];
            }
        };
        gw_width(n, rows);
        __syncthreads();
    }
}

// a token's experts by their weights: the arithmetic of xe_slot_sum
__global__ void __launch_bounds__(256) k_gw_combine(const float* __restrict__ yp, const float* __restrict__ w, float* __restrict__ y) {
    const int t = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    float4 v[8];
    float wk[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = __ldg((const float4*)(yp + (size_t)(t * 8 + k) * 2048) + i), wk[k] = __ldg(w + t * 8 + k);
    auto sum = [&](auto f) {
        float p[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) p[s] = fmaf(f(v[2 * s + 1]), wk[2 * s + 1], f(v[2 * s]) * wk[2 * s]);
        return (p[0] + p[1]) + (p[2] + p[3]);
    };
    ((float4*)(y + (size_t)t * 2048))[i] = make_float4(sum([](const float4& a) { return a.x; }), sum([](const float4& a) { return a.y; }),
                                                       sum([](const float4& a) { return a.z; }), sum([](const float4& a) { return a.w; }));
}
