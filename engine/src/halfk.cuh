// Project Neo: decode / window kernels for the IQ2 / IQ3 expert halves of two cards, included by ops.cu after d2k.cuh and kq.cuh. The products
// are fp16 pairs with the activations staged as in kqwin.cuh (a grid's byte v is the denormal v 2^-24); the work is dealt out as in k_kq_gu3 / k_kq_dn3:
// a half has few rows, so a unit u runs on warp (u / blocks) % NW of block u % blocks, and the next row is asked for before the current one is used.
constexpr int HK_NW = 12, HK_M = 256;

template <int T> struct HkRaw { using type = D2Raw; };
template <> struct HkRaw<T_I3L8> { using type = I3Slice; };
template <int T> __host__ __device__ constexpr int hk_gw() { return T == T_I3L8 ? 512 : qtab_grid_words<T>(); }

// 8 values (group t of a slice) as 4 fp16 pairs v 2^-24, in the order kqwin.cuh stages activations: 0 and 2, 1 and 3, 4 and 6, 5 and 7
template <int T, class R>
__device__ __forceinline__ void hk_group(const R& r, int t, const uint32_t* __restrict__ gT, const uint2* __restrict__ sm8, uint32_t (&f)[4]) {
    uint2 g, m;
    if constexpr (T == T_I3L8) {
        g.x = *(const uint32_t*)((const uint8_t*)gT + (i3_win(r.w, 18 * t - 2) & 0x7FCu));
        g.y = *(const uint32_t*)((const uint8_t*)gT + (i3_win(r.w, 18 * t + 7) & 0x7FCu));
        const uint32_t s = t < 4 ? r.s0 : r.s1;
        m.x = s << (2 * (t % 4)), m.y = s << (2 * (t % 4) + 1);  // the sign of value k at bit 8 k + 7
    } else {
        const uint32_t ix = d2_idx<T>(r, t);
        if constexpr (T == T_3XXL) g = make_uint2(gT[ix & 255], gT[ix >> 8]);
        else g = ((const uint2*)gT)[ix];
        m = sm8[d2_sgn<T>(r, t)];
    }
    f[0] = (g.x & 0x00ff00ffu) | ((m.x << 8) & 0x80008000u), f[1] = ((g.x >> 8) & 0x00ff00ffu) | (m.x & 0x80008000u);
    f[2] = (g.y & 0x00ff00ffu) | ((m.y << 8) & 0x80008000u), f[3] = ((g.y >> 8) & 0x00ff00ffu) | (m.y & 0x80008000u);
}
template <int T, class R>
__device__ __forceinline__ float hk_scale(const R& r, int t) {
    if constexpr (T == T_I3L8) return __half2float(__ushort_as_half((unsigned short)r.d)) * (float)(1 + 2 * ((r.sc >> (t & 4)) & 15));
    else return d2_scale<T>(r, t / 2);
}
// a lane's 64 values against NC columns, as kw_slice: xs from entry e on, inverse scales xi
template <int T, int NC, class R, int KC, int NS, int NX>
__device__ __forceinline__ void hk_slice(const R& r, const uint32_t* __restrict__ gT, const uint2* __restrict__ sm8, int e, const uint4 (&xs)[KC][NS],
                                         const float (&xi)[KC][NX], float (&acc)[NC]) {
    constexpr int GS = T == T_2XSL || T == T_2SL ? 2 : 4;  // groups a scale
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.f;
#pragma unroll
    for (int b = 0; b < 8; b += GS) {
        half2 a[NC];
#pragma unroll
        for (int t = b; t < b + GS; ++t) {
            uint32_t f[4];
            hk_group<T>(r, t, gT, sm8, f);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const uint4 v = xs[c][t * (NS / 8) + e / 8];
                a[c] = t == b ? __hmul2(*(const half2*)&f[0], *(const half2*)&v.x) : __hfma2(*(const half2*)&f[0], *(const half2*)&v.x, a[c]);
                a[c] = __hfma2(*(const half2*)&f[1], *(const half2*)&v.y, a[c]);
                a[c] = __hfma2(*(const half2*)&f[2], *(const half2*)&v.z, a[c]);
                a[c] = __hfma2(*(const half2*)&f[3], *(const half2*)&v.w, a[c]);
            }
        }
        const float d = hk_scale<T>(r, b);
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] += (__low2float(a[c]) + __high2float(a[c])) * (d * xi[c][e / 32]);
    }
}
// a warp stages 256 activations: kw_stage without the sums, which only the K-quants need
template <int KC, int NS, int NX>
__device__ __forceinline__ void hk_stage(const float* p, int lane, int c, int h, uint4 (&xs)[KC][NS], float (&xi)[KC][NX]) {
    const float4 a = __ldg((const float4*)(p + 8 * lane)), b = __ldg((const float4*)(p + 8 * lane) + 1);
    float mx = fmaxf(fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))), fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
#pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const int e = mx > 0.f && mx < INFINITY ? min(max(141 - (int)((__float_as_uint(mx) >> 23) & 255), -90), 90) : 0;
    const float sc = __uint_as_float((uint32_t)(127 + e) << 23);
    const half2 h0 = __floats2half2_rn(a.x * sc, a.z * sc), h1 = __floats2half2_rn(a.y * sc, a.w * sc), h2 = __floats2half2_rn(b.x * sc, b.z * sc),
                h3 = __floats2half2_rn(b.y * sc, b.w * sc);
    xs[c][kw_at<NS>(32 * h + lane)] = make_uint4(*(const uint32_t*)&h0, *(const uint32_t*)&h1, *(const uint32_t*)&h2, *(const uint32_t*)&h3);
    if (lane == 0) xi[c][h] = __uint_as_float((uint32_t)(127 + 24 - e) << 23);
}
// slice `lane` of a gate/up row in the one-card layout
template <int T, class R>
__device__ __forceinline__ void hk_load_gu(const uint8_t* __restrict__ row, int lane, R& r) {
    if constexpr (T == T_I3L8) i3l_load<8>(row + (lane >> 3) * 220, lane & 7, r);
    else d2_load<T, true>(row, lane, r);
}
template <int T, class R>
__device__ __forceinline__ void hk_load_dn(const uint8_t* __restrict__ row, int l, R& r) {
    if constexpr (T == T_I3L8) h_load(row, l, r);
    else h_load<T>(row, l, r);
}
template <int T> __host__ __device__ constexpr int hk_rb() { return 8 * (T == T_I3L8 ? 110 : sb_bytes<T>()); }
template <int T>
__device__ __forceinline__ void hk_tables(uint32_t* gT, uint2* sm8) {
    if constexpr (T == T_I3L8) {
        for (int i = threadIdx.x; i < 512; i += blockDim.x) gT[i] = iq3s_grid[i];
    } else {
        for (int i = threadIdx.x; i < hk_gw<T>(); i += blockDim.x) gT[i] = __ldg(qtab_grid_src<T>() + i);
        xd_mask_load<d2_src<T>()>(sm8);
    }
}
// gate/up, K = 2048, 256 rows an expert (layouts of one card): lane l takes slice l
template <int T>
__global__ void __launch_bounds__(HK_NW * 32, 2) k_hk_gu(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu, const float* __restrict__ x,
                                                         const int* __restrict__ ids, float* __restrict__ h) {
    constexpr int N = 8 * HK_M;
    __shared__ __align__(16) uint32_t gT[hk_gw<T>()];
    __shared__ uint2 sm8[T == T_I3L8 ? 1 : 256];
    __shared__ uint4 xs[1][256];
    __shared__ float xi[1][8];
    const int t = blockIdx.y, lane = threadIdx.x & 31, wi = threadIdx.x >> 5, step = HK_NW * gridDim.x;
    const int* const id = ids + t * 8;
    typename HkRaw<T>::type rw;
    auto fetch = [&](const uint8_t* W, int u) {
        hk_load_gu<T>(W + (size_t)(uint32_t)((id[u / HK_M] * HK_M) | (u % HK_M)) * hk_rb<T>(), lane, rw);
    };
    auto row = [&] {
        float a[1];
        hk_slice<T, 1>(rw, gT, sm8, 8 * lane, xs, xi, a);
        return a[0];
    };
    int u = wi * gridDim.x + blockIdx.x;
    if (u >= N) u = N - 1;  // more warps than rows: the last row once more, all alike
    fetch(Wg, u);
    hk_tables<T>(gT, sm8);
    if (wi < 8) hk_stage(x + (size_t)t * 2048 + 256 * wi, lane, 0, wi, xs, xi);
    __syncthreads();
    auto total = [&](float v) {
#pragma unroll
        for (int k = 1; k < 32; k <<= 1) v += __shfl_xor_sync(0xffffffffu, v, k);
        return v;
    };
    float* const ht = h + (size_t)t * N;
    for (;;) {
        const float a = row();
        fetch(Wu, u);
        const float vg = total(a), b = row();
        const int cur = u;
        u += step;
        if (u < N) fetch(Wg, u);
        const float vu = total(b);
        if (lane == 0) ht[cur] = silu(vg) * vu;
        if (u >= N) break;
    }
}
// down, K = 256 (half.cuh): unit = row; lane = slot lane / 4, slice lane % 4
template <int T>
__global__ void __launch_bounds__(HK_NW * 32, 2) k_hk_dn(const uint8_t* __restrict__ Wd, const float* __restrict__ h, const int* __restrict__ ids,
                                                         const float* __restrict__ w, float* __restrict__ y) {
    constexpr int M = 2048;
    __shared__ __align__(16) uint32_t gT[hk_gw<T>()];
    __shared__ uint2 sm8[T == T_I3L8 ? 1 : 256];
    __shared__ uint4 xs[1][256];
    __shared__ float xi[1][8];
    const int t = blockIdx.y, lane = threadIdx.x & 31, wi = threadIdx.x >> 5, s = lane >> 2;
    int r = wi * gridDim.x + blockIdx.x;
    const uint8_t* p = Wd + (size_t)(uint32_t)(ids[t * 8 + s] * M + r) * h_rb<T>();
    const uint32_t dp = HK_NW * gridDim.x * h_rb<T>();
    typename HkRaw<T>::type rd;
    auto fetch = [&] { hk_load_dn<T>(p, lane & 3, rd); };
    if (r < M) fetch();
    hk_tables<T>(gT, sm8);
    if (wi < 8) hk_stage(h + (size_t)t * (8 * HK_M) + 256 * wi, lane, 0, wi, xs, xi);
    __syncthreads();
    const float wt = w[t * 8 + s];
    float* const yt = y + (size_t)t * M;
    while (r < M) {
        float a[1];
        hk_slice<T, 1>(rd, gT, sm8, 8 * lane, xs, xi, a);
        float acc = a[0] * wt;
        const int cur = r;
        r += HK_NW * gridDim.x, p += dp;
        if (r < M) fetch();
#pragma unroll
        for (int k = 1; k < 32; k <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, k);
        if (lane == 0) yt[cur] = acc;
    }
}

// Wide windows: the pairs of a token and an expert grouped by expert as in kqwin.cuh (k_kw_tiles), a decoded row for up to KW_C of them
template <int T>
__global__ void __launch_bounds__(KW_GW * 32, 1) k_hw_gu(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu, const float* __restrict__ x,
                                                         const int* __restrict__ order, const GTile* __restrict__ tiles, const int* __restrict__ ntiles,
                                                         float* __restrict__ h) {
    __shared__ __align__(16) uint32_t gT[hk_gw<T>()];
    __shared__ uint2 sm8[T == T_I3L8 ? 1 : 256];
    __shared__ uint4 xs[KW_C][256];
    __shared__ float xi[KW_C][8];
    __shared__ int pr[KW_C];
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5, jobs = *ntiles * KW_PARTS;
    constexpr int UP = HK_M / KW_PARTS, NU = UP / KW_GW;
    hk_tables<T>(gT, sm8);
    for (int j = blockIdx.x; j < jobs; j += gridDim.x) {
        const GTile tl = tiles[j / KW_PARTS];
        const int u0 = (j % KW_PARTS) * UP + wi;
        typename HkRaw<T>::type rw;
        auto fetch = [&](const uint8_t* W, int u) { hk_load_gu<T>(W + (size_t)(uint32_t)(tl.e * HK_M + u) * hk_rb<T>(), lane, rw); };
        fetch(Wg, u0);
        if (threadIdx.x < tl.cnt) pr[threadIdx.x] = order[tl.start + threadIdx.x];
        __syncthreads();
        for (int q = wi; q < tl.cnt * 8; q += KW_GW) hk_stage(x + (size_t)(pr[q / 8] / 8) * 2048 + 256 * (q % 8), lane, q / 8, q % 8, xs, xi);
        __syncthreads();
        auto rows = [&](auto w) {
            constexpr int NC = decltype(w)::value;
            for (int i = 0; i < NU; ++i) {
                const int u = u0 + i * KW_GW;
                float ag[NC], au[NC];
                auto cur = rw;
                fetch(Wu, u);
                hk_slice<T, NC>(cur, gT, sm8, 8 * lane, xs, xi, ag);
                cur = rw;
                if (i + 1 < NU) fetch(Wg, u + KW_GW);
                hk_slice<T, NC>(cur, gT, sm8, 8 * lane, xs, xi, au);
                rs_stage<NC / 2, 16>(ag, lane);
                rs_stage<NC / 2, 16>(au, lane);
                float vg = ag[0], vu = au[0];
#pragma unroll
                for (int o = 16 / NC; o; o >>= 1) vg += __shfl_xor_sync(0xffffffffu, vg, o), vu += __shfl_xor_sync(0xffffffffu, vu, o);
                const int c = lane / (32 / NC);
                if (lane % (32 / NC) == 0 && c < tl.cnt) h[(size_t)pr[c] * HK_M + u] = silu(vg) * vu;
            }
        };
        kw_width(tl.cnt, rows);
        __syncthreads();
    }
}
template <int T>
__global__ void __launch_bounds__(KW_NW * 32, 1) k_hw_dn(const uint8_t* __restrict__ Wd, const float* __restrict__ h, const int* __restrict__ order,
                                                         const GTile* __restrict__ tiles, const int* __restrict__ ntiles, float* __restrict__ yp) {
    __shared__ __align__(16) uint32_t gT[hk_gw<T>()];
    __shared__ uint2 sm8[T == T_I3L8 ? 1 : 256];
    __shared__ uint4 xs[KW_C][32];
    __shared__ float xi[KW_C][1];
    __shared__ int pr[KW_C];
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5, jobs = *ntiles * KW_PARTS;
    constexpr int M = 2048, RP = M / KW_PARTS, NU = RP / (8 * KW_NW);
    hk_tables<T>(gT, sm8);
    for (int j = blockIdx.x; j < jobs; j += gridDim.x) {
        const GTile tl = tiles[j / KW_PARTS];
        const int r0 = (j % KW_PARTS) * RP + 8 * wi + (lane >> 2);
        typename HkRaw<T>::type rw;
        auto fetch = [&](int r) { hk_load_dn<T>(Wd + (size_t)(uint32_t)(tl.e * M + r) * h_rb<T>(), lane & 3, rw); };
        fetch(r0);
        if (threadIdx.x < tl.cnt) pr[threadIdx.x] = order[tl.start + threadIdx.x];
        __syncthreads();
        if (wi < tl.cnt) hk_stage(h + (size_t)pr[wi] * HK_M, lane, wi, 0, xs, xi);
        __syncthreads();
        auto rows = [&](auto w) {
            constexpr int NC = decltype(w)::value;
            for (int i = 0; i < NU; ++i) {
                const int r = r0 + i * 8 * KW_NW;
                float a[NC];
                const auto cur = rw;
                if (i + 1 < NU) fetch(r + 8 * KW_NW);
                hk_slice<T, NC>(cur, gT, sm8, 8 * (lane & 3), xs, xi, a);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    float v = a[c];
                    v += __shfl_xor_sync(0xffffffffu, v, 1);
                    v += __shfl_xor_sync(0xffffffffu, v, 2);
                    if (!(lane & 3) && c < tl.cnt) yp[(size_t)pr[c] * M + r] = v;
                }
            }
        };
        kw_width(tl.cnt, rows);
        __syncthreads();
    }
}
static int hk_blocks(int T, bool gu) {  // blocks for a token
    static const int a = env_int("NEO_HK_GU", 0), b = env_int("NEO_HK_DN", 0);
    if (const int f = gu ? a : b) return f;
    return T == 1 ? 112 : T <= 3 ? 56 : 28;
}
static bool hk_on() {
    static const int on = env_int("NEO_HALF", 1);
    return on != 0;
}
// 0: not a half this file's kernels take
static bool hk_gate_up(const DW& g, const DW& u, const float* x, const int* ids, float* h, int T, cudaStream_t st) {
    if (!hk_on() || g.M != HK_M || g.K != 2048 || u.type != g.type) return false;
#define HK(t) case t: k_hk_gu<t><<<dim3(hk_blocks(T, true), T), HK_NW * 32, 0, st>>>(g.d, u.d, x, ids, h); break
    switch (g.type) { HK(T_I3L8); HK(T_2XXL); HK(T_2XSL); HK(T_2SL); HK(T_3XXL); default: return false; }
#undef HK
    CK(cudaGetLastError());
    return true;
}
static bool hk_down(const DW& d, const float* h, const int* ids, const float* w, float* y, int T, cudaStream_t st) {
    if (d.type < 200) return false;
#define HK(t) case t + T_HALF: k_hk_dn<t><<<dim3(hk_blocks(T, false), T), HK_NW * 32, 0, st>>>(d.d, h, ids, w, y); break
    switch (d.type) { HK(T_I3L8); HK(T_2XXL); HK(T_2XSL); HK(T_2SL); HK(T_3XXL); default: throw std::runtime_error("moe: unknown half"); }
#undef HK
    CK(cudaGetLastError());
    return true;
}
