// Project Neo: all experts of a short window in one launch, one card, the small formats (I3L8 and the D2L types), included by ops.cu after exone.cuh. It stands in for k_xe_gu / k_xf_gu,
// k_xe_dn / k_xf_dn and k_sw_dn. One block an SM, 20 warps:
//   gate, up   a warp takes a row of both matrices of one of the tokens' experts, the next one asked for before the one it has is multiplied
//   down       a block serves one token (number b % NT): some of its 2,048 rows, all eight experts of a row on a warp; the shared expert's rows fill the wait for the hidden values
// One kernel for all formats, and the products of each stand in it once for gate and up and once for down: a launch for each pair of formats has its code fetched anew (exhalf.cu: 23 or 35 us)
// The hidden values pass through a buffer full of a pattern that no result has (XO_HOLE); two in turn, each launch fills one and clears the other (k_ex_one).
// The products are those of k_xe_* / k_xf_*: grid bytes as denormals, activations scaled by 2^100, or 2^40 where 128 of them hold |x| >= 2^27. A token's results do not depend on the others
constexpr int XL_NW = 20, XL_B = 56, XL_T = 4, XL_M = 512, XL_R = (2048 + XL_B / XL_T - 1) / (XL_B / XL_T) + 1;
constexpr size_t XL_WORDS = (size_t)2 * XL_T * 8 * XL_M;

template <int T> struct XlRaw { using type = D2Raw; };
template <> struct XlRaw<T_I3L8> { using type = I3Slice; };
template <int T>
__device__ __forceinline__ void xl_load(const uint8_t* __restrict__ row, int i, typename XlRaw<T>::type& r) {
    if constexpr (T == T_I3L8) i3l_load<8>(row + (i >> 3) * 220, i & 7, r);
    else d2_load<T, true>(row, i, r);
}
template <int T, class XF>
__device__ __forceinline__ float xl_dot(const typename XlRaw<T>::type& r, const uint32_t* gT, const uint2* sm8, XF xv) {
    if constexpr (T == T_I3L8) {
        float a0 = 0.f, a1 = 0.f;
        xe_slice2(r, gT, xv, a0, a1);
        return xe_scale2(r, a0, a1);
    } else return xf_slice<T>(r, gT, sm8, xv);
}
// a warp's 32 x 4 activations: scaled, and the way back (stage.w: 2^49 or 2^109)
__device__ __forceinline__ float xl_scale(float4& v) {
    float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const bool big = mx >= 0x1p27f;
    const float sc = big ? 0x1p40f : 0x1p100f;
    v.x *= sc, v.y *= sc, v.z *= sc, v.w *= sc;
    return big ? 0x1p109f : 0x1p49f;
}
#ifdef NEO_TIMING
__device__ unsigned long long xl_ts[XL_B * 8];
__device__ __forceinline__ void xl_stamp(int k) {
    if (threadIdx.x) return;
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    xl_ts[blockIdx.x * 8 + k] = t;
}
#else
__device__ __forceinline__ void xl_stamp(int) {}
#endif
constexpr int XL_GW = qtab_grid_words<T_2SL>();
static_assert(XL_GW >= qtab_grid_words<T_I3L8>() && XL_GW >= qtab_grid_words<T_2XXL>() && XL_GW >= qtab_grid_words<T_2XSL>() && XL_GW >= qtab_grid_words<T_3XXL>(), "tables");
template <class F>
__device__ __forceinline__ void xl_type(int t, F f) {
    if (t == T_I3L8) f(std::integral_constant<int, T_I3L8>());
    else if (t == T_2SL) f(std::integral_constant<int, T_2SL>());
    else if (t == T_2XXL) f(std::integral_constant<int, T_2XXL>());
    else if (t == T_2XSL) f(std::integral_constant<int, T_2XSL>());
    else f(std::integral_constant<int, T_3XXL>());
}
template <int NT>
__global__ void __launch_bounds__(XL_NW * 32, 1)
    k_ex_low(int tg, int td, const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu, size_t rbg, const uint8_t* __restrict__ Wd, size_t rbd, const float* __restrict__ x, const int* __restrict__ ids,
             const float* __restrict__ w, const uint8_t* __restrict__ Ws, size_t rbs, const float* __restrict__ hs, const float* __restrict__ sg, float* hid, float* old, int nold, float* __restrict__ y,
             unsigned tag, unsigned* err) {
    constexpr int M = 2048;
    constexpr int NX = NT * 512 > 1024 ? NT * 512 : 1024;
    __shared__ __align__(16) float4 xs[NX];      // gate, up: [token][16 groups][32 slices]; down: [slot][16 groups][8 slices]
    __shared__ __align__(16) uint32_t gt[2][XL_GW];  // gate and up's, down's (the same one where the formats are the same)
    __shared__ uint2 sm[2][256];
    __shared__ __align__(16) float4 hh[128];     // the token's 512 hidden values of the shared expert
    __shared__ float bk[NT * 16 > 32 ? NT * 16 : 32], val[XL_R];
    __shared__ int id[NT * 8];
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5, b = blockIdx.x, me = b % NT, own = tg != td;
    xl_stamp(0);
    // ---- what everything needs, asked for at once
    constexpr int NL = (NT * 512 + XL_NW * 32 - 1) / (XL_NW * 32);
    float4 v[NL];
#pragma unroll
    for (int k = 0; k < NL; ++k) v[k] = xo_ldif((const float4*)x + tid + k * XL_NW * 32, tid + k * XL_NW * 32 < NT * 512);
    const int e = xo_ldif(ids + tid, tid < NT * 8);
    const float4 hv = xo_ldif((const float4*)(hs + (size_t)me * 512) + tid, tid < 128);
#pragma unroll 1
    for (int q = 0; q <= own; ++q)
        xl_type(q ? td : tg, [&](auto t) {
            constexpr int T = decltype(t)::value;
#pragma unroll 1
            for (int i = tid; i < qtab_grid_words<T>(); i += XL_NW * 32) gt[q][i] = __ldg(qtab_grid_src<T>() + i);
            if constexpr (T != T_I3L8) xd_mask_load<d2_src<T>()>(sm[q]);
        });
    if (tid < NT * 8) id[tid] = e;
#pragma unroll
    for (int k = 0; k < NL; ++k) {
        const int i = tid + k * XL_NW * 32;
        const float back = xl_scale(v[k]);
        if (i < NT * 512) xs[(i >> 9) * 512 + (i & 15) * 32 + ((i & 511) >> 4)] = v[k];
        if (!lane && i < NT * 512) bk[i >> 5] = back;
    }
    if (tid < 128) hh[(tid & 3) * 32 + (tid >> 2)] = hv;
    __syncthreads();
    xl_stamp(1);
    // ---- gate and up in turns; the next row is asked for before the one that is there is multiplied
    xl_type(tg, [&](auto tt) {
        constexpr int T = decltype(tt)::value;
        const int N = NT * 8 * XL_M, step = XL_NW * XL_B;
        static_assert(XL_NW * XL_B <= 8 * XL_M, "every warp has a row to begin with");
        typename XlRaw<T>::type rw;
        int at = wi * XL_B + b;
        auto ask = [&](const uint8_t* W, int i) { xl_load<T>(W + ((size_t)id[i >> 9] * XL_M + (i & 511)) * rbg, lane, rw); };
        ask(Wg, at);
        float gate = 0.f;
#pragma unroll 1
        for (int u = 0; at < N; u ^= 1) {
            const auto cur = rw;
            const int a = at, t = a >> 12, next = at + step;
            if (u) at = next;
            ask(u ? Wg : Wu, at < N ? at : a);  // without a branch, at which the compiler would wait for what is on its way; behind the last one its own row again
            const float z = xo_sum(xl_dot<T>(cur, gt[0], sm[0], [&](int j) { return xs[t * 512 + j * 32 + lane]; }) * bk[t * 16 + (lane >> 1)]);
            if (u && !lane) hid[a] = __fmul_rn(hct::silq_<true>(gate), z);
            gate = z;
        }
    });
    xl_stamp(2);
    // ---- down: the shared expert's rows, then the hidden values
    const int nb = (XL_B - me + NT - 1) / NT, ib = b / NT, r0 = ib * M / nb, nr = (ib + 1) * M / nb - r0, sl = lane >> 3, l8 = lane & 7;
    const float2 wt = make_float2(__ldcg(w + me * 8 + 2 * sl), __ldcg(w + me * 8 + 2 * sl + 1));
    const float gate = hct::sigq_<true>(__ldcg(sg + me));
#pragma unroll 1
    for (int r = wi; r < nr; r += XL_NW) {
        Q8Lw q;
        q8l_load(Ws + (size_t)(r0 + r) * rbs, 0, lane, q);
        float a[1] = {0.f};
        sw_dot<1, 1>(q, reinterpret_cast<const float4(&)[1][128]>(hh), lane, 32, a);
        const float s = xo_sum(a[0]);
        if (!lane) val[r] = __fmul_rn(s, gate);
    }
    __syncthreads();  // the activations make room
    xl_stamp(3);
    {
        const float* const hp = hid + me * 8 * XL_M;
        const uint4 h0 = xo_vol4(hp + 4 * tid);
        const bool two = tid + XL_NW * 32 < 1024;
        const float* const p1 = hp + 4 * (two ? tid + XL_NW * 32 : tid);
        const uint4 h1 = xo_vol4(p1);
        float4 f0 = xo_get(hp + 4 * tid, h0, tag, err), f1 = xo_get(p1, h1, tag, err);
        auto put = [&](int i, float4 f, bool is) {
            const float back = xl_scale(f);
            if (!is) return;
            xs[((i >> 7) * 16 + (i & 15)) * 8 + ((i & 127) >> 4)] = f;
            if (!lane) bk[i >> 5] = back;
        };
        put(tid, f0, true), put(tid + XL_NW * 32, f1, two);
    }
    xl_type(td, [&](auto tt) {
        constexpr int T = decltype(tt)::value;
        typename XlRaw<T>::type d[2];
        auto ask = [&](int r) {
#pragma unroll
            for (int q = 0; q < 2; ++q) xl_load<T>(Wd + ((size_t)id[me * 8 + 2 * sl + q] * M + r0 + r) * rbd, l8, d[q]);
        };
        ask(min(wi, nr - 1));
        __syncthreads();
        xl_stamp(4);
        const float w0 = wt.x * bk[8 * sl + (l8 >> 1)], w1 = wt.y * bk[8 * sl + 4 + (l8 >> 1)];
#pragma unroll 1
        for (int r = wi; r < nr; r += XL_NW) {
            const typename XlRaw<T>::type c[2] = {d[0], d[1]};
            ask(r + XL_NW < nr ? r + XL_NW : r);
            float s = 0.f;
#pragma unroll
            for (int q = 0; q < 2; ++q) s = fmaf(xl_dot<T>(c[q], gt[own], sm[own], [&](int j) { return xs[((2 * sl + q) * 16 + j) * 8 + l8]; }), q ? w1 : w0, s);
            s = xo_sum(s);
            if (!lane) val[r] = __fadd_rn(val[r], s);
        }
    });
    __syncthreads();
    xl_stamp(5);
    if (tid < nr) y[(size_t)me * M + r0 + tid] = val[tid];
    for (int i = b * XL_NW * 32 + tid; i < nold; i += XL_B * XL_NW * 32) ((uint32_t*)old)[i] = XO_HOLE;
}
