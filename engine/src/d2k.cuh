// Project Neo: decode / window expert kernels for the D2L types (d2l.cuh), included by ops.cu after the k_xe_* kernels,
// whose structure they share: the token's activations scaled by 2^100 (2^40 if it holds |x| >= 2^27) in shared memory, a
// lane takes a 64-value slice straight from global memory, grid bytes used as denormals with the sign moved in by a PRMT.
// The products are those of k_xd_*; the fp32 summation order differs (per slice, then across the lanes).

// the 8 groups of slice r times xv(j) (j = 0-15: 4 activations each): sum of scale * (sum of the group's products)
template <int T, class XF>
__device__ __forceinline__ float xf_slice(const D2Raw& r, const uint32_t* __restrict__ gT, const uint2* __restrict__ sm8, XF xv) {
    constexpr int GS = (T == T_2XXL || T == T_3XXL) ? 4 : 2;  // groups per scale
    float s = 0.f;
#pragma unroll
    for (int b = 0; b < 8; b += GS) {
        float a = 0.f;
#pragma unroll
        for (int t = b; t < b + GS; ++t) {
            const uint32_t ix = d2_idx<T>(r, t);
            uint2 g;
            if constexpr (T == T_3XXL) g = make_uint2(gT[ix & 255], gT[ix >> 8]);
            else g = ((const uint2*)gT)[ix];
            const uint2 m = sm8[d2_sgn<T>(r, t)];
            const float4 p = xv(2 * t), q = xv(2 * t + 1);
            a = fmaf(__uint_as_float(i3l_prmt(g.x, m.x, 0x4880)), p.x, a);
            a = fmaf(__uint_as_float(i3l_prmt(g.x, m.x, 0x5881)), p.y, a);
            a = fmaf(__uint_as_float(i3l_prmt(g.x, m.x, 0x6882)), p.z, a);
            a = fmaf(__uint_as_float(i3l_prmt(g.x, m.x, 0x7883)), p.w, a);
            a = fmaf(__uint_as_float(i3l_prmt(g.y, m.y, 0x4880)), q.x, a);
            a = fmaf(__uint_as_float(i3l_prmt(g.y, m.y, 0x5881)), q.y, a);
            a = fmaf(__uint_as_float(i3l_prmt(g.y, m.y, 0x6882)), q.z, a);
            a = fmaf(__uint_as_float(i3l_prmt(g.y, m.y, 0x7883)), q.w, a);
        }
        s = fmaf(d2_scale<T>(r, b / 2), a, s);
    }
    return s;
}

// gate/up, K = 2048: unit = (slot of token t, row); lane l takes slice l of the gate and the up row
template <int T>
__global__ void __launch_bounds__(XE_NW * 32, 2) k_xf_gu(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                                                         size_t rb, int M, const float* __restrict__ x,
                                                         const int* __restrict__ ids, float* __restrict__ h, int per_warp) {
    constexpr int GW = qtab_grid_words<T>();
    __shared__ __align__(16) uint32_t gT[GW];
    __shared__ uint2 sm8[256];
    __shared__ float4 xsh[16 * 32];
    __shared__ float smax[XE_NW];
    const int t = blockIdx.y, lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    for (int i = threadIdx.x; i < GW; i += blockDim.x) gT[i] = __ldg(qtab_grid_src<T>() + i);
    xd_mask_load<d2_src<T>()>(sm8);
    const float* xt = x + (size_t)t * 2048;
    float sc, back;
    xe_stage_scale(xt, 512, smax, XE_NW, sc, back);
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        float4 v = __ldg((const float4*)xt + i);  // values 4i..4i+3: lane i / 16, group i % 16
        v.x *= sc; v.y *= sc; v.z *= sc; v.w *= sc;
        xsh[(i % 16) * 32 + i / 16] = v;
    }
    __syncthreads();
    int u = per_warp ? (blockIdx.x * XE_NW + wi) * per_warp : wi * gridDim.x + blockIdx.x;  // 0: a row to each warp in turn
    const int step = per_warp ? 1 : XE_NW * gridDim.x, uend = per_warp ? min(u + per_warp, 8 * M) : 8 * M;
    for (; u < uend; u += step) {
        const int ts = t * 8 + u / M, r = u % M;
        const size_t ro = ((size_t)ids[ts] * M + r) * rb;
        D2Raw sg, su;
        d2_load<T, true>(Wg + ro, lane, sg);
        d2_load<T, true>(Wu + ro, lane, su);
        auto xv = [&](int j) { return xsh[j * 32 + lane]; };
        const float vg = xf_slice<T>(sg, gT, sm8, xv), vu = xf_slice<T>(su, gT, sm8, xv);
        const bool hi = lane & 16;  // lanes < 16 sum gate, >= 16 up after the first exchange
        float keep = hi ? vu : vg;
        keep += __shfl_xor_sync(0xffffffffu, hi ? vg : vu, 16);
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) keep += __shfl_xor_sync(0xffffffffu, keep, o);
        const float other = __shfl_xor_sync(0xffffffffu, keep, 16);
        if (lane == 0) h[(size_t)ts * M + r] = silu(keep * back) * (other * back);
    }
}

// down, K = 512: unit = row; lane = (slot pair sh = lane / 8, slice l = lane % 8): slots 2 sh, 2 sh + 1
template <int T, bool SLOTS>
__global__ void __launch_bounds__(XE_NW * 32, 2) k_xf_dn(const uint8_t* __restrict__ Wd, size_t rb, int M,
                                                         const float* __restrict__ h, const int* __restrict__ ids,
                                                         const float* __restrict__ w, float* __restrict__ y, int per_warp) {
    constexpr int GW = qtab_grid_words<T>();
    __shared__ __align__(16) uint32_t gT[GW];
    __shared__ uint2 sm8[256];
    __shared__ float4 xsh[8 * 16 * 8];
    __shared__ float smax[XE_NW];
    const int t = blockIdx.y, lane = threadIdx.x & 31, wi = threadIdx.x >> 5, sh = lane / 8, l = lane % 8;
    for (int i = threadIdx.x; i < GW; i += blockDim.x) gT[i] = __ldg(qtab_grid_src<T>() + i);
    xd_mask_load<d2_src<T>()>(sm8);
    const float* ht = h + (size_t)t * 4096;
    float sc, back;
    xe_stage_scale(ht, 1024, smax, XE_NW, sc, back);
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
        float4 v = __ldg((const float4*)ht + i);  // slot i / 128, slice (i % 128) / 16, group i % 16
        v.x *= sc; v.y *= sc; v.z *= sc; v.w *= sc;
        xsh[((i / 128) * 16 + i % 16) * 8 + (i % 128) / 16] = v;
    }
    __syncthreads();
    float wt[2];
    const uint8_t* eb[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        wt[k] = w[t * 8 + 2 * sh + k] * back;
        eb[k] = Wd + (size_t)ids[t * 8 + 2 * sh + k] * M * rb;
    }
    int u = per_warp ? (blockIdx.x * XE_NW + wi) * per_warp : wi * gridDim.x + blockIdx.x;  // 0: a row to each warp in turn
    const int step = per_warp ? 1 : XE_NW * gridDim.x, uend = per_warp ? min(u + per_warp, M) : M;
    for (; u < uend; u += step) {
        D2Raw sl[2];
#pragma unroll
        for (int k = 0; k < 2; ++k) d2_load<T, true>(eb[k] + (size_t)u * rb, l, sl[k]);
        float acc = 0.f, v[2];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int s = 2 * sh + k;
            v[k] = xf_slice<T>(sl[k], gT, sm8, [&](int j) { return xsh[(s * 16 + j) * 8 + l]; });
            if (!SLOTS) acc = fmaf(v[k], wt[k], acc);
        }
        if (SLOTS) acc = xe_slot_sum(v, wt, l);
        else
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if (lane == 0) y[(size_t)t * M + u] = acc;
    }
}

template <int T>
void launch_xf_gu(const DW& g, const DW& u, const float* x, const int* ids, float* h, int nt, int n_used, cudaStream_t st) {
    if (u.type != g.type || g.K != 2048 || n_used != 8) throw std::runtime_error("moe: D2L gate/up");
    const int per = xe_per(8 * (int)g.M, xe_bpt(nt, false, false));
    k_xf_gu<T><<<dim3(xe_bpt(nt, false, false), nt), XE_NW * 32, 0, st>>>(g.d, u.d, g.row_bytes, (int)g.M, x, ids, h, per);
    CK(cudaGetLastError());
}
template <int T>
void launch_xf_dn(const DW& d, const float* h, const int* ids, const float* w, float* y, int nt, int n_used, cudaStream_t st, bool slots) {
    if (d.K != 512 || n_used != 8) throw std::runtime_error("moe: D2L down");
    const int per = xe_per((int)d.M, xe_bpt(nt, true, false));
    (slots ? k_xf_dn<T, true> : k_xf_dn<T, false>)<<<dim3(xe_bpt(nt, true, false), nt), XE_NW * 32, 0, st>>>(d.d, d.row_bytes, (int)d.M, h, ids, w, y, per);
    CK(cudaGetLastError());
}
