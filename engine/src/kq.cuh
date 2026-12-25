// Project Neo: decode / window expert kernels for the K-quants in their file layout (Q4_K, Q5_K, Q6_K), included by ops.cu.
//
// A lane takes a slice of 64 consecutive values with 16-byte loads. The quants are used as denormal floats (a field at bit
// b of a word is q 2^(b-149) exactly, linear up to bit 23) times the token's activations scaled by 2^100 (2^40 if it holds
// |x| >= 2^27), so a weight costs one AND and one FFMA; the top byte is shifted down first. The min term (Q6_K: the -32)
// uses sums of the activations made once per block. Same products as dotq; only the fp32 summation order differs.
//   gate/up, K = 2048: unit = (slot, row), lane l takes slice l of both rows.
//   down, K = 256 (experts halved between two cards, duo.h): unit = row, lane l takes slice l % 4 of slot l / 4's row.
// Unit u runs on warp (u / blocks) % NW of block u % blocks: the cards' halves have few units, so the blocks share them evenly.
constexpr int KQ_NW = 10, KQ_BPT = 112;

template <int T> __host__ __device__ constexpr bool kq_type() { return T == T_Q4_K || T == T_Q5_K || T == T_Q6_K; }
template <int T> __host__ __device__ constexpr int kq_ng() { return T == T_Q6_K ? 4 : 2; }  // groups with their own scale per slice

template <int T> struct KqRaw {
    uint4 q[T == T_Q6_K ? 4 : 2];
    uint4 h[T == T_Q4_K ? 1 : 2];  // high bits
    uint4 s;                       // Q4_K, Q5_K: d, dmin, scales; Q6_K: .x the slice's 4 scales, .y d
};
template <int T> __device__ __forceinline__ void kq_load(const uint8_t* __restrict__ b, int g, KqRaw<T>& r) {
    if constexpr (T == T_Q6_K) {
#pragma unroll
        for (int k = 0; k < 4; ++k) r.q[k] = q8l_ld128(b + 64 * (g >> 1) + 16 * k);
#pragma unroll
        for (int k = 0; k < 2; ++k) r.h[k] = q8l_ld128(b + 128 + 32 * (g >> 1) + 16 * k);
        r.s.x = ls_ldcg((const uint32_t*)(b + 192) + g);
        r.s.y = ls_ldcg16((const uint16_t*)(b + 208));
    } else {
        r.s = q8l_ld128(b);
        constexpr int Q0 = T == T_Q4_K ? 16 : 48;
#pragma unroll
        for (int k = 0; k < 2; ++k) r.q[k] = q8l_ld128(b + Q0 + 32 * g + 16 * k);
        if constexpr (T == T_Q5_K) {
#pragma unroll
            for (int k = 0; k < 2; ++k) r.h[k] = q8l_ld128(b + 16 + 16 * k);
        }
    }
}
__device__ __forceinline__ uint32_t kq_w(const uint4& v, int k) { return k == 0 ? v.x : k == 1 ? v.y : k == 2 ? v.z : v.w; }

// slice g: xv(j) its 16 groups of 4 activations, sx its kq_ng sums (in the products' scale)
template <int T, class XF>
__device__ __forceinline__ float kq_slice(const KqRaw<T>& r, int g, XF xv, const float (&sx)[kq_ng<T>()]) {
    constexpr int NG = kq_ng<T>(), JG = 16 / NG;
    float d[NG], m[NG];
    if constexpr (T == T_Q6_K) {
        const float d0 = __half2float(__ushort_as_half((unsigned short)r.s.y));
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            d[k] = d0 * (float)(int8_t)(r.s.x >> (8 * k));
            m[k] = 32.0f * d[k];
        }
    } else {
        const float da = __half2float(__ushort_as_half((unsigned short)(r.s.x & 0xffff))), dm = __half2float(__ushort_as_half((unsigned short)(r.s.x >> 16)));
        const uint32_t u0 = r.s.y, u1 = r.s.z, u2 = r.s.w;
        const uint32_t sc = g < 2 ? u0 & 0x3f3f3f3fu : (u2 & 0x0f0f0f0fu) | ((u0 >> 2) & 0x30303030u);
        const uint32_t mn = g < 2 ? u1 & 0x3f3f3f3fu : ((u2 >> 4) & 0x0f0f0f0fu) | ((u1 >> 2) & 0x30303030u);
        const int sh = 16 * (g & 1);
        d[0] = da * (float)((sc >> sh) & 63); d[1] = da * (float)((sc >> (sh + 8)) & 63);
        m[0] = dm * (float)((mn >> sh) & 63); m[1] = dm * (float)((mn >> (sh + 8)) & 63);
    }
    float out = 0.f;
#pragma unroll
    for (int k = 0; k < NG; ++k) {
        float a0 = 0.f, a1 = 0.f, a2 = 0.f;
#pragma unroll
        for (int j = k * JG; j < (k + 1) * JG; ++j) {
            const int hf = j / 8, jj = j % 8;
            uint32_t w, mk = 0xffu;
            if constexpr (T == T_Q4_K) {
                w = kq_w(r.q[jj / 4], jj % 4);
                mk = hf ? 0xf0u : 0x0fu;
            } else if constexpr (T == T_Q5_K) {
                w = ((kq_w(r.q[jj / 4], jj % 4) >> (4 * hf)) & 0x0f0f0f0fu) | (((kq_w(r.h[jj / 4], jj % 4) >> (2 * g + hf)) & 0x01010101u) << 4);
            } else {
                w = ((kq_w(r.q[j / 4], j % 4) >> (4 * (g & 1))) & 0x0f0f0f0fu) |
                    (((kq_w(r.h[jj / 4], jj % 4) >> (4 * (g & 1) + 2 * hf)) & 0x03030303u) << 4);
            }
            const float4 x = xv(j);
            a0 = fmaf(__uint_as_float(w & mk), x.x, a0);
            a1 = fmaf(__uint_as_float(w & (mk << 8)), x.y, a1);
            a2 = fmaf(__uint_as_float(w & (mk << 16)), x.z, a2);
            a0 = fmaf(__uint_as_float((w >> 24) & mk), x.w, a0);
        }
        float a = a0 + (a1 * 0x1p-8f + a2 * 0x1p-16f);
        if (T == T_Q4_K && k) a *= 0x1p-4f;
        out = fmaf(d[k], a, out) - m[k] * sx[k];
    }
    return out;
}

// the block's 2048 activations: xsh[group][lane] scaled by 2^100, or by 2^40 when one of them is 2^22 or more (rare: a second pass)
__device__ __forceinline__ void kq_stage(const float* __restrict__ xt, float4* xsh, float* smax, float& back) {
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    float mx = 0.f;
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        float4 v = __ldg((const float4*)xt + i);
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        v.x *= 0x1p100f; v.y *= 0x1p100f; v.z *= 0x1p100f; v.w *= 0x1p100f;
        xsh[(i % 16) * 32 + i / 16] = v;
    }
    const bool any = __any_sync(0xffffffffu, mx >= 0x1p22f);
    if (lane == 0) smax[wi] = any ? 1.f : 0.f;
    __syncthreads();
    float big = 0.f;
#pragma unroll
    for (int i = 0; i < KQ_NW; ++i) big += smax[i];
    back = 0x1p49f;
    if (big > 0.f) {
        back = 0x1p109f;
        for (int i = threadIdx.x; i < 512; i += blockDim.x) {
            float4 v = __ldg((const float4*)xt + i);
            v.x *= 0x1p40f; v.y *= 0x1p40f; v.z *= 0x1p40f; v.w *= 0x1p40f;
            xsh[(i % 16) * 32 + i / 16] = v;
        }
        __syncthreads();
    }
}
// the lane's sums per scale group, in the products' scale (x 2^-149 of the staged values)
template <int NG>
__device__ __forceinline__ void kq_sums(const float4* xsh, int lane, float (&sx)[NG]) {
#pragma unroll
    for (int k = 0; k < NG; ++k) {
        float s = 0.f;
#pragma unroll
        for (int j = k * (16 / NG); j < (k + 1) * (16 / NG); ++j) {
            const float4 v = xsh[j * 32 + lane];
            s += (v.x + v.y) + (v.z + v.w);
        }
        sx[k] = (s * 0x1p-100f) * 0x1p-49f;
    }
}

// The first unit's weights are asked for before the activations are staged, so the two waits overlap. Warps 2v and 2v + 1 take the
// gate and the up row of one unit (both in one warp do not fit the registers) and meet at the end of each round.
template <int T>
__global__ void __launch_bounds__(KQ_NW * 32, 3) k_kq_gu(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu, size_t rb,
                                                         int M, const float* __restrict__ x, const int* __restrict__ ids,
                                                         float* __restrict__ h) {
    constexpr int NG = kq_ng<T>(), NV = KQ_NW / 2;
    __shared__ float4 xsh[16 * 32];
    __shared__ float smax[KQ_NW], sum[KQ_NW];
    const int t = blockIdx.y, lane = threadIdx.x & 31, wi = threadIdx.x >> 5, N = 8 * M;
    const uint8_t* W = (wi & 1 ? Wu : Wg) + (size_t)(lane / 4) * sb_bytes<T>();
    KqRaw<T> rw;
    auto fetch = [&](int u) { kq_load<T>(W + ((size_t)ids[t * 8 + u / M] * M + u % M) * rb, lane % 4, rw); };
    int u = (wi >> 1) * gridDim.x + blockIdx.x;
    if (u < N) fetch(u);
    float back, sx[NG];
    kq_stage(x + (size_t)t * 2048, xsh, smax, back);
    kq_sums<NG>(xsh, lane, sx);
    for (int first = blockIdx.x; first < N; first += NV * gridDim.x) {  // the same number of rounds for every warp
        const int cur = u;
        if (cur < N) {
            float v = kq_slice<T>(rw, lane % 4, [&](int j) { return xsh[j * 32 + lane]; }, sx);
            u += NV * gridDim.x;
            if (u < N) fetch(u);
#pragma unroll
            for (int k = 1; k < 32; k <<= 1) v += __shfl_xor_sync(0xffffffffu, v, k);
            if (lane == 0) sum[wi] = v * back;
        }
        __syncthreads();
        if (lane == 0 && !(wi & 1) && cur < N) h[(size_t)t * N + cur] = silu(sum[wi]) * sum[wi + 1];
        __syncthreads();
    }
}

template <int T>
__global__ void __launch_bounds__(KQ_NW * 32, 3) k_kq_dn(const uint8_t* __restrict__ Wd, size_t rb, int M, const float* __restrict__ h,
                                                         const int* __restrict__ ids, const float* __restrict__ w, float* __restrict__ y) {
    constexpr int NG = kq_ng<T>();
    __shared__ float4 xsh[16 * 32];
    __shared__ float smax[KQ_NW];
    const int t = blockIdx.y, lane = threadIdx.x & 31, wi = threadIdx.x >> 5, s = lane / 4;
    const uint8_t* eb = Wd + (size_t)ids[t * 8 + s] * M * rb;
    KqRaw<T> rd;
    int r = wi * gridDim.x + blockIdx.x;
    if (r < M) kq_load<T>(eb + (size_t)r * rb, lane % 4, rd);
    float back, sx[NG];
    kq_stage(h + (size_t)t * 2048, xsh, smax, back);
    kq_sums<NG>(xsh, lane, sx);
    const float wt = w[t * 8 + s] * back;
    while (r < M) {
        float acc = kq_slice<T>(rd, lane % 4, [&](int j) { return xsh[j * 32 + lane]; }, sx) * wt;
        const int cur = r;
        r += KQ_NW * gridDim.x;
        if (r < M) kq_load<T>(eb + (size_t)r * rb, lane % 4, rd);
#pragma unroll
        for (int k = 1; k < 32; k <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, k);
        if (lane == 0) y[(size_t)t * M + cur] = acc;
    }
}

// k_kq_gu and k_kq_dn with few instructions besides the products (a third of theirs were addresses: the rows' number and size were
// known only at run time): both are constants here, and a warp takes a gate row and then its up row, so no warp waits for another.
// The same bits
constexpr int KQ_M = 256;  // rows of an expert's half, and values of a down row
template <int T> __host__ __device__ constexpr int kq_rb_gu() { return 8 * sb_bytes<T>(); }
template <int T> __host__ __device__ constexpr int kq_rb_dn() { return (sb_bytes<T>() + 15) / 16 * 16; }
template <int T, int KQ_MB>
__global__ void __launch_bounds__(KQ_NW * 32, KQ_MB) k_kq_gu3(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                                                          const float* __restrict__ x, const int* __restrict__ ids, float* __restrict__ h) {
    constexpr int NG = kq_ng<T>(), N = 8 * KQ_M;
    __shared__ float4 xsh[16 * 32];
    __shared__ float smax[KQ_NW];
    const int t = blockIdx.y, lane = threadIdx.x & 31, wi = threadIdx.x >> 5, step = KQ_NW * gridDim.x;
    const int* const id = ids + t * 8;
    const uint32_t bo = (lane >> 2) * sb_bytes<T>();
    KqRaw<T> rw;
    float back, sx[NG];
    auto fetch = [&](const uint8_t* W, int u) { kq_load<T>(W + ((uint32_t)((id[u / KQ_M] * KQ_M) | (u % KQ_M)) * kq_rb_gu<T>() + bo), lane & 3, rw); };
    auto row = [&] { return kq_slice<T>(rw, lane & 3, [&](int k) { return xsh[k * 32 + lane]; }, sx); };
    auto total = [&](float v) {
#pragma unroll
        for (int k = 1; k < 32; k <<= 1) v += __shfl_xor_sync(0xffffffffu, v, k);
        return v * back;
    };
    int u = wi * gridDim.x + blockIdx.x;
    if (u >= N) u = N - 1;  // more warps than rows: the last row once more, all alike
    fetch(Wg, u);
    kq_stage(x + (size_t)t * 2048, xsh, smax, back);
    kq_sums<NG>(xsh, lane, sx);
    float* const ht = h + t * N;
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
template <int T>
__global__ void __launch_bounds__(KQ_NW * 32, 3) k_kq_dn3(const uint8_t* __restrict__ Wd, const float* __restrict__ h, const int* __restrict__ ids,
                                                          const float* __restrict__ w, float* __restrict__ y) {
    constexpr int NG = kq_ng<T>(), M = 2048;
    __shared__ float4 xsh[16 * 32];
    __shared__ float smax[KQ_NW];
    const int t = blockIdx.y, lane = threadIdx.x & 31, wi = threadIdx.x >> 5, s = lane >> 2;
    int r = wi * gridDim.x + blockIdx.x;
    const uint8_t* p = Wd + (uint32_t)(ids[t * 8 + s] * M + r) * (size_t)kq_rb_dn<T>();
    const uint32_t dp = KQ_NW * gridDim.x * kq_rb_dn<T>();
    KqRaw<T> rd;
    if (r < M) kq_load<T>(p, lane & 3, rd);
    float back;
    kq_stage(h + t * (8 * KQ_M), xsh, smax, back);
    float sx[NG];
    kq_sums<NG>(xsh, lane, sx);
    const float wt = w[t * 8 + s] * back;
    float* const yt = y + (size_t)t * M;
    while (r < M) {
        float acc = kq_slice<T>(rd, lane & 3, [&](int j) { return xsh[j * 32 + lane]; }, sx) * wt;
        const int cur = r;
        r += KQ_NW * gridDim.x, p += dp;
        if (r < M) kq_load<T>(p, lane & 3, rd);
#pragma unroll
        for (int k = 1; k < 32; k <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, k);
        if (lane == 0) yt[cur] = acc;
    }
}

// blocks per token: about three an SM in all, so that windows prepare the activations once for more rows
static int kq_blocks(int T) {
    static const int f = env_int("NEO_KQ_BLOCKS", 0);
    return f ? f : T == 1 ? KQ_BPT : T <= 3 ? 56 : T <= 6 ? 28 : 14;
}
static int kq_blocks3(int T) {  // k_kq_gu3: two an SM
    static const int f = env_int("NEO_KQ3_BLOCKS", 112);
    return std::max(1, f / T);
}
