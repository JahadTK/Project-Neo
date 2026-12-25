// Project Neo: the expert halves of two cards for wide windows, included by ops.cu after kq.cuh. Tokens of a window share many experts
// (16 tokens of an edit: 128 pairs of a token and an expert, 55 different experts), and k_kq_gu3 / k_kq_dn3 read an expert's weights once
// for every pair. Here the pairs are grouped by expert (k_kw_tiles), in tiles of up to KW_C, and a decoded row serves the whole tile.
// Products in fp16 pairs. A quant v in the low bits of an fp16 is the denormal v 2^-24, exactly, so a mask makes two of them from a word
// and nothing has to be converted: values 0 and 2, 1 and 3 of every four go together, and the activations are staged in that order,
// times a power of two (exact) so that the largest of 256 lies in [2^14, 2^15). Partial sums of 16 (Q6_K: 8) products, then fp32.
// The mins, and Q6_K's offset of 32, go with sums of the activations.
constexpr int KW_C = 4, KW_NW = 16, KW_GW = 8, KW_PARTS = 4;  // warps a block of the down and of the gate/up kernel (which needs the registers)

// order[pos] = pair (t * 8 + slot), sorted by expert; tiles {expert, first pos, pairs}
__global__ void __launch_bounds__(128) k_kw_tiles(const int* __restrict__ ids, int np, int* __restrict__ order, GTile* __restrict__ tiles, int* __restrict__ ntiles) {
    __shared__ int id[128], pos[128], first[128];
    const int p = threadIdx.x;
    id[p] = p < np ? ids[p] : 1 << 20;
    first[p] = 0;
    __syncthreads();
    int less = 0, rank = 0, same = 0;
    for (int q = 0; q < np; ++q) {
        const int d = id[q] - id[p];
        less += d < 0;
        same += d == 0;
        rank += d == 0 && q < p;
    }
    if (p >= np) return;
    const int at = less + rank;
    order[at] = p;
    const bool head = rank % KW_C == 0;
    first[at] = head;
    __syncthreads();
    int n = 0, all = 0;
    for (int q = 0; q < np; ++q) n += first[q] && q < at, all += first[q];
    if (head) tiles[n] = GTile{id[p], at, min(KW_C, same - rank)};
    if (p == 0) *ntiles = all;
}

// 32 values (half hf of slice g) as 16 fp16 pairs, v 2^-24 (Q4_K, hf = 1: v 2^-20)
template <int T>
__device__ __forceinline__ void kw_h2(const KqRaw<T>& r, int g, int hf, uint32_t (&f)[16]) {
    const int s = ((T == T_Q5_K ? 2 * g + hf : 4 * (g & 1) + 2 * hf) + 28) & 31;  // turns the high bits to bits 4 (and 5)
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
        if constexpr (T == T_Q4_K) {
            const uint32_t w = kq_w(r.q[jj / 4], jj % 4), mk = hf ? 0x00f000f0u : 0x000f000fu;
            f[2 * jj] = w & mk;
            f[2 * jj + 1] = (w >> 8) & mk;
        } else {
            const uint32_t w = T == T_Q5_K ? kq_w(r.q[jj / 4], jj % 4) >> (4 * hf) : kq_w(r.q[2 * hf + jj / 4], jj % 4) >> (4 * (g & 1));
            const uint32_t h = kq_w(r.h[jj / 4], jj % 4);
            const uint32_t b = (w & 0x0f0f0f0fu) | (__funnelshift_rc(h, h, s) & (T == T_Q5_K ? 0x10101010u : 0x30303030u));
            f[2 * jj] = __byte_perm(b, 0u, 0x4240);
            f[2 * jj + 1] = __byte_perm(b, 0u, 0x4341);
        }
    }
}
// scales d and mins m of a slice's groups (Q4_K, Q5_K: 2 of 32 values; Q6_K: 4 of 16, m the offset)
template <int T>
__device__ __forceinline__ void kw_scales(const KqRaw<T>& r, int g, float (&d)[kq_ng<T>()], float (&m)[kq_ng<T>()]) {
    if constexpr (T == T_Q6_K) {
        const float d0 = __half2float(__ushort_as_half((unsigned short)r.s.y));
#pragma unroll
        for (int k = 0; k < 4; ++k) d[k] = d0 * (float)(int8_t)(r.s.x >> (8 * k)), m[k] = 32.f * d[k];
    } else {
        const float da = __half2float(__ushort_as_half((unsigned short)(r.s.x & 0xffff))), dm = __half2float(__ushort_as_half((unsigned short)(r.s.x >> 16)));
        const uint32_t u0 = r.s.y, u1 = r.s.z, u2 = r.s.w;
        const uint32_t sc = g < 2 ? u0 & 0x3f3f3f3fu : (u2 & 0x0f0f0f0fu) | ((u0 >> 2) & 0x30303030u);
        const uint32_t mn = g < 2 ? u1 & 0x3f3f3f3fu : ((u2 >> 4) & 0x0f0f0f0fu) | ((u1 >> 2) & 0x30303030u);
        const int sh = 16 * (g & 1);
        d[0] = da * (float)((sc >> sh) & 63), d[1] = da * (float)((sc >> (sh + 8)) & 63);
        m[0] = dm * (float)((mn >> sh) & 63), m[1] = dm * (float)((mn >> (sh + 8)) & 63);
    }
}
// Where entry i (8 values) of a column lies: the 8 entries a lane reads for its slice are a stride of slices apart, so that neighbouring
// lanes read neighbouring addresses. (Side by side they would all be in the same few banks of shared memory: 3 to 5 times slower.)
template <int NS> __host__ __device__ constexpr int kw_at(int i) { return (i % 8) * (NS / 8) + i / 8; }
// a lane's 64 values against NC columns (no branch: the compiler waits for every load at one): xs[c][8 values each] from entry e on, inverse scales xi[c][e / 32], sums of a scale's values
// sx[c][..]
template <int T, int NC, int KC, int NS, int NX>
__device__ __forceinline__ void kw_slice(const KqRaw<T>& r, int g, int e, const uint4 (&xs)[KC][NS], const float (&xi)[KC][NX],
                                         const float (&sx)[KC][NS / 2], float (&acc)[NC]) {
    float d[kq_ng<T>()], m[kq_ng<T>()];
    kw_scales<T>(r, g, d, m);
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.f;
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
        uint32_t f[16];
        kw_h2<T>(r, g, hf, f);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float s = xi[c][e / 32];
            half2 t[2];
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const uint4 a = xs[c][(4 * hf + 2 * q) * (NS / 8) + e / 8], b = xs[c][(4 * hf + 2 * q + 1) * (NS / 8) + e / 8];
                const uint32_t x[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
                t[q] = T != T_Q6_K && q ? __hfma2(*(const half2*)&f[8 * q], *(const half2*)&x[0], t[0]) : __hmul2(*(const half2*)&f[8 * q], *(const half2*)&x[0]);
#pragma unroll
                for (int k = 1; k < 8; ++k) t[q] = __hfma2(*(const half2*)&f[8 * q + k], *(const half2*)&x[k], t[q]);
            }
            if constexpr (T == T_Q6_K) {
                const int o = (e >> 1) + 2 * hf;
                acc[c] += (__low2float(t[0]) + __high2float(t[0])) * (d[2 * hf] * s) - m[2 * hf] * sx[c][o];
                acc[c] += (__low2float(t[1]) + __high2float(t[1])) * (d[2 * hf + 1] * s) - m[2 * hf + 1] * sx[c][o + 1];
            } else
                acc[c] += (__low2float(t[1]) + __high2float(t[1])) * (d[hf] * (T == T_Q4_K && hf ? s * 0x1p-4f : s)) - m[hf] * sx[c][(e >> 2) + hf];
        }
    }
}
// a warp stages 256 activations; xi includes the quants' 2^24; sums of 16 values (Q6_K) or 32
template <int T, int KC, int NS, int NX>
__device__ __forceinline__ void kw_stage(const float* p, int lane, int c, int h, uint4 (&xs)[KC][NS], float (&xi)[KC][NX], float (&sx)[KC][NS / 2]) {
    const float4 a = __ldg((const float4*)(p + 8 * lane)), b = __ldg((const float4*)(p + 8 * lane) + 1);
    float mx = fmaxf(fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))), fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
#pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const int e = mx > 0.f && mx < INFINITY ? min(max(141 - (int)((__float_as_uint(mx) >> 23) & 255), -90), 90) : 0;  // 141 = 127 + 14
    const float sc = __uint_as_float((uint32_t)(127 + e) << 23);
    const half2 h0 = __floats2half2_rn(a.x * sc, a.z * sc), h1 = __floats2half2_rn(a.y * sc, a.w * sc), h2 = __floats2half2_rn(b.x * sc, b.z * sc),
                h3 = __floats2half2_rn(b.y * sc, b.w * sc);
    xs[c][kw_at<NS>(32 * h + lane)] = make_uint4(*(const uint32_t*)&h0, *(const uint32_t*)&h1, *(const uint32_t*)&h2, *(const uint32_t*)&h3);
    if (lane == 0) xi[c][h] = __uint_as_float((uint32_t)(127 + 24 - e) << 23);
    float s = ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));
    s += __shfl_xor_sync(0xffffffffu, s, 1);
    if (T != T_Q6_K) s += __shfl_xor_sync(0xffffffffu, s, 2);
    constexpr int G = T == T_Q6_K ? 2 : 4;  // lanes a sum
    if (lane % G == 0) sx[c][32 / G * h + lane / G] = s;
}

template <int N> struct KwN {
    static constexpr int value = N;
};
template <class F> __device__ __forceinline__ void kw_width(int n, F& f) {
    if (n == 1) f(KwN<1>{});
    else if (n == 2) f(KwN<2>{});
    else f(KwN<4>{});
}
// h[pair][256] = silu(gate x) (up x). A job: a quarter of the rows for a tile
template <int T>
__global__ void __launch_bounds__(KW_GW * 32, 1) k_kw_gu(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu, const float* __restrict__ x,
                                                         const int* __restrict__ order, const GTile* __restrict__ tiles, const int* __restrict__ ntiles,
                                                         float* __restrict__ h) {
    __shared__ uint4 xs[KW_C][256];
    __shared__ float xi[KW_C][8], sx[KW_C][128];
    __shared__ int pr[KW_C];
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5, jobs = *ntiles * KW_PARTS;
    constexpr int UP = KQ_M / KW_PARTS, NU = UP / KW_GW;  // rows of a job, rounds
    for (int j = blockIdx.x; j < jobs; j += gridDim.x) {
        const GTile tl = tiles[j / KW_PARTS];
        const int u0 = (j % KW_PARTS) * UP + wi;
        const uint32_t bo = (lane >> 2) * sb_bytes<T>();
        KqRaw<T> rw;
        auto fetch = [&](const uint8_t* W, int u) { kq_load<T>(W + ((uint32_t)(tl.e * KQ_M + u) * kq_rb_gu<T>() + bo), lane & 3, rw); };
        fetch(Wg, u0);
        if (threadIdx.x < tl.cnt) pr[threadIdx.x] = order[tl.start + threadIdx.x];
        __syncthreads();
        for (int q = wi; q < tl.cnt * 8; q += KW_GW) kw_stage<T>(x + (size_t)(pr[q / 8] / 8) * 2048 + 256 * (q % 8), lane, q / 8, q % 8, xs, xi, sx);
        __syncthreads();
        auto rows = [&](auto w) {
            constexpr int NC = decltype(w)::value;
            for (int i = 0; i < NU; ++i) {
                const int u = u0 + i * KW_GW;
                float ag[NC], au[NC];
                KqRaw<T> cur = rw;
                fetch(Wu, u);
                kw_slice<T, NC, KW_C>(cur, lane & 3, 8 * lane, xs, xi, sx, ag);
                cur = rw;
                fetch(Wg, i + 1 < NU ? u + KW_GW : u);
                kw_slice<T, NC, KW_C>(cur, lane & 3, 8 * lane, xs, xi, sx, au);
                rs_stage<NC / 2, 16>(ag, lane);
                rs_stage<NC / 2, 16>(au, lane);
                float vg = ag[0], vu = au[0];
#pragma unroll
                for (int o = 16 / NC; o; o >>= 1) vg += __shfl_xor_sync(0xffffffffu, vg, o), vu += __shfl_xor_sync(0xffffffffu, vu, o);
                const int c = lane / (32 / NC);
                if (lane % (32 / NC) == 0 && c < tl.cnt) h[(size_t)pr[c] * KQ_M + u] = silu(vg) * vu;
            }
        };
        kw_width(tl.cnt, rows);
        __syncthreads();
    }
}
// yp[pair][2048] = down h: eight rows a warp, a row's 256 values on four lanes
template <int T>
__global__ void __launch_bounds__(KW_NW * 32, 1) k_kw_dn(const uint8_t* __restrict__ Wd, const float* __restrict__ h, const int* __restrict__ order,
                                                         const GTile* __restrict__ tiles, const int* __restrict__ ntiles, float* __restrict__ yp) {
    __shared__ uint4 xs[KW_C][32];
    __shared__ float xi[KW_C][1], sx[KW_C][16];
    __shared__ int pr[KW_C];
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5, jobs = *ntiles * KW_PARTS;
    constexpr int M = 2048, RP = M / KW_PARTS, NU = RP / (8 * KW_NW);
    for (int j = blockIdx.x; j < jobs; j += gridDim.x) {
        const GTile tl = tiles[j / KW_PARTS];
        const int r0 = (j % KW_PARTS) * RP + 8 * wi + (lane >> 2);
        KqRaw<T> rw;
        auto fetch = [&](int r) { kq_load<T>(Wd + (size_t)(uint32_t)(tl.e * M + r) * kq_rb_dn<T>(), lane & 3, rw); };
        fetch(r0);
        if (threadIdx.x < tl.cnt) pr[threadIdx.x] = order[tl.start + threadIdx.x];
        __syncthreads();
        if (wi < tl.cnt) kw_stage<T>(h + (size_t)pr[wi] * KQ_M, lane, wi, 0, xs, xi, sx);
        __syncthreads();
        auto rows = [&](auto w) {
            constexpr int NC = decltype(w)::value;
            for (int i = 0; i < NU; ++i) {
                const int r = r0 + i * 8 * KW_NW;
                float a[NC];
                const KqRaw<T> cur = rw;
                fetch(i + 1 < NU ? r + 8 * KW_NW : r);
                kw_slice<T, NC, KW_C>(cur, lane & 3, 8 * (lane & 3), xs, xi, sx, a);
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

// Small windows, a token at a time: k_kq_gu3 and k_kq_dn3 with the products and the staging above, half the instructions for a weight
template <int T, int KQ_MB>
__global__ void __launch_bounds__(KQ_NW * 32, KQ_MB) k_kq_gu4(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                                                              const float* __restrict__ x, const int* __restrict__ ids, float* __restrict__ h) {
    constexpr int N = 8 * KQ_M;
    __shared__ uint4 xs[1][256];
    __shared__ float xi[1][8], sx[1][128];
    const int t = blockIdx.y, lane = threadIdx.x & 31, wi = threadIdx.x >> 5, step = KQ_NW * gridDim.x;
    const int* const id = ids + t * 8;
    const uint32_t bo = (lane >> 2) * sb_bytes<T>();
    KqRaw<T> rw;
    auto fetch = [&](const uint8_t* W, int u) { kq_load<T>(W + ((uint32_t)((id[u / KQ_M] * KQ_M) | (u % KQ_M)) * kq_rb_gu<T>() + bo), lane & 3, rw); };
    auto row = [&] {
        float a[1];
        kw_slice<T, 1>(rw, lane & 3, 8 * lane, xs, xi, sx, a);
        return a[0];
    };
    auto total = [&](float v) {
#pragma unroll
        for (int k = 1; k < 32; k <<= 1) v += __shfl_xor_sync(0xffffffffu, v, k);
        return v;
    };
    int u = wi * gridDim.x + blockIdx.x;
    if (u >= N) u = N - 1;  // more warps than rows: the last row once more, all alike
    fetch(Wg, u);
    if (wi < 8) kw_stage<T>(x + (size_t)t * 2048 + 256 * wi, lane, 0, wi, xs, xi, sx);
    __syncthreads();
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
__global__ void __launch_bounds__(KQ_NW * 32, 2) k_kq_dn4(const uint8_t* __restrict__ Wd, const float* __restrict__ h, const int* __restrict__ ids,
                                                          const float* __restrict__ w, float* __restrict__ y) {
    constexpr int M = 2048;
    __shared__ uint4 xs[1][256];
    __shared__ float xi[1][8], sx[1][128];
    const int t = blockIdx.y, lane = threadIdx.x & 31, wi = threadIdx.x >> 5, s = lane >> 2;
    int r = wi * gridDim.x + blockIdx.x;
    const uint8_t* p = Wd + (uint32_t)(ids[t * 8 + s] * M + r) * (size_t)kq_rb_dn<T>();
    const uint32_t dp = KQ_NW * gridDim.x * kq_rb_dn<T>();
    KqRaw<T> rd;
    if (r < M) kq_load<T>(p, lane & 3, rd);
    if (wi < 8) kw_stage<T>(h + t * (8 * KQ_M) + 256 * wi, lane, 0, wi, xs, xi, sx);
    __syncthreads();
    const float wt = w[t * 8 + s];
    float* const yt = y + (size_t)t * M;
    while (r < M) {
        float a[1];
        const KqRaw<T> cur = rd;
        const int rc = r;
        r += KQ_NW * gridDim.x, p += dp;
        if (r < M) kq_load<T>(p, lane & 3, rd);
        kw_slice<T, 1>(cur, lane & 3, 8 * lane, xs, xi, sx, a);
        float acc = a[0] * wt;
#pragma unroll
        for (int k = 1; k < 32; k <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, k);
        if (lane == 0) yt[rc] = acc;
    }
}
