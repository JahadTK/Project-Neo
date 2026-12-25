// Project Neo: the lane-sliced 4 to 6 bit matrices (ls.cuh) in wide windows on two cards, included by matvec.cu. As k_q8l_win: a block an SM
// keeps the activations of one 512-value part, of all columns, for its whole life, and a decoded weight serves every column. The products are
// those of kqwin.cuh: a quant v in the low bits of an fp16 is the denormal v 2^-24, times activations scaled by a power of two (exact) so that
// the largest of 256 lies in [2^14, 2^15); sums of 16 products (32 where they share a scale), then fp32. The mins, and Q6L's offset of 32, go
// with sums of the activations. Lane: slice lane % 8 of the part, row lane / 8 of the warp's four. A column does not depend on the others.
constexpr int LW_NW = 16;

struct LwTab { uint32_t t[4]; };
// |kvalues_iq4nl| as bytes: indices 0-7 are the negative ones
__device__ __forceinline__ LwTab lw_tab() { return LwTab{{0x4153687fu, 0x0a162331u, 0x26190d01u, 0x71594535u}}; }

// values 8 g .. 8 g + 7 of the slice as 4 fp16 pairs; I4L: 0 and 2, 1 and 3, 4 and 6, 5 and 7; the others: k and k + 4
template <int T>
__device__ __forceinline__ void lw_h2(const LSRow<T>& s, int g, const LwTab& tb, uint32_t (&f)[4]) {
    if constexpr (T == T_Q4L) {
        const uint32_t w = s.q[g];
#pragma unroll
        for (int k = 0; k < 4; ++k) f[k] = (w >> (4 * k)) & 0x000f000fu;
    } else if constexpr (T == T_I4L) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t w = h ? s.q[g] >> 16 : s.q[g], x = w & 0x7777u, n = ~w;
            const uint32_t lo = NEO_PRMT(tb.t[0], tb.t[1], x), hi = NEO_PRMT(tb.t[2], tb.t[3], x), m = NEO_PRMT(lo, hi, ((w >> 1) & 0x4444u) | 0x3210u);
            f[2 * h] = (m & 0x00ff00ffu) | ((n << 12) & 0x8000u) | ((n << 20) & 0x80000000u);
            f[2 * h + 1] = ((m >> 8) & 0x00ff00ffu) | ((n << 8) & 0x8000u) | ((n << 16) & 0x80000000u);
        }
    } else {
        constexpr int B = T == T_Q5L ? 5 : 6;
        const int b0 = 8 * B * g, b1 = b0 + 4 * B;
        const uint32_t v = __funnelshift_r(s.q[b0 / 32], s.q[b0 / 32 + 1], b0 % 32), w = __funnelshift_r(s.q[b1 / 32], s.q[b1 / 32 + 1], b1 % 32);
        const uint32_t lo = NEO_PRMT(v, w, 0x5410u), hi = NEO_PRMT(v >> (2 * B), w >> (2 * B), 0x5410u);
        constexpr uint32_t M = T == T_Q5L ? 0x001f001fu : 0x003f003fu;
        f[0] = lo & M, f[1] = (lo >> B) & M, f[2] = hi & M, f[3] = (hi >> B) & M;
    }
}
// the 8 lanes of a row add up N columns, a half each while they can be split; column off + i of what is left goes to out
template <int N, int O, class F>
__device__ __forceinline__ void lw_sum(float* v, int lane, int off, bool mine, F& out) {
    if constexpr (O == 8) {
#pragma unroll
        for (int i = 0; i < N; ++i)
            if (mine) out(off + i, v[i]);
    } else if constexpr (N % 2 == 0) {
        const bool hi = lane & O;
#pragma unroll
        for (int i = 0; i < N / 2; ++i) v[i] = (hi ? v[i + N / 2] : v[i]) + __shfl_xor_sync(0xffffffffu, hi ? v[i] : v[i + N / 2], O);
        lw_sum<N / 2, 2 * O>(v, lane, off + (hi ? N / 2 : 0), mine, out);
    } else {
#pragma unroll
        for (int i = 0; i < N; ++i) v[i] += __shfl_xor_sync(0xffffffffu, v[i], O);
        lw_sum<N, 2 * O>(v, lane, off, mine && !(lane & O), out);
    }
}
// part[(p nc + c) nr + row], as k_q8l_win; K = 2048
template <int T, int NC>
__global__ void __launch_bounds__(LW_NW * 32, 1) k_ls_win(const uint8_t* __restrict__ W, size_t rb, int nr, const float* __restrict__ x, float* __restrict__ part, int nc) {
    constexpr bool MN = T == T_Q4L || T == T_Q5L;
    __shared__ uint4 xs[NC][64];  // [column][group g][slice]
    __shared__ float xi[NC][2], sx[NC][4][8];  // sums of 16 values: [column][16 values of the slice][slice]
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5, p = blockIdx.x % 4, nb = gridDim.x / 4, ng = (nr + 3) / 4, sl = lane & 7;
    int g = (blockIdx.x / 4) * LW_NW + wi;
    LSRow<T> s;
    auto load = [&](int g) { ls_load<T>(W + (size_t)min(4 * g + (lane >> 3), nr - 1) * rb, 8 * p + sl, s); };
    load(min(g, ng - 1));
    LwTab tb;
    if constexpr (T == T_I4L) tb = lw_tab();
    for (int u = wi; u < 2 * NC; u += LW_NW) {  // a warp takes 256 values of a column
        const int c = u >> 1, h = u & 1;
        const float4* xp = (const float4*)(x + (size_t)min(c, nc - 1) * 2048 + 512 * p + 256 * h + 8 * lane);
        const float4 a = __ldg(xp), b = __ldg(xp + 1);
        float mx = fmaxf(fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))), fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
#pragma unroll
        for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        const int e = mx > 0.f && mx < INFINITY ? min(max(141 - (int)((__float_as_uint(mx) >> 23) & 255), -90), 90) : 0;
        const float sc = __uint_as_float((uint32_t)(127 + e) << 23);
        half2 q[4];
        if constexpr (T == T_I4L)
            q[0] = __floats2half2_rn(a.x * sc, a.z * sc), q[1] = __floats2half2_rn(a.y * sc, a.w * sc), q[2] = __floats2half2_rn(b.x * sc, b.z * sc), q[3] = __floats2half2_rn(b.y * sc, b.w * sc);
        else
            q[0] = __floats2half2_rn(a.x * sc, b.x * sc), q[1] = __floats2half2_rn(a.y * sc, b.y * sc), q[2] = __floats2half2_rn(a.z * sc, b.z * sc), q[3] = __floats2half2_rn(a.w * sc, b.w * sc);
        xs[c][(lane & 7) * 8 + 4 * h + (lane >> 3)] = make_uint4(*(const uint32_t*)&q[0], *(const uint32_t*)&q[1], *(const uint32_t*)&q[2], *(const uint32_t*)&q[3]);
        if (lane == 0) xi[c][h] = __uint_as_float((uint32_t)(127 + 24 - e) << 23);
        if constexpr (T != T_I4L) {
            float v = ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (!(lane & 1)) sx[c][(lane & 7) >> 1][4 * h + (lane >> 3)] = v;
        }
    }
    __syncthreads();
    while (g < ng) {
        const LSRow<T> r = s;
        const int row = 4 * g + (lane >> 3);
        g += nb * LW_NW;
        if (g < ng) load(g);
        float d[2], m[2], acc[NC];
        if constexpr (MN) {
            const uint32_t D = r.q[T == T_Q4L ? 8 : 10];
            const float2 dm = ls_dm(D, lane);
            d[0] = dm.x * (float)(D & 63), m[0] = dm.y * (float)((D >> 6) & 63);
            d[1] = dm.x * (float)((D >> 12) & 63), m[1] = dm.y * (float)((D >> 18) & 63);
        } else if constexpr (T == T_Q6L) d[0] = d[1] = __half2float(__ushort_as_half((unsigned short)r.x));
        else {
            const float d0 = ls_i4_d(r.x, lane);
            d[0] = d0 * (float)((int)(r.x & 63) - 32), d[1] = d0 * (float)((int)((r.x >> 6) & 63) - 32);
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.f;
#pragma unroll
        for (int q = 0; q < 4; ++q) {  // 16 values
            uint32_t f[2][4];
            lw_h2<T>(r, 2 * q, tb, f[0]);
            lw_h2<T>(r, 2 * q + 1, tb, f[1]);
            const float dq = T == T_Q6L ? d[0] * (float)(int8_t)(r.q[T == T_Q6L ? 12 : 0] >> (8 * q)) : d[q / 2];
            const float mq = T == T_Q6L ? 32.f * dq : MN ? m[q / 2] : 0.f;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const uint4 a = xs[c][16 * q + sl], b = xs[c][16 * q + 8 + sl];
                half2 t = __hmul2(*(const half2*)&f[0][0], *(const half2*)&a.x);
                t = __hfma2(*(const half2*)&f[0][1], *(const half2*)&a.y, t);
                t = __hfma2(*(const half2*)&f[0][2], *(const half2*)&a.z, t);
                t = __hfma2(*(const half2*)&f[0][3], *(const half2*)&a.w, t);
                t = __hfma2(*(const half2*)&f[1][0], *(const half2*)&b.x, t);
                t = __hfma2(*(const half2*)&f[1][1], *(const half2*)&b.y, t);
                t = __hfma2(*(const half2*)&f[1][2], *(const half2*)&b.z, t);
                t = __hfma2(*(const half2*)&f[1][3], *(const half2*)&b.w, t);
                const float z = (__low2float(t) + __high2float(t)) * (dq * xi[c][sl >> 2]);
                acc[c] += T == T_I4L ? z : z - mq * sx[c][q][sl];
            }
        }
        auto out = [&](int c, float v) {
            if (row < nr && c < nc) part[((size_t)p * nc + c) * nr + row] = v;
        };
        lw_sum<NC, 1>(acc, lane, 0, true, out);
    }
}
