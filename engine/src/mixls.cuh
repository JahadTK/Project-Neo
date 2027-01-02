// Project Neo: a lane-sliced matrix (ls.cuh: Q4L, Q5L, I4L, 2,048 columns) behind the mixer, in its launch (k_mix, ONE): one card's recurrent layers. Included by mix.cuh.
// A warp takes whole rows, NWARP apart, and asks for its next one before it multiplies the one it has; the first came on its way during the mixer's second products.
// Which row is a block's i-th: eight together, then the next block's. So all blocks walk through the matrix side by side, as one window, and the memory's channels are all busy
__device__ __forceinline__ int ls_row(int b, int i) { return ((i >> 3) * MX_B + b) * 8 + (i & 7); }
__device__ __forceinline__ int ls_nrow(int b, int nr) { return ((nr >> 3) / MX_B + (b < (nr >> 3) % MX_B ? 1 : 0)) * 8; }
// The products are fp16 pairs without a conversion: a field of 4 or 5 bits at bit 0, 4 or 5 of a half word IS the fp16 number q 2^(p - 24) (a denormal one), so one AND makes two weights.
// The activations carry the 2^24: a lane's 64 are scaled by a power of two to just below 2^15, where no product gets lost (xi: back to their size, 2^24 included). Sums of 8 products
// stay fp16, a field position each.
// xh: [token][8 values 8 j ..][lane]: pairs (k, k + 4), but (2 k, 2 k + 1) for I4L. sx: the plain sums of each 16 values, for the minimum (Q6L, I4L: for the quants' offset)
constexpr int LX = 8;
}  // namespace hct
// Q8L (ls.cuh: blocks of 256 values, their eight scales behind them) as one more of these formats: a lane has 64 values in a row and two scales. Its bytes + 128 are I4L's case
template <> struct LSRow<T_Q8L> {
    uint4 w[4];
    uint32_t d[2];
};
namespace hct {
__device__ __forceinline__ bool ls_near(int type) { return type == T_I4L || type == T_Q8L; }  // the activations' pairs are neighbours
template <int T>
__device__ __forceinline__ void ls_get(const uint8_t* p, int lane, LSRow<T>& s) {
    if constexpr (T == T_Q8L) {
        const uint8_t* const b = p + 272 * (lane >> 2);
#pragma unroll
        for (int k = 0; k < 4; ++k) s.w[k] = q8l_ld128(b + 64 * (lane & 3) + 16 * k);
#pragma unroll
        for (int k = 0; k < 2; ++k) s.d[k] = q8l_ld16(b + 256 + 4 * (lane & 3) + 2 * k);
    } else ls_load<T>(p, lane, s);
}
template <int T, int NT>
__device__ __forceinline__ void ls_dotn(const LSRow<T>& s, const uint4 (&xh)[NT][LX][32], const float (&sx)[NT][4][32], const float (&xi)[NT][32], int lane, const I4Tab& tb, float* v) {
    constexpr bool I4 = T == T_I4L, Q6 = T == T_Q6L, Q8 = T == T_Q8L;
    constexpr int G = Q6 ? 4 : 2, NJ = 8 / G, NQ = T == T_Q4L ? 8 : T == T_Q5L ? 10 : T == T_Q6L ? 12 : 8;  // parts with a scale of their own
    float d[G], m[G];
    if constexpr (Q6) {
        const float e = __half2float(__ushort_as_half((unsigned short)s.x));
#pragma unroll
        for (int g = 0; g < G; ++g) d[g] = e * (float)(int8_t)(s.q[12] >> (8 * g)), m[g] = d[g] * 32.f;
    } else if constexpr (Q8) {
#pragma unroll
        for (int g = 0; g < 2; ++g) d[g] = __half2float(__ushort_as_half((unsigned short)s.d[g])), m[g] = d[g] * 128.f;
    } else if constexpr (I4) {
        const float e = ls_i4_d(s.x, lane);
        d[0] = e * (float)((int)(s.x & 63) - 32), d[1] = e * (float)((int)((s.x >> 6) & 63) - 32), m[0] = d[0] * 128.f, m[1] = d[1] * 128.f;
    } else {
        const uint32_t D = s.q[NQ];
        const float2 dm = ls_dm(D, lane);
        d[0] = dm.x * (float)(D & 63), m[0] = dm.y * (float)((D >> 6) & 63), d[1] = dm.x * (float)((D >> 12) & 63), m[1] = dm.y * (float)((D >> 18) & 63);
    }
    float sum[NT];
#pragma unroll
    for (int c = 0; c < NT; ++c) sum[c] = 0.f, v[c] = 0.f;
    auto h2 = [](const uint32_t& u) { return *(const half2*)&u; };
    [[maybe_unused]] auto win = [&](int at, int n) {  // n bits from bit at on, more above them
        const int wd = at / 32, sh = at % 32;
        if constexpr (Q8) return 0u;
        else return sh == 0 ? s.q[wd] : sh + n <= 32 ? s.q[wd] >> sh : __funnelshift_r(s.q[wd], wd + 1 < NQ ? s.q[wd + 1] : 0u, sh);
    };
#pragma unroll
    for (int g = 0; g < G; ++g) {
        half2 a[NT][2];  // by place: Q4L bits 0, 4; Q5L 0, 5; Q6L 0, 4; I4L: 0, 0
#pragma unroll
        for (int i = 0; i < NJ; ++i) {
            const int j = NJ * g + i;
            uint32_t q[4];  // two weights each; number 0 and 2 in the first place
            if constexpr (T == T_Q4L) {
                const uint32_t w = s.q[j], z = w >> 8;
                q[0] = w & 0x000F000Fu, q[1] = w & 0x00F000F0u, q[2] = z & 0x000F000Fu, q[3] = z & 0x00F000F0u;
            } else if constexpr (T == T_Q5L) {
                const uint32_t A = win(40 * j, 20), B = win(40 * j + 20, 20), lo = NEO_PRMT(A, B, 0x5410u), hi = NEO_PRMT(A, B, 0x6521u) >> 2;  // bits 0 - 15 and 10 - 25 of both
                q[0] = lo & 0x001F001Fu, q[1] = lo & 0x03E003E0u, q[2] = hi & 0x001F001Fu, q[3] = hi & 0x03E003E0u;
            } else if constexpr (Q6) {
                const uint32_t A = win(48 * j, 24), B = win(48 * j + 24, 24), lo = NEO_PRMT(A, B, 0x5410u), hi = NEO_PRMT(A, B, 0x6521u);  // bits 0 - 15 and 8 - 23 of both
                q[0] = lo & 0x003F003Fu, q[1] = (lo >> 2) & 0x03F003F0u, q[3] = hi & 0x03F003F0u, q[2] = (hi >> 10) & 0x003F003Fu;  // the third before the fourth
            } else if constexpr (Q8) {
                const uint4& v4 = s.w[j >> 1];
                const uint32_t A = (j & 1 ? v4.z : v4.x) ^ 0x80808080u, B = (j & 1 ? v4.w : v4.y) ^ 0x80808080u;
                q[0] = NEO_PRMT(A, 0u, 0x4140u), q[1] = NEO_PRMT(A, 0u, 0x4342u), q[2] = NEO_PRMT(B, 0u, 0x4140u), q[3] = NEO_PRMT(B, 0u, 0x4342u);
            } else {
                const uint32_t w = s.q[j], A = i4_look4(tb, w), B = i4_look4(tb, w >> 16);
                q[0] = NEO_PRMT(A, 0u, 0x4140u), q[1] = NEO_PRMT(A, 0u, 0x4342u), q[2] = NEO_PRMT(B, 0u, 0x4140u), q[3] = NEO_PRMT(B, 0u, 0x4342u);
            }
#pragma unroll
            for (int c = 0; c < NT; ++c) {
                const uint4 x = xh[c][j][lane];
                const uint32_t x2 = Q6 ? x.w : x.z, x3 = Q6 ? x.z : x.w;
                if (i == 0) a[c][0] = __hmul2(h2(q[0]), h2(x.x)), a[c][1] = __hmul2(h2(q[1]), h2(x.y));
                else a[c][0] = __hfma2(h2(q[0]), h2(x.x), a[c][0]), a[c][1] = __hfma2(h2(q[1]), h2(x.y), a[c][1]);
                a[c][0] = __hfma2(h2(q[2]), h2(x2), a[c][0]), a[c][1] = __hfma2(h2(q[3]), h2(x3), a[c][1]);
            }
        }
#pragma unroll
        for (int c = 0; c < NT; ++c) {
            const float p = __low2float(a[c][0]) + __high2float(a[c][0]), r = __low2float(a[c][1]) + __high2float(a[c][1]);
            sum[c] = fmaf(d[g], T == T_Q4L || Q6 ? fmaf(r, 0x1p-4f, p) : T == T_Q5L ? fmaf(r, 0x1p-5f, p) : p + r, sum[c]);
            v[c] = fmaf(-m[g], Q6 ? sx[c][g][lane] : sx[c][2 * (g & 1)][lane] + sx[c][2 * (g & 1) + 1][lane], v[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NT; ++c) v[c] = fmaf(sum[c], xi[c][lane], v[c]);
}
// a slice's 64 activations by four warps, 16 each: first the largest of them (m; mx[part][lane]) and, behind a barrier, the scaled pairs of 16 (ls_put)
__device__ __forceinline__ float ls_most(const float (&x)[16], float& a) {
    float m = 0.f;
    a = 0.f;
#pragma unroll
    for (int k = 0; k < 16; ++k) m = fmaxf(m, fabsf(x[k])), a += x[k];
    return m;
}
__device__ __forceinline__ void ls_put(const float (&x)[16], float m, int p, int lane, bool i4, uint4 (&xh)[LX][32], float (&xi)[32]) {
    const int e = m > 0.f && m < INFINITY ? min(max(141 - (int)((__float_as_uint(m) >> 23) & 255), -100), 100) : 0;  // the largest into [2^14, 2^15)
    const float f = __uint_as_float((uint32_t)(127 + e) << 23);
    if (p == 0) xi[lane] = __uint_as_float((uint32_t)(127 + 24 - e) << 23);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        half2 h[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) h[k] = __floats2half2_rn(f * (i4 ? x[8 * j + 2 * k] : x[8 * j + k]), f * (i4 ? x[8 * j + 2 * k + 1] : x[8 * j + k + 4]));
        xh[2 * p + j][lane] = make_uint4(*(const uint32_t*)&h[0], *(const uint32_t*)&h[1], *(const uint32_t*)&h[2], *(const uint32_t*)&h[3]);
    }
}
template <int T>
__device__ __forceinline__ void ls_ask(const uint8_t* p, int lane, LSRow<T>& s, bool is) {
    if constexpr (T == T_Q8L) {
        const uint8_t* const b = p + 272 * (lane >> 2);
#pragma unroll
        for (int k = 0; k < 4; ++k) s.w[k] = q8l_ld128(b + 64 * (lane & 3) + 16 * k, is);
#pragma unroll
        for (int k = 0; k < 2; ++k) s.d[k] = q8l_ld16(b + 256 + 4 * (lane & 3) + 2 * k, is);
    } else {  // without a branch and without idle lanes asking
    const uint32_t* const w = (const uint32_t*)p + lane;
#pragma unroll
    for (int k = 0; k < ls_words<T>(); ++k) s.q[k] = 0, q8l_ld32_to(s.q[k], (const uint8_t*)(w + 32 * k), is);
    if constexpr (T == T_I4L) s.x = q8l_ld16(p + 8 * 128 + 2 * lane, is);
    if constexpr (T == T_Q6L) s.x = q8l_ld16(p + 13 * 128 + 2 * (lane >> 2), is);
    }
}
// the first row, before the format is a constant: 11 words and the half word of I4L, into the registers where a router's row lies otherwise
__device__ __forceinline__ uint32_t& ls_reg(Row& o, int k) {
    uint4& q = o.q[k >> 2].q;
    return (k & 3) == 0 ? q.x : (k & 3) == 1 ? q.y : (k & 3) == 2 ? q.z : q.w;
}
// (11 words whatever the format: behind a shorter row lies the next one, and the matrix is not the last thing in the card's memory)
__device__ __forceinline__ void ls_first(const uint8_t* p, int type, int lane, Row& o) {
    if (type == T_Q8L) {
        LSRow<T_Q8L> s;
        ls_get<T_Q8L>(p, lane, s);
#pragma unroll
        for (int k = 0; k < 4; ++k) o.q[k].q = s.w[k];
        o.q[0].d = s.d[0], o.q[1].d = s.d[1];
        return;
    }
#pragma unroll
    for (int k = 0; k < 11; ++k) ls_reg(o, k) = ls_ldcg((const uint32_t*)(p + 128 * k + 4 * lane));
    o.q[3].d = q8l_ld16(p + 8 * 128 + 2 * lane);
}
// An attention layer's keys and values behind its queries: two more matrices, bf16, W1 and W2 with n1 and n2 rows of 4,096 bytes; at most a row a warp. The activations back from their pairs
template <int T, int NT>
__device__ __forceinline__ void ls_bf16(const MixJoin& jn, int b0, int lane, int wi, const uint4 (&xh)[NT][LX][32], const float (&xi)[NT][32]) {
    constexpr int NP = sw_np1<NT>();
    const int n = jn.n1 + jn.n2, r0 = b0 * n / MX_B, nr = (b0 + 1) * n / MX_B - r0, r = r0 + wi;
    const bool is = wi < nr;
    const uint8_t* const p = (r < jn.n1 ? jn.W1 + (size_t)r * 4096 : jn.W2 + (size_t)(r - jn.n1) * 4096) + 128 * lane;
    uint4 w[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) w[j] = q8l_ld128(p + 16 * j, is);
    float v[NP];
#pragma unroll
    for (int c = 0; c < NP; ++c) v[c] = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t u[4] = {w[j].x, w[j].y, w[j].z, w[j].w};
        float f[8];
#pragma unroll
        for (int k = 0; k < 4; ++k) f[2 * k] = __uint_as_float(u[k] << 16), f[2 * k + 1] = __uint_as_float(u[k] & 0xffff0000u);
#pragma unroll
        for (int c = 0; c < NT; ++c) {
            const uint4 x = xh[c][j][lane];
            const uint32_t z[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const half2 h = *(const half2*)&z[k];
                v[c] = fmaf(f[T == T_I4L ? 2 * k + 1 : k + 4], __high2float(h), fmaf(f[T == T_I4L ? 2 * k : k], __low2float(h), v[c]));
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NT; ++c) v[c] *= xi[c][lane] * 0x1p-24f;
    const float a = sw_sum<NP>(v, lane);
    const int c = lane / (32 / NP);
    if (lane % (32 / NP) == 0 && c < NT && is) (r < jn.n1 ? jn.y1 + (size_t)c * jn.n1 + r : jn.y2 + (size_t)c * jn.n2 + r - jn.n1)[0] = a;
}
template <int T, int NT>
__device__ __forceinline__ void ls_loop(const MixJoin& jn, int b0, int nf, int lane, int wi, const Row& r0, const uint4 (&xh)[NT][LX][32], const float (&sx)[NT][4][32], const float (&xi)[NT][32], float (&val)[NT][224]) {
    constexpr int NP = sw_np1<NT>();
    LSRow<T> ra, rc;
    if constexpr (T == T_Q8L) {
#pragma unroll
        for (int k = 0; k < 4; ++k) ra.w[k] = r0.q[k].q;
        ra.d[0] = r0.q[0].d, ra.d[1] = r0.q[1].d;
    } else {
#pragma unroll
        for (int k = 0; k < ls_words<T>(); ++k) ra.q[k] = ls_reg(const_cast<Row&>(r0), k);
        ra.x = r0.q[3].d;
    }
    I4Tab tb;
    if constexpr (T == T_I4L) tb = i4_tab();
    auto ask = [&](int i, LSRow<T>& s) { 
        const int row = ls_row(b0, i), q1 = row - (jn.nr - jn.n1 - jn.n2), q2 = q1 - jn.n1;  // (8 bits: the keys' and values' rows are in the same format and follow the queries')
        const uint8_t* const p = T == T_Q8L && q2 >= 0 ? jn.W2 + (size_t)q2 * 2176 : T == T_Q8L && q1 >= 0 ? jn.W1 + (size_t)q1 * 2176 : jn.W + (size_t)row * (uint32_t)jn.rb;
        ls_ask<T>(p, lane, s, i < nf);
    };
    auto one = [&](const LSRow<T>& s, int i) {
        float v[NP];
#pragma unroll
        for (int c = NT; c < NP; ++c) v[c] = 0.f;
        ls_dotn<T, NT>(s, xh, sx, xi, lane, tb, v);
        const float a = sw_sum<NP>(v, lane);
        const int c = lane / (32 / NP);
        if (lane % (32 / NP) == 0 && c < NT && i < nf) val[c][i] = a;
    };
#pragma unroll 1
    for (int i = wi; i < nf; i += 2 * NWARP) {
        ask(i + NWARP, rc);
        one(ra, i);
        ask(i + 2 * NWARP, ra);
        if (i + NWARP < nf) one(rc, i + NWARP);
    }
    if constexpr (T != T_Q8L)
        if (jn.n1) ls_bf16<T, NT>(jn, b0, lane, wi, xh, xi);
}
template <int NT>
__device__ __forceinline__ void ls_behind(const MixJoin& jn, int b, int tid, const Row& first, uint4 (&xh)[NT][LX][32], unsigned tag, unsigned* err) {
    static_assert(4 * NT <= NWARP, "a warp a token and quarter of the slices");
    __shared__ float sx[NT][4][32], xi[NT][32], val[NT][224], mx[NT][4][32];
    const int lane = tid & 31, wi = tid >> 5, nf = ls_nrow(b, jn.nr), c = min(wi >> 2, NT - 1), p = wi & 3;
    const bool is = wi < 4 * NT;
    WT(4);
    float x[16];
    {
        uint4 g[4];
        const float* const mp = jn.mx + ((size_t)(b % MXJ_COPIES) * NT + c) * E + 64 * lane + 16 * p;
#pragma unroll
        for (int k = 0; k < 4; ++k) g[k] = mx_vol4_if(mp + 4 * k, is);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 v = mx_get(mp + 4 * k, g[k], tag, err);
            x[4 * k] = v.x, x[4 * k + 1] = v.y, x[4 * k + 2] = v.z, x[4 * k + 3] = v.w;
        }
    }
    if (is) mx[c][p][lane] = ls_most(x, sx[c][p][lane]);
    __syncthreads();
    if (is) ls_put(x, fmaxf(fmaxf(mx[c][0][lane], mx[c][1][lane]), fmaxf(mx[c][2][lane], mx[c][3][lane])), p, lane, ls_near(jn.lt), xh[c], xi[c]);
    __syncthreads();
    WT(5);
    if (jn.lt == T_Q4L) ls_loop<T_Q4L, NT>(jn, b, nf, lane, wi, first, xh, sx, xi, val);
    else if (jn.lt == T_Q5L) ls_loop<T_Q5L, NT>(jn, b, nf, lane, wi, first, xh, sx, xi, val);
    else if (jn.lt == T_Q8L) ls_loop<T_Q8L, NT>(jn, b, nf, lane, wi, first, xh, sx, xi, val);
    else ls_loop<T_I4L, NT>(jn, b, nf, lane, wi, first, xh, sx, xi, val);
    // what a recurrent layer's convolution needs, a thread a row (the first C rows; as in k_mix, J)
    const int row = ls_row(b, tid);
    const bool cv = tid < nf && row < jn.C;
    const float* const sp = jn.state + row;
    const float4 cw = ldf4_if((const float4*)jn.w + row, cv);
    float s0 = ldf_if(sp, cv), s1 = ldf_if(sp + jn.C, cv), s2 = ldf_if(sp + 2 * jn.C, cv);
    WT(6);
    __syncthreads();
    WT(7);
    if (tid < nf) {
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            const float x = val[k][tid];
            if (!cv) {
                const int q1 = jn.lt == T_Q8L ? row - (jn.nr - jn.n1 - jn.n2) : -1, q2 = q1 - jn.n1;
                if (q1 < 0 || !jn.n1) jn.y[(size_t)k * jn.ldy + row] = x;
                else if (q2 < 0) jn.y1[(size_t)k * jn.n1 + q1] = x;
                else jn.y2[(size_t)k * jn.n2 + q2] = x;
                continue;
            }
            float a = 0.f;
            a += s0 * cw.x;
            a += s1 * cw.y;
            a += s2 * cw.z;
            a += x * cw.w;
            jn.out[(size_t)k * jn.C + row] = a / (1.0f + expf(-a));
            if (jn.px) jn.px[(size_t)k * jn.C + row] = x;
            s0 = s1, s1 = s2, s2 = x;
        }
        if (cv && jn.commit) jn.state[row] = s0, jn.state[jn.C + row] = s1, jn.state[2 * jn.C + row] = s2;
    }
}
