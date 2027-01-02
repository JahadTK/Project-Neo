// Project Neo: the best word of a greedy step in two rounds, two linked cards, 1 to 6 tokens; included by matvec.cu.
//   1  every row of the output matrix (half of them a card) against a copy in 2 bits, 512 bytes a row, in fp16 pairs: a sum c, and a bound on how far the true logit can be from it. The copy
//      errs at random: its error's expected size is |x| |w - copy| / sqrt(2048), and the bound is RO_SIG times that. Two things made the real errors larger than such a guess and are taken out:
//      16 columns that hold 30 % of x's energy at every token (RO_H; those in 8 bits), and the shrinking of a coarse copy, by 13 %, which hits the largest scores most (a row's scale is chosen
//      so that copy . row = row . row). Measured on 344 real inputs, 248,320 rows each: the largest error of a best word 3.3 times the expected size, of any word within 8 of it 4.5 times.
//      Errors are only that random while no other column of x is large: one state in some thousand has most of its energy in eight others, and its best word's weights are large in all of them
//      (an error of 11.6 times the expected size). A column with more than RO_BIG of the energy therefore counts with the row's largest error, not the expected one
//   2  every block computes the logit of its best row from the matrix itself, the largest of both cards' is L. A row with c + bound < L cannot win; the others are computed from the matrix
// So the word is the matrix's own best one. The logits themselves are not made: who needs them has them computed (Model::whole_logits)
constexpr int RO_B = 56, RO_W = 16, RO_T = 6, RO_G = 71, RO_G1 = 144;  // blocks, warps, tokens, groups of 32 rows a block (one card has all rows: RO_G1, and up to 4 tokens)
constexpr float RO_SIG = 8.f, RO_BIG = .015f;  // the bound, in expected errors; see above
constexpr int RO_NH = 16, RO_ROW = 512, RO_REC = RO_ROW + 32;  // columns in 8 bits; bytes a row: the copy, with its record (scale, bound, the 8 bits' scale, the largest error of a column) and the 8 bits
constexpr int ro_h(int i) {  // x's large columns: a property of the model, whatever file it is in. Another model's would only leave more rows for the second round
    constexpr int H[RO_NH] = {375, 390, 425, 504, 867, 966, 999, 1014, 1031, 1057, 1131, 1157, 1343, 1627, 1728, 1812};
    return H[i];
}
__constant__ short ro_hc[RO_NH] = {ro_h(0), ro_h(1), ro_h(2), ro_h(3), ro_h(4), ro_h(5), ro_h(6), ro_h(7), ro_h(8), ro_h(9), ro_h(10), ro_h(11), ro_h(12), ro_h(13), ro_h(14), ro_h(15)};
template <int I = 0> __device__ __forceinline__ int ro_large(int f) {  // which of the four values 4 f .. are large columns, a bit each
    if constexpr (I < RO_NH) {
        constexpr int c = ro_h(I);
        return (f == c >> 2 ? 1 << (c & 3) : 0) | ro_large<I + 1>(f);
    } else return 0;
}
constexpr size_t RO_WORDS = RO_T * RO_B * 3;                        // a card's own words: a block's first candidate, then its best: value, row
constexpr size_t RO_IN = RO_T * RO_B + RO_T * 2;                    // what the other card writes: its blocks' candidates, its best

// a row: q in 0 .. 3, w about s (q - 1.5). Columns 16 i + p and 16 i + p + 8 (p < 8) are the two halves' bits 2 p .. of word i, so that a mask makes an fp16 pair of them (subnormal: n 2^-24)
template <int T>
__global__ void k_rough_pack(const uint8_t* __restrict__ W, size_t rb, int nr, uint4* __restrict__ P, float4* __restrict__ se, uint4* __restrict__ hv) {
    __shared__ float acc[64], hw[RO_NH];
    const int r = blockIdx.x, i = threadIdx.x;  // 64 threads, 32 columns each
    if (r >= nr) return;
    float v[32];
    int large = 0;
#pragma unroll
    for (int g = 0; g < 4; ++g) dq8<T>(W + (size_t)r * rb, i >> 3, (i & 7) * 4 + g, v + 8 * g);
    for (int j = 0; j < RO_NH; ++j)
        if (ro_hc[j] >> 5 == i) hw[j] = v[ro_hc[j] & 31], large |= 1 << (ro_hc[j] & 31);
    auto total = [&](float x) {
        __syncthreads();
        acc[i] = x;
        __syncthreads();
        float s = 0.f;
        for (int k = 0; k < 64; ++k) s += acc[k];
        return s;
    };
    float q2 = 0.f;
    for (int k = 0; k < 32; ++k) q2 += large >> k & 1 ? 0.f : v[k] * v[k];
    q2 = total(q2);
    const float sd = sqrtf(q2 / (2048 - RO_NH));
    auto level = [](float x, float s) { return min(3, max(0, (int)floorf(x / s) + 2)); };
    float be = 1e30f, bs = 1.f, scale = 0.f;
    for (int t = 0; t < 24 && sd > 0.f; ++t) {
        const float s = sd * (.7f + .03f * t);
        float aw = 0.f, aa = 0.f;
        for (int k = 0; k < 32; ++k) {
            const float a = level(v[k], s) - 1.5f;
            if (!(large >> k & 1)) aw += a * v[k], aa += a * a;
        }
        aw = total(aw), aa = total(aa);
        const float f = q2 / aw, e = f * f * aa - q2;  // |f a - w|^2 where f a . w = w . w
        if (e < be) be = e, bs = s, scale = f;
    }
    uint32_t o[2] = {};
    for (int k = 0; k < 32; ++k) o[k >> 4] |= (uint32_t)(sd > 0.f ? level(v[k], bs) : 0) << (2 * (k & 7) + (k & 8 ? 16 : 0));
    ((uint2*)(P + ((size_t)(r >> 5) * 32 + (i >> 1)) * 32 + (r & 31)))[i & 1] = make_uint2(o[0], o[1]);
    float m = 0.f;
    for (int k = 0; k < 32; ++k)
        if (!(large >> k & 1)) m = fmaxf(m, fabsf(v[k] - (sd > 0.f ? scale * (level(v[k], bs) - 1.5f) : 0.f)));
    __syncthreads();
    acc[i] = m;
    __syncthreads();
    if (i) return;
    float worst = 0.f;
    for (int k = 0; k < 64; ++k) worst = fmaxf(worst, acc[k]);
    m = 0.f;
    for (int j = 0; j < RO_NH; ++j) m = fmaxf(m, fabsf(hw[j]));
    const float s = m > 0.f ? m / 127 : 1.f;
    uint32_t b[4] = {};
    for (int j = 0; j < RO_NH; ++j) b[j >> 2] |= ((uint32_t)(int)rintf(hw[j] / s) & 255) << 8 * (j & 3);
    hv[r] = make_uint4(b[0], b[1], b[2], b[3]);
    se[r] = make_float4(scale, sd > 0.f ? RO_SIG * sqrtf(fmaxf(be, 0.f) / 2048) : 0.f, s, worst);
}

__device__ __forceinline__ unsigned long long ro_vol(const unsigned long long* p) {
    unsigned long long v;
    asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ unsigned ro_wait(const unsigned long long* p, unsigned tag, bool is, bool& late) {  // the value of a word that carries the launch's number
    unsigned long long w = is ? ro_vol(p) : (unsigned long long)tag << 32;
    for (unsigned n = 0; (unsigned)(w >> 32) != tag; ++n) {
        if (n > 1u << 24) {
            late = true;
            break;
        }
        w = ro_vol(p);
    }
    return (unsigned)w;
}
__device__ __forceinline__ unsigned long long ro_word(unsigned v, unsigned tag) { return v | (unsigned long long)tag << 32; }

template <int T, int NT, bool ONE = false>
__global__ void __launch_bounds__(RO_W * 32, 1) k_rough(const uint4* __restrict__ P, const float4* __restrict__ se, const uint4* __restrict__ hv, const uint8_t* __restrict__ W, size_t rb, int nr, int base, const float* __restrict__ x,
                                                       unsigned long long* own, unsigned long long* in, unsigned long long* out, unsigned tag, int rank, int* tok, float* keep) {
    // more than 4 tokens: the rows' bounds in bytes (half steps, rounded up), and x for the second round straight from the card's memory: a block has a handful of rows left
    constexpr bool WIDE = NT > 4 || ONE;  // one card: twice the rows
    using UP = typename std::conditional<WIDE, unsigned char, unsigned short>::type;
    constexpr int ROWS = (ONE ? RO_G1 : RO_G) * 32, R1 = NT * (4096 + ROWS * (int)sizeof(UP)), REGION = !WIDE && NT * 8192 > R1 ? NT * 8192 : R1;
    __shared__ __align__(16) char mem[REGION];
    uint4(&xq)[NT][256] = *reinterpret_cast<uint4(*)[NT][256]>(mem);                                  // round 1: x in fp16 pairs as the copy's words want them
    UP(&up)[NT][ROWS] = *reinterpret_cast<UP(*)[NT][ROWS]>(mem + NT * 4096);  // the most a row's logit can be, rounded up
    float4(&xf)[NT][16][32] = *reinterpret_cast<float4(*)[NT][16][32]>(mem);                          // round 2: x as it is: [k][lane] values 64 lane + 4 k ..
    __shared__ unsigned short list[ROWS];  // the rows left; up to 4 tokens: the tokens that need them in the upper bits
    __shared__ float yb[RO_W][NT];
    __shared__ float red[NT][3][RO_W], nx[NT], sx[NT], xh[NT][RO_NH], nh[NT], qx[NT], G[NT], F[NT], bv[NT][RO_W], L[NT];
    __shared__ int bi[NT][RO_W], cnt;
    const int b = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wi = tid >> 5, NG = (nr + 31) >> 5;
    bool late = false;
    // ---- x: length, sum, and the power of two that brings its largest value to [2^14, 2^15)
    constexpr int NL = (NT * 256 + RO_W * 32 - 1) / (RO_W * 32);
    float4 v[NL][2];
#pragma unroll
    for (int k = 0; k < NL; ++k) {
        const int i = tid + k * RO_W * 32;
        const bool is = i < NT * 256;
        const int f0 = 4 * (i >> 1) + (i & 1), f1 = f0 + 2;  // a uint4 of xq: columns 16 w + 4 (i & 1) .. and those 8 further on
        v[k][0] = ldf4_if((const float4*)x + f0, is), v[k][1] = ldf4_if((const float4*)x + f1, is);
        if (is && keep && b == 0) ((float4*)keep)[f0] = v[k][0], ((float4*)keep)[f1] = v[k][1];
    }
    {  // the large columns: apart
        const bool is = tid < NT * RO_NH;
        const float h = ldf_if(x + (size_t)(is ? tid / RO_NH : 0) * 2048 + ro_hc[tid % RO_NH], is);
        if (is) xh[tid / RO_NH][tid % RO_NH] = h;
#pragma unroll
        for (int k = 0; k < NL; ++k) {
            const int i = (tid + k * RO_W * 32) & 255, f0 = 4 * (i >> 1) + (i & 1), m0 = ro_large(f0), m1 = ro_large(f0 + 2);
            float4 &a = v[k][0], &c = v[k][1];
            if (m0 & 1) a.x = 0.f;
            if (m0 & 2) a.y = 0.f;
            if (m0 & 4) a.z = 0.f;
            if (m0 & 8) a.w = 0.f;
            if (m1 & 1) c.x = 0.f;
            if (m1 & 2) c.y = 0.f;
            if (m1 & 4) c.z = 0.f;
            if (m1 & 8) c.w = 0.f;
        }
    }
    auto group = [&](int g) { return P + (size_t)g * 32 * 32 + lane; };
    int g = b + RO_B * wi, at = wi;
    uint4 u0, u1;
    if (g < NG) u0 = q8l_ld128((const uint8_t*)group(g));
#pragma unroll
    for (int k = 0; k < NL; ++k) {  // warp wi: piece wi + 16 k, 256 values of token piece / 8
        const int pc = wi + k * RO_W;
        float q = 0.f, s = 0.f, m = 0.f;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float4 a = v[k][j];
            q += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w, s += a.x + a.y + a.z + a.w, m = fmaxf(m, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))));
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o), s += __shfl_xor_sync(0xffffffffu, s, o), m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane == 0 && pc < NT * 8) red[pc >> 3][0][pc & 7] = q, red[pc >> 3][1][pc & 7] = s, red[pc >> 3][2][pc & 7] = m;
    }
    if (tid == 0) cnt = 0;
    __syncthreads();
    if (tid < NT) {
        float q = 0.f, s = 0.f, m = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) q += red[tid][0][k], s += red[tid][1][k], m = fmaxf(m, red[tid][2][k]);
        const int e = m > 0.f ? min(max(141 - (int)((__float_as_uint(m) >> 23) & 255), -100), 100) : 0;
        float l = 0.f;
#pragma unroll
        for (int j = 0; j < RO_NH; ++j) l += xh[tid][j] * xh[tid][j];
        nh[tid] = RO_SIG * .2887f * sqrtf(l), qx[tid] = q, nx[tid] = 1.0001f * sqrtf(q), sx[tid] = s, F[tid] = __uint_as_float((uint32_t)(127 + e) << 23), G[tid] = __uint_as_float((uint32_t)(127 + 24 - e) << 23);
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < NL; ++k) {
        const int i = tid + k * RO_W * 32;
        if (i >= NT * 256) continue;
        const float f = F[i >> 8], f1 = f * 0.25f, f2 = f * 0.0625f, f3 = f * 0.015625f;  // the bits of the places 1, 2, 3 are worth 4, 16, 64 times as much
        const float4 a = v[k][0], c = v[k][1];
        const half2 p0 = __floats2half2_rn(a.x * f, c.x * f), p1 = __floats2half2_rn(a.y * f1, c.y * f1), p2 = __floats2half2_rn(a.z * f2, c.z * f2), p3 = __floats2half2_rn(a.w * f3, c.w * f3);
        xq[i >> 8][i & 255] = make_uint4(*(const uint32_t*)&p0, *(const uint32_t*)&p1, *(const uint32_t*)&p2, *(const uint32_t*)&p3);
    }
#pragma unroll
    for (int k = 0; k < NL; ++k) {  // the sizes of the columns that count with their worst error
        const int pc = wi + k * RO_W;
        if (pc >= NT * 8) continue;
        const float big = RO_BIG * qx[pc >> 3];
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float4 a = v[k][j];
            s += (a.x * a.x > big ? fabsf(a.x) : 0.f) + (a.y * a.y > big ? fabsf(a.y) : 0.f) + (a.z * a.z > big ? fabsf(a.z) : 0.f) + (a.w * a.w > big ? fabsf(a.w) : 0.f);
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) red[pc >> 3][0][pc & 7] = s;
    }
    __syncthreads();
    float bx[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        bx[t] = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) bx[t] += red[t][0][k];
    }
    // ---- 1: a group of 32 rows a warp, 64 columns a load; the next ones are asked for in front of the products
    float lb[NT];
    int li[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) lb[t] = -INFINITY, li[t] = 0;
    // 64 columns: one chain of fp16 products a token (a conversion to fp32 costs as much as four products; the chain's rounding is a thousandth of what the 2 bits leave out)
    auto part = [&](const uint4& q, int ch, float (&s)[NT]) {
        const uint32_t w[4] = {q.x, q.y, q.z, q.w};
        half2 h[NT];
#pragma unroll
        for (int d = 0; d < 4; ++d)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const uint32_t a = e ? w[d] >> 8 : w[d], n[4] = {a & 0x00030003u, a & 0x000c000cu, a & 0x00300030u, a & 0x00c000c0u};
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const uint4 y = xq[t][8 * ch + 2 * d + e];
                    const uint32_t z[4] = {y.x, y.y, y.z, y.w};
                    h[t] = d | e ? __hfma2(*(const half2*)&n[0], *(const half2*)&z[0], h[t]) : __hmul2(*(const half2*)&n[0], *(const half2*)&z[0]);
#pragma unroll
                    for (int k = 1; k < 4; ++k) h[t] = __hfma2(*(const half2*)&n[k], *(const half2*)&z[k], h[t]);
                }
            }
#pragma unroll
        for (int t = 0; t < NT; ++t) s[t] += __low2float(h[t]) + __high2float(h[t]);
    };
    while (g < NG) {
        const int next = g + RO_B * RO_W;
        const uint4 *const pg = group(g), *const pn = group(next < NG ? next : g);
        const int row = min(g * 32 + lane, nr - 1);
        const float4 sc = __ldcg(se + row);
        const uint4 hq = __ldcg(hv + row);
        float s[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) s[t] = 0.f;
#pragma unroll 1
        for (int k = 0; k < 32; k += 2) {
            u1 = q8l_ld128((const uint8_t*)(pg + (k + 1) * 32));
            part(u0, k, s);
            u0 = q8l_ld128((const uint8_t*)(k + 2 < 32 ? pg + (k + 2) * 32 : pn));
            part(u1, k + 1, s);
        }
        const bool there = g * 32 + lane < nr;
        float hs[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) hs[t] = 0.f;
        const uint32_t hb[4] = {hq.x, hq.y, hq.z, hq.w};
#pragma unroll
        for (int j = 0; j < RO_NH; ++j) {
            const float q = (float)(int8_t)(hb[j >> 2] >> 8 * (j & 3));
#pragma unroll
            for (int t = 0; t < NT; ++t) hs[t] = __fmaf_rn(q, xh[t][j], hs[t]);
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float c = sc.x * fmaf(s[t], G[t], -1.5f * sx[t]) + sc.z * hs[t];
            const float most = there ? c + nx[t] * sc.y + nh[t] * sc.z + bx[t] * sc.w + 2e-3f : -INFINITY;
            up[t][at * 32 + lane] = WIDE ? (UP)(most > -60.f ? min(255, (int)ceilf((most + 60.f) * 2.f)) : 0) : (UP)__half_as_ushort(__float2half_ru(most));
            if (there && c > lb[t]) lb[t] = c, li[t] = g * 32 + lane;
        }
        g = next, at += RO_W;
    }
    const int have = at;  // places of this warp's groups end below here
    // ---- 2: the block's best guess, computed from the matrix
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float m = lb[t];
        int r = li[t];
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float m2 = __shfl_xor_sync(0xffffffffu, m, o);
            const int r2 = __shfl_xor_sync(0xffffffffu, r, o);
            if (m2 > m || (m2 == m && r2 < r)) m = m2, r = r2;
        }
        if (lane == 0) bv[t][wi] = m, bi[t][wi] = r;
    }
    __syncthreads();
    auto logit = [&](int r, auto val, float* y, auto need) {  // row r of the matrix with the tokens' x that need it (the same for a warp): val(t, k), values 64 lane + 4 k ..
        float w[8][8];
#pragma unroll
        for (int k = 0; k < 8; ++k) dq8<T>(W + (size_t)r * rb, lane >> 2, (lane & 3) * 8 + k, w[k]);
#pragma unroll 1
        for (int t = 0; t < NT; ++t) {
            float s = 0.f;
            if (need(t)) {
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float4 p = val(t, 2 * k), q = val(t, 2 * k + 1);
                    s = __fmaf_rn(w[k][3], p.w, __fmaf_rn(w[k][2], p.z, __fmaf_rn(w[k][1], p.y, __fmaf_rn(w[k][0], p.x, s))));
                    s = __fmaf_rn(w[k][7], q.w, __fmaf_rn(w[k][6], q.z, __fmaf_rn(w[k][5], q.y, __fmaf_rn(w[k][4], q.x, s))));
                }
#pragma unroll
                for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
                y[t] = s;
            }
        }
    };
    if (wi < NT) {
        float m = lane < RO_W ? bv[wi][lane] : -INFINITY;
        int r = lane < RO_W ? bi[wi][lane] : 0;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float m2 = __shfl_xor_sync(0xffffffffu, m, o);
            const int r2 = __shfl_xor_sync(0xffffffffu, r, o);
            if (m2 > m || (m2 == m && r2 < r)) m = m2, r = r2;
        }
        __shared__ float yc[NT];
        const float4* const xp = (const float4*)(x + (size_t)wi * 2048 + 64 * lane);
        logit(r, [&](int, int k) { return xp[k]; }, yc, [&](int t) { return t == wi; });
        __syncwarp();
        if (lane == 0) own[wi * RO_B + b] = ro_word(__float_as_uint(((volatile float*)yc)[wi]), tag);
        if (!ONE && lane == 0) out[wi * RO_B + b] = ro_word(__float_as_uint(((volatile float*)yc)[wi]), tag);
        // the largest of all blocks' of both cards: two words a lane of each
        float l = -INFINITY;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int i = lane + 32 * k;
            const bool is = i < RO_B;
            const float a = __uint_as_float(ro_wait(own + wi * RO_B + i, tag, is, late)), c = ONE ? a : __uint_as_float(ro_wait(in + wi * RO_B + i, tag, is, late));
            if (is) l = fmaxf(l, fmaxf(a, c));
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) l = fmaxf(l, __shfl_xor_sync(0xffffffffu, l, o));
        if (lane == 0) L[wi] = l - 2e-3f;  // (the sums over a row in fp32)
    }
    __syncthreads();
    // ---- the rows that can still win
    auto left = [&](int t, int i) { return WIDE ? up[t][i] == 255 || up[t][i] * .5f - 60.f >= L[t] : __half2float(__ushort_as_half((unsigned short)up[t][i])) >= L[t]; };
#pragma unroll 1
    for (int i = tid; i < have * 32; i += RO_W * 32) {
        const int gr = b + RO_B * (i >> 5);
        if (gr * 32 + (i & 31) >= nr) continue;
        int in_ = 0;
#pragma unroll
        for (int t = 0; t < NT; ++t) in_ |= (int)left(t, i) << t;
        if (in_) list[atomicAdd(&cnt, 1)] = (unsigned short)(WIDE ? i : i | in_ << 12);
    }
    __syncthreads();
    const int n = cnt;
    float best[NT];
    int who[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) best[t] = -INFINITY, who[t] = 0x7fffffff;
    if (n) {
#pragma unroll 1
        for (int i = tid; !WIDE && i < NT * 512; i += RO_W * 32) xf[i >> 9][i & 15][(i & 511) >> 4] = ((const float4*)(x + (size_t)(i >> 9) * 2048))[i & 511];
        __syncthreads();
#pragma unroll 1
        for (int k = wi; k < n; k += RO_W) {
            const int at_ = list[k], i = WIDE ? at_ : at_ & 4095, r = (b + RO_B * (i >> 5)) * 32 + (i & 31);
            int ms = at_ >> 12;
            if (WIDE) {
                ms = 0;
#pragma unroll
                for (int t = 0; t < NT; ++t) ms |= (int)left(t, i) << t;
            }
            logit(r, [&](int t, int k) { return WIDE ? ((const float4*)(x + (size_t)t * 2048 + 64 * lane))[k] : xf[WIDE ? 0 : t][k][lane]; }, yb[wi], [&](int t) { return (ms >> t & 1) != 0; });
            __syncwarp();
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float y = ((volatile float*)yb[wi])[t];
                if ((ms >> t & 1) && (y > best[t] || (y == best[t] && r < who[t]))) best[t] = y, who[t] = r;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
        if (lane == 0) bv[t][wi] = best[t], bi[t][wi] = who[t];
    __syncthreads();
    auto most = [&](float& m, int& r) {
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float m2 = __shfl_xor_sync(0xffffffffu, m, o);
            const int r2 = __shfl_xor_sync(0xffffffffu, r, o);
            if (m2 > m || (m2 == m && r2 < r)) m = m2, r = r2;
        }
    };
    if (wi < NT) {
        float m = lane < RO_W ? bv[wi][lane] : -INFINITY;
        int r = lane < RO_W ? bi[wi][lane] : 0x7fffffff;
        most(m, r);
        unsigned long long* const w = own + RO_T * RO_B + (wi * RO_B + b) * 2;
        if (lane == 0) w[0] = ro_word(__float_as_uint(m), tag), w[1] = ro_word((unsigned)(r == 0x7fffffff ? r : base + r), tag);
        if (b == 0) {  // the first block: all blocks' best, then both cards'
            m = -INFINITY, r = 0x7fffffff;
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int i = lane + 32 * k;
                const bool is = i < RO_B;
                const unsigned long long* const q = own + RO_T * RO_B + (wi * RO_B + i) * 2;
                const float a = __uint_as_float(ro_wait(q, tag, is, late));
                const int c = (int)ro_wait(q + 1, tag, is, late);
                if (is && (a > m || (a == m && c < r))) m = a, r = c;
            }
            most(m, r);
            if (lane == 0) {
                if (rank) out[RO_T * RO_B + 2 * wi] = ro_word(__float_as_uint(m), tag), out[RO_T * RO_B + 2 * wi + 1] = ro_word((unsigned)r, tag);
                else if (!ONE) {
                    const float a = __uint_as_float(ro_wait(in + RO_T * RO_B + 2 * wi, tag, true, late));
                    const int c = (int)ro_wait(in + RO_T * RO_B + 2 * wi + 1, tag, true, late);
                    if (a > m || (a == m && c < r)) m = a, r = c;
                }
            }
            const bool bad = __any_sync(0xffffffffu, late);
            if (lane == 0 && !rank) tok[wi] = bad || r < 0 || r == 0x7fffffff ? -1 : r;
        }
    }
}
