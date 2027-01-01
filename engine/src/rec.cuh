// Project Neo: the recurrent core and its output matrix in one launch, two linked cards, windows of 1 to 8 tokens; included by ops.cu behind go_matrix_all. It stands in for k_gdn_out:
//   - a head lies on two of the first 32 blocks, 64 columns each: the columns of a state have nothing to do with each other until the outputs are normed
//   - a warp has 8 columns, their 128 rows in four parts on its lanes, 32 a lane: the parts of a sum meet by two shuffles, so a token's step needs no barrier (there were five)
//   - the outputs go out as they are; the block that multiplies them has all 128 of a head at once and norms and gates them itself, with factors it has made while it waited
//   - the matrix (Q8L, 2,048 x 2,048) lies in the registers of all 56 blocks, 11 rows a warp, a quarter of the columns; the warps with the state have 5 and ask for them when its steps are done. All
//     tokens are multiplied at once, a weight is decoded once. Some blocks add the quarters up and send the rows
//   - no state is written for a window's tokens: the next launch takes the accepted ones' steps first (GdnLazy), about 1 us each, and writes the state it then has. A warp's values lie in four
//     rows, and stores of quarter lines take 8 us; so they go through shared memory and out in whole lines, when the outputs are gone
constexpr int RC_H = 32, RC_S = 8, RC_M = GO_B - RC_H, RC_R = 11, RC_RS = 5, RC_HR = RC_S * RC_RS + (16 - RC_S) * RC_R;  // rows of a warp, of one with a state, of a block with a state
template <class TW, int NT>
__global__ void __launch_bounds__(512, 1) k_rec(const float* __restrict__ qkv, const float* __restrict__ x, const TW* __restrict__ wba, const float* __restrict__ dt, const float* __restrict__ ssm_a,
                                                float* __restrict__ state, const float* __restrict__ z, int ldz, const float* __restrict__ nw, int nkh, int K, float eps, int commit,
                                                float* __restrict__ beta_out, float* __restrict__ g_out, GdnLazy lazy, const uint8_t* __restrict__ W, size_t rb, float* __restrict__ y,
                                                unsigned long long* words, unsigned long long* mail, unsigned tag, unsigned mtag, unsigned* err, int hold) {
    constexpr int RP = 32, PG = 36;  // rows a lane; a part's place in shared memory: 4 further than it needs, so that the four parts' reads meet other banks
    const int b = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wi = tid >> 5, clk0 = clock(), nvh = GO_H;
    const bool head = b < RC_H, core = head && wi < RC_S;
    unsigned long long *const ow = words, *const pw = words + (size_t)NT * GO_N;
    constexpr int LN = 8;              // accepted tokens at most
    constexpr bool WHOLE = NT <= 6;    // 7 and 8 tokens: no room for the state in shared memory, it goes out directly
    __shared__ __align__(16) uint4 pool[NT > 6 ? 64 * NT : 416];  // the accepted tokens' keys and v; behind the steps the outputs, xs
    float(&lk)[LN][4][PG] = *reinterpret_cast<float(*)[LN][4][PG]>(&pool[0]);
    float(&lv)[LN][64] = *reinterpret_cast<float(*)[LN][64]>((float*)&pool[0] + LN * 4 * PG);
    uint4(&xs)[NT][64] = *reinterpret_cast<uint4(*)[NT][64]>(&pool[0]);
    __shared__ __align__(16) float sv[WHOLE ? 128 : 1][64];
    __shared__ float lbg[LN][2];
    __shared__ float xi[NT][2];
    __shared__ __align__(16) float kq[NT][2][4][PG];
    __shared__ float vs[NT][64], gsum[NT][2][16], bg[NT][2];
    const int h = b >> 1, kh = h % nkh, C = 2 * nkh * SD + nvh * SD, pp = lane >> 3, c = 8 * (wi & 7) + (lane & 7), j = 64 * (b & 1) + c;
    float* const S = state + (size_t)(head ? h : 0) * SD * SD + (size_t)pp * RP * SD + j;
    const int p = b & 3, r0 = head ? (b >> 2) * RC_HR + (core ? wi * RC_RS : RC_S * RC_RS + (wi - RC_S) * RC_R) : RC_H / 4 * RC_HR + ((b - RC_H) >> 2) * 16 * RC_R + wi * RC_R, rn = core ? RC_RS : RC_R;
    static_assert(RC_H / 4 * RC_HR + RC_M / 4 * 16 * RC_R >= GO_N, "rows");
    uint4 q[RC_R];
    uint32_t dd[(RC_R + 1) / 2];
    // a state warp's 32 numbers lie in the registers of the rows, which the other warps have there: side by side the two did not fit (48 bytes of stack)
    auto sg = [&](int i) { const uint4& u = q[i >> 2]; return __uint_as_float((i & 3) == 0 ? u.x : (i & 3) == 1 ? u.y : (i & 3) == 2 ? u.z : u.w); };
    auto sp = [&](int i, float v) {
        uint4& u = q[i >> 2];
        const uint32_t b = __float_as_uint(v);
        if ((i & 3) == 0) u.x = b;
        else if ((i & 3) == 1) u.y = b;
        else if ((i & 3) == 2) u.z = b;
        else u.w = b;
    };
    // the matrix's rows. A block with a state asks for them when a warp has what it needs for the gates: at the start they would stand in front of that in the queue to the memory (gates ready after 20 us instead of 9), behind a meeting they come 3 us later than in the other blocks
    // Every load is made (a row too many is one from the front): the compiler counts loads that always happen, any number of them with one counter. For loads under a predicate it has six in
    // all, and a warp's next load waits until an earlier one is back
    auto rows = [&](auto count) {
#pragma unroll
        for (int r = 0; r < decltype(count)::value; ++r) {
            Q8Lw w;
            q8l_load(W + (size_t)((r0 + r) & (GO_N - 1)) * rb, p, lane, w);
            q[r] = w.q;
            dd[r / 2] = r & 1 ? dd[r / 2] | w.d << 16 : w.d;
        }
    };
    __shared__ int done[2];  // warps through with their part of the gates; the gates are there. No barriers: the compiler lets a warp wait for all its loads in front of one
    auto until = [&](int k, int n) {
#pragma unroll 1
        while (((volatile int*)done)[k] != n) {}
    };
    // where 4 values of sv lie in the state: number i, 16 a row; a part's columns are turned by 8 in sv, so that a warp's four parts meet other banks
    auto line = [&](int i) { return state + (size_t)(head ? h : 0) * SD * SD + (size_t)(i >> 4) * SD + 64 * (b & 1) + ((4 * (i & 15) - 8 * (i >> 9)) & 63); };
    auto wait = [&](auto look) {  // all words of a piece in one loop
#pragma unroll 1
        for (unsigned n = 0; !look(); ++n)
            if (n > 1u << 24) {
                *err = tag;
                break;
            }
    };
    go_stamp(0);
    if (head) {
        if (tid < 2) done[tid] = 0;
        __syncthreads();
        // ---- gates, keys and queries of all tokens; every load asked for at once
        float2 wb[2], wa[2], xv[NT][2];
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int k = tid * 2 + 1024 * q;
            if (sizeof(TW) == 4) {
                wb[q] = *(const float2*)(wba + (size_t)h * K + k), wa[q] = *(const float2*)(wba + (size_t)(nvh + h) * K + k);
            } else {
                const uint32_t ub = *(const uint32_t*)(wba + (size_t)h * K + k), ua = *(const uint32_t*)(wba + (size_t)(nvh + h) * K + k);
                wb[q] = make_float2(__uint_as_float(ub << 16), __uint_as_float(ub & 0xffff0000u)), wa[q] = make_float2(__uint_as_float(ua << 16), __uint_as_float(ua & 0xffff0000u));
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) xv[t][q] = *(const float2*)(x + (size_t)t * K + k);
        }
        // Few loads and wide ones: the compiler has six counters for loads under a condition, and thirty of 4 bytes a warp kept the gates waiting
        const bool norm = wi < 2 * NT;
        const int l4 = 4 * lane;
        const float4 v4 = ldf4_if((const float4*)(qkv + (size_t)(wi >> 1) * C + (wi & 1 ? 0 : nkh * SD) + kh * SD + l4), norm);
        const int vt = tid >> 4, v16 = 4 * (tid & 15);  // the tokens' v and the accepted ones', this block's 64 columns
        const float4 vj = ldf4_if((const float4*)(qkv + (size_t)vt * C + 2 * nkh * SD + h * SD + 64 * (b & 1) + v16), vt < NT);
        const float dth = ldf_if(dt + h, tid < NT), sah = ldf_if(ssm_a + h, tid < NT);
        // the accepted tokens of the window before
        const int ln = lazy.n, lt = (wi - 8) & 15;
        const bool lnorm = lt < 8 && lt < ln;
        const float4 w4 = ldf4_if((const float4*)(lazy.c + (size_t)(lt & 7) * C + nkh * SD + kh * SD + l4), lnorm);
        const float4 lj = ldf4_if((const float4*)(lazy.c + (size_t)vt * C + 2 * nkh * SD + h * SD + 64 * (b & 1) + v16), vt < LN && vt < ln);
        const float lb = ldf_if(lazy.b + (size_t)tid * nvh + h, tid < ln), lg = ldf_if(lazy.g + (size_t)tid * nvh + h, tid < ln);
        // the state behind the few values above
#pragma unroll
        for (int i = 0; i < RP; ++i)
            if (!WHOLE) sp(i, ldf_if(S + i * SD, core));
        // in whole lines, by way of shared memory and by all warps: a warp's own values lie in four rows, 1,000 small requests a block that everything else would stand behind
        float4 sl[4];
#pragma unroll
        for (int k = 0; k < 4; ++k)
            if (WHOLE) sl[k] = __ldcg((const float4*)line(tid + 512 * k));
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float pb = 0.f, pa = 0.f;
#pragma unroll
            for (int q = 0; q < 2; ++q)
                pb = __fmaf_rn(wb[q].y, xv[t][q].y, __fmaf_rn(wb[q].x, xv[t][q].x, pb)), pa = __fmaf_rn(wa[q].y, xv[t][q].y, __fmaf_rn(wa[q].x, xv[t][q].x, pa));
            pb = warp_sum(pb), pa = warp_sum(pa);
            if (lane == 0) gsum[t][0][wi] = pb, gsum[t][1][wi] = pa;
        }
        auto normed = [&](const float4& a, float (&to)[4][PG]) {
            const float ss = warp_sum(__fmaf_rn(a.x, a.x, __fmaf_rn(a.y, a.y, __fmaf_rn(a.z, a.z, __fmul_rn(a.w, a.w)))));
            const float sc = __fmul_rn(rsqrtf(ss / SD + eps / SD), 1.0f / sqrtf((float)SD));
            float* const o = &to[l4 >> 5][l4 & 31];
            o[0] = __fmul_rn(a.x, sc), o[1] = __fmul_rn(a.y, sc), o[2] = __fmul_rn(a.z, sc), o[3] = __fmul_rn(a.w, sc);
        };
        if (norm) normed(v4, kq[wi >> 1][wi & 1]);
        if (lnorm) normed(w4, lk[lt]);
        if (tid < ln) lbg[tid][0] = lb, lbg[tid][1] = expf(lg);
        if (vt < NT) vs[vt][v16] = vj.x, vs[vt][v16 + 1] = vj.y, vs[vt][v16 + 2] = vj.z, vs[vt][v16 + 3] = vj.w;
        if (vt < LN && vt < ln) lv[vt][v16] = lj.x, lv[vt][v16 + 1] = lj.y, lv[vt][v16 + 2] = lj.z, lv[vt][v16 + 3] = lj.w;
        if (WHOLE)
#pragma unroll
            for (int k = 0; k < 4; ++k) *(float4*)&sv[(tid + 512 * k) >> 4][4 * (tid & 15)] = sl[k];
        __threadfence_block();
        if (lane == 0) atomicAdd(&done[0], 1);
        until(0, 16);  // the warps with rows too: theirs would stand in front of the state
        if (!core) rows(std::integral_constant<int, RC_R>());
        if (tid < NT) {
            float be = 0.f, al = 0.f;
#pragma unroll
            for (int w = 0; w < 16; ++w) be += gsum[tid][0][w], al += gsum[tid][1][w];
            const float g = softplus(al + dth) * sah;
            bg[tid][0] = hct::sigq_<(NT <= 2)>(be), bg[tid][1] = expf(g);
            if (!(b & 1)) beta_out[(size_t)tid * nvh + h] = hct::sigq_<(NT <= 2)>(be), g_out[(size_t)tid * nvh + h] = g;
        }
        __threadfence_block();
        if (tid == 0) done[1] = 1;
        if (core) {
            until(1, 1);
            if (WHOLE)
#pragma unroll
                for (int i = 0; i < RP; ++i) sp(i, sv[pp * RP + i][(c + 8 * pp) & 63]);
        }
        go_stamp(1);
    }
    const int u = head ? (wi + RC_S) & 15 : wi, t = u >> 1, f = 512 * p + 256 * (u & 1) + 8 * lane;  // piece u of the outputs this block multiplies; the warps with the state come last
    // its gates and the norm's weights: small loads, asked for in front of the matrix, or they would wait behind it
    float4 f0, f1;
    const bool late = NT > 4 && core;  // (4 tokens and less: the warps with the state stage none)
    auto factors = [&]() {
        const float4 z0 = *(const float4*)(z + (size_t)t * ldz + f), z1 = *((const float4*)(z + (size_t)t * ldz + f) + 1), n0 = *(const float4*)(nw + (f & (SD - 1))), n1 = *((const float4*)(nw + (f & (SD - 1))) + 1);
        f0 = make_float4(n0.x * hct::sigq_<(NT <= 2)>(z0.x), n0.y * hct::sigq_<(NT <= 2)>(z0.y), n0.z * hct::sigq_<(NT <= 2)>(z0.z), n0.w * hct::sigq_<(NT <= 2)>(z0.w)), f1 = make_float4(n1.x * hct::sigq_<(NT <= 2)>(z1.x), n1.y * hct::sigq_<(NT <= 2)>(z1.y), n1.z * hct::sigq_<(NT <= 2)>(z1.z), n1.w * hct::sigq_<(NT <= 2)>(z1.w));
    };
    if (!late && u < 2 * NT) factors();
    if (core) {
        // ---- the steps: decay, k . S, the change, q . S
        const float scale = 1.0f / sqrtf((float)SD);
        // the accepted tokens' steps, then the window's, in one loop (its code once: a layer's has to stay well under 128 KB). last: the step whose state is written for the next launch
        const int ln = lazy.n, last = commit ? ln + NT - 1 : ln - 1;
#pragma unroll 1
        for (int e = 0; e < ln + NT; ++e) {
            const bool old = e < ln;
            const int t = old ? e : e - ln;
            const float4 *const kp = (const float4*)(old ? lk[t][pp] : kq[t][0][pp]), *const qp = (const float4*)kq[old ? 0 : t][1][pp];
            const float eg = old ? lbg[t][1] : bg[t][1], be = old ? lbg[t][0] : bg[t][0], v = old ? lv[t][c] : vs[t][c];
            float a[4] = {0.f, 0.f, 0.f, 0.f}, o[4] = {0.f, 0.f, 0.f, 0.f};
            // keys and queries four at a time, in front of their use: with all of them beside the state the registers do not suffice
#pragma unroll
            for (int g = 0; g < RP / 4; ++g) {
                const float4 k = kp[g];
                const float kk[4] = {k.x, k.y, k.z, k.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float x = __fmul_rn(sg(4 * g + i), eg);
                    sp(4 * g + i, x), a[i] = __fmaf_rn(x, kk[i], a[i]);
                }
            }
            float sum = __fadd_rn(__fadd_rn(a[0], a[1]), __fadd_rn(a[2], a[3]));
            sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 8));
            sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 16));
            const float dl = __fmul_rn(__fadd_rn(v, -sum), be);
#pragma unroll
            for (int g = 0; g < RP / 4; ++g) {
                const float4 k = kp[g], q = qp[g];
                const float kk[4] = {k.x, k.y, k.z, k.w}, qq[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float x = __fmaf_rn(kk[i], dl, sg(4 * g + i));
                    sp(4 * g + i, x), o[i] = __fmaf_rn(x, qq[i], o[i]);
                }
            }
            sum = __fadd_rn(__fadd_rn(o[0], o[1]), __fadd_rn(o[2], o[3]));
            sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 8));
            sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 16));
            if (pp == 0 && !old) ow[(size_t)t * GO_N + h * SD + j] = __float_as_uint(__fmul_rn(sum, scale)) | (unsigned long long)tag << 32;
            if (e == last)
#pragma unroll
                for (int i = 0; i < RP; ++i)
                    if (WHOLE) sv[pp * RP + i][(c + 8 * pp) & 63] = sg(i);
                    else S[i * SD] = sg(i);
        }
        go_stamp(2);
    }
    if (head) __syncthreads();  // the block's pool is free, and the state is there
    if (core && WHOLE && (commit || lazy.n)) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = tid + 256 * k;
            *(uint4*)line(i) = *(const uint4*)&sv[i >> 4][4 * (i & 15)];
        }
    }
    // ---- the matrix's rows, then the outputs of a quarter of the heads
    if (!head)
        while ((int)clock() - clk0 < hold) {}  // the core's values first
    if (!head) rows(std::integral_constant<int, RC_R>());
    if (core && RC_RS) rows(std::integral_constant<int, RC_RS>());
#ifdef NEO_TIMING
#ifdef RC_LAND
    if (!core) {
        uint32_t x = 0;
#pragma unroll
        for (int r = 0; r < RC_R; ++r) x ^= q[r].x;
        if (x == 0x5bd1e995u) *err = 0;
        __syncwarp();
        if (tid == 256 + 64) go_stamp_any(6);
        if (tid == 480) go_stamp_any(7);
    }
#endif
#endif
    if (u < 2 * NT) {
        if (NT > 4 && late) factors();
        const unsigned long long* const xp = ow + (size_t)t * GO_N + f;
        ulonglong2 g[4];
        float v[8], ss = 0.f;
        wait([&]() {
            bool ok = true;
#pragma unroll
            for (int i = 0; i < 4; ++i) g[i] = hct::vol2(xp + 2 * i), ok &= (unsigned)(g[i].x >> 32) == tag & (unsigned)(g[i].y >> 32) == tag;
            return ok;
        });
#pragma unroll
        for (int i = 0; i < 4; ++i) v[2 * i] = __uint_as_float((unsigned)g[i].x), v[2 * i + 1] = __uint_as_float((unsigned)g[i].y);
#pragma unroll
        for (int i = 0; i < 8; ++i) ss = __fmaf_rn(v[i], v[i], ss);
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, o));  // a head is half a warp
        const float rs = rsqrtf(ss / SD + eps);
        float back;
        xs[t][((lane & 1) << 5) + 16 * (u & 1) + (lane >> 1)] = q8l_xh(make_float4(v[0] * rs * f0.x, v[1] * rs * f0.y, v[2] * rs * f0.z, v[3] * rs * f0.w),
                                                                       make_float4(v[4] * rs * f1.x, v[5] * rs * f1.y, v[6] * rs * f1.z, v[7] * rs * f1.w), back);
        if (lane == 0) xi[t][u & 1] = back;
    }
    __syncthreads();
    go_stamp(3);
    constexpr int NB = NT > 4 ? (NT + 1) / 2 : NT;  // more than 4 tokens: in two groups, the sums of all do not fit in the registers
#pragma unroll 1
    for (int t0 = 0; t0 < NT; t0 += NB)
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            float acc[NB][8];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int k = 8 * g + r;
                if (k >= RC_R) {
#pragma unroll
                    for (int t = 0; t < NB; ++t) acc[t][r] = 0.f;
                    continue;
                }
                half2 f[8];
                q8l_h2(NT > 4 ? hct::mx_veil(q[k]) : q[k], f);
                const float d = __half2float(__ushort_as_half((unsigned short)(k & 1 ? dd[k / 2] >> 16 : dd[k / 2])));
#pragma unroll
                for (int t = 0; t < NB; ++t) {
                    const int e = NT <= 4 ? t : min(t0 + t, NT - 1);
                    acc[t][r] = __fmul_rn(q8l_dot_h(f, xs[e][lane], xs[e][32 + lane]), __fmul_rn(d, xi[e][lane >> 4]));
                }
            }
#pragma unroll
            for (int t = 0; t < NB; ++t) {
                rs_stage<4, 16>(acc[t], lane);
                float v = acc[t][0];
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                const int k = 8 * g + (lane >> 2), row = r0 + k;
                if (!(lane & 3) && k < rn && row < GO_N && t0 + t < NT) pw[((size_t)p * NT + t0 + t) * GO_N + row] = __float_as_uint(v) | (unsigned long long)tag << 32;
            }
        }
    go_stamp(4);
    if (b < GO_B - RC_M) return;
#pragma unroll 1
    for (int i = (b - RC_H) * 512 + tid; i < NT * GO_N; i += RC_M * 512) {
        unsigned long long w[4];
        wait([&]() {
            bool ok = true;
#pragma unroll
            for (int k = 0; k < 4; ++k) w[k] = hct::ld_vol(pw + (size_t)k * NT * GO_N + i), ok &= (unsigned)(w[k] >> 32) == tag;
            return ok;
        });
        const float v = ((__uint_as_float((unsigned)w[0]) + __uint_as_float((unsigned)w[1])) + __uint_as_float((unsigned)w[2])) + __uint_as_float((unsigned)w[3]);
        y[i] = v;
        mail_put(mail, i, v, mtag);
    }
    go_stamp(5);
}
