// Project Neo: all experts of a short window (1 to 4 tokens) in one launch, two cards (each has half of every expert's width), included by ops.cu after kqwin.cuh.
// It stands in for k_kq_gu4, k_kq_dn4 and k_sw_dn256 with the sending of the rows. One block an SM, 20 warps:
//   list   every block sorts out for itself which experts there are and which tokens chose each, those that most tokens chose first
//   gate, up   a warp takes a row of both matrices of one expert and multiplies it for all tokens that chose it: weights that several tokens need are read once
//   down   a block has 36 or 37 of the 2,048 rows, a warp two of them, eight experts at a time on four lanes each; the shared expert's row comes on top
// The hidden values pass from the one to the other through a buffer that is full of a pattern no result has (HOLE) until they are written, so that nobody waits
// for more than its own; two such buffers in turn, each launch fills one and clears the other. Products and staging are kqwin.cuh's
#ifndef XO_MASK
#define XO_MASK 1023  // tests: fewer different experts are read
#endif
constexpr int XO_NW = 20, XO_B = 56, XO_T = 8, XO_R = 40;
#ifndef XO_G
#define XO_G 9  // never. Measured again since the weights are read through the SM's cache (ld.global without .cg), 5 -> 9, exone_lab, us: 5 tokens 74.0 -> 67.5 and 87.7 -> 80.5, 8 tokens 104 -> 99 and 122 -> 114
#endif
constexpr uint32_t XO_HOLE = 0xffffffffu;
constexpr size_t XO_WORDS = (size_t)2 * XO_T * 8 * KQ_M;

// a lane's 64 weights ready to be multiplied: kw_slice's f, d and m
template <int T> struct XoRow {
    uint32_t f[2][16];
    float d[kq_ng<T>()], m[kq_ng<T>()];
};
template <int T> __device__ __forceinline__ void xo_decode(const KqRaw<T>& r, int g, XoRow<T>& o) {
    kw_scales<T>(r, g, o.d, o.m);
    kw_h2<T>(r, g, 0, o.f[0]), kw_h2<T>(r, g, 1, o.f[1]);
}
// times one column: kw_slice's sum for it. NS entries of 8 values; e: the lane's first one
template <int T, int NS>
__device__ __forceinline__ float xo_dot(const XoRow<T>& w, int e, const uint4 (&xs)[NS], const float* xi, const float (&sx)[NS / 2]) {
    float acc = 0.f;
    const float s = xi[e / 32];
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
        half2 t[2];
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const uint4 a = xs[(4 * hf + 2 * q) * (NS / 8) + e / 8], b = xs[(4 * hf + 2 * q + 1) * (NS / 8) + e / 8];
            const uint32_t x[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            t[q] = T != T_Q6_K && q ? __hfma2(*(const half2*)&w.f[hf][8 * q], *(const half2*)&x[0], t[0]) : __hmul2(*(const half2*)&w.f[hf][8 * q], *(const half2*)&x[0]);
#pragma unroll
            for (int k = 1; k < 8; ++k) t[q] = __hfma2(*(const half2*)&w.f[hf][8 * q + k], *(const half2*)&x[k], t[q]);
        }
        if constexpr (T == T_Q6_K) {
            const int o = (e >> 1) + 2 * hf;
            // which of the two products is fused is written down: the compiler chose otherwise for other numbers of tokens, and a token's result must not depend on that (EX)
            acc = __fadd_rn(acc, __fmaf_rn(__low2float(t[0]) + __high2float(t[0]), __fmul_rn(w.d[2 * hf], s), -__fmul_rn(w.m[2 * hf], sx[o])));
            acc = __fadd_rn(acc, __fmaf_rn(__low2float(t[1]) + __high2float(t[1]), __fmul_rn(w.d[2 * hf + 1], s), -__fmul_rn(w.m[2 * hf + 1], sx[o + 1])));
        } else
            acc = __fadd_rn(acc, __fmaf_rn(__low2float(t[1]) + __high2float(t[1]), __fmul_rn(w.d[hf], T == T_Q4_K && hf ? s * 0x1p-4f : s), -__fmul_rn(w.m[hf], sx[(e >> 2) + hf])));
    }
    return acc;
}
__device__ __forceinline__ uint4 xo_vol4(const float* p) {
    uint4 v;
    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ float4 xo_get(const float* p, uint4 v, unsigned tag, unsigned* err) {
    for (unsigned n = 0; v.x == XO_HOLE || v.y == XO_HOLE || v.z == XO_HOLE || v.w == XO_HOLE; ++n) {
        if (n > 1u << 24) {
            *err = tag;
            break;
        }
        v = xo_vol4(p);
    }
    return make_float4(__uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z), __uint_as_float(v.w));
}
// kw_stage from values that are here already
template <int T, int NS>
__device__ __forceinline__ void xo_stage(const float4& a, const float4& b, int lane, int h, uint4 (&xs)[NS], float* xi, float (&sx)[NS / 2]) {
    float mx = fmaxf(fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))), fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
#pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const int e = mx > 0.f && mx < INFINITY ? min(max(141 - (int)((__float_as_uint(mx) >> 23) & 255), -90), 90) : 0;
    const float sc = __uint_as_float((uint32_t)(127 + e) << 23);
    const half2 h0 = __floats2half2_rn(a.x * sc, a.z * sc), h1 = __floats2half2_rn(a.y * sc, a.w * sc), h2 = __floats2half2_rn(b.x * sc, b.z * sc),
                h3 = __floats2half2_rn(b.y * sc, b.w * sc);
    xs[kw_at<NS>(32 * h + lane)] = make_uint4(*(const uint32_t*)&h0, *(const uint32_t*)&h1, *(const uint32_t*)&h2, *(const uint32_t*)&h3);
    if (lane == 0) xi[h] = __uint_as_float((uint32_t)(127 + 24 - e) << 23);
    float s = ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));
    s += __shfl_xor_sync(0xffffffffu, s, 1);
    if (T != T_Q6_K) s += __shfl_xor_sync(0xffffffffu, s, 2);
    constexpr int G = T == T_Q6_K ? 2 : 4;
    if (lane % G == 0) sx[32 / G * h + lane / G] = s;
}
__device__ __forceinline__ float xo_sum(float v) {
#pragma unroll
    for (int k = 1; k < 32; k <<= 1) v += __shfl_xor_sync(0xffffffffu, v, k);
    return v;
}
#ifdef NEO_TIMING
__device__ unsigned long long xo_ts[56 * 8];
__device__ __forceinline__ void xo_stamp(int k) {
    if (threadIdx.x) return;
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    xo_ts[blockIdx.x * 8 + k] = t;
}
#else
__device__ __forceinline__ void xo_stamp(int) {}
#endif

// a load that only some lanes make, without a branch (the compiler waits for every load before one), and without the others asking for anything: many
// warps that ask for one address stand in line there (10 us for 700 of them)
__device__ __forceinline__ float4 xo_ldif(const float4* p, bool is) {
    float4 v;
    asm volatile("{ .reg .pred q; setp.ne.s32 q, %5, 0; mov.f32 %0, 0f00000000; mov.f32 %1, 0f00000000; mov.f32 %2, 0f00000000; mov.f32 %3, 0f00000000;\n"
                 "@q ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4]; }" : "=&f"(v.x), "=&f"(v.y), "=&f"(v.z), "=&f"(v.w) : "l"(p), "r"((int)is));
    return v;
}
__device__ __forceinline__ int xo_ldif(const int* p, bool is) {
    int v;
    asm volatile("{ .reg .pred q; setp.ne.s32 q, %2, 0; mov.b32 %0, 0; @q ld.global.cg.s32 %0, [%1]; }" : "=&r"(v) : "l"(p), "r"((int)is));
    return v;
}

// EX: a token's result does not depend on the others in the launch (mix.cuh): its experts in its own order, always the same tree of sums
template <int TG, int TD, int NT, bool EX>
__global__ void __launch_bounds__(XO_NW * 32, 1)
    k_ex_one(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu, const uint8_t* __restrict__ Wd, const float* __restrict__ x, const int* __restrict__ ids,
             const float* __restrict__ w, const uint8_t* __restrict__ Ws, size_t rbs, const float* __restrict__ hs, const float* __restrict__ sg, float* hid, float* old, int nold,
             float* __restrict__ y, unsigned long long* mail, unsigned tag, unsigned* err) {
    constexpr int NP = 8 * NT, M = 2048, NB = EX ? 8 : sw_np1<NT>();
    // more than 4 tokens: the hidden values take the place of the activations when the whole block is through with gate and up (WIDE); the lists in bytes. 47.4 KB at 8
    constexpr bool WIDE = NT > 4;
    __shared__ uint4 xs[NT][256], hx_[WIDE ? 1 : NP][32];
    __shared__ float xi[NT][8], sx[NT][128], hi[NP][1], hsx_[WIDE ? 1 : NP][16], val[NT][XO_R], vg[XO_NW][NT];
    __shared__ float4 hh[NT][64];
    __shared__ unsigned char uid[NP], ucnt[NP], upr[NP][NT], id[NP], cn[NP];
    __shared__ int nu;
    uint4(&hx)[NP][32] = *reinterpret_cast<uint4(*)[NP][32]>(WIDE ? &xs[0][0] : &hx_[0][0]);
    float(&hsx)[NP][16] = *reinterpret_cast<float(*)[NP][16]>(WIDE ? &sx[0][0] : &hsx_[0][0]);
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5, b = blockIdx.x;
    xo_stamp(0);
    // ---- the tokens' activations, 256 values a warp, and the choices: all asked for at once and without a branch, at which the compiler would wait for them
    constexpr int NQ = (8 * NT + XO_NW - 1) / XO_NW;
    float4 xa[NQ], xc[NQ];
    const int me = xo_ldif(ids + tid, tid < NP);
    const int wbits = xo_ldif((const int*)w + tid, tid < NP);
    __shared__ float wsh[NP];
    // up to 4 tokens the list begins with the first token's eight experts, so a warp knows its first row at once and asks for it before the list is made (3 to 6 us)
    constexpr bool AHEAD = NT < XO_G;
    int u = wi * XO_B + b;
    static_assert(XO_NW * XO_B <= 8 * KQ_M, "the first rows are the first token's experts'");
#pragma unroll
    for (int k = 0; k < NQ; ++k) {
        const int q = wi + k * XO_NW;
        const float4* p = (const float4*)(x + (size_t)(q >> 3) * 2048 + 256 * (q & 7) + 8 * lane);
        xa[k] = xo_ldif(p, q < 8 * NT), xc[k] = xo_ldif(p + 1, q < 8 * NT);
    }
    const float4 hv = xo_ldif((const float4*)(hs + (size_t)(tid >> 6) * 256) + (tid & 63), tid < NT * 64);
    const uint32_t bo = (lane >> 2) * sb_bytes<TG>();
    KqRaw<TG> rw;
    if (tid < NP) id[tid] = me;
    if (AHEAD) {
        __syncthreads();
        kq_load<TG>(Wg + ((uint32_t)((id[u >> 8] & XO_MASK) * KQ_M + (u & 255)) * kq_rb_gu<TG>() + bo), lane & 3, rw);
    }
    if (tid < NP) wsh[tid] = __int_as_float(wbits);
    if (tid < NT * 64) hh[tid >> 6][16 * (tid & 3) + ((tid & 63) >> 2)] = hv;
#pragma unroll
    for (int k = 0; k < NQ; ++k) {
        const int q = wi + k * XO_NW;
        if (q < 8 * NT) xo_stage<TG, 256>(xa[k], xc[k], lane, q & 7, xs[q >> 3], xi[q >> 3], sx[q >> 3]);
    }
    // ---- the list: experts by how many tokens chose them; up to 4 tokens as they come
    __syncthreads();
    int rank = 0, same = 0, first = tid;
    if (tid < NP) {
#pragma unroll (WIDE ? 8 : NP)
        for (int q = NP - 1; q >= 0; --q) {  // written out and without a branch: every load is asked for before the first is needed
            const int is = id[q] == me;
            same += is, rank += is & (q < tid), first = is ? q : first;
        }
        cn[tid] = rank ? 0 : same;
    }
    __syncthreads();
    if (tid < NP) {
        int at = 0, all = 0;
#pragma unroll (WIDE ? 8 : NP)
        for (int q = 0; q < NP; ++q) {
            const int c = cn[q];
            all += c > 0, at += AHEAD ? (c > 0) & (q < first) : (c > same) | ((c == same) & (q < first));
        }
        upr[at][rank] = tid;
        if (!rank) uid[at] = id[tid], ucnt[at] = same;
        if (!tid) nu = all;
    }
    __syncthreads();
    const int U = nu, N = U * KQ_M;
    auto fetch = [&](const uint8_t* W, int u) { kq_load<TG>(W + ((uint32_t)((uid[u >> 8] & XO_MASK) * KQ_M + (u & 255)) * kq_rb_gu<TG>() + bo), lane & 3, rw); };
    if (!AHEAD && u < N) fetch(Wg, u);
    xo_stamp(1);
    // ---- gate and up
    {
        while (u < N) {
            const int cnt = ucnt[u >> 8];
            XoRow<TG> r;
            xo_decode<TG>(rw, lane & 3, r);
            fetch(Wu, u);
#pragma unroll 1
            for (int c = 0; c < cnt; ++c) {
                const int t = upr[u >> 8][c] >> 3;
                const float v = xo_sum(xo_dot<TG, 256>(r, 8 * lane, xs[t], xi[t], sx[t]));
                if (lane == 0) vg[wi][c] = v;
            }
            xo_decode<TG>(rw, lane & 3, r);
            const int cur = u;
            u += XO_NW * XO_B;
            if (u < N) fetch(Wg, u);
#pragma unroll 1
            for (int c = 0; c < cnt; ++c) {
                const int pr = upr[cur >> 8][c], t = pr >> 3;
                const float v = xo_sum(xo_dot<TG, 256>(r, 8 * lane, xs[t], xi[t], sx[t]));
                if (lane == 0) hid[pr * KQ_M + (cur & 255)] = __fmul_rn(hct::silq_<true>(vg[wi][c]), v);
            }
        }
    }
    xo_stamp(2);
    // ---- down: the first weights, then the hidden values
    const int r0 = b * M / XO_B, nr = (b + 1) * M / XO_B - r0, sl = lane >> 2;
    // down: a token's eight experts at once, a row on four lanes each. Not by expert: to sort a shared one's results to the tokens takes more instructions
    // than decoding it again, and its second read comes from the L2 cache
    KqRaw<TD> rd;
    const uint8_t* const wd = Wd + (size_t)(uint32_t)(r0 + min(wi, nr - 1)) * kq_rb_dn<TD>();
    const uint32_t up20 = (uint32_t)(min(wi + XO_NW, nr - 1) - min(wi, nr - 1)) * kq_rb_dn<TD>();
    auto fetchd = [&](int rr, int t) { kq_load<TD>(wd + (size_t)(uint32_t)((id[t * 8 + sl] & XO_MASK) * M) * kq_rb_dn<TD>() + (rr ? up20 : 0u), lane & 3, rd); };
    // or, from XO_G tokens on, by different expert: a row that several tokens need is read and decoded once; what a slice gets for a token goes to that token's sum
    constexpr bool BYX = NT >= XO_G && !EX;
    const int ng = (U + 7) >> 3;
    auto fetchx = [&](int rr, int g) { kq_load<TD>(wd + (size_t)(uint32_t)((uid[min(g * 8 + sl, U - 1)] & XO_MASK) * M) * kq_rb_dn<TD>() + (rr ? up20 : 0u), lane & 3, rd); };
    if (BYX) fetchx(0, 0);
    else fetchd(0, 0);
    Q8Lw ws;  // the shared expert's rows, one for each half of the warp
    q8l_load256(Ws + (size_t)(r0 + min(wi + (lane >> 4) * XO_NW, nr - 1)) * rbs, lane, ws);
    {  // it needs nothing of the experts, so it goes into the wait for their hidden values
        float a[NB];
#pragma unroll
        for (int c = 0; c < NB; ++c) a[c] = 0.f;
        sw_dot<NT, NB>(ws, hh, lane & 15, 16, a);
        const float v = sw_sum<NB, 8>(a, lane);
        const int t = (lane & 15) / (16 / NB);
        if ((lane & 15) % (16 / NB) == 0 && t < NT) val[t][wi + (lane >> 4) * XO_NW] = __fmul_rn(v, hct::sigq_<true>(sg[t]));
    }
    if (WIDE) __syncthreads();  // nobody needs the activations any more
#pragma unroll 1
    for (int p = wi; p < NP; p += XO_NW) {
        const float* q = hid + p * KQ_M + 8 * lane;
        const uint4 a = xo_vol4(q), c = xo_vol4(q + 4);
        const float4 fa = xo_get(q, a, tag, err), fc = xo_get(q + 4, c, tag, err);
        xo_stage<TD, 32>(fa, fc, lane, 0, hx[p], hi[p], hsx[p]);
    }
    __syncthreads();
    xo_stamp(3);
    if (BYX) {
#pragma unroll 1
        for (int rr = 0; rr < 2; ++rr) {
            float acc[NB];
#pragma unroll
            for (int c = 0; c < NB; ++c) acc[c] = 0.f;
#pragma unroll 1
            for (int g = 0; g < ng; ++g) {
                const int e = g * 8 + sl, most = ucnt[g * 8], cnt = e < U ? ucnt[e] : 0;  // the first of a group has the most tokens
                XoRow<TD> r;
                xo_decode<TD>(rd, lane & 3, r);
                if (g + 1 < ng) fetchx(rr, g + 1);
                else if (!rr) fetchx(1, 0);
#pragma unroll 1
                for (int c = 0; c < most; ++c) {
                    const bool is = c < cnt;
                    const int pr = is ? upr[e][c] : 0, t = is ? pr >> 3 : -1;
                    float v = xo_dot<TD, 32>(r, 8 * (lane & 3), hx[pr], hi[pr], hsx[pr]) * wsh[pr];
                    v += __shfl_xor_sync(0xffffffffu, v, 1);
                    v += __shfl_xor_sync(0xffffffffu, v, 2);
                    if (lane & 3) v = 0.f;
#pragma unroll
                    for (int k = 0; k < NT; ++k) acc[k] += k == t ? v : 0.f;
                }
            }
            const float v = sw_sum<NB>(acc, lane);
            const int t = lane / (32 / NB);
            if (lane % (32 / NB) == 0 && t < NT) val[t][wi + rr * XO_NW] += v;
        }
    } else {
        KqRaw<TD> rd2;
        auto step = [&](int k, const KqRaw<TD>& now, KqRaw<TD>& next) {
            const int rr = k >= NT, t = rr ? k - NT : k, pr = t * 8 + sl;
            if (TD != T_Q6_K || k + 1 < 2 * NT) {  // always: under a condition the compiler puts it behind the products; the last one asks for its own row again. (Q6_K: that costs more than it brings)
                const int n = min(k + 1, 2 * NT - 1), r1 = n >= NT, t1 = r1 ? n - NT : n;
                kq_load<TD>(wd + (size_t)(uint32_t)((id[t1 * 8 + sl] & XO_MASK) * M) * kq_rb_dn<TD>() + (r1 ? up20 : 0u), lane & 3, next);
            }
            XoRow<TD> r;
            xo_decode<TD>(now, lane & 3, r);
            const float v = xo_sum(__fmul_rn(xo_dot<TD, 32>(r, 8 * (lane & 3), hx[pr], hi[pr], hsx[pr]), wsh[pr]));  // not fused with the sum's first addition
            if (lane == 0) val[t][wi + rr * XO_NW] = __fadd_rn(val[t][wi + rr * XO_NW], v);
        };
#pragma unroll 1
        for (int k = 0; k < 2 * NT; k += 2) step(k, rd, rd2), step(k + 1, rd2, rd);
    }
    __syncthreads();
    xo_stamp(4);
#pragma unroll 1
    for (int i = tid; i < NT * 96; i += XO_NW * 32) {  // a warp's values within one line of 128 bytes: over the bus a packet costs the same whether it is full or not, and stores that lie across two
        // lines made twice as many (one way between the cards, 1 to 4 tokens: 3.7 5.5 7.7 9.7 us, so 3.1 4.1 5.2 6.4; tests/ping_lab)
        const int t = i / 96, r = i % 96 - (r0 & 31);
        if (r < 0 || r >= nr) continue;
        const float v = val[t][r];
        y[(size_t)t * M + r0 + r] = v;
        if (mail) mail_put(mail, (size_t)t * M + r0 + r, v, tag);
    }
    for (int i = b * XO_NW * 32 + tid; i < nold; i += XO_B * XO_NW * 32) ((uint32_t*)old)[i] = XO_HOLE;
    xo_stamp(5);
}
