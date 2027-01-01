// Project Neo: the draft layer's output in two rounds, two linked cards; included by matvec.cu.
// A draft is checked by the model, so its output need not be the matrix's to the last digit: every row of this card's half against a copy of 1,024 of its 2,048 columns in 2 bits (256 bytes a row, a
// scale a row), then the best row of every warp from the matrix itself, 896 a card. The best of those is the draft, and their sum makes its probability. The loop over the copy is bound by its
// arithmetic, not by the memory: hence half the columns, one chain of fp16 products a row, no exponentials. On 848 real draft states half the columns found another word than the matrix 0.2 % of the time,
// the odds' logarithm 0.1 off (rms). 8.4 MB are read a card for 65,536 rows and not 55
// The columns: those with the most energy in the layer's activations, 0.77 of it. A property of the model: chosen on 3,196 states of 12 answers, they hold as much on those of 6 others
constexpr uint32_t D2_COLS[64] = {
    0x8eaa8c4du, 0xd9605bb3u, 0x149190cbu, 0xb8ce308fu, 0x6ca41db0u, 0x8e1c090bu, 0x57acad58u, 0xf148e061u, 0xaae94084u, 0x4a0a4b8du, 0x69dab4e1u, 0x7cf7b29au, 0x02f993ffu, 0x4c260b4au, 0xb5913336u, 0x5fbe96aeu,
    0x89f8f6dfu, 0x4eacfc3au, 0xc673069du, 0x5e0951e9u, 0x359c46a5u, 0xf607c227u, 0xeaec8918u, 0xd28e566eu, 0xa0960aeeu, 0x934378a4u, 0x4dde4c83u, 0x9e2ac91fu, 0x124fb003u, 0x4ae20e49u, 0x7c43b8d7u, 0x0dd3f3edu,
    0x274fc589u, 0x9c78214bu, 0xd8a2dd55u, 0x282dce72u, 0x61d2df32u, 0x33854375u, 0xc763a563u, 0xa3123666u, 0xafb15278u, 0xb35843b1u, 0x44a34447u, 0x5e9c00e7u, 0xa831cceeu, 0xa217eef3u, 0x1d1721a0u, 0x9cfc53f3u,
    0xfe2fd553u, 0xee98e4bcu, 0xcd36ee8au, 0x3d9c5685u, 0x7a3af42cu, 0x6a9f4e57u, 0x8b02b61fu, 0x45a376b6u, 0x6ed6b572u, 0xcb89931fu, 0x4a2c7b30u, 0x49bbd05bu, 0x11495e47u, 0x8ddd7956u, 0x01418fffu, 0xd02b1871u};
// the 512 of them with the most: 0.59
constexpr uint32_t D2_COLS_T[64] = {
    0x02a00c0cu, 0x09405891u, 0x0410804bu, 0x08ca200fu, 0x2ca41180u, 0x8e0c0001u, 0x56002448u, 0x0000c040u, 0xaa010000u, 0x4800400du, 0x69d88401u, 0x74911088u, 0x00880378u, 0x08000300u, 0x80100210u, 0x11020004u,
    0x0100a25du, 0x0024141au, 0x00330689u, 0x500000c0u, 0x01144624u, 0xa4008024u, 0x22c00018u, 0x928a0266u, 0x00140ac4u, 0x03003880u, 0x44de0001u, 0x1e2a8018u, 0x12413000u, 0x00420049u, 0x6c031851u, 0x00c031c0u,
    0x02444481u, 0x00380043u, 0x0882c014u, 0x2825cc02u, 0x21c05d30u, 0x01044050u, 0xc5200442u, 0xa2000664u, 0x2b805038u, 0xb1404390u, 0x44a14047u, 0x169800e4u, 0x0001c846u, 0xa214ccd2u, 0x150321a0u, 0x8ce44122u,
    0xa8269550u, 0x2690601cu, 0x4810e88au, 0x05101004u, 0x0818300cu, 0x2a9a4c04u, 0x0202341fu, 0x04011606u, 0x2ed0a000u, 0x8281901cu, 0x420c6920u, 0x08318042u, 0x11000c47u, 0x04115950u, 0x01000a74u, 0xc0031821u};
template <int N> struct D2Cols {
    short c[N];
    constexpr D2Cols() : c() {
        int n = 0;
        for (int i = 0; i < 2048; ++i)
            if ((N == 512 ? D2_COLS_T : D2_COLS)[i >> 5] >> (i & 31) & 1) c[n++] = (short)i;
    }
};
__constant__ D2Cols<1024> d2_cols;
__constant__ D2Cols<512> d2_cols_t;
#ifndef NEO_D2_AH
#define NEO_D2_AH 2
#endif
constexpr int D2_W = 16, D2_B = 56;
__device__ __forceinline__ float d2_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// w about s (q - 1.5), q in 0 .. 3. A lane has 32 of the chosen columns, 16 a word: columns p and p + 8 of a word (p < 8) are bits 2 p .. of its two halves. A load of 16 bytes brings two rows, which
// are far apart in the list: neighbours in it are rivals, and a warp looks at one row again
template <int T>
__global__ void k_draft2_pack(const uint8_t* __restrict__ W, size_t rb, int first, int nr, uint4* __restrict__ P, float2* __restrict__ sc) {  // rows first ..
    __shared__ float full[2048], acc[64];
    const int r = first + blockIdx.x, i = threadIdx.x, np = (nr + 1) >> 1;  // 64 threads, 16 columns each
    if (r >= nr) return;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        float v[8];
        dq8<T>(W + (size_t)r * rb, i >> 3, (i & 7) * 4 + g, v);
#pragma unroll
        for (int k = 0; k < 8; ++k) full[32 * i + 8 * g + k] = v[k];
    }
    __syncthreads();
    float v[16];
    for (int k = 0; k < 16; ++k) v[k] = full[d2_cols.c[16 * i + k]];
    auto total = [&](float x) {
        __syncthreads();
        acc[i] = x;
        __syncthreads();
        float s = 0.f;
        for (int k = 0; k < 64; ++k) s += acc[k];
        return s;
    };
    float q2 = 0.f, aw = 0.f;
    for (int k = 0; k < 16; ++k) q2 += v[k] * v[k];
    q2 = total(q2);
    const float sd = sqrtf(q2 / 1024);
    uint32_t o = 0;
    for (int k = 0; k < 16; ++k) {
        const int q = sd > 0.f ? min(3, max(0, (int)floorf(v[k] / sd) + 2)) : 0;
        aw += (q - 1.5f) * v[k], o |= (uint32_t)q << 2 * k;
    }
    aw = total(aw);
    const int up = r >= np;
    ((uint32_t*)(P + (size_t)(r - up * np) * 32 + (i >> 1)))[2 * up + (i & 1)] = o;
    if (i == 0) ((float*)(sc + (r - up * np)))[up] = sd > 0.f ? q2 / aw : 0.f;  // copy . row = row . row
}

// The words that are not in the draft set (the tail: three quarters of the vocabulary, 4 % of the words of the benchmark's answers, which no draft could guess before), coarser: 512 columns, 128 bytes a
// row, four rows a load, nq apart. A lane has 16 columns, a word a row. id: the rows' places in the whole matrix
template <int T>
__global__ void k_draft2_pack_t(const uint8_t* __restrict__ W, size_t rb, int first, const int* __restrict__ id, int n, uint4* __restrict__ P, float4* __restrict__ sc) {
    __shared__ float full[2048];
    const int r = first + blockIdx.x, tid = threadIdx.x, i = tid & 31, nq = (n + 3) >> 2;  // 64 threads
    if (r >= n) return;
    const uint8_t* const row = W + (size_t)id[r] * rb;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        float v[8];
        dq8<T>(row, tid >> 3, (tid & 7) * 4 + g, v);
#pragma unroll
        for (int k = 0; k < 8; ++k) full[32 * tid + 8 * g + k] = v[k];
    }
    __syncthreads();
    if (tid >= 32) return;
    float v[16], q2 = 0.f, aw = 0.f;
    for (int k = 0; k < 16; ++k) v[k] = full[d2_cols_t.c[16 * i + k]], q2 += v[k] * v[k];
    q2 = d2_sum(q2);
    const float sd = sqrtf(q2 / 512);
    uint32_t o = 0;
    for (int k = 0; k < 16; ++k) {
        const int q = sd > 0.f ? min(3, max(0, (int)floorf(v[k] / sd) + 2)) : 0;
        aw += (q - 1.5f) * v[k], o |= (uint32_t)q << 2 * k;
    }
    aw = d2_sum(aw);
    const int q = r % nq, k = r / nq;
    ((uint32_t*)(P + (size_t)q * 32 + i))[k] = o;
    if (i == 0) ((float*)(sc + q))[k] = sd > 0.f ? q2 / aw : 0.f;
}
struct DraftTail {
    const uint4* P = nullptr;  // null: none
    const float4* sc = nullptr;
    const int* id = nullptr;
    const uint8_t* W = nullptr;
    int n = 0, first = 0;  // this card's rows; the number of the first one, behind the draft set's
};

// A sampled answer's draft (dd): every warp's best rows with the noise of the place, as the check will draw. Two likely words in one warp's rows are rare (one in 1,792). A block sends six words: the
// three of a greedy draft, then its best draw's score, logit and row
__device__ __forceinline__ void d2_finish_drawn(const unsigned long long* words, int nb, int others, unsigned tag, float cut, int* tok, float* prob, float* sm, int* si, float* ss) {
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5, b = tid;  // a thread a block: 112 of 128
    float w0 = -INFINITY, w2 = 0.f, w3 = -INFINITY, w4 = -INFINITY;
    int id = 0x7fffffff, idn = 0x7fffffff;
    if (b < nb + others) {
        const unsigned long long* const p = words + (b < nb ? 6 * b : DO_MAX + 6 * (b - nb));
        unsigned long long w[6];
        for (unsigned n = 0;; ++n) {
            bool all = true;
#pragma unroll
            for (int i = 0; i < 6; ++i) {
                asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(w[i]) : "l"(p + i));
                all &= (unsigned)(w[i] >> 32) == tag;
            }
            if (all || n > 40000000u) break;
        }
        w0 = __uint_as_float((uint32_t)w[0]), id = (int)(uint32_t)w[1], w2 = __uint_as_float((uint32_t)w[2]);
        w3 = __uint_as_float((uint32_t)w[3]), w4 = __uint_as_float((uint32_t)w[4]), idn = (int)(uint32_t)w[5];
    }
    auto most = [&](float v) {  // of all 128
#pragma unroll
        for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (lane == 0) sm[wi] = v;
        __syncthreads();
        v = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
        __syncthreads();
        return v;
    };
    const float top = most(w0), a = d2_sum(w0 == -INFINITY ? 0.f : w2 * expf(w0 - top));
    if (w4 < top + cut) w3 = -INFINITY;  // the sampler's own cuts would leave it out
    const float score = most(w3);
    int best = score == -INFINITY ? (w0 == top ? id : 0x7fffffff) : (w3 == score ? idn : 0x7fffffff);
#pragma unroll
    for (int o = 16; o; o >>= 1) best = min(best, __shfl_xor_sync(0xffffffffu, best, o));
    // The confidence stays the best word's probability: how far the drawn word leads with the noise tells less about its chance (log loss .499 against .459, 5,256 drafts)
    if (lane == 0) ss[wi] = a, si[wi] = best;
    __syncthreads();
    if (tid == 0) {
        *prob = 1.f / (ss[0] + ss[1] + ss[2] + ss[3]);
        __threadfence_system();
        *tok = min(min(si[0], si[1]), min(si[2], si[3]));
    }
}

template <int T, bool DRAW>
__global__ void __launch_bounds__(D2_W * 32, 1) k_draft2(const uint4* __restrict__ P, const float2* __restrict__ sc, const uint8_t* __restrict__ W, size_t rb, int r0, int nr, const float* __restrict__ x,
                                                         unsigned long long* words, unsigned tag, int rank, int others, int* tok, float* prob, DraftTail tail, const int* near_id, DraftDraw dd) {
    __shared__ __align__(16) float4 xf[512];
    __shared__ float sm[D2_W], ss[D2_W], mx[D2_W];
    __shared__ int si[D2_W];
    float ds = -INFINITY, dl = -INFINITY;  // DRAW: the warp's best draw: its score, logit and row
    int di = 0x7fffffff;
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5, stride = D2_B * D2_W, np = (nr + 1) >> 1;  // np: pairs of rows, p and p + np
    {
        const float4 v = ((const float4*)x)[tid];
        xf[tid] = v;
        float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane == 0) mx[wi] = m;
    }
    int rr = blockIdx.x * D2_W + wi;
    constexpr int AH = NEO_D2_AH;  // pairs on their way
    // past the end a warp asks for a row of its own again: 896 warps that all ask for the last one stand in line for it (40 us)
    auto load = [&](int r, uint4& q, float2& s) {
        r = r < np ? r : r - AH * stride;
        r = r < np ? r : r - AH * stride;
        q = q8l_ld128((const uint8_t*)(P + (size_t)r * 32 + lane)), s = __ldg(sc + r);
    };
    uint4 q[AH];
    float2 s4[AH];
#pragma unroll
    for (int k = 0; k < AH; ++k) load(rr + k * stride, q[k], s4[k]);
    __syncthreads();
    float xm = 0.f;
#pragma unroll
    for (int k = 0; k < D2_W; ++k) xm = fmaxf(xm, mx[k]);
    // the activations times a power of two (the largest below 2^14) as fp16 pairs, four of a word's eight with a quarter, a sixteenth .. of it: the quants there are 4, 16 .. times as large
    const int e = xm > 0.f && xm < INFINITY ? min(max(140 - (int)((__float_as_uint(xm) >> 23) & 255), -90), 90) : 0;
    const float F = __uint_as_float((uint32_t)(127 + e) << 23), back = __uint_as_float((uint32_t)(127 + 24 - e) << 23);
    half2 xh[2][8];
    float xsum = 0.f;
#pragma unroll
    for (int w = 0; w < 2; ++w) {
        const short* const c = d2_cols.c + 32 * lane + 16 * w;
        constexpr float Q[4] = {1.f, .25f, .0625f, .015625f};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float a = ((const float*)xf)[c[k]], b = ((const float*)xf)[c[k + 8]];
            xsum += a + b, xh[w][k] = __floats2half2_rn(a * F * Q[k & 3], b * F * Q[k & 3]);
        }
    }
    xsum = 1.5f * d2_sum(xsum);
    auto rough = [&](uint32_t u0, uint32_t u1, float s) {
        half2 t = {};  // one chain through both words: a conversion to fp32 costs as much as four products
#pragma unroll
        for (int w = 0; w < 2; ++w)
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t u = w ? u1 : u0, f = (k < 4 ? u : u >> 8) & 0x00030003u << 2 * (k & 3);
                t = w | k ? __hfma2(*(const half2*)&f, xh[w][k], t) : __hmul2(*(const half2*)&f, xh[w][k]);
            }
        return s * (d2_sum(__low2float(t) + __high2float(t)) * back - xsum);
    };
    float m = -INFINITY, sum = 0.f;
    int best = -1;
    auto take = [&](float v, int r) {
        if (v > m) m = v, best = r;
    };
#pragma unroll 1
    for (; rr < np; rr += AH * stride)
#pragma unroll
        for (int k = 0; k < AH; ++k) {
            const int r = rr + k * stride;
            const float a = rough(q[k].x, q[k].y, s4[k].x), b = rough(q[k].z, q[k].w, s4[k].y);
            load(r + AH * stride, q[k], s4[k]);
            if (r < np) take(a, r);
            if (r + np < nr) take(b, r + np);
        }
    int bt = -1;  // the tail's best
    if (tail.P) {
        half2 xt[8];
        float ts = 0.f;
        const short* const c = d2_cols_t.c + 16 * lane;
        constexpr float Q[4] = {1.f, .25f, .0625f, .015625f};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float a = ((const float*)xf)[c[k]], b = ((const float*)xf)[c[k + 8]];
            ts += a + b, xt[k] = __floats2half2_rn(a * F * Q[k & 3], b * F * Q[k & 3]);
        }
        ts = 1.5f * d2_sum(ts);
        const int nq = (tail.n + 3) >> 2, part = lane >> 3;
        int at = blockIdx.x * D2_W + wi;
        auto ask = [&](int r, uint4& q, float4& s) {
            r = r < nq ? r : r - AH * stride;
            r = r < nq ? r : r - AH * stride;
            q = q8l_ld128((const uint8_t*)(tail.P + (size_t)r * 32 + lane)), s = __ldg(tail.sc + r);
        };
        float4 sq[AH];
#pragma unroll
        for (int k = 0; k < AH; ++k) ask(at + k * stride, q[k], sq[k]);
        float mt = -INFINITY;  // a lane's: of the rows of its quarter
#pragma unroll 1
        for (; at < nq; at += AH * stride)
#pragma unroll
            for (int k = 0; k < AH; ++k) {
                const int r = at + k * stride;
                const uint32_t u[4] = {q[k].x, q[k].y, q[k].z, q[k].w};
                float v[4];
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    half2 t = {};
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t f = (j < 4 ? u[w] : u[w] >> 8) & 0x00030003u << 2 * (j & 3);
                        t = j ? __hfma2(*(const half2*)&f, xt[j], t) : __hmul2(*(const half2*)&f, xt[j]);
                    }
                    v[w] = __low2float(t) + __high2float(t);
                }
                rs_stage<2, 16>(v, lane);  // lanes 8 w ..: row w's sum
                float c = v[0];
#pragma unroll
                for (int o = 4; o; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
                c = (part == 0 ? sq[k].x : part == 1 ? sq[k].y : part == 2 ? sq[k].z : sq[k].w) * (c * back - ts);
                ask(r + AH * stride, q[k], sq[k]);
                if (r < nq && r + part * nq < tail.n && c > mt) mt = c, bt = r + part * nq;
            }
#pragma unroll
        for (int o = 16; o >= 8; o >>= 1) {
            const float m2 = __shfl_xor_sync(0xffffffffu, mt, o);
            const int b2 = __shfl_xor_sync(0xffffffffu, bt, o);
            if (m2 > mt || (m2 == mt && b2 < bt)) mt = m2, bt = b2;
        }
    }
    {  // the warp's best rows from the matrix
        float xs[64];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float4 v = xf[16 * lane + i];
            xs[4 * i] = v.x, xs[4 * i + 1] = v.y, xs[4 * i + 2] = v.z, xs[4 * i + 3] = v.w;
        }
        I4Tab tb;
        if constexpr (T == T_I4L) tb = i4_tab();
        const uint8_t* const p0 = W + (size_t)max(best, 0) * rb;
        const uint8_t* const p1 = bt >= 0 ? tail.W + (size_t)tail.id[bt] * rb : p0;
#pragma unroll 1
        for (int k = 0; k < (tail.P ? 2 : 1); ++k) {
            LSRow<T> s;
            ls_load<T>(k ? p1 : p0, lane, s);
            const float v = d2_sum(ls_dot1<T>(s, xs, 0.f, 0.f, lane, tb, false));
            if (DRAW && (k ? bt : best) >= 0) {
                const float g = v * dd.it + (float)draft_noise(dd.key, k ? tail.id[bt] : near_id[best]);
                if (g > ds) ds = g, dl = v, di = k ? tail.first + bt : r0 + best;
            }
            if (!k) m = best >= 0 ? v : -INFINITY, sum = 1.f, best = best >= 0 ? r0 + best : 0x7fffffff;
            else if (bt >= 0) {
                const float d = v - m;
                sum = d > 0.f ? 1.f + (m == -INFINITY ? 0.f : expf(-d)) : 1.f + expf(d);
                if (d > 0.f) m = v, best = tail.first + bt;
            }
        }
    }
    if (lane == 0) sm[wi] = m, si[wi] = best, ss[wi] = sum;
    if (DRAW && lane == 0) mx[wi] = ds;
    __syncthreads();
    if constexpr (DRAW) {
        float t = mx[0];
#pragma unroll
        for (int k = 1; k < D2_W; ++k) t = fmaxf(t, mx[k]);
        int w = 0;
#pragma unroll
        for (int k = D2_W - 1; k >= 0; --k)
            if (mx[k] == t) w = k;
        if (wi == w && lane < 3) words[(size_t)rank * DO_MAX + 6 * blockIdx.x + 3 + lane] = (lane == 0 ? __float_as_uint(ds) : lane == 1 ? __float_as_uint(dl) : (uint32_t)di) | (unsigned long long)tag << 32;
    }
    if (tid >= 128) return;
    if (wi == 0) {  // the block's best, by a warp: a lane a warp's result (one thread with sixteen exponentials in a row took microseconds)
        const float v = lane < D2_W ? sm[lane] : -INFINITY;
        float t = v;
#pragma unroll
        for (int o = 16; o; o >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, o));
        int id = v == t ? si[lane & (D2_W - 1)] : 0x7fffffff;
#pragma unroll
        for (int o = 16; o; o >>= 1) id = min(id, __shfl_xor_sync(0xffffffffu, id, o));
        const float a = d2_sum(v == -INFINITY ? 0.f : ss[lane & (D2_W - 1)] * expf(v - t));
        const uint32_t w3 = lane == 0 ? __float_as_uint(t) : lane == 1 ? (uint32_t)id : __float_as_uint(a);
        if (lane < 3) words[(size_t)rank * DO_MAX + (DRAW ? 6 : 3) * blockIdx.x + lane] = w3 | (unsigned long long)tag << 32;
    }
    if (rank || blockIdx.x) return;
    __syncthreads();
    if constexpr (DRAW) d2_finish_drawn(words, gridDim.x, others, tag, dd.cut, tok, prob, sm, si, ss);
    else do_finish(words, gridDim.x, others, tag, tok, prob, sm, si, ss);
}
