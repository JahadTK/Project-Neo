// Project Neo: attention of a short window at short contexts (every cell is read, up to about 2,050) with one K/V head a card and the int8 cache, included by ops.cu.
// k_qsa_attend_w has a block for every token and chunk of cells: a cell is read once a token, and a lane adds up 128 products one after the other. Here a block has a slice
// of the cells for all tokens; a warp has a cell at a time and multiplies it with the queries of all heads and tokens (8 dimensions a lane), then a warp has a head of a token.
// Output for k_att_out or k_qsa_combine (part: [token][head][chunk] m, l, 256 sums; rows of TL_ROW floats), the sums in another order. fp32 throughout
constexpr int TL_W = 24, TL_T = 3;  // warps: a cell each, then a head of a token each; most tokens. Everything is in the code once: what is written out twice has to be fetched twice
constexpr int TL_AT = 8, TL_ROW = HD + TL_AT;  // of a row of part: where its values begin, floats
#ifndef AT_STAMP  // tests/att_lab.cu
#define AT_STAMP(k)
#endif
struct TlRow {  // a lane's 8 values of a row of the cache, as they lie there: 34 bytes for 32 values
    uint32_t w[4], d;
};
__device__ __forceinline__ void tl_load(const block_q8_0* b, int lane, bool is, TlRow& o) {
    const uint8_t* const p = (const uint8_t*)(b + (lane >> 2));
    o.d = q8l_ld16(p, is);
#pragma unroll
    for (int i = 0; i < 4; ++i) o.w[i] = q8l_ld16(p + 2 + 8 * (lane & 3) + 2 * i, is);
}
__device__ __forceinline__ void tl_values(const TlRow& r, float (&v)[8]) {
    const float d = __half2float(__ushort_as_half((unsigned short)r.d));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t b = r.w[i] ^ 0x8080u;
        v[2 * i] = (__uint_as_float(__byte_perm(b, 0x4B000000u, 0x7440)) - 8388736.0f) * d;
        v[2 * i + 1] = (__uint_as_float(__byte_perm(b, 0x4B000000u, 0x7441)) - 8388736.0f) * d;
    }
}
// k_att_pre's queries, keys and values, for the launch that attends (PRE): every block makes all queries itself, a warp each, the last one the new cells' rows too. k_qsa_prep8's code, that is
// k_qsa_prep's values to the bit. A launch of its own took 14 to 18 us a layer
template <int NT>
__device__ __forceinline__ void tl_prep(const AttPre& a, const KVView& kv, bool cells, float (&q)[8]) {
    const int tid = threadIdx.x, lane = tid & 31, hl = a.n_rot / 16;
    // the norms' weights and the tokens' angles once a block: when every warp fetched them itself, 450 to 1,300 warps asked for the same few lines, which are served one by one (8 to 25 us)
    constexpr int NR = 2 + NT;  // rows of 256 values: queries' norm, keys' norm, a token's cosines and sines
    __shared__ __align__(16) float4 cm[NR][HD / 4];
    {
        const int r = tid / (HD / 4), i = tid % (HD / 4), t = r - 2;
        const bool is = r < NR && (r != 1 || cells);
        const float4 v = ldf4_if((const float4*)(r == 0 ? a.qn : r == 1 ? a.kn : a.rope + (size_t)(a.dpos[3 * a.max_T + (r < NR ? t : 0)] % ROPE_ROWS) * HD) + i, is);
        if (is) cm[r][i] = v;
    }
    const int jobs = (cells ? 10 : 8) * NT;
#pragma unroll 1
    for (int j = tid >> 5; j < max(jobs, TL_W); j += TL_W) {
        const bool is = j < jobs, is_q = j < 8 * NT, is_k = !is_q && !(j & 1);
        const int t = is_q ? j >> 3 : (j - 8 * NT) >> 1;
        const float4* const xp = (const float4*)((is_q ? a.qf + (size_t)t * 8 * 2 * HD + (j & 7) * 2 * HD : (is_k ? a.kin : a.vin) + (size_t)t * HD) + lane * 8);
        const float4 x0 = ldf4_if(xp, is), x1 = ldf4_if(xp + 1, is);
        if (j < TL_W) __syncthreads();
        if (!is) continue;
        const int ri = 2 * (lane < hl ? lane : lane - hl) & 31;  // (lanes behind the turned pairs: any)
        const float4 n0 = cm[is_q ? 0 : 1][2 * lane], n1 = cm[is_q ? 0 : 1][2 * lane + 1], c0 = cm[2 + t][ri], c1 = cm[2 + t][ri + 1], z0 = cm[2 + t][ri + 32], z1 = cm[2 + t][ri + 33];
        float x[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w}, s[8];
        const float nm[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
        if (is_q || is_k) {
            const float cv[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w}, zv[8] = {z0.x, z0.y, z0.z, z0.w, z1.x, z1.y, z1.z, z1.w};
#pragma unroll
            for (int e = 0; e < 8; ++e) s[e] = x[e] * x[e];
#pragma unroll
            for (int o = 2; o; o >>= 1)
#pragma unroll
                for (int e = 0; e < 8; ++e) s[e] += __shfl_xor_sync(0xffffffffu, s[e], o);
#pragma unroll
            for (int o = 4; o; o >>= 1)
#pragma unroll
                for (int e = 0; e < o; ++e) s[e] += s[e + o];
            float ss = s[0];
#pragma unroll
            for (int o = 16; o >= 4; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
            const float f = rsqrtf(ss / HD + a.eps);
            const int to = lane < hl ? lane + hl : lane < 2 * hl ? lane - hl : lane;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float v = (x[e] * f) * nm[e], b = __shfl_sync(0xffffffffu, v, to);
                x[e] = v;
                if (lane < 2 * hl) {
                    const float c = cv[e], z = zv[e], y0 = lane < hl ? v : b, y1 = lane < hl ? b : v;
                    x[e] = lane < hl ? fmaf(y0, c, -(y1 * z)) : fmaf(y0, z, y1 * c);
                }
            }
        }
#pragma unroll
        for (int h = 1; h < 8; h <<= 1)
#pragma unroll
            for (int e = 0; e < 8; ++e)
                if (!(e & h)) {
                    const float c = x[e], d = x[e + h];
                    x[e] = c + d, x[e + h] = c - d;
                }
#pragma unroll
        for (int h = 1; h < 32; h <<= 1) {
            if (h == 8 && !(is_q || is_k)) break;
            const bool up = lane & h;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float d = __shfl_xor_sync(0xffffffffu, x[e], h);
                x[e] = up ? d - x[e] : x[e] + d;
            }
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) x[e] *= is_q || is_k ? 0.0625f : 0.125f;
        if (is_q) {
#pragma unroll
            for (int e = 0; e < 8; ++e) q[e] = x[e];
            continue;
        }
        const int sp = a.dpos[3 * a.max_T + t], row = kv.ring > 0 ? sp % kv.ring : sp;
        float m = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) m = fmaxf(m, fabsf(x[e]));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
        const float dd = m / 127.0f, id = dd ? 1.0f / dd : 0.0f;
        block_q8_0* const blk = (block_q8_0*)(is_k ? kv.k : kv.v) + (size_t)row * (HD / 32) + lane / 4;
        uint16_t* const o = (uint16_t*)(blk->qs + 8 * (lane & 3));
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int u = (int)roundf(x[2 * e] * id), v = (int)roundf(x[2 * e + 1] * id);
            o[e] = (uint16_t)((u & 255) | (v & 255) << 8);
        }
        if (!(lane & 3)) blk->d = __float2half(dd);
    }
}
// UL: the cells are those of idx_pick's list (pre.list; a bit a token), four an entry
template <int NT, bool S, bool PRE = false, bool UL = false>
__global__ void __launch_bounds__(TL_W * 32, 1) k_att_tile(const float* __restrict__ q, KVView kv, float* __restrict__ part, const int* __restrict__ dpos, float scale, AttPre pre) {
    constexpr int NJ = 8 * NT;  // a head of a token
    static_assert(NJ <= TL_W, "a warp each");
    __shared__ __align__(16) float4 sh[TL_W][64];  // the queries, then the round's values: [j or cell][half][lane]
    __shared__ float sc[TL_W][32], M[32], L[32], corr[32];
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5, nb = gridDim.x, pos0 = *dpos, all = pos0 + NT;
    int p0 = (int)((long)blockIdx.x * all / nb), p1 = (int)((long)(blockIdx.x + 1) * all / nb);
    float qr[8] = {};
    AT_STAMP(0)
    if (UL) {  // places in the list, four an entry
        const long n = *pre.list;
        p0 = 4 * (int)((long)blockIdx.x * n / nb), p1 = 4 * (int)((long)(blockIdx.x + 1) * n / nb);
    }
    if (PRE) {  // the new cells: all in the last block (in a list they are the last ones)
        const bool last = blockIdx.x == nb - 1;
        if (!UL && last) p0 = min(p0, pos0);
        else if (!UL) p1 = min(p1, pos0);
        tl_prep<NT>(pre, kv, last, qr);
        AT_STAMP(1)
        __syncthreads();
        AT_STAMP(2)
    }
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
    if (wi == 0) M[lane] = -INFINITY, L[lane] = 0.f;
#pragma unroll 1
    for (int c0 = p0; c0 < p1; c0 += TL_W) {
        const int nc = min(TL_W, p1 - c0), at = c0 + wi;
        const unsigned ent = UL && wi < nc ? (unsigned)pre.list[4 + (at >> 2)] : 0u, bits = ent >> 27 >> pre.tok0;
        const int p = UL ? (int)(ent & 0x7ffffffu) * 4 + (at & 3) : at;
        const bool is = wi < nc && (!UL || p < all);
        TlRow k, v;
        const int code = S && is ? kvs_code(kv, p) : p;
        const float4* const qp = (const float4*)(q + (size_t)wi * HD + 8 * lane);
        float4 q0, q1;
        if constexpr (PRE) q0 = make_float4(qr[0], qr[1], qr[2], qr[3]), q1 = make_float4(qr[4], qr[5], qr[6], qr[7]);
        else q0 = ldf4_if(qp, wi < NJ), q1 = ldf4_if(qp + 1, wi < NJ);
        tl_load(S ? kvs_row(kv, code, 0, 0) : (const block_q8_0*)kv.k + (size_t)p * (HD / 32), lane, is, k);
        tl_load(S ? kvs_row(kv, code, 0, 1) : (const block_q8_0*)kv.v + (size_t)p * (HD / 32), lane, is, v);
        if (wi < NJ) sh[wi][lane] = q0, sh[wi][32 + lane] = q1;
        __syncthreads();
        AT_STAMP(3)
        // ---- scores, a token at a time: written out for all of them the compiler wants every query in a register at once
        if (is) {
            float x[8];
            tl_values(k, x);
#pragma unroll 1
            for (int t = 0; t < NT; ++t) {
                float w[8];
#pragma unroll
                for (int h = 0; h < 8; ++h) {
                    const float4 y = sh[8 * t + h][lane], z = sh[8 * t + h][32 + lane];
                    w[h] = fmaf(x[7], z.w, fmaf(x[6], z.z, fmaf(x[5], z.y, fmaf(x[4], z.x, fmaf(x[3], y.w, fmaf(x[2], y.z, fmaf(x[1], y.y, x[0] * y.x)))))));
                }
                rs_stage<4, 16>(w, lane);
                float a = w[0];
                a += __shfl_xor_sync(0xffffffffu, a, 2);
                a += __shfl_xor_sync(0xffffffffu, a, 1);
                if (!(lane & 3)) sc[wi][8 * t + (lane >> 2)] = p <= pos0 + t && (!UL || (bits >> t & 1)) ? a * scale : -INFINITY;
            }
        } else
            sc[wi][lane] = -INFINITY;
        __syncthreads();
        if (tid < NJ) {
            float mx = -INFINITY;
#pragma unroll
            for (int c = 0; c < TL_W; ++c) mx = fmaxf(mx, sc[c][lane]);
            const float m0 = M[lane];
            mx = fmaxf(mx, m0);
            M[lane] = mx;
            corr[lane] = m0 == -INFINITY ? 0.f : expf(m0 - mx);
        }
        __syncthreads();
        if (lane < NJ) {
            const float s = sc[wi][lane];
            sc[wi][lane] = s == -INFINITY ? 0.f : expf(s - M[lane]);
        }
        if (is) {
            float x[8];
            tl_values(v, x);
            sh[wi][lane] = make_float4(x[0], x[1], x[2], x[3]), sh[wi][32 + lane] = make_float4(x[4], x[5], x[6], x[7]);
        }
        __syncthreads();
        if (tid < NJ) {
            float l = L[lane] * corr[lane];
#pragma unroll
            for (int c = 0; c < TL_W; ++c) l += sc[c][lane];
            L[lane] = l;
        }
        AT_STAMP(4)
        // ---- values: warp j
        if (wi < NJ) {
            const float f = corr[wi];
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] *= f;
#pragma unroll 2
            for (int c = 0; c < nc; ++c) {
                const float pc = sc[c][wi];
                const float4 y = sh[c][lane], z = sh[c][32 + lane];
                acc[0] = fmaf(pc, y.x, acc[0]), acc[1] = fmaf(pc, y.y, acc[1]), acc[2] = fmaf(pc, y.z, acc[2]), acc[3] = fmaf(pc, y.w, acc[3]);
                acc[4] = fmaf(pc, z.x, acc[4]), acc[5] = fmaf(pc, z.y, acc[5]), acc[6] = fmaf(pc, z.z, acc[6]), acc[7] = fmaf(pc, z.w, acc[7]);
            }
        }
        __syncthreads();
    }
    AT_STAMP(5)
    if (wi >= NJ) return;
    // rows that start at a multiple of 32 bytes, 16 bytes a store: value by value at odd places this took 12 of the kernel's 29 us
    float* const o = part + ((size_t)wi * nb + blockIdx.x) * TL_ROW;
    if (lane == 0) o[0] = M[wi], o[1] = L[wi];
    *(float4*)(o + TL_AT + 8 * lane) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    *(float4*)(o + TL_AT + 8 * lane + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
}
