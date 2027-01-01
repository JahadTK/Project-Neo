// Project Neo: the indexer of a short window (1 to 4 tokens) in one launch, included by idx.cu: which cells its tokens may read in a context of more than `top` blocks of four cells. It stands in for
// the two matrices, k_idx_pool, k_idx_ring, k_idx_q, k_idx_score and k_idx_select_r, whose choice it makes (ties: the lower block), but for blocks whose scores differ by less than a millionth of the
// best, which may stand in for each other. One block an SM, 56 of them:
//   1  the matrices (bf16; keys 128 rows, queries 512): a warp a row; the results go to all blocks as words
//   2  every block norms and turns the queries; the last one makes the key of the block of cells that the window ends, if it ends one
//   3  scores: a block has a 56th of the keys, a warp one at a time, for all tokens
//   4  the threshold: the largest score of all; how many scores lie in each of 1,024 steps below it, counted by all blocks in the card's memory; the same once more within the step that holds
//      the last one to be taken
//   5  one list for all tokens of the window: block | a bit a token << 27, ascending; with the cells behind the last whole block. list[0]: how many, list[4] ..: the blocks
// Counters are cleared by the next launch, which uses another set
constexpr int IP_B = 56, IP_W = 16, IP_ROWS = 640, IP_POOL = 8192, IP_SC = 4096;  // IP_SC: scores a block has room for, of all tokens
constexpr int IP_MAX = 4 * IP_ROWS, IP_FLAG = IP_MAX + 256, IP_EQ = IP_FLAG + 256, IP_UN = IP_EQ + 256, IP_WORDS = IP_UN + 64;  // places in words
constexpr int IP_HIST = 2 * 4 * 1024;                                                                                           // counters of a set: [step, step within][token][1024]

__device__ __forceinline__ unsigned long long ip_vol(const unsigned long long* p) {
    unsigned long long v;
    asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint4 ip_vol4(const unsigned* p) {
    uint4 v;
    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ unsigned ip_get(const unsigned long long* p, unsigned tag, unsigned* err, bool is = true) {
    if (!is) return 0;
    unsigned long long w = ip_vol(p);
    for (unsigned n = 0; (unsigned)(w >> 32) != tag; ++n) {
        if (n > 1u << 24) {
            *err = tag;
            break;
        }
        w = ip_vol(p);
    }
    return (unsigned)w;
}
__device__ __forceinline__ unsigned long long ip_word(unsigned v, unsigned tag) { return v | (unsigned long long)tag << 32; }
// how many before this thread, 512 threads; *tot: of all
__device__ __forceinline__ int ip_scan(int v, int* tot) {
    __shared__ int ws[IP_W];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) ws[w] = x;
    __syncthreads();
    int before = 0, all = 0;
#pragma unroll
    for (int k = 0; k < IP_W; ++k) all += ws[k], before += k < w ? ws[k] : 0;
    __syncthreads();
    *tot = all;
    return before + x - v;
}
// the step from the top in which entry number rem lies; rem becomes its number within it. One warp
__device__ __forceinline__ int ip_find(const unsigned* h, int& rem, int& in) {
    const int lane = threadIdx.x & 31, up = 31 - lane;  // lane 0 has the top
    int s = 0;
#pragma unroll
    for (int k = 0; k < 32; ++k) s += (int)h[32 * up + k];
    auto pick = [&](int v, int& at, int& left) {  // the first lane at which the running sum reaches rem
        int x = v;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, x, o);
            if (lane >= o) x += y;
        }
        const unsigned m = __ballot_sync(0xffffffffu, x >= rem);
        at = m ? __ffs(m) - 1 : 31;
        left = rem - __shfl_sync(0xffffffffu, x - v, at);
    };
    int seg, l;
    pick(s, seg, l);
    rem = l;
    const int base = 32 * (31 - seg), c = (int)h[base + up];
    int bin;
    pick(c, bin, l);
    rem = l;
    in = __shfl_sync(0xffffffffu, c, bin);
    return base + 31 - bin;
}

template <int NT, int BITS>
__global__ void __launch_bounds__(IP_W * 32, 1) k_idx_pick(PickPar a) {
    constexpr int CAP = IP_SC / NT, NP = NT == 3 ? 4 : NT;
    __shared__ __align__(16) float pool[IP_POOL];
    float4(&xs)[NT][512] = *reinterpret_cast<float4(*)[NT][512]>(pool);
    float(&sc)[NT][CAP] = *reinterpret_cast<float(*)[NT][CAP]>(pool);  // when the activations are done with; and the counters behind them (a block may have 48 KB)
    unsigned(&hs)[NT][1024] = *reinterpret_cast<unsigned(*)[NT][1024]>(pool + IP_SC);
    __shared__ __align__(16) float4 qn[NT][4][32], wn[32], an[NT][16];
    __shared__ float wm[NT][IP_W], gm[NT][2];
    __shared__ int d0[NT], d1[NT], rm[NT], tie[NT];
    const int b = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wi = tid >> 5, pos0 = a.dpos[3 * a.max_T];
    const unsigned tag = a.tag;
    // ---- 1
    {
        const int first = a.Wk ? 0 : 128, tot = IP_ROWS - first, r0 = first + b * tot / IP_B, nr = first + (b + 1) * tot / IP_B - r0, row = r0 + min(wi, nr - 1);
        const uint16_t* const wp = row < 128 ? a.Wk + (size_t)row * 2048 : a.Wq + (size_t)(row - 128) * 2048;
        uint2 g[16];
        float4 x[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) x[t] = __ldcg((const float4*)a.x + t * 512 + tid);
#pragma unroll
        for (int i = 0; i < 16; ++i) g[i] = __ldcg((const uint2*)(wp + 128 * i + 4 * lane));
        // the norm's weights and the tokens' angles (cosines of 32 pairs, sines), once a block
        const int k = tid - 32;
        const bool wk = tid < 32, ak = k >= 0 && k < NT * 16;
        const float* const ap = wk ? a.wq + 4 * lane : a.rope + (size_t)(a.dpos[3 * a.max_T + (ak ? k >> 4 : 0)] % ROPE_ROWS) * 256 + ((k & 15) < 8 ? 4 * (k & 7) : 128 + 4 * (k & 7));
        const float4 av = wk || ak ? __ldcg((const float4*)ap) : make_float4(0.f, 0.f, 0.f, 0.f);
        if (wk) wn[lane] = av;
        if (ak) an[k >> 4][k & 15] = av;
#pragma unroll
        for (int t = 0; t < NT; ++t) xs[t][tid] = x[t];
        __syncthreads();
#pragma unroll 1
        for (int t = 0; t < NT; ++t) {
            float s = 0.f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float4 y = xs[t][32 * i + lane];
                s = fmaf(__uint_as_float(g[i].x << 16), y.x, s), s = fmaf(__uint_as_float(g[i].x & 0xffff0000u), y.y, s);
                s = fmaf(__uint_as_float(g[i].y << 16), y.z, s), s = fmaf(__uint_as_float(g[i].y & 0xffff0000u), y.w, s);
            }
            s = wsum(s);
            if (lane == 0 && wi < nr) {
                a.words[t * IP_ROWS + row] = ip_word(__float_as_uint(s), tag);
                if (row < 128) a.ring[((pos0 + t) % IDX_RING) * ID + row] = s;
            }
        }
    }
    // ---- 2
#pragma unroll 1
    for (int i = tid; i < NT * 512; i += 512) ((float*)qn)[i] = __uint_as_float(ip_get(a.words + (i >> 9) * IP_ROWS + 128 + (i & 511), tag, a.err));
    __syncthreads();
    if (wi < 2 * NT) {  // half a warp a head
        const int t = wi >> 1, h = 2 * (wi & 1) + (lane >> 4), l = lane & 15, hl = a.n_rot / 16, to = l < hl ? lane + hl : l < 2 * hl ? lane - hl : lane, ri = 2 * (l < hl ? l : l - hl) & 7;
        const float4 q0 = qn[t][h][2 * l], q1 = qn[t][h][2 * l + 1], w0 = wn[2 * l], w1 = wn[2 * l + 1], c0 = an[t][ri], c1 = an[t][ri + 1], z0 = an[t][8 + ri], z1 = an[t][8 + ri + 1];
        float v[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
        const float w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w}, c[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w}, z[8] = {z0.x, z0.y, z0.z, z0.w, z1.x, z1.y, z1.z, z1.w};
        float ss = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) ss += v[e] * v[e];
#pragma unroll
        for (int o = 8; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float f = rsqrtf(ss / ID + a.eps);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float x = (v[e] * f) * w[e], y = __shfl_sync(0xffffffffu, x, to);
            v[e] = l < hl ? x * c[e] - y * z[e] : l < 2 * hl ? y * z[e] + x * c[e] : x;
        }
        qn[t][h][2 * l] = make_float4(v[0], v[1], v[2], v[3]), qn[t][h][2 * l + 1] = make_float4(v[4], v[5], v[6], v[7]);
    }
    const int kb = (pos0 + NT) / 4 - 1;
    if (a.Wk && b == IP_B - 1 && kb >= 0 && 4 * kb + 3 >= pos0) {
        const int f = 4 * kb, d = tid & (ID - 1);
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int p = f + i;
            v[i] = p >= pos0 ? __uint_as_float(ip_get(a.words + (p - pos0) * IP_ROWS + d, tag, a.err)) : a.ring[(p % IDX_RING) * ID + d];
        }
        const float mean = (((v[0] + v[1]) + v[2]) + v[3]) * 0.25f;
        const Pos4 p4{a.dpos_all[f], a.dpos_all[a.max_ctx + f], a.dpos_all[2 * a.max_ctx + f], f};
        pk_store<BITS>(a.pk, kb, a.kst, d, norm_rope4(mean, a.wk, d, p4, a.sect, a.eps, a.base, a.n_rot));
    }
    __syncthreads();
    // ---- 3
    const int nb = (pos0 + NT - 1) / 4 + 1, n0 = (int)((long)b * nb / IP_B), n = (int)((long)(b + 1) * nb / IP_B) - n0;
    const float wgt = 1.0f / sqrtf((float)ID);
    auto key = [&](int i) {
        const int k = n0 + min(i, n - 1);
        return pk_load4<BITS>(pk_at<BITS>(a.pk, k, a.kst), lane * 4, pk_scale<BITS>(a.pk, k, a.kst));
    };
    {
        float4 k0 = key(wi), k1 = key(wi + IP_W);
#pragma unroll 1
        for (int i = wi; i < n; i += IP_W) {
            float v[4 * NP];
#pragma unroll
            for (int j = 0; j < 4 * NP; ++j) {
                const float4 q = qn[j < 4 * NT ? j >> 2 : 0][j & 3][lane];
                v[j] = j < 4 * NT ? q.x * k0.x + q.y * k0.y + q.z * k0.z + q.w * k0.w : 0.f;
            }
            k0 = k1, k1 = key(i + 2 * IP_W);
            rs_stage<2 * NP, 16>(v, lane);
            constexpr int PER = 8 / NP;  // lanes with the same head
#pragma unroll
            for (int o = PER / 2; o; o >>= 1) v[0] += __shfl_xor_sync(0xffffffffu, v[0], o);
            float s = fmaxf(v[0], 0.f) * wgt;
            s += __shfl_xor_sync(0xffffffffu, s, PER), s += __shfl_xor_sync(0xffffffffu, s, 2 * PER);
            const int t = lane / (4 * PER);
            if (lane % (4 * PER) == 0 && t < NT) sc[t][i] = n0 + i < (pos0 + t + 1) / 4 ? s : -1.f;
        }
    }
    __syncthreads();
    // ---- 4
    auto passed = [&](int k) {  // all blocks have come here, and what they have counted is there
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            a.words[IP_FLAG + 64 * k + b] = ip_word(1, tag);
        }
        ip_get(a.words + IP_FLAG + 64 * k + tid, tag, a.err, tid < IP_B);
        __syncthreads();
    };
#pragma unroll 1
    for (int t = 0; t < NT; ++t) {
        float m = -1.f;
#pragma unroll 1
        for (int i = tid; i < n; i += 512) m = fmaxf(m, sc[t][i]);
#pragma unroll
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane == 0) wm[t][wi] = m;
    }
    __syncthreads();
    if (tid < NT) {
        float m = -1.f;
#pragma unroll
        for (int k = 0; k < IP_W; ++k) m = fmaxf(m, wm[tid][k]);
        a.words[IP_MAX + 64 * tid + b] = ip_word(__float_as_uint(m), tag);
    }
    if (tid < NT * 64) {
        float m = (tid & 63) < IP_B ? __uint_as_float(ip_get(a.words + IP_MAX + tid, tag, a.err)) : -1.f;
#pragma unroll
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane == 0) gm[wi >> 1][wi & 1] = m;
    }
    __syncthreads();
    auto scale = [&](int t) {
        const float m = fmaxf(gm[t][0], gm[t][1]);
        return m > 0.f ? fminf(1023.f / m, 1e38f) : 0.f;
    };
    auto step = [](float x) { return min((int)x, 1023); };
    auto within = [](float x, int d) { return max(0, min((int)((x - (float)d) * 1024.f), 1023)); };
#pragma unroll 1
    for (int lv = 0; lv < 2; ++lv) {
#pragma unroll 1
        for (int t = 0; t < NT; ++t) {
            const float f = scale(t);
            const int d = lv ? d0[t] : 0;
#pragma unroll 1
            for (int i = tid; i < n; i += 512) {
                const float v = sc[t][i], x = v * f;
                if (v < 0.f || (lv && step(x) != d)) continue;
                atomicAdd(a.hist + (4 * lv + t) * 1024 + (lv ? within(x, d) : step(x)), 1u);
            }
        }
        passed(lv);
#pragma unroll 1
        for (int i = tid; i < NT * 256; i += 512) *((uint4*)hs[i >> 8] + (i & 255)) = ip_vol4(a.hist + (4 * lv + (i >> 8)) * 1024 + 4 * (i & 255));
        __syncthreads();
        if (wi < NT) {
            int rem = lv ? rm[wi] : min(a.top, (pos0 + wi + 1) / 4), in = 0;
            const int d = ip_find(hs[wi], rem, in);
            if (lane == 0) (lv ? d1 : d0)[wi] = d, tie[wi] = in != rem;
            __syncwarp();
            if (lane == 0) rm[wi] = rem;
        }
        __syncthreads();
    }
    // ---- 5
    // equal ones (to a millionth of the best), when not all of them are taken: the lower blocks, so every block says how many it has
    const int pieces = (n + 511) >> 9;
    bool ties = false;
#pragma unroll
    for (int t = 0; t < NT; ++t) ties |= tie[t] != 0;
    __shared__ int eqs[NT];
    if (ties) {
#pragma unroll 1
        for (int t = 0; t < NT; ++t) {
            const float f = scale(t);
            int c = 0;
#pragma unroll 1
            for (int i = tid; i < n; i += 512) {
                const float v = sc[t][i], x = v * f;
                c += v >= 0.f && step(x) == d0[t] && within(x, d0[t]) == d1[t];
            }
            int tot;
            ip_scan(c, &tot);
            if (tid == 0) a.words[IP_EQ + 64 * t + b] = ip_word(tot, tag);
        }
#pragma unroll 1
        for (int t = 0; t < NT; ++t) {
            const int c = (int)ip_get(a.words + IP_EQ + 64 * t + tid, tag, a.err, tid < b);
            int tot;
            ip_scan(tid < b ? c : 0, &tot);
            if (tid == 0) eqs[t] = tot;  // equal ones in the blocks before this one
        }
        __syncthreads();
    }
    auto takes = [&](int i, int before[NT]) {  // the bits of entry i; before: equal ones in earlier pieces
        unsigned m = 0;
#pragma unroll 1
        for (int t = 0; t < NT; ++t) {
            const bool is = i < n;
            const float v = is ? sc[t][i] : -1.f, x = v * scale(t);
            const int s = step(x), w = within(x, d0[t]);
            bool y = v >= 0.f && (s > d0[t] || (s == d0[t] && w > d1[t]));
            const bool eq = v >= 0.f && s == d0[t] && w == d1[t];
            if (ties) {
                int tot;
                const int k = ip_scan(eq, &tot);
                y |= eq && eqs[t] + before[t] + k < rm[t];
                before[t] += tot;
            } else y |= eq;
            const int blk = n0 + i, nv = (pos0 + t + 1) / 4;
            y |= is && blk >= nv && 4 * blk <= pos0 + t;  // the cells behind the token's last whole block
            m |= (unsigned)y << t;
        }
        return m;
    };
    int be[NT], count = 0;
#pragma unroll
    for (int t = 0; t < NT; ++t) be[t] = 0;
    __shared__ unsigned char um[CAP];
#pragma unroll 1
    for (int p = 0; p < pieces; ++p) {
        const int i = tid + 512 * p;
        const unsigned m = takes(i, be);
        if (i < n) um[i] = (unsigned char)m;
        int tot;
        ip_scan(m != 0, &tot);
        count += tot;
    }
    if (tid == 0) a.words[IP_UN + b] = ip_word(count, tag);
    int all, off;
    {
        const int c = (int)ip_get(a.words + IP_UN + tid, tag, a.err, tid < IP_B);
        ip_scan(tid < IP_B ? c : 0, &all);
        ip_scan(tid < b ? c : 0, &off);
    }
    if (b == 0 && tid == 0) a.list[0] = all;
#pragma unroll 1
    for (int p = 0; p < pieces; ++p) {
        const int i = tid + 512 * p;
        const unsigned m = i < n ? um[i] : 0u;
        int tot;
        const int k = ip_scan(m != 0, &tot);
        if (m) a.list[4 + off + k] = (int)((unsigned)(n0 + i) | m << 27);
        off += tot;
    }
#pragma unroll 1
    for (int i = b * 512 + tid; i < IP_HIST / 4; i += IP_B * 512) ((uint4*)a.clear)[i] = make_uint4(0u, 0u, 0u, 0u);
}
