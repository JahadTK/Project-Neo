// Project Neo: the vision encoder's register-tiled kernels, written once for any vector width.
//
// Included by vision_kernels.cpp (AVX2) and vision_kernels512.cpp (AVX-512), each inside its own namespace and after
// defining `struct V`, the vector type and its operations:
//   T, W (floats per vector), R x C (the register tile: R weight rows against C tokens), zero, load, loadn (the first n
//   lanes, the rest 0), storen, fma(a, b, c) = a * b + c, set1, hsum.
// Both builds do the same arithmetic in the same order for a given width, so AVX2 and AVX-512 differ only in how the
// partial sums of a dot product are grouped (8 lanes or 16): fp32 rounding, nothing else.

// One R x C tile of Y[t][m] = sum_k W[m][k] X[t][k]: R rows of W against C rows of X, R*C accumulators held in registers,
// so each loaded vector is used C (or R) times instead of once. W, X, Y point at the tile's first row, token and output.
template <int R, int C>
inline void tile(const float* W, const float* X, int K, float* Y, int ldy) {
    typename V::T acc[R][C];
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < C; ++c) acc[r][c] = V::zero();
    int k = 0;
    for (; k + V::W <= K; k += V::W) {
        typename V::T x[C];
        for (int c = 0; c < C; ++c) x[c] = V::load(X + (size_t)c * K + k);
        for (int r = 0; r < R; ++r) {
            const typename V::T w = V::load(W + (size_t)r * K + k);
            for (int c = 0; c < C; ++c) acc[r][c] = V::fma(w, x[c], acc[r][c]);
        }
    }
    if (k < K) {  // the last K % W values, masked
        const int n = K - k;
        typename V::T x[C];
        for (int c = 0; c < C; ++c) x[c] = V::loadn(X + (size_t)c * K + k, n);
        for (int r = 0; r < R; ++r) {
            const typename V::T w = V::loadn(W + (size_t)r * K + k, n);
            for (int c = 0; c < C; ++c) acc[r][c] = V::fma(w, x[c], acc[r][c]);
        }
    }
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < C; ++c) Y[(size_t)c * ldy + r] = V::hsum(acc[r][c]);
}

// a tile of r <= R rows and c <= C tokens (the edges)
template <int R, int C>
inline void tile_c(int c, const float* W, const float* X, int K, float* Y, int ldy) {
    if (c == C) tile<R, C>(W, X, K, Y, ldy);
    else if constexpr (C > 1) tile_c<R, C - 1>(c, W, X, K, Y, ldy);
}
template <int R>
inline void tile_rc(int r, int c, const float* W, const float* X, int K, float* Y, int ldy) {
    if (r == R) tile_c<R, V::C>(c, W, X, K, Y, ldy);
    else if constexpr (R > 1) tile_rc<R - 1>(r, c, W, X, K, Y, ldy);
}

// Y[t][m] = sum_k W[m][k] X[t][k], Y row stride ldy.
//
// Blocked over tokens so a block of X (about 512 KB) stays in L2 while every row of W streams past it once; within the
// block, R rows of W meet C tokens at a time in registers.
inline void gemm(const float* W, const float* X, float* Y, int M, int K, int T, int ldy) {
    static const int budget = getenv("SOLO_VIS_TB") ? atoi(getenv("SOLO_VIS_TB")) : 131072;  // floats of X per block (512 KB: measured best)
    const int TB = std::max(V::C, (budget / std::max(K, 1)) / V::C * V::C);
    for (int t0 = 0; t0 < T; t0 += TB) {
        const int tn = std::min(TB, T - t0);
        for (int m = 0; m < M; m += V::R) {
            const int r = std::min(V::R, M - m);
            for (int t = t0; t < t0 + tn; t += V::C)
                tile_rc<V::R>(r, std::min(V::C, t0 + tn - t), W + (size_t)m * K, X + (size_t)t * K, K, Y + (size_t)t * ldy + m, ldy);
        }
    }
}

// o[0..n) += sum_s p[s] * v[s][0..n) (v row stride ld), in order of s: the output stays in registers, four vectors at a
// time, while the rows of V stream past. The same fma sequence per element as one axpy per s.
inline void pv(float* o, const float* v, int ld, const float* p, int ns, int n) {
    int d = 0;
    for (; d + 4 * V::W <= n; d += 4 * V::W) {
        typename V::T a0 = V::load(o + d), a1 = V::load(o + d + V::W), a2 = V::load(o + d + 2 * V::W), a3 = V::load(o + d + 3 * V::W);
        for (int s = 0; s < ns; ++s) {
            const typename V::T b = V::set1(p[s]);
            const float* r = v + (size_t)s * ld + d;
            a0 = V::fma(b, V::load(r), a0);
            a1 = V::fma(b, V::load(r + V::W), a1);
            a2 = V::fma(b, V::load(r + 2 * V::W), a2);
            a3 = V::fma(b, V::load(r + 3 * V::W), a3);
        }
        V::storen(o + d, a0, V::W), V::storen(o + d + V::W, a1, V::W), V::storen(o + d + 2 * V::W, a2, V::W), V::storen(o + d + 3 * V::W, a3, V::W);
    }
    for (; d < n; d += V::W) {
        const int w = std::min(V::W, n - d);
        typename V::T a = V::loadn(o + d, w);
        for (int s = 0; s < ns; ++s) a = V::fma(V::set1(p[s]), V::loadn(v + (size_t)s * ld + d, w), a);
        V::storen(o + d, a, w);
    }
}

// Scores of AQ queries against one tile of keys, the tile transposed (kT[d][s], KB wide): each query's element is
// broadcast against KV vectors of keys, so a head width of 72 costs no horizontal sums at all (a dot-product tile would
// spend more on them than on the products).
inline void scores(const float* q, int nq, int HD, const float* kT, int sn, float (*sc)[64]) {
    constexpr int KB = 64, KV = V::KV, AQ = V::AQ;
    for (int sv = 0; sv < sn; sv += KV * V::W)
        for (int i = 0; i < nq; i += AQ) {
            typename V::T acc[AQ][KV];
            for (int a = 0; a < AQ; ++a)
                for (int j = 0; j < KV; ++j) acc[a][j] = V::zero();
            const float* qa[AQ];
            for (int a = 0; a < AQ; ++a) qa[a] = q + (size_t)std::min(i + a, nq - 1) * HD;  // the edge repeats its last query
            for (int d = 0; d < HD; ++d) {
                typename V::T kv[KV];
                for (int j = 0; j < KV; ++j) kv[j] = V::load(kT + (size_t)d * KB + sv + j * V::W);
                for (int a = 0; a < AQ; ++a) {
                    const typename V::T b = V::set1(qa[a][d]);
                    for (int j = 0; j < KV; ++j) acc[a][j] = V::fma(b, kv[j], acc[a][j]);
                }
            }
            for (int a = 0; a < AQ && i + a < nq; ++a)
                for (int j = 0; j < KV; ++j) V::storen(&sc[i + a][sv + j * V::W], acc[a][j], V::W);
        }
}

// One head's attention, tiled: a block of QT queries is held while K and V stream past in tiles of KB keys, with an online
// softmax. Scores of a tile come from scores() above; the weighted sum of V keeps each query's output in registers across
// the tile.
// nq queries (q, out) against all N keys and values (k, v)
inline void attention(const float* q, const float* k, const float* v, float* out, int N, int HD, int nq) {
    constexpr int QT = 6 * V::C, KB = 64;
    static_assert(KB % (V::KV * V::W) == 0, "a key tile is whole vectors");
    const float scale = 1.0f / sqrtf((float)HD);
    float sc[QT][KB];
    float mx[QT], sum[QT];
    std::vector<float> kT((size_t)HD * KB);
    for (int t0 = 0; t0 < nq; t0 += QT) {
        const int tn = std::min(QT, nq - t0);
        for (int i = 0; i < tn; ++i) {
            mx[i] = -INFINITY;
            sum[i] = 0;
            for (int d = 0; d < HD; ++d) out[(size_t)(t0 + i) * HD + d] = 0;
        }
        for (int s0 = 0; s0 < N; s0 += KB) {
            const int sn = std::min(KB, N - s0);
            for (int d = 0; d < HD; ++d)
                for (int s = 0; s < KB; ++s) kT[(size_t)d * KB + s] = s < sn ? k[(size_t)(s0 + s) * HD + d] : 0.0f;
            scores(q + (size_t)t0 * HD, tn, HD, kT.data(), sn, sc);
            for (int i = 0; i < tn; ++i) {
                float m2 = mx[i];
                for (int s = 0; s < sn; ++s) m2 = std::max(m2, sc[i][s] *= scale);
                const float corr = expf(mx[i] - m2);
                mx[i] = m2;
                sum[i] *= corr;
                float* o = out + (size_t)(t0 + i) * HD;
                if (corr != 1.0f)
                    for (int d = 0; d < HD; ++d) o[d] *= corr;
                for (int s = 0; s < sn; ++s) {
                    sc[i][s] = expf(sc[i][s] - m2);
                    sum[i] += sc[i][s];
                }
                pv(o, v + (size_t)s0 * HD, HD, sc[i], sn, HD);
            }
        }
        for (int i = 0; i < tn; ++i) {
            const float inv = sum[i] > 0 ? 1.0f / sum[i] : 0.0f;
            float* o = out + (size_t)(t0 + i) * HD;
            for (int d = 0; d < HD; ++d) o[d] *= inv;
        }
    }
}
