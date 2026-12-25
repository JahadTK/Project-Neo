// Project Neo: k_gemmS, the prompt GEMM for tiles of few tokens (an expert that gets 1-8 tokens of the chunk).
//
// Real routing is skewed: at 1024 tokens about a quarter of k_gemmN's 32-token tiles hold at most 8 tokens, and such a
// tile costs as much as a full one, because k_gemmN's lanes read different rows (one 4-byte word per 32-byte sector).
// Here the lanes of a warp walk along the rows instead: every sector is used completely, and the few activation rows
// of the tile sit whole in shared memory.
// - Block: 512 threads (16 warps), BR = 256 rows of one tile. A lane owns KL consecutive k (64 for K = 2048, 32 for
//   K = 512); a warp covers RW = 32 KL / K rows at a time. The next rows' weights are requested before the current
//   rows are multiplied.
// - Arithmetic: the fp16 partial sums are exactly those of k_gemmN (k pairs in the two halves, the same 32- or 16-k
//   flush periods, the same scaled activations), added into fp32 with the same expression. What differs is the order
//   of the fp32 additions: a lane adds its own flushes, then the lanes are added pairwise (fp32 regrouping only).
#pragma once

namespace neo {

template <int T> __host__ __device__ constexpr bool gs_type() {
    return T == T_I3L || T == T_I3L8 || T == T_IQ2_XXS || T == T_IQ2_XS || T == T_IQ2_S || T == T_IQ3_XXS || d2_type<T>();
}

// 16 values from k on of a half's row (half.cuh), as dql gives them for the base type
template <int B>
__device__ __forceinline__ void gs_load_half(const uint8_t* __restrict__ row, int k, GnRaw& r) {
    const int l = k >> 6, a = (k >> 3) & 7;
    const uint4 v = __ldg((const uint4*)(row + 16 * l));
    if constexpr (B == T_I3L8) {
        const int wd = a * 18 >> 5;
        r.a = wd == 0 ? v.x : wd == 1 ? v.y : wd == 2 ? v.z : v.w;
        r.b = wd == 0 ? v.y : wd == 1 ? v.z : wd == 2 ? v.w : (uint32_t)__ldg((const uint16_t*)(row + 96) + l);
        r.c = __ldg((const uint32_t*)(row + 64 + 8 * l) + (a < 4 ? 0 : 1));
        r.d = __ldg(row + 104 + l);
        r.e = __ldg((const uint16_t*)(row + 108));
    } else {
        r.a = v.x, r.b = v.y, r.c = v.z, r.d = v.w;
        if constexpr (B == T_2SL) r.e = __ldg((const uint32_t*)(row + 64) + l);
        if constexpr (B == T_3XXL) {
            const uint2 b = __ldg((const uint2*)(row + 64) + l);
            r.e = b.x, r.f = b.y;
        }
        if constexpr (B == T_2XSL) r.g = __ldg((const uint16_t*)(row + 64) + l);
        r.h = __ldg((const uint16_t*)(row + h_doff<B>()));
    }
}

template <int T0, int K, int KL>
__global__ void __launch_bounds__(512, 1) k_gemmS(const uint8_t* __restrict__ W, size_t rb, size_t eb, int M,
                                                 const __half* __restrict__ Xh, const float* __restrict__ sinv,
                                                 const int* __restrict__ xrow, float* __restrict__ Y, int ldy,
                                                 const int* __restrict__ yrow, const GTile* __restrict__ tiles,
                                                 const int* __restrict__ ntiles) {
    constexpr int T = h_base<T0>();
    constexpr int CM = 8, BR = 256, LR = K / KL, RW = 32 / LR, NU = KL / 16, NR = BR / 16 / RW;
    constexpr int FL = gn_flush<T>();
    static_assert(KL % 32 == 0 && LR * RW == 32 && (LR == 8 || LR == 16 || LR == 32), "lane split");
    if (blockIdx.y >= *ntiles) return;
    const GTile tl = tiles[blockIdx.y];
    const int m0 = blockIdx.x * BR;
    // activations, the 16-byte units of neighbouring lanes side by side (a lane's own 64 k would put all lanes of a load
    // on one bank: 128-byte stride)
    __shared__ __align__(16) __half X[CM][K];
    __shared__ __align__(16) uint32_t tabs[qtab_words<T>() > 0 ? qtab_words<T>() : 1];
    const QTab tb = qtab_load<T>(tabs);
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    for (int i = tid; i < CM * (K / 8); i += 512) {
        const int t = i / (K / 8), o = i % (K / 8);
        uint4 v = make_uint4(0, 0, 0, 0);
        if (t < tl.cnt) v = *(const uint4*)(Xh + (size_t)xrow[tl.start + t] * K + 8 * o);
        *(uint4*)&X[t][8 * ((o % (KL / 8)) * LR + o / (KL / 8))] = v;  // unit o % (KL / 8) of lane o / (KL / 8)
    }
    const int l = lane % LR, k0 = l * KL;
    float si[CM];
#pragma unroll
    for (int j = 0; j < CM; ++j)
        si[j] = j < tl.cnt ? sinv[(size_t)xrow[tl.start + j] * (K / 256) + k0 / 256] : 0.f;
    const int yr = (lane & 7) < tl.cnt ? yrow[tl.start + (lane & 7)] : 0;
    __syncthreads();
    const uint8_t* W0 = W + (size_t)tl.e * eb;
    const int r0 = m0 + w * NR * RW + lane / LR;  // rows r0 + RW i
    GnRaw nx[NU];
    auto load = [&](int i) {
        const int r = r0 + RW * i;
        const uint8_t* row = W0 + (size_t)(r < M ? r : 0) * rb;
#pragma unroll
        for (int u = 0; u < NU; ++u)
            if constexpr (h_type<T0>()) gs_load_half<T>(row, k0 + 16 * u, nx[u]);
            else dql<T>(row, k0 + 16 * u, nx[u]);
    };
    load(0);
    auto body = [&](auto cc) {
        constexpr int C = decltype(cc)::value;
        for (int i = 0; i < NR; ++i) {
            GnRaw cu[NU];
#pragma unroll
            for (int u = 0; u < NU; ++u) cu[u] = nx[u];
            if (i + 1 < NR) load(i + 1);
            const int r = r0 + RW * i;
            const uint8_t* row = W0 + (size_t)(r < M ? r : 0) * rb;
            half2 ah[C];
            float s[CM];
#pragma unroll
            for (int j = 0; j < CM; ++j) s[j] = 0.f;
#pragma unroll
            for (int u = 0; u < NU; ++u) {
                uint4 v[2];
                float d, m;
                dqd<T>(row, k0 + 16 * u, cu[u], v[0], v[1], d, m, tb, nullptr);
                const bool first = FL == 16 || u % 2 == 0, last = FL == 16 || u % 2 == 1;
#pragma unroll
                for (int j = 0; j < C; ++j) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint4 x = *(const uint4*)&X[j][8 * ((2 * u + h) * LR + l)];
#pragma unroll
                        for (int p = 0; p < 4; ++p)
                            ah[j] = (first && h == 0 && p == 0) ? __hmul2(gn_h2(v[h], p), gn_h2(x, p))
                                                                : __hfma2(gn_h2(v[h], p), gn_h2(x, p), ah[j]);
                    }
                    if (last) s[j] = fmaf(d * si[j], __low2float(ah[j]) + __high2float(ah[j]), s[j]);
                }
            }
            // sums over the LR lanes of a row: three exchange steps leave token (lane & 7) in each lane, then plain steps
#pragma unroll
            for (int b = 2; b >= 0; --b) {
                const int h = 1 << b;
                const bool up = (lane >> b) & 1;
#pragma unroll
                for (int j = 0; j < h; ++j) {
                    const float keep = up ? s[h + j] : s[j], send = up ? s[j] : s[h + j];
                    s[j] = keep + __shfl_xor_sync(0xffffffffu, send, h);
                }
            }
            float y = s[0];
            if (LR >= 16) y += __shfl_xor_sync(0xffffffffu, s[0], 8);
            if (LR == 32) y += __shfl_xor_sync(0xffffffffu, y, 16);
            if (l < tl.cnt && l < 8 && r < M) Y[(size_t)yr * ldy + r] = y;
        }
    };
    if (tl.cnt <= 1) body(std::integral_constant<int, 1>{});
    else if (tl.cnt == 2) body(std::integral_constant<int, 2>{});
    else if (tl.cnt <= 4) body(std::integral_constant<int, 4>{});
    else if (tl.cnt <= 6) body(std::integral_constant<int, 6>{});
    else body(std::integral_constant<int, 8>{});
}

// tiles of at most 8 tokens; the activations are the ones k_xprep left in xh / xsinv
template <int T>
void launchS(const DW& W, const __half* xh, const float* xsinv, const int* xrow, float* Y, int ldy, const int* yrow,
             const GTile* tiles, const int* ntiles, int max_tiles, cudaStream_t st) {
    if constexpr (gs_type<h_base<T>()>()) {
        const dim3 grid((unsigned)((W.M + 255) / 256), (unsigned)max_tiles);
#define GS_ARGS W.d, W.row_bytes, W.expert_bytes(), (int)W.M, xh, xsinv, xrow, Y, ldy, yrow, tiles, ntiles
        if constexpr (h_type<T>()) k_gemmS<T, 256, 32><<<grid, 512, 0, st>>>(GS_ARGS);
        else if (W.K == 2048) k_gemmS<T, 2048, 64><<<grid, 512, 0, st>>>(GS_ARGS);
        else k_gemmS<T, 512, 32><<<grid, 512, 0, st>>>(GS_ARGS);
#undef GS_ARGS
    }
}

}  // namespace neo
