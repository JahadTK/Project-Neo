// Project Neo: matrix-vector products for every weight type (decode path).
// One warp per output row; lane j dequantizes values 8j..8j+7 of each 256-value super-block (dequant.cuh) and
// multiplies them with fp32 activations, accumulating in fp32. llama.cpp's P100 path quantizes the activations to
// q8_1 first; this keeps them in fp32, which is at least as precise.
#include "mailput.cuh"
#include "matvec.h"
#include <type_traits>
#include "gemm.h"
#include "mem.h"
#include "scratch.h"
#include "dequant.cuh"
#include "dot.cuh"
#include "util.h"
#include "q8l.cuh"
#include "noise.cuh"

#include <cstring>
#include <vector>

namespace neo {

namespace {

constexpr int WPB = 4;  // warps per block

// Split-K finish inside the matvec (NEO_SK_FUSE, default off). After a warp's last unit, lane 0 (which stored all of
// the warp's partial sums) fences once; then the lanes take the warp's units and count arrivals per row group in
// parallel. The last of the P parts of a group to arrive sums its P partials in part order, exactly as k_reduce does
// (same operations, same order: bit-identical), and resets the counter for the next launch. cnt == nullptr keeps the
// partial sums for k_reduce or the caller. The warp's units: u0, u0 + us, ... < nunits; gof(u) = its row group.
template <class GF>
__device__ __forceinline__ void sk_tail(int* cnt, const float* part, int P, int nc, int nr, int R, float* y, int ldy,
                                        int r0, int mode, long u0, long us, long nunits, GF gof) {
    __syncwarp();
    if ((threadIdx.x & 31) == 0) __threadfence();
    __syncwarp();
    for (long u = u0 + (long)(threadIdx.x & 31) * us; u < nunits; u += 32 * us) {
        const int g = gof(u);
        if (atomicAdd(cnt + g, 1) == P - 1) {
            cnt[g] = 0;
            __threadfence();
            const int rb = g * R, nrow = min(R, nr - rb);
            for (int l = 0; l < nrow * nc; ++l) {
                const int i = l / nc, c = l % nc, r = rb + i;
                float sum = 0.f;
                for (int p = 0; p < P; ++p) sum += __ldcg(part + ((size_t)p * nc + c) * nr + r);
                float* dst = y + (size_t)c * ldy + r0 + r;
                *dst = mode ? *dst + sum : sum;
            }
        }
    }
}

template <int NC>
__device__ __forceinline__ void load_x8(const float* __restrict__ x, int K, int c, int off, float* xv) {
    const float4* p = (const float4*)(x + (size_t)c * K + off);
    float4 a = __ldg(p), b = __ldg(p + 1);
    xv[0] = a.x; xv[1] = a.y; xv[2] = a.z; xv[3] = a.w; xv[4] = b.x; xv[5] = b.y; xv[6] = b.z; xv[7] = b.w;
}

template <int T, int NC>
__global__ void __launch_bounds__(WPB * 32) k_matvec(const uint8_t* __restrict__ W, size_t rb, int K, int r0, int nr,
                                                     const float* __restrict__ x, float* __restrict__ y, int ldy,
                                                     int mode) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * WPB + (threadIdx.x >> 5);
    if (r >= nr) return;
    const uint8_t* row = W + (size_t)(r0 + r) * rb;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.f;
    const int nsb = K / 256;
    for (int sb = 0; sb < nsb; ++sb) {
        float v[8];
        dq8<T>(row, sb, lane, v);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float xv[8];
            load_x8<NC>(x, K, c, sb * 256 + lane * 8, xv);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[c] = fmaf(v[i], xv[i], acc[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float s = acc[c];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        acc[c] = s;
    }
    if (lane == 0) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float* dst = y + (size_t)c * ldy + r0 + r;
            *dst = mode ? *dst + acc[c] : acc[c];
        }
    }
}

// Pipelined staged form. A warp works through jobs: job = (group of R rows, K part, chunk of up to SMR bytes per
// row). It holds the next job's raw bytes in registers (coalesced 4-byte loads) while it decodes the current job
// from shared memory, so loads stay in flight during the arithmetic. Each activation load serves the R rows. Rows
// are 4-byte aligned (checked on the host). With P > 1 parts, part p writes partial sums to
// part + (p*ncol + c)*nr (summed in order by k_reduce).
constexpr int SWPB = 4, SMR = 1152;

template <int T, int R>
struct MvGeo {
    static constexpr int SBB = sb_bytes<T>();
    static constexpr int S = SMR / SBB > 0 ? SMR / SBB : 1;  // super-blocks per chunk
    // words per staged row: the chunk plus up to 15 bytes of alignment (16-byte loads), a multiple of 4 words
    static constexpr int ROWW = ((S * SBB + 3) / 4 + 4 + 3) & ~3;
    static constexpr int KP4 = (ROWW / 4 + 31) / 32;  // 16-byte register slots per lane per row
};

// HX = 1 (half2 test path): x is fp16 activations from k_x_to_h; xaux holds the per-(column, super-block) inverse
// scales [NC][nsb], then the fp32 sums of each 8 activations [NC][K/8] (for the Q4_K/Q5_K mins).
template <int T, int NC, int R, int HX = 0>
#ifndef NEO_MV_MINB
#define NEO_MV_MINB 1
#endif
__global__ void __launch_bounds__(SWPB * 32, NEO_MV_MINB) k_matvec_p(const uint8_t* __restrict__ W, size_t rb, int K, int r0, int nr,
                                                        const float* __restrict__ x, float* __restrict__ y, int ldy,
                                                        int mode, float* __restrict__ part, int P,
                                                        const int* __restrict__ ids, int Me, int xdiv, int xsm,
                                                        const float* __restrict__ xaux = nullptr, int* cnt = nullptr) {
    using G = MvGeo<T, R>;
    constexpr int SBB = G::SBB, S = G::S, ROWW = G::ROWW, KP4 = G::KP4;
    __shared__ __align__(16) uint32_t sm[SWPB][R][ROWW];
    __shared__ __align__(16) uint32_t tabs[qtab_words<T>() > 0 ? qtab_words<T>() : 1];
    const QTab tb = qtab_load<T>(tabs);
    // activations in shared memory (xsm): one load per block instead of one L2 trip per super-block
    extern __shared__ __align__(16) float xs[];
    if (xsm)
        for (int i = threadIdx.x * 4; i < NC * K; i += blockDim.x * 4) *(float4*)(xs + i) = __ldg((const float4*)(x + i));
    __syncthreads();
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    const int nsb = K / 256;
    const int ngroups = (nr + R - 1) / R;
    // chunks per part: parts split the super-blocks evenly; a part of nsb/P super-blocks has ceil(./S) chunks
    const int sbp_max = (nsb + P - 1) / P;
    const int cpp = (sbp_max + S - 1) / S;
    const long njobs = (long)ngroups * P * cpp;
    const long nwarps = (long)gridDim.x * SWPB;
    long job = (long)blockIdx.x * SWPB + wi;

    // job -> (group, part, chunk); jobs of one (group, part) are consecutive for a warp only if nwarps == 1, so
    // each warp takes runs of cpp jobs: job index counts (group, part) units, the chunk loop is inside
    uint4 buf[R][KP4];
    int mis[R];
    auto unit_geom = [&](long u, int& g, int& p, int& sb_lo, int& sb_hi) {
        g = (int)(u / P);
        p = (int)(u % P);
        sb_lo = p * nsb / P;
        sb_hi = (p + 1) * nsb / P;
    };
    auto fetch = [&](int g, int s0, int ns) {
#pragma unroll
        for (int i = 0; i < R; ++i) {
            const int row = g * R + i;
            if (row >= nr) break;
            const size_t prow = ids ? (size_t)ids[row / Me] * Me + row % Me : (size_t)(r0 + row);
            const uintptr_t a = (uintptr_t)(W + prow * rb + (size_t)s0 * SBB);
            // 16-byte loads through L2 (ld.global.cg) from the 16-byte boundary at or before the chunk
            mis[i] = (int)(a & 15);
            const uint4* src = (const uint4*)(a - mis[i]);
            const int n4 = (ns * SBB + mis[i] + 15) / 16;
#pragma unroll
            for (int k = 0; k < KP4; ++k) {
                const int w = lane + 32 * k;
                if (w < n4) buf[i][k] = ldw128(src + w);
            }
        }
    };
    const long nunits = (long)ngroups * P;
    (void)njobs;
    long u = job;
    if (u >= nunits) return;
    int g, p, sb_lo, sb_hi;
    unit_geom(u, g, p, sb_lo, sb_hi);
    int s0 = sb_lo;
    fetch(g, s0, min(S, sb_hi - s0));
    float acc[R][NC];
#pragma unroll
    for (int i = 0; i < R; ++i)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[i][c] = 0.f;
    while (true) {
        // commit the fetched chunk to shared memory
        const int ns = min(S, sb_hi - s0);
        int cmis[R];
        __syncwarp();
#pragma unroll
        for (int i = 0; i < R; ++i) {
            cmis[i] = mis[i];
#pragma unroll
            for (int k = 0; k < KP4; ++k) {
                const int w = lane + 32 * k;
                if (4 * w < ROWW) *(uint4*)&sm[wi][i][4 * w] = buf[i][k];
            }
        }
        __syncwarp();
        // the next job: next chunk of this unit, or the first chunk of the next unit
        const int cur_g = g, cur_s0 = s0, cur_hi = sb_hi, cur_p = p;
        bool more = true;
        if (s0 + S < sb_hi) {
            s0 += S;
        } else {
            u += nwarps;
            if (u < nunits) {
                unit_geom(u, g, p, sb_lo, sb_hi);
                s0 = sb_lo;
            } else {
                more = false;
            }
        }
        if (more) fetch(g, s0, min(S, sb_hi - s0));
        // decode the committed chunk
        const int nrow = min(R, nr - cur_g * R);
        // expert mode: the rows of a group share one slot; its activations are column slot / xdiv
        const float* xg = ids ? x + (size_t)((cur_g * R) / Me / xdiv) * K : x;
        if constexpr (HX) {
            const half* xh_base = (const half*)x;
            for (int s = 0; s < ns; ++s) {
                const int sbi = cur_s0 + s, off = sbi * 256 + lane * 8;
                half2 xh[NC][4];
                float xi[NC], xsum[NC];
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const uint4 v = __ldg((const uint4*)(xh_base + (size_t)c * K + off));
                    xh[c][0] = u2h2(v.x);
                    xh[c][1] = u2h2(v.y);
                    xh[c][2] = u2h2(v.z);
                    xh[c][3] = u2h2(v.w);
                    xi[c] = __ldg(xaux + c * nsb + sbi);
                    xsum[c] = (T == T_Q4_K || T == T_Q5_K) ? __ldg(xaux + NC * nsb + (size_t)c * (K / 8) + off / 8) : 0.f;
                }
#pragma unroll
                for (int i = 0; i < R; ++i) {
                    if (i >= nrow) break;
                    dotq_h<T, NC>((const uint8_t*)sm[wi][i] + cmis[i], s, lane, xh, xi, xsum, acc[i], tb);
                }
            }
        } else
        for (int s = 0; s < ns; ++s) {
            const int off = (cur_s0 + s) * 256 + lane * 8;
            float xv[NC][8];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (xsm) {
                    const float4* p = (const float4*)(xs + (size_t)c * K + off);
                    const float4 a = p[0], b = p[1];
                    xv[c][0] = a.x; xv[c][1] = a.y; xv[c][2] = a.z; xv[c][3] = a.w;
                    xv[c][4] = b.x; xv[c][5] = b.y; xv[c][6] = b.z; xv[c][7] = b.w;
                } else {
                    load_x8<NC>(xg, K, c, off, xv[c]);
                }
            }
#pragma unroll
            for (int i = 0; i < R; ++i) {
                if (i >= nrow) break;
#ifdef NEO_MV_NODOT
                acc[i][0] += __uint_as_float(sm[wi][i][(s * SBB / 4 + lane) % ROWW]) * xv[0][0];
#else
                dotq<T, NC>((const uint8_t*)sm[wi][i] + cmis[i], s, lane, xv, acc[i], tb);
#endif
            }
        }
        // end of a unit: reduce and store
        if (cur_s0 + S >= cur_hi) {
#pragma unroll
            for (int i = 0; i < R; ++i)
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    float sum = acc[i][c];
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                    acc[i][c] = 0.f;
                    if (lane == 0 && i < nrow) {
                        const int r = cur_g * R + i;
                        if (P > 1) {
                            part[((size_t)cur_p * NC + c) * nr + r] = sum;
                        } else {
                            float* dst = y + (size_t)c * ldy + r0 + r;
                            *dst = mode ? *dst + sum : sum;
                        }
                    }
                }
        }
        if (!more) break;
    }
    if (P > 1 && cnt)
        sk_tail(cnt, part, P, NC, nr, R, y, ldy, r0, mode, job, nwarps, nunits, [&](long v) { return (int)(v / P); });
}

// Q8L, one column (q8l.cuh): unit = (group of R rows, split p of CPP consecutive 512-value chunks). All of a unit's
// weight loads are issued before the products. P == 1: y[r0 + r] (= or +=, mode); else partial sums part[p][r].
template <int R, int CPP>
__global__ void __launch_bounds__(128) k_q8l_mv1(const uint8_t* __restrict__ W, size_t rb, int r0, int nr,
                                                 const float* __restrict__ x, float* __restrict__ y, int mode,
                                                 float* __restrict__ part, int P, int* cnt) {
    const int lane = threadIdx.x & 31;
    const int u = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int ng = (nr + R - 1) / R;
    if (u >= ng * P) return;
    const int p = u / ng, g = u % ng;  // neighbouring warps: neighbouring rows, same chunks (x shared through L1)
    Q8Lw w[CPP][R];
#pragma unroll
    for (int k = 0; k < CPP; ++k)
#pragma unroll
        for (int r = 0; r < R; ++r)
            q8l_load(W + (size_t)(r0 + min(g * R + r, nr - 1)) * rb, p * CPP + k, lane, w[k][r]);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
#pragma unroll
    for (int k = 0; k < CPP; ++k) {
        float xv[16];
        q8l_x(x, p * CPP + k, lane, false, xv);
#pragma unroll
        for (int r = 0; r < R; ++r) acc[r] += q8l_dot(w[k][r], xv);
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = acc[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        const int row = g * R + r;
        if (lane == 0 && row < nr) {
            if (P > 1) part[(size_t)p * nr + row] = v;
            else {
                float* dst = y + r0 + row;
                *dst = mode ? *dst + v : v;
            }
        }
    }
    if (P > 1 && cnt)
        sk_tail(cnt, part, P, 1, nr, R, y, 0, r0, mode, u, 1L << 40, (long)ng * P, [&](long v) { return (int)(v % ng); });
}

__global__ void k_reduce(const float* __restrict__ part, int P, int nc, int nr, float* __restrict__ y, int ldy, int r0,
                         int mode) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    const int c = blockIdx.y;
    if (r >= nr) return;
    float s = 0.f;
    for (int p = 0; p < P; ++p) s += part[((size_t)p * nc + c) * nr + r];
    float* dst = y + (size_t)c * ldy + r0 + r;
    *dst = mode ? *dst + s : s;
}

// k_reduce that also sends its rows to the other card (Scratch::mail)
__global__ void k_reduce_send(const float* __restrict__ part, int P, int nc, int nr, float* __restrict__ y, int ldy, unsigned long long* mail, unsigned tag) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    const int c = blockIdx.y;
    if (r >= nr) return;
    float s = 0.f;
    for (int p = 0; p < P; ++p) s += part[((size_t)p * nc + c) * nr + r];
    y[(size_t)c * ldy + r] = s;
    mail_put(mail, (size_t)c * ldy + r, s, tag);
}
// k_reduce, k_gdn_conv (ops.cu) and the copy of its inputs in one: a thread has one row of the matrix and all tokens. The same bits. The
// rows of the convolution are not written to y: nothing reads them there
template <int P>
__global__ void k_reduce_front(const float* __restrict__ part, int nc, int nr, float* __restrict__ y, int ldy, float* __restrict__ px,
                               float* __restrict__ st, float* __restrict__ out, const float* __restrict__ w, int C, int commit) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= nr) return;
    const bool conv = r < C;
    float w0 = 0.f, w1 = 0.f, w2 = 0.f, w3 = 0.f, s0 = 0.f, s1 = 0.f, s2 = 0.f;
    if (conv) w0 = w[r * 4 + 0], w1 = w[r * 4 + 1], w2 = w[r * 4 + 2], w3 = w[r * 4 + 3], s0 = st[r], s1 = st[C + r], s2 = st[2 * C + r];
    for (int c = 0; c < nc; c += 4) {
        float v[4][P];
#pragma unroll
        for (int k = 0; k < 4; ++k)
#pragma unroll
            for (int p = 0; p < P; ++p) v[k][p] = part[((size_t)p * nc + min(c + k, nc - 1)) * nr + r];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (c + k >= nc) break;
            float xt = 0.f;
#pragma unroll
            for (int p = 0; p < P; ++p) xt += v[k][p];
            if (!conv) {
                y[(size_t)(c + k) * ldy + r] = xt;
                continue;
            }
            float a = 0.f;
            a += s0 * w0;
            a += s1 * w1;
            a += s2 * w2;
            a += xt * w3;
            out[(size_t)(c + k) * C + r] = a / (1.0f + expf(-a));
            if (px) px[(size_t)(c + k) * C + r] = xt;
            s0 = s1, s1 = s2, s2 = xt;
        }
    }
    if (conv && commit) st[r] = s0, st[C + r] = s1, st[2 * C + r] = s2;
}
void reduce(Scratch& S, int P, int nc, int nr, float* y, int ldy, int r0, int mode, cudaStream_t st) {
    const dim3 grid((unsigned)((nr + 255) / 256), (unsigned)nc);
    if (S.mail && !r0 && !mode && nc == S.mail_rows) {
        k_reduce_send<<<grid, 256, 0, st>>>(S.part, P, nc, nr, y, ldy, S.mail, S.mail_tag);
        S.mail = nullptr;
    } else if (S.front.w && (P == 4 || P == 2) && !r0 && !mode && nc == S.front.rows) {
        const auto& f = S.front;
        stale2d(y, (size_t)ldy * 4, (size_t)f.C * 4, nc, st);  // the convolution's rows are not written there
        (P == 4 ? k_reduce_front<4> : k_reduce_front<2>)<<<(nr + 255) / 256, 256, 0, st>>>(S.part, nc, nr, y, ldy, f.px, f.state, f.out, f.w, f.C, f.commit);
        S.front.w = nullptr;
    } else
        k_reduce<<<grid, 256, 0, st>>>(S.part, P, nc, nr, y, ldy, r0, mode);
}

constexpr int CNT_N = 1 << 18;
inline int* sk_cnt(long ngroups) {
    static const int on = env_int("NEO_SK_FUSE", 0);  // off: edits -15% in the server, cause not found yet
    return on && scratch().cnt && ngroups <= CNT_N ? scratch().cnt : nullptr;
}
// decode scratch of the model this thread serves (scratch.h)
#define g_part (scratch().part)
#define g_part_n (scratch().part_n)
#define g_cnt (scratch().cnt)
#define g_xh (scratch().mv_xh)
#define g_xaux (scratch().mv_xaux)
#define g_xhl (scratch().mv_xhl)
#define g_xauxl (scratch().mv_xauxl)
template <int T>
__global__ void k_dequant(const uint8_t* __restrict__ W, size_t rb, int K, int r0, float* __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.y;
    const int sb = blockIdx.x * WPB + (threadIdx.x >> 5);
    if (sb >= K / 256) return;
    float v[8];
    dq8<T>(W + (size_t)(r0 + r) * rb, sb, lane, v);
    float* o = out + (size_t)r * K + sb * 256 + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) o[i] = v[i];
}

// half2 test path: activations to fp16. One warp per (super-block, column): scale by 2^e so max |x| lands in
// [32, 64) (exact, power of two), round to fp16; write 2^-e and the fp32 sum of each lane's 8 values.
constexpr int H2_MAXC = 8, H2_MAXK = 16384;
__global__ void k_x_to_h(const float* __restrict__ x, int K, int nc, half* __restrict__ xh, float* __restrict__ xaux) {
    const int sb = blockIdx.x, c = blockIdx.y, lane = threadIdx.x, nsb = K / 256;
    const size_t o = (size_t)c * K + sb * 256 + lane * 8;
    const float4 a = __ldg((const float4*)(x + o)), b = __ldg((const float4*)(x + o) + 1);
    const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    float m = 0.f, s = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m = fmaxf(m, fabsf(v[i]));
        s += v[i];
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
    int ex = 0;
    if (m > 0.f) frexpf(m, &ex);
    const int e = m > 0.f ? 6 - ex : 0;
    const float sc = ldexpf(1.0f, e);
    half2 h[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) h[i] = __floats2half2_rn(v[2 * i] * sc, v[2 * i + 1] * sc);
    *(uint4*)(xh + o) = *(const uint4*)h;
    if (lane == 0) xaux[c * nsb + sb] = ldexpf(1.0f, -e);
    xaux[nc * nsb + (size_t)c * (K / 8) + sb * 32 + lane] = s;
}

// the same conversion for the lane-sliced kernels, written in slice order: value p (chunk c, slice l, group g8,
// element e) at c*2048 + g8*256 + l*8 + e, so a warp's loads of one group are contiguous; sums per 8 likewise
__device__ __forceinline__ int ls_xperm(int p) {
    const int w = p % 2048;
    return p - w + ((w % 64) / 8) * 256 + (w / 64) * 8 + p % 8;
}
__global__ void k_x_to_h_ls(const float* __restrict__ x, int K, int nc, half* __restrict__ xh, float* __restrict__ xaux) {
    const int sb = blockIdx.x, c = blockIdx.y, lane = threadIdx.x, nsb = K / 256;
    const int p = sb * 256 + lane * 8;
    const size_t o = (size_t)c * K + p;
    const float4 a = __ldg((const float4*)(x + o)), b = __ldg((const float4*)(x + o) + 1);
    const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    float m = 0.f, s = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m = fmaxf(m, fabsf(v[i]));
        s += v[i];
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
    int ex = 0;
    if (m > 0.f) frexpf(m, &ex);
    const int e = m > 0.f ? 6 - ex : 0;
    const float sc = ldexpf(1.0f, e);
    half2 h[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) h[i] = __floats2half2_rn(v[2 * i] * sc, v[2 * i + 1] * sc);
    const int q = ls_xperm(p);
    *(uint4*)(xh + (size_t)c * K + q) = *(const uint4*)h;
    if (lane == 0) xaux[c * nsb + sb] = ldexpf(1.0f, -e);
    xaux[nc * nsb + (size_t)c * (K / 8) + q / 8] = s;
}

// ---------------------------------------------------------------- lane-sliced layouts (ls.cuh)
#if defined(__CUDA_ARCH__) && defined(__USE_FAST_MATH__)
#error "ls.cuh kernels read quant fields as denormals: do not build with --use_fast_math (-ftz=true)"
#endif
// Single column: the warp keeps chunk c (gw % nch) for its lifetime, its lane's 64 activations in registers; units are
// rows, the next row's words are loaded before the current row is computed. With nch > 1 the chunks' sums go to
// part[c][row] and k_reduce adds them in chunk order.
constexpr int LS_BLOCKS = 224;
template <int T>
__global__ void __launch_bounds__(128) k_ls_mv1(const uint8_t* __restrict__ W, size_t rb, int K, int r0, int nr,
                                                const float* __restrict__ x, float* __restrict__ y, int mode,
                                                float* __restrict__ part, int* cnt) {
    const int lane = threadIdx.x & 31, nch = K / 2048;
    const int gw = blockIdx.x * 4 + (threadIdx.x >> 5), nw = gridDim.x * 4;
    const int c = gw % nch, stride = nw / nch;
    float xs[64];
    {
        const float4* xp = (const float4*)(x + (size_t)c * 2048 + lane * 64);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float4 v = __ldg(xp + i);
            xs[4 * i] = v.x; xs[4 * i + 1] = v.y; xs[4 * i + 2] = v.z; xs[4 * i + 3] = v.w;
        }
    }
    float sx0 = 0.f, sx1 = 0.f;
    bool big = false;
    if constexpr (T == T_Q4L || T == T_Q5L) {
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            sx0 += xs[i];
            sx1 += xs[32 + i];
        }
        // scale 2^100, or 2^40 if the slice holds |x| >= 2^27 (x 2^100 would overflow); the sums are scaled back by
        // 2^(100-E) at the end, exact. Products stay normal for |q x| >= 2^-77 (smaller terms are below fp32 noise).
        float mx = 0.f;
#pragma unroll
        for (int i = 0; i < 64; ++i) mx = fmaxf(mx, fabsf(xs[i]));
        big = mx >= 0x1p27f;
        const float sc = big ? 0x1p40f : 0x1p100f;
#pragma unroll
        for (int i = 0; i < 64; ++i) xs[i] *= sc;
    }
    I4Tab tb;
    if constexpr (T == T_I4L) tb = i4_tab();
    int rr = gw / nch;
    if (rr >= nr || gw >= stride * nch) return;  // (warps past stride * nch would repeat rows)
    const uint8_t* Wc = W + (size_t)r0 * rb + (size_t)c * ls_chunk_bytes<T>();
    LSRow<T> s0, s1;
    ls_load<T>(Wc + (size_t)rr * rb, lane, s0);
    // one row: prefetch the next into nxt, compute cur; false at the end
    auto step = [&](const LSRow<T>& cur, LSRow<T>& nxt) {
        const int nx = rr + stride;
        if (nx < nr) ls_load<T>(Wc + (size_t)nx * rb, lane, nxt);
        float v = ls_dot1<T>(cur, xs, sx0, sx1, lane, tb, big);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) {
            if (nch > 1) {
                part[(size_t)c * nr + rr] = v;
            } else {
                float* dst = y + r0 + rr;
                *dst = mode ? *dst + v : v;
            }
        }
        rr = nx;
        return rr < nr;
    };
    while (step(s0, s1) && step(s1, s0)) {
    }
    if (nch > 1 && cnt)
        sk_tail(cnt, part, nch, 1, nr, 1, y, 0, r0, mode, gw / nch, stride, nr, [](long v) { return (int)v; });
}

// Windows of NC = 2..8 columns: unit = (row group of R rows, chunk); per 8-value group the activations of all columns
// are loaded once for the R rows. HX = 0: fp32 (qdot8 on the quant bytes); HX = 1: the half2 path of dotq_h (fp16
// activations scaled per (column, super-block), two fp16 partial sums of 4 products, fp32 scales and sums).
template <int T, int NC, int R, int HX>
__global__ void __launch_bounds__(128) k_ls_mvw(const uint8_t* __restrict__ W, size_t rb, int K, int r0, int nr,
                                                const float* __restrict__ x, float* __restrict__ y, int ldy, int mode,
                                                float* __restrict__ part, const float* __restrict__ xaux, int* cnt) {
    const int lane = threadIdx.x & 31, nch = K / 2048, nsb = K / 256;
    const int gw = blockIdx.x * 4 + (threadIdx.x >> 5), nw = gridDim.x * 4;
    const int ng = (nr + R - 1) / R, nunits = ng * nch;
    I4Tab tb;
    if constexpr (T == T_I4L) tb = i4_tab();
    for (int u = gw; u < nunits; u += nw) {
        const int c = u % nch, g0 = (u / nch) * R;
        LSRow<T> s[R];
#pragma unroll
        for (int r = 0; r < R; ++r)
            ls_load<T>(W + (size_t)(r0 + min(g0 + r, nr - 1)) * rb + (size_t)c * ls_chunk_bytes<T>(), lane, s[r]);
        // per row: the two 32-value halves' scale and min (Q4L/Q5L, I4L) or d (Q6L)
        float dA[R][2], mA[R][2];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if constexpr (T == T_Q4L || T == T_Q5L) {
                const uint32_t D = s[r].q[T == T_Q4L ? 8 : 10];
                const float2 dm = ls_dm(D, lane);
                dA[r][0] = dm.x * (float)(D & 63);
                mA[r][0] = dm.y * (float)((D >> 6) & 63);
                dA[r][1] = dm.x * (float)((D >> 12) & 63);
                mA[r][1] = dm.y * (float)((D >> 18) & 63);
            } else if constexpr (T == T_Q6L) {
                dA[r][0] = __half2float(__ushort_as_half((unsigned short)s[r].x));
                dA[r][1] = mA[r][0] = mA[r][1] = 0.f;
            } else {
                const float d = ls_i4_d(s[r].x, lane);
                dA[r][0] = d * (float)((int)(s[r].x & 63) - 32);
                dA[r][1] = d * (float)((int)((s[r].x >> 6) & 63) - 32);
                mA[r][0] = mA[r][1] = 0.f;
            }
        }
        float acc[R][NC];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int cc = 0; cc < NC; ++cc) acc[r][cc] = 0.f;
        const int off0 = c * 2048 + lane * 64;
#pragma unroll
        for (int g8 = 0; g8 < 8; ++g8) {
            const int off = off0 + 8 * g8;
            if constexpr (HX == 0) {
                float xv[NC][8], sx[NC];
#pragma unroll
                for (int cc = 0; cc < NC; ++cc) load_x8<NC>(x, K, cc, off, xv[cc]);
                if constexpr (T == T_Q4L || T == T_Q5L) xsum8<NC>(xv, sx);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    uint32_t w0, w1;
                    ls_g8<T>(s[r], g8, tb, w0, w1);
                    float sq[NC];
                    qdot8<NC>(w0, w1, MAGIC + ls_off<T>(), xv, sq);
                    if constexpr (T == T_Q4L || T == T_Q5L) {
#pragma unroll
                        for (int cc = 0; cc < NC; ++cc) acc[r][cc] += dA[r][g8 / 4] * sq[cc] - mA[r][g8 / 4] * sx[cc];
                    } else if constexpr (T == T_Q6L) {
                        const float d = dA[r][0] * (float)(int8_t)(s[r].q[12] >> (8 * (g8 / 2)));
#pragma unroll
                        for (int cc = 0; cc < NC; ++cc) acc[r][cc] = fmaf(d, sq[cc], acc[r][cc]);
                    } else {
#pragma unroll
                        for (int cc = 0; cc < NC; ++cc) acc[r][cc] = fmaf(dA[r][g8 / 4], sq[cc], acc[r][cc]);
                    }
                }
            } else {
                const half* xh_base = (const half*)x;
                half2 xh[NC][4];
                float xi[NC], xs8[NC];
#pragma unroll
                for (int cc = 0; cc < NC; ++cc) {
                    const uint4 v = __ldg((const uint4*)(xh_base + (size_t)cc * K + c * 2048 + g8 * 256 + lane * 8));
                    xh[cc][0] = u2h2(v.x);
                    xh[cc][1] = u2h2(v.y);
                    xh[cc][2] = u2h2(v.z);
                    xh[cc][3] = u2h2(v.w);
                    xi[cc] = __ldg(xaux + cc * nsb + off / 256);
                    xs8[cc] = (T == T_Q4L || T == T_Q5L) ? __ldg(xaux + NC * nsb + (size_t)cc * (K / 8) + c * 256 + g8 * 32 + lane) : 0.f;
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    uint32_t w0, w1;
                    ls_g8<T>(s[r], g8, tb, w0, w1);
                    half2 q[4];
                    float sq[NC];
                    if constexpr (T == T_Q4L || T == T_Q5L) {
                        constexpr float QC = T == T_Q5L ? 16.0f : 8.0f;
                        hq8(w0, w1, __float2half2_rn(1024.0f + QC), q);
                        hdot8<NC>(q, xh, sq);
                        const float d1 = dA[r][g8 / 4], m1 = mA[r][g8 / 4];
#pragma unroll
                        for (int cc = 0; cc < NC; ++cc) acc[r][cc] += (d1 * xi[cc]) * sq[cc] + (QC * d1 - m1) * xs8[cc];
                    } else {
                        hq8(w0, w1, __float2half2_rn(1024.0f + ls_off<T>()), q);
                        hdot8<NC>(q, xh, sq);
                        const float d = T == T_Q6L ? dA[r][0] * (float)(int8_t)(s[r].q[12] >> (8 * (g8 / 2))) : dA[r][g8 / 4];
#pragma unroll
                        for (int cc = 0; cc < NC; ++cc) acc[r][cc] = fmaf(d * xi[cc], sq[cc], acc[r][cc]);
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int cc = 0; cc < NC; ++cc) {
                float v = acc[r][cc];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                const int row = g0 + r;
                if (lane == 0 && row < nr) {
                    if (nch > 1) {
                        part[((size_t)c * NC + cc) * nr + row] = v;
                    } else {
                        float* dst = y + (size_t)cc * ldy + r0 + row;
                        *dst = mode ? *dst + v : v;
                    }
                }
            }
    }
    if (nch > 1 && cnt)
        sk_tail(cnt, part, nch, NC, nr, R, y, ldy, r0, mode, gw, nw, nunits, [&](long v) { return (int)(v / nch); });
}

// Warp sums of V values per lane (lane-sliced partial dots), each as the butterfly v += shfl_xor(v, o) for o = 16..1
// computes it: the same additions of the same partial sums in the same order (fp addition is commutative), so the
// same bits; but in groups of G = 2^m values, the first m steps exchange half of the group's values instead of all of
// them (reduce-scatter): G - 1 shuffles for G sums instead of 5 G. out(k, sum) is called once per value, by one lane.
template <int B, int N, int V, class Fn>
__device__ __forceinline__ void rs_group(const float (&v)[V], int lane, Fn& out) {
    if constexpr (N > 0) {
        constexpr int G = N >= 32 ? 32 : N >= 16 ? 16 : N >= 8 ? 8 : N >= 4 ? 4 : N >= 2 ? 2 : 1;
        constexpr int M = G == 32 ? 5 : G == 16 ? 4 : G == 8 ? 3 : G == 4 ? 2 : G == 2 ? 1 : 0;
        float w[G];
#pragma unroll
        for (int i = 0; i < G; ++i) w[i] = v[B + i];
#pragma unroll
        for (int st = 0; st < M; ++st) {
            const int o = 16 >> st;
            const bool up = lane & o;
            const int h = G >> (st + 1);
#pragma unroll
            for (int i = 0; i < (G >> (st + 1)); ++i) {
                const float send = up ? w[i] : w[i + h], keep = up ? w[i + h] : w[i];
                w[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
            }
        }
#pragma unroll
        for (int st = M; st < 5; ++st) w[0] += __shfl_xor_sync(0xffffffffu, w[0], 16 >> st);
        if ((lane & ((32 >> M) - 1)) == 0) out(B + (M ? (lane >> (5 - M)) : 0), w[0]);
        rs_group<B + G, N - G, V>(v, lane, out);
    }
}

// Q8L, windows of NC = 2..4 columns (k_q8l_mv1's scheme; wider ones are bound by the products, where fp16 pairs win; k_matvec_p stages every row through shared memory and loops): a warp has one
// unit, R rows of one 512-value chunk, all its loads issued before the first product; a decoded weight serves all columns, and the
// R NC sums are reduced together. A column's result does not depend on the others. part[(p NC + c) nr + row]
template <int NC, int R>
__global__ void __launch_bounds__(128, 5) k_q8l_mvn(const uint8_t* __restrict__ W, size_t rb, int K, int r0, int nr,
                                                                  const float* __restrict__ x, float* __restrict__ part, int P) {
    const int lane = threadIdx.x & 31, u = blockIdx.x * 4 + (threadIdx.x >> 5), ng = (nr + R - 1) / R;
    if (u >= ng * P) return;
    const int p = u / ng, g = u % ng;  // neighbouring warps: neighbouring rows, the same activations
    Q8Lw w[R];
#pragma unroll
    for (int r = 0; r < R; ++r) q8l_load(W + (size_t)(r0 + min(g * R + r, nr - 1)) * rb, p, lane, w[r]);
    const float4* xp = (const float4*)(x + 512 * p + 16 * lane);
    float4 xv[NC], xn[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) xn[c] = __ldg(xp + c * (K / 4));
    float acc[R * NC];
#pragma unroll
    for (int i = 0; i < R * NC; ++i) acc[i] = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            xv[c] = xn[c];
            if (k < 3) xn[c] = __ldg(xp + c * (K / 4) + k + 1);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t v = (k == 0 ? w[r].q.x : k == 1 ? w[r].q.y : k == 2 ? w[r].q.z : w[r].q.w) ^ 0x80808080u;
            const float q0 = __uint_as_float(__byte_perm(v, 0x4B000000u, 0x7440)) - 8388736.0f, q1 = __uint_as_float(__byte_perm(v, 0x4B000000u, 0x7441)) - 8388736.0f;
            const float q2 = __uint_as_float(__byte_perm(v, 0x4B000000u, 0x7442)) - 8388736.0f, q3 = __uint_as_float(__byte_perm(v, 0x4B000000u, 0x7443)) - 8388736.0f;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float& a = acc[r * NC + c];
                a = fmaf(q0, xv[c].x, a), a = fmaf(q1, xv[c].y, a), a = fmaf(q2, xv[c].z, a), a = fmaf(q3, xv[c].w, a);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float d = __half2float(__ushort_as_half((unsigned short)w[r].d));
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r * NC + c] *= d;
    }
    auto out = [&](int i, float v) {
        const int row = g * R + i / NC;
        if (row < nr) part[((size_t)p * NC + i % NC) * nr + row] = v;
    };
    rs_group<0, R * NC, R * NC>(acc, lane, out);
}

static bool q8l_stay() {
    static const int on = env_int("NEO_Q8S", 1);  // 0: a block for every few rows, as in 1.1
    return on != 0;
}
// k_q8l_mvn with warps that stay: a warp keeps the activations of one 512-value chunk in registers and goes through
// the rows in turn, R at a time, the next ones asked for before the current ones are used. The same sums: the same bits
template <int NC, int R, int NW>  // from 3 columns on their activations do not fit in the registers
__global__ void __launch_bounds__(NW * 32, 1) k_q8l_stay(const uint8_t* __restrict__ W, size_t rb, int K, int r0, int nr, const float* __restrict__ x,
                                                         float* __restrict__ part, int P) {
    const int lane = threadIdx.x & 31, gw = blockIdx.x + gridDim.x * (threadIdx.x >> 5), nw = gridDim.x * NW;
    const int p = gw % P, ng = (nr + R - 1) / R;
    int g = gw / P;
    const int step = nw / P;  // the grid is a multiple of P
    if (g >= ng) return;
    const uint8_t* const base = W + (size_t)r0 * rb;
    Q8Lw n[R];
    auto fetch = [&](int gg) {
#pragma unroll
        for (int r = 0; r < R; ++r) q8l_load(base + (size_t)min(gg * R + r, nr - 1) * rb, p, lane, n[r]);
    };
    fetch(g);
    float4 xv[NC][4];
    const float4* xp = (const float4*)(x + 512 * p + 16 * lane);
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int k = 0; k < 4; ++k) xv[c][k] = __ldg(xp + c * (K / 4) + k);
    while (true) {
        Q8Lw w[R];
#pragma unroll
        for (int r = 0; r < R; ++r) w[r] = n[r];
        const int at = g;
        g += step;
        if (g < ng) fetch(g);
        float acc[R * NC];
#pragma unroll
        for (int i = 0; i < R * NC; ++i) acc[i] = 0.f;
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t v = (k == 0 ? w[r].q.x : k == 1 ? w[r].q.y : k == 2 ? w[r].q.z : w[r].q.w) ^ 0x80808080u;
                const float q0 = __uint_as_float(__byte_perm(v, 0x4B000000u, 0x7440)) - 8388736.0f, q1 = __uint_as_float(__byte_perm(v, 0x4B000000u, 0x7441)) - 8388736.0f;
                const float q2 = __uint_as_float(__byte_perm(v, 0x4B000000u, 0x7442)) - 8388736.0f, q3 = __uint_as_float(__byte_perm(v, 0x4B000000u, 0x7443)) - 8388736.0f;
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    float& a = acc[r * NC + c];
                    a = fmaf(q0, xv[c][k].x, a), a = fmaf(q1, xv[c][k].y, a), a = fmaf(q2, xv[c][k].z, a), a = fmaf(q3, xv[c][k].w, a);
                }
            }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float d = __half2float(__ushort_as_half((unsigned short)w[r].d));
#pragma unroll
            for (int c = 0; c < NC; ++c) acc[r * NC + c] *= d;
        }
        auto out = [&](int i, float v) {
            const int row = at * R + i / NC;
            if (row < nr) part[((size_t)p * NC + i % NC) * nr + row] = v;
        };
        rs_group<0, R * NC, R * NC>(acc, lane, out);
        if (g >= ng) return;
    }
}

// k_q8l_mv1 with warps that stay: a warp keeps its CPP chunks of the activations in registers and goes through the rows in turn, R at a time, the
// next ones asked for before the current ones are used. The same sums: the same bits. part[p nr + row]
template <int R, int CPP, int NW>
__global__ void __launch_bounds__(NW * 32, 1) k_q8l_stay1(const uint8_t* __restrict__ W, size_t rb, int r0, int nr, const float* __restrict__ x,
                                                          float* __restrict__ part, int P) {
    const int lane = threadIdx.x & 31, gw = blockIdx.x + gridDim.x * (threadIdx.x >> 5), p = gw % P, ng = (nr + R - 1) / R, step = gridDim.x * NW / P;
    int g = gw / P;
    if (g >= ng) return;
    const uint8_t* const base = W + (size_t)r0 * rb;
    Q8Lw n[CPP][R];
    auto fetch = [&](int gg) {
#pragma unroll
        for (int k = 0; k < CPP; ++k)
#pragma unroll
            for (int r = 0; r < R; ++r) q8l_load(base + (size_t)min(gg * R + r, nr - 1) * rb, p * CPP + k, lane, n[k][r]);
    };
    fetch(g);
    float xv[CPP][16];
#pragma unroll
    for (int k = 0; k < CPP; ++k) q8l_x(x, p * CPP + k, lane, false, xv[k]);
    while (true) {
        Q8Lw w[CPP][R];
#pragma unroll
        for (int k = 0; k < CPP; ++k)
#pragma unroll
            for (int r = 0; r < R; ++r) w[k][r] = n[k][r];
        const int at = g;
        g += step;
        if (g < ng) fetch(g);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float acc = 0.f;
#pragma unroll
            for (int k = 0; k < CPP; ++k) acc += q8l_dot(w[k][r], xv[k]);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
            const int row = at * R + r;
            if (lane == 0 && row < nr) part[(size_t)p * nr + row] = acc;
        }
        if (g >= ng) return;
    }
}

// The draft layer's output on two linked cards, everything in one launch: k_ls_mv1 on this card's half of the draft words' rows (nr of them, the first is number r0), the best word and
// its probability at temperature 1 over both halves. A warp keeps its best row and the sum of exp(score - best); a block's go out as words, the second card's into the first one's
// memory, where block 0 puts them together and writes the word (its number in the draft set) and the probability into system memory. Ties: the lower number, as k_sample
constexpr int DO_MAX = 1024;  // words a card: three a block
// the end of the draft layer's output: block 0 of the first card, 128 threads, puts all blocks' words together (value, number, the sum of the others against it) and writes the word and its probability
__device__ __forceinline__ void do_finish(const unsigned long long* words, int nb, int others, unsigned tag, int* tok, float* prob, float* sm, int* si, float* ss) {
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5;
    int best;
    float m, sum;
    // a thread takes a block's three words, all asked for at once
    m = -INFINITY, best = 0x7fffffff, sum = 0.f;
#pragma unroll 1
    for (int b = tid; b < nb + others; b += 128) {
        const unsigned long long* const p = words + (b < nb ? 3 * b : DO_MAX + 3 * (b - nb));
        unsigned long long w[3];
        for (unsigned n = 0;; ++n) {
#pragma unroll
            for (int i = 0; i < 3; ++i) asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(w[i]) : "l"(p + i));
            if (((unsigned)(w[0] >> 32) == tag & (unsigned)(w[1] >> 32) == tag & (unsigned)(w[2] >> 32) == tag) || n > 40000000u) break;
        }
        const float v = __uint_as_float((uint32_t)w[0]), a = __uint_as_float((uint32_t)w[2]);
        const int id = (int)(uint32_t)w[1];
        if (v == -INFINITY) continue;
        const float d = v - m;
        sum = d > 0.f ? sum * (m == -INFINITY ? 0.f : expf(-d)) + a : sum + a * expf(d);
        if (d > 0.f || (d == 0.f && id < best)) m = v, best = id;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float v = __shfl_xor_sync(0xffffffffu, m, o), a = __shfl_xor_sync(0xffffffffu, sum, o);
        const int id = __shfl_xor_sync(0xffffffffu, best, o);
        const float t = fmaxf(m, v);
        sum = (m == -INFINITY ? 0.f : sum * expf(m - t)) + (v == -INFINITY ? 0.f : a * expf(v - t));
        if (v > m || (v == m && id < best)) best = id;
        m = t;
    }
    if (lane == 0) sm[wi] = m, si[wi] = best, ss[wi] = sum;
    __syncthreads();
    if (tid == 0) {
#pragma unroll
        for (int k = 1; k < 4; ++k)
            if (sm[k] > m || (sm[k] == m && si[k] < best)) m = sm[k], best = si[k];
        float a = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) a += sm[k] == -INFINITY ? 0.f : ss[k] * expf(sm[k] - m);
        *prob = 1.f / a;
        __threadfence_system();
        *tok = best;
    }
}
template <int T>
__global__ void __launch_bounds__(128) k_draft_out(const uint8_t* __restrict__ W, size_t rb, int r0, int nr, const float* __restrict__ x, unsigned long long* words, unsigned tag, int rank,
                                                   int others, int* tok, float* prob) {
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5, stride = gridDim.x * 4;
    __shared__ float sm[4], ss[4];
    __shared__ int si[4];
    float xs[64];
    {
        const float4* xp = (const float4*)(x + lane * 64);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float4 v = __ldg(xp + i);
            xs[4 * i] = v.x, xs[4 * i + 1] = v.y, xs[4 * i + 2] = v.z, xs[4 * i + 3] = v.w;
        }
    }
    I4Tab tb;
    if constexpr (T == T_I4L) tb = i4_tab();
    int rr = blockIdx.x * 4 + wi, best = 0x7fffffff;
    float m = -INFINITY, sum = 0.f;
    LSRow<T> s0, s1;
    if (rr < nr) ls_load<T>(W + (size_t)rr * rb, lane, s0);
    auto step = [&](const LSRow<T>& cur, LSRow<T>& nxt) {
        const int nx = rr + stride;
        if (nx < nr) ls_load<T>(W + (size_t)nx * rb, lane, nxt);
        float v = ls_dot1<T>(cur, xs, 0.f, 0.f, lane, tb, false);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        const float d = v - m;  // the first row: infinite
        sum = d > 0.f ? sum * expf(-d) + 1.f : sum + expf(d);
        if (d > 0.f) m = v, best = r0 + rr;
        rr = nx;
        return rr < nr;
    };
    if (rr < nr)
        while (step(s0, s1) && step(s1, s0)) {
        }
    if (lane == 0) sm[wi] = m, si[wi] = best, ss[wi] = sum;
    __syncthreads();
    auto put = [&](int i, uint32_t v) { words[(size_t)rank * DO_MAX + 3 * blockIdx.x + i] = v | (unsigned long long)tag << 32; };
    if (tid == 0) {
#pragma unroll
        for (int k = 1; k < 4; ++k)
            if (sm[k] > m || (sm[k] == m && si[k] < best)) m = sm[k], best = si[k];
        float a = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) a += sm[k] == -INFINITY ? 0.f : ss[k] * expf(sm[k] - m);
        put(0, __float_as_uint(m)), put(1, (uint32_t)best), put(2, __float_as_uint(a));
    }
    if (rank || blockIdx.x) return;
    __syncthreads();
    do_finish(words, gridDim.x, others, tag, tok, prob, sm, si, ss);
}

// rs_group with its stages unrolled by the template (rs_stage, q8l.cuh): groups of 32 in rs_group keep w on the stack
template <int B, int V, class Fn>  // V a multiple of 16
__device__ __forceinline__ void rs_groups(const float (&v)[V], int lane, Fn& out) {
    if constexpr (B < V) {
        constexpr int G = V - B >= 32 ? 32 : 16;
        float w[G];
#pragma unroll
        for (int i = 0; i < G; ++i) w[i] = v[B + i];
        rs_stage<G / 2, 16>(w, lane);
        if (G == 16) w[0] += __shfl_xor_sync(0xffffffffu, w[0], 1);
        if (G == 32 || !(lane & 1)) out(B + (G == 32 ? lane : lane >> 1), w[0]);
        rs_groups<B + G, V>(v, lane, out);
    }
}
// Q8L, wide windows (up to NC <= 16 columns, nc of them wanted): one block an SM keeps one 512-value chunk of all activations in shared
// memory for its whole life; its warps go through groups of R rows, a decoded weight serves every column. A column's result does not
// depend on the others. part[(p nc + c) nr + row]
constexpr int WIN_NW = 16, WIN_R = 4;
// The products are fp16 pairs, as in the kernels it stands in for: activations times a power of two (exact, per column and 256 values, so
// that the largest lies in [16, 32) and 8 products with a quant stay below fp16's end), 8-term partial sums, then fp32
template <int NC>
__global__ void __launch_bounds__(WIN_NW * 32, 1) k_q8l_win(const uint8_t* __restrict__ W, size_t rb, int K, int nr, const float* __restrict__ x,
                                                            float* __restrict__ part, int P, int nc) {
    __shared__ uint4 xs[NC][64];  // [column][half k][lane]: values 16 lane + 8 k of the chunk on
    __shared__ float xi[NC][2];
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5, p = blockIdx.x % P, nb = gridDim.x / P, ng = (nr + WIN_R - 1) / WIN_R;
    int g = (blockIdx.x / P) * WIN_NW + wi;
    Q8Lw w[WIN_R];
    auto load = [&](int g) {
#pragma unroll
        for (int r = 0; r < WIN_R; ++r) q8l_load(W + (size_t)min(g * WIN_R + r, nr - 1) * rb, p, lane, w[r]);
    };
    load(min(g, ng - 1));
    for (int u = wi; u < 2 * NC; u += WIN_NW) {  // a warp takes 256 values of a column
        const int c = u >> 1, h = u & 1;
        const float4* xp = (const float4*)(x + (size_t)min(c, nc - 1) * K + 512 * p + 256 * h + 8 * lane);
        const float4 a = __ldg(xp), b = __ldg(xp + 1);
        float back;
        xs[c][((lane & 1) << 5) + 16 * h + (lane >> 1)] = q8l_xh(a, b, back);
        if (lane == 0) xi[c][h] = back;
    }
    __syncthreads();
    while (g < ng) {
        uint4 q[WIN_R];
        float d[WIN_R], acc[WIN_R * NC];
#pragma unroll
        for (int r = 0; r < WIN_R; ++r) q[r] = w[r].q, d[r] = __half2float(__ushort_as_half((unsigned short)w[r].d));
        const int cur = g;
        g += nb * WIN_NW;
        if (g < ng) load(g);
        half2 f[WIN_R][8];
#pragma unroll
        for (int r = 0; r < WIN_R; ++r) {
            q8l_h2(q[r], f[r]);
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const uint4 a = xs[c][lane], b = xs[c][32 + lane];  // neighbouring lanes, neighbouring banks
            const uint32_t xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            const float s = xi[c][lane >> 4];
#pragma unroll
            for (int r = 0; r < WIN_R; ++r) {
                half2 t = __hmul2(f[r][0], *(const half2*)&xv[0]);
#pragma unroll
                for (int k = 1; k < 8; ++k) t = __hfma2(f[r][k], *(const half2*)&xv[k], t);
                acc[r * NC + c] = (__low2float(t) + __high2float(t)) * (d[r] * s);
            }
        }
        auto out = [&](int i, float v) {
            const int row = cur * WIN_R + i / NC, c = i % NC;
            if (row < nr && c < nc) part[((size_t)p * nc + c) * nr + row] = v;
        };
        rs_groups<0, WIN_R * NC>(acc, lane, out);
    }
}

// Windows of 2..16 columns, half2 path, activations staged in shared memory. The same arithmetic per column as
// k_ls_mvw<T, NC, R, 1> (the same hq8/hdot8 per 8-value group, the same fp32 update in the same g8 order, the same
// shuffle tree and partial sums), so every column's output is bit-identical to it; only the loads differ. A block of
// MVS_WARPS warps takes one batch of MVS_WARPS x R rows of one chunk; the chunk's activations (all NC columns) are
// staged into shared memory once per block in phases of PG 8-value groups (a whole chunk is NC x 5 KB with the sums),
// so the reload per row is NC x 5 KB / (MVS_WARPS x R) instead of NC x 5 KB / R per warp from L1/L2.
constexpr int MVS_WARPS = 8, LS_MAXC = 16;
template <int NC> __host__ __device__ constexpr int mvs_pg() { return NC <= 4 ? 8 : NC <= 8 ? 4 : 2; }
// rows per warp, from bench_mvw sweeps (R = 1, 2, 4) on qkv_gate, ssm_out and the output head: 2 nearly everywhere,
// 1 at 16 columns, 4 for the output head's narrow windows (248,320 rows)
inline int mvs_rows(int nc, long nr) {
    if (nc == 16) return 1;
    if (nr >= 65536 && nc <= 7 && nc != 6) return 4;
    return 2;
}
template <int T, int NC> __host__ __device__ constexpr size_t mvs_smem() {
    return (size_t)mvs_pg<NC>() * NC * (512 + ((T == T_Q4L || T == T_Q5L) ? 128 : 0)) + (size_t)NC * 8 * 4;
}
template <int T, int NC, int R, int HP = 1>
__global__ void __launch_bounds__(MVS_WARPS * 32, 2) k_ls_mvs(const uint8_t* __restrict__ W, size_t rb, int K, int r0,
                                                           int nr, const half* __restrict__ xh_g, float* __restrict__ y,
                                                           int ldy, int mode, float* __restrict__ part,
                                                           const float* __restrict__ xaux) {
    constexpr int PG = mvs_pg<NC>();
    constexpr bool MN = T == T_Q4L || T == T_Q5L;
    extern __shared__ uint4 mvs_sm[];
    uint4* sx = mvs_sm;                                       // [PG][NC][32] uint4 (256 halves per group and column)
    float* ss = (float*)(sx + PG * NC * 32);                  // [PG][NC][32] sums of 8 (Q4L/Q5L)
    float* si = ss + (MN ? PG * NC * 32 : 0);                 // [NC][8] inverse scales of the chunk's super-blocks
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, nch = K / 2048, nsb = K / 256;
    const int c = blockIdx.x % nch, g0 = (blockIdx.x / nch) * (MVS_WARPS * R) + wid * R;
    I4Tab tb;
    if constexpr (T == T_I4L) tb = i4_tab();
    LSRow<T> s[R];
#pragma unroll
    for (int r = 0; r < R; ++r)
        ls_load<T>(W + (size_t)(r0 + min(g0 + r, nr - 1)) * rb + (size_t)c * ls_chunk_bytes<T>(), lane, s[r]);
    for (int i = tid; i < NC * 8; i += MVS_WARPS * 32) si[i] = __ldg(xaux + (i / 8) * nsb + c * 8 + i % 8);
    float dA[R][2], mA[R][2];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if constexpr (MN) {
            const uint32_t D = s[r].q[T == T_Q4L ? 8 : 10];
            const float2 dm = ls_dm(D, lane);
            dA[r][0] = dm.x * (float)(D & 63);
            mA[r][0] = dm.y * (float)((D >> 6) & 63);
            dA[r][1] = dm.x * (float)((D >> 12) & 63);
            mA[r][1] = dm.y * (float)((D >> 18) & 63);
        } else if constexpr (T == T_Q6L) {
            dA[r][0] = __half2float(__ushort_as_half((unsigned short)s[r].x));
            dA[r][1] = mA[r][0] = mA[r][1] = 0.f;
        } else {
            const float d = ls_i4_d(s[r].x, lane);
            dA[r][0] = d * (float)((int)(s[r].x & 63) - 32);
            dA[r][1] = d * (float)((int)((s[r].x >> 6) & 63) - 32);
            mA[r][0] = mA[r][1] = 0.f;
        }
    }
    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int cc = 0; cc < NC; ++cc) acc[r][cc] = 0.f;
    // staging: thread (wid, lane) copies the 16-byte pieces j = lane of the (group, column) slots wid, wid + 8, ...
    constexpr int NCP = (PG * NC + MVS_WARPS - 1) / MVS_WARPS;  // slots per warp and phase
    const half* xsrc = xh_g + c * 2048 + lane * 8;
    const float* ssrc = xaux + NC * nsb + c * 256 + lane;
    int xo[NCP], so[NCP];
#pragma unroll
    for (int k = 0; k < NCP; ++k) {
        const int slot = wid + MVS_WARPS * k, g = slot / NC, cc = slot % NC;
        xo[k] = cc * K + g * 256;
        so[k] = cc * (K / 8) + g * 32;
    }
    const int sbl = lane / 4;  // the lane's super-block within the chunk
#pragma unroll
    for (int ph = 0; ph < 8 / PG; ++ph) {
        if (ph) __syncthreads();  // the previous phase's readers are done
#pragma unroll
        for (int k = 0; k < NCP; ++k) {
            const int slot = wid + MVS_WARPS * k;
            if (PG * NC % MVS_WARPS && slot >= PG * NC) break;
            sx[slot * 32 + lane] = __ldg((const uint4*)(xsrc + xo[k] + ph * PG * 256));
            if constexpr (MN) ss[slot * 32 + lane] = __ldg(ssrc + so[k] + ph * PG * 32);
        }
        __syncthreads();
        if constexpr (HP == 1) {
#pragma unroll
        for (int g = 0; g < PG; ++g) {
            const int g8 = ph * PG + g;
            half2 q[R][4];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                uint32_t w0, w1;
                ls_g8<T>(s[r], g8, tb, w0, w1);
                constexpr float QC = T == T_Q5L ? 16.0f : 8.0f;
                hq8(w0, w1, __float2half2_rn(1024.0f + (MN ? QC : ls_off<T>())), q[r]);
            }
#pragma unroll
            for (int cc = 0; cc < NC; ++cc) {
                const uint4 v = sx[(g * NC + cc) * 32 + lane];
                const half2 xh[1][4] = {{u2h2(v.x), u2h2(v.y), u2h2(v.z), u2h2(v.w)}};
                const float xi = si[cc * 8 + sbl];
                const float xs8 = MN ? ss[(g * NC + cc) * 32 + lane] : 0.f;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    float sq[1];
                    hdot8<1>(q[r], xh, sq);
                    if constexpr (MN) {
                        constexpr float QC = T == T_Q5L ? 16.0f : 8.0f;
                        const float d1 = dA[r][g8 / 4], m1 = mA[r][g8 / 4];
                        acc[r][cc] += (d1 * xi) * sq[0] + (QC * d1 - m1) * xs8;
                    } else {
                        const float d = T == T_Q6L ? dA[r][0] * (float)(int8_t)(s[r].q[12] >> (8 * (g8 / 2))) : dA[r][g8 / 4];
                        acc[r][cc] = fmaf(d * xi, sq[0], acc[r][cc]);
                    }
                }
            }
        }
        } else {
        // HP = 2 (NEO_MVS_H16, default; 0 gives HP = 1, bit-identical to k_ls_mvw): two 8-value groups per fp16 partial, 16 products per half2 (8 per
        // half) before the fp32 conversion. The pair shares its scale (Q4L/Q5L/I4L: per 32 values; Q6L: per 16).
        // Bounds per half: 8 |q x| < 8 x 128 x 64 = 65536 only for I4L's extreme |q| = 127 (8128 x 8 = 65024 < 65504).
#pragma unroll
        for (int g = 0; g < PG; g += 2) {
            const int g8 = ph * PG + g;
            half2 q[R][8];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint32_t w0, w1;
                    ls_g8<T>(s[r], g8 + h, tb, w0, w1);
                    constexpr float QC = T == T_Q5L ? 16.0f : 8.0f;
                    half2 qq[4];
                    hq8(w0, w1, __float2half2_rn(1024.0f + (MN ? QC : ls_off<T>())), qq);
#pragma unroll
                    for (int k = 0; k < 4; ++k) q[r][4 * h + k] = qq[k];
                }
#pragma unroll
            for (int cc = 0; cc < NC; ++cc) {
                const uint4 va = sx[(g * NC + cc) * 32 + lane], vb = sx[((g + 1) * NC + cc) * 32 + lane];
                const half2 xh[8] = {u2h2(va.x), u2h2(va.y), u2h2(va.z), u2h2(va.w), u2h2(vb.x), u2h2(vb.y), u2h2(vb.z), u2h2(vb.w)};
                const float xi = si[cc * 8 + sbl];
                const float xs16 = MN ? ss[(g * NC + cc) * 32 + lane] + ss[((g + 1) * NC + cc) * 32 + lane] : 0.f;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    half2 a = __hmul2(q[r][0], xh[0]);
#pragma unroll
                    for (int k = 1; k < 8; ++k) a = __hfma2(q[r][k], xh[k], a);
                    const float sq = __low2float(a) + __high2float(a);
                    if constexpr (MN) {
                        constexpr float QC = T == T_Q5L ? 16.0f : 8.0f;
                        const float d1 = dA[r][g8 / 4], m1 = mA[r][g8 / 4];
                        acc[r][cc] += (d1 * xi) * sq + (QC * d1 - m1) * xs16;
                    } else {
                        const float d = T == T_Q6L ? dA[r][0] * (float)(int8_t)(s[r].q[12] >> (8 * (g8 / 2))) : dA[r][g8 / 4];
                        acc[r][cc] = fmaf(d * xi, sq, acc[r][cc]);
                    }
                }
            }
        }
        }
    }
    float flat[R * NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int cc = 0; cc < NC; ++cc) flat[r * NC + cc] = acc[r][cc];
    auto out = [&](int k, float v) {
        const int r = k / NC, cc = k % NC, row = g0 + r;
        if (row < nr) {
            if (nch > 1) {
                part[((size_t)c * NC + cc) * nr + row] = v;
            } else {
                float* dst = y + (size_t)cc * ldy + r0 + row;
                *dst = mode ? *dst + v : v;
            }
        }
    };
    rs_group<0, R * NC, R * NC>(flat, lane, out);
}

// k_ls_mvs (HP = 2) for K = 2048*NCH and up to 8 columns, with blocks that stay: k_ls_mvs stages the columns again for every 16 rows; here a block
// stages them once and its warps go through the rows in turn, the next ones asked for before the current ones are used. The same
// products, partial sums and lanes' sums: the same bits. NCH=2 handles a 2048-value chunk per block (K=4096) and writes partial sums.
template <int T, int NC, int R, int NW, int MINB, int NCH = 1>
__global__ void __launch_bounds__(NW * 32, MINB) k_ls_mvp(const uint8_t* __restrict__ W, size_t rb, int r0, int nr, const half* __restrict__ xh_g,
                                                                    float* __restrict__ y, int ldy, int mode, const float* __restrict__ xaux,
                                                                    float* __restrict__ part) {
    constexpr bool MN = T == T_Q4L || T == T_Q5L;
    constexpr int K = 2048 * NCH, NSB = 8 * NCH;
    __shared__ uint4 sx[8 * NC][32];
    __shared__ float ss[MN ? 8 * NC : 1][32], si[NC][8];
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    I4Tab tb;
    if constexpr (T == T_I4L) tb = i4_tab();
    const int nb = gridDim.x / NCH, ck = blockIdx.x % NCH, bid = blockIdx.x / NCH;
    const int step = NW * nb * R;
    int g0 = (wid * nb + bid) * R;
    LSRow<T> s[R];
    auto fetch = [&](int g) {
#pragma unroll
        for (int r = 0; r < R; ++r) ls_load<T>(W + (size_t)ck * ls_chunk_bytes<T>() + (size_t)(r0 + min(g + r, nr - 1)) * rb, lane, s[r]);
    };
    if (g0 < nr) fetch(g0);
    for (int k = wid; k < 8 * NC; k += NW) {  // group k / NC of column k % NC
        const int g = k / NC, cc = k % NC;
        sx[k][lane] = __ldg((const uint4*)(xh_g + (size_t)cc * K + ck * 2048 + g * 256 + lane * 8));
        if constexpr (MN) ss[k][lane] = __ldg(xaux + NC * NSB + (size_t)cc * (K / 8) + ck * 256 + g * 32 + lane);
    }
    if (tid < NC * 8) si[tid / 8][tid % 8] = __ldg(xaux + (tid / 8) * NSB + ck * 8 + tid % 8);
    __syncthreads();
    const int sbl = lane / 4;
    while (g0 < nr) {
        LSRow<T> c[R];
#pragma unroll
        for (int r = 0; r < R; ++r) c[r] = s[r];
        const int at = g0;
        g0 += step;
        if (g0 < nr) fetch(g0);
        float dA[R][2], mA[R][2];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if constexpr (MN) {
                const uint32_t D = c[r].q[T == T_Q4L ? 8 : 10];
                const float2 dm = ls_dm(D, lane);
                dA[r][0] = dm.x * (float)(D & 63);
                mA[r][0] = dm.y * (float)((D >> 6) & 63);
                dA[r][1] = dm.x * (float)((D >> 12) & 63);
                mA[r][1] = dm.y * (float)((D >> 18) & 63);
            } else if constexpr (T == T_Q6L) {
                dA[r][0] = __half2float(__ushort_as_half((unsigned short)c[r].x));
                dA[r][1] = mA[r][0] = mA[r][1] = 0.f;
            } else {
                const float d = ls_i4_d(c[r].x, lane);
                dA[r][0] = d * (float)((int)(c[r].x & 63) - 32);
                dA[r][1] = d * (float)((int)((c[r].x >> 6) & 63) - 32);
                mA[r][0] = mA[r][1] = 0.f;
            }
        }
        float flat[R * NC];
#pragma unroll
        for (int k = 0; k < R * NC; ++k) flat[k] = 0.f;
#pragma unroll
        for (int g8 = 0; g8 < 8; g8 += 2) {
            half2 q[R][8];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint32_t w0, w1;
                    ls_g8<T>(c[r], g8 + h, tb, w0, w1);
                    constexpr float QC = T == T_Q5L ? 16.0f : 8.0f;
                    half2 qq[4];
                    hq8(w0, w1, __float2half2_rn(1024.0f + (MN ? QC : ls_off<T>())), qq);
#pragma unroll
                    for (int k = 0; k < 4; ++k) q[r][4 * h + k] = qq[k];
                }
#pragma unroll
            for (int cc = 0; cc < NC; ++cc) {
                const uint4 va = sx[g8 * NC + cc][lane], vb = sx[(g8 + 1) * NC + cc][lane];
                const half2 xh[8] = {u2h2(va.x), u2h2(va.y), u2h2(va.z), u2h2(va.w), u2h2(vb.x), u2h2(vb.y), u2h2(vb.z), u2h2(vb.w)};
                const float xi = si[cc][sbl];
                const float xs16 = MN ? ss[MN ? g8 * NC + cc : 0][lane] + ss[MN ? (g8 + 1) * NC + cc : 0][lane] : 0.f;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    float& acc = flat[r * NC + cc];
                    half2 a = __hmul2(q[r][0], xh[0]);
#pragma unroll
                    for (int k = 1; k < 8; ++k) a = __hfma2(q[r][k], xh[k], a);
                    const float sq = __low2float(a) + __high2float(a);
                    if constexpr (MN) {
                        constexpr float QC = T == T_Q5L ? 16.0f : 8.0f;
                        const float d1 = dA[r][g8 / 4], m1 = mA[r][g8 / 4];
                        acc += (d1 * xi) * sq + (QC * d1 - m1) * xs16;
                    } else {
                        const float d = T == T_Q6L ? dA[r][0] * (float)(int8_t)(c[r].q[12] >> (8 * (g8 / 2))) : dA[r][g8 / 4];
                        acc = fmaf(d * xi, sq, acc);
                    }
                }
            }
        }
        auto out = [&](int k, float v) {
            const int row = at + k / NC;
            if (row < nr) {
                const int cc = k % NC;
                if constexpr (NCH == 1) {
                    float* dst = y + (size_t)cc * ldy + r0 + row;
                    *dst = mode ? *dst + v : v;
                } else {
                    part[((size_t)ck * NC + cc) * nr + row] = v;
                }
            }
        };
        rs_group<0, R * NC, R * NC>(flat, lane, out);
    }
}

#include "lswin.cuh"

// NEO_MVS_9: windows of 9 in one 9-column pass (half2 for all 9, like 10-16); 0: 8 columns + the 9th on the fp32
// single-column kernel, as in 0.7.0
static bool mvs9() {
    static const bool on = env_int("NEO_MVS_9", 1) != 0;
    return on;
}
template <int T>
void launch_ls(const DW& W, int64_t r0, int64_t nr, const float* x, float* y, int nc, int ldy, int mode,
               cudaStream_t st) {
    // one lookup of this model's scratch for the whole call: the macros below are thread-local reads, and in a dlopen'd
    // library each one is a __tls_get_addr call. This runs once per weight matrix per token, so they add up.
    Scratch& S = scratch();
    const int K = (int)W.K, nch = K / 2048, nsb = K / 256;
    if (K % 2048) throw std::runtime_error("ls matvec: K must be a multiple of 2048");
    static const int win = env_int("NEO_LS_WIN", 3);  // two cards: windows from this many tokens on (0: never); not the output matrix
    if (win && S.pair && K == 2048 && nr >= 1024 && nr <= 16384 && nc >= (S.exact ? 2 : win) && nc <= 16 && S.hct_nsm >= 4) {
        if ((size_t)4 * nc * nr > S.part_n) {
            if (S.part) gpu_free(S.part);
            S.part_n = std::max((size_t)1 << 20, (size_t)4 * nc * nr);
            S.part = (float*)gpu_alloc(S.part_n * 4, "split-K sums (decode)");
        }
        const dim3 grid(S.hct_nsm / 4 * 4);
        const uint8_t* const d = W.d + (size_t)r0 * W.row_bytes;
#define LW(n) k_ls_win<T, n><<<grid, LW_NW * 32, 0, st>>>(d, W.row_bytes, (int)nr, x, S.part, nc)
        if (nc <= 4) LW(4);
        else if (nc <= 8) LW(8);
        else if (nc <= 12) LW(12);
        else LW(16);
#undef LW
        CK(cudaGetLastError());
        reduce(S, 4, nc, (int)nr, y, ldy, (int)r0, mode, st);
        return;
    }
    if (nch > 1 && (size_t)nch * nc * nr > S.part_n) {
        if (S.part) gpu_free(S.part);
        S.part_n = std::max((size_t)1 << 20, (size_t)nch * nc * nr);
        S.part = (float*)gpu_alloc(S.part_n * 4, "split-K sums (decode)");
    }
    static const int blocks = env_int("NEO_LS_BLOCKS", LS_BLOCKS);
    // windows keep k_reduce: their finish (up to R x NC outputs x P parts in one lane) measured slower (edits -15%)
    int* cnt = nch > 1 && nc == 1 ? sk_cnt(nr) : nullptr;
    static const int h2_on = env_int("NEO_HALF2", 1), h2_minc = env_int("NEO_HALF2_MINC", 2);
    static const int mvs_on = env_int("NEO_LS_MVS", 1);
    const bool hx = nc > 1 && h2_on && nc >= h2_minc && K <= H2_MAXK && S.mv_xhl;
    if (nc > 8 && !(hx && mvs_on)) {  // the 8-column kernels in parts (as mm() did before 16-column windows)
        for (int c0 = 0; c0 < nc; c0 += 8)
            launch_ls<T>(W, r0, nr, x + (size_t)c0 * K, y + (size_t)c0 * ldy, std::min(8, nc - c0), ldy, mode, st);
        return;
    }
    if (nc == 1) {
        k_ls_mv1<T><<<blocks, 128, 0, st>>>(W.d, W.row_bytes, K, (int)r0, (int)nr, x, y, mode, S.part, cnt);
    } else if (hx && mvs_on && nc == 9 && !mvs9()) {  // 8 + 1: the 9th column on the fp32 single-column kernel (0.7.0)
        launch_ls<T>(W, r0, nr, x, y, 8, ldy, mode, st);
        launch_ls<T>(W, r0, nr, x + (size_t)8 * K, y + (size_t)8 * ldy, 1, ldy, mode, st);
        return;
    } else if (hx && mvs_on) {
        k_x_to_h_ls<<<dim3((unsigned)nsb, (unsigned)nc), 32, 0, st>>>(x, K, nc, S.mv_xhl, S.mv_xauxl);
        static const int r_env = env_int("NEO_MVS_R", 0);
        static const bool h16 = env_int("NEO_MVS_H16", 1) != 0;  // 16-product fp16 partials (gated: path_kl, needles, temperature 1)
        // rows per warp: R x NC accumulators. Only what a default setting uses is compiled, the code lies in the card's memory: 1 for 16 columns, 4 up
        // to 8, else 2; NEO_MVS_H16=0 always takes 2. NEO_MVS_R (tests) picks 2 or 4 among those. The results do not depend on it
        int R = r_env == 2 || (r_env == 4 && nc <= 8) ? r_env : mvs_rows(nc, (long)nr);
        if (!h16) R = 2;
        else if (nc == 16) R = 1;
        else if (R == 1) R = 2;
        const unsigned grid = (unsigned)(((nr + MVS_WARPS * R - 1) / (MVS_WARPS * R)) * nch);
        static const int stay = env_int("NEO_MVP", 1);  // 0: k_ls_mvs, as in 1.1
        if (stay && h16 && !r_env && nch == 1 && nc <= 8) {  // one block an SM: measured with bench_mvw
            const int sm = S.hct_nsm ? S.hct_nsm : 56;
            if (nc <= 4) {
#define P(n) case n: k_ls_mvp<T, n, 1, 16, 1, 1><<<sm, 16 * 32, 0, st>>>(W.d, W.row_bytes, (int)r0, (int)nr, S.mv_xhl, y, ldy, mode, S.mv_xauxl, nullptr); break;
                switch (nc) { P(2) P(3) P(4) }
#undef P
            } else {
#define P(n) case n: k_ls_mvp<T, n, 2, 16, 1, 1><<<sm, 16 * 32, 0, st>>>(W.d, W.row_bytes, (int)r0, (int)nr, S.mv_xhl, y, ldy, mode, S.mv_xauxl, nullptr); break;
                switch (nc) { P(5) P(6) P(7) P(8) }
#undef P
            }
            return;
        }
        // K=4096: one 2048-value chunk per block, one block an SM; chunk sums go through S.part and k_reduce in chunk order
        if (stay && h16 && !r_env && nch == 2 && nc <= 8) {
            const int sm = S.hct_nsm ? S.hct_nsm : 56;
            const unsigned grid = (unsigned)(sm < 2 ? 2 : (sm & ~1));
            if (nc <= 4) {
#define P(n) case n: k_ls_mvp<T, n, 1, 16, 1, 2><<<grid, 16 * 32, 0, st>>>(W.d, W.row_bytes, (int)r0, (int)nr, S.mv_xhl, y, ldy, mode, S.mv_xauxl, S.part); break;
                switch (nc) { P(2) P(3) P(4) }
#undef P
            } else {
#define P(n) case n: k_ls_mvp<T, n, 2, 16, 1, 2><<<grid, 16 * 32, 0, st>>>(W.d, W.row_bytes, (int)r0, (int)nr, S.mv_xhl, y, ldy, mode, S.mv_xauxl, S.part); break;
                switch (nc) { P(5) P(6) P(7) P(8) }
#undef P
            }
            reduce(S, nch, nc, (int)nr, y, ldy, (int)r0, mode, st);
            return;
        }
#define C1(n, r, hp) k_ls_mvs<T, n, r, hp><<<grid, MVS_WARPS * 32, mvs_smem<T, n>(), st>>>(W.d, W.row_bytes, K, (int)r0, (int)nr, S.mv_xhl, y, ldy, mode, S.part, S.mv_xauxl)
#define C(n) case n: if (!h16) C1(n, 2, 1); else if constexpr (n == 16) C1(n, 1, 2); else if (R == 4) C1(n, (n <= 8 ? 4 : 2), 2); else C1(n, 2, 2); break;
        switch (nc) { C(2) C(3) C(4) C(5) C(6) C(7) C(8) C(9) C(10) C(11) C(12) C(13) C(14) C(15) C(16) default: throw std::runtime_error("ls matvec: bad ncols"); }
#undef C
#undef C1
    } else {
        const long units = (nr + 1) / 2 * nch;
        dim3 grid((unsigned)std::min<long>((units + 3) / 4, 4L * LS_BLOCKS));
#define C(n) case n: if (hx) k_ls_mvw<T, n, 2, 1><<<grid, 128, 0, st>>>(W.d, W.row_bytes, K, (int)r0, (int)nr, (const float*)S.mv_xhl, y, ldy, mode, S.part, S.mv_xauxl, cnt); \
                     else k_ls_mvw<T, n, 2, 0><<<grid, 128, 0, st>>>(W.d, W.row_bytes, K, (int)r0, (int)nr, x, y, ldy, mode, S.part, nullptr, cnt); break;
        switch (nc) { C(2) C(3) C(4) C(5) C(6) C(7) C(8) default: throw std::runtime_error("ls matvec: bad ncols"); }
#undef C
    }
    if (nch > 1 && !cnt)
        k_reduce<<<dim3((unsigned)((nr + 255) / 256), (unsigned)nc), 256, 0, st>>>(S.part, nch, nc, (int)nr, y, ldy,
                                                                                (int)r0, mode);
}

template <int T>
void launch_mv(const DW& W, int64_t r0, int64_t nr, const float* x, float* y, int nc, int ldy, int mode,
               const int* ids, int Me, int xdiv,
               cudaStream_t st, int* p_out = nullptr) {
    Scratch& S = scratch();  // one thread-local lookup per call, not per use (see launch_ls)
    if constexpr (ls_type<T>()) {
        if (ids || p_out) throw std::runtime_error("ls matvec: no expert or partial-sum use");
        launch_ls<T>(W, r0, nr, x, y, nc, ldy, mode, st);
        return;
    } else {
    if constexpr (T == T_Q8L) {
        static const int win = env_int("NEO_Q8L_WIN", 3);  // windows from this many tokens on (0: never)
        if (win && nc >= (S.exact ? 2 : win) && nc <= 16 && !ids && !p_out && W.K == 2048 && nr >= 1024 && S.hct_nsm >= 4) {
            const int P = (int)(W.K / 512);
            if ((size_t)P * nc * nr > S.part_n) {
                if (S.part) gpu_free(S.part);
                S.part_n = std::max((size_t)1 << 20, (size_t)P * nc * nr);
                S.part = (float*)gpu_alloc(S.part_n * 4, "split-K sums (decode)");
            }
            const unsigned grid = S.hct_nsm / P * P;
            const uint8_t* const d = W.d + (size_t)r0 * W.row_bytes;
            if (nc <= 4) k_q8l_win<4><<<grid, WIN_NW * 32, 0, st>>>(d, W.row_bytes, (int)W.K, (int)nr, x, S.part, P, nc);
            else if (nc <= 8) k_q8l_win<8><<<grid, WIN_NW * 32, 0, st>>>(d, W.row_bytes, (int)W.K, (int)nr, x, S.part, P, nc);
            else if (nc <= 12) k_q8l_win<12><<<grid, WIN_NW * 32, 0, st>>>(d, W.row_bytes, (int)W.K, (int)nr, x, S.part, P, nc);
            else k_q8l_win<16><<<grid, WIN_NW * 32, 0, st>>>(d, W.row_bytes, (int)W.K, (int)nr, x, S.part, P, nc);
            CK(cudaGetLastError());
            reduce(S, P, nc, (int)nr, y, ldy, (int)r0, mode, st);
            return;
        }
    }
    if (nc > 8) {  // the other layouts take 8 columns per call
        if (ids || p_out) throw std::runtime_error("matvec: more than 8 columns");
        for (int c0 = 0; c0 < nc; c0 += 8)
            launch_mv<T>(W, r0, nr, x + (size_t)c0 * W.K, y + (size_t)c0 * ldy, std::min(8, nc - c0), ldy, mode, ids, Me,
                         xdiv, st, p_out);
        return;
    }
    static const int q8l_mv = env_int("NEO_Q8L_MV", 1);
    if constexpr (T == T_Q8L) {
        if (q8l_mv && nc == 1 && !ids && W.K % 512 == 0) {
            const int nch = (int)(W.K / 512);
            const int CPP = nch % 2 == 0 ? 2 : 1;
            const int P = nch / CPP;
            const int R = nr >= 256 ? 2 : 1;
            if (P > 1 && (size_t)P * nr > S.part_n) {
                if (S.part) gpu_free(S.part);
                S.part_n = std::max((size_t)1 << 20, (size_t)P * nr);
                S.part = (float*)gpu_alloc(S.part_n * 4, "split-K sums (decode)");
            }
            float* yy = y;
            int rr0 = (int)r0;
            if (p_out && P == 1) {
                yy = S.part;
                rr0 = 0;
            }
            const long units = (nr + R - 1) / R * P;
            const unsigned grid = (unsigned)((units + 3) / 4);
            int* cnt = P > 1 && !p_out ? sk_cnt((nr + R - 1) / R) : nullptr;
#define Q8C(r, c) k_q8l_mv1<r, c><<<grid, 128, 0, st>>>(W.d, W.row_bytes, rr0, (int)nr, x, yy, mode, S.part, P, cnt)
            const int sm = S.hct_nsm ? S.hct_nsm : 56;
            if (q8l_stay() && P > 1 && CPP == 2 && nr >= 1024 && !cnt && !p_out && sm % P == 0)
                k_q8l_stay1<2, 2, 16><<<sm, 16 * 32, 0, st>>>(W.d, W.row_bytes, (int)r0, (int)nr, x, S.part, P);
            else
            if (R == 2) { if (CPP == 2) Q8C(2, 2); else Q8C(2, 1); }
            else { if (CPP == 2) Q8C(1, 2); else Q8C(1, 1); }
            if (p_out) *p_out = P;
            else if (P > 1 && !cnt)
                reduce(S, P, 1, (int)nr, y, ldy, (int)r0, mode, st);
            return;
#undef Q8C
        }
    }
    if constexpr (T == T_Q8L) {
        static const int mvn = env_int("NEO_Q8L_MVN", 1);
        if (mvn && nc >= 2 && nc <= 4 && !ids && !p_out && (W.K == 2048 || W.K == 1024 || W.K == 4096) && nr >= 1024) {
            const int P = (int)(W.K / 512);
            if ((size_t)P * nc * nr > S.part_n) {
                if (S.part) gpu_free(S.part);
                S.part_n = std::max((size_t)1 << 20, (size_t)P * nc * nr);
                S.part = (float*)gpu_alloc(S.part_n * 4, "split-K sums (decode)");
            }
            constexpr int R = 4;  // 8: no faster
            const unsigned grid = (unsigned)(((nr + R - 1) / R * P + 3) / 4);
            const int sm = S.hct_nsm ? S.hct_nsm : 56;
            if (q8l_stay() && nc == 2 && sm % P == 0) {
                k_q8l_stay<2, 2, 16><<<sm, 16 * 32, 0, st>>>(W.d, W.row_bytes, (int)W.K, (int)r0, (int)nr, x, S.part, P);
                reduce(S, P, nc, (int)nr, y, ldy, (int)r0, mode, st);
                CK(cudaGetLastError());
                return;
            }
#define C(n, r) case n: k_q8l_mvn<n, r><<<grid, 128, 0, st>>>(W.d, W.row_bytes, (int)W.K, (int)r0, (int)nr, x, S.part, P); break;
            switch (nc) { C(2, 4) C(3, 4) C(4, 4) }
#undef C
            reduce(S, P, nc, (int)nr, y, ldy, (int)r0, mode, st);
            CK(cudaGetLastError());
            return;
        }
    }
    static const int staged = env_int("NEO_MV_STAGED", 1);
    if (staged && W.row_bytes % 4 == 0 && ((uintptr_t)W.d & 3) == 0) {
        const int nsb = (int)(W.K / 256);
        static const int r_force = env_int("NEO_MV_R", 0);
        int R = nr >= 8192 ? 4 : (nr >= 2048 ? 2 : 1);
        if (r_force) R = std::min(R, r_force);
        static const int r_wide = env_int("NEO_MV_RWIDE", 4);
        if (nc > 4) R = std::min(R, r_wide);
        const int64_t warps = (nr + R - 1) / R;
        int P = 1;
        if (warps < 2048 && nsb >= 8) P = std::min(nsb / 4, (int)((2048 + warps - 1) / warps));
        P = std::max(1, std::min(P, 8));
        if (P > 1 && (size_t)P * nc * nr > S.part_n) {
            if (S.part) gpu_free(S.part);
            S.part_n = std::max((size_t)1 << 20, (size_t)P * nc * nr);
            S.part = (float*)gpu_alloc(S.part_n * 4, "split-K sums (decode)");
        }
        if (p_out && P == 1) {
            y = S.part;
            ldy = (int)nr;
        }
        const long nunits = warps * P;
        int* cnt = P > 1 && !p_out && nc == 1 ? sk_cnt(warps) : nullptr;
        static const int max_blocks = env_int("NEO_MV_BLOCKS", 224);
        // short rows: every row group its own warp (a persistent loop never fills its pipeline on 1-2 super-blocks)
        const long cap = W.K <= 512 ? (1L << 30) : max_blocks;
        dim3 grid((unsigned)std::min<long>((nunits + SWPB - 1) / SWPB, cap));
        static const int xs_on = env_int("NEO_MV_XSM", 0);
        const size_t xbytes = (size_t)nc * W.K * 4;
        const int xsm = xs_on && !ids && xbytes <= 20480 ? 1 : 0;
        static const int h2_on = env_int("NEO_HALF2", 1), h2_minc = env_int("NEO_HALF2_MINC", 2);
        if constexpr (h2_type<T>()) {
            if (h2_on && nc >= h2_minc && !ids && nc <= H2_MAXC && W.K <= H2_MAXK && S.mv_xh) {
                k_x_to_h<<<dim3((unsigned)nsb, (unsigned)nc), 32, 0, st>>>(x, (int)W.K, nc, S.mv_xh, S.mv_xaux);
#define C(n, r) case n: k_matvec_p<T, n, r, 1><<<grid, SWPB * 32, 0, st>>>(W.d, W.row_bytes, (int)W.K, (int)r0, (int)nr, (const float*)S.mv_xh, y, ldy, mode, S.part, P, nullptr, 1, 1, 0, S.mv_xaux, cnt); break;
                if (R == 4) {
                    switch (nc) { C(1, 4) C(2, 4) C(3, 4) C(4, 4) C(5, 4) C(6, 4) C(7, 4) C(8, 4) default: throw std::runtime_error("matvec: bad ncols"); }
                } else if (R == 2) {
                    switch (nc) { C(1, 2) C(2, 2) C(3, 2) C(4, 2) C(5, 2) C(6, 2) C(7, 2) C(8, 2) default: throw std::runtime_error("matvec: bad ncols"); }
                } else {
                    switch (nc) { C(1, 1) C(2, 1) C(3, 1) C(4, 1) C(5, 1) C(6, 1) C(7, 1) C(8, 1) default: throw std::runtime_error("matvec: bad ncols"); }
                }
#undef C
                if (p_out) {
                    *p_out = P;
                } else if (P > 1 && !cnt)
                    reduce(S, P, nc, (int)nr, y, ldy, (int)r0, mode, st);
                return;
            }
        }
#define C(n, r) case n: k_matvec_p<T, n, r><<<grid, SWPB * 32, xsm ? xbytes : 0, st>>>(W.d, W.row_bytes, (int)W.K, (int)r0, (int)nr, x, y, ldy, mode, S.part, P, ids, Me, xdiv, xsm, nullptr, cnt); break;
        if (R == 4) {
            switch (nc) { C(1, 4) C(2, 4) C(3, 4) C(4, 4) C(5, 4) C(6, 4) C(7, 4) C(8, 4) default: throw std::runtime_error("matvec: bad ncols"); }
        } else if (R == 2) {
            switch (nc) { C(1, 2) C(2, 2) C(3, 2) C(4, 2) C(5, 2) C(6, 2) C(7, 2) C(8, 2) default: throw std::runtime_error("matvec: bad ncols"); }
        } else {
            switch (nc) { C(1, 1) C(2, 1) C(3, 1) C(4, 1) C(5, 1) C(6, 1) C(7, 1) C(8, 1) default: throw std::runtime_error("matvec: bad ncols"); }
        }
#undef C
        if (p_out) {
            *p_out = P;  // the caller reads the partial sums from S.part
        } else if (P > 1 && !cnt)
            reduce(S, P, nc, (int)nr, y, ldy, (int)r0, mode, st);
        return;
    }
    dim3 grid((unsigned)((nr + WPB - 1) / WPB));
    switch (nc) {
#define C(n) case n: k_matvec<T, n><<<grid, WPB * 32, 0, st>>>(W.d, W.row_bytes, (int)W.K, (int)r0, (int)nr, x, y, ldy, mode); break;
        C(1) C(2) C(3) C(4) C(5) C(6) C(7) C(8)
#undef C
        default: throw std::runtime_error("matvec: ncols must be 1..8");
    }
    }
}

}  // namespace

#define NEO_TYPE_SWITCH(t, F, ...)                                                              \
    switch (t) {                                                                                 \
        case T_F32: F<T_F32>(__VA_ARGS__); break;                                                \
        case T_F16: F<T_F16>(__VA_ARGS__); break;                                                \
        case T_BF16: F<T_BF16>(__VA_ARGS__); break;                                              \
        case T_Q8_0: F<T_Q8_0>(__VA_ARGS__); break;                                              \
        case T_Q4_K: F<T_Q4_K>(__VA_ARGS__); break;                                              \
        case T_Q5_K: F<T_Q5_K>(__VA_ARGS__); break;                                              \
        case T_Q6_K: F<T_Q6_K>(__VA_ARGS__); break;                                              \
        case T_IQ2_XXS: F<T_IQ2_XXS>(__VA_ARGS__); break;                                        \
        case T_IQ2_XS: F<T_IQ2_XS>(__VA_ARGS__); break;                                          \
        case T_IQ2_S: F<T_IQ2_S>(__VA_ARGS__); break;                                            \
        case T_IQ3_XXS: F<T_IQ3_XXS>(__VA_ARGS__); break;                                        \
        case T_IQ3_S: F<T_IQ3_S>(__VA_ARGS__); break;                                            \
        case T_IQ4_XS: F<T_IQ4_XS>(__VA_ARGS__); break;                                          \
        case T_IQ1_M: F<T_IQ1_M>(__VA_ARGS__); break;                                            \
        case T_Q4L:   F<T_Q4L>  (__VA_ARGS__); break;                                            \
        case T_Q5L:   F<T_Q5L>  (__VA_ARGS__); break;                                            \
        case T_Q6L:   F<T_Q6L>  (__VA_ARGS__); break;                                            \
        case T_I4L:   F<T_I4L>  (__VA_ARGS__); break;                                            \
        case T_Q8L: F<T_Q8L>(__VA_ARGS__); break;                                                \
        default: throw std::runtime_error(fmt("unsupported weight type %u", (unsigned)t));       \
    }

void matvec_rows(const DW& W, int64_t r0, int64_t nr, const float* x, float* y, int ncols, int ldy, int mode,
                 cudaStream_t st) {
    if (W.K % 256) throw std::runtime_error("matvec: K must be a multiple of 256");
    NEO_TYPE_SWITCH(W.type, launch_mv, W, r0, nr, x, y, ncols, ldy, mode, nullptr, 1, 1, st);
    CK(cudaGetLastError());
}

void matvec(const DW& W, const float* x, float* y, int ncols, int ldy, int mode, cudaStream_t st) {
    matvec_rows(W, 0, W.M * W.E, x, y, ncols, ldy, mode, st);
}
int matvec_max_cols() { return 16; }

namespace {
template <int T>
void launch_dq(const DW& W, int64_t r0, int64_t nr, float* out, cudaStream_t st) {
    dim3 grid((unsigned)((W.K / 256 + WPB - 1) / WPB), (unsigned)nr);
    k_dequant<T><<<grid, WPB * 32, 0, st>>>(W.d, W.row_bytes, (int)W.K, (int)r0, out);
}
}  // namespace

void dequant_rows(const DW& W, int64_t r0, int64_t nr, float* out, cudaStream_t st) {
    if (W.K % 256) throw std::runtime_error("dequant: K must be a multiple of 256");
    NEO_TYPE_SWITCH(W.type, launch_dq, W, r0, nr, out, st);
    CK(cudaGetLastError());
}

}  // namespace neo

namespace neo {

// y[slot*M + r] = W_{ids[slot]}[r] . x[slot / xdiv] for slot < nslots (expert rows through the routing table)
void matvec_experts(const DW& W, const int* ids, int nslots, const float* x, int xdiv, float* y, cudaStream_t st) {
    if (W.K % 256) throw std::runtime_error("matvec: K must be a multiple of 256");
    const int64_t nr = (int64_t)nslots * W.M;
    NEO_TYPE_SWITCH(W.type, launch_mv, W, 0, nr, x, y, 1, (int)nr, 0, ids, (int)W.M, xdiv, st);
    CK(cudaGetLastError());
}

}  // namespace neo

namespace neo {
size_t matvec_vram() {
    const size_t a = (size_t)H2_MAXC * H2_MAXK * 2, b = (size_t)H2_MAXC * (H2_MAXK / 256 + H2_MAXK / 8) * 4;
    const size_t al = (size_t)LS_MAXC * H2_MAXK * 2, bl = (size_t)LS_MAXC * (H2_MAXK / 256 + H2_MAXK / 8) * 4;
    return gpu_round(a) + gpu_round(b) + gpu_round(al) + gpu_round(bl) + gpu_round((size_t)4 << 20) + gpu_round((size_t)CNT_N * 4);
}
void matvec_init() {
    Scratch& s = scratch();
    if (!s.mv_xh) {
        s.mv_xh = (half*)gpu_alloc((size_t)H2_MAXC * H2_MAXK * 2, "decode scratch");
        s.mv_xaux = (float*)gpu_alloc((size_t)H2_MAXC * (H2_MAXK / 256 + H2_MAXK / 8) * 4, "decode scratch");
        s.mv_xhl = (half*)gpu_alloc((size_t)LS_MAXC * H2_MAXK * 2, "decode scratch");
        s.mv_xauxl = (float*)gpu_alloc((size_t)LS_MAXC * (H2_MAXK / 256 + H2_MAXK / 8) * 4, "decode scratch");
    }
    if (!s.part) {
        s.part_n = (size_t)1 << 20;  // the largest use is 8 parts x 8 columns x 8,192 rows
        s.part = (float*)gpu_alloc(s.part_n * 4, "split-K sums (decode)");
    }
    if (!s.cnt) {
        s.cnt = (int*)gpu_alloc((size_t)CNT_N * 4, "decode scratch");
        CK(cudaMemset(s.cnt, 0, (size_t)CNT_N * 4));
    }
}
}  // namespace neo

namespace neo {
// W x into split-K partial sums: returns the part count P; part p of column c, row r at part[(p*ncols + c)*M + r]
int matvec_partials(const DW& W, const float* x, int ncols, const float** part, cudaStream_t st) {
    if (W.K % 256) throw std::runtime_error("matvec: K must be a multiple of 256");
    int P = 1;
    NEO_TYPE_SWITCH(W.type, launch_mv, W, 0, W.M, x, nullptr, ncols, (int)W.M, 0, nullptr, 1, 1, st, &P);
    CK(cudaGetLastError());
    *part = scratch().part;
    return P;
}
}  // namespace neo

namespace neo {
namespace {
template <int LT>
void ls_pack_launch(const uint8_t* src, uint8_t* dst, int64_t K, int64_t M, cudaStream_t st) {
    const long n = (long)M * (K / 64);
    k_ls_pack<LT><<<(unsigned)((n + 255) / 256), 256, 0, st>>>(src, dst, (int)K, (long)M);
}
}  // namespace

// Re-arranges W (type Q4_K/Q5_K/Q6_K/IQ4_XS, K % 2048 == 0) in place into its lane-sliced type and checks that the
// first and last 32 rows dequantize to the same floats bit for bit. Returns the new type.
__global__ void k_ls_denorm_test(float* out) {
    // a quant field read as a denormal times a scaled activation, as in ls_dot1: must be 13 * 1.5 * 2^-49 exactly
    volatile uint32_t bits = 13u;
    volatile float xs = 1.5f * 0x1p100f;
    out[0] = fmaf(__uint_as_float(bits), xs, 0.f) * 0x1p49f;
}

uint32_t ls_repack(uint32_t type, uint8_t* d, int64_t K, int64_t M, cudaStream_t st) {
    static bool tested = false;
    if (!tested) {  // the Q4L/Q5L kernels need denormal operands (built with -ftz=false; a flush would zero weights)
        float* dv;
        float hv = 0.f;
        dv = (float*)gpu_tmp(4);
        k_ls_denorm_test<<<1, 1, 0, st>>>(dv);
        CK(cudaMemcpyAsync(&hv, dv, 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        gpu_tmp_free(dv);
        if (hv != 19.5f) throw std::runtime_error(fmt("ls: denormal operands are flushed (got %g); build with -ftz=false", hv));
        tested = true;
    }
    const uint32_t lt = ls_of(type) ? ls_of(type) : q8l_of(type);
    if (!lt || (lt != T_Q8L && K % 2048) || K % 256) throw std::runtime_error("ls_repack: unsupported");
    const size_t rb = row_bytes(type, K);
    const int64_t nck = std::min<int64_t>(M, 32);
    float* a = (float*)gpu_tmp(2 * nck * K * 4);
    float* b = (float*)gpu_tmp(2 * nck * K * 4);
    DW o;
    o.type = type; o.K = K; o.M = M; o.d = d; o.row_bytes = rb;
    dequant_rows(o, 0, nck, a, st);
    dequant_rows(o, M - nck, nck, a + nck * K, st);
    // each row is re-arranged within its own bytes: in slabs through a scratch copy
    const int64_t slab = std::min<int64_t>(M, std::max<int64_t>(1, (int64_t)(LOAD_SLAB / rb)));
    uint8_t* tmp = (uint8_t*)gpu_tmp((size_t)slab * rb);
    for (int64_t r0 = 0; r0 < M; r0 += slab) {
        const int64_t m = std::min(slab, M - r0);
        uint8_t* p = d + (size_t)r0 * rb;
        CK(cudaMemcpyAsync(tmp, p, (size_t)m * rb, cudaMemcpyDeviceToDevice, st));
        switch (lt) {
            case T_Q4L: ls_pack_launch<T_Q4L>(tmp, p, K, m, st); break;
            case T_Q5L: ls_pack_launch<T_Q5L>(tmp, p, K, m, st); break;
            case T_Q6L: ls_pack_launch<T_Q6L>(tmp, p, K, m, st); break;
            case T_Q8L: {
                const long n = (long)m * (K / 256);
                k_q8l_pack<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(tmp, p, (int)K, (long)m);
                break;
            }
            default: ls_pack_launch<T_I4L>(tmp, p, K, m, st); break;
        }
    }
    CK(cudaGetLastError());
    DW l = o;
    l.type = lt; l.d = d;
    dequant_rows(l, 0, nck, b, st);
    dequant_rows(l, M - nck, nck, b + nck * K, st);
    std::vector<uint32_t> ha(2 * nck * K), hb(2 * nck * K);
    CK(cudaMemcpyAsync(ha.data(), a, ha.size() * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaMemcpyAsync(hb.data(), b, hb.size() * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    gpu_tmp_free(tmp);
    gpu_tmp_free(a);
    gpu_tmp_free(b);
    if (memcmp(ha.data(), hb.data(), ha.size() * 4) != 0)
        throw std::runtime_error(fmt("ls_repack: %s rows differ after re-arrangement", qinfo(type).name));
    return lt;
}
bool draft_out(const DW& W, int r0, int nr, int nr_other, const float* x, unsigned long long* words, unsigned tag, int rank, int* tok, float* prob, cudaStream_t st) {
    const int most = 4 * 56, mine = std::min((nr + 3) / 4, most), others = std::min((nr_other + 3) / 4, most);
    if (W.K != 2048 || 3 * most > DO_MAX) return false;
#define DO(T) case T: k_draft_out<T><<<mine, 128, 0, st>>>(W.d + (size_t)r0 * W.row_bytes, W.row_bytes, r0, nr, x, words, tag, rank, others, tok, prob); break;
    switch (W.type) {
        DO(T_Q6L) DO(T_I4L)
        default: return false;
    }
#undef DO
    CK(cudaGetLastError());
    return true;
}
namespace {
#include "rough.cuh"
#include "draft2.cuh"
}
size_t draft2_bytes(int rows) { return (size_t)((rows + 1) / 2) * (512 + 8) + (size_t)rows * 4; }
void draft2_pack(const DW& W, int r0, int nr, const int* id, uint8_t* mem, cudaStream_t st) {  // the copy of rows [r0, r0 + nr)
    const int step = 8192;
    const size_t np = (nr + 1) / 2;
    CK(cudaMemcpy(mem + np * 520, id, (size_t)nr * 4, cudaMemcpyHostToDevice));
#define DP(T) case T: for (int a = 0; a < nr; a += step) k_draft2_pack<T><<<std::min(step, nr - a), 64, 0, st>>>(W.d + (size_t)r0 * W.row_bytes, W.row_bytes, a, nr, (uint4*)mem, (float2*)(mem + np * 512)); break;
    switch (W.type) { DP(T_Q6L) DP(T_I4L) }
#undef DP
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(st));
}
size_t draft2_tail_bytes(int n) { return (size_t)((n + 3) / 4) * (512 + 16) + (size_t)n * 4; }
void draft2_tail_pack(const DW& W, const int* id, int n, uint8_t* mem, cudaStream_t st) {
    const size_t nq = (n + 3) / 4;
    int* const d = (int*)(mem + nq * 528);
    CK(cudaMemcpy(d, id, (size_t)n * 4, cudaMemcpyHostToDevice));
    const int step = 8192;
#define DP(T) case T: for (int a = 0; a < n; a += step) k_draft2_pack_t<T><<<std::min(step, n - a), 64, 0, st>>>(W.d, W.row_bytes, a, d, n, (uint4*)mem, (float4*)(mem + nq * 512)); break;
    switch (W.type) { DP(T_Q6L) DP(T_I4L) }
#undef DP
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(st));
}
bool draft_out2(const DW& W, const uint8_t* copy, int r0, int nr, int nr_other, const float* x, unsigned long long* words, unsigned tag, int rank, int* tok, float* prob, cudaStream_t st, const uint8_t* tail, const DW* all, int nt, int first,
                const DraftDraw& dd) {
    DraftTail dt;
    if (tail) {
        const size_t nq = (nt + 3) / 4;
        dt.P = (const uint4*)tail, dt.sc = (const float4*)(tail + nq * 512), dt.id = (const int*)(tail + nq * 528), dt.W = all->d, dt.n = nt, dt.first = first;
    }
    if (W.K != 2048 || !copy || 3 * D2_B > DO_MAX || std::min(nr, nr_other) < D2_B * D2_W) return false;
    const size_t np = (nr + 1) / 2;
    const int* const id = (const int*)(copy + np * 520);
#define D2A(T, D) k_draft2<T, D><<<D2_B, D2_W * 32, 0, st>>>((const uint4*)copy, (const float2*)(copy + np * 512), W.d + (size_t)r0 * W.row_bytes, W.row_bytes, r0, nr, x, words, tag, rank, D2_B, tok, prob, dt, id, dd)
#define D2(T) case T: if (dd.it > 0.f) D2A(T, true); else D2A(T, false); break;
    switch (W.type) {
        D2(T_Q6L) D2(T_I4L)
        default: return false;
    }
#undef D2
#undef D2A
    CK(cudaGetLastError());
    return true;
}
size_t rough_bytes(int V) { return (size_t)((V / 2 + 32 + 31) / 32) * 32 * RO_REC + RO_WORDS * 8 + (size_t)8 * 2048 * 4; }
bool rough_fits(uint32_t type, int64_t K) { return K == 2048 && (type == T_Q6L || type == T_I4L); }
// the 2-bit copy of rows [r0, r0 + nr) of the output matrix
void rough_pack(const DW& W, int r0, int nr, Rough& R, uint8_t* mem, cudaStream_t st) {
    const size_t rows = (size_t)(nr + 31) / 32 * 32;
    if (nr > RO_B * RO_G * 32) return;
    R.P = mem, R.se = (float*)(mem + rows * RO_ROW), R.own = (unsigned long long*)(mem + rows * RO_REC), R.x = (float*)(R.own + RO_WORDS), R.r0 = r0, R.nr = nr;
    CK(cudaMemsetAsync(R.P, 0, rows * RO_REC + RO_WORDS * 8, st));
    const uint8_t* d = W.d + (size_t)r0 * W.row_bytes;
    if (W.type == T_Q6L) k_rough_pack<T_Q6L><<<nr, 64, 0, st>>>(d, W.row_bytes, nr, (uint4*)R.P, (float4*)R.se, (uint4*)(R.se + 4 * rows));
    else k_rough_pack<T_I4L><<<nr, 64, 0, st>>>(d, W.row_bytes, nr, (uint4*)R.P, (float4*)R.se, (uint4*)(R.se + 4 * rows));
    CK(cudaGetLastError());
}
// the best words of T tokens (tok, in system memory, by the first card); R.x keeps their inputs. false: not for this many
bool rough_best(const DW& W, const Rough& R, const float* x, int T, unsigned long long* in, unsigned long long* out, unsigned tag, int rank, int* tok, cudaStream_t st, int first) {
    if (!R.P || T > RO_T) return false;
    x += (size_t)first * 2048, tok += first;
    const uint8_t* d = W.d + (size_t)R.r0 * W.row_bytes;
#define RO(Y, n) case n: k_rough<Y, n><<<RO_B, RO_W * 32, 0, st>>>((const uint4*)R.P, (const float4*)R.se, (const uint4*)(R.se + 4 * ((size_t)(R.nr + 31) / 32 * 32)), d, W.row_bytes, R.nr, R.r0, x, R.own, in, out, tag, rank, tok, R.x + (size_t)first * 2048); break;
    if (W.type == T_Q6L) switch (T) { RO(T_Q6L, 1) RO(T_Q6L, 2) RO(T_Q6L, 3) RO(T_Q6L, 4) RO(T_Q6L, 5) RO(T_Q6L, 6) }
    else switch (T) { RO(T_I4L, 1) RO(T_I4L, 2) RO(T_I4L, 3) RO(T_I4L, 4) RO(T_I4L, 5) RO(T_I4L, 6) }
#undef RO
    CK(cudaGetLastError());
    return true;
}
}  // namespace neo
