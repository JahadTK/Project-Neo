// Project Neo: kernels for everything but the weight products. The math follows llama.cpp's qwen4exp graph
// (src/models/qwen4exp.cpp, delta-net-base.cpp, ggml ops; MIT, commit d264076); comments name the graph step.
#include "mailput.cuh"
#include "ops.h"
#include "duo.h"
#include "mem.h"
#include "gemm.h"
#include "scratch.h"
#include "dequant.cuh"
#include "dot.cuh"
#include "util.h"
#include "mrope.cuh"
#include "idxkey.cuh"
#include "q8l.cuh"
#include "hctail.cuh"
#include "hctail2.cuh"
#include "hcslice2.cuh"
#include "mix.cuh"
#include "gemmh.cuh"
#include "attnc.h"

#include <functional>
#include <cfloat>
#include <vector>

namespace neo {

namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// sum over the block (blockDim.x a multiple of 32, <= 1024); every thread gets the result
__device__ __forceinline__ float block_sum(float v) {
    __shared__ float sh[32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    const int nw = blockDim.x >> 5;
    v = lane < nw ? sh[lane] : 0.f;
    return warp_sum(v);
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

// ---------------------------------------------------------------- hyper-connections

__global__ void k_hc_init(const float* __restrict__ x0, float* __restrict__ res, int n_embd, int hc) {
    const int t = blockIdx.y;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_embd; i += gridDim.x * blockDim.x) {
        const float v = x0[(size_t)t * n_embd + i];
        for (int s = 0; s < hc; ++s) res[((size_t)t * hc + s) * n_embd + i] = v;
    }
}

// grouped RMSNorm over each stream, times the [n_embd, hc] gamma (build_hc_mix: hc_norm)
__global__ void k_hc_norm(const float* __restrict__ res, const float* __restrict__ w, float* __restrict__ xn,
                          int n_embd, float eps) {
    const int ts = blockIdx.x;  // t*hc + s
    const int hc = gridDim.y;   // unused (kept 1)
    (void)hc;
    const float* x = res + (size_t)ts * n_embd;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) ss += x[i] * x[i];
    ss = block_sum(ss);
    const float scale = rsqrtf(ss / n_embd + eps);
    const int s = ts % 4;
    const float* ws = w + (size_t)s * n_embd;
    float* o = xn + (size_t)ts * n_embd;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) o[i] = (x[i] * scale) * ws[i];
}

// lo = silu(li[:n_lo] / hc), inject = li[n_lo:n_lo+hc] / hc
__global__ void k_hc_lo(const float* __restrict__ li, int ld, int n_lo, int hc, int has_inject, float* __restrict__ lo,
                        float* __restrict__ inject) {
    const int t = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const float inv = 1.0f / (float)hc;
    if (j < n_lo) {
        lo[(size_t)t * n_lo + j] = silu(li[(size_t)t * ld + j] * inv);
    } else if (has_inject && j < n_lo + hc) {
        inject[(size_t)t * hc + (j - n_lo)] = li[(size_t)t * ld + j] * inv;
    }
}

// mixed = mean over streams of xn * sigmoid(gate)
__global__ void k_hc_mix(const float* __restrict__ xn, const float* __restrict__ gate, float* __restrict__ mixed,
                         int n_embd, int hc) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    const size_t b = (size_t)t * hc * n_embd + i;
    float acc = xn[b] * sigm(gate[b]);
    for (int s = 1; s < hc; ++s) acc += xn[b + s * n_embd] * sigm(gate[b + s * n_embd]);
    mixed[(size_t)t * n_embd + i] = acc * (1.0f / (float)hc);
}

// res[s] += out * 2*sigmoid(inject[s]) (build_hc_combine)
__global__ void k_hc_post(float* __restrict__ res, const float* __restrict__ out, const float* __restrict__ inject,
                          int n_embd, int hc) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    const float o = out[(size_t)t * n_embd + i];
    for (int s = 0; s < hc; ++s) {
        const float w = sigm(inject[t * hc + s]) * 2.0f;
        res[((size_t)t * hc + s) * n_embd + i] += o * w;
    }
}

// hc_post then hc_norm of the same residual in one launch (decode chain): block (t, s) updates stream s of token t
// and normalizes it. Same expressions and the same 512-thread block sum as k_hc_post + k_hc_norm: bit-identical.
__global__ void __launch_bounds__(512) k_hc_post_norm(float* __restrict__ res, const float* __restrict__ out,
                                                      const float* __restrict__ inject, const float* __restrict__ w,
                                                      float* __restrict__ xn, int n_embd, float eps) {
    const int ts = blockIdx.x, t = ts / 4, s = ts % 4;
    float* x = res + (size_t)ts * n_embd;
    const float* ot = out + (size_t)t * n_embd;
    const float wi = sigm(inject[t * 4 + s]) * 2.0f;
    constexpr int PT = 8;  // n_embd <= 512 * PT
    float v[PT];
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < PT; ++k) {
        const int i = threadIdx.x + 512 * k;
        if (i < n_embd) {
            v[k] = x[i] + ot[i] * wi;
            x[i] = v[k];
            ss += v[k] * v[k];
        }
    }
    ss = block_sum(ss);
    const float scale = rsqrtf(ss / n_embd + eps);
    const float* ws = w + (size_t)s * n_embd;
    float* o = xn + (size_t)ts * n_embd;
#pragma unroll
    for (int k = 0; k < PT; ++k) {
        const int i = threadIdx.x + 512 * k;
        if (i < n_embd) o[i] = (v[k] * scale) * ws[i];
    }
}

// k_hc_post_norm and, in the same pass, what the prompt GEMM's k_xprep makes of its output (gemm.cu): per 256 values the fp16
// activations times a power of two, and its inverse. The same values, without reading xn back. n_embd = 2048. No sums of 16
// values (xs16): the mixer that reads them is Q8L.
template <bool TWO>  // TWO: the block's output is out + out2, the two cards' halves
__global__ void __launch_bounds__(512) k_hc_post_norm_prep(float* __restrict__ res, const float* __restrict__ out,
                                                           const float* __restrict__ inject, const float* __restrict__ w,
                                                           float* __restrict__ xn, __half* __restrict__ xh,
                                                           float* __restrict__ sinv, float eps, const float* __restrict__ out2,
                                                           int lean) {  // lean: of xn only the 4 T scales, for k_hc_mix_prep
    constexpr int E = 2048, PT = E / 512;
    const int ts = blockIdx.x, t = ts / 4, s = ts % 4, tid = threadIdx.x;
    float* x = res + (size_t)ts * E + tid;
    const float* ot = out + (size_t)t * E + tid;
    const float wi = sigm(inject[t * 4 + s]) * 2.0f;
    float v[PT], oi[PT];
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < PT; ++k) v[k] = x[512 * k], oi[k] = ot[512 * k];
    if (TWO) {
        const float* o2 = out2 + (size_t)t * E + tid;
#pragma unroll
        for (int k = 0; k < PT; ++k) oi[k] += o2[512 * k];
    }
#pragma unroll
    for (int k = 0; k < PT; ++k) {
        v[k] = v[k] + oi[k] * wi;
        x[512 * k] = v[k];
        ss += v[k] * v[k];
    }
    ss = block_sum(ss);
    const float scale = rsqrtf(ss / E + eps);
    const float* ws = w + (size_t)s * E + tid;
    float* o = xn + (size_t)ts * E + tid;
    if (lean && !tid) xn[ts] = scale;
    __shared__ float sm[PT][16];
    const int lane = tid & 31, hw = tid >> 8;  // a 256-value block: one of PT, threads 0-255 or 256-511
#pragma unroll
    for (int k = 0; k < PT; ++k) {
        v[k] = (v[k] * scale) * ws[512 * k];
        if (!lean) o[512 * k] = v[k];
        float mx = fmaxf(0.f, fabsf(v[k]));
#pragma unroll
        for (int q = 16; q; q >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, q));
        if (lane == 0) sm[k][tid >> 5] = mx;
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < PT; ++k) {
        float mx = sm[k][8 * hw + (lane & 7)];
#pragma unroll
        for (int q = 4; q; q >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, q));
        int ex = 0;
        if (mx > 0.f && mx <= 3.0e38f) frexpf(mx, &ex);
        const int e = max(min(GH_XEXP - ex, 60), -60);
        xh[(size_t)ts * E + 512 * k + tid] = __float2half_rn(v[k] * ldexpf(1.f, e));
        if ((tid & 255) == 0) sinv[(size_t)ts * (E / 256) + 2 * k + hw] = ldexpf(1.f, -e);
    }
}

__device__ __forceinline__ void ld8(const float* __restrict__ p, float (&v)[8]) {
    const float4 a = __ldg((const float4*)p), b = __ldg((const float4*)p + 1);
    v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
}
// 256 values, 8 a lane: their fp16 form as k_xprep (gemm.cu) makes it
__device__ __forceinline__ void prep256(const float (&v)[8], __half* __restrict__ xh, float* __restrict__ sinv, float* __restrict__ xs16) {
    const int lane = threadIdx.x & 31;
    float mx = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) mx = fmaxf(mx, fabsf(v[e]));
    mx = warp_max(mx);
    int ex = 0;
    if (mx > 0.f && mx <= 3.0e38f) frexpf(mx, &ex);
    const int s = max(min(GH_XEXP - ex, 60), -60);
    const float sc = ldexpf(1.f, s);
    float sum = 0.f;
    __align__(16) __half h[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float y = v[e] * sc;
        sum += y;
        h[e] = __float2half_rn(y);
    }
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    *(uint4*)(xh + lane * 8) = *(const uint4*)h;
    if (xs16 && !(lane & 1)) xs16[lane / 2] = sum;
    if (!lane) *sinv = ldexpf(1.f, -s);
}
// k_hc_mix with xn made on the way from the residual and k_hc_post_norm_prep's scales (it is not in memory then), and the fp16 form of the
// mixed rows for the matrices that read them. The same values
__global__ void __launch_bounds__(256) k_hc_mix_prep(const float* __restrict__ res, const float* __restrict__ scales, const float* __restrict__ w,
                                                     const float* __restrict__ gate, float* __restrict__ mixed, __half* __restrict__ xh,
                                                     float* __restrict__ sinv, float* __restrict__ xs16) {
    constexpr int E = 2048;
    const int t = blockIdx.x, b = threadIdx.x >> 5, i = b * 256 + (threadIdx.x & 31) * 8;
    float4 r[4][2], g[4][2], u[4][2];
    const float4 sc = __ldg((const float4*)(scales + 4 * (size_t)t));
#pragma unroll
    for (int s = 0; s < 4; ++s)
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const size_t o = ((size_t)t * 4 + s) * E + i + 4 * q;
            r[s][q] = __ldg((const float4*)(res + o)), g[s][q] = __ldg((const float4*)(gate + o)), u[s][q] = __ldg((const float4*)(w + s * E + i + 4 * q));
        }
    const float sl[4] = {sc.x, sc.y, sc.z, sc.w};
    float v[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        auto at = [&](const float4 (&x)[2]) { const float4& y = x[e >> 2]; return (e & 3) == 0 ? y.x : (e & 3) == 1 ? y.y : (e & 3) == 2 ? y.z : y.w; };
        float acc = ((at(r[0]) * sl[0]) * at(u[0])) * sigm(at(g[0]));
#pragma unroll
        for (int s = 1; s < 4; ++s) acc = fmaf((at(r[s]) * sl[s]) * at(u[s]), sigm(at(g[s])), acc);  // as the loop in k_hc_mix is compiled
        v[e] = acc * 0.25f;
    }
    float4* const m = (float4*)(mixed + (size_t)t * E + i);
    m[0] = make_float4(v[0], v[1], v[2], v[3]), m[1] = make_float4(v[4], v[5], v[6], v[7]);
    const size_t o = (size_t)t * E + b * 256;
    prep256(v, xh + o, sinv + o / 256, xs16 + o / 16);
}
// k_hc_post_norm_prep with a block a token, two warps a stream and 4 x 8 values a lane. The squares are added in its order: over the 512s of a
// row, then block_sum's (bits 4, 3, 2, 1, 0, 8, 7, 6, 5 of the index). The same values
template <bool TWO>
__global__ void __launch_bounds__(256) k_hc_post_norm_prep8(float* __restrict__ res, const float* __restrict__ out, const float* __restrict__ out2,
                                                            const float* __restrict__ inject, const float* __restrict__ w, float* __restrict__ xn,
                                                            __half* __restrict__ xh, float* __restrict__ sinv, float eps, int lean) {
    constexpr int E = 2048;
    const int t = blockIdx.x, s = threadIdx.x >> 6, hw = (threadIdx.x >> 5) & 1, lane = threadIdx.x & 31, i = hw * 256 + lane * 8;
    __shared__ float sq[8][8];
    float* const x = res + ((size_t)t * 4 + s) * E + i;
    const float *const o1 = out + (size_t)t * E + i, *const o2 = out2 + (size_t)t * E + i;
    float v[4][8], a[4][8], b[4][8], u[4][8], q[8];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        ld8(o1 + 512 * k, a[k]), ld8(w + s * E + i + 512 * k, u[k]);
        if (TWO) ld8(o2 + 512 * k, b[k]);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float4 c = *(const float4*)(x + 512 * k), d = *(const float4*)(x + 512 * k + 4);
        v[k][0] = c.x, v[k][1] = c.y, v[k][2] = c.z, v[k][3] = c.w, v[k][4] = d.x, v[k][5] = d.y, v[k][6] = d.z, v[k][7] = d.w;
    }
    const float wi = sigm(__ldg(inject + t * 4 + s)) * 2.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            v[k][e] = fmaf(TWO ? a[k][e] + b[k][e] : a[k][e], wi, v[k][e]);
            q[e] = k ? fmaf(v[k][e], v[k][e], q[e]) : v[k][e] * v[k][e];
        }
        *(float4*)(x + 512 * k) = make_float4(v[k][0], v[k][1], v[k][2], v[k][3]);
        *(float4*)(x + 512 * k + 4) = make_float4(v[k][4], v[k][5], v[k][6], v[k][7]);
    }
#pragma unroll
    for (int o = 2; o; o >>= 1)
#pragma unroll
        for (int e = 0; e < 8; ++e) q[e] += __shfl_xor_sync(0xffffffffu, q[e], o);
#pragma unroll
    for (int o = 4; o; o >>= 1)
#pragma unroll
        for (int e = 0; e < o; ++e) q[e] += q[e + o];
    if (!(lane & 3)) sq[threadIdx.x >> 5][lane >> 2] = q[0];
    __syncthreads();
    float ss = sq[threadIdx.x >> 5][lane >> 2] + sq[(threadIdx.x >> 5) ^ 1][lane >> 2];
#pragma unroll
    for (int o = 16; o >= 4; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float scale = rsqrtf(ss / E + eps);
    const size_t ts = (size_t)t * 4 + s;
    if (lean && !lane && !hw) xn[ts] = scale;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
#pragma unroll
        for (int e = 0; e < 8; ++e) v[k][e] = (v[k][e] * scale) * u[k][e];
        if (!lean) {
            float4* const n = (float4*)(xn + ts * E + i + 512 * k);
            n[0] = make_float4(v[k][0], v[k][1], v[k][2], v[k][3]), n[1] = make_float4(v[k][4], v[k][5], v[k][6], v[k][7]);
        }
        prep256(v[k], xh + ts * E + hw * 256 + 512 * k, sinv + ts * (E / 256) + 2 * k + hw, nullptr);
    }
}
// k_silu_mul, only the fp16 form of its output: n256 pieces of 256 values
__global__ void __launch_bounds__(256) k_silu_prep(const float* __restrict__ g, const float* __restrict__ u, long n256, __half* __restrict__ xh,
                                                   float* __restrict__ sinv, float* __restrict__ xs16) {
    const long p = (long)blockIdx.x * 8 + (threadIdx.x >> 5);
    if (p >= n256) return;
    const size_t o = (size_t)p * 256, i = o + (threadIdx.x & 31) * 8;
    const float4 a = __ldg((const float4*)(g + i)), b = __ldg((const float4*)(g + i + 4)), c = __ldg((const float4*)(u + i)), d = __ldg((const float4*)(u + i + 4));
    const float v[8] = {silu(a.x) * c.x, silu(a.y) * c.y, silu(a.z) * c.z, silu(a.w) * c.w, silu(b.x) * d.x, silu(b.y) * d.y, silu(b.z) * d.z, silu(b.w) * d.w};
    prep256(v, xh + o, sinv + p, xs16 + o / 16);
}

// ---------------------------------------------------------------- gated delta net

// causal depthwise conv over [state(3) | x(T)] per channel, then silu; the state keeps the last 3 inputs
__global__ void k_gdn_conv(const float* __restrict__ x, int ld, float* __restrict__ st, const float* __restrict__ w,
                           float* __restrict__ out, int T, int C, int commit) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float w0 = w[c * 4 + 0], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    float s0 = st[c], s1 = st[C + c], s2 = st[2 * C + c];
    for (int t = 0; t < T; ++t) {
        const float xt = x[(size_t)t * ld + c];
        float a = 0.f;
        a += s0 * w0;
        a += s1 * w1;
        a += s2 * w2;
        a += xt * w3;
        out[(size_t)t * C + c] = silu(a);
        s0 = s1;
        s1 = s2;
        s2 = xt;
    }
    if (!commit) return;
    st[c] = s0;
    st[C + c] = s1;
    st[2 * C + c] = s2;
}

// prompts: the same sums with 8 tokens' inputs asked for at once (the loop above waits for each token's load in turn)
__global__ void __launch_bounds__(256) k_gdn_conv8(const float* __restrict__ x, int ld, float* __restrict__ st, const float* __restrict__ w,
                                                   float* __restrict__ out, int T, int C, int commit) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float w0 = w[c * 4 + 0], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    float s[3 + 8] = {st[c], st[C + c], st[2 * C + c]};  // the 3 inputs before this group, then its 8
    int t = 0;
    for (; t + 8 <= T; t += 8) {
#pragma unroll
        for (int e = 0; e < 8; ++e) s[3 + e] = __ldg(x + (size_t)(t + e) * ld + c);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            float a = 0.f;
            a += s[e] * w0;
            a += s[e + 1] * w1;
            a += s[e + 2] * w2;
            a += s[e + 3] * w3;
            out[(size_t)(t + e) * C + c] = silu(a);
        }
        s[0] = s[8], s[1] = s[9], s[2] = s[10];
    }
    for (; t < T; ++t) {
        const float xt = x[(size_t)t * ld + c];
        float a = 0.f;
        a += s[0] * w0;
        a += s[1] * w1;
        a += s[2] * w2;
        a += xt * w3;
        out[(size_t)t * C + c] = silu(a);
        s[0] = s[1], s[1] = s[2], s[2] = xt;
    }
    if (!commit) return;
    st[c] = s[0];
    st[C + c] = s[1];
    st[2 * C + c] = s[2];
}

// k_gdn_conv8 with the prompt cut in stretches of TS tokens too (a stretch reads the 3 rows before it itself): one thread a channel
// is only 2 warps an SM. Same results. The state is moved on by k_gdn_conv_state, when every stretch has read it
template <int TS>
__global__ void __launch_bounds__(256) k_gdn_conv8t(const float* __restrict__ x, int ld, const float* __restrict__ st, const float* __restrict__ w,
                                                    float* __restrict__ out, int T, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float w0 = w[c * 4 + 0], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    int t = blockIdx.y * TS;
    const int te = min(t + TS, T);
    float s[3 + 8];
#pragma unroll
    for (int e = 0; e < 3; ++e) s[e] = t ? x[(size_t)(t - 3 + e) * ld + c] : st[(size_t)e * C + c];
    for (; t + 8 <= te; t += 8) {
#pragma unroll
        for (int e = 0; e < 8; ++e) s[3 + e] = __ldg(x + (size_t)(t + e) * ld + c);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            float a = 0.f;
            a += s[e] * w0;
            a += s[e + 1] * w1;
            a += s[e + 2] * w2;
            a += s[e + 3] * w3;
            out[(size_t)(t + e) * C + c] = silu(a);
        }
        s[0] = s[8], s[1] = s[9], s[2] = s[10];
    }
    for (; t < te; ++t) {
        const float xt = x[(size_t)t * ld + c];
        float a = 0.f;
        a += s[0] * w0;
        a += s[1] * w1;
        a += s[2] * w2;
        a += xt * w3;
        out[(size_t)t * C + c] = silu(a);
        s[0] = s[1], s[1] = s[2], s[2] = xt;
    }
}
__global__ void k_gdn_conv_state(const float* __restrict__ x, int ld, float* __restrict__ st, int T, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
#pragma unroll
    for (int e = 0; e < 3; ++e) st[(size_t)e * C + c] = x[(size_t)(T - 3 + e) * ld + c];
}

__global__ void k_gdn_gates(const float* __restrict__ ba, const float* __restrict__ dt, const float* __restrict__ a,
                            float* __restrict__ beta, float* __restrict__ g, int nvh) {
    const int t = blockIdx.x;
    const int h = threadIdx.x;
    if (h >= nvh) return;
    beta[t * nvh + h] = sigm(ba[t * 2 * nvh + h]);
    g[t * nvh + h] = softplus(ba[t * 2 * nvh + nvh + h] + dt[h]) * a[h];
}

// One warp per (value head, 32 state columns). Lane j keeps column j of S (S[i][j], i = 0..127) in registers.
// Per token: S *= exp(g); delta = (v - S^T k) * beta; S += k delta^T; o = S^T q / sqrt(128).
// q and k are L2-normalized as build_gdn_l2_norm: rms_norm(x, eps/n) / sqrt(n). Value head h reads key head h % nkh.
constexpr int SD = 128;
__global__ void __launch_bounds__(32) k_gdn_delta(const float* __restrict__ qkv, float* __restrict__ state,
                                                  const float* __restrict__ beta, const float* __restrict__ g,
                                                  float* __restrict__ out, int T, int nkh, int nvh, float eps,
                                                  int commit) {
    const int h = blockIdx.x;
    const int lane = threadIdx.x;
    const int j = blockIdx.y * 32 + lane;
    const int kh = h % nkh;
    const int C = 2 * nkh * SD + nvh * SD;
    float* S = state + (size_t)h * SD * SD;
    float s[SD];
#pragma unroll
    for (int i = 0; i < SD; ++i) s[i] = S[i * SD + j];
    __shared__ float kq[2][SD];
    const float scale = 1.0f / sqrtf((float)SD);
    for (int t = 0; t < T; ++t) {
        const float* row = qkv + (size_t)t * C;
        float qv[4], kv[4];
        float sq = 0.f, sk = 0.f;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            qv[r] = row[kh * SD + lane + 32 * r];
            kv[r] = row[nkh * SD + kh * SD + lane + 32 * r];
            sq += qv[r] * qv[r];
            sk += kv[r] * kv[r];
        }
        sq = warp_sum(sq);
        sk = warp_sum(sk);
        const float rq = rsqrtf(sq / SD + eps / SD) * (1.0f / sqrtf((float)SD));
        const float rk = rsqrtf(sk / SD + eps / SD) * (1.0f / sqrtf((float)SD));
        __syncwarp();
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            kq[0][lane + 32 * r] = (kv[r] * rsqrtf(sk / SD + eps / SD)) * (1.0f / sqrtf((float)SD));
            kq[1][lane + 32 * r] = (qv[r] * rsqrtf(sq / SD + eps / SD)) * (1.0f / sqrtf((float)SD));
        }
        (void)rq;
        (void)rk;
        __syncwarp();
        const float vj = row[2 * nkh * SD + h * SD + j];
        const float b = beta[t * nvh + h];
        const float eg = expf(g[t * nvh + h]);
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < SD; ++i) {
            s[i] *= eg;
            sum += s[i] * kq[0][i];
        }
        const float delta = (vj - sum) * b;
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < SD; ++i) {
            s[i] += kq[0][i] * delta;
            o += s[i] * kq[1][i];
        }
        out[(size_t)t * nvh * SD + h * SD + j] = o * scale;
        __syncwarp();
    }
#pragma unroll
    for (int i = 0; i < SD; ++i)
        if (commit) S[i * SD + j] = s[i];
}

// Prompt GDN (NEO_GDN2, default on for windows of 17+ tokens), in two kernels:
// k_gdn_qk: the L2-normalized q and k of every (token, key head), exactly as k_gdn_delta computes them;
// k_gdn_delta2: one warp per (value head, 8 state columns); lane l keeps rows l + 32 r (r < 4) of the 8 columns, so a
// value head's state is spread over 16 warps (512 warps in all instead of 128). Per token: S *= exp(g), the column
// dots S^T k and S^T q are summed over the lanes by a halving butterfly (9 shuffles for 8 columns). Same products as
// k_gdn_delta; the 128-term sums are regrouped (fp32).
__global__ void __launch_bounds__(32) k_gdn_qk(const float* __restrict__ qkv, float* __restrict__ kn,
                                               float* __restrict__ qn, int nkh, int nvh, float eps) {
    const int t = blockIdx.x, kh = blockIdx.y, lane = threadIdx.x;
    const int C = 2 * nkh * SD + nvh * SD;
    const float* row = qkv + (size_t)t * C;
    float qv[4], kv[4];
    float sq = 0.f, sk = 0.f;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        qv[r] = row[kh * SD + lane + 32 * r];
        kv[r] = row[nkh * SD + kh * SD + lane + 32 * r];
        sq += qv[r] * qv[r];
        sk += kv[r] * kv[r];
    }
    sq = warp_sum(sq);
    sk = warp_sum(sk);
    float* ko = kn + ((size_t)t * nkh + kh) * SD;
    float* qo = qn + ((size_t)t * nkh + kh) * SD;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        ko[lane + 32 * r] = (kv[r] * rsqrtf(sk / SD + eps / SD)) * (1.0f / sqrtf((float)SD));
        qo[lane + 32 * r] = (qv[r] * rsqrtf(sq / SD + eps / SD)) * (1.0f / sqrtf((float)SD));
    }
}
// sum of v[c] (c < 8) over the 32 lanes; returns the full sum of column (lane >> 2) & 7 (halving butterfly)
__device__ __forceinline__ float gdn_red8(float (&v)[8], int lane) {
    float a[4], b[2];
    const bool h16 = lane & 16, h8 = lane & 8, h4 = lane & 4;
#pragma unroll
    for (int c = 0; c < 4; ++c) {  // lanes with bit 4 set keep columns 4..7
        const float send = h16 ? v[c] : v[c + 4];
        a[c] = (h16 ? v[c + 4] : v[c]) + __shfl_xor_sync(0xffffffffu, send, 16);
    }
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        const float send = h8 ? a[c] : a[c + 2];
        b[c] = (h8 ? a[c + 2] : a[c]) + __shfl_xor_sync(0xffffffffu, send, 8);
    }
    const float send = h4 ? b[0] : b[1];
    float s = (h4 ? b[1] : b[0]) + __shfl_xor_sync(0xffffffffu, send, 4);
    s += __shfl_xor_sync(0xffffffffu, s, 2);
    s += __shfl_xor_sync(0xffffffffu, s, 1);
    return s;  // column 4 (lane>>4) + 2 ((lane>>3)&1) + ((lane>>2)&1)
}
// AHEAD: token t + 1's inputs are loaded while token t is worked on (NEO_GDN_AHEAD; the same arithmetic)
template <bool AHEAD>
__global__ void __launch_bounds__(32) k_gdn_delta2(const float* __restrict__ qkv, const float* __restrict__ kn,
                                                   const float* __restrict__ qn, float* __restrict__ state,
                                                   const float* __restrict__ beta, const float* __restrict__ g,
                                                   float* __restrict__ out, int T, int nkh, int nvh, int commit) {
    const int h = blockIdx.x, j0 = blockIdx.y * 8, lane = threadIdx.x;
    const int kh = h % nkh;
    const int C = 2 * nkh * SD + nvh * SD;
    const int mc = 4 * (lane >> 4) + 2 * ((lane >> 3) & 1) + ((lane >> 2) & 1);  // column of this lane's sums
    float* S = state + (size_t)h * SD * SD;
    float s[4][8];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float4 a = *(const float4*)(S + (size_t)(lane + 32 * r) * SD + j0);
        const float4 b = *(const float4*)(S + (size_t)(lane + 32 * r) * SD + j0 + 4);
        s[r][0] = a.x, s[r][1] = a.y, s[r][2] = a.z, s[r][3] = a.w;
        s[r][4] = b.x, s[r][5] = b.y, s[r][6] = b.z, s[r][7] = b.w;
    }
    const float scale = 1.0f / sqrtf((float)SD);
    struct In {
        float k[4], q[4], v, b, g;
    } nx;
    auto load = [&](int t) {
        const float* kp = kn + ((size_t)t * nkh + kh) * SD;
        const float* qp = qn + ((size_t)t * nkh + kh) * SD;
#pragma unroll
        for (int r = 0; r < 4; ++r) nx.k[r] = kp[lane + 32 * r], nx.q[r] = qp[lane + 32 * r];
        nx.v = qkv[(size_t)t * C + 2 * nkh * SD + h * SD + j0 + mc];
        nx.b = beta[t * nvh + h];
        nx.g = g[t * nvh + h];
    };
    if (AHEAD) load(0);
    for (int t = 0; t < T; ++t) {
        if (!AHEAD) load(t);
        float k[4], q[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) k[r] = nx.k[r], q[r] = nx.q[r];
        const float vj = nx.v, b = nx.b, eg = expf(nx.g);
        if (AHEAD) load(min(t + 1, T - 1));
        float p[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            float a = 0.f;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                s[r][c] *= eg;
                a = fmaf(s[r][c], k[r], a);
            }
            p[c] = a;
        }
        const float delta = (vj - gdn_red8(p, lane)) * b;  // for column mc
        float dl[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) dl[c] = __shfl_sync(0xffffffffu, delta, 4 * (c >> 2) * 4 + ((c >> 1) & 1) * 8 + (c & 1) * 4);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            float a = 0.f;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                s[r][c] = fmaf(k[r], dl[c], s[r][c]);
                a = fmaf(s[r][c], q[r], a);
            }
            p[c] = a;
        }
        const float o = gdn_red8(p, lane);
        if ((lane & 3) == 0) out[(size_t)t * nvh * SD + h * SD + j0 + mc] = o * scale;
    }
    if (commit) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            *(float4*)(S + (size_t)(lane + 32 * r) * SD + j0) = make_float4(s[r][0], s[r][1], s[r][2], s[r][3]);
            *(float4*)(S + (size_t)(lane + 32 * r) * SD + j0 + 4) = make_float4(s[r][4], s[r][5], s[r][6], s[r][7]);
        }
    }
}

// The delta rule eight tokens at a time (two cards' prompts). With S the state before a group and c(i,m) the decay from token m to i:
//   d_i = b_i (v_i - c(i,0) S^T k_i - sum_{m<i} c(i,m) (k_m.k_i) d_m),   o_i = c(i,0) S^T q_i + sum_{m<=i} c(i,m) (k_m.q_i) d_m
//   S after the group = c(7,0) S + sum_m c(7,m) k_m d_m^T
// so the large sums are matrix products over the group and only the small ones go token by token. The same values up to fp32
// rounding (k_gdn_delta2's bits differ). k_gdn_gram: per (group, key head) its normalized k and q,
// and each token's dots with the keys before it:
// kt[group][kh][r][8 k | 8 q], gr[t][kh][8 k_m.k_t | 8 k_m.q_t]
constexpr int GB = 8;
__global__ void __launch_bounds__(32) k_gdn_gram(const float* __restrict__ qkv, float* __restrict__ kt, float* __restrict__ gr, int nkh, int nvh,
                                                 float eps) {
    const int u = blockIdx.x, kh = blockIdx.y, lane = threadIdx.x;
    const size_t C = 2 * nkh * SD + nvh * SD;
    const float *qp = qkv + u * GB * C + kh * SD + lane, *kp = qp + nkh * SD;
    const int mc = 4 * (lane >> 4) + 2 * ((lane >> 3) & 1) + ((lane >> 2) & 1);
    float k[GB][4], q[GB][4], sk[GB], sq[GB];
#pragma unroll
    for (int i = 0; i < GB; ++i)
#pragma unroll
        for (int r = 0; r < 4; ++r) k[i][r] = __ldg(kp + i * C + 32 * r), q[i][r] = __ldg(qp + i * C + 32 * r);
#pragma unroll
    for (int i = 0; i < GB; ++i) {
        sk[i] = sq[i] = 0.f;
#pragma unroll
        for (int r = 0; r < 4; ++r) sk[i] = fmaf(k[i][r], k[i][r], sk[i]), sq[i] = fmaf(q[i][r], q[i][r], sq[i]);
    }
    const float is = 1.0f / sqrtf((float)SD);  // the scales as in k_gdn_qk
    const float ak = rsqrtf(gdn_red8(sk, lane) / SD + eps / SD) * is, aq = rsqrtf(gdn_red8(sq, lane) / SD + eps / SD) * is;
    float4* const o = (float4*)(kt + ((size_t)u * nkh + kh) * SD * 2 * GB + lane * 2 * GB);
#pragma unroll
    for (int i = 0; i < GB; ++i) {
        const int src = 16 * (i >> 2) + 8 * ((i >> 1) & 1) + 4 * (i & 1);
        const float a = __shfl_sync(0xffffffffu, ak, src), b = __shfl_sync(0xffffffffu, aq, src);
#pragma unroll
        for (int r = 0; r < 4; ++r) k[i][r] *= a, q[i][r] *= b;
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        float4* const p = o + 32 * r * 4;
        p[0] = make_float4(k[0][r], k[1][r], k[2][r], k[3][r]), p[1] = make_float4(k[4][r], k[5][r], k[6][r], k[7][r]);
        p[2] = make_float4(q[0][r], q[1][r], q[2][r], q[3][r]), p[3] = make_float4(q[4][r], q[5][r], q[6][r], q[7][r]);
    }
#pragma unroll
    for (int i = 0; i < GB; ++i) {
        float kk[GB], kq[GB];
#pragma unroll
        for (int m = 0; m < GB; ++m) {
            kk[m] = kq[m] = 0.f;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (m < i) kk[m] = fmaf(k[m][r], k[i][r], kk[m]);
                if (m <= i) kq[m] = fmaf(k[m][r], q[i][r], kq[m]);
            }
        }
        const float a = gdn_red8(kk, lane), b = gdn_red8(kq, lane);
        if ((lane & 3) == 0) {
            float* p = gr + ((size_t)(u * GB + i) * nkh + kh) * 2 * GB + mc;
            p[0] = a, p[GB] = b;
        }
    }
}
// 2 N vectors of 4 sums summed over lane bit 4 N: the lanes with the bit set keep the upper N, the others the lower
template <int N>
__device__ __forceinline__ void gdn_halve(float (&a)[GB][4], int lane) {
    const bool up = lane & (4 * N);
#pragma unroll
    for (int v = 0; v < N; ++v)
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float send = up ? a[v][c] : a[v + N][c];
            a[v][c] = (up ? a[v + N][c] : a[v][c]) + __shfl_xor_sync(0xffffffffu, send, 4 * N);
        }
}
// one block per (value head, 16 state columns)
__global__ void __launch_bounds__(64) k_gdn_delta8(const float* __restrict__ qkv, const float* __restrict__ kt,
                                                   const float* __restrict__ gr, float* __restrict__ state,
                                                   const float* __restrict__ beta, const float* __restrict__ g,
                                                   float* __restrict__ out, int groups, int nkh, int nvh) {
    // a thread keeps 8 rows by 4 columns of the state in registers; k and q come from shared memory
    __shared__ float4 K2[2][SD][4], G2[2][GB][4], V2[2][GB][4], D4[16][2];  // two groups: this one and the next. Three blocks fit an SM's 64 KB
    __shared__ __align__(16) float pr[2][2 * GB][16], bg2[2][2][GB], dg;
    const int h = blockIdx.x, j0 = blockIdx.y * 16, tid = threadIdx.x, kh = h % nkh;
    const int C = 2 * nkh * SD + nvh * SD;
    float4* const sg = (float4*)(state + (size_t)h * SD * SD + j0);
    const float scale = 1.0f / sqrtf((float)SD);
    const int ct = tid & 3, r0 = (tid >> 2) * 8, lane = tid & 31;
    float s[8][4];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float4 x = sg[(size_t)(r0 + r) * (SD / 4) + ct];
        s[r][0] = x.x, s[r][1] = x.y, s[r][2] = x.z, s[r][3] = x.w;
    }
    const float4* const kp = (const float4*)(kt + (size_t)kh * SD * 2 * GB) + lane;
    const float4 *const gp = (const float4*)(gr + (size_t)kh * 2 * GB) + ct, *const vp = (const float4*)(qkv + 2 * nkh * SD + h * SD + j0) + ct;
    auto fetch = [&](size_t u) {  // by the second warp, while the first one goes through the tokens
        const int z = u & 1;
        const size_t t = u * GB + (lane >> 2), tb = (u * GB + (lane & 7)) * nvh + h;
        const float4 gx = __ldg(gp + t * nkh * (2 * GB / 4)), vx = __ldg(vp + t * (C / 4));
        const float bx = __ldg((lane & 8 ? g : beta) + tb);
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            float4 x[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) x[i] = __ldg(kp + u * nkh * SD * (2 * GB / 4) + 32 * (8 * q + i));
#pragma unroll
            for (int i = 0; i < 8; ++i) K2[z][(lane >> 2) + 8 * (8 * q + i)][ct] = x[i];
        }
        G2[z][lane >> 2][ct] = gx, V2[z][lane >> 2][ct] = vx;
        if (lane < 16) bg2[z][lane >> 3][lane & 7] = bx;
    };
    if (tid >= 32) fetch(0);
    __syncthreads();
    for (int u = 0; u < groups; ++u) {
        const float4(*const K)[4] = K2[u & 1], (*const G4)[4] = G2[u & 1], (*const V4)[4] = V2[u & 1];
        const float(*const bg)[GB] = bg2[u & 1];
#pragma unroll
        for (int w = 0; w < 2; ++w) {  // S^T k, then S^T q: the 8 vectors over this thread's rows, then summed over the warp's 8 stretches of rows
            float a[GB][4] = {};
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float4 x = K[r0 + r][2 * w], y = K[r0 + r][2 * w + 1];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    a[0][c] = fmaf(s[r][c], x.x, a[0][c]), a[1][c] = fmaf(s[r][c], x.y, a[1][c]);
                    a[2][c] = fmaf(s[r][c], x.z, a[2][c]), a[3][c] = fmaf(s[r][c], x.w, a[3][c]);
                    a[4][c] = fmaf(s[r][c], y.x, a[4][c]), a[5][c] = fmaf(s[r][c], y.y, a[5][c]);
                    a[6][c] = fmaf(s[r][c], y.z, a[6][c]), a[7][c] = fmaf(s[r][c], y.w, a[7][c]);
                }
            }
            gdn_halve<4>(a, lane), gdn_halve<2>(a, lane), gdn_halve<1>(a, lane);
            const int v = 4 * (lane >> 4) + 2 * ((lane >> 3) & 1) + ((lane >> 2) & 1);
            *(float4*)&pr[tid >> 5][w * GB + v][4 * ct] = make_float4(a[0][0], a[0][1], a[0][2], a[0][3]);
        }
        __syncthreads();
        if (tid < 16) {  // the group's tokens one after the other, a column a thread
            float p[2 * GB], c[GB], d[GB], c0 = 1.f;
#pragma unroll
            for (int v = 0; v < 2 * GB; ++v) p[v] = pr[0][v][tid] + pr[1][v][tid];
#pragma unroll
            for (int i = 0; i < GB; ++i) {
                const float eg = expf(bg[1][i]);
                const float4 a0 = G4[i][0], a1 = G4[i][1], b0 = G4[i][2], b1 = G4[i][3];
                const float kk[GB] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}, kq[GB] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
                c0 *= eg;
                float e = c0 * p[i], o = c0 * p[GB + i];
#pragma unroll
                for (int m = 0; m < i; ++m) {
                    c[m] *= eg;
                    const float cd = c[m] * d[m];
                    e = fmaf(cd, kk[m], e), o = fmaf(cd, kq[m], o);
                }
                c[i] = 1.f;
                d[i] = (((const float*)V4[i])[tid] - e) * bg[0][i];
                o = fmaf(d[i], kq[i], o);
                out[((size_t)(u * GB + i) * nvh + h) * SD + j0 + tid] = o * scale;
            }
            D4[tid][0] = make_float4(c[0] * d[0], c[1] * d[1], c[2] * d[2], c[3] * d[3]);
            D4[tid][1] = make_float4(c[4] * d[4], c[5] * d[5], c[6] * d[6], c[7] * d[7]);
            if (tid == 0) dg = c0;
        } else if (tid >= 32 && u + 1 < groups)
            fetch(u + 1);
        __syncthreads();
        {   // the state after the group: this thread's rows and columns
            const float z = dg;
            float4 d0[4], d1[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) d0[c] = D4[4 * ct + c][0], d1[c] = D4[4 * ct + c][1];
            auto up = [&](float s, const int c, const float4& a, const float4& b) {
                s = fmaf(a.x, d0[c].x, s * z), s = fmaf(a.y, d0[c].y, s), s = fmaf(a.z, d0[c].z, s), s = fmaf(a.w, d0[c].w, s);
                s = fmaf(b.x, d1[c].x, s), s = fmaf(b.y, d1[c].y, s), s = fmaf(b.z, d1[c].z, s);
                return fmaf(b.w, d1[c].w, s);
            };
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float4 a = K[r0 + r][0], b = K[r0 + r][1];
#pragma unroll
                for (int c = 0; c < 4; ++c) s[r][c] = up(s[r][c], c, a, b);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) sg[(size_t)(r0 + r) * (SD / 4) + ct] = make_float4(s[r][0], s[r][1], s[r][2], s[r][3]);
}

// GDN core in one launch for small windows: one block of 128 threads per value head h (4 warps x 32 state columns).
// Per token: the block computes its beta and alpha rows of W_ba (BF16) against x (was a matvec), the gates
// (beta = sigmoid, g = softplus(alpha + dt) * a), the L2-normalized q/k of key head h % nkh, the delta-rule update, and
// the gated RMS norm of the head's 128 outputs (was gdn_out_norm). Same math as the separate kernels.
__global__ void __launch_bounds__(128) k_gdn_fused(const float* __restrict__ qkv, const float* __restrict__ x,
                                                   const uint16_t* __restrict__ wba, const float* __restrict__ dt,
                                                   const float* __restrict__ ssm_a, float* __restrict__ state,
                                                   const float* __restrict__ z, int ldz, const float* __restrict__ nw,
                                                   float* __restrict__ out, int T, int nkh, int nvh, int K, float eps,
                                                   int commit, float* __restrict__ beta_out,
                                                   float* __restrict__ g_out) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5;
    const int j = tid;  // state column
    const int kh = h % nkh;
    const int C = 2 * nkh * SD + nvh * SD;
    float* S = state + (size_t)h * SD * SD;
    float s[SD];
#pragma unroll
    for (int i = 0; i < SD; ++i) s[i] = S[i * SD + j];
    __shared__ float kq[2][SD];
    __shared__ float red[2][4];
    __shared__ float bg[2];
    const float scale = 1.0f / sqrtf((float)SD);
    for (int t = 0; t < T; ++t) {
        // beta / alpha rows h and nvh + h of W_ba against x_t
        const float* xt = x + (size_t)t * K;
        float pb = 0.f, pa = 0.f;
        for (int k = tid * 2; k < K; k += 256) {
            const uint32_t wb = *(const uint32_t*)(wba + (size_t)h * K + k);
            const uint32_t wa = *(const uint32_t*)(wba + (size_t)(nvh + h) * K + k);
            const float2 xv = *(const float2*)(xt + k);
            pb = fmaf(__uint_as_float(wb << 16), xv.x, pb);
            pb = fmaf(__uint_as_float(wb & 0xffff0000u), xv.y, pb);
            pa = fmaf(__uint_as_float(wa << 16), xv.x, pa);
            pa = fmaf(__uint_as_float(wa & 0xffff0000u), xv.y, pa);
        }
        pb = warp_sum(pb);
        pa = warp_sum(pa);
        // q and k of the key head: warp 0 takes k, warp 1 takes q (sum of squares over 128)
        const float* row = qkv + (size_t)t * C;
        if (lane == 0) {
            red[0][wi] = pb;
            red[1][wi] = pa;
        }
        if (wi < 2) {
            const float* src = row + (wi == 0 ? nkh * SD : 0) + kh * SD;
            float v[4], ss = 0.f;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                v[r] = src[lane + 32 * r];
                ss += v[r] * v[r];
            }
            ss = warp_sum(ss);
            const float sc = rsqrtf(ss / SD + eps / SD);
#pragma unroll
            for (int r = 0; r < 4; ++r) kq[wi][lane + 32 * r] = (v[r] * sc) * (1.0f / sqrtf((float)SD));
        }
        __syncthreads();
        if (tid == 0) {
            const float b = red[0][0] + red[0][1] + red[0][2] + red[0][3];
            const float a = red[1][0] + red[1][1] + red[1][2] + red[1][3];
            bg[0] = sigm(b);
            bg[1] = softplus(a + dt[h]) * ssm_a[h];
            {
                beta_out[(size_t)t * nvh + h] = bg[0];
                g_out[(size_t)t * nvh + h] = bg[1];
            }
        }
        __syncthreads();
        const float vj = row[2 * nkh * SD + h * SD + j];
        const float beta = bg[0], eg = expf(bg[1]);
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < SD; ++i) {
            s[i] *= eg;
            sum += s[i] * kq[0][i];
        }
        const float delta = (vj - sum) * beta;
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < SD; ++i) {
            s[i] += kq[0][i] * delta;
            o += s[i] * kq[1][i];
        }
        o *= scale;
        // gated RMS norm over the head's 128 outputs
        const float sq = warp_sum(o * o);
        __syncthreads();
        if (lane == 0) red[0][wi] = sq;
        __syncthreads();
        const float tot = red[0][0] + red[0][1] + red[0][2] + red[0][3];
        const float rs = rsqrtf(tot / SD + eps);
        const float zz = z[(size_t)t * ldz + h * SD + j];
        out[(size_t)t * nvh * SD + h * SD + j] = ((o * rs) * nw[j]) * sigm(zz);
        __syncthreads();
    }
    if (commit)
#pragma unroll
        for (int i = 0; i < SD; ++i) S[i * SD + j] = s[i];
}

// Round 6: k_gdn_fused with 4 threads per state column (512 threads per value head, 16 warps): part p = tid / 128
// holds rows [32 p, 32 p + 32) of column j = tid % 128 (32 registers of state instead of 128), the two sums over the
// 128 rows are 4 partial sums of 32 added in part order (an fp32 regrouping of k_gdn_fused's sums; NEO_GDN4=0
// restores it). The old kernel ran 4 warps on 32 SMs and was latency-bound (~210 GB/s on the state).
// KEEP: the state after token t also goes to keep.p[t], so that a window's commit has nothing to replay
#ifdef NEO_TIMING  // tests (NEO_GO_TS): when k_gdn_out's blocks reach what: [block][8]
__device__ unsigned long long go_ts[56 * 8];
__device__ __forceinline__ void go_stamp(int k) {
    if (threadIdx.x || gridDim.x != 56) return;
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    go_ts[blockIdx.x * 8 + k] = t;
}
__device__ __forceinline__ void go_stamp_any(int k) {
    if (gridDim.x != 56) return;
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    go_ts[blockIdx.x * 8 + k] = t;
}
#else
__device__ __forceinline__ void go_stamp(int) {}
#endif
// put(i, v): the outputs, [token][head][128]
template <class TW, bool KEEP, class Put>  // TW: the gates' weights: uint16_t (BF16) or float
__device__ __forceinline__ void gdn_head(const int h, const float* __restrict__ qkv, const float* __restrict__ x,
                                                    const TW* __restrict__ wba, const float* __restrict__ dt,
                                                    const float* __restrict__ ssm_a, float* __restrict__ state,
                                                    const float* __restrict__ z, int ldz, const float* __restrict__ nw,
                                                    Put&& put, int T, int nkh, int nvh, int K, float eps,
                                                    int commit, float* __restrict__ beta_out,
                                                    float* __restrict__ g_out, GdnKeep keep, GdnLazy lazy) {
    constexpr int NP = 4, RP = SD / NP;
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5;
    const int j = tid % SD, pp = tid / SD;
    const int kh = h % nkh;
    const int C = 2 * nkh * SD + nvh * SD;
    float* S = state + (size_t)h * SD * SD + (size_t)pp * RP * SD;
    float s[RP];
    constexpr int GT = 16;  // tokens at most
    __shared__ float kq[GT + 1][2][SD];  // the last one: the window before
    __shared__ float gsum[GT][2][16];
    __shared__ float red[2][16];
    __shared__ float part[2][NP][SD];
    __shared__ float bg[GT][2];
    __shared__ float dlog[KEEP ? GdnKeep::N : 1][KEEP ? SD : 1];  // what each token changes the state by
    const float scale = 1.0f / sqrtf((float)SD);
    // what does not depend on the state, for all tokens at once: the gates' sums, keys and queries. The same operations as one token at a time
    {
        float2 wb[2], wa[2];
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int k = tid * 2 + 1024 * q;
            if (sizeof(TW) == 4) {
                wb[q] = *(const float2*)(wba + (size_t)h * K + k);
                wa[q] = *(const float2*)(wba + (size_t)(nvh + h) * K + k);
            } else {
                const uint32_t ub = *(const uint32_t*)(wba + (size_t)h * K + k), ua = *(const uint32_t*)(wba + (size_t)(nvh + h) * K + k);
                wb[q] = make_float2(__uint_as_float(ub << 16), __uint_as_float(ub & 0xffff0000u));
                wa[q] = make_float2(__uint_as_float(ua << 16), __uint_as_float(ua & 0xffff0000u));
            }
        }
#pragma unroll 1
        for (int u = wi; u < 2 * T; u += 16) {  // a warp makes the key or the query of a token
            const float* src = qkv + (size_t)(u >> 1) * C + (u & 1 ? 0 : nkh * SD) + kh * SD;
            float v[4], ss = 0.f;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                v[r] = src[lane + 32 * r];
                ss += v[r] * v[r];
            }
            ss = warp_sum(ss);
            const float sc = rsqrtf(ss / SD + eps / SD);
#pragma unroll
            for (int r = 0; r < 4; ++r) kq[u >> 1][u & 1][lane + 32 * r] = (v[r] * sc) * (1.0f / sqrtf((float)SD));
        }
#pragma unroll 1
        for (int t = 0; t < T; ++t) {
            float pb = 0.f, pa = 0.f;
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const float2 xv = *(const float2*)(x + (size_t)t * K + tid * 2 + 1024 * q);
                pb = fmaf(wb[q].x, xv.x, pb);
                pb = fmaf(wb[q].y, xv.y, pb);
                pa = fmaf(wa[q].x, xv.x, pa);
                pa = fmaf(wa[q].y, xv.y, pa);
            }
            pb = warp_sum(pb);
            pa = warp_sum(pa);
            if (lane == 0) gsum[t][0][wi] = pb, gsum[t][1][wi] = pa;
        }
        // the state behind the few values above: in front of them, each would wait until its 64 KB are there
#pragma unroll
        for (int i = 0; i < RP; ++i) s[i] = S[i * SD + j];
        __syncthreads();
        if (tid < T) {
            float b = 0.f, a = 0.f;
            for (int w = 0; w < 16; ++w) b += gsum[tid][0][w], a += gsum[tid][1][w];
            bg[tid][0] = sigm(b);
            bg[tid][1] = softplus(a + dt[h]) * ssm_a[h];
            beta_out[(size_t)tid * nvh + h] = bg[tid][0];
            g_out[(size_t)tid * nvh + h] = bg[tid][1];
        }
        __syncthreads();
    }
    // the accepted tokens of the window before: the same steps on the state as when that window was computed, without the outputs
    for (int t = 0; t < lazy.n; ++t) {
        const float* row = lazy.c + (size_t)t * C;
        if (wi == 0) {
            const float* src = row + nkh * SD + kh * SD;
            float v[4], ss = 0.f;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                v[r] = src[lane + 32 * r];
                ss += v[r] * v[r];
            }
            ss = warp_sum(ss);
            const float sc = rsqrtf(ss / SD + eps / SD);
#pragma unroll
            for (int r = 0; r < 4; ++r) kq[GT][0][lane + 32 * r] = (v[r] * sc) * (1.0f / sqrtf((float)SD));
        }
        const float vj = row[2 * nkh * SD + h * SD + j], beta = lazy.b[(size_t)t * nvh + h], eg = expf(lazy.g[(size_t)t * nvh + h]);
        __syncthreads();
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < RP; ++i) {
            s[i] *= eg;
            sum += s[i] * kq[GT][0][pp * RP + i];
        }
        part[0][pp][j] = sum;
        __syncthreads();
        sum = part[0][0][j] + part[0][1][j] + part[0][2][j] + part[0][3][j];
        const float delta = (vj - sum) * beta;
#pragma unroll
        for (int i = 0; i < RP; ++i) s[i] += kq[GT][0][pp * RP + i] * delta;
        __syncthreads();
    }
    if (lazy.n && !commit)
#pragma unroll
        for (int i = 0; i < RP; ++i) S[i * SD + j] = s[i];
    go_stamp(1);
    for (int t = 0; t < T; ++t) {
        const float* row = qkv + (size_t)t * C;
        const float vj = row[2 * nkh * SD + h * SD + j];
        const float beta = bg[t][0], eg = expf(bg[t][1]);
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < RP; ++i) {
            s[i] = __fmul_rn(s[i], eg);
            sum += s[i] * kq[t][0][pp * RP + i];
        }
        part[0][pp][j] = sum;
        __syncthreads();
        sum = part[0][0][j] + part[0][1][j] + part[0][2][j] + part[0][3][j];
        const float delta = (vj - sum) * beta;
        if (KEEP && pp == 0) dlog[t & (GdnKeep::N - 1)][j] = delta;
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < RP; ++i) {
            s[i] = __fmaf_rn(kq[t][0][pp * RP + i], delta, s[i]);
            o += s[i] * kq[t][1][pp * RP + i];
        }
        part[1][pp][j] = o;
        __syncthreads();
        o = (part[1][0][j] + part[1][1][j] + part[1][2][j] + part[1][3][j]) * scale;
        // gated RMS norm over the head's 128 outputs (warps 0-3 = part 0 hold every column once)
        const float sq = warp_sum(o * o);
        if (lane == 0 && wi < 4) red[0][wi] = sq;
        __syncthreads();
        if (pp == 0) {
            const float tot = red[0][0] + red[0][1] + red[0][2] + red[0][3];
            const float rs = rsqrtf(tot / SD + eps);
            const float zz = z[(size_t)t * ldz + h * SD + j];
            put((size_t)t * nvh * SD + h * SD + j, ((o * rs) * nw[j]) * sigm(zz));
        }
        __syncthreads();
    }
    if (commit)
#pragma unroll
        for (int i = 0; i < RP; ++i) S[i * SD + j] = s[i];
    if (KEEP) {
        // the state after each token, for a commit of fewer (GdnKeep). Not between the tokens' steps, where 64 KB a block stood in the way of the next one: this block has nothing to do now until
        // the output matrix is through, so it takes the steps once more from the state before, with the changes it has made. The same operations, the same bits
        auto save = [&](int t) {
            float* const D = (t == 0 ? keep.p[0] : t == 1 ? keep.p[1] : t == 2 ? keep.p[2] : keep.p[3]) + (h * SD + pp * RP) * SD + j;  // selected, not indexed: an indexed argument would live on the stack
#pragma unroll
            for (int i = 0; i < RP; ++i) D[i * SD] = s[i];
        };
        save(T - 1);
#pragma unroll
        for (int i = 0; i < RP; ++i) s[i] = S[i * SD + j];
#pragma unroll 1
        for (int t = 0; t < T - 1; ++t) {
            const float eg = expf(bg[t][1]), delta = dlog[t & (GdnKeep::N - 1)][j];
#pragma unroll
            for (int i = 0; i < RP; ++i) s[i] = __fmaf_rn(kq[t][0][pp * RP + i], delta, __fmul_rn(s[i], eg));
            save(t);
        }
    }
}
template <class TW, bool KEEP>
__global__ void __launch_bounds__(512) k_gdn_fused4(const float* __restrict__ qkv, const float* __restrict__ x,
                                                    const TW* __restrict__ wba, const float* __restrict__ dt,
                                                    const float* __restrict__ ssm_a, float* __restrict__ state,
                                                    const float* __restrict__ z, int ldz, const float* __restrict__ nw,
                                                    float* __restrict__ out, int T, int nkh, int nvh, int K, float eps,
                                                    int commit, float* __restrict__ beta_out,
                                                    float* __restrict__ g_out, GdnKeep keep, GdnLazy lazy) {
    gdn_head<TW, KEEP>(blockIdx.x, qkv, x, wba, dt, ssm_a, state, z, ldz, nw, [&](size_t i, float v) { out[i] = v; }, T, nkh, nvh, K, eps, commit, beta_out, g_out, keep, lazy);
}

// Two cards, windows of 1 to 4 tokens: the recurrent core and its output matrix (Q8L, 2,048 x 2,048) in one launch, with the sum over the matrix's four parts and
// the rows for the other card. The core has 16 of the 56 blocks (a head each); meanwhile the other 40 take the whole matrix into their registers (4.5 MB), and
// a token's outputs are multiplied as soon as they are there. Words carry the launch's number: [NT][2048] outputs, then [4][NT][2048] parts.
// The core's blocks add up the parts when their heads are done
constexpr int GO_B = 56, GO_H = 16, GO_R = 13, GO_N = 2048;
__device__ __forceinline__ float go_get(const unsigned long long* p, unsigned long long w, unsigned tag, unsigned* err) {
    for (unsigned n = 0; (unsigned)(w >> 32) != tag; ++n) {
        if (n > 40000000u || (!(~n & 0xffff) && *(volatile unsigned*)err)) {
            *err = tag;
            break;
        }
        w = hct::ld_vol(p);
    }
    return __uint_as_float((unsigned)w);
}
// q8l_h2 that the compiler does not take out of the loop over the tokens: 13 rows decoded ahead do not fit in the registers
__device__ __forceinline__ void go_h2(const uint4& q, half2 (&f)[8]) {
    uint32_t v[4];
    asm volatile("xor.b32 %0, %1, 0x80808080;" : "=r"(v[0]) : "r"(q.x));
    asm volatile("xor.b32 %0, %1, 0x80808080;" : "=r"(v[1]) : "r"(q.y));
    asm volatile("xor.b32 %0, %1, 0x80808080;" : "=r"(v[2]) : "r"(q.z));
    asm volatile("xor.b32 %0, %1, 0x80808080;" : "=r"(v[3]) : "r"(q.w));
    const uint32_t cu = 0x64806480u;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t b = __byte_perm(v[k >> 1], 0x64646464u, k & 1 ? 0x4342 : 0x4140);
        f[k] = __hsub2(*(const half2*)&b, *(const half2*)&cu);
    }
}
// the blocks that hold the output matrix: its rows into registers, then a token after the other as its values arrive (ow); sums of a quarter of the columns to pw
__device__ __forceinline__ void go_matrix(const uint8_t* __restrict__ W, size_t rb, unsigned long long* ow, unsigned long long* pw, int T, unsigned tag, unsigned* err, int hold, int clk0) {
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5;
    const int m = blockIdx.x - GO_H, p = m & 3, r0 = ((m >> 2) * 16 + wi) * GO_R;
    __shared__ uint4 xs[64];
    __shared__ float xi[2];
    uint4 q[GO_R];
    uint32_t dd[(GO_R + 1) / 2];  // two fp16 scales a register
    while ((int)clock() - clk0 < hold) {}  // the core's gates and states first: both come over the same memory bus, and everything waits for them
#pragma unroll
    for (int r = 0; r < GO_R; ++r) {
        Q8Lw w;
        q8l_load(W + (size_t)min(r0 + r, GO_N - 1) * rb, p, lane, w);
        q[r] = w.q;
        dd[r / 2] = r & 1 ? dd[r / 2] | w.d << 16 : w.d;
    }
#pragma unroll 1
    for (int t = 0; t < T; ++t) {
        if (wi < 2) {
            const unsigned long long* const xp = ow + (size_t)t * GO_N + 512 * p + 256 * wi + 8 * lane;
            float v[8];
            ulonglong2 g[4];  // all asked for at once
#pragma unroll
            for (int i = 0; i < 4; ++i) g[i] = hct::vol2(xp + 2 * i);
#pragma unroll
            for (int i = 0; i < 4; ++i) v[2 * i] = go_get(xp + 2 * i, g[i].x, tag, err), v[2 * i + 1] = go_get(xp + 2 * i + 1, g[i].y, tag, err);
            float back;
            xs[((lane & 1) << 5) + 16 * wi + (lane >> 1)] = q8l_xh(make_float4(v[0], v[1], v[2], v[3]), make_float4(v[4], v[5], v[6], v[7]), back);
            if (lane == 0) xi[wi] = back;
        }
        __syncthreads();
        go_stamp(1 + 2 * min(t, 2));
        const uint4 a = xs[lane], b = xs[32 + lane];
        const float sc = xi[lane >> 4];
        float acc[16];
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            if (r >= GO_R) {
                acc[r] = 0.f;
                continue;
            }
            half2 f[8];
            go_h2(q[r], f);
            acc[r] = q8l_dot_h(f, a, b) * (__half2float(__ushort_as_half((unsigned short)(r & 1 ? dd[r / 2] >> 16 : dd[r / 2]))) * sc);
        }
        rs_stage<8, 16>(acc, lane);
        const float v = acc[0] + __shfl_xor_sync(0xffffffffu, acc[0], 1);
        const int row = r0 + (lane >> 1);
        if (!(lane & 1) && (lane >> 1) < GO_R && row < GO_N) pw[((size_t)p * T + t) * GO_N + row] = __float_as_uint(v) | (unsigned long long)tag << 32;
        __syncthreads();
        go_stamp(2 + 2 * min(t, 2));
    }
}
// the first blocks add up the quarters, a value a thread, and send them
// tag: the launch's own number, for the words within a card; mtag: the round's, for the rows that go to the other (several launches of a shared step have one round)
__device__ __forceinline__ void go_sum(const unsigned long long* pw, float* y, unsigned long long* mail, int T, unsigned tag, unsigned mtag, unsigned* err) {
#pragma unroll 1
    for (int i = blockIdx.x * 512 + threadIdx.x; i < T * GO_N; i += GO_H * 512) {  // more than 4 tokens: two rounds
        unsigned long long w[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) w[p] = hct::ld_vol(pw + (size_t)p * T * GO_N + i);
        float s = 0.f;
#pragma unroll
        for (int p = 0; p < 4; ++p) s += go_get(pw + (size_t)p * T * GO_N + i, w[p], tag, err);
        y[i] = s;
        mail_put(mail, i, s, mtag);
    }
}
template <int NT>
__device__ void go_matrix_all(const uint8_t* __restrict__ W, size_t rb, unsigned long long* ow, unsigned long long* pw, unsigned tag, unsigned* err, int hold, int clk0);
template <class TW, bool KEEP, int NT>
__global__ void __launch_bounds__(512, 1) k_gdn_out(const float* __restrict__ qkv, const float* __restrict__ x, const TW* __restrict__ wba, const float* __restrict__ dt,
                                                    const float* __restrict__ ssm_a, float* __restrict__ state, const float* __restrict__ z, int ldz,
                                                    const float* __restrict__ nw, int nkh, int K, float eps, int commit, float* __restrict__ beta_out,
                                                    float* __restrict__ g_out, GdnKeep keep, GdnLazy lazy, const uint8_t* __restrict__ W, size_t rb, float* __restrict__ y,
                                                    unsigned long long* words, unsigned long long* mail, unsigned tag, unsigned mtag, unsigned* err, int hold) {
    constexpr int T = NT;
    const int clk0 = clock();
    unsigned long long *const ow = words, *const pw = words + (size_t)T * GO_N;
    go_stamp(0);
    if (blockIdx.x < GO_H) {
        gdn_head<TW, KEEP>(blockIdx.x, qkv, x, wba, dt, ssm_a, state, z, ldz, nw, [&](size_t i, float v) { ow[i] = __float_as_uint(v) | (unsigned long long)tag << 32; }, T, nkh, GO_H, K,
                           eps, commit, beta_out, g_out, keep, lazy);
        go_stamp(2);
        go_sum(pw, y, mail, T, tag, mtag, err);
        go_stamp(3);
        return;
    }
    if (NT == 1) go_matrix(W, rb, ow, pw, T, tag, err, hold, clk0);
    else go_matrix_all<NT>(W, rb, ow, pw, tag, err, hold, clk0);
}

// Split-column k_gdn_fused4 with the exact per-column state-sum grouping: NP=4 row parts of 32 rows and CW=16
// state columns per 64-thread block (8 blocks per value head -> 256 blocks across all 56 SMs instead of 32 blocks).
// Gates use k_gdn_bg4 with k_gdn_fused4's exact 512-thread grouping; raw outputs use k_gdn_norm4 with the exact
// four-warp square-sum grouping and order. Every float operation per column is in the same order: bit-identical.
template <class TW>
__global__ void __launch_bounds__(512) k_gdn_bg4(const float* __restrict__ x, const TW* __restrict__ wba,
                                                const float* __restrict__ dt, const float* __restrict__ ssm_a,
                                                float* __restrict__ beta_out, float* __restrict__ g_out, int T, int nkh,
                                                int nvh, int K) {
    const int h = blockIdx.x, t = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5;
    const float* xt = x + (size_t)t * K;
    float pb = 0.f, pa = 0.f;
    for (int k = tid * 2; k < K; k += 1024) {
        const float2 xv = *(const float2*)(xt + k);
        float2 b, a;
        if (sizeof(TW) == 4) {
            b = *(const float2*)(wba + (size_t)h * K + k);
            a = *(const float2*)(wba + (size_t)(nvh + h) * K + k);
        } else {
            const uint32_t wb = *(const uint32_t*)(wba + (size_t)h * K + k);
            const uint32_t wa = *(const uint32_t*)(wba + (size_t)(nvh + h) * K + k);
            b = make_float2(__uint_as_float(wb << 16), __uint_as_float(wb & 0xffff0000u));
            a = make_float2(__uint_as_float(wa << 16), __uint_as_float(wa & 0xffff0000u));
        }
        pb = fmaf(b.x, xv.x, pb);
        pb = fmaf(b.y, xv.y, pb);
        pa = fmaf(a.x, xv.x, pa);
        pa = fmaf(a.y, xv.y, pa);
    }
    pb = warp_sum(pb);
    pa = warp_sum(pa);
    __shared__ float red[2][16];
    if (lane == 0) red[0][wi] = pb, red[1][wi] = pa;
    __syncthreads();
    if (tid == 0) {
        float b = 0.f, a = 0.f;
        for (int w = 0; w < 16; ++w) b += red[0][w], a += red[1][w];
        beta_out[(size_t)t * nvh + h] = sigm(b);
        g_out[(size_t)t * nvh + h] = softplus(a + dt[h]) * ssm_a[h];
    }
}

template <class TW, bool KEEP>
__global__ void __launch_bounds__(64) k_gdn_fused4x(const float* __restrict__ qkv, const float* __restrict__ x,
                                                     const TW* __restrict__ wba, const float* __restrict__ dt,
                                                     const float* __restrict__ ssm_a, float* __restrict__ state,
                                                     const float* __restrict__ z, int ldz, const float* __restrict__ nw,
                                                     float* __restrict__ out, int T, int nkh, int nvh, int K, float eps,
                                                     int commit, float* __restrict__ beta_out,
                                                     float* __restrict__ g_out, GdnKeep keep, GdnLazy lazy) {
    constexpr int NP = 4, CW = 16, RP = SD / NP;
    const int h = blockIdx.y, cb = blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5;
    const int jl = tid % CW, pp = tid / CW, j = cb * CW + jl;
    const int kh = h % nkh;
    const int C = 2 * nkh * SD + nvh * SD;
    float* S = state + (size_t)h * SD * SD + (size_t)pp * RP * SD;
    float s[RP];
#pragma unroll
    for (int i = 0; i < RP; ++i) s[i] = S[i * SD + j];
    __shared__ float kq[2][SD];
    __shared__ float part[2][NP][CW];
    const float scale = 1.0f / sqrtf((float)SD);
    for (int t = 0; t < lazy.n; ++t) {
        const float* row = lazy.c + (size_t)t * C;
        if (wi == 0) {
            const float* src = row + nkh * SD + kh * SD;
            float v[4], ss = 0.f;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                v[r] = src[lane + 32 * r];
                ss += v[r] * v[r];
            }
            ss = warp_sum(ss);
            const float sc = rsqrtf(ss / SD + eps / SD);
#pragma unroll
            for (int r = 0; r < 4; ++r) kq[0][lane + 32 * r] = (v[r] * sc) * (1.0f / sqrtf((float)SD));
        }
        const float vj = row[2 * nkh * SD + h * SD + j];
        const float beta = lazy.b[(size_t)t * nvh + h], eg = expf(lazy.g[(size_t)t * nvh + h]);
        __syncthreads();
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < RP; ++i) {
            s[i] *= eg;
            sum += s[i] * kq[0][pp * RP + i];
        }
        part[0][pp][jl] = sum;
        __syncthreads();
        sum = part[0][0][jl];
#pragma unroll
        for (int p = 1; p < NP; ++p) sum += part[0][p][jl];
        const float delta = (vj - sum) * beta;
#pragma unroll
        for (int i = 0; i < RP; ++i) s[i] += kq[0][pp * RP + i] * delta;
        __syncthreads();
    }
    if (lazy.n && !commit)
#pragma unroll
        for (int i = 0; i < RP; ++i) S[i * SD + j] = s[i];
    (void)wba; (void)dt; (void)ssm_a; (void)x; (void)K;
    for (int t = 0; t < T; ++t) {
        const float beta = beta_out[(size_t)t * nvh + h], eg = expf(g_out[(size_t)t * nvh + h]);
        const float* row = qkv + (size_t)t * C;
        if (wi < 2) {
            const float* src = row + (wi == 0 ? nkh * SD : 0) + kh * SD;
            float v[4], ss = 0.f;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                v[r] = src[lane + 32 * r];
                ss += v[r] * v[r];
            }
            ss = warp_sum(ss);
            const float sc = rsqrtf(ss / SD + eps / SD);
#pragma unroll
            for (int r = 0; r < 4; ++r) kq[wi][lane + 32 * r] = (v[r] * sc) * (1.0f / sqrtf((float)SD));
        }
        __syncthreads();
        const float vj = row[2 * nkh * SD + h * SD + j];
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < RP; ++i) {
            s[i] = __fmul_rn(s[i], eg);
            sum += s[i] * kq[0][pp * RP + i];
        }
        part[0][pp][jl] = sum;
        __syncthreads();
        sum = part[0][0][jl];
#pragma unroll
        for (int p = 1; p < NP; ++p) sum += part[0][p][jl];
        const float delta = (vj - sum) * beta;
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < RP; ++i) {
            s[i] = __fmaf_rn(kq[0][pp * RP + i], delta, s[i]);
            o += s[i] * kq[1][pp * RP + i];
        }
        part[1][pp][jl] = o;
        __syncthreads();
        o = part[1][0][jl];
#pragma unroll
        for (int p = 1; p < NP; ++p) o += part[1][p][jl];
        o *= scale;
        if (pp == 0) out[((size_t)t * nvh + h) * SD + j] = o;
        if (KEEP) {
            float* const D = (t == 0 ? keep.p[0] : t == 1 ? keep.p[1] : t == 2 ? keep.p[2] : keep.p[3]) + (h * SD + pp * RP) * SD + j;
#pragma unroll
            for (int i = 0; i < RP; ++i) D[i * SD] = s[i];
        }
    }
    if (commit)
#pragma unroll
        for (int i = 0; i < RP; ++i) S[i * SD + j] = s[i];
}

// gated RMS norm of k_gdn_fused4x's raw outputs, with k_gdn_fused4's four-warp grouping and sum order
__global__ void __launch_bounds__(128) k_gdn_norm4(const float* __restrict__ z, int ldz, const float* __restrict__ nw,
                                                   float* __restrict__ out, int nvh, float eps) {
    const int h = blockIdx.x, t = blockIdx.y, j = threadIdx.x;
    const int lane = j & 31, wi = j >> 5;
    float* const p = out + ((size_t)t * nvh + h) * SD;
    const float o = p[j];
    const float sq = warp_sum(o * o);
    __shared__ float red[4];
    if (lane == 0) red[wi] = sq;
    __syncthreads();
    const float tot = ((red[0] + red[1]) + red[2]) + red[3];
    const float rs = rsqrtf(tot / SD + eps);
    const float zz = z[(size_t)t * ldz + h * SD + j];
    p[j] = ((o * rs) * nw[j]) * sigm(zz);
}

// rmsnorm over each 128-value head, times the weight, times sigmoid(z) (build_norm_gated)
__global__ void k_gdn_out_norm(const float* __restrict__ o, const float* __restrict__ z, int ldz,
                               const float* __restrict__ w, float* __restrict__ out, int nvh, float eps) {
    const int th = blockIdx.x;  // t*nvh + h
    const int t = th / nvh, h = th % nvh;
    const int i = threadIdx.x;  // 128 threads
    const float x = o[(size_t)th * SD + i];
    const float ss = block_sum(x * x);
    const float scale = rsqrtf(ss / SD + eps);
    const float zz = z[(size_t)t * ldz + h * SD + i];
    out[(size_t)th * SD + i] = ((x * scale) * w[i]) * sigm(zz);
}

// ---------------------------------------------------------------- QSA attention

constexpr int HD = 256;

// in-place normalized Walsh-Hadamard transform of n values in shared memory (n threads)
__device__ void fwht_smem(float* v, int n, int tid) {
    for (int h = 1; h < n; h <<= 1) {
        __syncthreads();
        float a = 0.f, b = 0.f;
        int i = 0;
        const bool lead = (tid & h) == 0;
        if (lead) {
            i = tid;
            a = v[i];
            b = v[i + h];
        }
        __syncthreads();
        if (lead) {
            v[i] = a + b;
            v[i + h] = a - b;
        }
    }
    __syncthreads();
}

// blocks: (t, 0..n_head-1) q, (t, n_head..+n_kv-1) k, (t, n_head+n_kv..) v. 256 threads, one value each.
__device__ __forceinline__ void qsa_prep_block(int t, int hh, const float* __restrict__ qf, const float* __restrict__ kin, const float* __restrict__ vin,
                           const float* __restrict__ q_norm, const float* __restrict__ k_norm, float* __restrict__ q_out,
                           KVView kv, const int* __restrict__ dpos, int n_head, int n_kv, float eps, float rope_base, int n_rot,
                           int max_T, int s0, int s1, int s2, int s3) {
    const int d = threadIdx.x;
    // M-RoPE: the token's four positions (text-only they are equal, so this is the old single position)
    const int sect[4] = {s0, s1, s2, s3};
    const Pos4 pos{dpos[t], dpos[max_T + t], dpos[2 * max_T + t], dpos[3 * max_T + t]};
    __shared__ float buf[HD];
    const bool is_q = hh < n_head;
    const bool is_k = !is_q && hh < n_head + n_kv;
    float x;
    if (is_q) x = qf[(size_t)t * n_head * 2 * HD + hh * 2 * HD + d];
    else if (is_k) x = kin[(size_t)t * n_kv * HD + (hh - n_head) * HD + d];
    else x = vin[(size_t)t * n_kv * HD + (hh - n_head - n_kv) * HD + d];
    if (is_q || is_k) {
        const float ss = block_sum(x * x);
        const float scale = rsqrtf(ss / HD + eps);
        x = (x * scale) * (is_q ? q_norm[d] : k_norm[d]);
        // neox rope on the first n_rot dims: pairs (i, i + n_rot/2)
        buf[d] = x;
        __syncthreads();
        const int half = n_rot / 2;
        if (d < n_rot) {
            const int i = d < half ? d : d - half;
            const float theta_scale = powf(rope_base, -2.0f / n_rot);
            const float theta = (float)mrope_pos(pos, i, sect) * powf(theta_scale, (float)i);
            const float c = cosf(theta), s = sinf(theta);
            const float x0 = buf[i], x1 = buf[i + half];
            x = d < half ? x0 * c - x1 * s : x0 * s + x1 * c;
        }
        __syncthreads();
    }
    if (kv.int8) {
        // rotate: q and k by the 256 Hadamard, v by 64-blocks (llama.cpp's n_rot_k = 256, n_rot_v = 64)
        buf[d] = x;
        const int n = is_q || is_k ? HD : 64;
        const int base = is_q || is_k ? 0 : (d & ~63);
        __syncthreads();
        fwht_smem(buf + base, n, d - base);
        x = buf[d] * (is_q || is_k ? 0.0625f : 0.125f);
    }
    if (is_q) {
        q_out[((size_t)t * n_head + hh) * HD + d] = x;
        return;
    }
    const int h = is_k ? hh - n_head : hh - n_head - n_kv;
    void* cache = is_k ? kv.k : kv.v;
    if (kv.int8) {
        // q8_0 per 32 values; one warp is one block
        const float amax = warp_max(fabsf(x));
        const float dd = amax / 127.0f;
        const float id = dd ? 1.0f / dd : 0.0f;
        const int row = kv.ring > 0 ? pos.s % kv.ring : pos.s;
        block_q8_0* blk = (block_q8_0*)cache + ((size_t)row * n_kv + h) * (HD / 32) + d / 32;
        blk->qs[d % 32] = (int8_t)roundf(x * id);
        if ((d % 32) == 0) blk->d = __float2half(dd);
    } else {
        ((half*)cache)[((size_t)pos.s * n_kv + h) * HD + d] = __float2half(x);
    }
}

__global__ void k_qsa_prep(const float* __restrict__ qf, const float* __restrict__ kin, const float* __restrict__ vin,
                           const float* __restrict__ q_norm, const float* __restrict__ k_norm, float* __restrict__ q_out,
                           KVView kv, const int* __restrict__ dpos, int n_head, int n_kv, float eps, float rope_base, int n_rot,
                           int max_T, int s0, int s1, int s2, int s3) {
    qsa_prep_block(blockIdx.x, blockIdx.y, qf, kin, vin, q_norm, k_norm, q_out, kv, dpos, n_head, n_kv, eps, rope_base, n_rot, max_T, s0, s1, s2, s3);
}

__device__ __forceinline__ void load_kv8(const KVView& kv, const void* cache, size_t row, int lane, float* v) {
    if (kv.int8) {
        const block_q8_0* b = (const block_q8_0*)cache + row * (HD / 32) + lane / 4;
        const float d = __half2float(b->d);
        const int8_t* q = b->qs + (lane % 4) * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = (float)q[i] * d;
    } else {
        const uint4 u = *((const uint4*)((const half*)cache + row * HD) + lane);
        const half2* h2 = (const half2*)&u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(h2[i]);
            v[2 * i] = f.x;
            v[2 * i + 1] = f.y;
        }
    }
}

// streaming (kvs.h): where the K/V rows of cell p are, as one int: bits 31-30 = 0 ring row, 1 cache row, 2 system memory, 3 staging row
__device__ __forceinline__ int kvs_code(const KVView& kv, int p) {
    if (p >= kv.lo) return p % kv.ring;
    const int s = kv.slot[p >> 2];
    if (s < 0) return (int)(0x80000000u | (unsigned)p);
    return (s & KVS_STAGE) ? (int)(0xC0000000u | (unsigned)((s & ~KVS_STAGE) * 4 + (p & 3))) : (0x40000000 | (s * 4 + (p & 3)));
}
// the 272-byte row of head h of the K (val = 0) or V (val = 1) of a cell
__device__ __forceinline__ const block_q8_0* kvs_row(const KVView& kv, int code, int h, int val) {
    const unsigned w = (unsigned)code >> 30, r = (unsigned)code & 0x3FFFFFFFu;
    const uint8_t* b;
    if (w == 0) b = (const uint8_t*)(val ? kv.v : kv.k) + (size_t)(r >> 2) * kv.half;
    else if (w == 1) b = (val ? kv.cv : kv.ck) + (long)(r >> 2) * kv.cstep;
    else if (w == 3) b = (val ? kv.sv : kv.sk) + (size_t)(r >> 2) * kv.half;
    else b = kvs_host(kv, (int)(r >> 2)) + val * kv.half;
    return (const block_q8_0*)(b + (r & 3) * (kv.half / 4) + h * 272);
}

// grid (n_kv, n_chunks, T), 256 threads = 8 warps, warp w is q head kvh*8 + w (GQA group of 8). The chunk's keys go
// through shared memory 16 at a time: K dequantized to fp32 once for all 8 heads, V kept as int8 + scales. Scores:
// lanes l and l+16 each take half the dims of key l. Online softmax per warp; lane owns output dims 8*lane..+7.
// part: per (t, head, chunk): m, l, acc[256] (merged by k_qsa_combine)
constexpr int AT = 16;  // keys per tile
template <bool S>
__global__ void __launch_bounds__(256) k_qsa_attend(const float* __restrict__ q, KVView kv, float* __restrict__ part,
                                                    const int* __restrict__ dpos, int n_head, int n_kv, float scale,
                                                    const int* __restrict__ cells, const int* __restrict__ ncell,
                                                    int lmax, int cell_chunk) {
    const int kvh = blockIdx.x, c = blockIdx.y, t = blockIdx.z;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = kvh * 8 + w;
    // dims 128..255 of a row sit one float later (index d + (d >= 128)), rows HD + 2 apart: the score loop's 32 lanes
    // (key kr = lane & 15, half = lane >> 4) then read 32 different banks (2 kr + half + d); was 4-way conflicted
    __shared__ float qs[8][HD + 2];
    __shared__ float Kf[AT][HD + 2];
    __shared__ __align__(8) int8_t Vi[AT][HD];
    __shared__ float Vd[AT][HD / 32];
    __shared__ int pos_s[AT];
    const int nl = cells ? ncell[t] : -1;
    const int* cl = nl >= 0 ? cells + (size_t)t * lmax : nullptr;
    const int pos0 = *dpos;
    const int limit = nl >= 0 ? nl : pos0 + t + 1;
    // chunk length from the position alone for windows of up to 16 tokens: every window size splits the keys
    // the same way, so a verified token gets the same sums as when decoded alone
    // cell_chunk > 0 (NEO_ATTN_CELLS): a selected token's chunks have a fixed number of cells (about 2,050 whatever the position)
    const int chunk = nl >= 0 && cell_chunk > 0 ? cell_chunk
                                                : (pos0 + max((int)gridDim.z, 16) + (int)gridDim.y - 1) / (int)gridDim.y;
    const int p0 = c * chunk, p1 = min(limit, p0 + chunk);
    for (int i = threadIdx.x; i < 8 * HD; i += 256) qs[i / HD][i % HD + (i % HD >= 128)] = q[((size_t)t * n_head + kvh * 8) * HD + i];
    float m = -INFINITY, l = 0.f, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i0 = p0; i0 < p1; i0 += AT) {
        const int nk = min(AT, p1 - i0);
        __syncthreads();
        if (threadIdx.x < AT) {
            const int p = threadIdx.x < nk ? (cl ? cl[i0 + threadIdx.x] : i0 + threadIdx.x) : -1;
            pos_s[threadIdx.x] = S && p >= 0 ? kvs_code(kv, p) : p;
        }
        __syncthreads();
        {
            // thread: key r = tid/16, 16 values seg*16..+15
            const int r = threadIdx.x / 16, seg = threadIdx.x % 16;
            const int p = pos_s[r];
            if (S ? r < nk : p >= 0) {
                const size_t row = (size_t)p * n_kv + kvh;
                if (kv.int8) {
                    const block_q8_0* kb = (S ? kvs_row(kv, p, kvh, 0) : (const block_q8_0*)kv.k + row * (HD / 32)) + seg / 2;
                    const float d = __half2float(kb->d);
                    const int8_t* kq = kb->qs + (seg % 2) * 16;
#pragma unroll
                    for (int i = 0; i < 16; ++i) Kf[r][seg * 16 + (seg >= 8) + i] = (float)kq[i] * d;
                    const block_q8_0* vb = (S ? kvs_row(kv, p, kvh, 1) : (const block_q8_0*)kv.v + row * (HD / 32)) + seg / 2;
                    const int8_t* vq = vb->qs + (seg % 2) * 16;
#pragma unroll
                    for (int i = 0; i < 16; ++i) Vi[r][seg * 16 + i] = vq[i];
                    if ((seg % 2) == 0) Vd[r][seg / 2] = __half2float(vb->d);
                } else {
                    const half* kh = (const half*)kv.k + row * HD + seg * 16;
                    const half* vh = (const half*)kv.v + row * HD + seg * 16;
#pragma unroll
                    for (int i = 0; i < 16; ++i) Kf[r][seg * 16 + (seg >= 8) + i] = __half2float(kh[i]);
                    // f16 V: store as float through Kf-like path is not possible in int8 slots; use scale 1 and
                    // keep values in a second pass (below)
                    (void)vh;
                }
            }
        }
        __syncthreads();
        // scores
        const int kr = lane & 15, half_ = lane >> 4;
        float s = 0.f;
        {
            const float* kp = &Kf[kr][half_ * 129];
            const float* qp = &qs[w][half_ * 129];
#pragma unroll 8
            for (int d = 0; d < 128; ++d) s = fmaf(qp[d], kp[d], s);
        }
        s += __shfl_xor_sync(0xffffffffu, s, 16);
        s = kr < nk ? s * scale : -INFINITY;
        float mx = s;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        const float mn = fmaxf(m, mx);
        const float pl = kr < nk ? expf(s - mn) : 0.f;
        float ps = pl;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o);
        const float corr = expf(m - mn);
        l = l * corr + ps;
        m = mn;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] *= corr;
        for (int j = 0; j < nk; ++j) {
            const float pj = __shfl_sync(0xffffffffu, pl, j);
            if (kv.int8) {
                const float vd = Vd[j][lane / 4] * pj;
                const int2 vw = *(const int2*)&Vi[j][lane * 8];  // one 8-byte load, not 8 byte loads
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int wv = i < 4 ? vw.x : vw.y;
                    acc[i] = fmaf((float)((wv << (24 - 8 * (i & 3))) >> 24), vd, acc[i]);
                }
            } else {
                const half* vh = (const half*)kv.v + ((size_t)pos_s[j] * n_kv + kvh) * HD + lane * 8;
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[i] = fmaf(__half2float(vh[i]), pj, acc[i]);
            }
        }
    }
    const int nch = gridDim.y;
    float* o = part + (((size_t)t * n_head + h) * nch + c) * (HD + 2);
    if (lane == 0) {
        o[0] = m;
        o[1] = l;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) o[2 + lane * 8 + i] = acc[i];
}

// Prompt attention: grid (n_kv, n_chunks, ceil(T/TQ)); a block takes TQ consecutive tokens and the 8 q heads of one
// KV head, so each tile of AQ keys is dequantized into shared memory once for 8*TQ query rows. Warp w = head; lanes
// (l & 7) = key, (l >> 3) = quarter of the dims; each lane scores its key against the TQ tokens' queries. Causal
// limits per token; online softmax per (head, token); lane owns output dims 8*lane..+7.
constexpr int TQ = 4, AQ = 8;
__global__ void __launch_bounds__(256) k_qsa_attend_tq(const float* __restrict__ q, KVView kv, float* __restrict__ part,
                                                       const int* __restrict__ dpos, int T, int n_head, int n_kv,
                                                       float scale, const int* __restrict__ cells,
                                                       const int* __restrict__ ncell, int lmax) {
    const int kvh = blockIdx.x, c = blockIdx.y, t0 = blockIdx.z * TQ;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = kvh * 8 + w;
    __shared__ __align__(16) float qs[8][TQ][HD];
    __shared__ __align__(16) float Kf[AQ][HD + 4];
    __shared__ int8_t Vi[AQ][HD];
    __shared__ float Vd[AQ][HD / 32];
    __shared__ int pos_s[AQ];
    const int pos0 = *dpos;
    const int chunk = (pos0 + max(T, 16) + (int)gridDim.y - 1) / (int)gridDim.y;
    // per token: list (QSA selection) or dense causal range; the block's key range is the union
    int lim[TQ];
    const int* cl[TQ];
    int hi = 0;
#pragma unroll
    for (int j = 0; j < TQ; ++j) {
        const int t = min(t0 + j, T - 1);
        const int nl = cells ? ncell[t] : -1;
        cl[j] = nl >= 0 ? cells + (size_t)t * lmax : nullptr;
        lim[j] = t0 + j < T ? (nl >= 0 ? nl : pos0 + t + 1) : 0;
        hi = max(hi, lim[j]);
    }
    const bool sparse = cl[0] != nullptr;
    for (int i = threadIdx.x; i < 8 * TQ * HD; i += 256) {
        const int hh = i / (TQ * HD), j = (i / HD) % TQ, d = i % HD;
        const int t = min(t0 + j, T - 1);
        qs[hh][j][d] = q[((size_t)t * n_head + kvh * 8 + hh) * HD + d];
    }
    float m[TQ], l[TQ], acc[TQ][8];
#pragma unroll
    for (int j = 0; j < TQ; ++j) {
        m[j] = -INFINITY;
        l[j] = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[j][i] = 0.f;
    }
    const int p0 = c * chunk, p1 = min(hi, p0 + chunk);
    const int kr = lane & 7, qd = lane >> 3;
    for (int i0 = p0; i0 < p1; i0 += AQ) {
        const int nk = min(AQ, p1 - i0);
        __syncthreads();
        // sparse mode: the tokens of a group have their own lists; this kernel is only used dense or with one token
        if (threadIdx.x < AQ) pos_s[threadIdx.x] = threadIdx.x < nk ? (sparse ? cl[0][i0 + threadIdx.x] : i0 + threadIdx.x) : -1;
        __syncthreads();
        {
            const int r = threadIdx.x / 32, seg = threadIdx.x % 32;  // key r, 8 values seg*8..+7
            const int p = pos_s[r];
            if (p >= 0) {
                const size_t row = (size_t)p * n_kv + kvh;
                if (kv.int8) {
                    const block_q8_0* kb = (const block_q8_0*)kv.k + row * (HD / 32) + seg / 4;
                    const float d = __half2float(kb->d);
                    const int8_t* kq = kb->qs + (seg % 4) * 8;
#pragma unroll
                    for (int i = 0; i < 8; ++i) Kf[r][seg * 8 + i] = (float)kq[i] * d;
                    const block_q8_0* vb = (const block_q8_0*)kv.v + row * (HD / 32) + seg / 4;
                    const int8_t* vq = vb->qs + (seg % 4) * 8;
#pragma unroll
                    for (int i = 0; i < 8; ++i) Vi[r][seg * 8 + i] = vq[i];
                    if ((seg % 4) == 0) Vd[r][seg / 4] = __half2float(vb->d);
                } else {
                    const half* kh = (const half*)kv.k + row * HD + seg * 8;
#pragma unroll
                    for (int i = 0; i < 8; ++i) Kf[r][seg * 8 + i] = __half2float(kh[i]);
                }
            }
        }
        __syncthreads();
        float s[TQ];
        {
            const float* kp = &Kf[kr][qd * 64];
#pragma unroll
            for (int j = 0; j < TQ; ++j) {
                const float* qp = &qs[w][j][qd * 64];
                float a = 0.f;
#pragma unroll 8
                for (int d = 0; d < 64; ++d) a = fmaf(qp[d], kp[d], a);
                a += __shfl_xor_sync(0xffffffffu, a, 8);
                a += __shfl_xor_sync(0xffffffffu, a, 16);
                const int p = pos_s[kr];
                s[j] = (kr < nk && i0 + kr < lim[j]) ? a * scale : -INFINITY;
                (void)p;
            }
        }
#pragma unroll
        for (int j = 0; j < TQ; ++j) {
            float mx = s[j];
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float mn = fmaxf(m[j], mx);
            const float pl = s[j] == -INFINITY ? 0.f : expf(s[j] - mn);
            float ps = pl;
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o);
            const float corr = mn == -INFINITY ? 1.f : expf(m[j] - mn);
            l[j] = l[j] * corr + ps;
            m[j] = mn;
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[j][i] *= corr;
            for (int k = 0; k < nk; ++k) {
                const float pk = __shfl_sync(0xffffffffu, pl, k);
                if (kv.int8) {
                    const float vd = Vd[k][lane / 4] * pk;
                    const int8_t* vr = &Vi[k][lane * 8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc[j][i] = fmaf((float)vr[i], vd, acc[j][i]);
                } else {
                    const half* vh = (const half*)kv.v + ((size_t)pos_s[k] * n_kv + kvh) * HD + lane * 8;
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc[j][i] = fmaf(__half2float(vh[i]), pk, acc[j][i]);
                }
            }
        }
    }
    const int nch = gridDim.y;
#pragma unroll
    for (int j = 0; j < TQ; ++j) {
        const int t = t0 + j;
        if (t >= T) break;
        float* o = part + (((size_t)t * n_head + h) * nch + c) * (HD + 2);
        if (lane == 0) {
            o[0] = m[j];
            o[1] = l[j];
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) o[2 + lane * 8 + i] = acc[j][i];
    }
}

// merge the chunks of (t, head); undo the V rotation for int8
// q8_0 byte b of a 16-bit word w (bytes already XORed with 0x80) as an exact float: 2^23 + 128 + q - (2^23 + 128)
__device__ __forceinline__ float gn_q8f(uint32_t w, int i) {
    return __int_as_float((int)__byte_perm(w, 0x4B000000u, 0x7540 | i)) - 8388736.f;
}
// 16 values [16 seg, +16) of a q8_0 cache row (8 blocks of 32) as floats q * d, in two-byte loads (34-byte blocks)
__device__ __forceinline__ void gn_kv16(const block_q8_0* row, int seg, float* v) {
    const block_q8_0* b = row + seg / 2;
    const float d = __half2float(b->d);
    const uint16_t* w = (const uint16_t*)(b->qs + (seg % 2) * 16);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const uint32_t x = (uint32_t)w[e] ^ 0x8080u;
        v[2 * e] = gn_q8f(x, 0) * d;
        v[2 * e + 1] = gn_q8f(x, 1) * d;
    }
}

// Sparse prompt attention (QSA cell lists, windows of 17+ tokens, int8 cache; NEO_ATTN_S, default on): grid
// (n_kv, n_chunks, T), one token and the 8 q heads of one KV head per block. Keys go in sub-chunks of up to SC:
// pass 1 scores every key of the sub-chunk against the 8 heads (each K tile dequantized to fp32 in shared memory once
// for all heads; thread = 2 heads x 2 keys x one 32-dim q8_0 block, the partial dots summed over the 8 blocks by
// shuffles), then one softmax update per head (running max, the output rescaled once per sub-chunk), then pass 2
// adds p v (each V tile dequantized once; thread = 4 heads x 2 dims). fp32 throughout, the same products as
// k_qsa_attend regrouped (and v = q d formed before the multiply by p). Output as k_qsa_attend (k_qsa_combine).
constexpr int SC = 256, ST = 16;
// gn_kv16 in two halves, so that the loads of the next tile can be issued before the current one is used: the raw
// 16-bit words, then the same conversion (the same floats)
struct KvRaw {
    uint32_t w[8], d;
};
__device__ __forceinline__ void kv16_load(const block_q8_0* row, int seg, KvRaw& r) {
    const block_q8_0* b = row + seg / 2;
    r.d = *(const uint16_t*)&b->d;
    const uint16_t* w = (const uint16_t*)(b->qs + (seg % 2) * 16);
#pragma unroll
    for (int e = 0; e < 8; ++e) r.w[e] = w[e];
}
__device__ __forceinline__ void kv16_conv(const KvRaw& r, float* v) {
    const float d = __half2float(__ushort_as_half((unsigned short)r.d));
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const uint32_t x = r.w[e] ^ 0x8080u;
        v[2 * e] = gn_q8f(x, 0) * d;
        v[2 * e + 1] = gn_q8f(x, 1) * d;
    }
}
template <bool S_, bool PF>
__global__ void __launch_bounds__(256, PF ? 2 : 1) k_qsa_attend_s(const float* __restrict__ q, KVView kv, float* __restrict__ part,
                                                      const int* __restrict__ dpos, int T, int n_head, int n_kv,
                                                      float scale, const int* __restrict__ cells,
                                                      const int* __restrict__ ncell, int lmax, int t1) {
    const int kvh = blockIdx.x, c = blockIdx.y, t = t1 + blockIdx.z, tid = threadIdx.x;
    __shared__ __align__(16) float buf[ST][HD];  // K tile (32-dim block b rotated by 4 b floats) or V tile
    __shared__ __align__(16) float S[SC][8];     // scores, then probabilities, [key][head]
    __shared__ float Mh[8], Lh[8], Ch[8];
    __shared__ int pos_s[SC];
    const int nl = cells ? ncell[t] : -1;
    const int* cl = nl >= 0 ? cells + (size_t)t * lmax : nullptr;
    const int pos0 = *dpos;
    const int limit = nl >= 0 ? nl : pos0 + t + 1;
    const int chunk = (pos0 + max(T, 16) + (int)gridDim.y - 1) / (int)gridDim.y;
    const int p0 = c * chunk, p1 = min(limit, p0 + chunk);
    const int ds = tid & 7, kp = (tid >> 3) & 7, hp = tid >> 6;  // scores: block ds, keys 2kp+{0,1}, heads 2hp+{0,1}
    const int hq = tid >> 7, dv = (tid & 127) * 2;                // values: heads 4hq..+3, dims dv, dv+1
    float qr[2][32];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int i = 0; i < 32; i += 4) {
            const float4 x = *(const float4*)(q + ((size_t)t * n_head + kvh * 8 + 2 * hp + h) * HD + ds * 32 + i);
            qr[h][i] = x.x, qr[h][i + 1] = x.y, qr[h][i + 2] = x.z, qr[h][i + 3] = x.w;
        }
    float acc[4][2] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};
    if (tid < 8) Mh[tid] = -INFINITY, Lh[tid] = 0.f;
    for (int s0 = p0; s0 < p1; s0 += SC) {
        const int ns = min(SC, p1 - s0);
        __syncthreads();
        for (int i = tid; i < ns; i += 256) {
            const int p = cl ? cl[s0 + i] : s0 + i;
            pos_s[i] = S_ ? kvs_code(kv, p) : p;
        }
        __syncthreads();
        // PF: the next tile's words are requested before the current tile is multiplied
        const int lr = tid >> 4, lseg = tid & 15;
        auto krow = [&](int k) {
            return S_ ? kvs_row(kv, pos_s[k], kvh, 0) : (const block_q8_0*)kv.k + ((size_t)pos_s[k] * n_kv + kvh) * (HD / 32);
        };
        auto vrow = [&](int k) {
            return S_ ? kvs_row(kv, pos_s[k], kvh, 1) : (const block_q8_0*)kv.v + ((size_t)pos_s[k] * n_kv + kvh) * (HD / 32);
        };
        KvRaw nx;
        if (PF && lr < ns) kv16_load(krow(lr), lseg, nx);
        for (int k0 = 0; k0 < ns; k0 += ST) {  // pass 1: scores
            const int nk = min(ST, ns - k0);
            {
                const int r = tid >> 4, seg = tid & 15;
                if (r < nk) {
                    float v[16];
                    if (PF) kv16_conv(nx, v);
                    else gn_kv16(krow(k0 + r), seg, v);
                    const int bb = seg / 2, i0 = (seg % 2) * 16;
#pragma unroll
                    for (int e = 0; e < 16; e += 4)
                        *(float4*)&buf[r][bb * 32 + ((i0 + e + 4 * bb) & 31)] = make_float4(v[e], v[e + 1], v[e + 2], v[e + 3]);
                }
            }
            __syncthreads();
            if (PF && k0 + ST + lr < ns) kv16_load(krow(k0 + ST + lr), lseg, nx);
            float sc[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
#pragma unroll
            for (int i = 0; i < 32; i += 4) {
                const int o = ds * 32 + ((i + 4 * ds) & 31);
                const float4 a = *(const float4*)&buf[2 * kp][o], b = *(const float4*)&buf[2 * kp + 1][o];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    sc[h][0] = fmaf(qr[h][i], a.x, sc[h][0]);
                    sc[h][0] = fmaf(qr[h][i + 1], a.y, sc[h][0]);
                    sc[h][0] = fmaf(qr[h][i + 2], a.z, sc[h][0]);
                    sc[h][0] = fmaf(qr[h][i + 3], a.w, sc[h][0]);
                    sc[h][1] = fmaf(qr[h][i], b.x, sc[h][1]);
                    sc[h][1] = fmaf(qr[h][i + 1], b.y, sc[h][1]);
                    sc[h][1] = fmaf(qr[h][i + 2], b.z, sc[h][1]);
                    sc[h][1] = fmaf(qr[h][i + 3], b.w, sc[h][1]);
                }
            }
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    float s = sc[h][kk];
                    s += __shfl_xor_sync(0xffffffffu, s, 1);
                    s += __shfl_xor_sync(0xffffffffu, s, 2);
                    s += __shfl_xor_sync(0xffffffffu, s, 4);
                    if (ds == 0 && 2 * kp + kk < nk) S[k0 + 2 * kp + kk][2 * hp + h] = s * scale;
                }
            __syncthreads();
        }
        {  // softmax update: warp w = head w
            const int w = tid >> 5, lane = tid & 31;
            float mx = -INFINITY;
            for (int k = lane; k < ns; k += 32) mx = fmaxf(mx, S[k][w]);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float mo = Mh[w], mn = fmaxf(mo, mx);
            float ps = 0.f;
            for (int k = lane; k < ns; k += 32) {
                const float p = expf(S[k][w] - mn);
                S[k][w] = p;
                ps += p;
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o);
            __syncwarp();
            if (lane == 0) {
                const float corr = expf(mo - mn);
                Ch[w] = corr;
                Lh[w] = Lh[w] * corr + ps;
                Mh[w] = mn;
            }
        }
        __syncthreads();
        if (PF && lr < ns) kv16_load(vrow(lr), lseg, nx);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float cr = Ch[4 * hq + h];
            acc[h][0] *= cr;
            acc[h][1] *= cr;
        }
        for (int k0 = 0; k0 < ns; k0 += ST) {  // pass 2: values
            const int nk = min(ST, ns - k0);
            {
                const int r = tid >> 4, seg = tid & 15;
                if (r < nk) {
                    float v[16];
                    if (PF) kv16_conv(nx, v);
                    else gn_kv16(vrow(k0 + r), seg, v);
#pragma unroll
                    for (int e = 0; e < 16; e += 4)
                        *(float4*)&buf[r][seg * 16 + e] = make_float4(v[e], v[e + 1], v[e + 2], v[e + 3]);
                }
            }
            __syncthreads();
            if (PF && k0 + ST + lr < ns) kv16_load(vrow(k0 + ST + lr), lseg, nx);
            for (int j = 0; j < nk; ++j) {
                const float2 v = *(const float2*)&buf[j][dv];
                const float4 p = *(const float4*)&S[k0 + j][4 * hq];
                acc[0][0] = fmaf(p.x, v.x, acc[0][0]);
                acc[0][1] = fmaf(p.x, v.y, acc[0][1]);
                acc[1][0] = fmaf(p.y, v.x, acc[1][0]);
                acc[1][1] = fmaf(p.y, v.y, acc[1][1]);
                acc[2][0] = fmaf(p.z, v.x, acc[2][0]);
                acc[2][1] = fmaf(p.z, v.y, acc[2][1]);
                acc[3][0] = fmaf(p.w, v.x, acc[3][0]);
                acc[3][1] = fmaf(p.w, v.y, acc[3][1]);
            }
            __syncthreads();
        }
    }
    __syncthreads();
    const int nch = gridDim.y;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        float* o = part + (((size_t)t * n_head + kvh * 8 + 4 * hq + h) * nch + c) * (HD + 2);
        if ((tid & 127) == 0) {
            o[0] = Mh[4 * hq + h];
            o[1] = Lh[4 * hq + h];
        }
        o[2 + dv] = acc[h][0];
        o[2 + dv + 1] = acc[h][1];
    }
}

__global__ void k_qsa_combine(const float* __restrict__ part, float* __restrict__ out, int n_head, int nch,
                              int int8, int prow, int pat) {
    const int t = blockIdx.x, h = blockIdx.y;
    const int d = threadIdx.x;  // 256 threads
    const float* p = part + ((size_t)t * n_head + h) * nch * prow;
    float M = -INFINITY;
    for (int c = 0; c < nch; ++c) M = fmaxf(M, p[c * prow]);
    float L = 0.f, acc = 0.f;
    for (int c = 0; c < nch; ++c) {
        const float mc = p[c * prow];
        if (mc == -INFINITY) continue;
        const float f = expf(mc - M);
        L += p[c * prow + 1] * f;
        acc += p[c * prow + pat + d] * f;
    }
    float x = acc / L;
    if (int8) {
        __shared__ float buf[HD];
        buf[d] = x;
        __syncthreads();
        fwht_smem(buf + (d & ~63), 64, d & 63);
        x = buf[d] * 0.125f;
    }
    out[((size_t)t * n_head + h) * HD + d] = x;
}

// The end of an attention layer on two cards, windows of 1 to 4 tokens, in one launch: k_qsa_combine and k_gate_sigmoid_mul (two heads of a token a block, 256 threads each)
// in the first blocks, the output matrix in the others (go_matrix), its sums and the rows for the other card. part: [token][head][chunk][m, l, 256 values]
// go_matrix when all tokens' values come at once: a weight is decoded once for all of them
template <int NT>
__device__ __forceinline__ void go_matrix_all(const uint8_t* __restrict__ W, size_t rb, unsigned long long* ow, unsigned long long* pw, unsigned tag, unsigned* err, int hold, int clk0) {
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5, m = blockIdx.x - GO_H, p = m & 3, r0 = ((m >> 2) * 16 + wi) * GO_R;
    __shared__ uint4 xs[NT][64];
    __shared__ float xi[NT][2];
    uint4 q[GO_R];
    uint32_t dd[(GO_R + 1) / 2];  // two fp16 scales a register
    while ((int)clock() - clk0 < hold) {}
#pragma unroll
    for (int r = 0; r < GO_R; ++r) {
        Q8Lw w;
        q8l_load(W + (size_t)((r0 + r) & (GO_N - 1)) * rb, p, lane, w);  // always: loads under a predicate wait for each other (rec.cuh)
        q[r] = w.q;
        dd[r / 2] = r & 1 ? dd[r / 2] | w.d << 16 : w.d;
    }
    if (wi < 2 * NT) {
        const int t = wi >> 1, h = wi & 1;
        const unsigned long long* const xp = ow + (size_t)t * GO_N + 512 * p + 256 * h + 8 * lane;
        const ulonglong2 g0 = hct::vol2(xp), g1 = hct::vol2(xp + 2), g2 = hct::vol2(xp + 4), g3 = hct::vol2(xp + 6);
        const float4 a = make_float4(go_get(xp, g0.x, tag, err), go_get(xp + 1, g0.y, tag, err), go_get(xp + 2, g1.x, tag, err), go_get(xp + 3, g1.y, tag, err));
        const float4 b = make_float4(go_get(xp + 4, g2.x, tag, err), go_get(xp + 5, g2.y, tag, err), go_get(xp + 6, g3.x, tag, err), go_get(xp + 7, g3.y, tag, err));
        float back;
        xs[t][((lane & 1) << 5) + 16 * h + (lane >> 1)] = q8l_xh(a, b, back);
        if (lane == 0) xi[t][h] = back;
    }
    __syncthreads();
    constexpr int NB = NT > 4 ? (NT + 1) / 2 : NT;  // more than 4 tokens: in two groups, the sums of all do not fit in the registers
#pragma unroll 1
    for (int t0 = 0; t0 < NT; t0 += NB)
#pragma unroll
    for (int g = 0; g < 2; ++g) {  // 8 rows, then the other 5
        float acc[NB][8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int k = 8 * g + r;
            if (k >= GO_R) {
#pragma unroll
                for (int t = 0; t < NB; ++t) acc[t][r] = 0.f;
                continue;
            }
            half2 f[8];
            uint4 z = q[k];
            if (NT > 4) asm volatile("mov.b32 %0, %4; mov.b32 %1, %5; mov.b32 %2, %6; mov.b32 %3, %7;" : "=&r"(z.x), "=&r"(z.y), "=&r"(z.z), "=&r"(z.w) : "r"(q[k].x), "r"(q[k].y), "r"(q[k].z), "r"(q[k].w));  // decoded in the loop over the groups, not before it
            q8l_h2(z, f);
            const float d = __half2float(__ushort_as_half((unsigned short)(k & 1 ? dd[k / 2] >> 16 : dd[k / 2])));
#pragma unroll
            for (int t = 0; t < NB; ++t) {
                const int c = NT <= 4 ? t : min(t0 + t, NT - 1);
                acc[t][r] = q8l_dot_h(f, xs[c][lane], xs[c][32 + lane]) * (d * xi[c][lane >> 4]);
            }
        }
#pragma unroll
        for (int t = 0; t < NB; ++t) {
            rs_stage<4, 16>(acc[t], lane);
            float v = acc[t][0];
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            const int k = 8 * g + (lane >> 2), row = r0 + k;
            if (!(lane & 3) && k < GO_R && row < GO_N && t0 + t < NT) pw[((size_t)p * NT + t0 + t) * GO_N + row] = __float_as_uint(v) | (unsigned long long)tag << 32;
        }
    }
}
#include "rec.cuh"
#include "attidx.cuh"
// TILE: the parts are k_att_tile's, 56 a head, whose values begin at a multiple of 16 bytes. IDX: the index keys too, stored in so many bits (0: no)
template <int NT, bool TILE, int IDX = 0>
__global__ void __launch_bounds__(512, 1) k_att_out(const float* __restrict__ part, const float* __restrict__ qf, int n_head, int nch, const uint8_t* __restrict__ W, size_t rb,
                                                    float* __restrict__ y, unsigned long long* words, unsigned long long* mail, unsigned tag, unsigned mtag, unsigned* err, int hold, int prow, int pat, AttPre pre) {  // prow, pat: floats of a row of part, where its values begin
    constexpr int T = NT;
    const int tid = threadIdx.x, clk0 = clock();
    unsigned long long *const ow = words, *const pw = words + (size_t)T * GO_N;
    if (blockIdx.x < GO_H) {
        constexpr int NC = 64;
        __shared__ float ms[2][NC], ls[2][NC], fs[2][NC], buf[2][HD], tot[2];
        const int u = tid >> 8, d = tid & 255;
        const bool keys = IDX != 0 && blockIdx.x >= GO_H - AI_B;
        if constexpr (IDX != 0 && NT <= 3)
            if (keys) att_index<NT, IDX>(pre, blockIdx.x - (GO_H - AI_B));
#pragma unroll 1
        for (int th = blockIdx.x * 2 + u; th < T * n_head; th += 2 * GO_H) {  // more than 4 tokens: two rounds
            const int t = th / n_head, h = th % n_head;
            const float* const p = part + (size_t)th * nch * prow;
            if constexpr (TILE) {
                // A warp half of the head's columns, 4 a lane, of 14 parts; the four sums over parts meet in shared memory. Every load is made and takes 16 bytes. (A column a thread and all parts of it:
                // 58 loads of 4 bytes each, under a condition, for which the compiler has six counters)
                constexpr int CH = 56, CS = CH / 4;
                __shared__ __align__(16) float4 pb[2][4][HD / 4];
                __shared__ float mw[2][2], tp[2][2];
                const int wq = d >> 5, lane = d & 31, set = wq >> 1, q4 = 32 * (wq & 1) + lane;
                const bool is = d < CH;
                const float4 ml = ldf4_if((const float4*)(p + d * prow), is);
                const float g = __ldcg(qf + (size_t)t * n_head * 2 * HD + h * 2 * HD + HD + d);
                float4 v[CS];
#pragma unroll
                for (int c = 0; c < CS; ++c) v[c] = __ldcg((const float4*)(p + (CS * set + c) * prow + pat) + q4);
                float mx = is ? ml.x : -INFINITY;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                if (wq < 2 && lane == 0) mw[u][wq] = mx;
                __syncthreads();
                const float f = is && ml.x != -INFINITY ? expf(ml.x - fmaxf(mw[u][0], mw[u][1])) : 0.f, s1 = warp_sum(is ? ml.y * f : 0.f);
                if (is) fs[u][d] = f;
                if (wq < 2 && lane == 0) tp[u][wq] = s1;
                __syncthreads();
                float4 a4 = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                for (int c = 0; c < CS; ++c) {
                    const float w = fs[u][CS * set + c];
                    a4 = make_float4(fmaf(v[c].x, w, a4.x), fmaf(v[c].y, w, a4.y), fmaf(v[c].z, w, a4.z), fmaf(v[c].w, w, a4.w));
                }
                pb[u][set][q4] = a4;
                __syncthreads();
                const float* const b0 = (const float*)pb[u] + d;
                buf[u][d] = ((b0[0] + b0[HD]) + (b0[2 * HD] + b0[3 * HD])) / (tp[u][0] + tp[u][1]);
                __syncthreads();
                fwht_smem(buf[u] + (d & ~63), 64, d & 63);
                ow[((size_t)t * n_head + h) * HD + d] = __float_as_uint(buf[u][d] * 0.125f * sigm(g)) | (unsigned long long)tag << 32;
                if (NT > 4) __syncthreads();
                continue;
            }
            const bool is = d < nch;
            const float m = ldf_if(p + d * prow, is), l = ldf_if(p + d * prow + 1, is);
            const float g = __ldcg(qf + (size_t)t * n_head * 2 * HD + h * 2 * HD + HD + d);
            // the first chunks' values are on their way while the factors are made
            float mx = is ? m : -INFINITY;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            if (d < NC) ms[u][d] = mx, ls[u][d] = is ? l : 0.f;
            __syncthreads();
            if (d < NC) {
                const float M = fmaxf(ms[u][0], ms[u][32]);
                fs[u][d] = is && m != -INFINITY ? expf(m - M) : 0.f;
            }
            __syncthreads();
            if (d == 0) {
                float L = 0.f;
#pragma unroll 8
                for (int c = 0; c < NC; ++c) L += ls[u][c] * fs[u][c];
                tot[u] = L;
            }
            float acc = 0.f;
#pragma unroll 1
            for (int c0 = 0; c0 < nch; c0 += 32) {
                float v[32];
#pragma unroll
                for (int c = 0; c < 32; ++c) v[c] = ldf_if(p + (c0 + c) * prow + pat + d, c0 + c < nch);
#pragma unroll
                for (int c = 0; c < 32; ++c) acc += v[c] * (c0 + c < nch ? fs[u][(c0 + c) & (NC - 1)] : 0.f);
            }
            __syncthreads();
            buf[u][d] = acc / tot[u];
            __syncthreads();
            fwht_smem(buf[u] + (d & ~63), 64, d & 63);
            ow[((size_t)t * n_head + h) * HD + d] = __float_as_uint(buf[u][d] * 0.125f * sigm(g)) | (unsigned long long)tag << 32;
            if (NT > 4) __syncthreads();  // the block's memory is used again
        }
        if constexpr (IDX != 0 && NT >= 4) {  // every head block has heads: behind them, while the matrix' blocks work
            __syncthreads();
            if (keys) att_index<NT, IDX>(pre, blockIdx.x - (GO_H - AI_B));
        }
        go_sum(pw, y, mail, T, tag, mtag, err);
        return;
    }
    go_matrix_all<NT>(W, rb, ow, pw, tag, err, hold, clk0);
}

// What an attention layer does before it attends, windows of 1 to 4 tokens, in one launch: k_qsa_prep, and beside it the index keys: their matrix (BF16, 128 x 2,048; blocks 0 to 15,
// a warp a row), then the mean, norm and rotation of the block of four cells that the window ends, if it ends one (block 16, which waits for the rows as words with the launch's
// number), and the raw keys that later windows need (ring). As k_matvec_p, k_reduce, k_idx_pool and k_idx_ring; the matrix' sums in another order
template <int NT, int BITS>
__global__ void __launch_bounds__(HD, 1) k_att_pre(const float* __restrict__ qf, const float* __restrict__ kin, const float* __restrict__ vin, const float* __restrict__ q_norm,
                                                   const float* __restrict__ k_norm, float* __restrict__ q_out, KVView kv, const int* __restrict__ dpos, int n_head, int n_kv, float eps,
                                                   float rope_base, int n_rot, int max_T, int s0, int s1, int s2, int s3, const uint16_t* __restrict__ Wi, const float* __restrict__ x, float* ring,
                                                   uint8_t* __restrict__ pk, size_t kst, const float* __restrict__ w, const int* __restrict__ dpos_all, int max_ctx, unsigned long long* words,
                                                   unsigned tag, unsigned* err) {
    constexpr int ROWS = 16, ID = idxk::ID;
    const int b = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wi = tid >> 5, pos0 = dpos[3 * max_T];
    if (b < ROWS) {
        constexpr int NB = NT < 4 ? NT : 4;  // tokens at a time
        __shared__ __align__(16) float4 xs[NB][512];  // as they lie in x: a lane reads entry 32 i + lane, next to its neighbours'
        const int row = b * 8 + wi;
        uint2 g[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) g[i] = __ldcg((const uint2*)(Wi + (size_t)row * 2048 + 128 * i + 4 * lane));
#pragma unroll 1
        for (int t0 = 0; t0 < NT; t0 += NB) {
        const int nb = min(NT - t0, NB);
#pragma unroll 1
        for (int i = tid; i < nb * 512; i += HD) xs[i >> 9][i & 511] = __ldcg((const float4*)(x + (size_t)(t0 + (i >> 9)) * 2048) + (i & 511));
        __syncthreads();
#pragma unroll 1
        for (int t = 0; t < nb; ++t) {
            float a = 0.f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float4 y = xs[t][32 * i + lane];
                a = fmaf(__uint_as_float(g[i].x << 16), y.x, a), a = fmaf(__uint_as_float(g[i].x & 0xffff0000u), y.y, a);
                a = fmaf(__uint_as_float(g[i].y << 16), y.z, a), a = fmaf(__uint_as_float(g[i].y & 0xffff0000u), y.w, a);
            }
            a = warp_sum(a);
            if (lane == 0) words[(t0 + t) * ID + row] = __float_as_uint(a) | (unsigned long long)tag << 32, ring[((pos0 + t0 + t) % IDX_RING) * ID + row] = a;
        }
        if (NT > 4) __syncthreads();
        }
        return;
    }
    constexpr int LAST = NT > 4 ? 2 : 1;  // whole blocks of cells that a window can end
    if (b < ROWS + LAST) {
        const int k = (pos0 + NT) / 4 - 1 - (b - ROWS), f = 4 * k, d = tid & (ID - 1);  // the last whole block of cells
        if (k < 0 || f + 3 < pos0) return;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int p = f + i;
            const unsigned long long* const wp = words + (size_t)(p - pos0) * ID + d;
            v[i] = p >= pos0 ? go_get(wp, hct::ld_vol(wp), tag, err) : ring[(p % IDX_RING) * ID + d];
        }
        const float mean = (((v[0] + v[1]) + v[2]) + v[3]) * 0.25f;
        const Pos4 p4{dpos_all[f], dpos_all[max_ctx + f], dpos_all[2 * max_ctx + f], f};
        const int sect[4] = {s0, s1, s2, s3};
        idxk::pk_store<BITS>(pk, k, kst, d, idxk::norm_rope4(mean, w, d, p4, sect, eps, rope_base, n_rot));
        return;
    }
    const int u = b - ROWS - LAST, per = n_head + 2 * n_kv;
    qsa_prep_block(u / per, u % per, qf, kin, vin, q_norm, k_norm, q_out, kv, dpos, n_head, n_kv, eps, rope_base, n_rot, max_T, s0, s1, s2, s3);
}

__global__ void k_gate_sigmoid_mul(float* __restrict__ o, const float* __restrict__ qf, int n_head) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;  // < n_head*256
    const int h = i / HD, d = i % HD;
    o[(size_t)t * n_head * HD + i] *= sigm(qf[(size_t)t * n_head * 2 * HD + h * 2 * HD + HD + d]);
}

// Prompts: k_gdn_out_norm with 8 values a lane, and only the fp16 form of the output (k_xprep's) for the matrix that reads it. A piece of 256
// values is two heads. The squares are added in block_sum's order over the bits of the index: 4, 3, 2, 1, 0, 6, 5. The same values
__global__ void __launch_bounds__(256) k_gdn_out_prep(const float* __restrict__ o, const float* __restrict__ z, int ldz, const float* __restrict__ w,
                                                      int T, int nvh, float eps, __half* __restrict__ xh, float* __restrict__ sinv,
                                                      float* __restrict__ xs16) {
    const long p = (long)blockIdx.x * 8 + (threadIdx.x >> 5);
    const int pt = nvh * SD / 256, lane = threadIdx.x & 31;
    if (p >= (long)T * pt) return;
    const int t = (int)(p / pt), b = (int)(p % pt), i = lane * 8;
    float x[8], u[8], g[8], s[8];
    ld8(o + (size_t)p * 256 + i, x), ld8(z + (size_t)t * ldz + b * 256 + i, g), ld8(w + (i & 127), u);
#pragma unroll
    for (int e = 0; e < 8; ++e) s[e] = x[e] * x[e];
#pragma unroll
    for (int q = 2; q; q >>= 1)
#pragma unroll
        for (int e = 0; e < 8; ++e) s[e] += __shfl_xor_sync(0xffffffffu, s[e], q);
#pragma unroll
    for (int q = 4; q; q >>= 1)
#pragma unroll
        for (int e = 0; e < q; ++e) s[e] += s[e + q];
    float ss = s[0];
    ss += __shfl_xor_sync(0xffffffffu, ss, 8);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float scale = rsqrtf(ss / SD + eps);
#pragma unroll
    for (int e = 0; e < 8; ++e) x[e] = ((x[e] * scale) * u[e]) * sigm(g[e]);
    prep256(x, xh + p * 256, sinv + p, xs16 + p * 16);
}
// Prompts with the int8 cache: k_qsa_prep with a block a token, a warp a vector (nq queries, the keys, the values) and 8 values a lane; the
// rotation's angles are computed once for all vectors of a token. Sums in block_sum's order (bits 4, 3, 2, 1, 0, 7, 6, 5 of the index),
// fwht_smem's steps: the same values. nq: 0 leaves the queries out
__global__ void k_qsa_prep8(const float* __restrict__ qf, const float* __restrict__ kin, const float* __restrict__ vin, const float* __restrict__ q_norm,
                            const float* __restrict__ k_norm, float* __restrict__ q_out, KVView kv, const int* __restrict__ dpos, int nq, int n_head,
                            int n_kv, float eps, float rope_base, int n_rot, int max_T, int s0, int s1, int s2, int s3) {
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, hh = n_head - nq + (tid >> 5);
    const int sect[4] = {s0, s1, s2, s3}, half = n_rot / 2;
    const Pos4 pos{dpos[t], dpos[max_T + t], dpos[2 * max_T + t], dpos[3 * max_T + t]};
    __shared__ float cs[HD / 2], sn[HD / 2];
    for (int i = tid; i < half; i += blockDim.x) {
        const float theta_scale = powf(rope_base, -2.0f / n_rot);
        const float theta = (float)mrope_pos(pos, i, sect) * powf(theta_scale, (float)i);
        cs[i] = cosf(theta), sn[i] = sinf(theta);
    }
    const bool is_q = hh < n_head, is_k = !is_q && hh < n_head + n_kv;
    float x[8];
    ld8((is_q ? qf + (size_t)t * n_head * 2 * HD + hh * 2 * HD : is_k ? kin + ((size_t)t * n_kv + hh - n_head) * HD : vin + ((size_t)t * n_kv + hh - n_head - n_kv) * HD) +
            lane * 8, x);
    __syncthreads();
    if (is_q || is_k) {
        float s[8], nm[8];
        ld8((is_q ? q_norm : k_norm) + lane * 8, nm);
#pragma unroll
        for (int e = 0; e < 8; ++e) s[e] = x[e] * x[e];
#pragma unroll
        for (int q = 2; q; q >>= 1)
#pragma unroll
            for (int e = 0; e < 8; ++e) s[e] += __shfl_xor_sync(0xffffffffu, s[e], q);
#pragma unroll
        for (int q = 4; q; q >>= 1)
#pragma unroll
            for (int e = 0; e < q; ++e) s[e] += s[e + q];
        float ss = s[0];
#pragma unroll
        for (int q = 16; q >= 4; q >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, q);
        const float scale = rsqrtf(ss / HD + eps);
        const int hl = half / 8, to = lane < hl ? lane + hl : lane < 2 * hl ? lane - hl : lane;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float a = (x[e] * scale) * nm[e], b = __shfl_sync(0xffffffffu, a, to);
            x[e] = a;
            if (lane < 2 * hl) {
                const int i = (lane < hl ? lane : lane - hl) * 8 + e;
                const float c = cs[i], s = sn[i], x0 = lane < hl ? a : b, x1 = lane < hl ? b : a;
                x[e] = lane < hl ? fmaf(x0, c, -(x1 * s)) : fmaf(x0, s, x1 * c);  // as k_qsa_prep is compiled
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
        if (h == 8 && !(is_q || is_k)) break;  // the values: 64 at a time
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
        float4* const o = (float4*)(q_out + ((size_t)t * n_head + hh) * HD + lane * 8);
        o[0] = make_float4(x[0], x[1], x[2], x[3]), o[1] = make_float4(x[4], x[5], x[6], x[7]);
        return;
    }
    const int h = is_k ? hh - n_head : hh - n_head - n_kv, row = kv.ring > 0 ? pos.s % kv.ring : pos.s;
    float amax = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) amax = fmaxf(amax, fabsf(x[e]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const float dd = amax / 127.0f, id = dd ? 1.0f / dd : 0.0f;
    block_q8_0* const blk = (block_q8_0*)(is_k ? kv.k : kv.v) + ((size_t)row * n_kv + h) * (HD / 32) + lane / 4;
    uint16_t* const q = (uint16_t*)(blk->qs + 8 * (lane & 3));
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int a = (int)roundf(x[2 * e] * id), b = (int)roundf(x[2 * e + 1] * id);
        q[e] = (uint16_t)((a & 255) | (b & 255) << 8);
    }
    if (!(lane & 3)) blk->d = __float2half(dd);
}
// Prompts, one part a head: k_qsa_combine with its transform, k_gate_sigmoid_mul and k_xprep in one, 8 values a lane. The same values
__global__ void __launch_bounds__(256) k_att_out_prep(const float* __restrict__ part, const float* __restrict__ qf, int T, int n_head,
                                                      __half* __restrict__ xh, float* __restrict__ sinv, float* __restrict__ xs16) {
    const long p = (long)blockIdx.x * 8 + (threadIdx.x >> 5);  // token and head
    const int lane = threadIdx.x & 31;
    if (p >= (long)T * n_head) return;
    const float2* const a = (const float2*)(part + p * (HD + 2));
    float g[8], v[8];
    ld8(qf + p * 2 * HD + HD + lane * 8, g);
    const float2 ml = __ldg(a);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float2 y = __ldg(a + 1 + lane * 4 + e);
        v[2 * e] = y.x, v[2 * e + 1] = y.y;
    }
    const float L = ml.x == -INFINITY ? 0.f : ml.y;
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] = (ml.x == -INFINITY ? 0.f : v[e]) / L;
    // fwht_smem over 64 values: 8 of them in a lane, the others in the lanes of the same 8
#pragma unroll
    for (int h = 1; h < 8; h <<= 1)
#pragma unroll
        for (int e = 0; e < 8; ++e)
            if (!(e & h)) {
                const float c = v[e], d = v[e + h];
                v[e] = c + d, v[e + h] = c - d;
            }
#pragma unroll
    for (int h = 1; h < 8; h <<= 1) {
        const bool up = lane & h;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float d = __shfl_xor_sync(0xffffffffu, v[e], h);
            v[e] = up ? d - v[e] : v[e] + d;
        }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] = (v[e] * 0.125f) * sigm(g[e]);
    prep256(v, xh + p * 256, sinv + p, xs16 + p * 16);
}

// ---------------------------------------------------------------- MoE

// softmax over the experts, top n_used (descending), weights renormalized (build_moe_ffn, SOFTMAX, norm_w).
// One block of n_expert (256) threads per token: each expert finds its rank (experts with a higher probability, or an
// equal one and a lower index) by comparing against all others in shared memory; the top n_used place themselves.
// Same softmax arithmetic; selection in two steps. Each warp ranks its 32 values among themselves (shuffles) and keeps
// its top 8 as candidates; the 64 candidates are ranked among each other. Order: pe descending, then index ascending
// (a strict total order). A value outside its warp's top 8 has 8 better values, so it is not in the top 8, and every
// value better than a top-8 value is a candidate: ranks among the candidates equal the full ranks for the top 8.
__global__ void __launch_bounds__(256) k_router_topk(const float* __restrict__ logits, int* __restrict__ ids,
                                             float* __restrict__ w, int n_expert, int n_used) {
    const int t = blockIdx.x, e = threadIdx.x, lane = e & 31, wp = e >> 5;
    __shared__ float red[8];
    __shared__ float cp[64];
    __shared__ int ce[64];
    __shared__ float selw[8];
    const float x = logits[(size_t)t * n_expert + e];
    float mx = warp_max(x);
    if (lane == 0) red[wp] = mx;
    __syncthreads();
    mx = red[0];
    for (int i = 1; i < 8; ++i) mx = fmaxf(mx, red[i]);
    __syncthreads();
    const float ex = expf(x - mx);
    float s = warp_sum(ex);
    if (lane == 0) red[wp] = s;
    __syncthreads();
    s = red[0];
    for (int i = 1; i < 8; ++i) s += red[i];
    const float pe = ex * (1.0f / s);
    int lr = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float q = __shfl_sync(0xffffffffu, pe, j);
        lr += (q > pe) || (q == pe && j < lane);
    }
    if (lr < 8) {
        cp[wp * 8 + lr] = pe;
        ce[wp * 8 + lr] = e;
    }
    __syncthreads();
    if (e < 64) {
        const float v = cp[e];
        const int ie = ce[e];
        int rank = 0;
#pragma unroll 16
        for (int j = 0; j < 64; ++j) {
            const float q = cp[j];
            const int iq = ce[j];
            rank += (q > v) || (q == v && iq < ie);
        }
        if (rank < n_used) {
            selw[rank] = v;
            ids[t * n_used + rank] = ie;
        }
    }
    __syncthreads();
    if (e < n_used) {
        float sum = 0.f;
        for (int k = 0; k < n_used; ++k) sum += selw[k];
        sum = fmaxf(sum, 6.103515625e-5f);
        w[t * n_used + e] = selw[e] / sum;
    }
}

__global__ void k_empty(const float* l, int* i, float* w, int, int) { if (threadIdx.x == 999) w[0] = l[0]; }

constexpr int MWPB = 4;

// Expert kernels for decode and draft verification (T <= 16 tokens, 8 experts each). Persistent blocks: each warp
// takes work units in turn. Software pipeline: while a warp decodes unit u from shared memory, the raw rows of its
// next unit are already loading into registers (coalesced 4-byte loads; expert rows are 4-byte aligned). The IQ
// lookup tables sit in shared memory for the whole block.
constexpr int SGW = 8;            // warps per block
constexpr int MOE_BLOCKS = 56 * 3;
template <int T> constexpr int rw_gu() { return (sb_bytes<T>() * 8 / 4 + 31) / 32; }  // words/lane, K = 2048 row
template <int T> constexpr int rw_dn() { return (sb_bytes<T>() * 2 / 4 + 31) / 32; }  // words/lane, K = 512 row

// unit = (token-slot ts, row r): h[ts][r] = silu(Wg_e[r].x_t) * (Wu_e[r].x_t); K = 2048
template <int TG>
__global__ void __launch_bounds__(SGW * 32) k_moe_gate_up(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                                                        size_t rbg, size_t rbu, int M, const float* __restrict__ x,
                                                        const int* __restrict__ ids, float* __restrict__ h,
                                                        int n_used, int nunits) {
    constexpr int RW = rw_gu<TG>();
    __shared__ __align__(16) uint32_t sm[SGW][2][RW * 32];
    __shared__ __align__(16) uint32_t tabs[qtab_words<TG>() > 0 ? qtab_words<TG>() : 1];
    const QTab tb = qtab_load<TG>(tabs);
    __syncthreads();
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    const int words = (int)(rbg / 4);
    uint32_t rg[RW], ru[RW];
    auto fetch = [&](int u) {
        const int ts = u / M, r = u % M;
        const int e = ids[ts];
        const uint32_t* sg = (const uint32_t*)(Wg + ((size_t)e * M + r) * rbg);
        const uint32_t* su = (const uint32_t*)(Wu + ((size_t)e * M + r) * rbu);
#pragma unroll
        for (int k = 0; k < RW; ++k) {
            const int w = lane + 32 * k;
            if (w < words) {
                rg[k] = __ldg(sg + w);
                ru[k] = __ldg(su + w);
            }
        }
    };
    int u = blockIdx.x * SGW + wi;
    const int stride = gridDim.x * SGW;
    if (u >= nunits) return;
    fetch(u);
    while (true) {
        __syncwarp();
#pragma unroll
        for (int k = 0; k < RW; ++k) {
            sm[wi][0][lane + 32 * k] = rg[k];
            sm[wi][1][lane + 32 * k] = ru[k];
        }
        __syncwarp();
        const int cur = u;
        u += stride;
        if (u < nunits) fetch(u);
        const int ts = cur / M, r = cur % M, t = ts / n_used;
        const float* xt = x + (size_t)t * 2048;
        float ag[1] = {0.f}, au[1] = {0.f};
#pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            float xv[1][8];
            const float4* xp = (const float4*)(xt + sb * 256 + lane * 8);
            const float4 a = __ldg(xp), b = __ldg(xp + 1);
            xv[0][0] = a.x; xv[0][1] = a.y; xv[0][2] = a.z; xv[0][3] = a.w;
            xv[0][4] = b.x; xv[0][5] = b.y; xv[0][6] = b.z; xv[0][7] = b.w;
            dotq<TG, 1>((const uint8_t*)sm[wi][0], sb, lane, xv, ag, tb);
            dotq<TG, 1>((const uint8_t*)sm[wi][1], sb, lane, xv, au, tb);
        }
        const float g = warp_sum(ag[0]);
        const float uu = warp_sum(au[0]);
        if (lane == 0) h[(size_t)ts * M + r] = silu(g) * uu;
        if (u >= nunits) break;
    }
}

// unit = (token t, row r): y[t][r] = sum_slot w[t][slot] * (Wd_e[r] . h[t][slot]), slots in order; K = 512
template <int TD, int NSB>  // NSB: 256-value blocks of a row: 2, or 1 with the experts halved between two cards (duo.h)
__global__ void __launch_bounds__(SGW * 32) k_moe_down(const uint8_t* __restrict__ Wd, size_t rb, int M,
                                                     const float* __restrict__ h, const int* __restrict__ ids,
                                                     const float* __restrict__ w, float* __restrict__ y, int nunits) {
    constexpr int RW = NSB == 2 ? rw_dn<TD>() : (sb_bytes<TD>() / 4 + 32) / 32;
    __shared__ __align__(16) uint32_t sm[SGW][8][RW * 32];
    __shared__ __align__(16) uint32_t tabs[qtab_words<TD>() > 0 ? qtab_words<TD>() : 1];
    const QTab tb = qtab_load<TD>(tabs);
    __syncthreads();
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    const int words = (int)(rb / 4);
    uint32_t rr[8][RW];
    auto fetch = [&](int u) {
        const int t = u / M, r = u % M;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const uint32_t* src = (const uint32_t*)(Wd + ((size_t)ids[t * 8 + s] * M + r) * rb);
#pragma unroll
            for (int k = 0; k < RW; ++k) {
                const int wd = lane + 32 * k;
                if (wd < words) rr[s][k] = __ldg(src + wd);
            }
        }
    };
    int u = blockIdx.x * SGW + wi;
    const int stride = gridDim.x * SGW;
    if (u >= nunits) return;
    fetch(u);
    while (true) {
        __syncwarp();
#pragma unroll
        for (int s = 0; s < 8; ++s)
#pragma unroll
            for (int k = 0; k < RW; ++k) sm[wi][s][lane + 32 * k] = rr[s][k];
        __syncwarp();
        const int cur = u;
        u += stride;
        if (u < nunits) fetch(u);
        const int t = cur / M, r = cur % M;
        float acc = 0.f;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const float* ht = h + ((size_t)t * 8 + s) * (256 * NSB);
            float a1[1] = {0.f};
#pragma unroll
            for (int sb = 0; sb < NSB; ++sb) {
                float xv[1][8];
                const float4* xp = (const float4*)(ht + sb * 256 + lane * 8);
                const float4 p = xp[0], q = xp[1];
                xv[0][0] = p.x; xv[0][1] = p.y; xv[0][2] = p.z; xv[0][3] = p.w;
                xv[0][4] = q.x; xv[0][5] = q.y; xv[0][6] = q.z; xv[0][7] = q.w;
                dotq<TD, 1>((const uint8_t*)sm[wi][s], sb, lane, xv, a1, tb);
            }
            acc += warp_sum(a1[0]) * w[t * 8 + s];
        }
        if (lane == 0) y[(size_t)t * M + r] = acc;
        if (u >= nunits) break;
    }
}


// I3L experts (i3l.cuh), decode and windows (T tokens x 8 slots). gate/up: unit = (slot, R rows), K = 2048, the
// next unit's slices loaded while the current one is computed; h[slot][row] = silu(g) * u as k_moe_gate_up.
constexpr int I3_R = 2;
__global__ void __launch_bounds__(128) k_gu_i3l(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                                                size_t rb, int M, const float* __restrict__ x,
                                                const int* __restrict__ ids, float* __restrict__ h, int nslots) {
    constexpr int R = I3_R;
    __shared__ uint32_t gT[512];
    for (int i = threadIdx.x; i < 512; i += blockDim.x) gT[i] = iq3s_grid[i];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int gw = blockIdx.x * 4 + (threadIdx.x >> 5), nw = gridDim.x * 4;
    const int upr = M / R, nunits = nslots * upr;
    float xs[64];
    float back = 0.f;
    int cur_t = -1;
    int u = gw;
    if (u >= nunits) return;
    I3Slice sg[2][R], su[2][R];
    auto load = [&](I3Slice (&a)[R], I3Slice (&b)[R], int uu) {
        const int ts = uu / upr, r0 = (uu % upr) * R;
        const int e = ids[ts];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const size_t ro = ((size_t)e * M + r0 + r) * rb;
            i3l_load<32>(Wg + ro, lane, a[r]);
            i3l_load<32>(Wu + ro, lane, b[r]);
        }
    };
    load(sg[0], su[0], u);
    while (true) {
#pragma unroll
        for (int ph = 0; ph < 2; ++ph) {
            const int nx = u + nw;
            if (nx < nunits) load(sg[ph ^ 1], su[ph ^ 1], nx);
            const int ts = u / upr, r0 = (u % upr) * R, t = ts / 8;
            if (t != cur_t) {
                back = i3l_x64(x + (size_t)t * 2048 + lane * 64, xs);
                cur_t = t;
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float g = i3l_slice(sg[ph][r], gT, xs, back), uu = i3l_slice(su[ph][r], gT, xs, back);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    g += __shfl_xor_sync(0xffffffffu, g, o);
                    uu += __shfl_xor_sync(0xffffffffu, uu, o);
                }
                if (lane == 0) h[(size_t)ts * M + r0 + r] = silu(g) * uu;
            }
            u = nx;
            if (u >= nunits) return;
        }
    }
}

// down, K = 512 (L = 8): unit = (token t, 4 rows), lane = (row q = lane / 8, slice l = lane % 8); the 8 slots' slices
// are loaded together; y[t][row] = sum over slots in order of (W_e[row] . h[t*8+s]) * w[t*8+s] as k_moe_down.
__global__ void __launch_bounds__(128) k_dn_i3l(const uint8_t* __restrict__ Wd, size_t rb, int M,
                                                const float* __restrict__ h, const int* __restrict__ ids,
                                                const float* __restrict__ w, float* __restrict__ y, int nunits) {
    __shared__ uint32_t gT[512];
    for (int i = threadIdx.x; i < 512; i += blockDim.x) gT[i] = iq3s_grid[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, q = lane / 8, l = lane % 8;
    const int gw = blockIdx.x * 4 + (threadIdx.x >> 5), nw = gridDim.x * 4;
    const int upr = M / 4;
    for (int u = gw; u < nunits; u += nw) {
        const int t = u / upr, r = (u % upr) * 4 + q;
        I3Slice s[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) i3l_load<8>(Wd + ((size_t)ids[t * 8 + k] * M + r) * rb, l, s[k]);
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float xs[64];
            const float back = i3l_x64(h + ((size_t)t * 8 + k) * 512 + l * 64, xs);
            float v = i3l_slice(s[k], gT, xs, back);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            acc += v * w[t * 8 + k];
        }
        if (l == 0) y[(size_t)t * M + r] = acc;
    }
}

// Project Neo round 4: I3L decode/window expert kernels with the activations of the block's token staged in shared
// memory (scaled by 2^100, or 2^40 if the token holds |x| >= 2^27; layout so a warp's 128-bit reads are conflict-free)
// instead of 64 registers per lane, so ~60 registers and 32 resident warps per SM hide the weight loads. grid =
// (blocks per token, T). Each warp takes a contiguous range of units. Same products as k_gu_i3l / k_dn_i3l (grid bytes
// as denormals times scaled activations); only the summation order differs.
constexpr int XE_NW = 16;
static int xe_per(int rows, int blocks) {  // rows one after the other for a warp (NEO_XE_TURN=0, as in 1.1; it leaves warps without any), or 0
    static const int turn = env_int("NEO_XE_TURN", 1);
    return turn ? 0 : (rows + blocks * XE_NW - 1) / (blocks * XE_NW);
}
// Blocks a token for k_xe_* and k_xf_*: two of them fit on an SM, 112 on the card, and a last round that fills only a part of it costs as much
// as a full one (3 tokens of 56 blocks: 1.5 rounds, 15 to 25% slower than 3 of 37). Measured with tests/gw_lab. The results do not depend on it
static int xe_bpt(int T, bool down, bool i3) {
    static const int e = env_int("NEO_XE_BPT", 0);  // 56: as in 1.1
    if (e) return e;
    if (T == 1 || T > 8) return 56;
    if (T == 2) return i3 || down ? 28 : 56;
    if (T == 3) return down && !i3 ? 18 : 37;
    return 112 / T;
}

__device__ __forceinline__ void xe_stage_scale(const float* __restrict__ src, int n4, float* smax, int nw, float& sc,
                                               float& back) {
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    float mx = 0.f;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 v = __ldg((const float4*)src + i);
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) smax[wi] = mx;
    __syncthreads();
    mx = smax[0];
    for (int i = 1; i < nw; ++i) mx = fmaxf(mx, smax[i]);
    const bool big = mx >= 0x1p27f;
    sc = big ? 0x1p40f : 0x1p100f;
    back = big ? 0x1p109f : 0x1p49f;
}

// 16 groups of 4 values of one I3L slice times xv(j); two sums for the two 32-value halves
template <class XF>
__device__ __forceinline__ void xe_slice2(const I3Slice& s, const uint32_t* __restrict__ gT, XF xv, float& a0, float& a1) {
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float4 x = xv(j);
        const uint32_t off = i3_win(s.w, 9 * j - 2) & 0x7FCu;
        const uint32_t g = *(const uint32_t*)((const uint8_t*)gT + off);
        const uint32_t m = ((j < 8 ? s.s0 : s.s1) << (j % 8)) & 0x80808080u;  // sign of value 4j+k at bit 8k+7
        float& a = j < 8 ? a0 : a1;
        a = fmaf(__uint_as_float(i3l_prmt(g, m, 0x4880)), x.x, a);
        a = fmaf(__uint_as_float(i3l_prmt(g, m, 0x5881)), x.y, a);
        a = fmaf(__uint_as_float(i3l_prmt(g, m, 0x6882)), x.z, a);
        a = fmaf(__uint_as_float(i3l_prmt(g, m, 0x7883)), x.w, a);
    }
}
__device__ __forceinline__ float xe_scale2(const I3Slice& s, float a0, float a1) {
    const float d = __half2float(__ushort_as_half((unsigned short)s.d));
    return d * (float)(1 + 2 * (s.sc & 15)) * a0 + d * (float)(1 + 2 * (s.sc >> 4)) * a1;
}

// gate/up, K = 2048: unit = (slot of token t, row); lane l takes slice l of the gate and the up row
template <int L>
__global__ void __launch_bounds__(XE_NW * 32, 2) k_xe_gu(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                                                         size_t rb, int M, const float* __restrict__ x,
                                                         const int* __restrict__ ids, float* __restrict__ h,
                                                         int per_warp) {
    __shared__ uint32_t gT[512];
    __shared__ float4 xsh[16 * 32];
    __shared__ float smax[XE_NW];
    const int t = blockIdx.y, lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    for (int i = threadIdx.x; i < 512; i += blockDim.x) gT[i] = iq3s_grid[i];
    const float* xt = x + (size_t)t * 2048;
    float sc, back;
    xe_stage_scale(xt, 512, smax, XE_NW, sc, back);
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        float4 v = __ldg((const float4*)xt + i);  // values 4i..4i+3: lane i / 16, group i % 16
        v.x *= sc; v.y *= sc; v.z *= sc; v.w *= sc;
        xsh[(i % 16) * 32 + i / 16] = v;
    }
    __syncthreads();
    int u = per_warp ? (blockIdx.x * XE_NW + wi) * per_warp : wi * gridDim.x + blockIdx.x;  // 0: a row to each warp in turn
    const int step = per_warp ? 1 : XE_NW * gridDim.x, uend = per_warp ? min(u + per_warp, 8 * M) : 8 * M;
    for (; u < uend; u += step) {
        const int ts = t * 8 + u / M, r = u % M;
        const size_t ro = ((size_t)ids[ts] * M + r) * rb;
        I3Slice sg, su;
        const size_t co = (size_t)(lane / L) * (55 * L / 2);  // chunk of slice `lane` (L slices per chunk)
        i3l_load<L>(Wg + ro + co, lane % L, sg);
        i3l_load<L>(Wu + ro + co, lane % L, su);
        if (u + step < uend && lane < 14) {  // lines of the next unit's gate/up rows into L2
            const int un = u + step, tsn = t * 8 + un / M, rn = un % M;
            const size_t ron = ((size_t)ids[tsn] * M + rn) * rb;
            const int li = lane % 7;
            size_t off = (size_t)li * 128;
            if (off + 128 > rb) off = rb > 128 ? rb - 128 : 0;
            const uint8_t* wn = (lane < 7 ? Wg : Wu) + ron + off;
            asm volatile("prefetch.global.L2 [%0];" ::"l"(wn));
        }
        float g0 = 0.f, g1 = 0.f, u0 = 0.f, u1 = 0.f;
        auto xv = [&](int j) { return xsh[j * 32 + lane]; };
        xe_slice2(sg, gT, xv, g0, g1);
        xe_slice2(su, gT, xv, u0, u1);
        const float vg = xe_scale2(sg, g0, g1), vu = xe_scale2(su, u0, u1);
        const bool hi = lane & 16;  // lanes < 16 sum gate, >= 16 up after the first exchange
        float keep = hi ? vu : vg;
        keep += __shfl_xor_sync(0xffffffffu, hi ? vg : vu, 16);
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) keep += __shfl_xor_sync(0xffffffffu, keep, o);
        const float other = __shfl_xor_sync(0xffffffffu, keep, 16);
        if (lane == 0) h[(size_t)ts * M + r] = silu(keep * back) * (other * back);
    }
}

// down, K = 512 (I3L8): unit = row; lane = (slot pair sh = lane / 8, slice l = lane % 8): slots 2 sh, 2 sh + 1;
// y[t][row] = sum over slots of w * (W_e[row] . h[t*8+s])
// SLOTS: each slot's sum first, then the slots' as gw_combine does, so that a token's result has the bits of the grouped kernels (wholek.cuh)
__device__ __forceinline__ float xe_slot_sum(const float (&v)[2], const float (&wt)[2], int l) {
    const bool up = l & 4;
    float y = (up ? v[1] : v[0]) + __shfl_xor_sync(0xffffffffu, up ? v[0] : v[1], 4);  // lanes l < 4: slot 2 sh, l >= 4: 2 sh + 1
    y += __shfl_xor_sync(0xffffffffu, y, 2);
    y += __shfl_xor_sync(0xffffffffu, y, 1);
    const float z = __shfl_xor_sync(0xffffffffu, y, 4);
    float acc = fmaf(up ? y : z, wt[1], (up ? z : y) * wt[0]);
    acc += __shfl_xor_sync(0xffffffffu, acc, 8);
    return acc + __shfl_xor_sync(0xffffffffu, acc, 16);
}
template <bool SLOTS>
__global__ void __launch_bounds__(XE_NW * 32, 2) k_xe_dn(const uint8_t* __restrict__ Wd, size_t rb, int M,
                                                         const float* __restrict__ h, const int* __restrict__ ids,
                                                         const float* __restrict__ w, float* __restrict__ y,
                                                         int per_warp) {
    __shared__ uint32_t gT[512];
    __shared__ float4 xsh[8 * 16 * 8];
    __shared__ float smax[XE_NW];
    const int t = blockIdx.y, lane = threadIdx.x & 31, wi = threadIdx.x >> 5, sh = lane / 8, l = lane % 8;
    for (int i = threadIdx.x; i < 512; i += blockDim.x) gT[i] = iq3s_grid[i];
    const float* ht = h + (size_t)t * 4096;
    float sc, back;
    xe_stage_scale(ht, 1024, smax, XE_NW, sc, back);
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
        float4 v = __ldg((const float4*)ht + i);  // slot i / 128, slice (i % 128) / 16, group i % 16
        v.x *= sc; v.y *= sc; v.z *= sc; v.w *= sc;
        xsh[((i / 128) * 16 + i % 16) * 8 + (i % 128) / 16] = v;
    }
    __syncthreads();
    float wt[2];
    const uint8_t* eb[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        wt[k] = w[t * 8 + 2 * sh + k] * back;
        eb[k] = Wd + (size_t)ids[t * 8 + 2 * sh + k] * M * rb;
    }
    int u = per_warp ? (blockIdx.x * XE_NW + wi) * per_warp : wi * gridDim.x + blockIdx.x;  // 0: a row to each warp in turn
    const int step = per_warp ? 1 : XE_NW * gridDim.x, uend = per_warp ? min(u + per_warp, M) : M;
    for (; u < uend; u += step) {
        I3Slice sl[2];
#pragma unroll
        for (int k = 0; k < 2; ++k) i3l_load<8>(eb[k] + (size_t)u * rb, l, sl[k]);
        float acc = 0.f, v[2];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int s = 2 * sh + k;
            float a0 = 0.f, a1 = 0.f;
            xe_slice2(sl[k], gT, [&](int j) { return xsh[(s * 16 + j) * 8 + l]; }, a0, a1);
            v[k] = xe_scale2(sl[k], a0, a1);
            if (!SLOTS) acc = fmaf(v[k], wt[k], acc);
        }
        if (SLOTS) acc = xe_slot_sum(v, wt, l);
        else
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if (lane == 0) y[(size_t)t * M + u] = acc;
    }
}

// Project Neo round 4: decode/window expert kernels for IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS (original layout). The
// grid bytes are used as denormals with the sign moved in by one PRMT (sign masks from a shared table), times the
// activations scaled by 2^100 (2^40 if the token holds |x| >= 2^27) and staged in shared memory; products and their
// order are those of k_moe_gate_up / k_moe_down scaled by a power of two, so h and y are bit-identical.
constexpr int XD_NW = 8, XD_BPT = 112;
// denormal dot for the IQ2 family and IQ3_XXS: grid bytes as denormals with the sign moved in by a PRMT, times
// activations scaled by 2^E (same products as dotq, scaled by 2^(E-149)); sm8 = sign-mask table (uint2 per sign
// byte, or per ksigns index): sign of weight k (k < 4) at bit 8k+7 of .x, weights 4..7 in .y
template <int T> __host__ __device__ constexpr bool xd_type() {
    return T == T_IQ2_XXS || T == T_IQ2_XS || T == T_IQ2_S || T == T_IQ3_XXS;
}
__device__ __forceinline__ uint32_t xd_spread4(uint32_t v) {
    return ((v & 1) << 7) | ((v & 2) << 14) | ((v & 4) << 21) | ((v & 8) << 28);
}
template <int T> __device__ __forceinline__ void xd_mask_load(uint2* sm8) {
    constexpr int N = T == T_IQ2_S ? 256 : 128;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const uint32_t b = T == T_IQ2_S ? (uint32_t)i : (uint32_t)ksigns_iq2xs[i];
        sm8[i] = make_uint2(xd_spread4(b & 15), xd_spread4(b >> 4));
    }
}
template <int T>
__device__ __forceinline__ void dotd(const uint8_t* __restrict__ b, int s, int lane, const float (&xv)[8], float& acc,
                                     const QTab& tb, const uint2* __restrict__ sm8) {
    const int il = lane % 4, ib = lane / 4;
    float d;
    uint32_t g0, g1, si;
    if constexpr (T == T_IQ2_XXS) {
        const block_iq2_xxs* x = (const block_iq2_xxs*)b + s;
        const uint16_t* q2 = x->qs + 4 * ib;
        const uint2 gv = ((const uint2*)tb.g)[((const uint8_t*)q2)[il]];
        const uint32_t aux32 = q2[2] | (q2[3] << 16);
        d = (float)x->d * (0.5f + (aux32 >> 28)) * 0.25f;
        si = (aux32 >> 7 * il) & 127;
        g0 = gv.x; g1 = gv.y;
    } else if constexpr (T == T_IQ2_XS) {
        const block_iq2_xs* x = (const block_iq2_xs*)b + s;
        const uint16_t qv = x->qs[4 * ib + il];
        const uint2 gv = ((const uint2*)tb.g)[qv & 511];
        d = (float)x->d * (0.5f + ((x->scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
        si = qv >> 9;
        g0 = gv.x; g1 = gv.y;
    } else if constexpr (T == T_IQ2_S) {
        const block_iq2_s* x = (const block_iq2_s*)b + s;
        const uint2 gv = ((const uint2*)tb.g)[x->qs[4 * ib + il] | ((x->qh[ib] << (8 - 2 * il)) & 0x300)];
        d = (float)x->d * (0.5f + ((x->scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
        si = x->qs[QK_K / 8 + 4 * ib + il];
        g0 = gv.x; g1 = gv.y;
    } else {
        const block_iq3_xxs* x = (const block_iq3_xxs*)b + s;
        const uint8_t* q3 = x->qs + 8 * ib;
        const uint16_t* gas = (const uint16_t*)(x->qs + QK_K / 4) + 2 * ib;
        g0 = tb.g[q3[2 * il + 0]];
        g1 = tb.g[q3[2 * il + 1]];
        const uint32_t aux32 = gas[0] | (gas[1] << 16);
        d = (float)x->d * (0.5f + (aux32 >> 28)) * 0.5f;
        si = (aux32 >> 7 * il) & 127;
    }
    const uint2 m = sm8[si];
    float a = 0.f;
    a = fmaf(__uint_as_float(i3l_prmt(g0, m.x, 0x4880)), xv[0], a);
    a = fmaf(__uint_as_float(i3l_prmt(g0, m.x, 0x5881)), xv[1], a);
    a = fmaf(__uint_as_float(i3l_prmt(g0, m.x, 0x6882)), xv[2], a);
    a = fmaf(__uint_as_float(i3l_prmt(g0, m.x, 0x7883)), xv[3], a);
    a = fmaf(__uint_as_float(i3l_prmt(g1, m.y, 0x4880)), xv[4], a);
    a = fmaf(__uint_as_float(i3l_prmt(g1, m.y, 0x5881)), xv[5], a);
    a = fmaf(__uint_as_float(i3l_prmt(g1, m.y, 0x6882)), xv[6], a);
    a = fmaf(__uint_as_float(i3l_prmt(g1, m.y, 0x7883)), xv[7], a);
    acc = fmaf(d, a, acc);
}

template <int TG>
__global__ void __launch_bounds__(XD_NW * 32, 2) k_xd_gu(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                                                         size_t rbg, size_t rbu, int M, const float* __restrict__ x,
                                                         const int* __restrict__ ids, float* __restrict__ h,
                                                         int per_warp) {
    constexpr int RW = (sb_bytes<TG>() * 8 / 4 + 31) / 32;
    __shared__ __align__(16) uint32_t sm[XD_NW][2][RW * 32];
    __shared__ __align__(16) uint32_t tabs[qtab_words<TG>()];
    __shared__ uint2 sm8[256];
    __shared__ float4 xsh[8 * 2 * 32];
    __shared__ float smax[XD_NW];
    const QTab tb = qtab_load<TG>(tabs);
    xd_mask_load<TG>(sm8);
    const int t = blockIdx.y, lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    const float* xt = x + (size_t)t * 2048;
    float mx = 0.f;
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        const float4 v = __ldg((const float4*)xt + i);
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) smax[wi] = mx;
    __syncthreads();
    mx = smax[0];
    for (int i = 1; i < XD_NW; ++i) mx = fmaxf(mx, smax[i]);
    const bool big = mx >= 0x1p27f;
    const float sc = big ? 0x1p40f : 0x1p100f, back = big ? 0x1p109f : 0x1p49f;
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        float4 v = __ldg((const float4*)xt + i);
        v.x *= sc; v.y *= sc; v.z *= sc; v.w *= sc;
        xsh[((i / 64) * 2 + i % 2) * 32 + (i % 64) / 2] = v;
    }
    __syncthreads();
    const int words = (int)(rbg / 4);
    uint32_t rg[RW], ru[RW];
    auto fetch = [&](int u) {
        const int ts = t * 8 + u / M, r = u % M;
        const int e = ids[ts];
        const uint32_t* sg = (const uint32_t*)(Wg + ((size_t)e * M + r) * rbg);
        const uint32_t* su = (const uint32_t*)(Wu + ((size_t)e * M + r) * rbu);
#pragma unroll
        for (int k = 0; k < RW; ++k) {
            const int w = lane + 32 * k;
            if (w < words) {
                rg[k] = __ldg(sg + w);
                ru[k] = __ldg(su + w);
            }
        }
    };
    int u = (blockIdx.x * XD_NW + wi) * per_warp;
    const int uend = min(u + per_warp, 8 * M);
    if (u >= uend) return;
    fetch(u);
    while (true) {
        __syncwarp();
#pragma unroll
        for (int k = 0; k < RW; ++k) {
            sm[wi][0][lane + 32 * k] = rg[k];
            sm[wi][1][lane + 32 * k] = ru[k];
        }
        __syncwarp();
        const int cur = u;
        ++u;
        if (u < uend) fetch(u);
        const int ts = t * 8 + cur / M, r = cur % M;
        float ag = 0.f, au = 0.f;
#pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            float xv[8];
            const float4 a = xsh[(sb * 2) * 32 + lane], b = xsh[(sb * 2 + 1) * 32 + lane];
            xv[0] = a.x; xv[1] = a.y; xv[2] = a.z; xv[3] = a.w;
            xv[4] = b.x; xv[5] = b.y; xv[6] = b.z; xv[7] = b.w;
            dotd<TG>((const uint8_t*)sm[wi][0], sb, lane, xv, ag, tb, sm8);
            dotd<TG>((const uint8_t*)sm[wi][1], sb, lane, xv, au, tb, sm8);
        }
        const bool hi = lane & 16;
        float keep = hi ? au : ag;
        keep += __shfl_xor_sync(0xffffffffu, hi ? ag : au, 16);
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) keep += __shfl_xor_sync(0xffffffffu, keep, o);
        const float other = __shfl_xor_sync(0xffffffffu, keep, 16);
        if (lane == 0) {
            const float g = keep * back;
            h[(size_t)ts * M + r] = silu(g) * (other * back);
        }
        if (u >= uend) break;
    }
}

// down, K = 512, for the xd types: unit = row; the 8 slots' raw rows staged per warp in shared, h[t] scaled in
// shared ([slot][sb][half][lane] float4); same order as k_moe_down (y bit-identical: only power-of-two scaling)
template <int TD>
__global__ void __launch_bounds__(XD_NW * 32, 2) k_xd_dn(const uint8_t* __restrict__ Wd, size_t rb, int M,
                                                         const float* __restrict__ h, const int* __restrict__ ids,
                                                         const float* __restrict__ w, float* __restrict__ y,
                                                         int per_warp) {
    constexpr int RW = (sb_bytes<TD>() * 2 / 4 + 31) / 32;
    __shared__ __align__(16) uint32_t sm[XD_NW][8][RW * 32];
    __shared__ __align__(16) uint32_t tabs[qtab_words<TD>()];
    __shared__ uint2 sm8[256];
    __shared__ float4 xsh[8 * 2 * 2 * 32];
    __shared__ float smax[XD_NW];
    const QTab tb = qtab_load<TD>(tabs);
    xd_mask_load<TD>(sm8);
    const int t = blockIdx.y, lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    const float* ht = h + (size_t)t * 4096;
    float mx = 0.f;
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
        const float4 v = __ldg((const float4*)ht + i);
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) smax[wi] = mx;
    __syncthreads();
    mx = smax[0];
    for (int i = 1; i < XD_NW; ++i) mx = fmaxf(mx, smax[i]);
    const bool big = mx >= 0x1p27f;
    const float sc = big ? 0x1p40f : 0x1p100f, back = big ? 0x1p109f : 0x1p49f;
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
        // float4 i: slot i / 128, sb (i % 128) / 64, lane (i % 64) / 2, half i % 2
        float4 v = __ldg((const float4*)ht + i);
        v.x *= sc; v.y *= sc; v.z *= sc; v.w *= sc;
        xsh[(((i / 128) * 2 + (i % 128) / 64) * 2 + i % 2) * 32 + (i % 64) / 2] = v;
    }
    __syncthreads();
    const int words = (int)(rb / 4);
    const uint8_t* eb[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) eb[s] = Wd + (size_t)ids[t * 8 + s] * M * rb;
    uint32_t rr[8][RW];
    auto fetch = [&](int r) {
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const uint32_t* src = (const uint32_t*)(eb[s] + (size_t)r * rb);
#pragma unroll
            for (int k = 0; k < RW; ++k) {
                const int wd = lane + 32 * k;
                if (wd < words) rr[s][k] = __ldg(src + wd);
            }
        }
    };
    int u = (blockIdx.x * XD_NW + wi) * per_warp;
    const int uend = min(u + per_warp, M);
    if (u >= uend) return;
    fetch(u);
    while (true) {
        __syncwarp();
#pragma unroll
        for (int s = 0; s < 8; ++s)
#pragma unroll
            for (int k = 0; k < RW; ++k) sm[wi][s][lane + 32 * k] = rr[s][k];
        __syncwarp();
        const int cur = u;
        ++u;
        if (u < uend) fetch(u);
        float acc = 0.f;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            float a1 = 0.f;
#pragma unroll
            for (int sb = 0; sb < 2; ++sb) {
                float xv[8];
                const float4 p = xsh[((s * 2 + sb) * 2) * 32 + lane], q = xsh[((s * 2 + sb) * 2 + 1) * 32 + lane];
                xv[0] = p.x; xv[1] = p.y; xv[2] = p.z; xv[3] = p.w;
                xv[4] = q.x; xv[5] = q.y; xv[6] = q.z; xv[7] = q.w;
                dotd<TD>((const uint8_t*)sm[wi][s], sb, lane, xv, a1, tb, sm8);
            }
            acc += (warp_sum(a1) * back) * w[t * 8 + s];
        }
        if (lane == 0) y[(size_t)t * M + cur] = acc;
        if (u >= uend) break;
    }
}

// Expert kernels for windows of several tokens, grouped by expert: a tile lists the (token, slot) pairs routed to one
// expert (up to 16). Work unit = (tile, row): the row is staged once into shared memory, each 8-value group is
// dequantized once (dq8t, exact) and multiplied with every pair's activations. Rows of one expert are thus read and
// decoded once per window instead of once per token.
constexpr int GGW = 8;  // warps per block
constexpr int GMAXP = 16;

template <int TG>
__global__ void __launch_bounds__(GGW * 32) k_moe_gate_up_g(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                                                          size_t rbg, int M, const float* __restrict__ x,
                                                          const int* __restrict__ pairs, const int* __restrict__ toks,
                                                          const GTile* __restrict__ tiles, const int* __restrict__ ntiles,
                                                          float* __restrict__ eg, float* __restrict__ eu) {
    constexpr int RW = (sb_bytes<TG>() * 8 / 4 + 31) / 32;
    __shared__ __align__(16) uint32_t sm[GGW][2][RW * 32];
    __shared__ __align__(16) uint32_t tabs[qtab_words<TG>() > 0 ? qtab_words<TG>() : 1];
    const QTab tb = qtab_load<TG>(tabs);
    __syncthreads();
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    const int words = (int)(rbg / 4);
    const int nunits = *ntiles * M;
    for (int u = blockIdx.x * GGW + wi; u < nunits; u += gridDim.x * GGW) {
        const GTile tl = tiles[u / M];
        const int r = u % M;
        const uint32_t* sg = (const uint32_t*)(Wg + ((size_t)tl.e * M + r) * rbg);
        const uint32_t* su = (const uint32_t*)(Wu + ((size_t)tl.e * M + r) * rbg);
        __syncwarp();
        for (int w = lane; w < words; w += 32) {
            sm[wi][0][w] = __ldg(sg + w);
            sm[wi][1][w] = __ldg(su + w);
        }
        __syncwarp();
        float ag[GMAXP], au[GMAXP];
#pragma unroll
        for (int p = 0; p < GMAXP; ++p) ag[p] = au[p] = 0.f;
        for (int sb = 0; sb < 8; ++sb) {
            float vg[8], vu[8];
            dq8t<TG>((const uint8_t*)sm[wi][0], sb, lane, vg, tb);
            dq8t<TG>((const uint8_t*)sm[wi][1], sb, lane, vu, tb);
#pragma unroll
            for (int p = 0; p < GMAXP; ++p) {
                if (p >= tl.cnt) break;
                const float4* xp = (const float4*)(x + (size_t)toks[tl.start + p] * 2048 + sb * 256 + lane * 8);
                const float4 a = __ldg(xp), b = __ldg(xp + 1);
                const float xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    ag[p] = fmaf(vg[i], xv[i], ag[p]);
                    au[p] = fmaf(vu[i], xv[i], au[p]);
                }
            }
        }
#pragma unroll
        for (int p = 0; p < GMAXP; ++p) {
            if (p >= tl.cnt) break;
            const float g = warp_sum(ag[p]), uu = warp_sum(au[p]);
            if (lane == 0) {
                const int pr = pairs[tl.start + p];
                eg[(size_t)pr * M + r] = g;
                eu[(size_t)pr * M + r] = uu;
            }
        }
    }
}

// unit = (tile, row r): yp[pair][r] = Wd_e[r] . h[pair] for the tile's pairs; K = 512
template <int TD>
__global__ void __launch_bounds__(GGW * 32) k_moe_down_g(const uint8_t* __restrict__ Wd, size_t rb, int M,
                                                       const float* __restrict__ h, const int* __restrict__ pairs,
                                                       const GTile* __restrict__ tiles, const int* __restrict__ ntiles,
                                                       float* __restrict__ yp) {
    constexpr int RW = (sb_bytes<TD>() * 2 / 4 + 31) / 32;
    __shared__ __align__(16) uint32_t sm[GGW][RW * 32];
    __shared__ __align__(16) uint32_t tabs[qtab_words<TD>() > 0 ? qtab_words<TD>() : 1];
    const QTab tb = qtab_load<TD>(tabs);
    __syncthreads();
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    const int words = (int)(rb / 4);
    const int nunits = *ntiles * M;
    for (int u = blockIdx.x * GGW + wi; u < nunits; u += gridDim.x * GGW) {
        const GTile tl = tiles[u / M];
        const int r = u % M;
        const uint32_t* src = (const uint32_t*)(Wd + ((size_t)tl.e * M + r) * rb);
        __syncwarp();
        for (int w = lane; w < words; w += 32) sm[wi][w] = __ldg(src + w);
        __syncwarp();
        float a[GMAXP];
#pragma unroll
        for (int p = 0; p < GMAXP; ++p) a[p] = 0.f;
#pragma unroll
        for (int sb = 0; sb < 2; ++sb) {
            float v[8];
            dq8t<TD>((const uint8_t*)sm[wi], sb, lane, v, tb);
#pragma unroll
            for (int p = 0; p < GMAXP; ++p) {
                if (p >= tl.cnt) break;
                const float4* xp = (const float4*)(h + (size_t)pairs[tl.start + p] * 512 + sb * 256 + lane * 8);
                const float4 q0 = xp[0], q1 = xp[1];
                const float xv[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
                for (int i = 0; i < 8; ++i) a[p] = fmaf(v[i], xv[i], a[p]);
            }
        }
#pragma unroll
        for (int p = 0; p < GMAXP; ++p) {
            if (p >= tl.cnt) break;
            const float s = warp_sum(a[p]);
            if (lane == 0) yp[(size_t)pairs[tl.start + p] * M + r] = s;
        }
    }
}

template <int TG>
void launch_gate_up_g(const DW& g, const DW& u, const float* x, const int* pairs, const int* toks, const GTile* tiles,
                      const int* ntiles, int max_tiles, float* eg, float* eu, cudaStream_t st) {
    if (u.type != g.type || g.K != 2048 || g.row_bytes % 4) throw std::runtime_error("moe grouped: gate/up");
    const int blocks = std::min(56 * 4, (max_tiles * (int)g.M + GGW - 1) / GGW);
    k_moe_gate_up_g<TG><<<blocks, GGW * 32, 0, st>>>(g.d, u.d, g.row_bytes, (int)g.M, x, pairs, toks, tiles, ntiles, eg,
                                                    eu);
}
template <int TD>
void launch_down_g(const DW& d, const float* h, const int* pairs, const GTile* tiles, const int* ntiles, int max_tiles,
                   float* yp, cudaStream_t st) {
    if (d.K != 512 || d.row_bytes % 4) throw std::runtime_error("moe grouped: down");
    const int blocks = std::min(56 * 4, (max_tiles * (int)d.M + GGW - 1) / GGW);
    k_moe_down_g<TD><<<blocks, GGW * 32, 0, st>>>(d.d, d.row_bytes, (int)d.M, h, pairs, tiles, ntiles, yp);
}

// Shared expert in two launches. k_shared_gu: warps 0..M-1 of token t compute h[t][r] = silu(Wg[r].x) * (Wu[r].x);
// the extra warp computes sg[t] = w_sg . x (fp32 weights). k_shared_down: out[t][i] = moe[t][i] + (Wd[i] . h[t]) *
// sigmoid(sg[t]), the ffn_combine of before, in the same order.
template <int TS>
__global__ void __launch_bounds__(128) k_shared_gu(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                                                  size_t rb, int K, int M, const float* __restrict__ wsg,
                                                  const float* __restrict__ x, float* __restrict__ h,
                                                  float* __restrict__ sg) {
    __shared__ __align__(16) uint32_t tabs[qtab_words<TS>() > 0 ? qtab_words<TS>() : 1];
    const QTab tb = qtab_load<TS>(tabs);
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int t = blockIdx.y;
    const float* xt = x + (size_t)t * K;
    if (r > M) return;
    if (r == M) {  // the shared expert's scalar gate
        float a = 0.f;
        for (int k = lane * 4; k < K; k += 128) {
            const float4 wv = __ldg((const float4*)(wsg + k)), xv = __ldg((const float4*)(xt + k));
            a = fmaf(wv.x, xv.x, a);
            a = fmaf(wv.y, xv.y, a);
            a = fmaf(wv.z, xv.z, a);
            a = fmaf(wv.w, xv.w, a);
        }
        a = warp_sum(a);
        if (lane == 0) sg[t] = a;
        return;
    }
    const uint8_t* rg = Wg + (size_t)r * rb;
    const uint8_t* ru = Wu + (size_t)r * rb;
    float ag[1] = {0.f}, au[1] = {0.f};
    for (int sb = 0; sb < K / 256; ++sb) {
        float xv[1][8];
        const float4* xp = (const float4*)(xt + sb * 256 + lane * 8);
        const float4 a = __ldg(xp), b = __ldg(xp + 1);
        xv[0][0] = a.x; xv[0][1] = a.y; xv[0][2] = a.z; xv[0][3] = a.w;
        xv[0][4] = b.x; xv[0][5] = b.y; xv[0][6] = b.z; xv[0][7] = b.w;
        dotq<TS, 1>(rg, sb, lane, xv, ag, tb);
        dotq<TS, 1>(ru, sb, lane, xv, au, tb);
    }
    const float g = warp_sum(ag[0]), u = warp_sum(au[0]);
    if (lane == 0) h[(size_t)t * M + r] = silu(g) * u;
}

template <int TS>
__global__ void __launch_bounds__(128) k_shared_down(const uint8_t* __restrict__ Wd, size_t rb, int K, int M,
                                                    const float* __restrict__ h, const float* __restrict__ sg,
                                                    float* __restrict__ moe) {
    __shared__ __align__(16) uint32_t tabs[qtab_words<TS>() > 0 ? qtab_words<TS>() : 1];
    const QTab tb = qtab_load<TS>(tabs);
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int i = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int t = blockIdx.y;
    if (i >= M) return;
    const float* ht = h + (size_t)t * K;
    const uint8_t* row = Wd + (size_t)i * rb;
    float a[1] = {0.f};
    for (int sb = 0; sb < K / 256; ++sb) {
        float xv[1][8];
        const float4* xp = (const float4*)(ht + sb * 256 + lane * 8);
        const float4 p = xp[0], q = xp[1];
        xv[0][0] = p.x; xv[0][1] = p.y; xv[0][2] = p.z; xv[0][3] = p.w;
        xv[0][4] = q.x; xv[0][5] = q.y; xv[0][6] = q.z; xv[0][7] = q.w;
        dotq<TS, 1>(row, sb, lane, xv, a, tb);
    }
    const float d = warp_sum(a[0]);
    if (lane == 0) moe[(size_t)t * M + i] += d * sigm(sg[t]);
}

// Q8L shared expert (q8l.cuh). gate/up: warp per row, all NCH chunks of both rows loaded first; warp M computes the
// scalar gate as k_shared_gu. down: R rows per warp.
template <int NCH>
__global__ void __launch_bounds__(128) k_q8l_shared_gu(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                                                      size_t rb, int M, const float* __restrict__ wsg,
                                                      const float* __restrict__ x, float* __restrict__ h,
                                                      float* __restrict__ sg, const float* __restrict__ wr = nullptr,
                                                      float* __restrict__ rlog = nullptr, int NR = 0) {
    constexpr int K = 512 * NCH;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int t = blockIdx.y;
    const float* xt = x + (size_t)t * K;
    if (r > M + NR) return;
    if (r > M) {  // router row r - M - 1 (fp32 weights), same lane pattern as the scalar gate
        const float* w = wr + (size_t)(r - M - 1) * K;
        float a = 0.f;
#pragma unroll 4
        for (int k = lane * 4; k < K; k += 128) {
            const float4 wv = __ldg((const float4*)(w + k)), xv = __ldg((const float4*)(xt + k));
            a = fmaf(wv.x, xv.x, a);
            a = fmaf(wv.y, xv.y, a);
            a = fmaf(wv.z, xv.z, a);
            a = fmaf(wv.w, xv.w, a);
        }
        a = warp_sum(a);
        if (lane == 0) rlog[(size_t)t * NR + (r - M - 1)] = a;
        return;
    }
    if (r == M) {
        float a = 0.f;
        for (int k = lane * 4; k < K; k += 128) {
            const float4 wv = __ldg((const float4*)(wsg + k)), xv = __ldg((const float4*)(xt + k));
            a = fmaf(wv.x, xv.x, a);
            a = fmaf(wv.y, xv.y, a);
            a = fmaf(wv.z, xv.z, a);
            a = fmaf(wv.w, xv.w, a);
        }
        a = warp_sum(a);
        if (lane == 0) sg[t] = a;
        return;
    }
    Q8Lw wg[NCH], wu[NCH];
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
        q8l_load(Wg + (size_t)r * rb, c, lane, wg[c]);
        q8l_load(Wu + (size_t)r * rb, c, lane, wu[c]);
    }
    float ag = 0.f, au = 0.f;
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
        float xv[16];
        q8l_x(xt, c, lane, false, xv);
        ag += q8l_dot(wg[c], xv);
        au += q8l_dot(wu[c], xv);
    }
    const float g = warp_sum(ag), u = warp_sum(au);
    if (lane == 0) h[(size_t)t * M + r] = silu(g) * u;
}

template <int NCH, int R>
__global__ void __launch_bounds__(128) k_q8l_shared_down(const uint8_t* __restrict__ Wd, size_t rb, int M,
                                                        const float* __restrict__ h, const float* __restrict__ sg,
                                                        float* __restrict__ moe) {
    constexpr int K = 512 * NCH;
    const int lane = threadIdx.x & 31;
    const int i0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * R;
    const int t = blockIdx.y;
    if (i0 >= M) return;
    const float* ht = h + (size_t)t * K;
    Q8Lw w[NCH][R];
#pragma unroll
    for (int c = 0; c < NCH; ++c)
#pragma unroll
        for (int r = 0; r < R; ++r) q8l_load(Wd + (size_t)min(i0 + r, M - 1) * rb, c, lane, w[c][r]);
    float a[R];
#pragma unroll
    for (int r = 0; r < R; ++r) a[r] = 0.f;
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
        float xv[16];
        q8l_x(ht, c, lane, false, xv);
#pragma unroll
        for (int r = 0; r < R; ++r) a[r] += q8l_dot(w[c][r], xv);
    }
    const float gate = sigm(sg[t]);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float s = warp_sum(a[r]);
        if (lane == 0 && i0 + r < M) moe[(size_t)t * M + i0 + r] += s * gate;
    }
}

// the same for rows of 256 values, four a warp (two by each half of its lanes), 16 a block; mail: the finished rows also go to the
// other card (Scratch::mail)
__global__ void __launch_bounds__(128) k_q8l_shared_down256(const uint8_t* __restrict__ Wd, size_t rb, int M, const float* __restrict__ h,
                                                            const float* __restrict__ sg, float* __restrict__ moe, unsigned long long* mail, unsigned tag) {
    __shared__ float v[16];
    const int lane = threadIdx.x & 31, hf = lane >> 4, wi = threadIdx.x >> 5, i0 = blockIdx.x * 16, t = blockIdx.y;
    Q8Lw w[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) q8l_load256(Wd + (size_t)(i0 + wi * 4 + hf * 2 + r) * rb, lane, w[r]);
    float xv[16];
    q8l_x(h + (size_t)t * 256, 0, lane, true, xv);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        float a = q8l_dot(w[r], xv);
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if ((lane & 15) == 0) v[wi * 4 + hf * 2 + r] = a;
    }
    const float gate = sigm(sg[t]);
    __syncthreads();
    if (threadIdx.x < 16) {
        const size_t i = (size_t)t * M + i0 + threadIdx.x;
        const float s = moe[i] + v[threadIdx.x] * gate;
        moe[i] = s;
        if (mail) mail_put(mail, i, s, tag);
    }
}

template <int TS>
void launch_shared(const DW& g, const DW& u, const DW& d, const float* wsg, const float* x, float* h, float* sg,
                   float* moe, int T, cudaStream_t st) {
    if (u.type != g.type || d.type != g.type || g.K % 256 || d.K % 256) throw std::runtime_error("shared expert shapes");
    if constexpr (TS == T_Q8L) {
        static const int on = env_int("NEO_Q8L_MV", 1);
        if (on && g.K == 2048 && d.K == 512 && d.M % 4 == 0) {
            k_q8l_shared_gu<4><<<dim3((unsigned)((g.M + 1 + 3) / 4), (unsigned)T), 128, 0, st>>>(
                g.d, u.d, g.row_bytes, (int)g.M, wsg, x, h, sg);
            k_q8l_shared_down<1, 4><<<dim3((unsigned)((d.M + 15) / 16), (unsigned)T), 128, 0, st>>>(
                d.d, d.row_bytes, (int)d.M, h, sg, moe);
            return;
        }
    }
    k_shared_gu<TS><<<dim3((unsigned)((g.M + 1 + 3) / 4), (unsigned)T), 128, 0, st>>>(g.d, u.d, g.row_bytes, (int)g.K,
                                                                                    (int)g.M, wsg, x, h, sg);
    k_shared_down<TS><<<dim3((unsigned)((d.M + 3) / 4), (unsigned)T), 128, 0, st>>>(d.d, d.row_bytes, (int)d.K,
                                                                                  (int)d.M, h, sg, moe);
}

// hc mixer tail in one launch: lo = silu(li[:256] / hc) per token (block prologue), inject = li[256:260] / hc; then a
// warp per column i computes the hc up-projection rows i + s*n_embd (s = 0..3) and writes
// mixed[t][i] = (sum_s xn[t][s][i] * sigmoid(gate_s)) / hc, as hc_lo + matvec + hc_mix did in three launches.
template <int TU>
__global__ void __launch_bounds__(512) k_hc_up_mix(const uint8_t* __restrict__ Wup, size_t rb, const float* __restrict__ part,
                                                  int P, int nr, int has_inject, const float* __restrict__ xn,
                                                  float* __restrict__ mixed, float* __restrict__ inject, int n_embd) {
    __shared__ __align__(16) uint32_t tabs[qtab_words<TU>() > 0 ? qtab_words<TU>() : 1];
    __shared__ __align__(16) float lo[256];
    const QTab tb = qtab_load<TU>(tabs);
    const int t = blockIdx.y;
    // li = the down projection, summed over its split-K parts in order
    auto li = [&](int j) {
        float v = 0.f;
        for (int p = 0; p < P; ++p) v += part[((size_t)p * gridDim.y + t) * nr + j];
        return v;
    };
    for (int j = threadIdx.x; j < 256; j += blockDim.x) lo[j] = silu(li(j) * 0.25f);
    if (has_inject && blockIdx.x == 0 && threadIdx.x < 4)
        inject[t * 4 + threadIdx.x] = li(256 + threadIdx.x) * 0.25f;
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int i = blockIdx.x * 16 + (threadIdx.x >> 5);
    if (i >= n_embd) return;
    float xv[1][8];
    {
        const float4 a = *(const float4*)(lo + lane * 8), b = *(const float4*)(lo + lane * 8 + 4);
        xv[0][0] = a.x; xv[0][1] = a.y; xv[0][2] = a.z; xv[0][3] = a.w;
        xv[0][4] = b.x; xv[0][5] = b.y; xv[0][6] = b.z; xv[0][7] = b.w;
    }
    float g[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        float a1[1] = {0.f};
        dotq<TU, 1>(Wup + (size_t)(s * n_embd + i) * rb, 0, lane, xv, a1, tb);
        g[s] = warp_sum(a1[0]);
    }
    if (lane == 0) {
        const size_t b = (size_t)t * 4 * n_embd + i;
        float acc = xn[b] * sigm(g[0]);
        for (int s = 1; s < 4; ++s) acc += xn[b + s * n_embd] * sigm(g[s]);
        mixed[(size_t)t * n_embd + i] = acc * 0.25f;
    }
}

// Q8L version of k_hc_up_mix: 8 warps x 2 columns per block; a half-warp reads one 256-value row (lanes 16-31 the rows
// s = 1, 3, lanes 0-15 s = 0, 2). The weight loads are issued before the prologue computes lo.
__global__ void __launch_bounds__(256) k_q8l_hc_up_mix(const uint8_t* __restrict__ Wup, size_t rb, const float* __restrict__ part,
                                                       int P, int nr, int has_inject, const float* __restrict__ xn,
                                                       float* __restrict__ mixed, float* __restrict__ inject, int n_embd) {
    __shared__ __align__(16) float lo[256];
    const int t = blockIdx.y, lane = threadIdx.x & 31, hf = lane >> 4;
    const int i0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 2;
    Q8Lw w[2][2];
#pragma unroll
    for (int cc = 0; cc < 2; ++cc)
#pragma unroll
        for (int k = 0; k < 2; ++k)
            q8l_load256(Wup + (size_t)((hf + 2 * k) * n_embd + min(i0 + cc, n_embd - 1)) * rb, lane, w[cc][k]);
    auto li = [&](int j) {
        float v = 0.f;
        for (int p = 0; p < P; ++p) v += part[((size_t)p * gridDim.y + t) * nr + j];
        return v;
    };
    lo[threadIdx.x] = silu(li(threadIdx.x) * 0.25f);
    if (has_inject && blockIdx.x == 0 && threadIdx.x < 4) inject[t * 4 + threadIdx.x] = li(256 + threadIdx.x) * 0.25f;
    __syncthreads();
    float xv[16];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float4 v = *(const float4*)(lo + 16 * (lane & 15) + 4 * k);
        xv[4 * k] = v.x; xv[4 * k + 1] = v.y; xv[4 * k + 2] = v.z; xv[4 * k + 3] = v.w;
    }
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
        float g0 = q8l_dot(w[cc][0], xv), g1 = q8l_dot(w[cc][1], xv);
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            g0 += __shfl_xor_sync(0xffffffffu, g0, o);
            g1 += __shfl_xor_sync(0xffffffffu, g1, o);
        }
        const float o0 = __shfl_xor_sync(0xffffffffu, g0, 16), o1 = __shfl_xor_sync(0xffffffffu, g1, 16);
        const int i = i0 + cc;
        if (lane == 0 && i < n_embd) {
            const float gs[4] = {g0, o0, g1, o1};
            const size_t b = (size_t)t * 4 * n_embd + i;
            float acc = xn[b] * sigm(gs[0]);
            for (int s = 1; s < 4; ++s) acc += xn[b + s * n_embd] * sigm(gs[s]);
            mixed[(size_t)t * n_embd + i] = acc * 0.25f;
        }
    }
}

template <int TU>
void launch_hc_up_mix(const DW& up, const float* part, int P, int nr, bool has_inject, const float* xn, float* mixed,
                      float* inject, int T, int n_embd, cudaStream_t st) {
    if (up.K != 256 || up.M != 4 * n_embd) throw std::runtime_error("hc up: shape");
    if constexpr (TU == T_Q8L) {
        static const int on = env_int("NEO_Q8L_MV", 1);
        if (on) {
            k_q8l_hc_up_mix<<<dim3((unsigned)((n_embd + 15) / 16), (unsigned)T), 256, 0, st>>>(
                up.d, up.row_bytes, part, P, nr, has_inject ? 1 : 0, xn, mixed, inject, n_embd);
            return;
        }
    }
    k_hc_up_mix<TU><<<dim3((unsigned)((n_embd + 15) / 16), (unsigned)T), 512, 0, st>>>(up.d, up.row_bytes, part, P, nr,
                                                                                    has_inject ? 1 : 0, xn, mixed,
                                                                                    inject, n_embd);
}

__global__ void k_silu_mul(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ h, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = silu(g[i]) * u[i];
}

__global__ void k_ffn_combine(float* __restrict__ moe, const float* __restrict__ sh, const float* __restrict__ sg,
                              int n_embd) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    moe[(size_t)t * n_embd + i] += sh[(size_t)t * n_embd + i] * sigm(sg[t]);
}

// ---------------------------------------------------------------- PLE

// per (t, s): gate = sigmoid(sgn(sc) sqrt(max(|sc|, 1e-6))), sc = <rms(key_s) nk_s, rms(res_s) nq_s> / sqrt(n_embd);
// A = value * gate (gated value), B = rms(A) * nc_s (conv input)
// A block a token and stream, 512 threads, a value of four a thread and all of a kind asked for at once (a value a thread and one after the other took 20 us)
__global__ void __launch_bounds__(512) k_ple_gate(const float* __restrict__ res, const float* __restrict__ key, const float* __restrict__ value,
                           const float* __restrict__ nk, const float* __restrict__ nq, const float* __restrict__ nc,
                           float* __restrict__ A, float* __restrict__ B, int n_embd, int hc, float eps) {
    __shared__ float sh[16][2];
    const int ts = blockIdx.x, t = ts / hc, s = ts % hc, tid = threadIdx.x, wi = tid >> 5;
    const bool is = 4 * tid < n_embd;  // (512 threads x 4: a stream of 2,048 values)
    const float4 k = ldf4_if((const float4*)(key + (size_t)ts * n_embd) + tid, is), x = ldf4_if((const float4*)(res + (size_t)ts * n_embd) + tid, is), v = ldf4_if((const float4*)(value + (size_t)t * n_embd) + tid, is),
                 wk = ldf4_if((const float4*)(nk + (size_t)s * n_embd) + tid, is), wq = ldf4_if((const float4*)(nq + (size_t)s * n_embd) + tid, is), wc = ldf4_if((const float4*)(nc + (size_t)s * n_embd) + tid, is);
    auto dot = [](const float4& a, const float4& b) { return (a.x * b.x + a.y * b.y) + (a.z * b.z + a.w * b.w); };
    auto sum = [&](float a, float b, float& oa, float& ob) {
#pragma unroll
        for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o), b += __shfl_xor_sync(0xffffffffu, b, o);
        if (!(tid & 31)) sh[wi][0] = a, sh[wi][1] = b;
        __syncthreads();
        oa = ob = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) oa += sh[i][0], ob += sh[i][1];
        __syncthreads();
    };
    // the key's and the residual's norm factors only scale the product of the two: everything in one sum
    const float4 a = make_float4(k.x * wk.x, k.y * wk.y, k.z * wk.z, k.w * wk.w), b = make_float4(x.x * wq.x, x.y * wq.y, x.z * wq.z, x.w * wq.w);
    float sk, sx, d, sv;
    sum(dot(k, k), dot(x, x), sk, sx);
    sum(dot(a, b), dot(v, v), d, sv);
    const float sc = d * rsqrtf(sk / n_embd + eps) * rsqrtf(sx / n_embd + eps) * (1.0f / sqrtf((float)n_embd));
    const float mag = sqrtf(fminf(fmaxf(fabsf(sc), 1e-6f), INFINITY)), gate = sigm(sc > 0.f ? mag : sc < 0.f ? -mag : 0.f), ca = rsqrtf(sv * gate * gate / n_embd + eps);
    if (!is) return;
    const float4 o = make_float4(v.x * gate, v.y * gate, v.z * gate, v.w * gate);
    ((float4*)(A + (size_t)ts * n_embd))[tid] = o;
    ((float4*)(B + (size_t)ts * n_embd))[tid] = make_float4(o.x * ca * wc.x, o.y * ca * wc.y, o.z * ca * wc.z, o.w * ca * wc.w);
}

// out[c][t] = silu(sum_k w[c][k] x[c][t + k*dil]) over x = [hist(HIST) | B(T)]; res += A + out; hist <- last HIST
template <int KERN, int DIL>
__global__ void k_ple_conv(float* __restrict__ res, const float* __restrict__ A, const float* __restrict__ B,
                           const float* __restrict__ w, float* __restrict__ hist, int T, int C, int commit) {
    constexpr int HIST = (KERN - 1) * DIL;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float wk[KERN];
#pragma unroll
    for (int k = 0; k < KERN; ++k) wk[k] = w[c * KERN + k];
    auto xpad = [&](int j) -> float { return j < HIST ? hist[(size_t)j * C + c] : B[(size_t)(j - HIST) * C + c]; };
    for (int t = 0; t < T; ++t) {
        float a = 0.f;
#pragma unroll
        for (int k = 0; k < KERN; ++k) a += wk[k] * xpad(t + k * DIL);
        const float o = silu(a);
        if (res) res[(size_t)t * C + c] += A[(size_t)t * C + c] + o;
    }
    if (!commit) return;
    float nh[HIST];
#pragma unroll
    for (int j = 0; j < HIST; ++j) nh[j] = xpad(T + j);
#pragma unroll
    for (int j = 0; j < HIST; ++j) hist[(size_t)j * C + c] = nh[j];
}

// prompts: k_ple_conv<4, 3> with 8 tokens' values asked for at once. The same sums
__global__ void __launch_bounds__(256) k_ple_conv8(float* __restrict__ res, const float* __restrict__ A, const float* __restrict__ B,
                                                   const float* __restrict__ w, float* __restrict__ hist, int T, int C, int commit) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float wk[4], x[9 + 8];
#pragma unroll
    for (int k = 0; k < 4; ++k) wk[k] = w[c * 4 + k];
#pragma unroll
    for (int j = 0; j < 9; ++j) x[j] = hist[(size_t)j * C + c];
    int t = 0;
    for (; t + 8 <= T; t += 8) {
        float r[8], a[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const size_t i = (size_t)(t + e) * C + c;
            x[9 + e] = __ldg(B + i), a[e] = __ldg(A + i), r[e] = res[i];
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            float s = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) s += wk[k] * x[e + 3 * k];
            res[(size_t)(t + e) * C + c] = r[e] + (a[e] + silu(s));
        }
#pragma unroll
        for (int j = 0; j < 9; ++j) x[j] = x[j + 8];
    }
    for (; t < T; ++t) {
        const size_t i = (size_t)t * C + c;
        x[9] = B[i];
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) s += wk[k] * x[3 * k];
        res[i] += A[i] + silu(s);
#pragma unroll
        for (int j = 0; j < 9; ++j) x[j] = x[j + 1];
    }
    if (!commit) return;
#pragma unroll
    for (int j = 0; j < 9; ++j) hist[(size_t)j * C + c] = x[j];
}

__global__ void k_bf16_f32(const uint16_t* __restrict__ s, float* __restrict__ d, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = __uint_as_float(((uint32_t)s[i]) << 16);
}
// n values of Q8_0 blocks (fp16 scale, 32 int8), one block a warp
__global__ void k_q8_f32(const uint8_t* __restrict__ s, float* __restrict__ d, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint8_t* b = s + (size_t)(i / 32) * 34;
    d[i] = __half2float(*(const __half*)b) * (float)(int)*(const signed char*)(b + 2 + i % 32);
}

#include "d2k.cuh"
#include "kq.cuh"
#include "kqwin.cuh"
#include "exone.cuh"
#include "halfk.cuh"
#include "wholek.cuh"
#include "attw.cuh"
#include "atttile.cuh"
static const int g_kq3 = env_int("NEO_KQ3", 1);  // 0: k_kq_gu and k_kq_dn
static const int g_kq4 = env_int("NEO_KQ4", 1);  // 0: k_kq_gu3 and k_kq_dn3

template <int TG>
void launch_gate_up_u(const DW& g, const DW& u, const float* x, const int* ids, float* h, int T, int n_used,
                      cudaStream_t st) {
    if (u.type != g.type || g.K != 2048 || g.row_bytes % 4)
        throw std::runtime_error("moe: gate/up experts: one type, K = 2048, 4-byte rows");
    if constexpr (xd_type<TG>()) {
        static const int xd = env_int("NEO_XD", 1);
        if (xd && n_used == 8) {
            const int per = (8 * (int)g.M + XD_BPT * XD_NW - 1) / (XD_BPT * XD_NW);
            k_xd_gu<TG><<<dim3(XD_BPT, T), XD_NW * 32, 0, st>>>(g.d, u.d, g.row_bytes, u.row_bytes, (int)g.M, x, ids,
                                                                 h, per);
            return;
        }
    }
    if constexpr (kq_type<TG>()) {  // two cards: the halves (256 rows)
        static const int kq = env_int("NEO_KQ", 1);
        if (kq && g.M == 256 && n_used == 8 && g.row_bytes == u.row_bytes && g.row_bytes % 16 == 0) {
            if (g_kq4 && (int)g.row_bytes == kq_rb_gu<TG>()) k_kq_gu4<TG, 2><<<dim3(kq_blocks3(T), T), KQ_NW * 32, 0, st>>>(g.d, u.d, x, ids, h);
            else if (g_kq3 && (int)g.row_bytes == kq_rb_gu<TG>()) k_kq_gu3<TG, 2><<<dim3(kq_blocks3(T), T), KQ_NW * 32, 0, st>>>(g.d, u.d, x, ids, h);
            else k_kq_gu<TG><<<dim3(kq_blocks(T), T), KQ_NW * 32, 0, st>>>(g.d, u.d, g.row_bytes, (int)g.M, x, ids, h);
            return;
        }
    }
    const int nunits = (int)g.M * T * n_used;
    const int blocks = std::min(MOE_BLOCKS, (nunits + SGW - 1) / SGW);
    k_moe_gate_up<TG><<<blocks, SGW * 32, 0, st>>>(g.d, u.d, g.row_bytes, u.row_bytes, (int)g.M, x, ids, h,
                                                  n_used, nunits);
}
template <int TD>
void launch_down(const DW& d, const float* h, const int* ids, const float* w, float* y, int T, int n_used,
                 cudaStream_t st) {
    if ((d.K != 512 && d.K != 256) || d.row_bytes % 4 || n_used != 8) throw std::runtime_error("moe: down experts: K = 512 or 256, top-8");
    if constexpr (xd_type<TD>()) {
        static const int xd = env_int("NEO_XD", 1);
        if (xd && d.K == 512) {
            const int per = ((int)d.M + XD_BPT * XD_NW - 1) / (XD_BPT * XD_NW);
            k_xd_dn<TD><<<dim3(XD_BPT, T), XD_NW * 32, 0, st>>>(d.d, d.row_bytes, (int)d.M, h, ids, w, y, per);
            return;
        }
    }
    if constexpr (kq_type<TD>()) {
        static const int kq = env_int("NEO_KQ", 1);
        if (kq && d.K == 256 && d.row_bytes % 16 == 0) {
            if (g_kq4 && (int)d.row_bytes == kq_rb_dn<TD>() && d.M == 2048) k_kq_dn4<TD><<<dim3(kq_blocks3(T), T), KQ_NW * 32, 0, st>>>(d.d, h, ids, w, y);
            else if (g_kq3 && (int)d.row_bytes == kq_rb_dn<TD>() && d.M == 2048) k_kq_dn3<TD><<<dim3(kq_blocks(T), T), KQ_NW * 32, 0, st>>>(d.d, h, ids, w, y);
            else k_kq_dn<TD><<<dim3(kq_blocks(T), T), KQ_NW * 32, 0, st>>>(d.d, d.row_bytes, (int)d.M, h, ids, w, y);
            return;
        }
    }
    const int nunits = (int)d.M * T;
    const int blocks = std::min(MOE_BLOCKS, (nunits + SGW - 1) / SGW);
    if (d.K == 256) k_moe_down<TD, 1><<<blocks, SGW * 32, 0, st>>>(d.d, d.row_bytes, (int)d.M, h, ids, w, y, nunits);
    else k_moe_down<TD, 2><<<blocks, SGW * 32, 0, st>>>(d.d, d.row_bytes, (int)d.M, h, ids, w, y, nunits);
}
}  // namespace

#define NEO_TYPE_SWITCH(t, F, ...)                                                              \
    switch (t) {                                                                                 \
        case T_F32: F<T_F32>(__VA_ARGS__); break;                                                \
        case T_BF16: F<T_BF16>(__VA_ARGS__); break;                                              \
        case T_Q8_0: F<T_Q8_0>(__VA_ARGS__); break;                                              \
        case T_Q8L: F<T_Q8L>(__VA_ARGS__); break;                                                \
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
        default: throw std::runtime_error(fmt("unsupported expert type %u", (unsigned)t));       \
    }

#define NEO_QTYPE_SWITCH(t, F, ...)                                                             \
    switch (t) {                                                                                 \
        case T_Q8_0: F<T_Q8_0>(__VA_ARGS__); break;                                              \
        case T_Q8L: F<T_Q8L>(__VA_ARGS__); break;                                                \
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
        default: throw std::runtime_error(fmt("unsupported expert type %u", (unsigned)t));       \
    }

void hc_init(const float* x0, float* res, int T, int n_embd, int hc, cudaStream_t st) {
    k_hc_init<<<dim3(8, T), 256, 0, st>>>(x0, res, n_embd, hc);
}
// xn is written anew: its fp16 form in the scratch, if there, is the old one's
static void xn_changed(const float* xn) {
    Scratch* s = current_scratch();
    if (s && s->xh_src == xn) s->xh_src = nullptr;
}
void hc_norm(const float* res, const float* w, float* xn, int T, int n_embd, int hc, float eps, cudaStream_t st) {
    if (hc != 4) throw std::runtime_error("hc_norm: hc must be 4");
    xn_changed(xn);
    k_hc_norm<<<T * hc, 512, 0, st>>>(res, w, xn, n_embd, eps);
}
void hc_lo(const float* li, int ld, int n_lo, int hc, bool has_inject, float* lo, float* inject, int T,
           cudaStream_t st) {
    k_hc_lo<<<dim3((n_lo + hc + 127) / 128, T), 128, 0, st>>>(li, ld, n_lo, hc, has_inject, lo, inject);
}
void hc_mix(const float* xn, const float* gate, float* mixed, int T, int n_embd, int hc, cudaStream_t st) {
    xn_changed(mixed);
    k_hc_mix<<<dim3((n_embd + 255) / 256, T), 256, 0, st>>>(xn, gate, mixed, n_embd, hc);
}
void hc_mix_prep(const float* res, const float* scales, const float* w, const float* gate, float* mixed, int T, cudaStream_t st) {
    Scratch& S = scratch();
    Scratch::Mixed& m = S.mx;
    size_t o = 0;
    if (m.src && mixed >= m.src && m.K == 2048) {  // to the place the block's matrices look for them
        const int r = (int)((mixed - m.src) / 2048);
        o = m.off + (size_t)r * 2048;
        if (m.a < m.b && m.b == r) m.b = r + T;
        else m.a = r, m.b = r + T;
    } else S.xh_src = mixed, S.xh_K = 2048, S.xh_rows = T, S.xh_sums = S.xh_fresh = true;
    k_hc_mix_prep<<<T, 256, 0, st>>>(res, scales, w, gate, mixed, S.xh + o, S.xsinv + o / 256, S.xs16 + o / 16);
    CK(cudaGetLastError());
}
bool hc_post_norm(float* res, const float* out, const float* inject, const float* w, float* xn, int T, int n_embd,
                  int hc, float eps, cudaStream_t st, const DW* prep, const float* out2, bool may) {
    if (hc != 4 || n_embd > 4096) throw std::runtime_error("hc_post_norm: shape");
    static const bool fuse = env_int("NEO_HC_NORM_PREP", 1) && env_int("NEO_XH_REUSE", 1);
    if (fuse && prep && n_embd == 2048 && prep->K == 8192 && prep->type == T_Q8L && gemm_h2_takes(*prep, T)) {
        Scratch& S = scratch();
        static const int lean_on = env_int("NEO_HC_MIX_PREP", 1);  // 0: xn in memory, and k_hc_mix
        const bool lean = may && lean_on;
        if (lean) stale(xn, (size_t)T * hc * n_embd * 4, st);
        static const int by8 = env_int("NEO_HC_POST8", 1);  // 0: k_hc_post_norm_prep, 4 values a thread
        if (by8) (out2 ? k_hc_post_norm_prep8<true> : k_hc_post_norm_prep8<false>)<<<T, 256, 0, st>>>(res, out, out2, inject, w, xn, S.xh, S.xsinv, eps, lean);
        else if (out2) k_hc_post_norm_prep<true><<<T * 4, 512, 0, st>>>(res, out, inject, w, xn, S.xh, S.xsinv, eps, out2, lean);
        else k_hc_post_norm_prep<false><<<T * 4, 512, 0, st>>>(res, out, inject, w, xn, S.xh, S.xsinv, eps, nullptr, lean);
        S.xh_src = xn, S.xh_K = 8192, S.xh_rows = T, S.xh_sums = false, S.xh_fresh = false;
        return lean;
    }
    if (out2) duo_add((float*)out, out2, T, st);
    xn_changed(xn);
    k_hc_post_norm<<<T * 4, 512, 0, st>>>(res, out, inject, w, xn, n_embd, eps);
    return false;
}
void hc_post(float* res, const float* out, const float* inject, int T, int n_embd, int hc, cudaStream_t st) {
    k_hc_post<<<dim3((n_embd + 255) / 256, T), 256, 0, st>>>(res, out, inject, n_embd, hc);
}

void gdn_conv(const float* qkvz, int ld, float* conv_state, const float* w, float* out, int T, int channels, bool commit,
              cudaStream_t st) {
    static const int c8 = env_int("NEO_GDN_CONV8", 1);  // 0: one token at a time. Same results
    static const int ts = env_int("NEO_GDN_CONVT", 1);  // 0: k_gdn_conv8
    if (c8 && ts && T >= 256) {
        k_gdn_conv8t<256><<<dim3((channels + 255) / 256, (T + 255) / 256), 256, 0, st>>>(qkvz, ld, conv_state, w, out, T, channels);
        if (commit) k_gdn_conv_state<<<(channels + 255) / 256, 256, 0, st>>>(qkvz, ld, conv_state, T, channels);
    } else if (c8 && T >= 17) k_gdn_conv8<<<(channels + 255) / 256, 256, 0, st>>>(qkvz, ld, conv_state, w, out, T, channels, commit);
    else if (T == 1) k_gdn_conv<<<(channels + 255) / 256, 256, 0, st>>>(qkvz, ld, conv_state, w, out, T, channels, commit);  // T1: baseline 8 warps/SM geometry (plain/MTP draft)
    else k_gdn_conv<<<(channels + 31) / 32, 32, 0, st>>>(qkvz, ld, conv_state, w, out, T, channels, commit);  // 32-thread blocks: all 56 SMs instead of 32
}
void gdn_gates(const float* ba, const float* dt, const float* a, float* beta, float* g, int T, int nvh,
               cudaStream_t st) {
    k_gdn_gates<<<T, 32, 0, st>>>(ba, dt, a, beta, g, nvh);
}
void gdn_delta(const float* qkv, float* state, const float* beta, const float* g, float* out, int T, int nkh, int nvh, bool commit,
               float eps, cudaStream_t st, float* kq, float* blk) {
    static const int gdn2 = env_int("NEO_GDN2", 1);
    if (gdn2 && T >= 17) {
        const size_t n = (size_t)T * nkh * SD;
        if (!kq) throw std::runtime_error("gdn_delta: scratch needed from 17 tokens on");
        static const int chk = env_int("NEO_GDN_CHECK", 0);  // test: against k_gdn_delta (no commit)
        static thread_local float* o2 = nullptr;
        const size_t no = (size_t)T * nvh * SD;
        if (chk) {
            static thread_local size_t o2n = 0;
            if (no > o2n) {
                if (o2) cudaFree(o2);
                CK(cudaMalloc(&o2, no * 4));
                o2n = no;
            }
            k_gdn_delta<<<dim3(nvh, SD / 32), 32, 0, st>>>(qkv, state, beta, g, o2, T, nkh, nvh, eps, 0);
        }
        static const int ahead = env_int("NEO_GDN_AHEAD", 1);
        const auto qk = [&](int a) { k_gdn_qk<<<dim3(T - a, nkh), 32, 0, st>>>(qkv + (size_t)a * (2 * nkh + nvh) * SD, kq + (size_t)a * nkh * SD, kq + n + (size_t)a * nkh * SD, nkh, nvh, eps); };
        static const int by8 = env_int("NEO_GDN_BLOCK", 1);
        if (blk && by8 && commit && nvh == 2 * nkh) {
            const int ng = T / GB, t8 = ng * GB, tl = T - t8;
            float* const gr = blk + (size_t)T * nkh * SD * 2;
            k_gdn_gram<<<dim3(ng, nkh), 32, 0, st>>>(qkv, blk, gr, nkh, nvh, eps);
            k_gdn_delta8<<<dim3(nvh, SD / 16), 64, 0, st>>>(qkv, blk, gr, state, beta, g, out, ng, nkh, nvh);
            const size_t o = (size_t)t8 * nkh * SD, C = (size_t)(2 * nkh + nvh) * SD;
            if (tl) qk(t8), k_gdn_delta2<true><<<dim3(nvh, SD / 8), 32, 0, st>>>(qkv + t8 * C, kq + o, kq + n + o, state, beta + (size_t)t8 * nvh,
                                                                        g + (size_t)t8 * nvh, out + (size_t)t8 * nvh * SD, tl, nkh, nvh, commit);
            CK(cudaGetLastError());
        } else {
            qk(0);
            if (ahead) k_gdn_delta2<true><<<dim3(nvh, SD / 8), 32, 0, st>>>(qkv, kq, kq + n, state, beta, g, out, T, nkh, nvh, commit);
            else k_gdn_delta2<false><<<dim3(nvh, SD / 8), 32, 0, st>>>(qkv, kq, kq + n, state, beta, g, out, T, nkh, nvh, commit);
        }
        if (chk) {
            std::vector<float> a(no), b(no);
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(a.data(), out, no * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(), o2, no * 4, cudaMemcpyDeviceToHost));
            double s2 = 0, d2 = 0, mx = 0;
            for (size_t i = 0; i < no; ++i) {
                s2 += (double)b[i] * b[i];
                const double d = (double)a[i] - b[i];
                d2 += d * d;
                mx = std::max(mx, std::fabs(d));
            }
            fprintf(stderr, "gdn check T=%d: rel rms %.3e max %.3e (rms %.3e)\n", T, std::sqrt(d2 / (s2 + 1e-30)), mx, std::sqrt(s2 / no));
        }
        return;
    }
    k_gdn_delta<<<dim3(nvh, SD / 32), 32, 0, st>>>(qkv, state, beta, g, out, T, nkh, nvh, eps, commit);
}
void gdn_out_norm(const float* o, const float* z, int ldz, const float* w, float* out, int T, int nvh, float eps,
                  cudaStream_t st) {
    k_gdn_out_norm<<<T * nvh, SD, 0, st>>>(o, z, ldz, w, out, nvh, eps);
}

// where a kernel puts the fp16 form of rows it does not write in fp32, for the matrix W that reads them next (gemm_tiles finds them);
// false: W does not take them so
static bool keep_rows(const float* src, int rows, const DW& W, size_t& o, cudaStream_t st) {
    static const int on = env_int("NEO_OUT_PREP", 1) && env_int("NEO_XH_REUSE", 1);  // 0: fp32 rows, then k_xprep
    Scratch& S = scratch();
    if (!on || rows < 17 || W.K % 256 || !gemm_h2_takes(W, rows)) return false;
    o = 0;
    if (S.mx.src) {  // two cards, a prompt step: the matrix goes over them in parts
        o = S.mx.off;
        if (o + (size_t)rows * W.K > S.xh_cap) return false;
        S.mx.src = src, S.mx.K = (int)W.K, S.mx.a = 0, S.mx.b = rows;
    } else S.xh_src = src, S.xh_K = (int)W.K, S.xh_rows = rows, S.xh_sums = S.xh_fresh = true;
    stale(src, (size_t)rows * W.K * 4, st);
    return true;
}
bool gdn_out_prep(const float* o, const float* z, int ldz, const float* w, const float* out, int T, int nvh, float eps, const DW& W, cudaStream_t st) {
    size_t a;
    if (W.K != nvh * SD || !keep_rows(out, T, W, a, st)) return false;
    Scratch& S = scratch();
    k_gdn_out_prep<<<(unsigned)(((size_t)T * nvh * SD / 256 + 7) / 8), 256, 0, st>>>(o, z, ldz, w, T, nvh, eps, S.xh + a, S.xsinv + a / 256, S.xs16 + a / 16);
    CK(cudaGetLastError());
    return true;
}
void qsa_prep(const float* qf, const float* kin, const float* vin, const float* q_norm, const float* k_norm,
              float* q_out, KVView kv, const int* dpos, int T, int n_head, int n_kv, float eps, float rope_base,
              int n_rot, int max_T, const int* sect, cudaStream_t st) {
    static const int by8 = env_int("NEO_ATTN_PREP8", 1);  // 0: k_qsa_prep, a value a thread
    if (by8 && T >= 17 && kv.int8 && n_rot % 16 == 0 && n_rot <= HD) {
        const int nq = q_out ? n_head : 0;
        k_qsa_prep8<<<T, 32 * (nq + 2 * n_kv), 0, st>>>(qf, kin, vin, q_norm, k_norm, q_out, kv, dpos, nq, n_head, n_kv, eps, rope_base, n_rot, max_T, sect[0], sect[1],
                                                       sect[2], sect[3]);
        CK(cudaGetLastError());
        return;
    }
    if (!q_out) throw std::runtime_error("attention: no place for the queries");
    k_qsa_prep<<<dim3(T, n_head + 2 * n_kv), HD, 0, st>>>(qf, kin, vin, q_norm, k_norm, q_out, kv, dpos, n_head, n_kv,
                                                          eps, rope_base, n_rot, max_T, sect[0], sect[1], sect[2], sect[3]);
}

__global__ void k_rope_rows(float* __restrict__ tab, int from, int n_rot, float base) {
    const int p = from + blockIdx.x, i = threadIdx.x;
    if (i >= n_rot / 2) return;
    const float theta = (float)p * powf(powf(base, -2.0f / n_rot), (float)i);
    float* const o = tab + (size_t)(p % ROPE_ROWS) * HD + i;
    o[0] = cosf(theta), o[HD / 2] = sinf(theta);
}
const float* rope_rows(const int* pos4, int max_T, int T, int n_rot, float base, cudaStream_t st) {
    constexpr int AHEAD = 256;
    Scratch& S = scratch();
    if (!S.rope_tab) return nullptr;  // (made with the first recurrent layer)
    for (int t = 0; t < T; ++t) {
        const int p = pos4[3 * max_T + t];
        if (pos4[t] != p || pos4[max_T + t] != p || pos4[2 * max_T + t] != p) return nullptr;
    }
    for (int t = 0; t < T; ++t) {
        const int p = pos4[3 * max_T + t];
        if (S.rope_have[p % ROPE_ROWS] == p) continue;
        k_rope_rows<<<AHEAD, HD / 2, 0, st>>>(S.rope_tab, p, n_rot, base);
        CK(cudaGetLastError());
        for (int i = p; i < p + AHEAD; ++i) S.rope_have[i % ROPE_ROWS] = i;
        t = -1;  // (the new rows may have taken the place of another token's)
    }
    return S.rope_tab;
}
static void att_words(cudaStream_t st) {
    Scratch& S = scratch();
    if (S.atp_words) return;
    const size_t n = (size_t)8 * idxk::ID * 8 + 8;
    S.atp_words = (unsigned long long*)gpu_alloc(n, "index keys' words");
    CK(cudaMemsetAsync(S.atp_words, 0, n, st));
}
bool att_pre(const float* qf, const float* kin, const float* vin, const float* q_norm, const float* k_norm, float* q_out, KVView kv, const int* dpos, int T, int n_head, int n_kv, float eps,
             float rope_base, int n_rot, int max_T, const int* sect, const DW& Wi, const float* x, float* ring, uint8_t* pk, size_t kst, const float* w, const int* dpos_all, int max_ctx, cudaStream_t st) {
    static const int on = env_int("NEO_ATT_PRE", 8);  // windows up to this many tokens (0: five kernels, as in 1.2)
    Scratch& S = scratch();
    if (T > std::min(on, 8) || (S.exact && !fast_exact()) || !q_out || Wi.type != T_BF16 || Wi.K != 2048 || Wi.M != idxk::ID) return false;
    att_words(st);
    ++S.atp_tag;
#define AP(n, B) k_att_pre<n, B><<<(n > 4 ? 18 : 17) + n * (n_head + 2 * n_kv), HD, 0, st>>>(qf, kin, vin, q_norm, k_norm, q_out, kv, dpos, n_head, n_kv, eps, rope_base, n_rot, max_T, sect[0], sect[1], sect[2], sect[3], \
                                                                             (const uint16_t*)Wi.d, x, ring, pk, kst, w, dpos_all, max_ctx, S.atp_words, S.atp_tag, (unsigned*)(S.atp_words + 8 * idxk::ID))
#define AQ(n) case n: if (pk_bits() == 32) AP(n, 32); else if (pk_bits() == 16) AP(n, 16); else AP(n, 8); break;
    switch (T) { AQ(1) AQ(2) AQ(3) AQ(4) AQ(5) AQ(6) AQ(7) AQ(8) }
#undef AQ
#undef AP
    CK(cudaGetLastError());
    return true;
}
bool att_out(const float* part, const float* qf, int T, int n_head, int nch, const DW& W, float* y, unsigned long long* mail, unsigned tag, unsigned* err, cudaStream_t st, bool tile, const AttPre* pre);
static int g_attn_c = -1;
void qsa_set_c(int on) { g_attn_c = on; }

// part must hold T*n_head*nch*(HD+2) floats (64 MB plus one token's 64 chunks). pos0 (host) only sizes the grid;
// nch_force > 0 fixes the chunk count (CUDA graphs: the kernel derives the chunk length from the device position).
static int att_one_on() {
    static const int on = env_int("NEO_ATT_ONE", 8);  // windows up to this many tokens; from 4 on in launches of 2 and 3 tokens
    return on;
}
static bool attw_on() {
    static const int on = env_int("NEO_ATTN_W", 1);
    return on != 0;
}
void qsa_attend(const float* q, KVView kv, float* out, float* part, int pos0, const int* dpos, int T, int n_head,
                int n_kv, float scale, cudaStream_t st, const int* cells, const int* ncell, int lmax, int nch_force, int t1, int t2, int last, AttGate* ag) {
    const bool S = kv.ring > 0;
    if (S && !kv.int8) throw std::runtime_error("K/V streaming: int8 cache only");
    if (t2 <= 0) t2 = T;
    int nch;
    if (nch_force > 0) {
        nch = nch_force;
    } else {
        const int L = pos0 + T;
        nch = std::max((L + 255) / 256, std::min(32, (L + AT - 1) / AT));
        const int max_nch = std::max(1, (int)(64 * 1024 * 1024 / ((size_t)T * n_head * (HD + 2) * 4)));
        nch = std::max(1, std::min(nch, std::min(64, max_nch)));
    }
    // NEO_ATTN_CELLS=n: decode windows split a token's selected cells in chunks of n, so that every chunk has work; 0
    // splits the position range, which leaves most chunks empty in a long context (the earlier behaviour). The fp32 sums
    // group the cells differently. 80: the fastest of 48 - 160
    static const int cells_on = env_int("NEO_ATTN_CELLS", 80);
    int cell_chunk = 0;
    if (cells_on > 0 && cells && T <= 16 && nch_force <= 0) {
        cell_chunk = cells_on;
        nch = (lmax + cell_chunk - 1) / cell_chunk;
        if (nch > 64) nch = 64, cell_chunk = (lmax + 63) / 64;
    }
    // two cards, a short window, every cell read: k_att_tile, a slice of the cells an SM
    static const int tile_on = env_int("NEO_ATT_TILE", 3);
    // 4 tokens: where a conversation alone has them in two launches with their queries (att_one_fits), also when others in its step do not and the queries come from att_pre: the same sums
    const bool tile = !cells && (T <= tile_on || (T <= std::min(att_one_on(), 8) && tile_on >= 3 && pos0 + T >= 56 * T) || (ag && ag->pre)) && n_kv == 1 && n_head == 8 && kv.int8 && nch_force <= 0 && scratch().hct_nsm == 56 && (!scratch().exact || fast_exact()) && t1 == 0 && pos0 + T >= 56;
    AttPre* const pre = ag ? ag->pre : nullptr;
    if (pre && !tile) throw std::runtime_error("attention: its queries were not made");
    if (tile) nch = 56;
    const int G = n_head / n_kv;
    if (G != 8) throw std::runtime_error("attention: 8 query heads per KV head expected");
    static const int tq_on = env_int("NEO_ATTN_TQ", 1);
    static const int s_on = env_int("NEO_ATTN_S", 1);
    if ((s_on || S) && cells && T > 16 && kv.int8) {
        // part and out are indexed by the token's place in the chunk
        // NEO_ATTN_PF: the next K/V tile requested before the current one is used (the same arithmetic: bit-identical)
        static const int pf = env_int("NEO_ATTN_PF", 1);
        const dim3 g(n_kv, nch, t2 - t1);
        static const int env_c = env_int("NEO_ATTN_C", 1);
        if ((n_kv == 2 || n_kv == 1) && (g_attn_c < 0 ? env_c : g_attn_c)) qsa_attend_c(q, kv, part, dpos, T, n_head, n_kv, nch, scale, cells, ncell, lmax, t1, t2, st);
        else if (S && pf) k_qsa_attend_s<true, true><<<g, 256, 0, st>>>(q, kv, part, dpos, T, n_head, n_kv, scale, cells, ncell, lmax, t1);
        else if (S) k_qsa_attend_s<true, false><<<g, 256, 0, st>>>(q, kv, part, dpos, T, n_head, n_kv, scale, cells, ncell, lmax, t1);
        else if (pf) k_qsa_attend_s<false, true><<<g, 256, 0, st>>>(q, kv, part, dpos, T, n_head, n_kv, scale, cells, ncell, lmax, t1);
        else k_qsa_attend_s<false, false><<<g, 256, 0, st>>>(q, kv, part, dpos, T, n_head, n_kv, scale, cells, ncell, lmax, t1);
        if (last < 0 ? t2 < T : !last) return;  // the last group combines the whole chunk
    }
    else if (tq_on && !cells && T > 16)  // positions below 2,051: in the ring, unwrapped
        k_qsa_attend_tq<<<dim3(n_kv, nch, (T + TQ - 1) / TQ), 256, 0, st>>>(q, kv, part, dpos, T, n_head, n_kv, scale,
                                                                            cells, ncell, lmax);
    else if (tile) {
#define TLP(n, s, p, l) k_att_tile<n, s, p, l><<<nch, TL_W * 32, 0, st>>>(q + at * HD, kv, part + at * nch * TL_ROW, dpos + a, scale, pre ? from(a) : AttPre{})
#define TL(n) case n: if (pre && pre->list && pre->made) { if (S) TLP(n, true, false, true); else TLP(n, false, false, true); } else if (pre && pre->list) { if (S) TLP(n, true, true, true); else TLP(n, false, true, true); } else if (pre) { if (S) TLP(n, true, true, false); else TLP(n, false, true, false); } else if (S) TLP(n, true, false, false); else TLP(n, false, false, false); break;
        auto from = [&](int a) {
            AttPre o = *pre;
            o.qf += (size_t)a * n_head * 2 * HD, o.kin += (size_t)a * HD, o.vin += (size_t)a * HD, o.dpos += a, o.tok0 = a;
            if (o.split && a >= o.split) o.list = o.list2, o.tok0 = a - o.split;
            return o;
        };
        for (int a = 0; a < T;) {  // up to 3 tokens a launch
            const int left = (pre && pre->split && a < pre->split ? pre->split : T) - a, n = left == 4 ? 2 : std::min(left, TL_T);  // a launch reads one list
            const size_t at = (size_t)a * n_head;
            switch (n) { TL(1) TL(2) TL(3) }
            a += n;
        }
#undef TLP
#undef TL
    } else if (kv.int8 && T <= 16 && attw_on())
        (S ? k_qsa_attend_w<true> : k_qsa_attend_w<false>)<<<dim3(n_kv, nch, T), 256, 0, st>>>(q, kv, part, dpos, n_head, n_kv, scale, cells, ncell, lmax, cell_chunk);
    else if (S)
        k_qsa_attend<true><<<dim3(n_kv, nch, T), 256, 0, st>>>(q, kv, part, dpos, n_head, n_kv, scale, cells, ncell, lmax, cell_chunk);
    else
        k_qsa_attend<false><<<dim3(n_kv, nch, T), 256, 0, st>>>(q, kv, part, dpos, n_head, n_kv, scale, cells, ncell, lmax, cell_chunk);
    size_t at;
    if (ag && nch == 1 && kv.int8 && ag->W->K == n_head * HD && keep_rows(out, T, *ag->W, at, st)) {
        Scratch& Z = scratch();
        k_att_out_prep<<<(unsigned)((T * n_head + 7) / 8), 256, 0, st>>>(part, ag->qf, T, n_head, Z.xh + at, Z.xsinv + at / 256, Z.xs16 + at / 16);
        ag->done = true;
        CK(cudaGetLastError());
        return;
    }
    if (ag && ag->mail && kv.int8 && att_out(part, ag->qf, T, n_head, nch, *ag->W, ag->y, ag->mail, ag->tag, ag->err, st, tile, pre)) {
        ag->sent = true;
        return;
    }
    if (pre) throw std::runtime_error("attention: no place for the index keys");
    k_qsa_combine<<<dim3(T, n_head), HD, 0, st>>>(part, out, n_head, nch, kv.int8 ? 1 : 0, tile ? TL_ROW : HD + 2, tile ? TL_AT : 2);
    static const int chk = env_int("NEO_ATTN_CHECK", 0);  // test: k_qsa_attend_s against k_qsa_attend
    if (chk && s_on && !S && cells && T > 16 && kv.int8) {
        static float* o2 = nullptr;
        static size_t o2n = 0;
        const size_t n = (size_t)T * n_head * HD;
        if (n > o2n) {
            if (o2) cudaFree(o2);
            CK(cudaMalloc(&o2, n * 4));
            o2n = n;
        }
        k_qsa_attend<false><<<dim3(n_kv, nch, T), 256, 0, st>>>(q, kv, part, dpos, n_head, n_kv, scale, cells, ncell, lmax, cell_chunk);
        k_qsa_combine<<<dim3(T, n_head), HD, 0, st>>>(part, o2, n_head, nch, kv.int8 ? 1 : 0, HD + 2, 2);
        std::vector<float> a(n), b(n);
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(a.data(), out, n * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b.data(), o2, n * 4, cudaMemcpyDeviceToHost));
        double s2 = 0, d2 = 0, mx = 0;
        for (size_t i = 0; i < n; ++i) {
            s2 += (double)b[i] * b[i];
            const double d = (double)a[i] - b[i];
            d2 += d * d;
            mx = std::max(mx, std::fabs(d));
        }
        fprintf(stderr, "attn check T=%d: rel rms %.3e max %.3e (rms %.3e)\n", T, std::sqrt(d2 / (s2 + 1e-30)), mx, std::sqrt(s2 / n));
    }
}

void gate_sigmoid_mul(float* o, const float* qf, int T, int n_head, int head_dim, cudaStream_t st) {
    k_gate_sigmoid_mul<<<dim3(n_head * head_dim / 256, T), 256, 0, st>>>(o, qf, n_head);
}

void router_topk(const float* logits, int* ids, float* w, int T, int n_expert, int n_used, cudaStream_t st) {
    if (n_expert != 256 || n_used > 8) throw std::runtime_error("router_topk: expects 256 experts, top <= 8");
    k_router_topk<<<T, 256, 0, st>>>(logits, ids, w, n_expert, n_used);
}

bool moe_halves(const DW& g, const DW& d) {
    static const int kq = env_int("NEO_KQ", 1);
    auto k = [](uint32_t t) { return t == T_Q4_K || t == T_Q5_K || t == T_Q6_K; };
    return kq && k(g.type) && k(d.type) && g.M == 256 && d.K == 256;
}
bool moe_window_ok(const DW& g, const DW& u, const DW& d, int T, int n_used) {
    static const int on = env_int("NEO_KQ_WIN", 5);  // windows from this many tokens on (0: never)
    static const int hw = env_int("NEO_HK_WIN", 1);
    auto kq = [](uint32_t t) { return t == T_Q4_K || t == T_Q5_K || t == T_Q6_K; };
    auto hk = [](uint32_t t) { return hw && hk_on() && (t == T_I3L8 || t == T_2XXL || t == T_2XSL || t == T_2SL || t == T_3XXL); };
    auto sb = [](uint32_t t) { return t == T_Q4_K ? 144 : t == T_Q5_K ? 176 : 210; };
    const bool gu = kq(g.type) ? (int)g.row_bytes == 8 * sb(g.type) && u.row_bytes == g.row_bytes : hk(g.type);
    const bool dn = kq(d.type) ? (int)d.row_bytes == (sb(d.type) + 15) / 16 * 16 : hw && d.type >= 200;
    return on && T >= (scratch().exact ? 2 : on) && T <= 16 && n_used == 8 && gu && dn && u.type == g.type && g.K == 2048 && g.M == KQ_M && d.K == KQ_M && d.M == 2048;
}
void moe_window(const DW& g, const DW& u, const DW& d, const float* x, const int* ids, float* h, float* yp, int T, int* order, GTile* tiles,
                int* ntiles, cudaStream_t st) {
    const int nb = scratch().hct_nsm ? scratch().hct_nsm : 56;
    k_kw_tiles<<<1, 128, 0, st>>>(ids, T * 8, order, tiles, ntiles);
#define KW(t, K_, W_, ...) case t: K_<t><<<nb, W_ * 32, 0, st>>>(__VA_ARGS__); break;
#define HW(t) KW(t, k_hw_gu, KW_GW, g.d, u.d, x, order, tiles, ntiles, h)
#define HD(t) case t + T_HALF: k_hw_dn<t><<<nb, KW_NW * 32, 0, st>>>(d.d, h, order, tiles, ntiles, yp); break;
    switch (g.type) { HW(T_I3L8) HW(T_2XXL) HW(T_2XSL) HW(T_2SL) HW(T_3XXL) KW(T_Q4_K, k_kw_gu, KW_GW, g.d, u.d, x, order, tiles, ntiles, h) KW(T_Q5_K, k_kw_gu, KW_GW, g.d, u.d, x, order, tiles, ntiles, h) KW(T_Q6_K, k_kw_gu, KW_GW, g.d, u.d, x, order, tiles, ntiles, h) }
    switch (d.type) { HD(T_I3L8) HD(T_2XXL) HD(T_2XSL) HD(T_2SL) HD(T_3XXL) KW(T_Q4_K, k_kw_dn, KW_NW, d.d, h, order, tiles, ntiles, yp) KW(T_Q5_K, k_kw_dn, KW_NW, d.d, h, order, tiles, ntiles, yp) KW(T_Q6_K, k_kw_dn, KW_NW, d.d, h, order, tiles, ntiles, yp) }
#undef HW
#undef HD
#undef KW
    CK(cudaGetLastError());
}
static bool gw_t(uint32_t t) { return t == T_I3L8 || t == T_2XXL || t == T_2XSL || t == T_2SL || t == T_3XXL; }
size_t moe_share_bytes() { return sizeof(GwList); }
static int gw_blocks() { return scratch().hct_nsm ? scratch().hct_nsm : 56; }
int moe_share(const DW& g, const DW& u, const DW& d, int T, int n_used) {
    static const int on = env_int("NEO_GW", 1), dn = env_int("NEO_GW_DOWN", 1), t0 = env_int("NEO_GW_MIN", 0);
    if (!on || T < 2 || T > 16 || n_used != 8) return 0;
    int r = 0;
    // from how many tokens on it is faster (tests/gw_lab)
    const int tg = t0 ? t0 : g.type == T_2XXL || g.type == T_3XXL ? 9 : 7, td = t0 ? t0 : d.type == T_I3L8 ? 5 : 7;
    if (gw_t(g.type) && u.type == g.type && g.K == 2048 && g.M == 512 && T >= tg) r |= 1;
    if (dn && gw_t(d.type) && d.K == 512 && d.M == 2048) r |= T >= td ? 2 : 4;
    return r;
}
void moe_share_list(const float* x, const int* ids, int T, void* list, cudaStream_t st) {
    k_gw_tiles<<<1 + T, 128, 0, st>>>(ids, T * 8, x, (GwList*)list);
}
static int gw_parts(int T) {
    static const int e = env_int("NEO_GW_GP", 0);
    return e ? e : T >= 8 ? 4 : 8;
}
void moe_share_gate_up(const DW& g, const DW& u, const float* x, float* h, void* list, int T, cudaStream_t st) {
#define GW(t) case t: k_gw_gu<t><<<gw_blocks(), GW_NW * 32, 0, st>>>(g.d, u.d, x, (GwList*)list, h, gw_parts(T)); break;
    switch (g.type) { GW(T_I3L8) GW(T_2XXL) GW(T_2XSL) GW(T_2SL) GW(T_3XXL) }
#undef GW
    CK(cudaGetLastError());
}
void moe_share_down(const DW& d, const float* h, const float* w, float* yp, float* y, void* list, int T, bool after_gate, cudaStream_t st) {
    static const int parts = env_int("NEO_GW_DP", 8);
    const int from = after_gate ? gw_parts(T) << 16 | gw_blocks() : -1;
#define GW(t) case t: k_gw_dn<t><<<gw_blocks() * 2, GW_DW * 32, 0, st>>>(d.d, h, (GwList*)list, from, yp, parts); break;
    switch (d.type) { GW(T_I3L8) GW(T_2XXL) GW(T_2XSL) GW(T_2SL) GW(T_3XXL) }
#undef GW
    k_gw_combine<<<dim3(2, T), 256, 0, st>>>(yp, w, y);
    CK(cudaGetLastError());
}
void moe_gate_up(const DW& g, const DW& u, const float* x, const int* ids, float* h, int T, int n_used,
                 cudaStream_t st) {
    if (g.M == HK_M && n_used == 8 && hk_gate_up(g, u, x, ids, h, T, st)) return;
    if (g.type == T_I3L8 && g.K == 2048) {  // round 4 default: gate/up packed with 8-slice chunks
        if (u.type != T_I3L8 || n_used != 8) throw std::runtime_error("moe: I3L8 gate/up");
        const int per = xe_per(8 * (int)g.M, xe_bpt(T, false, true));
        k_xe_gu<8><<<dim3(xe_bpt(T, false, true), T), XE_NW * 32, 0, st>>>(g.d, u.d, g.row_bytes, (int)g.M, x, ids, h, per);
        CK(cudaGetLastError());
        return;
    }
    switch (g.type) {
        case T_2XXL: return launch_xf_gu<T_2XXL>(g, u, x, ids, h, T, n_used, st);
        case T_2XSL: return launch_xf_gu<T_2XSL>(g, u, x, ids, h, T, n_used, st);
        case T_2SL: return launch_xf_gu<T_2SL>(g, u, x, ids, h, T, n_used, st);
        case T_3XXL: return launch_xf_gu<T_3XXL>(g, u, x, ids, h, T, n_used, st);
        default: break;
    }
    if (g.type == T_I3L) {
        if (u.type != T_I3L || g.K != 2048 || n_used != 8 || g.M % I3_R) throw std::runtime_error("moe: I3L gate/up");
        static const int xe = env_int("NEO_XE", 1);
        if (xe) {
            const int per = xe_per(8 * (int)g.M, xe_bpt(T, false, true));
            k_xe_gu<32><<<dim3(xe_bpt(T, false, true), T), XE_NW * 32, 0, st>>>(g.d, u.d, g.row_bytes, (int)g.M, x, ids, h, per);
            CK(cudaGetLastError());
            return;
        }
        static const int blocks = env_int("NEO_I3L_BLOCKS", 224);
        const int nunits = T * 8 * (int)g.M / I3_R;
        k_gu_i3l<<<std::min(blocks, (nunits + 3) / 4), 128, 0, st>>>(g.d, u.d, g.row_bytes, (int)g.M, x, ids, h,
                                                                     T * 8);
        CK(cudaGetLastError());
        return;
    }
    NEO_QTYPE_SWITCH(g.type, launch_gate_up_u, g, u, x, ids, h, T, n_used, st);
}
void moe_down(const DW& d, const float* h, const int* ids, const float* w, float* y, int T, int n_used,
              cudaStream_t st, bool slots) {
    if (d.type >= 200 && hk_down(d, h, ids, w, y, T, st)) return;
    switch (d.type) {
        case T_2XXL: return launch_xf_dn<T_2XXL>(d, h, ids, w, y, T, n_used, st, slots);
        case T_2XSL: return launch_xf_dn<T_2XSL>(d, h, ids, w, y, T, n_used, st, slots);
        case T_2SL: return launch_xf_dn<T_2SL>(d, h, ids, w, y, T, n_used, st, slots);
        case T_3XXL: return launch_xf_dn<T_3XXL>(d, h, ids, w, y, T, n_used, st, slots);
        default: break;
    }
    if (d.type == T_I3L8 && d.K == 512) {
        if (d.K != 512 || n_used != 8 || d.M % 4) throw std::runtime_error("moe: I3L8 down");
        static const int xe = env_int("NEO_XE", 1);
        if (xe) {
            const int per = xe_per((int)d.M, xe_bpt(T, true, true));
            (slots ? k_xe_dn<true> : k_xe_dn<false>)<<<dim3(xe_bpt(T, true, true), T), XE_NW * 32, 0, st>>>(d.d, d.row_bytes, (int)d.M, h, ids, w, y, per);
            CK(cudaGetLastError());
            return;
        }
        static const int blocks = env_int("NEO_I3L_BLOCKS", 224);
        const int nunits = T * (int)d.M / 4;
        k_dn_i3l<<<std::min(blocks, (nunits + 3) / 4), 128, 0, st>>>(d.d, d.row_bytes, (int)d.M, h, ids, w, y, nunits);
        CK(cudaGetLastError());
        return;
    }
    NEO_QTYPE_SWITCH(d.type, launch_down, d, h, ids, w, y, T, n_used, st);
}

// IQ3_S expert matrix (nrows rows of K) -> I3L in place, in slabs through a scratch copy; every value of every row
// is compared with the original bit for bit (throws on any difference). Returns T_I3L or T_I3L8.
uint32_t i3l_repack(uint8_t* d, int64_t K, int64_t nrows, cudaStream_t st) {
    if (!(K % 2048 == 0 || K == 512)) throw std::runtime_error("i3l_repack: K");
    // 8-slice chunks for every K by default (NEO_I3L_L32=1: 32-slice chunks for K = 2048): the half2 prompt GEMM
    // reads rows by k-slice, and 32-slice chunks spread a slice over 6 sectors 128 bytes apart (gate/up GEMM 2.2x
    // slower); 8-slice chunks keep the decode loads coalesced (4 full sectors per warp load)
    static const int l32 = env_int("NEO_I3L_L32", 0);
    const int l8 = (K == 512 || !l32) ? 1 : 0;
    const uint32_t lt = l8 ? T_I3L8 : T_I3L;
    const size_t rb = (size_t)K / 256 * 110;
    const int64_t slab = std::max<int64_t>(1, (int64_t)LOAD_SLAB / (int64_t)rb);
    uint8_t* tmp;
    unsigned* bad;
    tmp = (uint8_t*)gpu_tmp((size_t)std::min(slab, nrows) * rb);
    bad = (unsigned*)gpu_tmp(4);
    CK(cudaMemsetAsync(bad, 0, 4, st));
    for (int64_t r0 = 0; r0 < nrows; r0 += slab) {
        const int64_t n = std::min(slab, nrows - r0);
        uint8_t* p = d + (size_t)r0 * rb;
        CK(cudaMemcpyAsync(tmp, p, (size_t)n * rb, cudaMemcpyDeviceToDevice, st));
        const long ns = (long)n * (K / 64), n8 = (long)n * (K / 8);
        k_pack_i3l<<<(unsigned)((ns + 255) / 256), 256, 0, st>>>(tmp, p, (int)K, (long)n, l8);
        if (lt == T_I3L) k_check_i3l<T_I3L><<<(unsigned)((n8 + 255) / 256), 256, 0, st>>>(tmp, p, (int)K, (long)n, bad);
        else k_check_i3l<T_I3L8><<<(unsigned)((n8 + 255) / 256), 256, 0, st>>>(tmp, p, (int)K, (long)n, bad);
        CK(cudaGetLastError());
    }
    unsigned hb = 0;
    CK(cudaMemcpyAsync(&hb, bad, 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    gpu_tmp_free(tmp);
    gpu_tmp_free(bad);
    if (hb) throw std::runtime_error(fmt("i3l_repack: %u values differ after re-arrangement", hb));
    return lt;
}
// IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS expert matrix -> D2L in place, as i3l_repack; returns the new type
uint32_t d2l_repack(uint32_t type, uint8_t* d, int64_t K, int64_t nrows, cudaStream_t st) {
    const uint32_t lt = d2l_of(type);
    if (!lt || K % 512) throw std::runtime_error("d2l_repack: type / K");
    const size_t rb = row_bytes(type, K);
    const int64_t slab = std::max<int64_t>(1, (int64_t)LOAD_SLAB / (int64_t)rb);
    uint8_t* tmp;
    unsigned* bad;
    tmp = (uint8_t*)gpu_tmp((size_t)std::min(slab, nrows) * rb);
    bad = (unsigned*)gpu_tmp(4);
    CK(cudaMemsetAsync(bad, 0, 4, st));
    for (int64_t r0 = 0; r0 < nrows; r0 += slab) {
        const int64_t n = std::min(slab, nrows - r0);
        uint8_t* p = d + (size_t)r0 * rb;
        CK(cudaMemcpyAsync(tmp, p, (size_t)n * rb, cudaMemcpyDeviceToDevice, st));
        const unsigned bp = (unsigned)(((long)n * (K / 64) + 255) / 256), bc = (unsigned)(((long)n * (K / 8) + 255) / 256);
#define D2_CASE(T) case T: k_pack_d2l<T><<<bp, 256, 0, st>>>(tmp, p, (int)K, (long)n); \
                           k_check_d2l<T><<<bc, 256, 0, st>>>(tmp, p, (int)K, (long)n, bad); break
        switch (lt) { D2_CASE(T_2XXL); D2_CASE(T_2XSL); D2_CASE(T_2SL); D2_CASE(T_3XXL); }
#undef D2_CASE
        CK(cudaGetLastError());
    }
    unsigned hb = 0;
    CK(cudaMemcpyAsync(&hb, bad, 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    gpu_tmp_free(tmp);
    gpu_tmp_free(bad);
    if (hb) throw std::runtime_error(fmt("d2l_repack: %u values differ after re-arrangement", hb));
    return lt;
}
// the "down" halves of two cards, rows of 256 values: IQ2 / IQ3 -> half.cuh in place; returns the new type (0: not one of these)
uint32_t half_repack(uint32_t type, uint8_t* d, size_t rb, int64_t nrows, cudaStream_t st) {
    const uint32_t b = type == T_IQ3_S ? (uint32_t)T_I3L8 : d2l_of(type);
    const size_t want = b == T_2XXL || b == T_2XSL ? 80 : b == T_2SL ? 96 : 112;
    if (!b || rb != want || !hk_on()) return 0;
    const int64_t slab = std::max<int64_t>(1, (int64_t)LOAD_SLAB / (int64_t)rb);
    uint8_t* tmp = (uint8_t*)gpu_tmp((size_t)std::min(slab, nrows) * rb);
    unsigned* bad = (unsigned*)gpu_tmp(4);
    CK(cudaMemsetAsync(bad, 0, 4, st));
    for (int64_t r0 = 0; r0 < nrows; r0 += slab) {
        const int64_t n = std::min(slab, nrows - r0);
        uint8_t* p = d + (size_t)r0 * rb;
        CK(cudaMemcpyAsync(tmp, p, (size_t)n * rb, cudaMemcpyDeviceToDevice, st));
        const unsigned bp = (unsigned)((n * 4 + 255) / 256), bc = (unsigned)((n * 32 + 255) / 256);
#define H_CASE(T) case T: k_pack_half<T><<<bp, 256, 0, st>>>(tmp, p, (long)n); k_check_half<T><<<bc, 256, 0, st>>>(tmp, p, (long)n, bad); break
        switch (b) { H_CASE(T_I3L8); H_CASE(T_2XXL); H_CASE(T_2XSL); H_CASE(T_2SL); H_CASE(T_3XXL); }
#undef H_CASE
        CK(cudaGetLastError());
    }
    unsigned hb = 0;
    CK(cudaMemcpyAsync(&hb, bad, 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    gpu_tmp_free(tmp);
    gpu_tmp_free(bad);
    if (hb) throw std::runtime_error(fmt("half_repack: %u values differ after re-arrangement", hb));
    return b + T_HALF;
}
void silu_mul(const float* g, const float* u, float* h, int n, cudaStream_t st) {
    xn_changed(h);
    k_silu_mul<<<(n + 255) / 256, 256, 0, st>>>(g, u, h, n);
}
bool silu_mul_prep(const float* g, const float* u, float* h, int rows, int K, const DW& down, cudaStream_t st) {
    static const int on = env_int("NEO_SILU_PREP", 1) && env_int("NEO_XH_REUSE", 1);  // 0: k_silu_mul, then k_xprep
    if (!on || K % 256 || down.K != K || !gemm_h2_takes(down, rows)) {
        silu_mul(g, u, h, rows * K, st);
        return false;
    }
    Scratch& S = scratch();
    if (S.mx.src && (size_t)rows * K > S.mx.off) S.mx.src = nullptr;
    const long n = (long)rows * (K / 256);
    stale(h, (size_t)rows * K * 4, st);
    k_silu_prep<<<(unsigned)((n + 7) / 8), 256, 0, st>>>(g, u, n, S.xh, S.xsinv, S.xs16);
    S.xh_src = h, S.xh_K = K, S.xh_rows = rows, S.xh_sums = S.xh_fresh = true;
    CK(cudaGetLastError());
    return true;
}
void ffn_combine(float* moe, const float* sh, const float* sg, int T, int n_embd, cudaStream_t st) {
    k_ffn_combine<<<dim3((n_embd + 255) / 256, T), 256, 0, st>>>(moe, sh, sg, n_embd);
}

// the conv inputs' state of all recurrent layers after the first n tokens of a window: x[layer][stride tokens][C]
__global__ void k_gdn_conv_commit(float* __restrict__ st, const float* __restrict__ x, int stride, int n, int C) {
    const int i = blockIdx.x * 256 + threadIdx.x, c = i % C;
    const size_t l = i / C;
    float v[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) v[j] = n + j < 3 ? st[(l * 3 + n + j) * C + c] : x[(l * stride + n + j - 3) * C + c];
#pragma unroll
    for (int j = 0; j < 3; ++j) st[(l * 3 + j) * C + c] = v[j];
}
void gdn_conv_commit(float* state, const float* x, int layers, int stride, int n, int C, cudaStream_t st) {
    k_gdn_conv_commit<<<layers * C / 256, 256, 0, st>>>(state, x, stride, n, C);
    CK(cudaGetLastError());
}

void ple_apply(float* res, const float* key, const float* value, const float* nk, const float* nq, const float* nc,
               const float* conv_w, float* hist, float* scratch, int T, int n_embd, int hc, int kern, int dil,
               float eps, cudaStream_t st, bool commit, const std::function<void()>& before_conv) {
    if (kern != 4 || dil != 3) throw std::runtime_error("ple: kernel 4, dilation 3 expected");
    float* A = scratch;
    float* B = scratch + (size_t)T * hc * n_embd;
    if (n_embd > 2048 || n_embd % 4) throw std::runtime_error("per-layer embedding: rows of up to 2,048 values expected");
    k_ple_gate<<<T * hc, 512, 0, st>>>(res, key, value, nk, nq, nc, A, B, n_embd, hc, eps);
    const int C = hc * n_embd;
    if (before_conv) before_conv();
    static const int c8 = env_int("NEO_PLE_CONV8", 1);  // 0: one token at a time. Same results
    if (c8 && T >= 17) k_ple_conv8<<<(C + 63) / 64, 64, 0, st>>>(res, A, B, conv_w, hist, T, C, commit);
    else k_ple_conv<4, 3><<<(C + 255) / 256, 256, 0, st>>>(res, A, B, conv_w, hist, T, C, commit);
}

// advance the PLE conv history by the first n saved conv inputs B (deferred commit)
void ple_commit(const float* B, const float* conv_w, float* hist, int n, int C, cudaStream_t st) {
    k_ple_conv<4, 3><<<(C + 255) / 256, 256, 0, st>>>(nullptr, nullptr, B, conv_w, hist, n, C, 1);
}

void bf16_rows_to_f32(const uint16_t* src, float* dst, int n, cudaStream_t st) {
    k_bf16_f32<<<(n + 255) / 256, 256, 0, st>>>(src, dst, n);
}
// IQ4_NL: 32 values in 18 bytes, an fp16 scale and 4-bit indices into 16 levels (values 0-15: the low nibbles, 16-31: the high ones)
__global__ void k_iq4nl_f32(const uint8_t* __restrict__ src, float* __restrict__ dst, int n) {
    static const __constant__ int8_t lev[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint8_t* b = src + (size_t)(i / 32) * 18;
    const int k = i % 32;
    const unsigned q = b[2 + k % 16];
    dst[i] = __half2float(*(const half*)b) * (float)lev[k >= 16 ? q >> 4 : q & 15];
}
void iq4nl_rows_to_f32(const uint8_t* src, float* dst, int n, cudaStream_t st) {
    k_iq4nl_f32<<<(n + 255) / 256, 256, 0, st>>>(src, dst, n);
}
void q8_rows_to_f32(const uint8_t* src, float* dst, int n, cudaStream_t st) {
    k_q8_f32<<<(n + 255) / 256, 256, 0, st>>>(src, dst, n);
}

}  // namespace neo

namespace neo {
namespace {
// MTP input (graph_mtp): per stream s, [rms(e) * enorm | rms(h over all streams) * hnorm, stream s]
__global__ void k_mtp_prep(const float* __restrict__ x0, const float* __restrict__ hin, const float* __restrict__ enorm,
                           const float* __restrict__ hnorm, float* __restrict__ eh, int n_embd, int hc, float eps) {
    const int t = blockIdx.x;
    const float* e = x0 + (size_t)t * n_embd;
    const float* h = hin + (size_t)t * hc * n_embd;
    float se = 0.f, sh = 0.f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) se += e[i] * e[i];
    for (int i = threadIdx.x; i < hc * n_embd; i += blockDim.x) sh += h[i] * h[i];
    se = block_sum(se);
    sh = block_sum(sh);
    const float re = rsqrtf(se / n_embd + eps), rh = rsqrtf(sh / (hc * n_embd) + eps);
    for (int s = 0; s < hc; ++s) {
        float* o = eh + ((size_t)t * hc + s) * 2 * n_embd;
        for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
            o[i] = (e[i] * re) * enorm[i];
            o[n_embd + i] = (h[s * n_embd + i] * rh) * hnorm[s * n_embd + i];
        }
    }
}
}  // namespace

namespace {
// k_mtp_prep for a few tokens: a block per token and stream, all of a thread's loads at once (the loops above wait for each in turn).
// The same sums in the same order
__global__ void __launch_bounds__(256) k_mtp_prep4(const float* __restrict__ x0, const float* __restrict__ hin, const float* __restrict__ enorm,
                                                   const float* __restrict__ hnorm, float* __restrict__ eh, float eps) {
    constexpr int E = 2048, HC = 4, NE = E / 256;
    const int t = blockIdx.y, s = blockIdx.x, i = threadIdx.x;
    const float *e = x0 + (size_t)t * E + i, *h = hin + (size_t)t * HC * E + i;
    float ev[NE], hv[HC * NE], we[NE], wh[NE];
#pragma unroll
    for (int k = 0; k < NE; ++k) ev[k] = __ldg(e + 256 * k), we[k] = __ldg(enorm + i + 256 * k), wh[k] = __ldg(hnorm + s * E + i + 256 * k);
#pragma unroll
    for (int k = 0; k < HC * NE; ++k) hv[k] = __ldg(h + 256 * k);
    float se = 0.f, sh = 0.f;
#pragma unroll
    for (int k = 0; k < NE; ++k) se += ev[k] * ev[k];
#pragma unroll
    for (int k = 0; k < HC * NE; ++k) sh += hv[k] * hv[k];
    se = block_sum(se);
    sh = block_sum(sh);
    const float re = rsqrtf(se / E + eps), rh = rsqrtf(sh / (HC * E) + eps);
    float* o = eh + ((size_t)t * HC + s) * 2 * E + i;
#pragma unroll
    for (int k = 0; k < NE; ++k) {
        const float a = h[s * E + 256 * k];
        o[256 * k] = (ev[k] * re) * we[k];
        o[E + 256 * k] = (a * rh) * wh[k];
    }
}
}  // namespace
void mtp_prep(const float* x0, const float* hin, const float* enorm, const float* hnorm, float* eh, int T, int n_embd,
              int hc, float eps, cudaStream_t st) {
    static const int p4 = env_int("NEO_MTP_PREP4", 1);
    if (p4 && T <= 16 && n_embd == 2048 && hc == 4) k_mtp_prep4<<<dim3(4, T), 256, 0, st>>>(x0, hin, enorm, hnorm, eh, eps);
    else k_mtp_prep<<<T, 256, 0, st>>>(x0, hin, enorm, hnorm, eh, n_embd, hc, eps);
}
}  // namespace neo

namespace neo {
void moe_gate_up_g(const DW& g, const DW& u, const float* x, const int* pairs, const int* toks, const GTile* tiles,
                   const int* ntiles, int max_tiles, float* eg, float* eu, cudaStream_t st) {
    NEO_QTYPE_SWITCH(g.type, launch_gate_up_g, g, u, x, pairs, toks, tiles, ntiles, max_tiles, eg, eu, st);
}
void moe_down_g(const DW& d, const float* h, const int* pairs, const GTile* tiles, const int* ntiles, int max_tiles,
                float* yp, cudaStream_t st) {
    NEO_QTYPE_SWITCH(d.type, launch_down_g, d, h, pairs, tiles, ntiles, max_tiles, yp, st);
}
}  // namespace neo

namespace neo {
// router logits + shared expert gate/up in one launch (decode/windows), the shared down projection later
static bool down256() {  // the halves of two cards
    static const int on = env_int("NEO_Q8L_DOWN256", 1);
    return on;
}
#include "sharedw.cuh"
// windows from this many tokens on with k_sw_* (0: never); the same bits
static bool sw_on(int T) {
    static const int on = env_int("NEO_SW", 2);
    return on && T >= std::max(on, 2) && T <= 16;
}
#define SW_CASES(F) F(2) F(3) F(4) F(5) F(6) F(7) F(8) F(9) F(10) F(11) F(12) F(13) F(14) F(15) F(16)
bool shared_router_fusable(const DW& g, const DW& u, const DW& d, const DW& router) {
    static const int on = env_int("NEO_ROUTER_FUSE", 1) && env_int("NEO_Q8L_MV", 1);
    return on && g.type == T_Q8L && u.type == T_Q8L && d.type == T_Q8L && g.K == 2048 && (d.K == 512 || (d.K == 256 && down256())) && d.M % 16 == 0 &&
           router.type == T_F32 && router.K == 2048 && router.E == 1;
}
namespace {
#include "route.cuh"
}
static bool route_fits(const DW& g, const DW& u, const DW& router) {
    static const int on = env_int("NEO_ROUTE", 4);  // windows up to this many tokens (0: two kernels, as in 1.2)
    const Scratch& S = scratch();
    return on && S.hct_nsm == RT_B && g.type == T_Q8L && u.type == T_Q8L && g.K == 2048 && g.M == RT_E && u.M == RT_E && g.row_bytes == 2176 && u.row_bytes == 2176 &&
           router.type == T_F32 && router.K == 2048 && router.M == RT_E && router.E == 1;
}
static void route_words(Scratch& S, cudaStream_t st) {
    if (!S.rt_words) {
        const size_t n = (size_t)8 * RT_E * 8 + 8;
        S.rt_words = (unsigned long long*)gpu_alloc(n, "router's words");
        CK(cudaMemsetAsync(S.rt_words, 0, n, st));
    }
    ++S.rt_tag;
}
// n values of fp32 as bf16; bad: how many of them are not
__global__ void k_to_bf16(const uint32_t* a, int na, const uint32_t* b, int n, uint16_t* o, int* bad) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t v = i < na ? a[i] : b[i - na];
    o[i] = v >> 16;
    if (v & 0xffffu) atomicAdd(bad, 1);
}
static const uint8_t* router_bf16(Scratch& S, const float* wsg, const DW& router, cudaStream_t st) {
    auto it = S.router16.find(router.d);
    if (it != S.router16.end()) return it->second;
    const int n = 257 * 2048, at = (int)S.router16.size();
    if (at >= S.router16_n) return nullptr;
    if (!S.router16_buf) S.router16_buf = (uint8_t*)gpu_alloc(S.router16_n * Scratch::ROUTER16 + 16, "routers in 16 bits");
    uint16_t* const d = (uint16_t*)(S.router16_buf + at * Scratch::ROUTER16);
    int* const bad = (int*)(S.router16_buf + S.router16_n * Scratch::ROUTER16);
    int h = 0;
    CK(cudaMemsetAsync(bad, 0, 4, st));
    k_to_bf16<<<(n + 255) / 256, 256, 0, st>>>((const uint32_t*)wsg, 2048, (const uint32_t*)router.d, n, d, bad);
    CK(cudaMemcpyAsync(&h, bad, 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    return S.router16[router.d] = h ? nullptr : (uint8_t*)d;
}
void route_with_mixer(const DW& g, const DW& u, const float* wsg, const DW& router, float* h, float* sg, int* ids, float* w, int T, cudaStream_t st) {
    static const int on = env_int("NEO_MIX_ROUTE", 8);  // windows up to this many tokens
    Scratch& S = scratch();
    S.rjoin = {};
    if (T > std::min(on, 8) || (S.exact && !fast_exact()) || !route_fits(g, u, router)) return;
    const uint8_t* const r16 = router_bf16(S, wsg, router, st);
    if (r16) S.rjoin = {r16, g.d, u.d, g.row_bytes, h, sg, w, ids, false};
}
// shared_gu_router and router_topk in one launch, two linked cards and short windows; false: not done
bool route(const DW& g, const DW& u, const float* wsg, const DW& router, const float* x, float* h, float* sg, int* ids, float* w, int T, cudaStream_t st) {
    static const int on = env_int("NEO_ROUTE", 4);
    if (T > std::min(on, 4) || scratch().exact || !route_fits(g, u, router)) return false;
    Scratch& S = scratch();
    route_words(S, st);
#define RT(n) case n: k_route<n><<<RT_B, RT_NW * 32, 0, st>>>((const float*)router.d, wsg, g.d, u.d, g.row_bytes, x, h, sg, ids, w, S.rt_words, S.rt_tag, (unsigned*)(S.rt_words + 8 * RT_E)); break;
    switch (T) { RT(1) RT(2) RT(3) RT(4) }
#undef RT
    CK(cudaGetLastError());
    return true;
}
void shared_gu_router(const DW& g, const DW& u, const float* wsg, const DW& router, const float* x, float* h, float* sg,
                      float* rlog, int T, cudaStream_t st) {
    const int NR = (int)router.M;
    if (sw_on(T) && g.K == 2048) {
        const unsigned grid = (unsigned)(sw_gu_blocks((int)g.M) + (1 + NR + SW_NW - 1) / SW_NW);
#define SW(n) case n: k_sw_gu<n><<<grid, SW_NW * 32, 0, st>>>(g.d, u.d, g.row_bytes, (int)g.M, wsg, x, h, sg, (const float*)router.d, rlog, NR); return;
        switch (T) { SW_CASES(SW) }
#undef SW
    }
    k_q8l_shared_gu<4><<<dim3((unsigned)((g.M + 1 + NR + 3) / 4), (unsigned)T), 128, 0, st>>>(
        g.d, u.d, g.row_bytes, (int)g.M, wsg, x, h, sg, (const float*)router.d, rlog, NR);
}
void shared_down_q8l(const DW& d, const float* h, const float* sg, float* moe, int T, cudaStream_t st) {
    if (d.K == 256) {
        Scratch& S = scratch();
        if (sw_on(T)) {
            const unsigned grid = (unsigned)((d.M + 2 * SW_NW - 1) / (2 * SW_NW));
#define SW(n) case n: k_sw_dn256<n><<<grid, SW_NW * 32, 0, st>>>(d.d, d.row_bytes, (int)d.M, h, sg, moe, S.mail, S.mail_tag); break;
            switch (T) { SW_CASES(SW) }
#undef SW
            S.mail = nullptr;
            return;
        }
        k_q8l_shared_down256<<<dim3((unsigned)(d.M / 16), (unsigned)T), 128, 0, st>>>(d.d, d.row_bytes, (int)d.M, h, sg, moe, S.mail, S.mail_tag);
        S.mail = nullptr;
        return;
    }
    if (sw_on(T) && d.K == 512) {
        const unsigned grid = (unsigned)((d.M + 2 * SW_NW - 1) / (2 * SW_NW));
#define SW(n) case n: k_sw_dn<n, 2><<<grid, SW_NW * 32, 0, st>>>(d.d, d.row_bytes, (int)d.M, h, sg, moe); return;
        switch (T) { SW_CASES(SW) }
#undef SW
    }
    k_q8l_shared_down<1, 4><<<dim3((unsigned)((d.M + 15) / 16), (unsigned)T), 128, 0, st>>>(d.d, d.row_bytes, (int)d.M,
                                                                                         h, sg, moe);
}

bool experts_one(const DW& g, const DW& u, const DW& d, const DW& sd, const float* x, const int* ids, const float* w, const float* hs, const float* sg, float* y, int T, int n_used, cudaStream_t st) {
    static const int on = env_int("NEO_EX_ONE", 8);  // windows up to this many tokens (0: three launches, as in 1.2)
    Scratch& S = scratch();
    if (T > std::min(on, XO_T) || n_used != 8 || (S.exact && !fast_exact()) || S.hct_nsm != XO_B || u.type != g.type || g.K != 2048 || g.M != KQ_M || d.K != 256 || d.M != 2048 || sd.type != T_Q8L || sd.K != 256 ||
        sd.M != 2048 || (g.type != T_Q4_K && g.type != T_Q5_K) || (d.type != T_Q5_K && d.type != T_Q6_K))
        return false;
    const size_t rg = g.type == T_Q4_K ? kq_rb_gu<T_Q4_K>() : kq_rb_gu<T_Q5_K>(), rd = d.type == T_Q5_K ? kq_rb_dn<T_Q5_K>() : kq_rb_dn<T_Q6_K>();
    if (g.row_bytes != rg || u.row_bytes != rg || d.row_bytes != rd) return false;
    constexpr size_t half = XO_WORDS / 2;
    if (!S.xo_hid) {
        S.xo_hid = (float*)gpu_alloc(XO_WORDS * 4 + 16, "experts' hidden values");
        CK(cudaMemsetAsync(S.xo_hid, 0xff, XO_WORDS * 4, st));
        CK(cudaMemsetAsync(S.xo_hid + XO_WORDS, 0, 16, st));
    }
    float *const h = S.xo_hid + S.xo_set * half, *const o = S.xo_hid + (1 - S.xo_set) * half;
    const int nold = S.xo_n[1 - S.xo_set] * 8 * KQ_M;  // what the launch before wrote is cleared
    S.xo_n[S.xo_set] = T, S.xo_n[1 - S.xo_set] = 0;
    S.xo_set ^= 1;
    static thread_local unsigned count = 0;
    const unsigned tag = S.mail ? S.mail_tag : ++count;
    unsigned* const err = (unsigned*)(S.xo_hid + XO_WORDS);
    const bool ex = S.exact && T >= 2;
#define XO(G, D, n) (ex ? k_ex_one<G, D, n, (n >= 2)> : k_ex_one<G, D, n, false>)<<<XO_B, XO_NW * 32, 0, st>>>(g.d, u.d, d.d, x, ids, w, sd.d, sd.row_bytes, hs, sg, h, o, nold, y, S.mail, tag, err)
#define XT(G, D) switch (T) { case 1: XO(G, D, 1); break; case 2: XO(G, D, 2); break; case 3: XO(G, D, 3); break; case 4: XO(G, D, 4); break; case 5: XO(G, D, 5); break; case 6: XO(G, D, 6); break; case 7: XO(G, D, 7); break; default: XO(G, D, 8); }
    if (g.type == T_Q4_K) { if (d.type == T_Q5_K) { XT(T_Q4_K, T_Q5_K) } else { XT(T_Q4_K, T_Q6_K) } }
    else { if (d.type == T_Q5_K) { XT(T_Q5_K, T_Q5_K) } else { XT(T_Q5_K, T_Q6_K) } }
#undef XT
#undef XO
    S.mail = nullptr;
    CK(cudaGetLastError());
#ifdef NEO_TIMING
    static const bool ts = getenv("NEO_XO_TS") != nullptr;
    if (ts) {
        static thread_local double a[6][2];
        static thread_local int n, nt;
        unsigned long long hb[56 * 8], z = ~0ull;
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpyFromSymbol(hb, xo_ts, sizeof(hb)));
        if (nt != T) nt = T, n = 0, memset(a, 0, sizeof(a));
        for (int b = 0; b < 56; ++b) z = std::min(z, hb[b * 8]);
        for (int k = 0; k < 6; ++k) {
            double lo = 1e30, hi = 0;
            for (int b = 0; b < 56; ++b) lo = std::min(lo, (hb[b * 8 + k] - z) * 1e-3), hi = std::max(hi, (hb[b * 8 + k] - z) * 1e-3);
            a[k][0] += lo, a[k][1] += hi;
        }
        if (++n == 120) {
            static const char* nm[6] = {"start", "list", "gate/up done", "hidden there", "down done", "sent"};
            fprintf(stderr, "experts_one, %d tokens, us (first - last block):", T);
            for (int k = 0; k < 6; ++k) fprintf(stderr, " %s %.1f-%.1f", nm[k], a[k][0] / n, a[k][1] / n);
            fprintf(stderr, "%c", 10);
            memset(a, 0, sizeof(a)), n = 0;
        }
    }
#endif
    return true;
}

void shared_ffn(const DW& g, const DW& u, const DW& d, const float* wsg, const float* x, float* h, float* sg,
                float* moe, int T, cudaStream_t st) {
    NEO_QTYPE_SWITCH(g.type, launch_shared, g, u, d, wsg, x, h, sg, moe, T, st);
}
}  // namespace neo

namespace neo {
void hc_up_mix(const DW& up, const float* part, int P, int nr, bool has_inject, const float* xn, float* mixed, float* inject,
               int T, int n_embd, cudaStream_t st) {
    NEO_TYPE_SWITCH(up.type, launch_hc_up_mix, up, part, P, nr, has_inject, xn, mixed, inject, T, n_embd, st);
}
}  // namespace neo

namespace neo {
void gdn_fused(const float* qkv, const float* x, const DW& ba, const float* dt, const float* a, float* state,
               const float* z, int ldz, const float* nw, float* out, int T, int nkh, int nvh, int K, float eps,
               bool commit, float* beta_out, float* g_out, cudaStream_t st, const GdnKeep* keep, const GdnLazy* lazy) {
    static const int g4 = env_int("NEO_GDN4", 1);
    const uint16_t* wba = (const uint16_t*)ba.d;
    const GdnKeep none{};
    const GdnLazy lz = lazy ? *lazy : GdnLazy{};
    // T==1 (plain decode and MTP draft): the split path's three launches per layer cost more than it saves over the
    // original single k_gdn_fused4 launch; keep the exact baseline path for single-token calls. T>=2 uses the exact split.
    const int g4x = env_int("NEO_GDN4X", 1) && T >= 2;
#define F4(TW, K_, W) k_gdn_fused4<TW, K_><<<nvh, 512, 0, st>>>(qkv, x, W, dt, a, state, z, ldz, nw, out, T, nkh, nvh, K, eps, commit ? 1 : 0, beta_out, g_out, keep ? *keep : none, lz)
#define F4X(TW, K_, W)                                                                                                    \
    do {                                                                                                                  \
        if (T > 0) k_gdn_bg4<TW><<<dim3(nvh, T), 512, 0, st>>>(x, W, dt, a, beta_out, g_out, T, nkh, nvh, K);            \
        k_gdn_fused4x<TW, K_><<<dim3(SD / 16, nvh), 64, 0, st>>>(qkv, x, W, dt, a, state, z, ldz, nw, out, T, nkh, nvh, \
                                                                  K, eps, commit ? 1 : 0, beta_out, g_out,            \
                                                                  keep ? *keep : none, lz);                            \
        if (T > 0) k_gdn_norm4<<<dim3(nvh, T), 128, 0, st>>>(z, ldz, nw, out, nvh, eps);                                 \
    } while (0)
    if (ba.type == T_F32) {
        if (keep) { if (g4x) F4X(float, true, (const float*)ba.d); else F4(float, true, (const float*)ba.d); }
        else { if (g4x) F4X(float, false, (const float*)ba.d); else F4(float, false, (const float*)ba.d); }
    } else if (keep) { if (g4x) F4X(uint16_t, true, wba); else F4(uint16_t, true, wba); }
    else if (g4) { if (g4x) F4X(uint16_t, false, wba); else F4(uint16_t, false, wba); }
#undef F4X
#undef F4
    else if (lz.n) throw std::runtime_error("gdn: NEO_GDN4=0 needs NEO_GDN_LAZY=0");
    else
        k_gdn_fused<<<nvh, SD, 0, st>>>(qkv, x, wba, dt, a, state, z, ldz, nw, out, T, nkh, nvh, K, eps, commit ? 1 : 0,
                                        beta_out, g_out);
}
}  // namespace neo

namespace neo {
// hc tail scratch of the model this thread serves (scratch.h)
#define g_hct_part (scratch().hct_part)
#define g_hct_bar (scratch().hct_bar)
#define g_hct_nsm (scratch().hct_nsm)
size_t hc_tail_vram() { return gpu_round((size_t)hct::P * 16 * 260 * 4) + gpu_round(128); }
void hc_tail_init() {
    if (g_hct_part) return;
    g_hct_part = (float*)gpu_alloc((size_t)hct::P * 16 * 260 * 4, "hc scratch");
    g_hct_bar = (unsigned long long*)gpu_alloc(128, "hc scratch");
    CK(cudaMemset(g_hct_bar, 0, 128));
    // the SM count of this model's card, not of card 0
    int dev = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&g_hct_nsm, cudaDevAttrMultiProcessorCount, dev));
}
struct UpList {
    UpSeg s[UP_SEGS];
};
__global__ void k_upload(const uint32_t* __restrict__ src, UpList l, int k) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    for (int j = 0; j < k; ++j) {
        const UpSeg q = l.s[j];
        if (i >= q.off && i < q.off + q.n) ((uint32_t*)q.dst)[i - q.off] = src[i];
    }
}
void upload(const uint32_t* src, const UpSeg* seg, int k, cudaStream_t st) {
    if (k < 1 || k > UP_SEGS) throw std::runtime_error("upload: too many pieces");
    UpList l{};
    int n = 0;
    for (int j = 0; j < k; ++j) l.s[j] = seg[j], n = std::max(n, seg[j].off + seg[j].n);
    k_upload<<<(n + 255) / 256, 256, 0, st>>>(src, l, k);
    CK(cudaGetLastError());
}
struct FromList {
    UpFrom s[UP_SEGS];
};
__global__ void k_upload_from(FromList l, int k) {
    int at = blockIdx.x * 256 + threadIdx.x;
    for (int j = 0; j < k; ++j) {  // the pieces one behind the other, a thread 16 bytes
        const UpFrom q = l.s[j];
        const int w4 = (q.n + 3) / 4;
        if (at < w4) {
            const uint32_t* const f = (const uint32_t*)q.src + 4 * at;
            uint32_t* const t = (uint32_t*)q.dst + 4 * at;
            const int m = min(4, q.n - 4 * at);
            if (m == 4 && !(((uintptr_t)f | (uintptr_t)t) & 15)) *(uint4*)t = *(const uint4*)f;
            else
                for (int i = 0; i < m; ++i) t[i] = f[i];
            return;
        }
        at -= w4;
    }
}
void upload_from(const UpFrom* seg, int k, cudaStream_t st) {
    if (k < 1 || k > UP_SEGS) throw std::runtime_error("upload: too many pieces");
    FromList l{};
    int n = 0;
    for (int j = 0; j < k; ++j) l.s[j] = seg[j], n += (seg[j].n + 3) / 4;
    k_upload_from<<<(n + 255) / 256, 256, 0, st>>>(l, k);
    CK(cudaGetLastError());
}
bool fast_exact() {
    static const int on = env_int("NEO_SLOTS_FAST", 1);
    return on && scratch().fast;  // a model that has only some of the formats gains nothing and its tokens would depend on the size of the step
}
// what S.join and S.front ask the mixer to do as well
static hct::MixJoin mix_join(Scratch& S, int T, bool wide, cudaStream_t st) {  // wide: k_mix's WIDE form follows
    hct::MixJoin jn;
    const bool r = S.rjoin.wr != nullptr;
    if (r || (S.join.W[0] && S.join.rb == 2176 && S.join.m[0] + S.join.m[1] + S.join.m[2] >= 2 * hct::NWARP * 56)) {  // (every warp of k_mix has two rows of the matrix to begin with)
        if (!S.mxj_words) {
            S.mxj_words = (float*)gpu_alloc(2 * hct::MXJ_SET * 4, "hc scratch");
            CK(cudaMemsetAsync(S.mxj_words, 0xff, 2 * hct::MXJ_SET * 4, st));
        }
        const auto& f = S.front;
        const int now = S.mxj_set;
        const auto& o = S.join;
        if (!r) {
        jn.W = o.W[0], jn.W1 = o.W[1], jn.W2 = o.W[2], jn.y = o.y[0], jn.y1 = o.y[1], jn.y2 = o.y[2];
        jn.rb = o.rb, jn.ldy = o.m[0], jn.n1 = o.m[0], jn.n2 = o.m[0] + o.m[1], jn.nr = jn.n2 + o.m[2];
        jn.C = f.w ? f.C : 0, jn.commit = f.commit, jn.px = f.px, jn.state = f.state, jn.out = f.out, jn.w = f.w;
        S.join.done = true;
        } else {
            const auto& q = S.rjoin;
            route_words(S, st);
            jn.wr = q.wr, jn.Wg = q.Wg, jn.Wu = q.Wu, jn.rbg = q.rb, jn.h = q.h, jn.sg = q.sg, jn.ew = q.w, jn.ids = q.ids, jn.words = S.rt_words, jn.rtag = S.rt_tag;
            S.rjoin.done = true;
        }
        jn.mx = S.mxj_words + now * hct::MXJ_SET, jn.old = S.mxj_words + (1 - now) * hct::MXJ_SET, jn.before = S.mxj_rows[1 - now];
        S.mxj_rows[now] = hct::mx_fill(T, wide), S.mxj_rows[1 - now] = 0, S.mxj_set = 1 - now;
    }
    return jn;
}
static void mix_words(Scratch& S, cudaStream_t st) {
    if (S.hcw_words) return;
    S.hcw_words = (unsigned long long*)gpu_alloc(hct::MX_WORDS * 8, "hc scratch");
    CK(cudaMemsetAsync(S.hcw_words, 0, hct::MX_WORDS * 8, st));
}
namespace {
#include "plein.cuh"
}
bool ple_in(const DW& W0, const DW& W1, int a0, int n0, int a1, int n1, const float* x, int T, float* y0, float* y1, cudaStream_t st) {
    static const int on = env_int("NEO_PLE_IN", 1);
    auto fits = [](const DW& w) { return w.type == T_BF16 && w.K == 2048 && w.row_bytes == 4096; };
    if (!on || T > 4 || !fits(W0) || !fits(W1) || n0 + n1 < PI_B * PI_W) return false;
#define PI(n) case n: k_ple_in<n><<<PI_B, PI_W * 32, 0, st>>>(W0.d + (size_t)a0 * 4096, W1.d + (size_t)a1 * 4096, n0, n1, x, y0 + a0, y1 + a1, (int)W0.M, (int)W1.M); break;
    switch (T) { PI(1) PI(2) PI(3) PI(4) }
#undef PI
    CK(cudaGetLastError());
    return true;
}
bool mtp_in(const DW& W, const float* eh, float* f0, float* f1, int T, cudaStream_t st) {
    if (T > 4 || W.type != T_Q8L || W.K != 4096 || W.M != 2048 || scratch().hct_nsm != 56) return false;
#define MI(n) case n: hct::k_mtp_in<n><<<56, hct::NTHR, 0, st>>>(W.d, W.row_bytes, eh, f0, f1); break;
    switch (T) { MI(1) MI(2) MI(3) MI(4) }
#undef MI
    CK(cudaGetLastError());
    return true;
}
bool mix_fresh(const DW& di, const DW& up, float* res, const float* f0, const float* f1, float* inject, const float* nw, float* mixed, int T, float eps, unsigned* err, cudaStream_t st) {
    Scratch& S = scratch();
    if (T > 4 || S.hct_nsm != hct::S2B || di.type != T_Q8L || up.type != T_Q8L || di.K != hct::KDI || di.M != 260 || up.K != 256 || up.M != 8192) return false;
    mix_words(S, st);
    hct::MixJoin jn = mix_join(S, T, false, st);
    jn.f0 = f0, jn.f1 = f1;
    const unsigned tag = 0x80000000u | ++S.mxf_tag;  // numbers that no exchange between the cards has
#define HF(n) case n: hct::k_mix<n, false><<<56, hct::NTHR, 0, st>>>(di.d, di.row_bytes, up.d, up.row_bytes, res, nullptr, inject, nw, S.hcw_words, mixed, inject, (int)di.M, eps, nullptr, tag, err, jn); break;
    switch (T) { HF(1) HF(2) HF(3) HF(4) }
#undef HF
    CK(cudaGetLastError());
    return true;
}
bool mix_takes(int T) {  // does a mixer of T tokens behind a mailed block go to k_mix (its matrices being Q8L)
    static const int whole = env_int("NEO_MIX_WHOLE", 8), four = env_int("NEO_MAIL4", 1);
    return four && T <= std::min(whole, 8) && scratch().hct_nsm == hct::S2B && (!scratch().exact || fast_exact());
}
bool hc_tail(const DW& di, const DW& up, float* res, const float* out, const float* inject_in, const float* nw,
             float* xn, float* mixed, float* inject_out, int mode, int T, int n_embd, float eps, cudaStream_t st, const DuoMail* mail) {
    if (T < 1 || T > 16 || n_embd != hct::E || di.type != T_Q8L || up.type != T_Q8L || di.K != hct::KDI ||
        (di.M != 256 && di.M != 260) || up.K != 256 || up.M != 4 * n_embd)
        return false;
    if (!g_hct_part) hc_tail_init();
    Scratch& S = scratch();  // one thread-local lookup per call, not per use
    // Two linked cards, a mixer with nothing under way in front of it (the first layer's, and the one behind the per-layer embedding) that is to do its layer's matrix as well (S.join): k_mix in the
    // draft layer's form, the residual as it is plus rows of zeros
    static const int plain = env_int("NEO_MIX_PLAIN", 1);
    if (plain && !mail && mode == 1 && S.join.W[0] && S.link_err && T <= 8 && di.M == 260 && S.hct_nsm == hct::S2B && (!S.exact || fast_exact())) {
        const bool ex = S.exact && T >= 2;
        mix_words(S, st);
        if (!S.mxz) {
            S.mxz = (float*)gpu_alloc((size_t)hct::NWARP * hct::E * 4, "hc scratch");
            CK(cudaMemsetAsync(S.mxz, 0, (size_t)hct::NWARP * hct::E * 4, st));
        }
        hct::MixJoin jn = mix_join(S, T, T > 4 || ex, st);
        jn.f0 = res, jn.f1 = S.mxz;
        const unsigned tag = 0x80000000u | ++S.mxf_tag;
#define HP(n) case n: (ex ? hct::k_mix<n, (n >= 2)> : hct::k_mix<n, false>)<<<56, hct::NTHR, 0, st>>>(di.d, di.row_bytes, up.d, up.row_bytes, res, nullptr, inject_in, nw, S.hcw_words, mixed, inject_out, (int)di.M, eps, nullptr, tag, S.link_err, jn); break;
        switch (T) { HP(1) HP(2) HP(3) HP(4) HP(5) HP(6) HP(7) HP(8) }
#undef HP
        CK(cudaGetLastError());
        return true;
    }
    if (mail) {
        static_assert(DuoLink::BOX == HC_BOX, "mailbox size");
        static const int halved = env_int("NEO_DUO_MIX", 1);  // windows from this many tokens on (0: never)
        if (halved && T >= halved && mode == 2 && S.hct_nsm * hct::NWARP >= (int)di.M * (hct::P / 2)) {
            static const int whole1 = env_int("NEO_MIX_WHOLE", 8);  // windows up to this many tokens: the whole mixer on both cards (0: none)
            if (T <= std::min(whole1, 8) && S.hct_nsm == hct::S2B && (!S.exact || fast_exact()) && mail->rows_direct && (mail->tag & MAIL4)) {
                const bool ex = S.exact && T >= 2;
                mix_words(S, st);
                hct::MixJoin jn = mix_join(S, T, T > 4 || ex, st);
                jn.old4 = (float*)mail->old;
                static const int mh = env_int("NEO_MIX_HOLD", 0);
                jn.hold = mh;
#define HW(n) case n: (ex ? hct::k_mix<n, (n >= 2)> : hct::k_mix<n, false>)<<<56, hct::NTHR, 0, st>>>(di.d, di.row_bytes, up.d, up.row_bytes, res, out, inject_in, nw, S.hcw_words, mixed, inject_out, (int)di.M, eps, mail->other, mail->tag, mail->err, jn); break;
                switch (T) { HW(1) HW(2) HW(3) HW(4) HW(5) HW(6) HW(7) HW(8) }
#undef HW
                CK(cudaGetLastError());
#ifdef WH_STAMPS
                static thread_local int calls = 0;
                if (++calls % 156 == 0 && !mail->rank) {
                    CK(cudaDeviceSynchronize());
                    static unsigned long long h[64][56][8];
                    CK(cudaMemcpyFromSymbol(h, hct::mx_ts, sizeof(h)));
                    double lo[8] = {}, hi[8] = {}; int n = 0;
                    for (auto& l : h) {
                        unsigned long long z = ~0ull; bool ok = true;
                        for (auto& b : l) z = std::min(z, b[0]), ok &= b[0] && b[6] > b[0] && b[6] - b[0] < 200000;
                        if (!ok) continue;
                        ++n;
                        for (int k = 0; k < 8; ++k) { double a = 1e30, c = 0; for (auto& b : l) a = std::min(a, (b[k] - z) * 1e-3), c = std::max(c, (b[k] - z) * 1e-3); lo[k] += a, hi[k] += c; }
                    }
                    static const char* nm[8] = {"start", "added", "normed", "down", "rows", "back", "up", "staged"};
                    fprintf(stderr, "stamps, %d tokens, %d launches:", T, n);
                    for (int k = 0; k < 8; ++k) fprintf(stderr, " %s %.1f-%.1f", nm[k], lo[k] / n, hi[k] / n);
                    fprintf(stderr, "\n");
                }
#endif
                return true;
            }
            if (mail->tag & MAIL4) throw std::runtime_error("mixer: rows of 4-byte values, and k_mix does not take them");
            static const int wide = env_int("NEO_DUO_WIDE", 5);  // k_hc_tail3 from this many tokens on (0: never)
            if (wide && T >= (S.exact ? 2 : wide)) {
                static const int narrow = env_int("NEO_DUO_NARROW", 1);  // 0: always 16 columns, as in 1.1
#define H3(n) hct::k_hc_tail3<n><<<S.hct_nsm, hct::NTHR, 0, st>>>(di.d, di.row_bytes, up.d, up.row_bytes, res, (float*)out, inject_in, nw, xn, S.hct_part, mixed, inject_out, (int)di.M, T, eps, S.hct_bar, mail->other, mail->box, mail->obox, mail->tag, mail->err, mail->rank)
                if (narrow && T <= 4) H3(4);
                else if (narrow && T <= 8) H3(8);
                else H3(16);
#undef H3
                CK(cudaGetLastError());
                return true;
            }
            static const int slice = env_int("NEO_SLICE", 0);  // windows up to this many tokens go to k_hc_slice2 (0: none). Other last digits than k_hc_tail2
            if (T <= std::min(slice, 4) && S.hct_nsm == hct::S2B && !S.exact) {
                if (!S.hct_words) {
                    S.hct_words = (unsigned long long*)gpu_alloc(hct::S2_WORDS * 8, "hc scratch");
                    CK(cudaMemsetAsync(S.hct_words, 0, hct::S2_WORDS * 8, st));
                }
#define HS(n) case n: hct::k_hc_slice2<n><<<hct::S2B, hct::NTHR, 0, st>>>(di.d, di.row_bytes, up.d, up.row_bytes, res, out, inject_in, nw, S.hct_words, mixed, inject_out, (int)di.M, eps, mail->other, mail->box, mail->obox, mail->tag, mail->err, mail->rank); break;
                static const bool check = getenv("NEO_SLICE_CHECK") != nullptr;  // test: k_hc_tail2 first, on the same inputs, then this one; what differs
                std::vector<float> h0, h1, h2, m1, i1;
                const size_t nres = (size_t)T * 4 * hct::E, nout = (size_t)T * hct::E;
                auto get = [&](std::vector<float>& v, const float* p, size_t n) { v.resize(n); CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(v.data(), p, n * 4, cudaMemcpyDeviceToHost)); };
                if (check) {
                    std::vector<float> in;
                    get(h0, res, nres), get(h1, out, nout), get(in, inject_in, T * 4);
#define HK(n) case n: hct::k_hc_tail2<n, false, false, false><<<S.hct_nsm, hct::NTHR, 0, st>>>(di.d, di.row_bytes, up.d, up.row_bytes, res, (float*)out, inject_in, nw, xn, S.hct_part, mixed, inject_out, (int)di.M, eps, S.hct_bar, mail->other, mail->box, mail->obox, mail->tag, mail->err, mail->rank); break;
                    switch (T) { HK(1) HK(2) HK(3) HK(4) }
#undef HK
                    get(h2, res, nres), get(m1, mixed, nout), get(i1, inject_out, T * 4);
                    CK(cudaMemcpy(res, h0.data(), nres * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy((void*)out, h1.data(), nout * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(inject_out, in.data(), T * 16, cudaMemcpyHostToDevice));
                }
                switch (T) { HS(1) HS(2) HS(3) HS(4) }
                if (check) {
                    std::vector<float> r, m, j;
                    get(r, res, nres), get(m, mixed, nout), get(j, inject_out, T * 4);
                    auto cmp = [&](const char* w, const std::vector<float>& a, const std::vector<float>& b) {
                        double e = 0, z = 0; size_t at = a.size();
                        for (size_t i = 0; i < a.size(); ++i) { e += ((double)a[i] - b[i]) * ((double)a[i] - b[i]), z += (double)a[i] * a[i]; if (at == a.size() && !(std::fabs(a[i] - b[i]) <= 1e-3f * (std::fabs(a[i]) + 1e-2f))) at = i; }
                        if (!(e <= 1e-8 * z)) fprintf(stderr, "slice check: card %d, tag %u, %d tokens, nr %d: %s differs by %.1e, first at %zu: %g against %g%c", mail->rank, mail->tag, T, (int)di.M, w, std::sqrt(e / z), at, at < a.size() ? a[at] : 0.f, at < a.size() ? b[at] : 0.f, 10);
                    };
                    cmp("residual", h2, r), cmp("mixed", m1, m), cmp("inject", i1, j);
                }
#undef HS
                CK(cudaGetLastError());
                return true;
            }
            static const int once = env_int("NEO_DUO_ONCE", 1);  // 0: token by token, as in 1.1
#define H2W(n, r, b, w) hct::k_hc_tail2<n, r, b, w><<<S.hct_nsm, hct::NTHR, 0, st>>>(di.d, di.row_bytes, up.d, up.row_bytes, res, (float*)out, inject_in, nw, xn, S.hct_part, mixed, inject_out, (int)di.M, eps, S.hct_bar, mail->other, mail->box, mail->obox, mail->tag, mail->err, mail->rank)
#define H2(n, r, b) if constexpr (n >= 2 && n <= 4) { if (once) H2W(n, r, b, (n >= 2 && n <= 4)); else H2W(n, r, b, false); } else H2W(n, r, b, false)
#define H4(n) case n: if (mail->rows_direct) { if (mail->box_direct) { H2(n, true, true); } else { H2(n, true, false); } } else if (mail->box_direct) { H2(n, false, true); } else { H2(n, false, false); } break;
#define H1(n) case n: H2(n, false, false); break;
            switch (T) {
                H4(1) H4(2) H4(3) H4(4) H1(5) H1(6) H1(7) H1(8) H1(9) H1(10) H1(11) H1(12) H1(13) H1(14) H1(15) H1(16)
            }
#undef H1
#undef H2
#undef H2W
#undef H4
            CK(cudaGetLastError());
            return true;
        }
        if (T > 8) return false;
    }
    hc_tail_launch(di.d, di.row_bytes, up.d, up.row_bytes, res, out, inject_in, nw, xn, S.hct_part, mixed, inject_out, mode,
                   (int)di.M, eps, S.hct_bar, T, S.hct_nsm, st, mail ? mail->other : nullptr, mail ? mail->tag : 0, mail ? mail->err : nullptr);
    CK(cudaGetLastError());
    return true;
}
}  // namespace neo

namespace neo {
bool gdn_out(const float* qkv, const float* x, const DW& ba, const float* dt, const float* a, float* state, const float* z, int ldz, const float* nw, int T, int nkh, int nvh, int K,
             float eps, bool commit, float* beta_out, float* g_out, cudaStream_t st, const GdnKeep* keep, const GdnLazy* lazy, const DW& W, float* y, unsigned long long* mail, unsigned tag,
             unsigned* err) {
    static const int on = env_int("NEO_GDN_OUT", 8);  // windows up to this many tokens (0: two kernels and a sum, as in 1.2)
    Scratch& S = scratch();
    if (T > std::min(on, 8) || nvh != GO_H || S.hct_nsm != GO_B || (S.exact && !fast_exact()) || W.type != T_Q8L || W.K != GO_N || W.M != GO_N || (ba.type != T_F32 && ba.type != T_BF16)) return false;
    if (!S.gdn_words) {
        const size_t n = (size_t)5 * 8 * GO_N * 8;
        S.gdn_words = (unsigned long long*)gpu_alloc(n, "recurrent layers' words");
        CK(cudaMemsetAsync(S.gdn_words, 0, n, st));
        S.rope_tab = (float*)gpu_alloc((size_t)ROPE_ROWS * HD * 4, "the rotation's angles"), S.rope_have.assign(ROPE_ROWS, -1);
        att_words(st);
        S.pick_mem = (uint8_t*)gpu_alloc(idx_pick_bytes() + 4, "the indexer's words");
        CK(cudaMemsetAsync(S.pick_mem, 0, idx_pick_bytes() + 4, st));
        S.pick_err = (unsigned*)(S.pick_mem + idx_pick_bytes());
    }
    static const int hold = env_int("NEO_GO_HOLD", 6000);  // clocks (4.5 us)
    const GdnKeep kp = keep ? *keep : GdnKeep{};
    const GdnLazy lz = lazy ? *lazy : GdnLazy{};
#define GO(TW, K_, n) k_gdn_out<TW, K_, n><<<GO_B, 512, 0, st>>>(qkv, x, (const TW*)ba.d, dt, a, state, z, ldz, nw, nkh, K, eps, commit ? 1 : 0, beta_out, g_out, kp, lz, W.d, W.row_bytes, y, S.gdn_words, mail, ++S.gdn_tag, tag, err, hold)
    if (keep && (T < 2 || T > GdnKeep::N)) return false;
    static const int rec = env_int("NEO_REC", 8), rhold = env_int("NEO_REC_HOLD", 4000);  // windows up to this many tokens in rec.cuh's form (0: none); clocks until the matrix is asked for
    if (T <= rec && !keep && lz.n <= 8 && K == 2048) {
#define RC(TW, n) case n: k_rec<TW, n><<<GO_B, 512, 0, st>>>(qkv, x, (const TW*)ba.d, dt, a, state, z, ldz, nw, nkh, K, eps, commit ? 1 : 0, beta_out, g_out, lz, W.d, W.row_bytes, y, S.gdn_words, mail, ++S.gdn_tag, tag, err, rhold); break;
#define RT(TW) switch (T) { RC(TW, 1) RC(TW, 2) RC(TW, 3) RC(TW, 4) RC(TW, 5) RC(TW, 6) RC(TW, 7) RC(TW, 8) }
        if (ba.type == T_F32) { RT(float) } else { RT(uint16_t) }
#undef RT
#undef RC
    } else {
#define GT(TW) if (keep) switch (T) { case 2: GO(TW, true, 2); break; case 3: GO(TW, true, 3); break; default: GO(TW, true, 4); } \
    else switch (T) { case 1: GO(TW, false, 1); break; case 2: GO(TW, false, 2); break; case 3: GO(TW, false, 3); break; case 4: GO(TW, false, 4); break; case 5: GO(TW, false, 5); break; \
                      case 6: GO(TW, false, 6); break; case 7: GO(TW, false, 7); break; default: GO(TW, false, 8); }
    if (ba.type == T_F32) { GT(float) } else { GT(uint16_t) }
    }
#undef GT
#undef GO
    CK(cudaGetLastError());
#ifdef NEO_TIMING
    static const bool ts = getenv("NEO_GO_TS") != nullptr;
    if (ts) {
        static thread_local double a[2][8];
        static thread_local int n, nt;
        unsigned long long h[56 * 8], z = ~0ull;
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpyFromSymbol(h, go_ts, sizeof(h)));
        if (nt != T) nt = T, n = 0, memset(a, 0, sizeof(a));
        for (int b = 0; b < 56; ++b) z = std::min(z, h[b * 8]);
        for (int k = 0; k < 8; ++k)
            for (int g = 0; g < 2; ++g) {
                double m = 0;
                for (int b = g ? 32 : 0; b < (g ? 56 : 32); ++b) m = std::max(m, (double)(long long)(h[b * 8 + k] - z) * 1e-3);
                a[g][k] += m;
            }
        if (++n == 90) {
            if (T <= rec) fprintf(stderr, "gdn_out, %d tokens, us (last block): rows %.1f %.1f / %.1f %.1f, gates ready %.1f, outputs out %.1f, staged %.1f / %.1f, multiplied %.1f / %.1f, sent %.1f%c", T, a[0][6] / n, a[0][7] / n, a[1][6] / n, a[1][7] / n, a[0][1] / n, a[0][2] / n, a[0][3] / n, a[1][3] / n, a[0][4] / n, a[1][4] / n, a[1][5] / n, 10);
            else fprintf(stderr, "gdn_out, %d tokens, us (last block): core: ready %.1f, state done %.1f, sums sent %.1f | matrix: token 0 in %.1f out %.1f, 1 in %.1f out %.1f, last in %.1f out %.1f%c", T,
                    a[0][1] / n, a[0][2] / n, a[0][3] / n, a[1][1] / n, a[1][2] / n, a[1][3] / n, a[1][4] / n, a[1][5] / n, a[1][6] / n, 10);
            memset(a, 0, sizeof(a)), n = 0;
        }
    }
#endif
    return true;
}
static bool att_out_fits(int T, int n_head, int nch, const DW& W) {
    static const int on = env_int("NEO_ATT_OUT", 8);  // windows up to this many tokens (0: four kernels, as in 1.2)
    const Scratch& S = scratch();
    return T <= std::min(on, 8) && n_head == GO_H / 2 && nch <= 64 && S.hct_nsm == GO_B && (!S.exact || fast_exact()) && W.type == T_Q8L && W.K == GO_N && W.M == GO_N && n_head * HD == GO_N && S.gdn_words;
}
bool att_one_fits(int T, int pos0, const KVView& kv, int n_head, int n_kv, int n_rot, const DW& W, const DW& Wi) {
    return T <= std::min(att_one_on(), 8) && pos0 + T >= 56 * T && n_kv == 1 && kv.int8 && n_rot % 16 == 0 && n_rot <= HD && Wi.type == T_BF16 && Wi.K == 2048 &&
           Wi.M == idxk::ID && att_out_fits(T, n_head, 56, W);
}
bool att_out(const float* part, const float* qf, int T, int n_head, int nch, const DW& W, float* y, unsigned long long* mail, unsigned tag, unsigned* err, cudaStream_t st, bool tile, const AttPre* pre) {
    if (!att_out_fits(T, n_head, nch, W)) return false;
    Scratch& S = scratch();
    static const int hold = env_int("NEO_AO_HOLD", 2000);
    AttPre a;
    const bool keys = pre && pre->Wi;
    if (keys) a = *pre, att_words(st), a.words = S.atp_words, a.tag = ++S.atp_tag, a.err = (unsigned*)(S.atp_words + 8 * idxk::ID);
#define AK(...) k_att_out<__VA_ARGS__><<<GO_B, 512, 0, st>>>(part, qf, n_head, nch, W.d, W.row_bytes, y, S.gdn_words, mail, ++S.gdn_tag, tag, err, hold, tile ? TL_ROW : HD + 2, tile ? TL_AT : 2, a)
#define AI(n) case n: if (pk_bits() == 32) AK(n, true, 32); else if (pk_bits() == 16) AK(n, true, 16); else AK(n, true, 8); break;
#define AO(n) case n: if (tile) AK(n, true); else AK(n, false); break;
    if (keys) switch (T) { AI(1) AI(2) AI(3) AI(4) AI(5) AI(6) AI(7) AI(8) }
    else switch (T) { AO(1) AO(2) AO(3) AO(4) AO(5) AO(6) AO(7) AO(8) }
#undef AI
#undef AK
#undef AO
    CK(cudaGetLastError());
    return true;
}
bool gdn_lazy_ok(const DW& ba) {
    static const int g4 = env_int("NEO_GDN4", 1);
    return ba.type == T_F32 || (ba.type == T_BF16 && g4);
}
}  // namespace neo
