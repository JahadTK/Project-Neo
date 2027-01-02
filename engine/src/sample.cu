// Project Neo: sampling on the GPU, one block per logits row, so only token ids leave the card.
// Filters as llama.cpp's samplers define them (top-k, top-p over the probabilities after temperature, min-p
// relative to the top probability); the draw is a Gumbel-max over the kept tokens, an exact sample of the
// renormalized distribution. temp <= 0: argmax. Also reports the top probability (softmax at temperature 1),
// which gates MTP drafts.
#include "sample.h"
#include "noise.cuh"
#include "util.h"

#include <cfloat>
#include <stdexcept>

namespace neo {

namespace {

constexpr int NT = 1024;

__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ float bred(float v, bool is_max) {
    __shared__ float sh[32];
    __shared__ float res;
    v = is_max ? wmax(v) : wsum(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        float x = sh[threadIdx.x];
        x = is_max ? wmax(x) : wsum(x);
        if (threadIdx.x == 0) res = x;
    }
    __syncthreads();
    return res;
}
__device__ int bred_count(int v) {
    __shared__ int shc[32];
    __shared__ int rc;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) shc[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        int x = shc[threadIdx.x];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
        if (threadIdx.x == 0) rc = x;
    }
    __syncthreads();
    return rc;
}


// fp64 argmax with (value, lowest index) ties (the Gumbel draw)
__device__ void bargmax_d(double v, int i, double* bv, int* bi) {
    __shared__ double sv[32];
    __shared__ int si[32];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const double ov = __shfl_xor_sync(0xffffffffu, v, o);
        const int oi = __shfl_xor_sync(0xffffffffu, i, o);
        if (ov > v || (ov == v && oi < i)) {
            v = ov;
            i = oi;
        }
    }
    __syncthreads();
    if ((threadIdx.x & 31) == 0) {
        sv[threadIdx.x >> 5] = v;
        si[threadIdx.x >> 5] = i;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        v = sv[threadIdx.x];
        i = si[threadIdx.x];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const double ov = __shfl_xor_sync(0xffffffffu, v, o);
            const int oi = __shfl_xor_sync(0xffffffffu, i, o);
            if (ov > v || (ov == v && oi < i)) {
                v = ov;
                i = oi;
            }
        }
        if (threadIdx.x == 0) {
            *bv = v;
            *bi = i;
        }
    }
    __syncthreads();
}

// argmax with (value, lowest index) ties
__device__ void bargmax(float v, int i, float* bv, int* bi) {
    __shared__ float sv[32];
    __shared__ int si[32];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, o);
        const int oi = __shfl_xor_sync(0xffffffffu, i, o);
        if (ov > v || (ov == v && oi < i)) {
            v = ov;
            i = oi;
        }
    }
    __syncthreads();
    if ((threadIdx.x & 31) == 0) {
        sv[threadIdx.x >> 5] = v;
        si[threadIdx.x >> 5] = i;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        v = sv[threadIdx.x];
        i = si[threadIdx.x];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, o);
            const int oi = __shfl_xor_sync(0xffffffffu, i, o);
            if (ov > v || (ov == v && oi < i)) {
                v = ov;
                i = oi;
            }
        }
        if (threadIdx.x == 0) {
            *bv = v;
            *bi = i;
        }
    }
    __syncthreads();
}

// k_sample's cut on the logit: keep l >= the result. The bisections look at whole rows 80 times; nearly all tokens are far below any
// cut, so each thread first lists its tokens within 12 temperatures of the top and bisects over those. The sums add the same terms
// in the same order and what they leave out could only confirm a lower bound, so the result has the same bits. When the cut may
// lie lower, or a list is full, the whole row is used.
constexpr int SHORT = 16;
__device__ float cut_row(const float* __restrict__ l, int V, const SampleParams& sp, float lmax) {
    const float it = 1.0f / sp.temp;
    const bool topk = sp.top_k > 0 && sp.top_k < V, topp = sp.top_p < 1.f;
    float s[SHORT];
    int n = 0;
    const float floor_ = lmax - 12.f * sp.temp;
    if (topk || topp)
        for (int i = threadIdx.x; i < V; i += NT)
            if (l[i] >= floor_) {
                if (n < SHORT) s[n] = l[i];
                ++n;
            }
    bool fits = bred_count(n > SHORT) == 0;
    float thr = -FLT_MAX;
    if (topk) {  // the k-th largest logit by bisection over the value range
        float mn = FLT_MAX;
        for (int i = threadIdx.x; i < V; i += NT) mn = fminf(mn, l[i]);
        float lo = -bred(-mn, true), hi = lmax;
        const bool quick = fits && bred_count(n) >= sp.top_k;
        for (int itn = 0; itn < 40; ++itn) {
            const float mid = 0.5f * (lo + hi);
            int c = 0;
            if (quick) {
                if (mid < floor_) {
                    lo = mid;
                    continue;
                }
                for (int i = 0; i < n; ++i) c += s[i] >= mid;
            } else
                for (int i = threadIdx.x; i < V; i += NT) c += l[i] >= mid;
            c = bred_count(c);
            if (c >= sp.top_k) lo = mid;
            else hi = mid;
        }
        thr = lo;
    }
    if (sp.min_p > 0.f) thr = fmaxf(thr, lmax + sp.temp * logf(sp.min_p));
    if (topp) {  // smallest set of top tokens with mass >= top_p: bisect the logit cut c so mass(l >= c) >= top_p
        auto mass = [&](float c, bool list) {
            float m = 0.f;
            if (list) {
                for (int i = 0; i < n; ++i)
                    if (s[i] >= c && s[i] >= thr) m += expf((s[i] - lmax) * it);
            } else
                for (int i = threadIdx.x; i < V; i += NT)
                    if (l[i] >= c && l[i] >= thr) m += expf((l[i] - lmax) * it);
            return bred(m, false);
        };
        const float z = mass(-FLT_MAX, fits && thr >= floor_);
        const bool quick = fits && mass(floor_, true) >= sp.top_p * z;
        float lo = thr == -FLT_MAX ? lmax - 80.f * sp.temp : thr, hi = lmax;
        for (int itn = 0; itn < 40; ++itn) {
            const float mid = 0.5f * (lo + hi);
            if ((quick && mid < floor_) || mass(mid, quick) >= sp.top_p * z) lo = mid;
            else hi = mid;
        }
        thr = fmaxf(thr, lo);
    }
    return thr;
}

__global__ void __launch_bounds__(NT) k_sample(const float* __restrict__ logits, int V, SampleParams sp, uint64_t seed,
                                               int* __restrict__ out_tok, float* __restrict__ out_p) {
    const int r = blockIdx.x;
    const float* l = logits + (size_t)r * V;
    __shared__ float s_bv;
    __shared__ double s_bvd;
    __shared__ int s_bi;
    // max and argmax (float4 when the row is aligned; same (value, lowest index) result)
    float mv = -FLT_MAX;
    int mi = 0x7fffffff;
    if (V % 4 == 0) {
        const float4* l4 = (const float4*)l;
        for (int i = threadIdx.x; i < V / 4; i += NT) {
            const float4 x = l4[i];
            const int b = i * 4;
            if (x.x > mv) mv = x.x, mi = b;
            if (x.y > mv) mv = x.y, mi = b + 1;
            if (x.z > mv) mv = x.z, mi = b + 2;
            if (x.w > mv) mv = x.w, mi = b + 3;
        }
    } else {
        for (int i = threadIdx.x; i < V; i += NT)
            if (l[i] > mv) mv = l[i], mi = i;
    }
    bargmax(mv, mi, &s_bv, &s_bi);
    const float lmax = s_bv;
    const int amax = s_bi;
    // greedy with no top-probability output: the argmax is the result, no second pass over the logits
    if (sp.temp <= 0.f && !out_p) {
        if (threadIdx.x == 0) out_tok[r] = amax;
        return;
    }
    // top probability at temperature 1
    float se = 0.f;
    for (int i = threadIdx.x; i < V; i += NT) se += expf(l[i] - lmax);
    se = bred(se, false);
    if (threadIdx.x == 0 && out_p) out_p[r] = 1.0f / se;
    if (sp.temp <= 0.f) {
        if (threadIdx.x == 0) out_tok[r] = amax;
        return;
    }
    const float it = 1.0f / sp.temp;
    const float thr = cut_row(l, V, sp, lmax);
    // Gumbel-max over the kept tokens, in fp64 from 52 random bits: u = (k + 0.5) / 2^52 lies in [2^-53, 1 - 2^-53],
    // never 0 or 1, so the noise -log(-log u) is finite and reaches 36.7 (a token 36 nats below the top keeps its
    // chance). Fixed 2026-12-09: the old fp32 draw from 24 bits rounded the top u to 1.0 (+inf noise: a uniformly
    // random token won ~1.5% of draws over 248K tokens) and could not exceed 16.6 otherwise.
    double bv = -DBL_MAX;
    int bi = amax;
    const double itd = (double)it;
    for (int i = threadIdx.x; i < V; i += NT) {
        // the noise lies in [-3.6, 36.7]: a token more than 40.4 nats below the top can never beat the draw of the
        // top token, so skipping it changes no result (and saves its two fp64 logs)
        if (l[i] < thr || (double)(l[i] - lmax) * itd < -40.5) continue;
        const uint64_t h = mix64(seed * 0x9E3779B97F4A7C15ull + (uint64_t)r * 0x100000001B3ull + (uint64_t)i);
        const double u = ((double)(h >> 12) + 0.5) * (1.0 / 4503599627370496.0);
        const double g = (double)(l[i] - lmax) * itd - log(-log(u));
        if (g > bv) {
            bv = g;
            bi = i;
        }
    }
    bargmax_d(bv, bi, &s_bvd, &s_bi);
    if (threadIdx.x == 0) out_tok[r] = s_bi;
}

// a draft's draw: k_sample with the tokens' noise by map, the probability of the best word (its confidence, as for a greedy draft)
__global__ void __launch_bounds__(NT) k_draw_draft(const float* __restrict__ l, int V, const int* __restrict__ map, DraftDraw dd, int* __restrict__ out_tok, float* __restrict__ out_p) {
    __shared__ float s_bv;
    __shared__ double s_bvd;
    __shared__ int s_bi;
    float mv = -FLT_MAX;
    int mi = 0;
    for (int i = threadIdx.x; i < V; i += NT)
        if (l[i] > mv) mv = l[i], mi = i;
    bargmax(mv, mi, &s_bv, &s_bi);
    const float top = s_bv;
    const int amax = s_bi;
    double bv = -DBL_MAX;
    int bi = amax;
    for (int i = threadIdx.x; i < V; i += NT) {
        if (l[i] < top + dd.cut) continue;
        const double g = (double)(l[i] - top) * (double)dd.it + draft_noise(dd.key, map[i]);
        if (g > bv) bv = g, bi = i;
    }
    bargmax_d(bv, bi, &s_bvd, &s_bi);
    float se = 0.f;
    for (int i = threadIdx.x; i < V; i += NT) se += expf(l[i] - top);
    se = bred(se, false);
    if (threadIdx.x == 0) out_p[0] = 1.0f / se, out_tok[0] = s_bi;
}

// a block has a section of a row's half: its largest logit, its sum, and every logit from a cut on that leaves BEST_K to BEST_LIST of them
__global__ void __launch_bounds__(NT, 1) k_best(const float* __restrict__ logits, int V, int a, int m, float* __restrict__ best, unsigned long long* __restrict__ words, unsigned tag, bool one) {
    constexpr int MOST = 17;  // 8 sections of half of 248,320 for 1,024 threads: 15.2 a thread
    const int r = blockIdx.x / BEST_SEC, sec = blockIdx.x % BEST_SEC, n = (m + BEST_SEC - 1) / BEST_SEC;
    const int c0 = a + sec * n, c1 = min(a + m, c0 + n);
    const float* l = logits + (size_t)r * V;
    float v[MOST], mx = -FLT_MAX, mn = FLT_MAX;
#pragma unroll
    for (int k = 0; k < MOST; ++k) {
        const int i = c0 + threadIdx.x + k * NT;
        asm volatile("{ .reg .pred q; setp.lt.s32 q, %2, %3; mov.f32 %0, 0fff7fffff; @q ld.global.f32 %0, [%1]; }" : "=&f"(v[k]) : "l"(l + i), "r"(i), "r"(c1));  // else -FLT_MAX; without a branch: at each the compiler waits for the load before (17 x 1 us)
    }
#pragma unroll
    for (int k = 0; k < MOST; ++k) {
        mx = fmaxf(mx, v[k]);
        if (v[k] != -FLT_MAX) mn = fminf(mn, v[k]);
    }
    const float top = bred(mx, true);
    float se = 0.f;
#pragma unroll
    for (int k = 0; k < MOST; ++k)
        if (v[k] != -FLT_MAX) se += expf(v[k] - top);
    se = bred(se, false);
    float lo = one ? top : -bred(-mn, true), hi = top, cut = lo;
    int c = 0, all = 0;
    for (int it = 0; it < 48; ++it) {
        c = 0;
#pragma unroll
        for (int k = 0; k < MOST; ++k) c += v[k] >= cut;
        all = bred_count(c);
        if (all >= BEST_K && all <= BEST_LIST) break;
        if (all > BEST_LIST) lo = cut;
        else if (cut == lo) break;  // the whole section is a short list
        else hi = cut;
        cut = it ? .5f * (lo + hi) : fmaxf(lo, top - 8.f);
    }
    const size_t at0 = (size_t)r * BEST_ROW + sec * BEST_W;
    auto put = [&](int i, uint32_t v) {
        if (words) words[at0 + i] = v | (unsigned long long)tag << 32;
        else ((uint32_t*)best)[at0 + i] = v;
    };
    if (all <= BEST_LIST) {  // places in the order of the threads
        __shared__ int w[33];
        int before = c;
#pragma unroll
        for (int k = 1; k < 32; k <<= 1) {
            const int x = __shfl_up_sync(0xffffffffu, before, k);
            if ((threadIdx.x & 31) >= k) before += x;
        }
        if ((threadIdx.x & 31) == 31) w[threadIdx.x >> 5] = before;
        __syncthreads();
        int at = before - c;
        for (int k = 0; k < (threadIdx.x >> 5); ++k) at += w[k];
        if (c)
#pragma unroll
            for (int k = 0; k < MOST; ++k)
                if (v[k] >= cut) put(at, __float_as_uint(v[k])), put(BEST_LIST + at++, (uint32_t)(c0 + (int)threadIdx.x + k * NT));
    }
    if (threadIdx.x == 0) put(2 * BEST_LIST, __float_as_uint(top)), put(2 * BEST_LIST + 1, __float_as_uint(se)), put(2 * BEST_LIST + 2, (uint32_t)(all <= BEST_LIST ? all : -1));
}

__global__ void __launch_bounds__(NT) k_sample_best(const float* __restrict__ mine, const float* __restrict__ other, SampleParams sp, uint64_t seed,
                                                    int* __restrict__ out_tok, float* __restrict__ out_p, const unsigned long long* words, unsigned tag) {
    static_assert(2 * BEST_SEC * BEST_LIST == NT, "a place a thread");
    const int r = blockIdx.x, sec = threadIdx.x / BEST_LIST, k = threadIdx.x % BEST_LIST;
    const bool far_ = sec >= BEST_SEC && words;
    const size_t at = (size_t)r * BEST_ROW + (sec % BEST_SEC) * BEST_W;
    const float* const near_ = sec < BEST_SEC ? mine : other;
    auto get = [&](int i) {
        if (!far_) return near_[at + i];
        const unsigned long long* const p = words + at + i;
        unsigned long long v;
        for (unsigned n = 0;; ++n) {
            asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(p));
            if ((unsigned)(v >> 32) == tag || n > 40000000u) break;
        }
        return __uint_as_float((unsigned)v);
    };
    const int n = __float_as_int(get(2 * BEST_LIST + 2));
    const bool is = k < n;
    const float l = is ? get(k) : -FLT_MAX;
    const int id = is ? __float_as_int(get(BEST_LIST + k)) : 0x7fffffff;
    __shared__ float s_bv;
    __shared__ double s_bvd;
    __shared__ int s_bi;
    bargmax(l, id, &s_bv, &s_bi);
    const float lmax = s_bv;
    const int amax = s_bi;
    const bool no = bred_count(k == 0 && n < 0) > 0;
    const float se = bred(k == 0 ? get(2 * BEST_LIST + 1) * expf(get(2 * BEST_LIST) - lmax) : 0.f, false);
    if (threadIdx.x == 0 && out_p) out_p[r] = 1.0f / se;
    if (no || sp.temp <= 0.f) {
        __threadfence_system();  // whoever sees the token finds the probability
        if (threadIdx.x == 0) out_tok[r] = no ? -1 : amax;
        return;
    }
    // the cut of cut_row
    const float it = 1.0f / sp.temp;
    float lo = -bred(is ? -l : -FLT_MAX, true), hi = lmax;
    for (int i = 0; i < 40; ++i) {
        const float mid = 0.5f * (lo + hi);
        if (bred_count(is && l >= mid) >= sp.top_k) lo = mid;
        else hi = mid;
    }
    float thr = lo;
    if (sp.min_p > 0.f) thr = fmaxf(thr, lmax + sp.temp * logf(sp.min_p));
    if (sp.top_p < 1.f) {
        const float e = is && l >= thr ? expf((l - lmax) * it) : 0.f, z = bred(e, false);
        lo = thr, hi = lmax;
        for (int i = 0; i < 40; ++i) {
            const float mid = 0.5f * (lo + hi);
            if (bred(is && l >= mid ? e : 0.f, false) >= sp.top_p * z) lo = mid;
            else hi = mid;
        }
        thr = fmaxf(thr, lo);
    }
    double g = -DBL_MAX;
    if (is && l >= thr && (double)(l - lmax) * (double)it >= -40.5) {
        const uint64_t h = mix64(seed * 0x9E3779B97F4A7C15ull + (uint64_t)r * 0x100000001B3ull + (uint64_t)id);
        const double u = ((double)(h >> 12) + 0.5) * (1.0 / 4503599627370496.0);
        g = (double)(l - lmax) * (double)it - log(-log(u));
    }
    bargmax_d(g, g == -DBL_MAX ? amax : id, &s_bvd, &s_bi);
    __threadfence_system();
    if (threadIdx.x == 0) out_tok[r] = s_bi;
}

// logprobs: one block per row; the results stay in this module's own buffer (no allocation in the model's VRAM plan)
__device__ TokLogprob g_lp[LP_ROWS];

__global__ void __launch_bounds__(NT) k_logprob(const float* __restrict__ logits, int V, const int* __restrict__ chosen,
                                                int k) {
    const int r = blockIdx.x;
    const float* l = logits + (size_t)r * V;
    __shared__ float s_bv;
    __shared__ int s_bi;
    float mv = -FLT_MAX;
    for (int i = threadIdx.x; i < V; i += NT) mv = fmaxf(mv, l[i]);
    const float lmax = bred(mv, true);
    float se = 0.f;
    for (int i = threadIdx.x; i < V; i += NT) se += expf(l[i] - lmax);
    se = bred(se, false);
    const float lse = lmax + logf(se);
    // each thread's k best (value descending, then index ascending: a thread sees its indices in increasing order, so an
    // equal value never displaces an earlier one), then k rounds of a block argmax over the threads' heads
    float tv[LP_TOP];
    int ti[LP_TOP];
    int n = 0;
    if (k > 0)
        for (int i = threadIdx.x; i < V; i += NT) {
            const float v = l[i];
            if (n == k && !(v > tv[k - 1])) continue;
            int j = n < k ? n++ : k - 1;
            while (j > 0 && tv[j - 1] < v) {
                tv[j] = tv[j - 1];
                ti[j] = ti[j - 1];
                --j;
            }
            tv[j] = v;
            ti[j] = i;
        }
    int h = 0;
    for (int j = 0; j < k; ++j) {
        bargmax(h < n ? tv[h] : -FLT_MAX, h < n ? ti[h] : 0x7fffffff, &s_bv, &s_bi);
        if (h < n && ti[h] == s_bi) ++h;
        if (threadIdx.x == 0) {
            g_lp[r].top[j] = s_bi;
            g_lp[r].top_lp[j] = s_bv - lse;
        }
    }
    if (threadIdx.x == 0) {
        const int t = chosen[r];
        g_lp[r].tok = t;
        g_lp[r].lp = (t >= 0 && t < V) ? l[t] - lse : 0.f;
        g_lp[r].n_top = k;
    }
}

// constrained output: the allowed tokens of the row being drawn again (one row at a time, so one buffer)
__device__ uint32_t g_mask[MASK_MAX_V / 32];

__device__ __forceinline__ bool allowed(int i) { return (g_mask[i >> 5] >> (i & 31)) & 1; }

// k_sample's cut on the logit (keep l >= the result), the same arithmetic, over every token (masked false) or over the
// allowed ones only; lmax is the largest logit of the same set
__device__ float cut(const float* __restrict__ l, int V, const SampleParams& sp, float lmax, bool masked) {
    const float it = 1.0f / sp.temp;
    float thr = -FLT_MAX;
    if (sp.top_k > 0 && sp.top_k < V) {
        float lo = -FLT_MAX, hi = lmax;
        float mn = FLT_MAX;
        for (int i = threadIdx.x; i < V; i += NT)
            if (!masked || allowed(i)) mn = fminf(mn, l[i]);
        lo = -bred(-mn, true);
        for (int itn = 0; itn < 40; ++itn) {
            const float mid = 0.5f * (lo + hi);
            int c = 0;
            for (int i = threadIdx.x; i < V; i += NT) c += l[i] >= mid && (!masked || allowed(i));
            c = bred_count(c);
            if (c >= sp.top_k) lo = mid;
            else hi = mid;
        }
        thr = lo;
    }
    if (sp.min_p > 0.f) thr = fmaxf(thr, lmax + sp.temp * logf(sp.min_p));
    if (sp.top_p < 1.f) {
        float z = 0.f;
        for (int i = threadIdx.x; i < V; i += NT)
            if (l[i] >= thr && (!masked || allowed(i))) z += expf((l[i] - lmax) * it);
        z = bred(z, false);
        float lo = thr == -FLT_MAX ? lmax - 80.f * sp.temp : thr, hi = lmax;
        for (int itn = 0; itn < 40; ++itn) {
            const float mid = 0.5f * (lo + hi);
            float m = 0.f;
            for (int i = threadIdx.x; i < V; i += NT)
                if (l[i] >= mid && l[i] >= thr && (!masked || allowed(i))) m += expf((l[i] - lmax) * it);
            m = bred(m, false);
            if (m >= sp.top_p * z) lo = mid;
            else hi = mid;
        }
        thr = fmaxf(thr, lo);
    }
    return thr;
}

__global__ void __launch_bounds__(NT) k_sample_masked(const float* __restrict__ logits, int V, SampleParams sp, uint64_t seed,
                                                      int r, int* __restrict__ out_tok) {
    const float* l = logits + (size_t)r * V;
    __shared__ float s_bv;
    __shared__ double s_bvd;
    __shared__ int s_bi;
    float mv = -FLT_MAX;
    for (int i = threadIdx.x; i < V; i += NT) mv = fmaxf(mv, l[i]);
    const float lmax = bred(mv, true);
    // the best allowed token (the greedy answer, and the reference of the fallback)
    float av = -FLT_MAX;
    int ai = 0x7fffffff;
    for (int i = threadIdx.x; i < V; i += NT)
        if (allowed(i) && l[i] > av) {
            av = l[i];
            ai = i;
        }
    bargmax(av, ai, &s_bv, &s_bi);
    const float amax = s_bv;
    const int aidx = s_bi;
    if (aidx == 0x7fffffff || sp.temp <= 0.f) {  // nothing allowed (-1), or greedy
        if (threadIdx.x == 0) out_tok[r] = aidx == 0x7fffffff ? -1 : aidx;
        return;
    }
    float thr = cut(l, V, sp, lmax, false);
    float kv = -FLT_MAX;  // the best allowed token the cut keeps
    for (int i = threadIdx.x; i < V; i += NT)
        if (allowed(i) && l[i] >= thr) kv = fmaxf(kv, l[i]);
    kv = bred(kv, true);
    float ref = lmax;  // the noise is added to l - ref, as in k_sample, so the same tokens compare the same way
    if (kv == -FLT_MAX) {
        thr = cut(l, V, sp, amax, true);  // nothing allowed survives the cut: the cut again, over the allowed tokens
        kv = amax;
        ref = amax;
    }
    double bv = -DBL_MAX;
    int bi = aidx;
    const double itd = (double)(1.0f / sp.temp);
    for (int i = threadIdx.x; i < V; i += NT) {
        if (!allowed(i) || l[i] < thr || (double)(l[i] - kv) * itd < -40.5) continue;
        const uint64_t h = mix64(seed * 0x9E3779B97F4A7C15ull + (uint64_t)r * 0x100000001B3ull + (uint64_t)i);
        const double u = ((double)(h >> 12) + 0.5) * (1.0 / 4503599627370496.0);
        const double g = (double)(l[i] - ref) * itd - log(-log(u));
        if (g > bv) {
            bv = g;
            bi = i;
        }
    }
    bargmax_d(bv, bi, &s_bvd, &s_bi);
    if (threadIdx.x == 0) out_tok[r] = s_bi;
}

}  // namespace

int sample_row_masked(const float* logits, int row, int V, const SampleParams& sp, uint64_t seed, const uint32_t* mask,
                      int* out_tok, int* host_tok, cudaStream_t st) {
    if (V > MASK_MAX_V) throw std::runtime_error("the vocabulary is too large for constrained output");
    CK(cudaMemcpyToSymbolAsync(g_mask, mask, (size_t)(V + 31) / 32 * 4, 0, cudaMemcpyHostToDevice, st));
    k_sample_masked<<<1, NT, 0, st>>>(logits, V, sp, seed, row, out_tok);
    CK(cudaMemcpyAsync(host_tok + row, out_tok + row, sizeof(int), cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    return host_tok[row];
}

void logprob_rows(const float* logits, int rows, int V, const int* chosen, int k, TokLogprob* out_host, cudaStream_t st) {
    rows = rows < LP_ROWS ? rows : LP_ROWS;
    k = k < 0 ? 0 : (k > LP_TOP ? LP_TOP : k);
    k_logprob<<<rows, NT, 0, st>>>(logits, V, chosen, k);
    CK(cudaMemcpyFromSymbolAsync(out_host, g_lp, rows * sizeof(TokLogprob), 0, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
}

__global__ void k_penalize(float* logits, int rows, int V, RowPen p) {
    const int r = threadIdx.x;
    if (r < rows && p.tok[r] >= 0 && p.tok[r] < V) logits[(size_t)r * V + p.tok[r]] -= p.val[r];
}

void penalize_rows(float* logits, int rows, int V, const RowPen& p, cudaStream_t st) {
    k_penalize<<<1, 32, 0, st>>>(logits, rows, V, p);
}

__global__ void k_adjust(float* __restrict__ logits, int rows, int V, const AdjEntry* __restrict__ list, AdjPar p) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < p.n; i += gridDim.x * blockDim.x) {
        const AdjEntry e = list[i];
        if (e.tok < 0 || e.tok >= V) continue;
        const bool control = e.flags & ADJ_CONTROL;
        int count = e.count;  // and the drafts before row r
        for (int r = 0; r < rows; ++r) {
            if (r > 0 && p.d[r - 1] == e.tok) ++count;
            float x = logits[(size_t)r * V + e.tok];
            const float x0 = x;
            if (!control) {
                if (p.repetition != 1.f && (count || (e.flags & ADJ_PROMPT))) x = x > 0.f ? x / p.repetition : x * p.repetition;
                if (count) x -= count * p.frequency + p.presence;
            }
            x += e.bias;
            if (x != x0) logits[(size_t)r * V + e.tok] = x;
        }
    }
}

void adjust_rows(float* logits, int rows, int V, const AdjEntry* e, const AdjPar& p, cudaStream_t st) {
    if (p.n > 0) k_adjust<<<std::min((p.n + 255) / 256, 448), 256, 0, st>>>(logits, rows, V, e, p);
}

void draw_draft(const float* logits, int V, const int* map, const DraftDraw& dd, int* out_tok, float* out_p, cudaStream_t st) {
    k_draw_draft<<<1, NT, 0, st>>>(logits, V, map, dd, out_tok, out_p);
    CK(cudaGetLastError());
}

void sample_rows(const float* logits, int rows, int V, const SampleParams& sp, uint64_t seed, int* out_tok,
                 float* out_p, cudaStream_t st) {
    k_sample<<<rows, NT, 0, st>>>(logits, V, sp, seed, out_tok, out_p);
}

void best_rows(const float* logits, int rows, int V, int a, int m, float* best, cudaStream_t st, unsigned long long* words, unsigned tag, bool one) {
    if ((m + BEST_SEC - 1) / BEST_SEC > 17 * NT) throw std::runtime_error("best_rows: too many columns");
    k_best<<<rows * BEST_SEC, NT, 0, st>>>(logits, V, a, m, best, words, tag, one);
}
void sample_best(const float* mine, const float* other, int rows, const SampleParams& sp, uint64_t seed, int* out_tok, float* out_p, cudaStream_t st, const unsigned long long* words, unsigned tag) {
    k_sample_best<<<rows, NT, 0, st>>>(mine, other, sp, seed, out_tok, out_p, words, tag);
}

}  // namespace neo
