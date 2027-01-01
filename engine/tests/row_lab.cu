// row_lab: the loop in which a mixer's launch multiplies the matrix behind it (6,176 or 4,608 rows of 2,048 8-bit weights, one block an SM, 20 warps), in several forms: us a launch, difference
// from the first form
#include <cstdint>
#include <cstdio>
#include "warm.h"
#include <cmath>
#include <algorithm>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }
#include "../src/dequant.cuh"
#include "../src/dot.cuh"
#include "../src/q8l.cuh"
#include "../src/hctail.cuh"
#include "../src/hctail2.cuh"
#include "../src/mix.cuh"
using namespace neo;
using namespace neo::hct;
constexpr int RB = 2176;
__device__ __forceinline__ uint32_t here(uint32_t v, uint32_t z) {  // stands until v has come; gives 0 (z: 0, which the compiler does not know)
    uint32_t r;
    asm volatile("and.b32 %0, %1, %2;" : "=r"(r) : "r"(v), "r"(z));
    return r;
}
template <int NP>
struct Acc {
    float v[2][NP];
};
struct U2 {
    uint4 q[2];
    uint32_t d[2];
};
// V 0: the mixer's loop (a warp has two whole rows in turn on their way), sums by the block's memory; 1: with the parts of a row at fixed distances
// 2: rows in pairs, a quarter of both at a time, the next quarter asked for when one has come; fp16 products; the pair reads x once. 3: the same with fp32 products and the converter
template <int NT, int V, int W>
__global__ void __launch_bounds__(W * 32, 1) k_rows(const uint8_t* __restrict__ M, int nr, const float* __restrict__ x, float* __restrict__ y, uint32_t zero, bool load) {
    constexpr int NP = sw_np1<NT>();
    __shared__ __align__(16) uint4 xq[V == 3 ? 1 : NT][4][64];
    __shared__ __align__(16) float4 xf[V == 3 ? NT : 1][512];
    __shared__ float xi[NT][4][2], val[NT][112];
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5, b = blockIdx.x, hf = lane >> 4, f0 = b * nr / 56, nf = (b + 1) * nr / 56 - f0;
    if (V == 3) {
        for (int i = tid; i < NT * 512; i += W * 32) xf[i >> 9][(i & 384) + (i & 3) * 32 + ((i & 127) >> 2)] = ((const float4*)x)[(i >> 9) * 512 + (i & 511)];  // [quarter][values 4 j .. of a lane's 16][lane]
    } else
#pragma unroll 1
        for (int u = wi; u < 4 * NT; u += W) {
            const int c = u >> 2, k = u & 3;
            const float* const p = x + (size_t)c * 2048 + 512 * k + 8 * lane;
            const float4 x0 = *(const float4*)p, x1 = *(const float4*)(p + 4), x2 = *(const float4*)(p + 256), x3 = *(const float4*)(p + 260);
            float back;
            const int at = ((lane & 1) << 5) + (lane >> 1);
            xq[c][k][at] = q8l_xh(x0, x1, back);
            if (lane == 0) xi[c][k][0] = back;
            xq[c][k][at + 16] = q8l_xh(x2, x3, back);
            if (lane == 0) xi[c][k][1] = back;
        }
    __syncthreads();
    if constexpr (V < 2) {
        Row n0, n1;
        const unsigned at_q = (lane >> 4) * 272 + 16 * (lane & 15), at_d = (lane >> 4) * 272 + 256 + 2 * ((lane & 15) >> 1);
        auto ask = [&](int i, Row& o) {
            const bool is = i < nf && load;
            const uint8_t* const p = M + (size_t)(f0 + i) * RB;
            if (V == 0)
#pragma unroll
                for (int k = 0; k < 4; ++k) q8l_load(p, k, lane, o.q[k], is);
            else {
                const uint8_t *const q = p + at_q, *const d = p + at_d;
#define A(k) o.q[k].d = q8l_ld16_if<544 * k>(d, is), o.q[k].q = q8l_ld128_if<544 * k>(q, is);
                A(0) A(1) A(2) A(3)
#undef A
            }
        };
        auto one = [&](const Row& o, int i) {
            float q[NP];
#pragma unroll
            for (int c = 0; c < NP; ++c) q[c] = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                half2 f[8];
                q8l_h2(o.q[k].q, f);
                const float d = __half2float(__ushort_as_half((unsigned short)o.q[k].d));
#pragma unroll
                for (int c = 0; c < NT; ++c) q[c] += q8l_dot_h(f, xq[c][k][lane], xq[c][k][32 + lane]) * (d * xi[c][k][hf]);
            }
            const float v = sw_sum<NP>(q, lane);
            const int c = lane / (32 / NP);
            if (lane % (32 / NP) == 0 && c < NT && i < nf) val[c][i] = v;
        };
        ask(wi, n0);
#pragma unroll 1
        for (int i = wi; i < nf; i += 2 * W) {
            ask(i + W, n1);
            one(n0, i);
            ask(i + 2 * W, n0);
            one(n1, i + W);
        }
        __syncthreads();
        if (tid < nf)
#pragma unroll
            for (int c = 0; c < NT; ++c) y[(size_t)c * nr + f0 + tid] = val[c][tid];
    } else if constexpr (V == 4 || V == 5) {
        // two whole rows on hand; a quarter of both is multiplied and its registers filled with the next pair's. V 5: unconditional loads as long as there is a next pair, so the compiler can count
        U2 u[4];
        const unsigned at_q = hf * 272 + 16 * (lane & 15), at_d = hf * 272 + 256 + 2 * ((lane & 15) >> 1);
        auto ask = [&](auto kk, int i, bool is) {
            constexpr int k = decltype(kk)::value;
            const uint8_t* const p = M + (unsigned)(f0 + i) * (unsigned)RB;
            is &= load;
            const bool two = is && i + 1 < nf;
            u[k].q[0] = q8l_ld128_if<544 * k>(p + at_q, is), u[k].d[0] = q8l_ld16_if<544 * k>(p + at_d, is);
            u[k].q[1] = q8l_ld128_if<544 * k + RB>(p + at_q, two), u[k].d[1] = q8l_ld16_if<544 * k + RB>(p + at_d, two);
        };
        auto part = [&](auto kk, Acc<NP>& a) {
            constexpr int k = decltype(kk)::value;
            half2 f[2][8];
            float d[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) q8l_h2(u[k].q[r], f[r]), d[r] = __half2float(__ushort_as_half((unsigned short)u[k].d[r]));
#pragma unroll
            for (int c = 0; c < NT; ++c) {
                const uint4 xa = xq[c][k][lane], xb = xq[c][k][32 + lane];
                const float s = xi[c][k][hf];
#pragma unroll
                for (int r = 0; r < 2; ++r) a.v[r][c] = fmaf(q8l_dot_h(f[r], xa, xb) * s, d[r], a.v[r][c]);
            }
        };
        const std::integral_constant<int, 0> c0; const std::integral_constant<int, 1> c1; const std::integral_constant<int, 2> c2; const std::integral_constant<int, 3> c3;
        const bool any = 2 * wi < nf;
        ask(c0, 2 * wi, any), ask(c1, 2 * wi, any), ask(c2, 2 * wi, any), ask(c3, 2 * wi, any);
#pragma unroll 1
        for (int i = 2 * wi; i < nf; i += 2 * W) {
            Acc<NP> a;
#pragma unroll
            for (int r = 0; r < 2; ++r)
#pragma unroll
                for (int c = 0; c < NP; ++c) a.v[r][c] = 0.f;
            const int n = i + 2 * W;
            const bool more = n < nf;
            part(c0, a), ask(c0, n, more);
            part(c1, a), ask(c1, n, more);
            part(c2, a), ask(c2, n, more);
            part(c3, a), ask(c3, n, more);
            rs_stage<NP, 16>(*reinterpret_cast<float(*)[2 * NP]>(&a.v[0][0]), lane);  // the sums of both rows spread over the warp together
            float v = a.v[0][0];
#pragma unroll
            for (int o = 8 / NP; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            const int per = 16 / NP, it = lane / per, r = it / NP, c = it % NP;
            if (lane % per == 0 && c < NT && i + r < nf) y[(size_t)c * nr + f0 + i + r] = v;
        }
    } else {
        U2 A, B;
        const unsigned at_q = hf * 272 + 16 * (lane & 15), at_d = hf * 272 + 256 + 2 * ((lane & 15) >> 1);
        auto ask = [&](auto kk, int i, U2& u, uint32_t z, bool more) {  // a quarter of the pair at row i
            constexpr int k = decltype(kk)::value;
            const uint8_t* const p = M + (unsigned)(f0 + i) * (unsigned)RB + z;
            more &= load;
            const bool two = more && i + 1 < nf;
            u.q[0] = q8l_ld128_if<544 * k>(p + at_q, more), u.d[0] = q8l_ld16_if<544 * k>(p + at_d, more);
            u.q[1] = q8l_ld128_if<544 * k + RB>(p + at_q, two), u.d[1] = q8l_ld16_if<544 * k + RB>(p + at_d, two);
        };
        auto part = [&](auto kk, const U2& u, uint32_t z, Acc<NP>& a) {
            constexpr int k = decltype(kk)::value;
            if constexpr (V == 2) {
                half2 f[2][8];
                float d[2];
#pragma unroll
                for (int r = 0; r < 2; ++r) q8l_h2(u.q[r], f[r]), d[r] = __half2float(__ushort_as_half((unsigned short)u.d[r]));
#pragma unroll
                for (int c = 0; c < NT; ++c) {
                    const uint4 xa = xq[c][k][lane + z], xb = xq[c][k][32 + lane + z];
                    const float s = xi[c][k][hf];
#pragma unroll
                    for (int r = 0; r < 2; ++r) a.v[r][c] = fmaf(q8l_dot_h(f[r], xa, xb) * s, d[r], a.v[r][c]);
                }
            } else {
                float t[2][NT];
#pragma unroll
                for (int r = 0; r < 2; ++r)
#pragma unroll
                    for (int c = 0; c < NT; ++c) t[r][c] = 0.f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float w[2][4];
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        uint32_t v;
                        asm volatile("mov.b32 %0, %1;" : "=r"(v) : "r"(j == 0 ? u.q[r].x : j == 1 ? u.q[r].y : j == 2 ? u.q[r].z : u.q[r].w));
                        w[r][0] = sw_i2f<0>(v), w[r][1] = sw_i2f<1>(v), w[r][2] = sw_i2f<2>(v), w[r][3] = sw_i2f<3>(v);
                    }
#pragma unroll
                    for (int c = 0; c < NT; ++c) {
                        const float4 z4 = xf[c][128 * k + 32 * j + lane + z];
#pragma unroll
                        for (int r = 0; r < 2; ++r) t[r][c] = fmaf(w[r][3], z4.w, fmaf(w[r][2], z4.z, fmaf(w[r][1], z4.y, fmaf(w[r][0], z4.x, t[r][c]))));
                    }
                }
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const float d = __half2float(__ushort_as_half((unsigned short)u.d[r]));
#pragma unroll
                    for (int c = 0; c < NT; ++c) a.v[r][c] = fmaf(t[r][c], d, a.v[r][c]);
                }
            }
        };
        const std::integral_constant<int, 0> c0; const std::integral_constant<int, 1> c1; const std::integral_constant<int, 2> c2; const std::integral_constant<int, 3> c3;
        ask(c0, 2 * wi, A, 0, 2 * wi < nf);
#define COME(u) here(u.q[0].x | u.q[1].x | u.d[0] | u.d[1], zero)
#pragma unroll 1
        for (int i = 2 * wi; i < nf; i += 2 * W) {
            Acc<NP> a;
#pragma unroll
            for (int r = 0; r < 2; ++r)
#pragma unroll
                for (int c = 0; c < NP; ++c) a.v[r][c] = 0.f;
            uint32_t z = COME(A);
            ask(c1, i, B, z, true), part(c0, A, z, a);
            z = COME(B);
            ask(c2, i, A, z, true), part(c1, B, z, a);
            z = COME(A);
            ask(c3, i, B, z, true), part(c2, A, z, a);
            z = COME(B);
            ask(c0, i + 2 * W, A, z, i + 2 * W < nf), part(c3, B, z, a);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const float v = sw_sum<NP>(a.v[r], lane);
                const int c = lane / (32 / NP);
                if (lane % (32 / NP) == 0 && c < NT && i + r < nf) y[(size_t)c * nr + f0 + i + r] = v;
            }
        }
    }
}
int main() {
    warm_up();
    const int nr = 6176; uint8_t* q; float *x, *y; const size_t bytes = (size_t)nr * RB;
    std::vector<uint8_t> h(bytes); std::vector<float> hx(8 * 2048); unsigned s = 1; auto rnd = [&] { return s = s * 1664525u + 1013904223u, s >> 8; };
    for (int r = 0; r < nr; ++r) for (int b = 0; b < 8; ++b) { uint8_t* p = &h[(size_t)r * RB + b * 272]; for (int i = 0; i < 256; ++i) p[i] = (uint8_t)(int8_t)((int)(rnd() % 61) - 30); for (int i = 0; i < 8; ++i) ((unsigned short*)(p + 256))[i] = 0x1800 + rnd() % 512; }
    for (auto& v : hx) v = ((int)(rnd() % 2001) - 1000) * 1e-3f;
    cudaMalloc(&q, bytes * 12), cudaMalloc(&x, hx.size() * 4), cudaMalloc(&y, 8 * nr * 4); for (int i = 0; i < 12; ++i) cudaMemcpy(q + i * bytes, h.data(), bytes, cudaMemcpyHostToDevice); cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
    cudaEvent_t a, b; cudaEventCreate(&a), cudaEventCreate(&b); std::vector<float> ref;
    auto go = [&](const char* name, int NT, auto f) {
        float only = 0;
        for (int load : {0, 1}) {
        std::vector<float> v; cudaMemset(y, 0, 8 * nr * 4);
        for (int r = 0; r < 72; ++r) { cudaEventRecord(a); f(q + bytes * (r % 12), load != 0); cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b); if (r >= 24) v.push_back(ms * 1000); }
        std::sort(v.begin(), v.end()); if (!load) { only = v[v.size() / 2]; continue; } std::vector<float> o((size_t)NT * nr); cudaMemcpy(o.data(), y, o.size() * 4, cudaMemcpyDeviceToHost); if (*name == '0') ref = o;
        double d = 0, n = 0; for (size_t i = 0; i < o.size(); ++i) d += (o[i] - ref[i]) * (double)(o[i] - ref[i]), n += ref[i] * (double)ref[i];
        printf("%d tokens, %-44s %6.1f us, without loads %6.1f   off by %.1e\n", NT, name, v[v.size() / 2], only, std::sqrt(d / n)); cudaError_t e = cudaGetLastError(); if (e) printf("error %s\n", cudaGetErrorString(e)); }
    };
#define G(N, V, W, name) go(name, N, [&](const uint8_t* p, bool load) { k_rows<N, V, W><<<56, W * 32>>>(p, nr, x, y, 0u, load); });
#define ALL(N) G(N, 0, 20, "0 as in the mixer") G(N, 1, 20, "1 fixed distances") G(N, 2, 20, "2 pairs by quarters, fp16") G(N, 4, 20, "4 two rows on hand, refilled by quarters")
    ALL(1) ALL(2) ALL(3) ALL(4)
}
