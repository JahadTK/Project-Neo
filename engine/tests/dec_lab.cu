// dec_lab: what the arithmetic of the expert kernel's inner loop takes with no memory in the way: a warp decodes a row of 2,048 weights and multiplies it
// for CNT tokens, over and over. V, bits: 1 the activations stay in registers (no shared memory), 2 two independent chains of products a half slice instead
// of one long one, 4 the row is decoded once and for all (no decoding), 8 no products (decoding only). usage: dec_lab
#include "../src/util.h"
#include "../src/gemm.h"
#include "../src/dequant.cuh"
#include "../src/dot.cuh"
#include "../src/q8l.cuh"
#include "../src/ls.cuh"
#include "../src/hctail2.cuh"
#include "../src/mailput.cuh"
#include <cstdio>
namespace neo { namespace {
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }
#include "../src/kq.cuh"
#include "../src/kqwin.cuh"
#include "../src/exone.cuh"
template <int T, int V> __device__ __forceinline__ float dot(const XoRow<T>& w, int e, const uint4 (&xs)[256], const float* xi, const float (&sx)[128], const uint4* reg) {
    float acc = 0.f;
    const float s = xi[e / 32];
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
        half2 t[2];
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const uint4 a = V & 1 ? reg[0] : xs[(4 * hf + 2 * q) * 32 + e / 8], b = V & 1 ? reg[1] : xs[(4 * hf + 2 * q + 1) * 32 + e / 8];
            const uint32_t x[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            t[q] = !(V & 2) && T != T_Q6_K && q ? __hfma2(*(const half2*)&w.f[hf][8 * q], *(const half2*)&x[0], t[0]) : __hmul2(*(const half2*)&w.f[hf][8 * q], *(const half2*)&x[0]);
#pragma unroll
            for (int k = 1; k < 8; ++k) t[q] = __hfma2(*(const half2*)&w.f[hf][8 * q + k], *(const half2*)&x[k], t[q]);
        }
        if constexpr (T == T_Q6_K) {
            const int o = (e >> 1) + 2 * hf;
            acc += (__low2float(t[0]) + __high2float(t[0])) * (w.d[2 * hf] * s) - w.m[2 * hf] * sx[o];
            acc += (__low2float(t[1]) + __high2float(t[1])) * (w.d[2 * hf + 1] * s) - w.m[2 * hf + 1] * sx[o + 1];
        } else {
            if (V & 2) t[1] = __hadd2(t[0], t[1]);
            acc += (__low2float(t[1]) + __high2float(t[1])) * (w.d[hf] * (T == T_Q4_K && hf ? s * 0x1p-4f : s)) - w.m[hf] * sx[(e >> 2) + hf];
        }
    }
    return acc;
}
template <int T, int CNT, int V, int NW> __global__ void __launch_bounds__(NW * 32, 1) k_dec(const uint8_t* W, const uint4* X, int items, float* out) {
    __shared__ uint4 xs[3][256];
    __shared__ float xi[3][8], sx[3][128], vg[NW][3];
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5;
    for (int i = tid; i < 768; i += NW * 32) xs[i >> 8][i & 255] = X[i];
    for (int i = tid; i < 384; i += NW * 32) sx[i >> 7][i & 127] = 1.f + i, xi[i >> 7][i & 7] = 1e-3f * i;
    __syncthreads();
    KqRaw<T> rw;
    kq_load<T>(W + (blockIdx.x * NW + wi) * kq_rb_gu<T>() + (lane >> 2) * sb_bytes<T>(), lane & 3, rw);
    const uint4 reg[2] = {xs[0][lane], xs[1][lane]};
    XoRow<T> r;
    xo_decode<T>(rw, lane & 3, r);
    float sum = 0;
#pragma unroll 1
    for (int i = 0; i < items; ++i) {
        if (!(V & 4)) {
#pragma unroll
            for (auto& q : rw.q) q.x += i, q.y ^= q.x, q.z += i, q.w ^= q.z;  // another row each time, or the compiler decodes it once
            xo_decode<T>(rw, lane & 3, r);
        }
        if (V & 8) {
            uint32_t a = 0;
#pragma unroll
            for (int k = 0; k < 16; ++k) a ^= r.f[0][k] ^ r.f[1][k];
            sum += __uint_as_float(a & 0x3fffffffu) * r.d[0] - r.m[1];
        } else
#pragma unroll 1
            for (int c = 0; c < CNT; ++c) {
                const float v = xo_sum(dot<T, V>(r, 8 * lane, xs[c], xi[c], sx[c], reg));
                if (lane == 0) vg[wi][c] = v;
            }
    }
    if (sum == 12345.f || vg[wi][0] == 12345.f) out[tid] = sum;
}
}}
using namespace neo;
template <int T, int CNT, int V, int NW> void run(const uint8_t* W, const uint4* X, float* out) {
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    float t[2];
    for (int v = 0; v < 2; ++v) {
        const int it = v ? 220 : 20;
        k_dec<T, CNT, V, NW><<<56, NW * 32>>>(W, X, it, out);
        CK(cudaEventRecord(a)); for (int i = 0; i < 100; ++i) k_dec<T, CNT, V, NW><<<56, NW * 32>>>(W, X, it, out); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b)); CK(cudaEventElapsedTime(&t[v], a, b));
    }
    const double us = (t[1] - t[0]) * 1e3 / 100 / 200;  // a round of the loop
    printf("%s %d token%s %2d warps %s%s%s%s: %6.3f us a round, %4.0f issue slots a row and warp, %5.2f a weight\n", T == T_Q4_K ? "Q4_K" : T == T_Q5_K ? "Q5_K" : "Q6_K", CNT, CNT > 1 ? "s," : ", ", NW,
           V & 1 ? "registers " : "", V & 2 ? "two chains " : "", V & 4 ? "no decoding " : "", V & 8 ? "decoding only " : "", us, us * 1328 * 2 / NW, us * 1328 * 2 / NW / 64);
    fflush(stdout);
}
int main() {
    uint8_t* W; uint4* X; float* out;
    CK(cudaMalloc(&W, 4 << 20)); CK(cudaMalloc(&X, 768 * 16)); CK(cudaMalloc(&out, 1 << 16)); CK(cudaMemset(W, 0x35, 4 << 20)); CK(cudaMemset(X, 0x31, 768 * 16));
#define A(T, C, V, N) run<T, C, V, N>(W, X, out);
#define ALL(T) A(T, 1, 0, 20) A(T, 2, 0, 20) A(T, 3, 0, 20) A(T, 1, 8, 20) A(T, 1, 4, 20) A(T, 3, 4, 20) A(T, 3, 5, 20) A(T, 3, 2, 20) A(T, 3, 7, 20)
    ALL(T_Q4_K) ALL(T_Q5_K) ALL(T_Q6_K)
    A(T_Q5_K, 1, 0, 16) A(T_Q5_K, 1, 0, 8) A(T_Q5_K, 1, 0, 4) A(T_Q5_K, 3, 4, 8) A(T_Q5_K, 3, 4, 2)
}
