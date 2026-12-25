// Project Neo test: which part of the expert halves' kernel (kq.cuh, gate/up) its time goes to: copies of it with one part left out.
#include "../src/dequant.cuh"
#include "../src/dot.cuh"
#include "../src/gemm.h"
#include "../src/ops.h"
#include "../src/qtypes.h"
#include "../src/scratch.h"
#include "../src/util.h"
#include "../src/q8l.cuh"
#include "../src/ls.cuh"
#include <cstdio>
#include <vector>
namespace neo {
namespace {
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }
#include "../src/kq.cuh"
// MODE bits: 1 only the first unit's weights are read; 2 activations not from shared memory; 4 no products; 8 no barriers in the rounds
template <int T, int MODE>
__global__ void __launch_bounds__(KQ_NW * 32, 3) k_lab(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu, size_t rb, int M,
                                                       const float* __restrict__ x, const int* __restrict__ ids, float* __restrict__ h) {
    constexpr int NG = kq_ng<T>(), NV = KQ_NW / 2;
    __shared__ float4 xsh[16 * 32];
    __shared__ float smax[KQ_NW], sum[KQ_NW];
    const int t = blockIdx.y, lane = threadIdx.x & 31, wi = threadIdx.x >> 5, N = 8 * M;
    const uint8_t* W = (wi & 1 ? Wu : Wg) + (size_t)(lane / 4) * sb_bytes<T>();
    KqRaw<T> rw;
    auto fetch = [&](int u) { kq_load<T>(W + ((size_t)ids[t * 8 + u / M] * M + u % M) * rb, lane % 4, rw); };
    int u = (wi >> 1) * gridDim.x + blockIdx.x;
    if (u < N) fetch(u);
    float back, sx[NG];
    kq_stage(x + (size_t)t * 2048, xsh, smax, back);
    kq_sums<NG>(xsh, lane, sx);
    const float4 xc = xsh[lane];
    for (int first = blockIdx.x; first < N; first += NV * gridDim.x) {
        const int cur = u;
        if (cur < N) {
            float v;
            if (MODE & 4) {
                v = __uint_as_float(rw.q[0].x ^ rw.q[0].y ^ rw.q[0].z ^ rw.q[0].w ^ rw.q[1].x ^ rw.q[1].y ^ rw.q[1].z ^ rw.q[1].w ^ rw.s.x ^ rw.s.y ^ rw.s.z ^ rw.s.w);
            } else if (MODE & 2) v = kq_slice<T>(rw, lane % 4, [&](int) { return xc; }, sx);
            else v = kq_slice<T>(rw, lane % 4, [&](int j) { return xsh[j * 32 + lane]; }, sx);
            u += NV * gridDim.x;
            if (MODE & 1) rw.q[0].x ^= 1, rw.q[1].y ^= 1;
            else if (u < N) fetch(u);
#pragma unroll
            for (int k = 1; k < 32; k <<= 1) v += __shfl_xor_sync(0xffffffffu, v, k);
            if (lane == 0) sum[wi] = v * back;
        }
        if (!(MODE & 8)) __syncthreads();
        if (lane == 0 && !(wi & 1) && cur < N) h[(size_t)t * N + cur] = silu(sum[wi]) * sum[wi + 1];
        if (!(MODE & 8)) __syncthreads();
    }
}
}  // namespace
}  // namespace neo
using namespace neo;
int main() {
    const int L = 40, M = 256;
    const size_t rb = 8 * 144, gb = (size_t)256 * 2048 * 224;
    uint8_t* W;
    CK(cudaMalloc(&W, 2 * gb * L)); CK(cudaMemset(W, 0x11, 2 * gb * L));
    float *x, *h; int* ids;
    CK(cudaMalloc(&x, 8 * 2048 * 4)); CK(cudaMemset(x, 0, 8 * 2048 * 4)); CK(cudaMalloc(&h, 16 * 2048 * 4)); CK(cudaMalloc(&ids, L * 64 * 4));
    std::vector<int> v(L * 64);
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    auto run = [&](const char* nm, auto f) {
        printf("%-34s", nm);
        for (int bl : {112, 56, 168, 28})
            for (int T : {1, 3}) {
                float best = 1e9;
                for (int r = 0; r < 60; ++r) {
                    for (auto& i : v) i = rand() % 256;
                    CK(cudaMemcpy(ids, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
                    CK(cudaEventRecord(a));
                    for (int l = 0; l < L; ++l) f(W + 2 * gb * l, W + 2 * gb * l + gb, ids + 64 * l, dim3(bl, T));
                    CK(cudaEventRecord(b)); CK(cudaDeviceSynchronize());
                    float ms; CK(cudaEventElapsedTime(&ms, a, b)); best = std::min(best, ms);
                }
                printf(" %6.1f", best * 1000 / L);
            }
        printf("\n");
    };
#define R(nm, m) run(nm, [&](uint8_t* g, uint8_t* u, int* id, dim3 gr) { k_lab<T_Q4_K, m><<<gr, KQ_NW * 32>>>(g, u, rb, M, x, id, h); })
    printf("us; blocks a token, tokens:          112,1  112,3  56,1   56,3   168,1  168,3  28,1   28,3\n");
    R("warm-up", 0); R("gate/up as it is", 0);
    run("gate/up 3", [&](uint8_t* g, uint8_t* u, int* id, dim3 gr) { k_kq_gu3<T_Q4_K, 2><<<gr, KQ_NW * 32>>>(g, u, x, id, h); });
    run("gate/up 3, Q5", [&](uint8_t* g, uint8_t* u, int* id, dim3 gr) { k_kq_gu3<T_Q5_K, 2><<<gr, KQ_NW * 32>>>(g, u, x, id, h); });
    run("gate/up as it is, Q5", [&](uint8_t* g, uint8_t* u, int* id, dim3 gr) { k_kq_gu<T_Q5_K><<<gr, KQ_NW * 32>>>(g, u, 1408, 256, x, id, h); });
    float *w, *y; CK(cudaMalloc(&w, 64 * 4)); CK(cudaMalloc(&y, 8 * 2048 * 4)); CK(cudaMemset(w, 0, 256)); CK(cudaMemset(h, 0, 16 * 2048 * 4));
    run("down as it is (Q6)", [&](uint8_t* g, uint8_t* u, int* id, dim3 gr) { k_kq_dn<T_Q6_K><<<gr, KQ_NW * 32>>>(g, 224, 2048, h, id, w, y); });
    run("down 3 (Q6)", [&](uint8_t* g, uint8_t* u, int* id, dim3 gr) { k_kq_dn3<T_Q6_K><<<gr, KQ_NW * 32>>>(g, h, id, w, y); });
}
