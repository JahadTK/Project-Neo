// Project Neo test: which part of the grouped expert kernels (kqwin.cuh) their time goes to. KWL bits: 1 weights read once a job,
// 2 no products, 4 activations not staged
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
#include "../src/kqwin.cuh"
template <int T, int NC, int L>
__global__ void __launch_bounds__(KW_NW * 32, 1) k_dnl(const uint8_t* __restrict__ Wd, const float* __restrict__ h, const int* __restrict__ order,
                                                       const GTile* __restrict__ tiles, const int* __restrict__ ntiles, float* __restrict__ yp) {
    __shared__ uint4 xs[KW_C][32];
    __shared__ float xi[KW_C][1], sx[KW_C][16];
    __shared__ int pr[KW_C];
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5, jobs = *ntiles * KW_PARTS;
    constexpr int M = 2048, RP = M / KW_PARTS, NU = RP / (8 * KW_NW);
    for (int j = blockIdx.x; j < jobs; j += gridDim.x) {
        const GTile tl = tiles[j / KW_PARTS];
        const int r0 = (j % KW_PARTS) * RP + 8 * wi + (lane >> 2);
        KqRaw<T> rw;
        auto fetch = [&](int r) { kq_load<T>(Wd + (size_t)(uint32_t)(tl.e * M + r) * kq_rb_dn<T>(), lane & 3, rw); };
        fetch(r0);
        if (!(L & 4)) {
        if (threadIdx.x < tl.cnt) pr[threadIdx.x] = order[tl.start + threadIdx.x];
        __syncthreads();
        if (wi < tl.cnt) kw_stage<T>(h + (size_t)pr[wi] * KQ_M, lane, wi, 0, xs, xi, sx);
        __syncthreads();
        }
        for (int i = 0; i < NU; ++i) {
            const int r = r0 + i * 8 * KW_NW;
            float a[NC];
            const KqRaw<T> cur = rw;
            if (L & 1) rw.q[0].x ^= i, rw.q[1].y += i;
            else fetch(i + 1 < NU ? r + 8 * KW_NW : r);
            if (L & 2) for (int c = 0; c < NC; ++c) a[c] = __uint_as_float(cur.q[0].x ^ cur.q[1].y ^ cur.q[0].z ^ cur.q[1].w ^ cur.q[0].y ^ cur.q[1].x ^ cur.h[0].x ^ cur.s.x);
            else kw_slice<T, NC>(cur, lane & 3, 8 * (lane & 3), xs, xi, sx, a);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float v = a[c];
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                if (!(lane & 3) && c < tl.cnt) yp[(size_t)pr[c] * M + r] = v;
            }
        }
        __syncthreads();
    }
}
}  // namespace
}  // namespace neo
using namespace neo;
int main() {
    const int L = 40, NT = 75;
    const size_t gb = (size_t)256 * 2048 * 224 * 3 / 2;
    uint8_t* W; CK(cudaMalloc(&W, gb * L)); CK(cudaMemset(W, 0x11, gb * L));
    float *h, *y; int *order, *nt; GTile* tiles;
    CK(cudaMalloc(&h, 128 * 2048 * 4)); CK(cudaMemset(h, 0, 128 * 2048 * 4)); CK(cudaMalloc(&y, 128 * 2048 * 4)); CK(cudaMalloc(&order, 512)); CK(cudaMalloc(&nt, 4)); CK(cudaMalloc(&tiles, L * 128 * sizeof(GTile)));
    std::vector<int> o(128); for (int i = 0; i < 128; ++i) o[i] = i;
    CK(cudaMemcpy(order, o.data(), 512, cudaMemcpyHostToDevice)); CK(cudaMemcpy(nt, &NT, 4, cudaMemcpyHostToDevice));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    auto run = [&](const char* nm, int cnt, auto f) {
        float best = 1e9;
        for (int r = 0; r < 60; ++r) {
            std::vector<GTile> v(L * 128); for (int i = 0; i < L * 128; ++i) v[i] = GTile{rand() % 256, (i % 128) % 60, cnt};
            CK(cudaMemcpy(tiles, v.data(), v.size() * sizeof(GTile), cudaMemcpyHostToDevice));
            CK(cudaEventRecord(a)); for (int l = 0; l < L; ++l) f(W + gb * l, tiles + 128 * l); CK(cudaEventRecord(b)); CK(cudaDeviceSynchronize());
            float ms; CK(cudaEventElapsedTime(&ms, a, b)); best = std::min(best, ms);
        }
        printf("%-44s %6.1f us\n", nm, best * 1000 / L);
    };
#define R(nm, nc, m) run(nm, nc, [&](uint8_t* w, GTile* t) { k_dnl<T_Q6_K, nc, m><<<56, KW_NW * 32>>>(w, h, order, t, nt, y); })
    R("warm-up", 1, 0); R("1 column", 1, 0); R("2 columns", 2, 0); R("4 columns", 4, 0);
    R("1 column, weights read once a job", 1, 1); R("1 column, no products", 1, 2); R("1 column, not staged", 1, 4); R("1 column, no products, not staged", 1, 6);
    R("1 column, nothing", 1, 7);
    run("gate/up, 1 column", 1, [&](uint8_t* w, GTile* t) { k_kw_gu<T_Q4_K><<<56, KW_GW * 32>>>(w, w + (size_t)65536 * 1152, h, order, t, nt, y); });
    run("gate/up, 4 columns", 4, [&](uint8_t* w, GTile* t) { k_kw_gu<T_Q4_K><<<56, KW_GW * 32>>>(w, w + (size_t)65536 * 1152, h, order, t, nt, y); });
    run("gate/up, 2 columns", 2, [&](uint8_t* w, GTile* t) { k_kw_gu<T_Q4_K><<<56, KW_GW * 32>>>(w, w + (size_t)65536 * 1152, h, order, t, nt, y); });
    run("the kernel itself, 1 column", 1, [&](uint8_t* w, GTile* t) { k_kw_dn<T_Q6_K><<<56, KW_NW * 32>>>(w, h, order, t, nt, y); });
}
