// Router top-k: the current kernel (k_router_topk in ops.cu) against a candidate-based version that should give the
// same ids and weights bit for bit. nvcc -O3 -arch=sm_60 -ftz=false bench_topk.cu -o bench_topk
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>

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

__global__ void __launch_bounds__(256) k_old(const float* __restrict__ logits, int* __restrict__ ids,
                                             float* __restrict__ w, int n_expert, int n_used) {
    const int t = blockIdx.x, e = threadIdx.x;
    __shared__ float p[256];
    __shared__ float red[8];
    __shared__ float selw[8];
    const float x = logits[(size_t)t * n_expert + e];
    float mx = warp_max(x);
    if ((e & 31) == 0) red[e >> 5] = mx;
    __syncthreads();
    mx = red[0];
    for (int i = 1; i < 8; ++i) mx = fmaxf(mx, red[i]);
    __syncthreads();
    const float ex = expf(x - mx);
    float s = warp_sum(ex);
    if ((e & 31) == 0) red[e >> 5] = s;
    __syncthreads();
    s = red[0];
    for (int i = 1; i < 8; ++i) s += red[i];
    const float pe = ex * (1.0f / s);
    p[e] = pe;
    __syncthreads();
    int rank = 0;
    for (int j = 0; j < 256; ++j) {
        const float q = p[j];
        rank += (q > pe) || (q == pe && j < e);
    }
    if (rank < n_used) {
        selw[rank] = pe;
        ids[t * n_used + rank] = e;
    }
    __syncthreads();
    if (e < n_used) {
        float sum = 0.f;
        for (int k = 0; k < n_used; ++k) sum += selw[k];
        sum = fmaxf(sum, 6.103515625e-5f);
        w[t * n_used + e] = selw[e] / sum;
    }
}

// Same softmax arithmetic; selection in two steps. Each warp ranks its 32 values among themselves (shuffles) and keeps
// its top 8 as candidates; the 64 candidates are ranked among each other. Order: pe descending, then index ascending
// (a strict total order). A value outside its warp's top 8 has 8 better values, so it is not in the top 8, and every
// value better than a top-8 value is a candidate: ranks among the candidates equal the full ranks for the top 8.
__global__ void __launch_bounds__(256) k_new(const float* __restrict__ logits, int* __restrict__ ids,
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

// One warp per token. Lane l holds experts w*32 + l (w = 0..7): the per-warp butterfly sums of the 256-thread kernel
// are reproduced value by value and added in warp order, so the softmax bits match. Selection: 8 rounds of a warp
// argmax under (pe descending, index ascending), round r giving rank r.
__global__ void __launch_bounds__(32) k_w1(const float* __restrict__ logits, int* __restrict__ ids,
                                           float* __restrict__ w, int n_expert, int n_used) {
    const int t = blockIdx.x, lane = threadIdx.x;
    float x[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = logits[(size_t)t * n_expert + i * 32 + lane];
    float m[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) m[i] = x[i];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
#pragma unroll
        for (int i = 0; i < 8; ++i) m[i] = fmaxf(m[i], __shfl_xor_sync(0xffffffffu, m[i], o));
    float mx = m[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) mx = fmaxf(mx, m[i]);
    float ex[8], r[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) r[i] = ex[i] = expf(x[i] - mx);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
#pragma unroll
        for (int i = 0; i < 8; ++i) r[i] += __shfl_xor_sync(0xffffffffu, r[i], o);
    float s = r[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) s += r[i];
    const float inv = 1.0f / s;
    float pe[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) pe[i] = ex[i] * inv;
    float selw = 0.f;
    int sele = 0;
    for (int k = 0; k < n_used; ++k) {
        // lane best: highest pe, lowest index (i ascending = index ascending within the lane)
        float bv = pe[0];
        int bi = lane;
#pragma unroll
        for (int i = 1; i < 8; ++i)
            if (pe[i] > bv) { bv = pe[i]; bi = i * 32 + lane; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float qv = __shfl_xor_sync(0xffffffffu, bv, o);
            const int qi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (qv > bv || (qv == bv && qi < bi)) { bv = qv; bi = qi; }
        }
        if (lane == k) { selw = bv; sele = bi; }
        if ((bi & 31) == lane) {
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if (i == (bi >> 5)) pe[i] = -1.0f;  // removed (pe >= 0)
        }
    }
    float sum = 0.f;
    for (int k = 0; k < n_used; ++k) sum += __shfl_sync(0xffffffffu, selw, k);
    sum = fmaxf(sum, 6.103515625e-5f);
    if (lane < n_used) {
        ids[t * n_used + lane] = sele;
        w[t * n_used + lane] = selw / sum;
    }
}
__global__ void k_spin(float* o) { float a = threadIdx.x; for (int i = 0; i < 2000000; ++i) a = a * 0.999f + 1.f; if (a == 0.f) o[0] = a; }
int main() {
    const int NE = 256, NU = 8, TT = 16, TR = 2000;
    std::vector<float> h((size_t)TT * NE);
    float *dl, *w1, *w2;
    int *i1, *i2;
    cudaMalloc(&dl, h.size() * 4);
    cudaMalloc(&w1, TT * NU * 4); cudaMalloc(&w2, TT * NU * 4);
    cudaMalloc(&i1, TT * NU * 4); cudaMalloc(&i2, TT * NU * 4);
    srand(1);
    long bad = 0;
    for (int trial = 0; trial < TR; ++trial) {
        for (size_t i = 0; i < h.size(); ++i) {
            float v = (rand() / (float)RAND_MAX) * 8.f - 4.f;
            if (trial % 3 == 1) v = (float)(rand() % 6);            // many ties
            if (trial % 3 == 2 && (i % 7 == 0)) v = 3.0f;            // ties at the top
            h[i] = v;
        }
        cudaMemcpy(dl, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
        k_old<<<TT, 256>>>(dl, i1, w1, NE, NU);
        k_w1<<<TT, 32>>>(dl, i2, w2, NE, NU);
        int a[TT * NU], b[TT * NU];
        float fa[TT * NU], fb[TT * NU];
        cudaMemcpy(a, i1, sizeof a, cudaMemcpyDeviceToHost);
        cudaMemcpy(b, i2, sizeof b, cudaMemcpyDeviceToHost);
        cudaMemcpy(fa, w1, sizeof fa, cudaMemcpyDeviceToHost);
        cudaMemcpy(fb, w2, sizeof fb, cudaMemcpyDeviceToHost);
        if (memcmp(a, b, sizeof a) || memcmp(fa, fb, sizeof fa)) ++bad;
    }
    printf("trials %d, mismatches %ld\n", TR, bad);
    k_spin<<<56*4, 256>>>(w1); cudaDeviceSynchronize();
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int which = 0; which < 4; ++which)
        for (int T : {1, 16}) {
            for (int i = 0; i < 100; ++i) if (which == 3) k_w1<<<T, 32>>>(dl, i1, w1, NE, NU); else (which == 2 ? k_empty : which ? k_new : k_old)<<<T, 256>>>(dl, i1, w1, NE, NU);
            cudaEventRecord(e0);
            for (int i = 0; i < 2000; ++i) if (which == 3) k_w1<<<T, 32>>>(dl, i1, w1, NE, NU); else (which == 2 ? k_empty : which ? k_new : k_old)<<<T, 256>>>(dl, i1, w1, NE, NU);
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            float ms;
            cudaEventElapsedTime(&ms, e0, e1);
            printf("%s T=%d: %.2f us per launch (back to back)\n", which == 3 ? "w1" : which == 2 ? "empty" : which ? "new" : "old", T, ms * 1000 / 2000);
        }
    return 0;
}
