// ahead_lab: what a matrix of a short window costs once its input is there, if its first rows have been on their way before: the gate for joining launches.
// k_q8l_win's arithmetic (matvec.cu); AH groups of 4 rows a warp are asked for ahead; WAIT: the block then spins until `hold` clocks after its start, as it
// would behind a mixer, before it looks at the input. 40 layers' weights in turn, so that nothing lies in the L2 cache. us beyond the wait are printed
#include "../src/util.h"
#include <cstdint>
#include "../src/q8l.cuh"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>
using namespace neo;
template <int NW, int R, int NC, int AH, bool WAIT>
__global__ void __launch_bounds__(NW * 32, 1) k_ahead(const uint8_t* __restrict__ W, size_t rb, int K, int nr, const float* __restrict__ x, float* __restrict__ part, int P, int nc, unsigned hold) {
    const unsigned c0 = (unsigned)clock();
    __shared__ uint4 xs[NC][64];
    __shared__ float xi[NC][2];
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5, p = blockIdx.x % P, step = gridDim.x / P * NW, ng = (nr + R - 1) / R;
    int g = (blockIdx.x / P) * NW + wi;
    Q8Lw w[AH][R];
#pragma unroll
    for (int a = 0; a < AH; ++a)
#pragma unroll
        for (int r = 0; r < R; ++r) q8l_load(W + (size_t)min(min(g + a * step, ng - 1) * R + r, nr - 1) * rb, p, lane, w[a][r]);
    if (WAIT) {
        while ((unsigned)clock() - c0 < hold) {}
        __syncthreads();
    }
    for (int u = wi; u < 2 * NC; u += NW) {
        const int c = u >> 1, h = u & 1;
        const float4* xp = (const float4*)(x + (size_t)min(c, nc - 1) * K + 512 * p + 256 * h + 8 * lane);
        const float4 a = __ldcg(xp), b = __ldcg(xp + 1);
        float back;
        xs[c][((lane & 1) << 5) + 16 * h + (lane >> 1)] = q8l_xh(a, b, back);
        if (lane == 0) xi[c][h] = back;
    }
    __syncthreads();
    while (g < ng) {
        uint4 q[R];
        float d[R], acc[R * NC];
#pragma unroll
        for (int r = 0; r < R; ++r) q[r] = w[0][r].q, d[r] = __half2float(__ushort_as_half((unsigned short)w[0][r].d));
        const int cur = g;
#pragma unroll
        for (int a = 0; a + 1 < AH; ++a)
#pragma unroll
            for (int r = 0; r < R; ++r) w[a][r] = w[a + 1][r];
        g += step;
        if (g + (AH - 1) * step < ng)
#pragma unroll
            for (int r = 0; r < R; ++r) q8l_load(W + (size_t)min((g + (AH - 1) * step) * R + r, nr - 1) * rb, p, lane, w[AH - 1][r]);
        half2 f[R][8];
#pragma unroll
        for (int r = 0; r < R; ++r) q8l_h2(q[r], f[r]);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const uint4 a = xs[c][lane], b = xs[c][32 + lane];
            const uint32_t xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            const float s = xi[c][lane >> 4];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                half2 t = __hmul2(f[r][0], *(const half2*)&xv[0]);
#pragma unroll
                for (int k = 1; k < 8; ++k) t = __hfma2(f[r][k], *(const half2*)&xv[k], t);
                acc[r * NC + c] = (__low2float(t) + __high2float(t)) * (d[r] * s);
            }
        }
        // the sums: R x NC = 16 values, lanes 2 i get value i
        rs_stage<8, 16>(acc, lane);
        const float v = acc[0] + __shfl_xor_sync(0xffffffffu, acc[0], 1);
        const int i = lane >> 1, row = cur * R + i / NC, c = i % NC;
        if (!(lane & 1) && row < nr && c < nc) part[((size_t)p * nc + c) * nr + row] = v;
    }
}
template <class T> static T* up(const std::vector<T>& v) { T* d; CK(cudaMalloc(&d, v.size() * sizeof(T))); CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }
int main() {
    constexpr int NM = 30, MM = 6144;
    std::vector<uint8_t> h((size_t)NM * MM * 2176);
    unsigned s = 1;
    for (auto& c : h) s = s * 1664525u + 1013904223u, c = s >> 24;
    for (size_t o = 0; o < h.size(); o += 272) for (int i = 0; i < 8; ++i) { const uint16_t v = 0x1400 + (o * 7 + i * 13) % 1024; memcpy(&h[o + 256 + 2 * i], &v, 2); }
    uint8_t* W = up(h);
    std::vector<float> hx(4 * 2048);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = (float)((i * 7919) % 2001) / 1000.f - 1.f;
    float *x = up(hx), *part = up(std::vector<float>((size_t)4 * 4 * MM, 0.f));
    cudaStream_t st = 0;
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    std::vector<float> ref;
    auto run = [&](const char* n, auto k, int K, int M, int nc, unsigned hold) {
        const int it = 1500;
        for (int i = 0; i < 300; ++i) k(W + (size_t)(i % NM) * MM * 2176, K, M, nc, hold);
        CK(cudaEventRecord(a, st));
        for (int i = 0; i < it; ++i) k(W + (size_t)(i % NM) * MM * 2176, K, M, nc, hold);
        CK(cudaEventRecord(b, st)); CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms, a, b));
        k(W, K, M, nc, hold); CK(cudaDeviceSynchronize());
        std::vector<float> o((size_t)(K / 512) * nc * M);
        CK(cudaMemcpy(o.data(), part, o.size() * 4, cudaMemcpyDeviceToHost));
        const bool first = !strcmp(n, "as now");
        if (first) ref = o;
        printf("  %-34s %6.2f us%s\n", n, ms * 1e3 / it - hold / 1328., memcmp(o.data(), ref.data(), o.size() * 4) ? "  OTHER RESULTS" : "");
        fflush(stdout);
    };
#define KA(NW, R, AH, WT) [&](const uint8_t* w, int K, int M, int nc, unsigned hold) { k_ahead<NW, R, 4, AH, WT><<<56, NW * 32, 0, st>>>(w, (size_t)K / 256 * 272, K, M, x, part, K / 512, nc, hold); }
    for (int i = 0; i < 20000; ++i) KA(16, 4, 1, false)(W + (size_t)(i % NM) * MM * 2176, 2048, 3072, 3, 0);
    struct { const char* n; int K, M; } sh[] = {{"recurrence in (q k v z), a card of two", 2048, 6144}, {"recurrence out, a card of two", 2048, 2048}};
    for (auto& c : sh)
        for (int nc : {1, 3}) {
            printf("%s: %d x %d, %.1f MB, %d token%s (us beyond the wait)\n", c.n, c.K, c.M, c.K / 256 * 272. * c.M / 1e6, nc, nc > 1 ? "s" : "");
            run("as now", KA(16, 4, 1, false), c.K, c.M, nc, 0);
            run("16 warps, 1 group ahead, waits", KA(16, 4, 1, true), c.K, c.M, nc, 20000);
            run("16 warps, 2 groups ahead, waits", KA(16, 4, 2, true), c.K, c.M, nc, 20000);
            run("16 warps, 3 groups ahead, waits", KA(16, 4, 3, true), c.K, c.M, nc, 20000);
            run("20 warps, 1 group ahead, waits", KA(20, 4, 1, true), c.K, c.M, nc, 20000);
            run("20 warps, 1 group ahead", KA(20, 4, 1, false), c.K, c.M, nc, 0);
        }
    CK(cudaGetLastError());
}
