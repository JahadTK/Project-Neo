// Project Neo scratch, microbenchmark (round 9; nvcc alone builds it): ceilings of the k-paired half2 core, one factor at a time. All data in shared memory.
// FLUSH 0: none; 1: cvt lo, cvt hi, fadd, ffma every 16 k-pairs (as k_gemmL). LDS 0: operands in registers.
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdint>
__device__ __forceinline__ half2 h2(const uint4& v, int p) {
    const uint32_t u = p == 0 ? v.x : p == 1 ? v.y : p == 2 ? v.z : v.w;
    return *(const half2*)&u;
}
template <int RM, int RT, int FLUSH, int LDS, int NTH>
__global__ void __launch_bounds__(NTH, NTH == 512 ? 1 : (RM * RT > 32 ? 1 : 2)) kc(float* out, int stages, float ds) {
    constexpr int SP = 40;
    constexpr int NR = 128, NT = 64;
    __shared__ __align__(16) __half Ws[2][NR][SP];
    __shared__ __align__(16) __half Xs[2][NT][SP];
    const int tid = threadIdx.x;
    for (int i = tid; i < 2 * NR * SP; i += NTH) (&Ws[0][0][0])[i] = __float2half(0.001f * (i % 13));
    for (int i = tid; i < 2 * NT * SP; i += NTH) (&Xs[0][0][0])[i] = __float2half(0.002f * (i % 7));
    __syncthreads();
    constexpr int NTX = 8;
    const int tx = tid % NTX, ty = tid / NTX;
    half2 ah[RM][RT];
    float acc[RM][RT];
#pragma unroll
    for (int i = 0; i < RM; ++i)
#pragma unroll
        for (int j = 0; j < RT; ++j) acc[i][j] = 0.f, ah[i][j] = __float2half2_rn(0.f);
    uint4 xq[RT], wq[RM];
#pragma unroll
    for (int j = 0; j < RT; ++j) xq[j] = *(const uint4*)&Xs[0][(tx + NTX * j) % NT][0];
#pragma unroll
    for (int i = 0; i < RM; ++i) wq[i] = *(const uint4*)&Ws[0][(ty + (NTH / NTX) * i) % NR][0];
    for (int s = 0; s < stages; ++s) {
#pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
            if (LDS) {
#pragma unroll
                for (int j = 0; j < RT; ++j) xq[j] = *(const uint4*)&Xs[s & 1][(tx + NTX * j) % NT][kk];
#pragma unroll
                for (int i = 0; i < RM; ++i) wq[i] = *(const uint4*)&Ws[s & 1][(ty + (NTH / NTX) * i) % NR][kk];
            }
#pragma unroll
            for (int p = 0; p < 4; ++p)
#pragma unroll
                for (int i = 0; i < RM; ++i)
#pragma unroll
                    for (int j = 0; j < RT; ++j)
                        ah[i][j] = (FLUSH && kk == 0 && p == 0) ? __hmul2(h2(wq[i], p), h2(xq[j], p)) : __hfma2(h2(wq[i], p), h2(xq[j], p), ah[i][j]);
        }
        if (FLUSH == 1)
#pragma unroll
            for (int i = 0; i < RM; ++i)
#pragma unroll
                for (int j = 0; j < RT; ++j) acc[i][j] = fmaf(ds, __low2float(ah[i][j]) + __high2float(ah[i][j]), acc[i][j]);
    }
    float t = 0.f;
#pragma unroll
    for (int i = 0; i < RM; ++i)
#pragma unroll
        for (int j = 0; j < RT; ++j) t += acc[i][j] + __low2float(ah[i][j]) + __high2float(ah[i][j]);
    out[blockIdx.x * NTH + tid] = t;
}
// raw LDS.128 / LDS.64 bandwidth
template <int W>
__global__ void __launch_bounds__(256, 2) klds(uint32_t* out, int n) {
    __shared__ __align__(16) uint32_t S[4096];
    const int tid = threadIdx.x;
    for (int i = tid; i < 4096; i += 256) S[i] = i;
    __syncthreads();
    uint32_t a = 0;
    for (int i = 0; i < n; ++i) {
#pragma unroll
        for (int q = 0; q < 16; ++q) {
            const int o = ((tid + q * 32) * W + i * 4) & 4095;
            if (W == 4) { const uint4 v = *(const uint4*)&S[o & ~3]; a ^= v.x ^ v.y ^ v.z ^ v.w; }
            if (W == 2) { const uint2 v = *(const uint2*)&S[o & ~1]; a ^= v.x ^ v.y; }
            if (W == 1) { a ^= *(const uint32_t*)&S[o]; }
        }
    }
    out[blockIdx.x * 256 + tid] = a;
}
template <class F> float tm(F f) {
    f(); 
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a); for (int i = 0; i < 5; ++i) f(); cudaEventRecord(b); cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms, a, b); return ms / 5;
}
float* out;
template <int RM, int RT, int FLUSH, int LDS, int NTH> void run() {
    const int nb = 56 * 8, st = 4000;
    const float ms = tm([&] { kc<RM, RT, FLUSH, LDS, NTH><<<nb, NTH>>>(out, st, 0.5f); });
    cudaFuncAttributes fa; cudaFuncGetAttributes(&fa, kc<RM, RT, FLUSH, LDS, NTH>);
    const double fl = 4.0 * 16 * RM * RT * (double)NTH * st * nb;
    printf("%dx%d nth %d flush %d lds %d: regs %3d stack %d  %6.2f TF/s  (%.0f%% of 19.0)\n", RM, RT, NTH, FLUSH, LDS, fa.numRegs, (int)fa.localSizeBytes, fl / ms / 1e9, fl / ms / 1.9e8);
}
template <int W> void runl() {
    const int nb = 56 * 8, n = 4000;
    const float ms = tm([&] { klds<W><<<nb, 256>>>((uint32_t*)out, n); });
    printf("LDS.%d: %.1f B/clk/SM\n", 32 * W, 4.0 * W * 16 * 256.0 * nb * n / (ms * 1e-3) / 56 / 1.328e9);
}
int main() {
    cudaMalloc(&out, 64 << 20);
    for (int i = 0; i < 20; ++i) kc<4, 4, 1, 1, 256><<<448, 256>>>(out, 4000, 0.5f);
    cudaDeviceSynchronize();
    runl<1>(); runl<2>(); runl<4>();
    run<4, 4, 0, 0, 256>(); run<4, 4, 1, 0, 256>(); run<4, 4, 0, 1, 256>(); run<4, 4, 1, 1, 256>(); run<4, 4, 1, 1, 512>();
    run<8, 4, 0, 0, 256>(); run<8, 4, 1, 0, 256>(); run<8, 4, 0, 1, 256>(); run<8, 4, 1, 1, 256>();
    run<8, 8, 0, 0, 256>(); run<8, 8, 1, 0, 256>(); run<8, 8, 0, 1, 256>(); run<8, 8, 1, 1, 256>();
}
