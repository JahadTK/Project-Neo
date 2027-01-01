// sig_lab: do the sigmoid and x / (1 + e^-x) without a jump (hctail.cuh) give the bits of the forms with one? Every float from -100 to 100 with |x| > 2^-60
#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>
#include "../src/dequant.cuh"
#include "../src/dot.cuh"
#include "../src/q8l.cuh"
#include "../src/hctail.cuh"
using namespace neo::hct;
__global__ void k_all(unsigned from, unsigned long long* bad) {
    unsigned a = 0, b = 0;
    for (unsigned i = 0; i < 4096; ++i) {
        const unsigned u = from + (blockIdx.x * 256u + threadIdx.x) * 4096u + i;
        const float x = __uint_as_float(u);
        if (!(fabsf(x) <= 100.f) || fabsf(x) < 0x1p-60f) continue;
        a += __float_as_uint(sigq_<true>(x)) != __float_as_uint(sigq_<false>(x));
        b += __float_as_uint(silq_<true>(x)) != __float_as_uint(silq_<false>(x));
    }
    atomicAdd(bad, (unsigned long long)a), atomicAdd(bad + 1, (unsigned long long)b);
}
int main() {
    unsigned long long* bad, h[2];
    cudaMalloc(&bad, 16), cudaMemset(bad, 0, 16);
    for (unsigned k = 0; k < 16; ++k) k_all<<<256, 256>>>(k << 28, bad);
    cudaMemcpy(h, bad, 16, cudaMemcpyDeviceToHost);
    printf("sigmoid: %llu numbers differ, x / (1 + e^-x): %llu%s\n", h[0], h[1], cudaGetLastError() ? " (error)" : "");
}
