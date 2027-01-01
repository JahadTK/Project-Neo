// The card's clock rises only after a second or more of work: a lab that starts to measure at once measures a sleepy card (a loop took 62 us, and 38 a second later)
#pragma once
#include <chrono>
#include <cuda_runtime.h>
__global__ void k_warm(float* o) {
    float x = threadIdx.x;
    for (int i = 0; i < 200000; ++i) x = fmaf(x, 1.0000001f, 1e-9f);
    if (x == 0.123f) *o = x;
}
inline void warm_up(double seconds = 4) {
    float* o;
    cudaMalloc(&o, 4);
    for (const auto t = std::chrono::steady_clock::now(); std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count() < seconds;) k_warm<<<56, 640>>>(o), cudaDeviceSynchronize();
    cudaFree(o);
}
