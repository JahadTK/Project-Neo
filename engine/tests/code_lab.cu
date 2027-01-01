// code_lab: does code that is not run take room in a P100's instruction caches? 8 different kernels in turn, each with RUN blocks of straight code that run and DEAD
// ones behind a branch that is never taken, either behind the others or between them. us a launch
#include "../src/util.h"
#include <cstdio>
using namespace neo;
#define ST(k) v = fmaf(v, 1.0000001f + (k), w); w = fmaf(w, .9999999f, v); v = v * w + (k); w = w - v * (k);
#define S4(k) ST(k) ST(k + .1f) ST(k + .2f) ST(k + .3f)
#define S32(k) S4(k) S4(k + 1.f) S4(k + 2.f) S4(k + 3.f) S4(k + 4.f) S4(k + 5.f) S4(k + 6.f) S4(k + 7.f)
template <int I, int RUN, int DEAD, bool MIX>
__global__ void __launch_bounds__(512) k_code(float* out, int never) {
    float v = threadIdx.x * 1e-3f + I, w = blockIdx.x * 1e-3f;
#pragma unroll
    for (int r = 0; r < (RUN > DEAD ? RUN : DEAD); ++r) {
        if (r < RUN) { S32((float)(I * 100 + r)) }
        if (MIX && r < DEAD && never == r + 1) { S32((float)(I * 1000 + r)) out[r] = v; }
    }
    if (!MIX && never) {
#pragma unroll
        for (int r = 0; r < DEAD; ++r) { S32((float)(I * 1000 + r)) }
    }
    if (v == 1234.5f) out[threadIdx.x] = v + w;
}
template <int RUN, int DEAD, bool MIX> void run(const char* what, float* out) {
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    auto all = [&] {
#define L(I) k_code<I, RUN, DEAD, MIX><<<56, 512>>>(out, 0);
        L(0) L(1) L(2) L(3) L(4) L(5) L(6) L(7)
    };
    for (int i = 0; i < 1500; ++i) all();
    CK(cudaEventRecord(a)); for (int i = 0; i < 1500; ++i) all(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
    float ms; CK(cudaEventElapsedTime(&ms, a, b));
    // the same kernel again and again: its code is there
    CK(cudaEventRecord(a)); for (int i = 0; i < 6000; ++i) k_code<0, RUN, DEAD, MIX><<<56, 512>>>(out, 0); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
    float m1; CK(cudaEventElapsedTime(&m1, a, b));
    printf("run %2d, unused %2d %-18s: 8 kernels in turn %6.2f us a launch, one again and again %6.2f\n", RUN, DEAD, what, ms * 1e3 / 12000, m1 * 1e3 / 6000);
    fflush(stdout);
}
int main() {
    float* out; CK(cudaMalloc(&out, 1 << 20));
    run<2, 0, false>("", out); run<4, 0, false>("", out); run<8, 0, false>("", out); run<12, 0, false>("", out); run<16, 0, false>("", out); run<24, 0, false>("", out);
    run<4, 24, false>("behind it", out); run<4, 24, true>("in between", out); run<8, 24, false>("behind it", out); run<8, 24, true>("in between", out);
    CK(cudaGetLastError());
}
