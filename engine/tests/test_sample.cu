// test_sample: draws N samples (temperature T, no filters) from one logits row with the engine's sampler kernel and
// writes the count per token id (int32 x V) for comparison with the exact softmax (bench/samp_check.py).
// usage: test_sample LOGITS V ROW N TEMP OUT.counts
#include "sample.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace solo;

int main(int argc, char** argv) {
    if (argc < 7) {
        fprintf(stderr, "usage: test_sample LOGITS V ROW N TEMP OUT\n");
        return 1;
    }
    const int V = atoi(argv[2]), row = atoi(argv[3]), N = atoi(argv[4]);
    const float T = (float)atof(argv[5]);
    std::vector<float> l(V);
    FILE* f = fopen(argv[1], "rb");
    fseek(f, (long)row * V * 4, SEEK_SET);
    if (fread(l.data(), 4, V, f) != (size_t)V) return 2;
    fclose(f);
    const int R = 32;  // rows per launch: the same row copied, each row draws its own noise
    float* dl;
    int* dt;
    cudaMalloc(&dl, (size_t)R * V * 4);
    cudaMalloc(&dt, R * 4);
    for (int r = 0; r < R; ++r) cudaMemcpy(dl + (size_t)r * V, l.data(), (size_t)V * 4, cudaMemcpyHostToDevice);
    std::vector<int> cnt(V, 0), t(R);
    SampleParams sp;
    sp.temp = T;
    for (int n = 0; n < N; n += R) {
        sample_rows(dl, R, V, sp, 0x5EED0000ull + (uint64_t)n * 7919ull, dt, nullptr, 0);
        cudaMemcpy(t.data(), dt, R * 4, cudaMemcpyDeviceToHost);
        for (int r = 0; r < R && n + r < N; ++r) cnt[t[r]]++;
    }
    f = fopen(argv[6], "wb");
    fwrite(cnt.data(), 4, V, f);
    fclose(f);
    printf("%d draws written\n", N);
    return 0;
}
