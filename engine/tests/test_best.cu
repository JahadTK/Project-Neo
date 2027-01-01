// test_best: draws from the two cards' lists (best_rows, sample_best) against draws from the whole rows (sample_rows): the same token for every setting.
// Rows: normal noise with a few high ones, as a model's are; flat ones; coarse ones with many equal values. No model needed.
#include "../src/sample.h"
#include "../src/util.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
using namespace neo;
int main() {
    long draws = 0, wrong = 0, gave_up = 0, coarse_up = 0;
    double pmax = 0;
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    for (int V : {248320, 49146}) {
        const int R = 16, h = V / 2 / 32 * 32;
        float *d, *a, *b, *p;
        int* t;
        CK(cudaMalloc(&d, (size_t)R * V * 4)); CK(cudaMalloc(&a, R * BEST_ROW * 4)); CK(cudaMalloc(&b, R * BEST_ROW * 4)); CK(cudaMalloc(&p, R * 4)); CK(cudaMalloc(&t, R * 4));
        std::mt19937 g(V);
        std::vector<float> x((size_t)R * V);
        for (int kind = 0; kind < 4; ++kind) {
            std::normal_distribution<float> n(0, kind == 1 ? .3f : 2.5f);
            for (int r = 0; r < R; ++r) {
                for (int i = 0; i < V; ++i) x[(size_t)r * V + i] = kind == 2 ? std::round(n(g) * 64) / 64 : n(g);
                if (kind != 1) for (int k = 0; k < 30; ++k) x[(size_t)r * V + g() % V] = 14 + n(g) * (r % 4) * .5f;
                if (kind == 3) for (int i = 0; i < V; ++i) if (i % 5) x[(size_t)r * V + i] = -30;  // most of a section equal and far below
            }
            CK(cudaMemcpy(d, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
            best_rows(d, R, V, 0, h, a, st);
            best_rows(d, R, V, h, V - h, b, st);
            for (const SampleParams& sp : std::vector<SampleParams>{{0, 0, 1, 0}, {1, 20, .95f, 0}, {.6f, 20, .95f, 0}, {.7f, 40, .8f, .05f}, {1.5f, 40, 1, 0}, {1, 1, 1, 0}, {.3f, 5, .5f, .1f}, {2, 20, 1, .02f}})
                for (int s = 0; s < 150; ++s) {
                    int w[R], v[R];
                    float pw[R], pv[R];
                    sample_rows(d, R, V, sp, 977 * s + kind, t, p, st);
                    CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(w, t, sizeof(w), cudaMemcpyDeviceToHost)); CK(cudaMemcpy(pw, p, sizeof(pw), cudaMemcpyDeviceToHost));
                    sample_best(a, b, R, sp, 977 * s + kind, t, p, st);
                    CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(v, t, sizeof(v), cudaMemcpyDeviceToHost)); CK(cudaMemcpy(pv, p, sizeof(pv), cudaMemcpyDeviceToHost));
                    for (int r = 0; r < R; ++r) {
                        ++draws;
                        if (v[r] < 0) { ++gave_up; coarse_up += kind >= 2; continue; }
                        if (v[r] != w[r] && ++wrong < 6) printf("V %d kind %d row %d temp %.1f k %d p %.2f min %.2f: %d (%.6f) for %d (%.6f)\n", V, kind, r, sp.temp, sp.top_k, sp.top_p, sp.min_p, v[r], x[(size_t)r * V + v[r]], w[r], x[(size_t)r * V + w[r]]);
                        pmax = std::max(pmax, std::fabs((double)pv[r] / pw[r] - 1));
                    }
                }
        }
        CK(cudaFree(d)); CK(cudaFree(a)); CK(cudaFree(b)); CK(cudaFree(p)); CK(cudaFree(t));
    }
    printf("%ld draws, %ld other tokens, %ld left to the whole rows (%ld of them rows with many equal values), top probability off by at most %.1e\n%s\n", draws, wrong, gave_up, coarse_up, pmax, wrong ? "FAILED" : "PASS");
    return wrong != 0;
}
