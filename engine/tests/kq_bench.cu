// Project Neo test: the expert halves' kernels alone (kq.cuh): 41 layers' worth of random weights, T tokens, random experts.
// Shows what the memory system costs: "spread" routes at random over all layers, "same" repeats one layer and one set of experts.
#include "../src/ops.h"
#include "../src/qtypes.h"
#include "../src/util.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace neo;
// kq_bench [gate/up bits 4|5|6] [down bits] [tokens]: with arguments, only "spread" for those tokens (short, for a profiler)
int main(int argc, char** argv) {
    const int L = 41, M = 256, NE = 256, E = 2048;
    const int bg = argc > 1 ? atoi(argv[1]) : 5, bd = argc > 2 ? atoi(argv[2]) : 5, only = argc > 3 ? atoi(argv[3]) : 0;
    auto sb = [](int b) { return b == 4 ? 144 : b == 5 ? 176 : 210; };
    const size_t rg = 8 * sb(bg), rd = bd == 6 ? 224 : sb(bd), gb = (size_t)NE * M * rg, db = (size_t)NE * E * rd;
    uint8_t* W;
    CK(cudaMalloc(&W, (2 * gb + db) * L));
    CK(cudaMemset(W, 0x11, (2 * gb + db) * L));
    float *x, *h, *w, *y;
    int* ids;
    const int TM = 8;
    CK(cudaMalloc(&x, (size_t)TM * E * 4)); CK(cudaMalloc(&h, (size_t)TM * E * 4)); CK(cudaMalloc(&y, (size_t)TM * E * 4));
    CK(cudaMalloc(&w, TM * 8 * 4)); CK(cudaMalloc(&ids, (size_t)L * TM * 8 * 4));
    CK(cudaMemset(x, 0, (size_t)TM * E * 4)); CK(cudaMemset(w, 0, TM * 8 * 4));
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    std::vector<int> v((size_t)L * TM * 8);
    for (int same = 0; same < (only ? 1 : 3); ++same)
        for (int T : only ? std::vector<int>{only} : std::vector<int>{1, 2, 4, 8})
            for (int part = 0; part < 3; ++part) {
                float best = 1e9;
                for (int rep = 0; rep < (getenv("NEO_ONCE") ? 1 : 8); ++rep) {
                    for (int l = 0; l < L; ++l)
                        for (int i = 0; i < TM * 8; ++i) v[(size_t)l * TM * 8 + i] = same == 2 ? i % 8 : same == 1 ? (int)((i * 37 + 11) % 256) : rand() % 256;
                    CK(cudaMemcpy(ids, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
                    CK(cudaEventRecord(a, st));
                    for (int l = 0; l < L; ++l) {
                        uint8_t* p = W + (same ? 0 : (size_t)l * (2 * gb + db));
                        DW g{}, u{}, d{};
                        g.type = u.type = bg == 4 ? T_Q4_K : bg == 5 ? T_Q5_K : T_Q6_K, d.type = bd == 4 ? T_Q4_K : bd == 5 ? T_Q5_K : T_Q6_K;
                        g.K = u.K = E, g.M = u.M = M, d.K = 256, d.M = E;
                        g.row_bytes = u.row_bytes = rg, d.row_bytes = rd;
                        g.d = p, u.d = p + gb, d.d = p + 2 * gb;
                        if (part != 1) moe_gate_up(g, u, x, ids + (size_t)l * TM * 8, h, T, 8, st);
                        if (part != 0) moe_down(d, h, ids + (size_t)l * TM * 8, w, y, T, 8, st);
                    }
                    CK(cudaEventRecord(b, st));
                    CK(cudaStreamSynchronize(st));
                    float ms;
                    CK(cudaEventElapsedTime(&ms, a, b));
                    best = ms < best ? ms : best;
                }
                printf("%s T=%d %s: %.1f us a layer\n", same == 2 ? "same, experts 0-7" : same ? "same layer" : "spread", T, part == 0 ? "gate/up" : part == 1 ? "down" : "both", best * 1000 / L);
            }
}
