// gc_lab: the prompt kernels alone, in the shapes two linked cards give them: the time of each and a hash of its results, so that two builds
// can be compared for speed and for bits. Random weights with ordinary scales; tokens routed unevenly, as real ones are.
//   gc_lab [T, default 6144: each card's half has T / 2 rows, a piece T / 4] [rounds] [filter]
#include "../src/gemm.h"
#include "../src/matvec.h"
#include "../src/ops.h"
#include "../src/qtypes.h"
#include "../src/scratch.h"
#include "../src/util.h"

#include <algorithm>
#include <cstring>
#include <random>
#include <vector>

using namespace neo;

template <class T> static T* dev(size_t n) {
    T* p;
    CK(cudaMalloc(&p, n * sizeof(T)));
    return p;
}
static uint64_t hash(const float* d, size_t n) {
    std::vector<uint32_t> h(n);
    CK(cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost));
    uint64_t x = 1469598103934665603ull;
    for (uint32_t v : h) x = (x ^ v) * 1099511628211ull;
    return x;
}

int main(int argc, char** argv) {
    const int T = argc > 1 ? atoi(argv[1]) : 6144, rounds = argc > 2 ? atoi(argv[2]) : 12;
    const char* filt = argc > 3 ? argv[3] : "";
    Scratch sc;
    set_current_scratch(&sc);
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    gemm_init(8192);
    matvec_init();
    std::mt19937 rng(1);
    const int NU = 8, NE = 256;
    // routing
    std::vector<double> w(NE);
    for (int e = 0; e < NE; ++e) w[e] = 1.0 / (e + 40);
    std::discrete_distribution<int> dd(w.begin(), w.end());
    std::vector<int> ids((size_t)T * NU);
    for (int t = 0; t < T; ++t)
        for (int s = 0; s < NU;) {
            const int e = dd(rng);
            bool dup = false;
            for (int k = 0; k < s; ++k) dup |= ids[(size_t)t * NU + k] == e;
            if (!dup) ids[(size_t)t * NU + s++] = e;
        }
    int *did = dev<int>(ids.size()), *pairs = dev<int>(ids.size()), *toks = dev<int>(ids.size()), *nt = dev<int>(2);
    GTile* tiles = dev<GTile>(ids.size() / 16 + 2 * NE);
    CK(cudaMemcpy(did, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
    const int MBT = 64, mt = moe_max_tiles(T, NU, NE, MBT);
    moe_build_tiles(did, T, NU, NE, MBT, pairs, toks, tiles, nt, st);
    int n = 0;
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy(&n, nt, 4, cudaMemcpyDeviceToHost));
    printf("%d tokens, %d expert tiles of 64 (at least %d)\n", T, n, T * NU / 64);
    // activations: up to 8192 values a row, sizes that vary from block to block
    const size_t XN = std::max((size_t)T * 8192, (size_t)T * NU * 256);
    float *X = dev<float>(XN), *Y = dev<float>((size_t)T * std::max(NU * 2048, 8192));
    {
        std::vector<float> h(1 << 24);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (size_t i = 0; i < h.size(); ++i) h[i] = nd(rng) * std::exp2((float)((int)(i / 256 % 7) - 3));
        for (size_t o = 0; o < XN; o += h.size()) CK(cudaMemcpy(X + o, h.data(), std::min(h.size(), XN - o) * 4, cudaMemcpyHostToDevice));
    }
    std::vector<uint8_t> rnd(1 << 26);
    for (size_t i = 0; i + 4 <= rnd.size(); i += 4) *(uint32_t*)&rnd[i] = rng();
    auto weights = [&](uint32_t type, int K, int M, int E) {
        DW W;
        W.type = type, W.K = K, W.M = M, W.E = E;
        if (type == T_F32 || type == T_BF16) {
            const int b = type == T_F32 ? 4 : 2;
            W.row_bytes = (size_t)K * b;
            std::vector<uint8_t> h(W.row_bytes * M);
            std::normal_distribution<float> nd(0.f, 0.02f);
            for (size_t i = 0; i < (size_t)K * M; ++i) {
                const float v = nd(rng);
                memcpy(&h[i * b], (const uint8_t*)&v + (4 - b), b);
            }
            uint8_t* p = dev<uint8_t>(h.size());
            CK(cudaMemcpy(p, h.data(), h.size(), cudaMemcpyHostToDevice));
            W.d = p;
            return W;
        }
        const int b = type == T_Q8L ? 272 : type == T_Q4_K ? 144 : type == T_Q5_K ? 176 : 210;
        W.row_bytes = (size_t)((K / 256 * b + 15) / 16) * 16;
        const size_t bytes = W.row_bytes * M * E;
        std::vector<uint8_t> h(bytes);
        for (size_t o = 0; o < bytes; o += rnd.size()) memcpy(&h[o], rnd.data(), std::min(rnd.size(), bytes - o));
        std::uniform_int_distribution<int> d(0x0c00, 0x23ff);  // fp16 of about 2^-12 to 2^-7
        for (size_t r = 0; r < (size_t)M * E; ++r)
            for (int k = 0; k < K / 256; ++k) {
                uint8_t* x = &h[r * W.row_bytes + k * b];
                uint16_t v[8];
                for (auto& u : v) u = (uint16_t)d(rng);
                if (type == T_Q8L) memcpy(x + 256, v, 16);
                else if (type == T_Q6_K) memcpy(x + 208, v, 2);
                else memcpy(x, v, 4);
            }
        uint8_t* p = dev<uint8_t>(bytes);
        CK(cudaMemcpy(p, h.data(), bytes, cudaMemcpyHostToDevice));
        W.d = p;
        return W;
    };
    struct Job {
        const char* name;
        uint32_t type;
        int K, M, rows;  // rows 0: experts, 1: their down matrices
    };
    const int H = T / 2, Q = (T / 4 + 127) / 128 * 128;
    const Job jobs[] = {{"qkvz", T_Q8L, 2048, 6144, H}, {"ssm_out own", T_Q8L, 2048, 2048, H}, {"ssm_out piece", T_Q8L, 2048, 2048, Q}, {"hc down", T_Q8L, 8192, 260, Q},
                        {"hc up", T_Q8L, 256, 8192, Q}, {"shared gate", T_Q8L, 2048, 256, H}, {"shared down", T_Q8L, 256, 2048, H}, {"wk", T_Q8L, 2048, 256, T},
                        {"experts gate Q4_K", T_Q4_K, 2048, 256, 0}, {"experts gate Q5_K", T_Q5_K, 2048, 256, 0}, {"experts down Q5_K", T_Q5_K, 256, 2048, 1},
                        {"experts down Q6_K", T_Q6_K, 256, 2048, 1}, {"f router", T_F32, 2048, 256, H}, {"f gates 32", T_F32, 2048, 32, H},
                        {"f gates 32 BF16", T_BF16, 2048, 32, H}, {"f gates 64 BF16", T_BF16, 2048, 64, H}, {"f K or V", T_BF16, 2048, 512, H},
                        {"f index key", T_BF16, 2048, 128, H}, {"f n-gram key", T_BF16, 2048, 8192, H}};
    for (const Job& j : jobs) {
        if (!strstr(j.name, filt)) continue;
        const bool ex = j.rows < 2;
        const DW W = weights(j.type, j.K, j.M, ex ? NE : 1);
        const size_t yn = ex ? (size_t)T * NU * j.M : (size_t)j.rows * j.M;
        CK(cudaMemset(Y, 0, yn * 4));
        std::vector<double> ms;
        for (int r = 0; r < rounds; ++r) {
            CK(cudaStreamSynchronize(st));
            cudaEvent_t a, b;
            CK(cudaEventCreate(&a));
            CK(cudaEventCreate(&b));
            CK(cudaEventRecord(a, st));
            for (int q = 0; q < 4; ++q) {
                if (!ex) gemm(W, X, Y, j.rows, j.M, 0, st, q > 0);
                else if (!j.rows) gemm_tiles(W, X, j.K, toks, Y, j.M, pairs, tiles, nt, mt, 0, st, MBT, 1, nullptr, 0, T, q == 0);
                else gemm_tiles(W, X, j.K, pairs, Y, j.M, pairs, tiles, nt, mt, 0, st, MBT, 1, nullptr, 0, T * NU, q == 0);
            }
            CK(cudaEventRecord(b, st));
            CK(cudaStreamSynchronize(st));
            float t;
            CK(cudaEventElapsedTime(&t, a, b));
            ms.push_back(t / 4);
            CK(cudaEventDestroy(a));
            CK(cudaEventDestroy(b));
        }
        std::sort(ms.begin(), ms.end());
        printf("%-18s %8.3f ms (best %.3f)  %016llx\n", j.name, ms[ms.size() / 2], ms[0], (unsigned long long)hash(Y, yn));
        fflush(stdout);
        CK(cudaFree((void*)W.d));
    }
}
