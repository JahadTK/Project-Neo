// Project Neo: k_qsa_attend_c against k_qsa_attend_s on random rows and block selections: outputs compared bit for bit, times.
// usage: bench_attn [T] [POS0] [ITERS]     streaming layouts (ring, cache and staging rows) with BA_RING=tokens
#include "../src/attnc.h"
#include "../src/ops.h"
#include "../src/util.h"

#include <algorithm>
#include <cstring>
#include <random>
#include <vector>

using namespace neo;
template <class T> static T* dev(const std::vector<T>& h) {
    T* p;
    CK(cudaMalloc(&p, h.size() * sizeof(T)));
    CK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
int main(int argc, char** argv) {
    const int T = argc > 1 ? atoi(argv[1]) : 2048, pos0 = argc > 2 ? atoi(argv[2]) : 16384, iters = argc > 3 ? atoi(argv[3]) : 10;
    const int NH = 16, KV = 2, HD = 256, TOP = 512, LM = 2048 + 64, ctx = pos0 + T, ring = env_int("BA_RING", 0);
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> q((size_t)T * NH * HD);
    for (auto& v : q) v = nd(rng);
    const size_t rows = ctx + 8;
    auto cache = [&]() {  // q8_0 rows: per 32 values an fp16 scale and the int8
        std::vector<uint8_t> k(rows * KV * 272);
        for (size_t i = 0; i < k.size(); i += 34) {
            const uint16_t d = (uint16_t)(0x1c00 + rng() % 0x0c00);
            memcpy(&k[i], &d, 2);
            for (int e = 2; e < 34; ++e) k[i + e] = (uint8_t)(rng() % 255 - 127);
        }
        return k;
    };
    const std::vector<uint8_t> hk = cache(), hv = cache();
    std::vector<int> cells((size_t)T * LM), nc(T);
    for (int t = 0; t < T; ++t) {  // TOP blocks of 4 cells in order, then the cells since the last whole block
        const int p = pos0 + t, nb = p / 4;
        std::vector<int> b;
        for (int i = 0; i < nb; ++i) b.push_back(i);
        std::vector<int> s;
        std::sample(b.begin(), b.end(), std::back_inserter(s), TOP, rng);
        int n = 0;
        for (int x : s)
            for (int e = 0; e < 4; ++e) cells[(size_t)t * LM + n++] = 4 * x + e;
        for (int x = 4 * nb; x <= p; ++x) cells[(size_t)t * LM + n++] = x;
        nc[t] = t % 97 == 5 && p < 3000 ? -1 : n;
    }
    KVView kv;
    if (!ring) {
        kv.k = dev(hk), kv.v = dev(hv);
    } else {  // blocks below lo: odd ones in the cache, even ones staged, in scrambled slots
        kv.ring = ring, kv.lo = std::max(0, (ctx - ring + 3) / 4 * 4);
        const int nb = kv.lo / 4, H = 2 * KVS_HEAD;
        std::vector<uint8_t> rk((size_t)ring * 544), rv(rk.size()), ck((size_t)(nb + 1) * H), cv(ck.size()), sk(ck.size()), sv(ck.size());
        std::vector<int> slot(ctx / 4 + 2, -1), perm(nb);
        for (int i = 0; i < nb; ++i) perm[i] = i;
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int p = kv.lo; p < ctx; ++p) memcpy(&rk[(size_t)(p % ring) * 544], &hk[(size_t)p * 544], 544), memcpy(&rv[(size_t)(p % ring) * 544], &hv[(size_t)p * 544], 544);
        for (int b = 0; b < nb; ++b) {
            const size_t o = (size_t)perm[b] * H;
            slot[b] = perm[b] | (b % 2 ? 0 : KVS_STAGE);
            memcpy(&(b % 2 ? ck : sk)[o], &hk[(size_t)b * H], H);
            memcpy(&(b % 2 ? cv : sv)[o], &hv[(size_t)b * H], H);
        }
        kv.k = dev(rk), kv.v = dev(rv), kv.ck = dev(ck), kv.cv = dev(cv), kv.sk = dev(sk), kv.sv = dev(sv), kv.slot = dev(slot), kv.cstep = H;
    }
    const float* dq = dev(q);
    const int *dc = dev(cells), *dn = dev(nc), *dp = dev(std::vector<int>{pos0});
    float *out, *part;
    CK(cudaMalloc(&out, q.size() * 4));
    CK(cudaMalloc(&part, (size_t)80 << 20));
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    std::vector<uint32_t> o[2];
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    float ms[2] = {0, 0};
    for (int r = 0; r < 4; ++r)
        for (int v = 0; v < 2; ++v) {
            qsa_set_c(v);
            CK(cudaEventRecord(a, st));
            for (int i = 0; i < iters; ++i) qsa_attend(dq, kv, out, part, pos0, dp, T, NH, KV, 1.f / 16, st, dc, dn, LM);
            CK(cudaEventRecord(b, st));
            CK(cudaEventSynchronize(b));
            float t;
            CK(cudaEventElapsedTime(&t, a, b));
            if (r) ms[v] += t / iters / 3;
            if (r == 1) {
                o[v].resize(q.size());
                CK(cudaMemcpy(o[v].data(), out, q.size() * 4, cudaMemcpyDeviceToHost));
            }
        }
    size_t bad = 0;
    for (size_t i = 0; i < o[0].size(); ++i) bad += o[0][i] != o[1][i];
    printf("T %d, depth %d, ring %d: %zu of %zu outputs differ; s %.3f ms, c %.3f ms (%+.1f%%)\n", T, pos0, ring, bad, o[0].size(), ms[0], ms[1],
           100 * (ms[1] / ms[0] - 1));
    return bad != 0;
}
