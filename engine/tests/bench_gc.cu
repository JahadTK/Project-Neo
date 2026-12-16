// Project Neo: k_gemmC (gemmc.cuh) against k_gemmL on real weights, repacked as the model does: every output compared bit
// for bit, and the time of both, alternating.
// usage: bench_gc MODEL.gguf LAYERS(comma list) [T list, default 2048] [ITERS] [filter-substring]
//   GC_IDS=FILE, GC_REC=n: expert routing from a NEO_DUMP_EIDS file (its T); else skewed random routing
#include "../src/gemm.h"
#include "../src/gguf.h"
#include "../src/matvec.h"
#include "../src/ops.h"
#include "../src/qtypes.h"
#include "../src/scratch.h"
#include "../src/util.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <sstream>
#include <vector>

using namespace solo;

static bool ends(const std::string& a, const char* b) {
    const size_t n = strlen(b);
    return a.size() >= n && a.compare(a.size() - n, n, b) == 0;
}
static std::vector<int> ints(const char* s) {
    std::vector<int> v;
    std::stringstream ss(s);
    for (std::string t; std::getline(ss, t, ',');) v.push_back(atoi(t.c_str()));
    return v;
}
template <class T> static T* dev(size_t n) {
    T* p;
    CK(cudaMalloc(&p, n * sizeof(T)));
    return p;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: bench_gc MODEL LAYERS [T,T..] [ITERS] [filter]\n");
        return 1;
    }
    GGUF g(argv[1]);
    const std::vector<int> layers = ints(argv[2]);
    std::vector<int> Ts = ints(argc > 3 ? argv[3] : "2048");
    const int iters = argc > 4 ? atoi(argv[4]) : 10;
    const char* filt = argc > 5 ? argv[5] : "";
    Scratch sc;
    set_current_scratch(&sc);
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    gemm_init(4096);
    matvec_init();
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int NU = 8, NE = 256;
    std::vector<int> fid;
    if (const char* f = getenv("GC_IDS")) {
        FILE* fp = fopen(f, "rb");
        const int want = env_int("GC_REC", 0);
        for (int r = 0; fp; ++r) {
            int h[2];
            if (fread(h, 4, 2, fp) != 2) { fprintf(stderr, "GC_IDS: no record %d\n", want); return 1; }
            fid.resize((size_t)h[0] * h[1]);
            if (fread(fid.data(), 4, fid.size(), fp) != fid.size()) return 1;
            if (r == want) { Ts = {h[0]}; break; }
        }
    }
    const char* names[] = {"attn_qkv_gate.weight", "attn_q.weight", "attn_output.weight", "ssm_out.weight", "ffn_gate_shexp.weight",
                           "ffn_down_shexp.weight", "hc_ffn_up.weight", "hc_ffn_down_inject.weight", "ffn_gate_exps.weight",
                           "ffn_down_exps.weight"};
    long bad_all = 0, cmp_all = 0;
    for (int T : Ts) {
        std::vector<int> ids = fid;
        if (ids.empty()) {  // expert e with a weight falling as 1 / (e + 20): some experts get many tokens, some few
            std::vector<double> w(NE);
            for (int e = 0; e < NE; ++e) w[e] = 1.0 / (e + 20);
            std::discrete_distribution<int> dd(w.begin(), w.end());
            for (int t = 0; t < T; ++t) {
                int s[8], n = 0;
                while (n < NU) {
                    const int e = dd(rng);
                    if (std::find(s, s + n, e) == s + n) s[n++] = e;
                }
                ids.insert(ids.end(), s, s + NU);
            }
        }
        int *d_ids = dev<int>(T * NU), *pairs[4], *toks[4], *nt[4];  // [v + 2]: no split (layers with IQ1_M experts)
        GTile* tiles[4];
        CK(cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
        int moff[4];
        const int bts[4] = {32, 64, 32, 64};
        for (int v = 0; v < 4; ++v) {
            moff[v] = moe_mix_off(T, NU, NE, bts[v]);
            pairs[v] = dev<int>(T * NU), toks[v] = dev<int>(T * NU), nt[v] = dev<int>(2), tiles[v] = dev<GTile>(moff[v] + NE);
            CK(cudaMemset(nt[v], 0, 8));
            if (v < 2) moe_build_tiles_mixed(d_ids, T, NU, NE, bts[v], 8, pairs[v], toks[v], tiles[v], nt[v], st);
            else moe_build_tiles(d_ids, T, NU, NE, bts[v], pairs[v], toks[v], tiles[v], nt[v], st);
            int n[2];
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(n, nt[v], 8, cudaMemcpyDeviceToHost));
            printf("T %d, expert tiles of %d: %d, and %d of at most 8 tokens\n", T, bts[v], n[0], n[1]);
        }
        for (int il : layers)
            for (const char* nm : names) {
                const std::string n = "blk." + std::to_string(il) + "." + nm;
                const GTensor* gt = g.tensor(n);
                if (!gt || (filt[0] && !strstr(nm, filt))) continue;
                uint8_t* d = dev<uint8_t>(gt->nbytes + 256);
                CK(cudaMemcpy(d, gt->data, gt->nbytes, cudaMemcpyHostToDevice));
                DW w;
                w.type = gt->type, w.K = gt->ne[0], w.M = gt->ne[1], w.E = gt->ne[2], w.d = d, w.row_bytes = row_bytes(gt->type, gt->ne[0]);
                const GTensor* ge = g.tensor("blk." + std::to_string(il) + ".ffn_gate_exps.weight");
                const bool split = ge && ge->type != T_IQ1_M;
                const bool exps = gt->ne[2] > 1, down = exps && ends(n, "ffn_down_exps.weight");
                if (!exps && (ls_of(w.type) || w.type == T_Q8_0)) w.type = ls_repack(w.type, d, w.K, w.M, st);
                else if (exps && w.type == T_IQ3_S) w.type = i3l_repack(d, w.K, w.M * w.E, st);
                else if (exps && d2l_of(w.type)) w.type = d2l_repack(w.type, d, w.K, w.M * w.E, st);
                const int xrows = down ? T * NU : T, ldy = (int)w.M;
                std::vector<float> hx((size_t)xrows * w.K);
                for (auto& v : hx) v = nd(rng) * 0.5f;
                float* X = dev<float>(hx.size());
                CK(cudaMemcpy(X, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
                const size_t ny = (size_t)(exps ? T * NU : T) * ldy;
                float* Y = dev<float>(ny);
                auto run = [&](int v, int mode) {
                    gemm_set_c(v ? 7 : 0);
                    const int e = (v && gemm_c_expert(w)) + (split ? 0 : 2);
                    if (!exps) return gemm(w, X, Y, T, ldy, mode, st);
                    const int* xr = down ? pairs[e] : toks[e];
                    gemm_tiles(w, X, (int)w.K, xr, Y, ldy, pairs[e], tiles[e], nt[e], moff[e], 0, st, bts[e], 1, nullptr, 0, xrows);
                    if (split) gemm_tiles(w, X, (int)w.K, xr, Y, ldy, pairs[e], tiles[e] + moff[e], nt[e] + 1, NE, 0, st, 8, 1, nullptr, 0, xrows, false);
                };
                std::vector<uint32_t> y[2];
                long bad = 0;
                for (int mode = 0; mode < (exps ? 1 : 2); ++mode) {  // mode 1 adds to what is there
                    for (int v = 0; v < 2; ++v) {
                        y[v].resize(ny);
                        CK(cudaMemsetAsync(Y, mode ? 0x3f : 0x7f, ny * 4, st));
                        run(v, mode);
                        CK(cudaStreamSynchronize(st));
                        CK(cudaMemcpy(y[v].data(), Y, ny * 4, cudaMemcpyDeviceToHost));
                    }
                    for (size_t i = 0; i < ny; ++i) bad += y[0][i] != y[1][i];
                }
                bad_all += bad, cmp_all += ny;
                float ms[2] = {0, 0};
                cudaEvent_t a, b;
                CK(cudaEventCreate(&a));
                CK(cudaEventCreate(&b));
                for (int r = 0; r < 4 && iters > 0; ++r)
                    for (int v = 0; v < 2; ++v) {
                        run(v, 0);
                        CK(cudaEventRecord(a, st));
                        for (int i = 0; i < iters; ++i) run(v, 0);
                        CK(cudaEventRecord(b, st));
                        CK(cudaEventSynchronize(b));
                        float t;
                        CK(cudaEventElapsedTime(&t, a, b));
                        if (r) ms[v] += t / iters / 3;  // the first round warms the card up
                    }
                const double fl = 2.0 * w.K * w.M * (exps ? (double)T * NU : T) / 1e9;
                printf("%-34s type %3u K %4ld M %5ld T %4d | %s %ld | L %7.3f ms %6.2f TF/s, C %7.3f ms %6.2f TF/s, time %+.1f%%\n", n.c_str(),
                       w.type, (long)w.K, (long)w.M, T, bad ? "DIFFER" : "same", bad, ms[0], fl / ms[0], ms[1], fl / ms[1],
                       100 * (ms[1] / ms[0] - 1));
                fflush(stdout);
                CK(cudaFree(X));
                CK(cudaFree(Y));
                CK(cudaFree(d));
            }
    }
    printf("%ld of %ld outputs differ\n", bad_all, cmp_all);
    return bad_all != 0;
}
