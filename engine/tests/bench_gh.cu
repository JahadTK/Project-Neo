// Project Neo microbenchmark: prompt GEMMs of one layer on real weights (repacked as the model does), T tokens.
// For every matrix: fp32 GEMM (reference), k_gemmH (SOLO_GEMM_N=0) and k_gemmN; time per call, TFLOP/s, and the
// error of each half2 kernel against the fp32 one (rms of the difference / rms of the reference, max |diff| / rms).
// usage: bench_gh MODEL.gguf LAYER [T] [ITERS] [filter-substring]
#include "../src/gemm.h"
#include "../src/gguf.h"
#include "../src/matvec.h"
#include "../src/ops.h"
#include "../src/qtypes.h"
#include "../src/util.h"
#include "../src/dequant.cuh"
#include "../src/dot.cuh"
#include "../src/gemmh.cuh"
#include "../src/gemmn.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

using namespace solo;

static DW up(const GTensor& t) {
    uint8_t* d;
    CK(cudaMalloc(&d, t.nbytes + 256));
    CK(cudaMemcpy(d, t.data, t.nbytes, cudaMemcpyHostToDevice));
    DW w;
    w.type = t.type;
    w.K = t.ne[0];
    w.M = t.ne[1];
    w.E = t.ne[2];
    w.d = d;
    w.row_bytes = row_bytes(t.type, t.ne[0]);
    return w;
}
static bool ends(const std::string& a, const char* b) {
    const size_t n = strlen(b);
    return a.size() >= n && a.compare(a.size() - n, n, b) == 0;
}

// dqs (16 values, gemmn.cuh) against dqi (8 values, gemmh.cuh): mismatching values and the first mismatch
template <int T>
__global__ void k_dqs_check(const uint8_t* W, size_t rb, long nrows, int K, unsigned* bad, int* first) {
    __shared__ __align__(16) uint32_t tabs[qtab_words<T>() > 0 ? qtab_words<T>() : 1];
    const QTab tb = qtab_load<T>(tabs);
    __shared__ uint32_t xt[256];
    xt[threadIdx.x] = gn_pair(kvalues_iq4nl[threadIdx.x & 15], kvalues_iq4nl[threadIdx.x >> 4]);
    __syncthreads();
    const int ng = K / 16;
    for (long g = (long)blockIdx.x * blockDim.x + threadIdx.x; g < nrows * ng; g += (long)gridDim.x * blockDim.x) {
        const long r = g / ng;
        const int k = (int)(g % ng) * 16;
        uint4 v0, v1;
        float d, m, d0, m0, d1, m1;
        int q[16];
        dqs<T>(W + r * rb, k, v0, v1, d, m, tb, xt);
        dqi<T>(W + r * rb, k / 256, (k % 256) / 8, q, d0, m0, tb);
        dqi<T>(W + r * rb, k / 256, (k % 256) / 8 + 1, q + 8, d1, m1, tb);
        const uint32_t u[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        unsigned nb = (d != d0) + (m != m0);
        for (int e = 0; e < 16; ++e) {
            const uint32_t w = u[e / 2] >> (16 * (e % 2));
            const float f = __half2float(__ushort_as_half((unsigned short)(w & 0xffff)));
            if (f != (float)q[e]) {
                ++nb;
                if (atomicCAS(first, -1, (int)g) == -1) first[1] = e, first[2] = q[e], first[3] = (int)f;
            }
        }
        if (nb) atomicAdd(bad, nb);
    }
}
template <int T> void dqs_check(const DW& w) {
    if constexpr (gh_type<T>()) {
        unsigned* bad;
        int* first;
        CK(cudaMallocManaged(&bad, 4));
        CK(cudaMallocManaged(&first, 16));
        *bad = 0;
        first[0] = -1;
        k_dqs_check<T><<<512, 256>>>(w.d, w.row_bytes, (long)w.M * w.E, (int)w.K, bad, first);
        CK(cudaDeviceSynchronize());
        if (*bad) printf("  dqs check: %u bad; first group %d value %d: dqi %d dqs %d\n", *bad, first[0], first[1], first[2], first[3]);
        CK(cudaFree(bad));
        CK(cudaFree(first));
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: bench_gh MODEL LAYER [T] [ITERS] [filter]\n");
        return 1;
    }
    GGUF g(argv[1]);
    const int il = atoi(argv[2]);
    const int T = argc > 3 ? atoi(argv[3]) : 1024;
    const int iters = argc > 4 ? atoi(argv[4]) : 10;
    const char* filt = argc > 5 ? argv[5] : "";
    gemm_set_dbg(env_int("GH_DBG", 0));
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    gemm_init(T);
    matvec_init();
    const std::string pre = "blk." + std::to_string(il) + ".";
    const char* names[] = {"attn_qkv_gate.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
                           "attn_output.weight", "ssm_out.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
                           "ffn_down_shexp.weight", "hc_attn_up.weight", "hc_attn_down_inject.weight",
                           "hc_ffn_up.weight", "hc_ffn_down_inject.weight", "ffn_gate_exps.weight",
                           "ffn_up_exps.weight", "ffn_down_exps.weight"};
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int NU = 8, NE = 256, BT = 32;
    // routing: T tokens x 8 distinct experts, uniform
    std::vector<int> ids(T * NU);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < NU; ++k) {
            int e;
            bool dup;
            do {
                e = (int)(rng() % NE);
                dup = false;
                for (int q = 0; q < k; ++q) dup |= ids[t * NU + q] == e;
            } while (dup);
            ids[t * NU + k] = e;
        }
    }
    int *d_ids, *d_pairs, *d_toks, *d_nt;
    GTile* d_tiles;
    const int mt = moe_max_tiles(T, NU, NE, BT);
    CK(cudaMalloc(&d_ids, T * NU * 4));
    CK(cudaMalloc(&d_pairs, T * NU * 4));
    CK(cudaMalloc(&d_toks, T * NU * 4));
    CK(cudaMalloc(&d_nt, 4));
    CK(cudaMalloc(&d_tiles, mt * sizeof(GTile)));
    CK(cudaMemcpy(d_ids, ids.data(), T * NU * 4, cudaMemcpyHostToDevice));
    moe_build_tiles(d_ids, T, NU, NE, BT, d_pairs, d_toks, d_tiles, d_nt, st);
    {  // tile builder against a CPU reference (pairs grouped by expert in pair order, tiles of BT)
        std::vector<int> rp, rt;
        std::vector<GTile> rtl;
        for (int e = 0; e < NE; ++e) {
            const int s0 = (int)rp.size();
            for (int p = 0; p < T * NU; ++p)
                if (ids[p] == e) rp.push_back(p), rt.push_back(p / NU);
            const int c = (int)rp.size() - s0;
            for (int s = 0; s < c; s += BT) rtl.push_back(GTile{e, s0 + s, std::min(BT, c - s)});
        }
        std::vector<int> gp(T * NU), gt(T * NU);
        std::vector<GTile> gtl(rtl.size());
        int gn = 0;
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(gp.data(), d_pairs, T * NU * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(gt.data(), d_toks, T * NU * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&gn, d_nt, 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(gtl.data(), d_tiles, rtl.size() * sizeof(GTile), cudaMemcpyDeviceToHost));
        bool ok = gn == (int)rtl.size() && gp == rp && gt == rt;
        for (size_t i = 0; ok && i < rtl.size(); ++i)
            ok = gtl[i].e == rtl[i].e && gtl[i].start == rtl[i].start && gtl[i].cnt == rtl[i].cnt;
        printf("tile builder: %s (%d tiles)\n", ok ? "matches the reference" : "MISMATCH", gn);
        cudaEvent_t a, b;
        CK(cudaEventCreate(&a));
        CK(cudaEventCreate(&b));
        CK(cudaEventRecord(a, st));
        for (int i = 0; i < 20; ++i) moe_build_tiles(d_ids, T, NU, NE, BT, d_pairs, d_toks, d_tiles, d_nt, st);
        CK(cudaEventRecord(b, st));
        CK(cudaEventSynchronize(b));
        float ms;
        CK(cudaEventElapsedTime(&ms, a, b));
        printf("tile builder: %.1f us per call\n", ms * 1000 / 20);
    }
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    printf("%-28s %-6s %5s %5s %3s | %8s %8s %8s | %6s %6s | %9s %9s | %9s %9s\n", "matrix", "type", "K", "M", "E",
           "fp32 ms", "H ms", "N ms", "H TF/s", "N TF/s", "H rms", "N rms", "H max", "N max");
    for (const char* nm : names) {
        const std::string n = pre + nm;
        const GTensor* gt = g.tensor(n);
        if (!gt || (filt[0] && !strstr(nm, filt))) continue;
        DW w = up(*gt);
        const bool exps = gt->ne[2] > 1;
        // the model's repacks (model.cu)
        if (!exps && (ends(n, ".attn_qkv_gate.weight") || ends(n, ".ssm_out.weight") || ends(n, ".attn_q.weight") ||
                      ends(n, ".attn_output.weight")) &&
            ls_of(w.type) && w.K % 2048 == 0)
            w.type = ls_repack(w.type, (uint8_t*)w.d, w.K, w.M, st);
        else if (!exps && w.type == T_Q8_0 && w.K % 256 == 0 &&
                 (ends(n, "_down_inject.weight") || ends(n, ".hc_attn_up.weight") || ends(n, ".hc_ffn_up.weight") ||
                  ends(n, "_shexp.weight")))
            w.type = ls_repack(w.type, (uint8_t*)w.d, w.K, w.M, st);
        else if (exps && w.type == T_IQ3_S && (w.K == 2048 || w.K == 512))
            w.type = i3l_repack((uint8_t*)w.d, w.K, w.M * w.E, st);
        gemm_h2_check(w, n.c_str());
        switch (w.type) {
            case T_I3L8: dqs_check<T_I3L8>(w); break;
            case T_I3L: dqs_check<T_I3L>(w); break;
            case T_Q5L: dqs_check<T_Q5L>(w); break;
            case T_Q8L: dqs_check<T_Q8L>(w); break;
            case T_Q4L: dqs_check<T_Q4L>(w); break;
            case T_Q6L: dqs_check<T_Q6L>(w); break;
            case T_I4L: dqs_check<T_I4L>(w); break;
            case T_IQ2_XXS: dqs_check<T_IQ2_XXS>(w); break;
            case T_IQ2_XS: dqs_check<T_IQ2_XS>(w); break;
            case T_IQ2_S: dqs_check<T_IQ2_S>(w); break;
            case T_IQ3_XXS: dqs_check<T_IQ3_XXS>(w); break;
            default: break;
        }
        const bool down = exps && ends(n, "ffn_down_exps.weight");
        const int xrows = down ? T * NU : T;
        std::vector<float> hx((size_t)xrows * w.K);
        for (auto& v : hx) v = nd(rng) * 0.5f;
        float *X, *Y;
        const int ldy = (int)w.M;
        const size_t ny = (size_t)(exps ? T * NU : T) * ldy;
        CK(cudaMalloc(&X, hx.size() * 4));
        CK(cudaMalloc(&Y, ny * 4));
        CK(cudaMemcpy(X, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        auto run = [&]() {
            if (!exps)
                gemm(w, X, Y, T, ldy, 0, st);
            else if (!down)
                gemm_tiles(w, X, (int)w.K, d_toks, Y, ldy, d_pairs, d_tiles, d_nt, mt, 0, st, BT, 1, nullptr, 0, T);
            else
                gemm_tiles(w, X, (int)w.K, d_pairs, Y, ldy, d_pairs, d_tiles, d_nt, mt, 0, st, BT, 1, nullptr, 0, T * NU);
        };
        auto timed = [&](std::vector<float>& out) {
            CK(cudaMemsetAsync(Y, 0, ny * 4, st));
            run();
            CK(cudaStreamSynchronize(st));
            out.resize(ny);
            CK(cudaMemcpy(out.data(), Y, ny * 4, cudaMemcpyDeviceToHost));
            CK(cudaEventRecord(e0, st));
            for (int i = 0; i < iters; ++i) run();
            CK(cudaEventRecord(e1, st));
            CK(cudaEventSynchronize(e1));
            float ms;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            return ms / iters;
        };
        std::vector<float> yr, yh, yn;
        gemm_set_h2(0);
        const float tr = timed(yr);
        gemm_set_h2(1);
        gemm_set_n(0);
        const float th = timed(yh);
        gemm_set_n(1);
        const float tn = timed(yn);
        double s2 = 0, dh = 0, dn = 0, mh = 0, mn = 0;
        for (size_t i = 0; i < ny; ++i) {
            s2 += (double)yr[i] * yr[i];
            const double a = yh[i] - yr[i], b = yn[i] - yr[i];
            dh += a * a;
            dn += b * b;
            mh = std::max(mh, std::fabs(a));
            mn = std::max(mn, std::fabs(b));
        }
        const double rms = std::sqrt(s2 / ny);
        const double flop = 2.0 * w.K * w.M * (exps ? (double)T * NU : (double)T);
        printf("%-28s %-6u %5ld %5ld %3ld | %8.3f %8.3f %8.3f | %6.2f %6.2f | %9.2e %9.2e | %9.2e %9.2e\n", nm, w.type,
               (long)w.K, (long)w.M, (long)w.E, tr, th, tn, flop / th / 1e9, flop / tn / 1e9,
               std::sqrt(dh / ny) / rms, std::sqrt(dn / ny) / rms, mh / rms, mn / rms);
        CK(cudaFree(X));
        CK(cudaFree(Y));
        CK(cudaFree((void*)w.d));
    }
    return 0;
}
