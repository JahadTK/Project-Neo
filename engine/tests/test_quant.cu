// Project Neo test: every weight type of the model file, dequantized on the GPU (dequant.cuh) and multiplied
// (matvec.cu), against llama.cpp's ggml (CPU) reference:
//   - dequantization: GPU values vs ggml's to_float, bit for bit;
//   - dot products: GPU matvec vs an fp64 dot over ggml's dequantized rows (fp32 rounding tolerance), and vs
//     ggml's CPU vec_dot (which quantizes the activations to its vec_dot_type, so it differs more).
// usage: test_quant MODEL.gguf
#include "../src/gguf.h"
#include "../src/matvec.h"
#include "../src/qtypes.h"
#include "../src/util.h"

#include "ggml.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstring>
#include <map>
#include <random>
#include <vector>

using namespace solo;

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s MODEL.gguf\n", argv[0]);
        return 2;
    }
    ggml_cpu_init();
    GGUF g(argv[1]);
    std::map<uint32_t, std::vector<const GTensor*>> by_type;
    for (auto& kv : g.tensors) {
        const GTensor& t = kv.second;
        if (t.ne[0] % 256 == 0 && t.ne[1] >= 8) by_type[t.type].push_back(&t);
    }
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.f, 1.f);
    int fails = 0;
    printf("%-8s %-36s %6s %10s %12s %12s %12s\n", "type", "tensor", "rows", "dq_exact", "dq_maxdiff", "dot_rel64",
           "dot_relggml");
    for (auto& kv : by_type) {
        uint32_t type = kv.first;
        // two tensors per type: the first and the last listed (different layers)
        std::vector<const GTensor*> pick = {kv.second.front()};
        if (kv.second.size() > 1) pick.push_back(kv.second.back());
        for (const GTensor* t : pick) {
            const int64_t K = t->ne[0];
            const int64_t rows_all = t->ne[1] * t->ne[2] * t->ne[3];
            const int64_t R = std::min<int64_t>(rows_all, 512);
            const int64_t r0 = (rows_all - R) / 2;  // from the middle
            const size_t rb = row_bytes(type, K);
            const uint8_t* src = t->data + r0 * rb;

            // GPU copy of the rows
            uint8_t* dW;
            float *dOut, *dX, *dY;
            CK(cudaMalloc(&dW, R * rb));
            CK(cudaMalloc(&dOut, R * K * sizeof(float)));
            CK(cudaMalloc(&dX, 8 * K * sizeof(float)));
            CK(cudaMalloc(&dY, 8 * R * sizeof(float)));
            CK(cudaMemcpy(dW, src, R * rb, cudaMemcpyHostToDevice));
            DW W;
            W.type = type;
            W.K = K;
            W.M = R;
            W.d = dW;
            W.row_bytes = rb;

            // dequantization
            std::vector<float> gpu(R * K), ref(R * K);
            dequant_rows(W, 0, R, dOut, 0);
            CK(cudaMemcpy(gpu.data(), dOut, R * K * sizeof(float), cudaMemcpyDeviceToHost));
            const ggml_type_traits* tr = ggml_get_type_traits((ggml_type)type);
            for (int64_t r = 0; r < R; ++r) {
                if (type == T_F32) memcpy(ref.data() + r * K, src + r * rb, K * 4);
                else tr->to_float(src + r * rb, ref.data() + r * K, K);
            }
            int64_t exact = 0;
            double maxdiff = 0;
            for (int64_t i = 0; i < R * K; ++i) {
                uint32_t a, b;
                memcpy(&a, &gpu[i], 4);
                memcpy(&b, &ref[i], 4);
                if (a == b) ++exact;
                maxdiff = std::max(maxdiff, (double)std::fabs(gpu[i] - ref[i]));
            }

            // dot products, 4 columns
            const int NC = 4;
            std::vector<float> x(NC * K), y(NC * R);
            for (auto& v : x) v = nd(rng);
            CK(cudaMemcpy(dX, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
            matvec(W, dX, dY, NC, (int)R, 0, 0);
            CK(cudaMemcpy(y.data(), dY, y.size() * 4, cudaMemcpyDeviceToHost));
            // also the 1-column path must agree with column 0 of the 4-column one exactly
            matvec(W, dX, dY, 1, (int)R, 0, 0);
            std::vector<float> y1(R);
            CK(cudaMemcpy(y1.data(), dY, R * 4, cudaMemcpyDeviceToHost));
            double rel64 = 0, relg = 0;
            int nc_mismatch = 0;
            const ggml_type_traits_cpu* tc = ggml_get_type_traits_cpu((ggml_type)type);
            const ggml_type vdt = tc->vec_dot_type;
            std::vector<uint8_t> xq(ggml_row_size(vdt, K));
            for (int c = 0; c < NC; ++c) {
                if (vdt == GGML_TYPE_F32)
                    memcpy(xq.data(), x.data() + c * K, K * 4);
                else
                    ggml_get_type_traits_cpu(vdt)->from_float(x.data() + c * K, xq.data(), K);
                for (int64_t r = 0; r < R; ++r) {
                    double s = 0, sa = 0;
                    for (int64_t k = 0; k < K; ++k) {
                        s += (double)ref[r * K + k] * x[c * K + k];
                        sa += std::fabs((double)ref[r * K + k] * x[c * K + k]);
                    }
                    float sg = 0;
                    tc->vec_dot((int)K, &sg, 0, src + r * rb, 0, xq.data(), 0, 1);
                    const double scale = std::max(sa, 1e-30);
                    rel64 = std::max(rel64, std::fabs(y[c * R + r] - s) / scale);
                    relg = std::max(relg, std::fabs(y[c * R + r] - (double)sg) / scale);
                    if (c == 0 && y1[r] != y[r]) ++nc_mismatch;
                }
            }
            const bool ok = exact == R * K && rel64 < 1e-5 && nc_mismatch == 0;
            if (!ok) ++fails;
            printf("%-8s %-36s %6lld %9.5f%% %12.3g %12.3g %12.3g %s%s\n", qinfo(type).name, t->name.c_str(),
                   (long long)R, 100.0 * exact / (R * K), maxdiff, rel64, relg, ok ? "ok" : "FAIL",
                   nc_mismatch ? " (1-col != 4-col)" : "");
            cudaFree(dW);
            cudaFree(dOut);
            cudaFree(dX);
            cudaFree(dY);
        }
    }
    printf("rel64: |gpu - fp64 dot| / sum|w*x|; relggml: same against ggml's CPU vec_dot\n");
    printf("%s\n", fails ? "SOME FAILED" : "ALL OK");
    return fails ? 1 : 0;
}
