// test_vision_gpu MMPROJ.gguf IMAGE [STEP]: the encoder on the card against the processor's, in the memory that a prompt step of STEP tokens
// (2048) lends: how far the rows are apart, and the time. No text model is loaded.
#include "../src/util.h"
#include "../src/vision.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>

using namespace neo;

int main(int argc, char** argv) {
    if (argc < 3) return fprintf(stderr, "usage: test_vision_gpu MMPROJ.gguf IMAGE [STEP]%c", 10), 2;
    const size_t T = argc > 3 ? atoi(argv[3]) : 2048;
    VisionEncoder enc(argv[1]);
    std::ifstream f(argv[2], std::ios::binary);
    const std::vector<char> d((std::istreambuf_iterator<char>(f)), {});
    VisLent l[4] = {{nullptr, T * 28672 * 4}, {nullptr, T * 16384 * 4}, {nullptr, T * 8192 * 4}, {nullptr, T * 8192 * 4}};
    for (auto& x : l) CK(cudaMalloc(&x.p, x.n));
    bool fits = false;
    const VisRunner card = [&](const VisJob& j) {
        if (!(fits = vision_gpu_fits(j, l))) return false;
        vision_gpu_run(j, l);
        return true;
    };
    double best = 1e9;
    VisionResult a;
    for (int i = 0; i < 4; ++i) a = enc.encode_bytes((const uint8_t*)d.data(), d.size(), &card), best = std::min(best, a.encode_ms);
    if (!fits) return printf("FAIL  a step of %zu tokens lends too little for %d tokens%c", T, a.n_tokens, 10), 1;
    const VisionResult again = enc.encode_bytes((const uint8_t*)d.data(), d.size(), &card), b = enc.encode_bytes((const uint8_t*)d.data(), d.size());
    double e = 0, s = 0, worst = 1;
    const size_t P = b.embd.size() / b.n_tokens;
    for (int t = 0; t < b.n_tokens; ++t) {
        double ab = 0, aa = 0, bb = 0;
        for (size_t i = t * P; i < (t + 1) * P; ++i) {
            const double x = a.embd[i], y = b.embd[i];
            e += (x - y) * (x - y), s += y * y, ab += x * y, aa += x * x, bb += y * y;
        }
        worst = std::min(worst, ab / std::sqrt(aa * bb));
    }
    const bool ok = std::sqrt(e / s) < 2e-3 && worst > .99999 && a.embd == again.embd;
    printf("%s  %d tokens, step %zu: card %.0f ms, processor %.0f ms; relative error %.1e, lowest cosine of a token %.7f, the same twice: %s%c", ok ? "ok  " : "FAIL", b.n_tokens, T, best,
           b.encode_ms, std::sqrt(e / s), worst, a.embd == again.embd ? "yes" : "NO", 10);
    return !ok;
}
