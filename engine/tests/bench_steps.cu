// bench_steps: the cost of one forward step against the number of columns it carries, at several context depths, split by
// part (the engine's own NEO_PROF marks). For sizing a step that serves several conversations at once.
//
//   bench_steps MODEL.gguf --tokens IDS.txt [--ctx 65536] [--batch N] [--depths 1024,16384,60000] [--ns 1,2,4,...] [--eids FILE]
//               [--prefill 4096,16384,...] (whole fresh prompts with the MTP catch-up, before the step table)
//
// Build with -DNEO_TIMING=ON (the hooks compile out otherwise); run with NEO_PROF=1. n <= 16 goes through the draft-verify
// path the generator uses (deferred, all logits, sampled), larger n through the prompt path. After each call the sequence
// is rolled back to the depth, so every call sees the same context. Prints one line per (depth, n): wall ms, then ms per
// part, as CSV.
#include "../src/model.h"
#include "../src/util.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace solo;

static std::vector<int> ints(const std::string& s) {
    std::vector<int> v;
    std::stringstream ss(s);
    std::string x;
    while (std::getline(ss, x, ',')) v.push_back(atoi(x.c_str()));
    return v;
}

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    std::string model = argv[1], tokens_path;
    std::vector<int> depths = {1024, 16384, 60000};
    std::vector<int> prefill;  // --prefill N,...: whole prompts of N tokens the way the generator reads them
    std::vector<int> ns = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 128, 256, 512, 1024, 2048};
    ModelOptions mo;
    mo.max_ctx = 65536;
    mo.load_mtp = true;
    mo.logit_rows = 16;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto val = [&]() { return std::string(argv[++i]); };
        if (a == "--tokens") tokens_path = val();
        else if (a == "--ctx") mo.max_ctx = atoi(val().c_str());
        else if (a == "--batch") mo.max_batch = atoi(val().c_str());  // prompt tokens per call (0: as the engine chooses)
        else if (a == "--depths") depths = ints(val());
        else if (a == "--ns") ns = ints(val());
        else if (a == "--prefill") prefill = ints(val());
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    std::vector<int> toks;
    {
        std::ifstream f(tokens_path);
        int v;
        while (f >> v) toks.push_back(v);
    }
    Model m(model, mo);
    m.warm_up();
    const int B = m.opt.max_batch;
    SampleParams greedy;
    std::vector<int> s(64);
    // --prefill: fresh prompts of N tokens in chunks of the batch, each chunk followed by the MTP catch-up (as
    // Generator::prefill does, without its snapshots); prints tok/s and the time in the trunk forward and in the catch-up
    for (int N : prefill) {
        if (N > (int)toks.size() || N > mo.max_ctx) continue;
        for (int r = 0; r < 2; ++r) {
            m.reset();
            m.set_positions(nullptr, 0, 0);
            m.mtp_reset();
            CK(cudaDeviceSynchronize());
            double tf = 0, tm = 0;
            const double t0 = now_s();
            for (int c = 0; c < N; c += B) {
                const int n = std::min(B, N - c);
                const double a = now_s();
                m.forward(toks.data() + c, n, c, nullptr, false);
                const double b = now_s();
                m.mtp_catchup(toks.data() + c, n, c);
                CK(cudaDeviceSynchronize());
                tf += b - a;
                tm += now_s() - b;
            }
            const double tt = now_s() - t0;
            printf("prefill,%d,run%d,%.1f tok/s,total %.1f ms,forward %.1f ms,mtp %.1f ms\n", N, r, N / tt, tt * 1e3, tf * 1e3, tm * 1e3);
            fflush(stdout);
        }
    }
    printf("depth,n,path,reps,wall_ms_mean,wall_ms_best,part=ms...\n");
    for (int depth : depths) {
        if (depth + 2048 > (int)toks.size() || depth + 2048 > mo.max_ctx) {
            fprintf(stderr, "depth %d: not enough tokens or context\n", depth);
            continue;
        }
        m.reset();
        m.set_positions(nullptr, 0, 0);
        const double tf = now_s();
        for (int c = 0; c < depth; c += B) m.forward(toks.data() + c, std::min(B, depth - c), c, nullptr, false);
        fprintf(stderr, "depth %d filled in %.1f s\n", depth, now_s() - tf);
        for (int n : ns) {
            if (n > B) continue;
            const bool verify = n <= 16;
            const int reps = n <= 64 ? 10 : n <= 512 ? 4 : 2;
            auto call = [&](int r) {
                const int* t = toks.data() + depth + (r % 7);  // a little variety, as real columns have
                if (n == 1) {
                    m.forward(t, 1, depth, nullptr, false);
                    m.sample(1, greedy, 0, s.data(), nullptr);
                } else if (verify) {
                    m.forward(t, n, depth, nullptr, true, true);
                    m.sample(n, greedy, 0, s.data(), nullptr);
                } else {
                    m.forward(t, n, depth, nullptr, false);
                }
            };
            call(0);  // warm
            m.rollback(depth);
            m.prof_set_T(n);
            int calls = 0;
            m.prof_take(&calls);
            double best = 1e30, sum = 0;
            for (int r = 1; r <= reps; ++r) {
                const double t0 = now_s();
                call(r);
                const double ms = (now_s() - t0) * 1e3;
                m.rollback(depth);  // not timed
                sum += ms;
                best = std::min(best, ms);
            }
            const auto parts = m.prof_take(&calls);
            printf("%d,%d,%s,%d,%.3f,%.3f", depth, n, verify ? "verify" : "prompt", reps, sum / reps, best);
            for (auto& p : parts) printf(",%s=%.3f", p.first.c_str(), calls ? p.second / calls : 0.0);
            printf("\n");
            fflush(stdout);
        }
    }
    return 0;
}
