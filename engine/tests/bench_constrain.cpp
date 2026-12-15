// bench_constrain: the cost of constrained output on the CPU, and a consistency check of the masks.
//
//   bench_constrain VOCAB.bin GRAMMAR.txt ANSWERS.txt [--random 256] [--masks 1]
//
// VOCAB.bin: int32 n_vocab, int32 n, then per token: uint8 special, uint32 length, bytes (server/tests/test_constrain.py
// writes it). ANSWERS.txt: answers that satisfy the grammar, one per line, as token ids (end token included or not).
// For every answer, with a fresh constraint (cold caches, as a request starts):
//  - check: allows(t) + advance(t) for each token, the cost on every token of a constrained answer;
//  - mask: next_allowed() at each position, the cost of the step that has to resample (the model's token not allowed);
//  - consistency: at each position, --random token ids and the answer's own token: allows() must agree with the mask.
#include "../src/constrain.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

using namespace solo;
using clk = std::chrono::steady_clock;

static double pct(std::vector<double> v, double p) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, (size_t)(p * (v.size() - 1) + 0.5))];
}
static double mean(const std::vector<double>& v) {
    double s = 0;
    for (double x : v) s += x;
    return v.empty() ? 0 : s / v.size();
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: bench_constrain VOCAB.bin GRAMMAR.txt ANSWERS.txt [--random N]\n");
        return 2;
    }
    int nrand = 256, masks = 1;
    for (int i = 4; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--random")) nrand = atoi(argv[i + 1]);
        if (!strcmp(argv[i], "--masks")) masks = atoi(argv[i + 1]);  // 0: checks only, as on a step whose token is allowed
    }
    FILE* f = fopen(argv[1], "rb");
    if (!f) return 2;
    int nv, n;
    if (fread(&nv, 4, 1, f) != 1 || fread(&n, 4, 1, f) != 1) return 2;
    std::vector<std::string> toks(n);
    std::vector<uint8_t> special(n);
    std::vector<int> eog;
    for (int i = 0; i < n; ++i) {
        uint32_t len;
        if (fread(&special[i], 1, 1, f) != 1 || fread(&len, 4, 1, f) != 1) return 2;
        toks[i].resize(len);
        if (len && fread(&toks[i][0], 1, len, f) != len) return 2;
        if (special[i] && (toks[i] == "<|im_end|>" || toks[i] == "<|endoftext|>")) eog.push_back(i);
    }
    fclose(f);
    std::ifstream gf(argv[2]);
    std::stringstream gs;
    gs << gf.rdbuf();
    auto t0 = clk::now();
    auto vocab = std::make_shared<Vocab>(toks, special, nv);
    const double vocab_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    t0 = clk::now();
    std::shared_ptr<const Grammar> g;
    try {
        g = Grammar::compile(gs.str());
    } catch (const std::exception& e) {
        fprintf(stderr, "grammar: %s\n", e.what());
        return 1;
    }
    const double compile_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    std::vector<std::vector<int>> answers;
    std::ifstream af(argv[3]);
    std::string line;
    while (std::getline(af, line)) {
        std::istringstream ss(line);
        std::vector<int> v;
        int t;
        while (ss >> t) v.push_back(t);
        if (!v.empty()) answers.push_back(v);
    }
    std::vector<double> check_us, mask_cold_ms, mask_all_ms, first_mask_ms;
    long bad = 0, refused = 0, compared = 0, ends_ok = 0;
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    for (const auto& a : answers) {
        Constraint::Options o;
        o.eog = eog;
        Constraint c(vocab, g, o);
        std::vector<char> seen_cfg;
        for (size_t k = 0; k < a.size(); ++k) {
            const int t = a[k];
            // the mask here (as a resample would ask for it), and allows() against it
            if (masks) {
                const long h0 = c.counters.mask_hits;
                auto m0 = clk::now();
                const uint32_t* m = c.next_allowed();
                const double ms = std::chrono::duration<double, std::milli>(clk::now() - m0).count();
                mask_all_ms.push_back(ms);
                if (k == 0) first_mask_ms.push_back(ms);
                if (c.counters.mask_hits == h0) mask_cold_ms.push_back(ms);
                std::vector<uint32_t> mask(m, m + (nv + 31) / 32);
                for (int r = 0; r <= nrand; ++r) {
                    int q;
                    if (r == nrand) q = t;
                    else {
                        rng ^= rng << 13, rng ^= rng >> 7, rng ^= rng << 17;
                        q = (int)(rng % (uint64_t)nv);
                    }
                    const uint64_t s = c.save();
                    const bool al = c.allows(q);
                    c.restore(s);
                    const bool in = (mask[q >> 5] >> (q & 31)) & 1;
                    compared++;
                    if (al != in) {
                        if (bad < 10)
                            fprintf(stderr, "mismatch at token %zu: id %d '%s' allows %d mask %d\n", k, q, toks[q].c_str(), al, in);
                        bad++;
                    }
                }
            }
            auto c0 = clk::now();
            const bool ok = c.allows(t);
            if (ok) c.advance(t);
            check_us.push_back(std::chrono::duration<double, std::micro>(clk::now() - c0).count());
            if (!ok) {
                if (refused < 5) fprintf(stderr, "the answer's token %zu (%d '%s') is not allowed\n", k, t, toks[t].c_str());
                refused++;
                break;
            }
        }
        ends_ok += c.complete();
    }
    long ntok = 0;
    for (auto& a : answers) ntok += a.size();
    printf("vocab %d tokens: trie in %.0f ms; grammar %zu NFA states, compiled in %.1f ms\n", nv, vocab_ms, g->st.size(), compile_ms);
    printf("answers %zu, tokens %ld: refused %ld, complete at the end %ld\n", answers.size(), ntok, refused, ends_ok);
    printf("check (allows + advance) per token: mean %.2f us, p50 %.2f, p99 %.2f, max %.1f us\n", mean(check_us), pct(check_us, .5),
           pct(check_us, .99), pct(check_us, 1));
    printf("mask per position: mean %.3f ms, p50 %.3f, p99 %.3f, max %.2f ms (cold only: %zu, mean %.3f, max %.2f; first of an answer: mean %.2f)\n",
           mean(mask_all_ms), pct(mask_all_ms, .5), pct(mask_all_ms, .99), pct(mask_all_ms, 1), mask_cold_ms.size(), mean(mask_cold_ms),
           pct(mask_cold_ms, 1), mean(first_mask_ms));
    printf("consistency: %ld allows/mask comparisons, %ld mismatches\n", compared, bad);
    printf("%s\n", bad || refused ? "FAIL" : "PASS");
    return bad || refused ? 1 : 0;
}
