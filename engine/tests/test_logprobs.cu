// test_logprobs: the logprobs the engine reports against a reference computed on the CPU, in double, from the logits.
//
//   test_logprobs MODEL.gguf IDS.txt [--gen 160] [--temp 0] [--seed 1] [--ctx 8192]
//
// IDS.txt: prompts, one per line, as token ids separated by spaces. For each prompt:
//  1. exact: single-row forwards, then the logprobs kernel on their logits against the CPU's log-softmax of the same rows
//     (the chosen token and the top 20). The difference is only fp32 against fp64 arithmetic.
//  2. drafting: the prompt is answered with drafting on (MTP and n-gram lookup) and logprobs on. The answer is then
//     replayed window by window as the generator verified it (the same positions and window sizes, deferred, committed as
//     it committed), the logits copied to the host, and every generated token's reported values are compared with the
//     CPU's log-softmax of its row. This is the claim: the values are those of the verify pass that decided the token.
//     For scale, the same rows recomputed one token at a time (no drafting) are compared too; that differs by fp32 rounding
//     of the other path and is printed only.
//  3. off: the same answer with logprobs off is identical, token for token.
#include "../src/gen.h"
#include "../src/model.h"
#include "../src/util.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

using namespace solo;

namespace {

struct Ref {
    double lse;
    std::vector<int> top;
};

Ref reference(const float* l, int V, int k) {
    double mx = -1e300;
    for (int i = 0; i < V; ++i) mx = std::max(mx, (double)l[i]);
    double s = 0;
    for (int i = 0; i < V; ++i) s += exp((double)l[i] - mx);
    Ref r;
    r.lse = mx + log(s);
    std::vector<int> idx(V);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return l[a] > l[b] || (l[a] == l[b] && a < b); });
    r.top.assign(idx.begin(), idx.begin() + k);
    return r;
}

struct Diff {
    double max_lp = 0, max_top = 0;
    int n = 0, tok_bad = 0, top_order_bad = 0, top_set_missing = 0;
    bool bad(double tol) const { return max_lp > tol || max_top > tol || tok_bad || top_order_bad || top_set_missing; }
    void print(const char* what) const {
        printf("%s: %d rows, chosen max |d| %.2e, top-20 max |d| %.2e, token mismatches %d, order %d, missing %d\n", what, n, max_lp,
               max_top, tok_bad, top_order_bad, top_set_missing);
    }
};

// one reported entry against the reference row; tol_gap: neighbours closer than this may swap places
void compare(const TokLogprob& e, int tok, const float* l, int V, Diff& d, double tol_gap) {
    const Ref r = reference(l, V, LP_TOP);
    d.n++;
    if (e.tok != tok) d.tok_bad++;
    d.max_lp = std::max(d.max_lp, fabs(e.lp - ((double)l[tok] - r.lse)));
    for (int j = 0; j < e.n_top; ++j) {
        d.max_top = std::max(d.max_top, fabs(e.top_lp[j] - ((double)l[e.top[j]] - r.lse)));
        if (e.top[j] != r.top[j] && fabs((double)l[e.top[j]] - l[r.top[j]]) > tol_gap) d.top_order_bad++;
        if (j + 1 < e.n_top && e.top_lp[j] < e.top_lp[j + 1]) d.top_order_bad++;
        // a reference top token missing from the report counts only when it is clearly inside the top k
        if (std::find(e.top, e.top + e.n_top, r.top[j]) == e.top + e.n_top && j + 1 < e.n_top &&
            (double)l[r.top[j]] - l[r.top[e.n_top - 1]] > tol_gap)
            d.top_set_missing++;
    }
}

struct Win {
    int pos, K, n;  // the window's first position, its drafts, the tokens it decided
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: test_logprobs MODEL.gguf IDS.txt [--gen N] [--temp T] [--seed S] [--ctx N]\n");
        return 2;
    }
    int gen = 160, ctx = 8192;
    float temp = 0.f;
    uint64_t seed = 1;
    for (int i = 3; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--gen")) gen = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--temp")) temp = (float)atof(argv[i + 1]);
        else if (!strcmp(argv[i], "--seed")) seed = strtoull(argv[i + 1], nullptr, 10);
        else if (!strcmp(argv[i], "--ctx")) ctx = atoi(argv[i + 1]);
    }
    std::vector<std::vector<int>> prompts;
    {
        std::ifstream f(argv[2]);
        std::string line;
        while (std::getline(f, line)) {
            std::istringstream ss(line);
            std::vector<int> v;
            int t;
            while (ss >> t) v.push_back(t);
            if (!v.empty()) prompts.push_back(v);
        }
    }
    ModelOptions mo;
    mo.max_ctx = ctx;
    mo.max_batch = 0;
    mo.load_mtp = true;
    mo.logit_rows = 16;
    Model m(argv[1], mo);
    GenOptions go;
    Generator g(m, go, 0);
    m.warm_up();
    const int V = m.hp.n_vocab;
    SampleParams sp;
    sp.temp = temp;
    int fails = 0;
    Diff exact, replay, decode;
    long draft_rows = 0, accepted = 0;
    for (size_t pi = 0; pi < prompts.size(); ++pi) {
        const std::vector<int>& P = prompts[pi];
        // 2. the answer with drafting and logprobs on, and its verify windows
        g.reset();
        g.logprobs_k = LP_TOP;
        g.stop_toks.clear();
        g.budget = -1;
        g.prefill(P, sp, seed);
        std::vector<int> toks = {g.last()};
        std::vector<TokLogprob> lps = g.lp_out;
        std::vector<Win> wins;
        const GenStats s0 = g.stats;
        while ((int)toks.size() < gen) {
            std::vector<int> out;
            const long d0 = g.stats.drafted;
            const int pos = g.pos();
            g.step(out);
            if (g.lp_out.size() != out.size()) {
                fprintf(stderr, "prompt %zu: %zu tokens but %zu logprob entries\n", pi, out.size(), g.lp_out.size());
                return 1;
            }
            wins.push_back({pos, (int)(g.stats.drafted - d0), (int)out.size()});
            toks.insert(toks.end(), out.begin(), out.end());
            lps.insert(lps.end(), g.lp_out.begin(), g.lp_out.end());
        }
        draft_rows += g.stats.drafted - s0.drafted;
        accepted += g.stats.accepted - s0.accepted;
        const int N = (int)toks.size();
        // 3. logprobs off: the same tokens
        g.reset();
        g.logprobs_k = -1;
        g.prefill(P, sp, seed);
        std::vector<int> plain = {g.last()};
        while ((int)plain.size() < N) {
            std::vector<int> out;
            g.step(out);
            plain.insert(plain.end(), out.begin(), out.end());
        }
        plain.resize(N);
        if (plain != toks) {
            fprintf(stderr, "prompt %zu: the answer with logprobs on differs from the answer without\n", pi);
            fails++;
        }
        std::vector<int> full(P);
        full.insert(full.end(), toks.begin(), toks.end());
        // the replay: the prompt read, then each window as the generator ran it. A window's rows past the tokens it decided
        // came from drafts that were rejected; their values do not change the rows before them, so any token stands in.
        std::vector<float> lg((size_t)N * V), win(16 * (size_t)V);
        g.reset();
        m.forward(P.data(), (int)P.size(), 0, lg.data(), false);  // the prompt read (one chunk); its last row chose toks[0]
        int at = 1;
        for (const Win& w : wins) {
            std::vector<int> in(1 + w.K, 1000);
            for (int k = 0; k < w.n && k <= w.K; ++k) in[k] = full[w.pos + k];
            if (w.K == 0) m.forward(in.data(), 1, w.pos, win.data(), false);
            else {
                m.forward(in.data(), 1 + w.K, w.pos, win.data(), true, true);
                m.commit(w.n);
            }
            for (int k = 0; k < w.n && at < N; ++k, ++at) memcpy(lg.data() + (size_t)at * V, win.data() + (size_t)k * V, (size_t)V * 4);
        }
        for (int j = 0; j < N; ++j) compare(lps[j], toks[j], lg.data() + (size_t)j * V, V, replay, 1e-6);
        // for scale: one token at a time (twice with LP_ANALYZE, which writes a row per position to compare the paths)
        static const char* analyze = getenv("LP_ANALYZE");
        std::vector<float> lgd((size_t)N * V), lgd2(analyze ? (size_t)N * V : 0);
        for (int run = 0; run < (analyze ? 2 : 1); ++run) {
            float* dst = run ? lgd2.data() : lgd.data();
            g.reset();
            m.forward(full.data(), (int)P.size(), 0, dst, false);
            for (int j = 1; j < N; ++j) m.forward(full.data() + P.size() - 1 + j, 1, (int)P.size() - 1 + j, dst + (size_t)j * V, false);
        }
        for (int j = 0; j < N; ++j) compare(lps[j], toks[j], lgd.data() + (size_t)j * V, V, decode, 0.05);
        if (analyze) {
            // per position: the window column that decided it, the window's drafts and decided tokens, the chosen token's
            // logprob on both paths, KL(verify || one-at-a-time) over the whole vocabulary, the top-1 tokens, and the gap
            // between two one-at-a-time runs
            std::vector<int> col(N, -1), wk(N, -1), wn(N, -1);
            int a2 = 1;
            for (const Win& w : wins)
                for (int k = 0; k < w.n && a2 < N; ++k, ++a2) col[a2] = k, wk[a2] = w.K, wn[a2] = w.n;
            FILE* af = fopen(analyze, pi ? "a" : "w");
            if (!pi) fprintf(af, "prompt\tpos\tcol\tK\tn\tlp_verify\tlp_decode\tkl\ttop1_verify\ttop1_decode\tlp_decode2\tmaxdiff_decode2\n");
            for (int j = 0; j < N; ++j) {
                const float *a = lg.data() + (size_t)j * V, *b = lgd.data() + (size_t)j * V, *c = lgd2.data() + (size_t)j * V;
                const Ref ra = reference(a, V, 1), rb = reference(b, V, 1), rc = reference(c, V, 1);
                double kl = 0, md2 = 0;
                for (int i = 0; i < V; ++i) {
                    const double la = a[i] - ra.lse, lb = b[i] - rb.lse;
                    kl += exp(la) * (la - lb);
                    md2 = std::max(md2, fabs((double)b[i] - c[i]));
                }
                fprintf(af, "%zu\t%d\t%d\t%d\t%d\t%.6f\t%.6f\t%.6e\t%d\t%d\t%.6f\t%.3e\n", pi, j, col[j], wk[j], wn[j], a[toks[j]] - ra.lse,
                        b[toks[j]] - rb.lse, kl, ra.top[0], rb.top[0], c[toks[j]] - rc.lse, md2);
            }
            fclose(af);
        }
        // 1. exact: single rows, the kernel against the CPU on the very same logits
        std::vector<float> row(V);
        int pos = (int)full.size() - 1;
        int t = full.back();
        for (int r = 0; r < 4; ++r, ++pos) {
            m.forward(&t, 1, pos, row.data(), false);
            int tok;
            m.sample(1, sp, seed, &tok, nullptr);
            TokLogprob e;
            m.logprobs(1, LP_TOP, &e);
            compare(e, tok, row.data(), V, exact, 1e-6);
            t = tok;
        }
        fprintf(stderr, "prompt %zu: %zu prompt tokens, %d generated in %zu steps\n", pi, P.size(), N, wins.size());
    }
    exact.print("exact (the kernel against the CPU on the same logits)");
    printf("drafting: %ld drafted, %ld accepted\n", draft_rows, accepted);
    replay.print("drafted answer (reported against the verify windows replayed)");
    printf("for scale only, the same rows recomputed one token at a time: chosen max |d| %.2e, top-20 max |d| %.2e\n", decode.max_lp,
           decode.max_top);
    if (exact.bad(1e-4)) fails++;
    if (replay.bad(1e-4)) fails++;
    printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
