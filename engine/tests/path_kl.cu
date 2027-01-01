// path_kl: teacher-forced quality of one forward path against a reference path, on a token file.
//
//   path_kl MODEL.gguf TOKENS --win W [--chunk 512] [--chunks N] [--batch N] [--deferred] [--ref-write FILE | --ref FILE]
//
// Each chunk of the token file is read from position 0 in windows of W tokens (W = 1: one token at a time, the decode
// path; W = 2..16: verify windows through the matvec kernels; --deferred: forward(..., deferred) then commit(W), as
// drafting runs a window whose drafts were all accepted). Positions [chunk/2, chunk - 1) of each chunk are scored on
// the next token: perplexity over all chunks. --ref-write stores the scored rows' logits (fp32); --ref reads them and
// compares this path's rows with them: KL(ref || this), |delta logprob| of the next token, top-1 agreement.
// Run one process per setting (the NEO_* switches are read once).
#include "../src/model.h"
#include "../src/util.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace neo;

namespace {
double q(std::vector<double> v, double p) {
    if (v.empty()) return NAN;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, (size_t)(p * (v.size() - 1) + 0.5))];
}
void logsm(const float* l, int V, std::vector<double>& o) {
    double mx = -1e300;
    for (int i = 0; i < V; ++i) mx = std::max(mx, (double)l[i]);
    double s = 0;
    for (int i = 0; i < V; ++i) s += exp((double)l[i] - mx);
    const double lse = mx + log(s);
    o.resize(V);
    for (int i = 0; i < V; ++i) o[i] = l[i] - lse;
}
int argmax(const float* l, int V) {
    int b = 0;
    for (int i = 1; i < V; ++i)
        if (l[i] > l[b]) b = i;
    return b;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: path_kl MODEL.gguf TOKENS --win W [--chunk 512] [--chunks N] [--deferred] [--ref-write F | --ref F]\n");
        return 2;
    }
    int W = 1, C = 512, NCH = 1 << 30, batch = 0;
    bool deferred = false;
    std::string refw, refr;
    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        auto val = [&] { return std::string(argv[++i]); };
        if (a == "--win") W = atoi(val().c_str());
        else if (a == "--chunk") C = atoi(val().c_str());
        else if (a == "--chunks") NCH = atoi(val().c_str());
        else if (a == "--deferred") deferred = true;
        else if (a == "--batch") batch = atoi(val().c_str());  // small: with NEO_KV_STREAM=1 NEO_KV_ALL=0 older rows are then streamed from batch + 2,560 tokens on
        else if (a == "--ref-write") refw = val();
        else if (a == "--ref") refr = val();
    }
    std::vector<int> toks;
    {
        std::ifstream f(argv[2]);
        int t;
        while (f >> t) toks.push_back(t);
    }
    ModelOptions mo;
    mo.max_ctx = C + 16;
    mo.max_batch = batch;
    mo.logit_rows = 16;
    Model m(argv[1], mo);
    m.warm_up();
    const int V = m.hp.n_vocab;
    const int nch = std::min(NCH, (int)toks.size() / C);
    FILE* fw = refw.empty() ? nullptr : fopen(refw.c_str(), "wb");
    FILE* fr = refr.empty() ? nullptr : fopen(refr.c_str(), "rb");
    std::vector<float> lg((size_t)C * V), rrow(V);
    std::vector<double> la, lb, kls, dlp;
    double nll = 0;
    long cnt = 0, agree = 0;
    const double t0 = now_s();
    for (int c = 0; c < nch; ++c) {
        const int* t = toks.data() + (size_t)c * C;
        m.reset();
        for (int p = 0; p < C; p += W) {
            const int w = std::min(W, C - p);
            if (w == 1 && !deferred) {
                m.forward(t + p, 1, p, lg.data() + (size_t)p * V, true);
            } else {
                m.forward(t + p, w, p, lg.data() + (size_t)p * V, true, true);
                m.commit(w);
            }
        }
        for (int i = C / 2; i < C - 1; ++i) {
            const float* l = lg.data() + (size_t)i * V;
            logsm(l, V, lb);
            nll -= lb[t[i + 1]];
            ++cnt;
            if (fw) fwrite(l, 4, V, fw);
            if (fr) {
                if (fread(rrow.data(), 4, V, fr) != (size_t)V) {
                    fprintf(stderr, "reference too short\n");
                    return 1;
                }
                logsm(rrow.data(), V, la);
                double kl = 0;
                for (int k = 0; k < V; ++k) kl += exp(la[k]) * (la[k] - lb[k]);
                kls.push_back(kl);
                dlp.push_back(fabs(la[t[i + 1]] - lb[t[i + 1]]));
                agree += argmax(rrow.data(), V) == argmax(l, V);
            }
        }
        fprintf(stderr, "[%d/%d] ppl %.4f\n", c + 1, nch, exp(nll / cnt));
    }
    printf("win %d%s: ppl %.4f over %ld tokens in %d chunks of %d (%.0f s)\n", W, deferred ? " deferred" : "", exp(nll / cnt), cnt,
           nch, C, now_s() - t0);
    if (fr) {
        double s = 0;
        for (double v : kls) s += v;
        printf("  vs ref: KL mean %.3e median %.3e p99 %.3e max %.3e | |dlp| median %.5f p99 %.4f max %.4f | top-1 agree %.2f%% (%ld of %ld)\n",
               s / kls.size(), q(kls, .5), q(kls, .99), q(kls, 1), q(dlp, .5), q(dlp, .99), q(dlp, 1), 100.0 * agree / cnt,
               cnt - agree, cnt);
    }
    if (fw) fclose(fw);
    if (fr) fclose(fr);
    return 0;
}
