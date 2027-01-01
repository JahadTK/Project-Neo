// Project Neo command-line runner: prompt logits, greedy generation and timing.
//   neo_cli MODEL.gguf --tokens IDS.txt [--gen N] [--out PREFIX] [--ctx N] [--batch T] [--f16kv]
//            [--no-prompt-logits] [--ppl CHUNK] [--windows]
//            [--image-rows FILE --image-meta FILE [--force IDS.txt]] [--image IMG --mmproj MMPROJ.gguf]
// Writes PREFIX.logits (fp32 [n_prompt][n_vocab]) and PREFIX.gen (greedy ids). --ppl CHUNK instead scores the
// token file in independent chunks of CHUNK tokens (llama-perplexity's method: the second half of each chunk).
// --image-rows: one image in the prompt (ref_mtmd's .meta and the rows to use, fp32 [n_img][n_embd]); then PREFIX.logits
// holds only the --gen answer positions (row 0 = the prompt's last), each fed the greedy token or, with --force, the given one.
// --image: the same with our own encoder: the token file has one <|image_pad|> where the image goes, which becomes its
// nx*ny tokens (as the server does it), with the rows and grid from encoding IMG.
#include <map>
#include <array>
#include "../src/gen.h"
#include "../src/model.h"
#include "../src/util.h"
#include "../src/vision.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <vector>

namespace neo { void gen_prof_dump(); }
using namespace neo;

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: see source\n");
        return 2;
    }
    std::string model = argv[1], tokens_path, out = "neo", img_rows, img_meta, force_path, image, mmproj;
    int gen = 0, ppl = 0, skip = 0;
    bool spec = false, windows = false;
    GenOptions go;
    go.mtp = false;
    SampleParams sp;
    bool prompt_logits = true;
    ModelOptions mo;
    mo.max_ctx = 8192;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto val = [&]() { return std::string(argv[++i]); };
        if (a == "--tokens") tokens_path = val();
        else if (a == "--gen") gen = atoi(val().c_str());
        else if (a == "--out") out = val();
        else if (a == "--ctx") mo.max_ctx = atoi(val().c_str());
        else if (a == "--batch") mo.max_batch = atoi(val().c_str());
        else if (a == "--f16kv") mo.kv_int8 = false;
        else if (a == "--no-prompt-logits") prompt_logits = false;
        else if (a == "--ppl") ppl = atoi(val().c_str());
        else if (a == "--skip") skip = atoi(val().c_str());
        else if (a == "--spec") spec = true;
        else if (a == "--windows") windows = true;
        else if (a == "--mtp") { mo.load_mtp = true; go.mtp = true; }
        else if (a == "--no-lookup") go.lookup = false;
        else if (a == "--mtp-max") go.mtp_max = atoi(val().c_str());
        else if (a == "--gate") go.mtp_gate = atof(val().c_str());
        else if (a == "--temp") sp.temp = atof(val().c_str());
        else if (a == "--top-p") sp.top_p = atof(val().c_str());
        else if (a == "--top-k") sp.top_k = atoi(val().c_str());
        else if (a == "--image-rows") img_rows = val();
        else if (a == "--image-meta") img_meta = val();
        else if (a == "--force") force_path = val();
        else if (a == "--image") image = val();
        else if (a == "--mmproj") mmproj = val();
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    std::vector<int> toks;
    {
        std::ifstream f(tokens_path);
        int v;
        while (f >> v) toks.push_back(v);
    }
    Model m(model, mo);
    if (env_int("NEO_WARMUP", 0)) m.warm_up();  // as the server does
    const int V = m.hp.n_vocab;

    std::vector<float> enc_rows;  // --image: our encoder's rows
    int img_at = 0, nx = 0, ny = 0, n_img = 0;
    if (!image.empty()) {
        VisionEncoder ve(mmproj);
        const VisionResult r = ve.encode_file(image);
        const int pad = m.hp.ple_image;
        auto at = std::find(toks.begin(), toks.end(), pad);
        if (at == toks.end()) {
            fprintf(stderr, "--image: the token file has no <|image_pad|> (%d)\n", pad);
            return 1;
        }
        img_at = (int)(at - toks.begin()), nx = r.nx, ny = r.ny, n_img = r.n_tokens;
        toks.insert(at, n_img - 1, pad);
        enc_rows = r.embd;
        fprintf(stderr, "image %s: %dx%d tokens, encoded in %.0f ms\n", image.c_str(), nx, ny, r.encode_ms);
    }
    if (!img_rows.empty() || !image.empty()) {
        // positions as llama.cpp's mtmd gives them: the image's tokens (t = pos_0, row, column), the text after it from
        // pos_0 + max(nx, ny)
        if (image.empty()) {
            std::ifstream f(img_meta);
            std::string k;
            while (f >> k) {
                if (k == "img_at") f >> img_at;
                else if (k == "nx") f >> nx;
                else if (k == "ny") f >> ny;
                else if (k == "n_img") f >> n_img;
            }
        }
        const int n = (int)toks.size(), E = m.hp.n_embd;
        std::vector<float> rows((size_t)n * E, 0.0f);
        {
            FILE* f = image.empty() ? fopen(img_rows.c_str(), "rb") : nullptr;
            if (!image.empty()) memcpy(&rows[(size_t)img_at * E], enc_rows.data(), (size_t)n_img * E * 4);
            else if (!f || fread(&rows[(size_t)img_at * E], 4, (size_t)n_img * E, f) != (size_t)n_img * E) {
                fprintf(stderr, "cannot read %d image rows from %s\n", n_img, img_rows.c_str());
                return 1;
            }
            if (f) fclose(f);
        }
        std::vector<int> pos4((size_t)4 * n);
        for (int i = 0; i < n; ++i) {
            int t = i, y = i, x = i, z = i;
            if (i >= img_at && i < img_at + n_img) {
                const int k = i - img_at;
                t = img_at; y = img_at + k / nx; x = img_at + k % nx; z = 0;
            } else if (i >= img_at + n_img) {
                t = y = x = z = img_at + std::max(nx, ny) + (i - img_at - n_img);
            }
            pos4[i] = t; pos4[(size_t)n + i] = y; pos4[(size_t)2 * n + i] = x; pos4[(size_t)3 * n + i] = z;
        }
        std::vector<int> forced;
        if (!force_path.empty()) {
            std::ifstream f(force_path);
            int v;
            while (f >> v) forced.push_back(v);
            gen = std::min(gen, (int)forced.size());
        }
        m.reset();
        if (env_int("NEO_CLI_SEQPOS", 0)) m.set_positions(nullptr, 0, 0);  // test: plain positions, no 2-D grid
        else m.set_positions(pos4.data(), n, pos4[n - 1] + 1 - n);
        m.set_embed_override(rows.data(), n);
        std::vector<float> last(V);
        const double t0 = now_s();
        m.forward(toks.data(), n, 0, last.data(), false);
        m.set_embed_override(nullptr, 0);
        fprintf(stderr, "prompt: %d tokens (image at %d, %dx%d) in %.3f s\n", n, img_at, nx, ny, now_s() - t0);
        FILE* fl = fopen((out + ".logits").c_str(), "wb");
        FILE* fg = fopen((out + ".gen").c_str(), "w");
        int pos = n;
        for (int g = 0; g < gen; ++g) {
            fwrite(last.data(), 4, V, fl);
            int best = 0;
            for (int i = 1; i < V; ++i) if (last[i] > last[best]) best = i;
            fprintf(fg, "%d\n", best);
            int tok = forced.empty() ? best : forced[g];
            m.forward(&tok, 1, pos++, last.data(), false);
        }
        fclose(fl);
        fclose(fg);
        return 0;
    }

    if (ppl > 0) {
        // llama-perplexity: chunks of ppl tokens, score tokens [ppl/2, ppl) of each from the logits before them
        const int nch = (int)toks.size() / ppl;
        const int B = std::min(ppl, m.opt.max_batch);  // read in prompt steps; the logits of those that are scored
        std::vector<float> lg((size_t)B * V);
        double nll = 0;
        int cnt = 0;
        double t0 = now_s();
        for (int c = 0; c < nch; ++c) {
            m.reset();
            for (int p = 0; p < ppl; p += B) {
                const int n = std::min(B, ppl - p);
                const bool scored = p + n > ppl / 2;
                m.forward(toks.data() + (size_t)c * ppl + p, n, p, scored ? lg.data() : nullptr, scored);
                for (int i = std::max(p, ppl / 2); i < std::min(p + n, ppl - 1); ++i) {
                    const float* l = lg.data() + (size_t)(i - p) * V;
                    float mx = l[0];
                    for (int k = 1; k < V; ++k) mx = std::max(mx, l[k]);
                    double s = 0;
                    for (int k = 0; k < V; ++k) s += std::exp((double)l[k] - mx);
                    const int nxt = toks[(size_t)c * ppl + i + 1];
                    nll += -(l[nxt] - mx - std::log(s));
                    ++cnt;
                }
            }
            fprintf(stderr, "[%d] %.4f\n", c + 1, std::exp(nll / cnt));
        }
        printf("ppl %.4f over %d tokens in %d chunks of %d (%.1f s)\n", std::exp(nll / cnt), cnt, nch, ppl,
               now_s() - t0);
        return 0;
    }

    if (windows) {
        // time of one decode step (forward + sampling, not committed) after the prompt, per window size: the same tokens at the
        // same position whatever the build, so only the kernels differ
        m.reset();
        const int n = (int)toks.size() - 16;
        m.forward(toks.data(), n, 0, nullptr, false);
        for (int T : {1, 2, 3, 4, 6, 8, 12, 16}) {
            std::vector<double> ms;
            int s[32];
            SampleParams greedy;
            for (int r = 0; r < 25; ++r) {
                const double t0 = now_s();
                m.forward(toks.data() + n, T, n, nullptr, true, true);
                m.sample(T, greedy, 0, s, nullptr);
                ms.push_back((now_s() - t0) * 1e3);
            }
            std::sort(ms.begin(), ms.end());
            printf("window %d: %.2f ms%c", T, ms[ms.size() / 2], 10);
        }
        return 0;
    }

    if (spec) {
        go.lookup_max = std::min(15, env_int("NEO_COPY_MAX", go.lookup_max));
        go.lookup_min = env_int("NEO_DRAFT_MATCH", go.lookup_min);
        Generator g(m, go);
        if (env_int("NEO_CALIBRATE", 1)) g.calibrate();  // =0: prior costs (repeatable drafting)
        auto ids = [](const std::string& f) {
            std::vector<int> v;
            std::ifstream in(f);
            for (int t; in >> t;) v.push_back(t);
            return v;
        };
        if (const char* f = getenv("NEO_REPLAY")) g.replay = ids(f);
        // test: NEO_REPLAYS=DIR: every prompt DIR/N.tokens answered with the text DIR/N.txt, NEO_REPLAYS_N times over; the time of all and of the windows by size
        if (const char* dir = getenv("NEO_REPLAYS")) {
            // NEO_REPLAY_CHECK=1: where the model's own word is another than the text's, by how often over the rounds. The same near ties each time are rounding; places that come and go are not
            std::map<std::array<int, 3>, std::array<int, 3>> says;  // [answer, place, word]: times, last window, last row
            int answer = 0;
            const bool check = env_int("NEO_REPLAY_CHECK", 0);
            if (check) g.replay_says = [&](int at, int w, int row, int word) { auto& e = says[{answer, at, word}]; ++e[0], e[1] = w, e[2] = row; };
            for (int r = 0; r < env_int("NEO_REPLAYS_N", 2); ++r) {
                double sum = 0, by[17] = {};
                long n = 0, steps = 0, cnt[17] = {}, tok[17] = {}, dr = 0;
                for (int k = 0;; ++k) {
                    const std::string f = std::string(dir) + "/" + std::to_string(k);
                    const std::vector<int> p = ids(f + ".tokens");
                    g.replay = ids(f + ".txt");
                    answer = k;
                    if (p.empty() || g.replay.empty()) break;
                    m.reset();
                    g.prefill(p, sp, 1234);
                    std::vector<int> o = {g.last()};
                    const double a = now_s();
                    while (o.size() < g.replay.size()) {
                        const double b = now_s();
                        const long d = g.stats.drafted, w = (long)o.size();
                        g.step(o);
                        const int T = (int)std::min(16l, g.stats.drafted - d + 1);
                        by[T] += now_s() - b, cnt[T]++, tok[T] += (long)o.size() - w, dr += T - 1, ++steps;
                    }
                    sum += now_s() - a, n += (long)o.size() - 1;
                }
                printf("replays: %.1f tok/s, %ld steps of %.2f ms, %ld drafted |", n / sum, steps, sum / steps * 1e3, dr);
                for (int T = 1; T <= 16; ++T)
                    if (cnt[T]) printf(" %d: %ld x %.2f (%.2f)", T, cnt[T], by[T] / cnt[T] * 1e3, (double)tok[T] / cnt[T]);
                printf("\n");
                fflush(stdout);
            }
            for (auto& [k, e] : says) printf("other word: answer %d place %d word %d: %d times (window %d row %d)\n", k[0], k[1], k[2], e[0], e[1], e[2]);
            return 0;
        }
        // test: NEO_ANSWERS=DIR: every prompt DIR/N.tokens answered with NEO_ANSWERS_N tokens as the options say (--temp ..), and what the drafts brought
        if (const char* dir = getenv("NEO_ANSWERS")) {
            const int most = env_int("NEO_ANSWERS_N", 300);
            for (int r = 0; r < env_int("NEO_ANSWERS_R", 1); ++r) {
                double sum = 0;
                long n = 0;
                uint64_t sign = 0;
                const auto s0 = g.stats;
                for (int k = 0;; ++k) {
                    const std::vector<int> p = ids(std::string(dir) + "/" + std::to_string(k) + ".tokens");
                    if (p.empty()) break;
                    m.reset();
                    g.prefill(p, sp, 1234 + r);
                    std::vector<int> o = {g.last()};
                    const double a = now_s();
                    static const int stop = env_int("NEO_ANSWERS_STOP", -1);  // the token that ends an answer
                    if (stop >= 0) g.stop_toks = {stop};
                    while ((int)o.size() < most && o.back() != stop) g.step(o);
                    sum += now_s() - a, n += (long)o.size() - 1;
                    for (int t : o) sign = sign * 1000003 + t;
                }
                const auto& s = g.stats;
                printf("answers: %.1f tok/s, %ld steps of %.2f ms, %.3f tokens each, drafted %ld kept %ld, copied steps %ld kept %ld, text %016llx\n", n / sum, (long)(s.steps - s0.steps),
                       sum / (s.steps - s0.steps) * 1e3, (double)n / (s.steps - s0.steps), (long)(s.drafted - s0.drafted), (long)(s.accepted - s0.accepted), (long)(s.lookup_steps - s0.lookup_steps),
                       (long)(s.lookup_acc - s0.lookup_acc), (unsigned long long)sign);
                fflush(stdout);
            }
            gen_prof_dump();
            return 0;
        }
        double t0 = now_s();
        g.prefill(toks, sp, 1234);
        double t1 = now_s();
        std::vector<int> gt = {g.last()};
        while ((int)gt.size() < gen) g.step(gt);
        double t2 = now_s();
        gen_prof_dump();
        FILE* fg = fopen((out + ".gen").c_str(), "w");
        for (int i = 0; i < gen; ++i) fprintf(fg, "%d\n", gt[i]);
        fclose(fg);
        fprintf(stderr, "prompt: %zu tokens in %.3f s (%.1f tok/s)\n", toks.size(), t1 - t0, toks.size() / (t1 - t0));
        fprintf(stderr,
                "spec decode: %zu tokens in %.3f s (%.2f tok/s); steps %ld, drafted %ld, accepted %ld; "
                "mtp %ld steps %ld acc; lookup %ld steps %ld acc\n",
                gt.size() - 1, t2 - t1, (gt.size() - 1) / (t2 - t1), g.stats.steps, g.stats.drafted,
                g.stats.accepted, g.stats.mtp_steps, g.stats.mtp_acc, g.stats.lookup_steps, g.stats.lookup_acc);
        return 0;
    }
    const int n = (int)toks.size();
    skip = std::min(skip, n - 1);
    std::vector<float> lg((size_t)(prompt_logits ? n - skip : 1) * V);
    m.reset();
    double t0 = now_s();
    if (skip > 0) m.forward(toks.data(), skip, 0, lg.data(), false);
    m.forward(toks.data() + skip, n - skip, skip, lg.data(), prompt_logits);
    double t1 = now_s();
    fprintf(stderr, "prompt: %d tokens in %.3f s (%.1f tok/s)\n", n, t1 - t0, n / (t1 - t0));
    if (prompt_logits) {
        FILE* f = fopen((out + ".logits").c_str(), "wb");
        fwrite(lg.data(), 4, lg.size(), f);
        fclose(f);
    }
    std::vector<float> last(lg.end() - V, lg.end());
    FILE* fg = fopen((out + ".gen").c_str(), "w");
    int pos = n;
    double tg0 = now_s();
    for (int g = 0; g < gen; ++g) {
        int best = 0;
        for (int i = 1; i < V; ++i) if (last[i] > last[best]) best = i;
        fprintf(fg, "%d\n", best);
        m.forward(&best, 1, pos++, last.data(), false);
    }
    double tg1 = now_s();
    fclose(fg);
    if (gen) fprintf(stderr, "decode: %d tokens in %.3f s (%.2f tok/s)\n", gen, tg1 - tg0, gen / (tg1 - tg0));
    return 0;
}
