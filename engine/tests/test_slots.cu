// test_slots: several conversations on one card (ModelOptions::slots): are a conversation's results the ones it has alone, bit
// for bit, and what does a shared step cost?
//
//   test_slots MODEL.gguf --tokens IDS.txt [--ctx 65536] [--slots 4] [--depths 1024,16384] [--steps 24] [--reps 10]
//
// exact: every conversation is read and then written with fixed verify windows (teacher-forced), first alone, then next to the
//        others: in shared steps, and while another conversation's prompt is read (windows between the chunk's layers).
//        Compared byte by byte: the logits of every window, the recurrent state at the end, the prompt's logits.
// cost:  ms of a step of one conversation with n columns, and of 2 to 4 conversations with n columns each, in one step.
#include "../src/model.h"
#include "../src/util.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace neo;

static std::vector<int> ints(const std::string& s) {
    std::vector<int> v;
    std::stringstream ss(s);
    std::string x;
    while (std::getline(ss, x, ',')) v.push_back(atoi(x.c_str()));
    return v;
}
static uint64_t fnv(const void* p, size_t n, uint64_t h = 0xcbf29ce484222325ull) {
    const uint64_t* w = (const uint64_t*)p;
    for (size_t i = 0; i < n / 8; ++i) h = (h ^ w[i]) * 0x100000001b3ull, h ^= h >> 29;
    return h;
}

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    std::string model = argv[1], tokens_path;
    std::vector<int> depths = {1024, 16384};
    int steps = 24, reps = 10;
    bool cost = true;
    ModelOptions mo;
    mo.max_ctx = 32768;
    mo.max_batch = 2048;
    mo.load_mtp = true;
    mo.logit_rows = 16;
    mo.slots = 4;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto val = [&]() { return std::string(argv[++i]); };
        if (a == "--tokens") tokens_path = val();
        else if (a == "--ctx") mo.max_ctx = atoi(val().c_str());
        else if (a == "--batch") mo.max_batch = atoi(val().c_str());
        else if (a == "--slots") mo.slots = atoi(val().c_str());
        else if (a == "--depths") depths = ints(val());
        else if (a == "--steps") steps = atoi(val().c_str());
        else if (a == "--reps") reps = atoi(val().c_str());
        else if (a == "--no-cost") cost = false;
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
    const int S = mo.slots, B = m.opt.max_batch, V = m.hp.n_vocab;
    std::vector<float> lg((size_t)16 * V);
    std::vector<uint8_t*> snap(2);
    for (auto& p : snap) CK(cudaMallocHost(&p, m.state_bytes()));
    int bad = 0;
    auto check = [&](const std::string& what, bool ok) {
        printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
        fflush(stdout);
        bad += !ok;
    };
    // conversation q: its own stretch of the text, starting at offset off[q]
    auto conv = [&](int q) { return toks.data() + 3001L * q; };
    auto read = [&](int q, int n) {
        m.use_seq(q);
        m.reset();
        m.mtp_reset();
        for (int c = 0; c < n; c += B) {
            const int k = std::min(B, n - c);
            m.forward(conv(q) + c, k, c, nullptr, false);
            m.mtp_catchup(conv(q) + c, k, c);
        }
    };
    std::vector<std::vector<uint8_t>> kept(S);  // the states alone, to say what differs
    auto where = [&](int q) {  // snap[0] against kept[q]: the first differing parts, in state_parts()'s order (model.cu)
        const HParams& h = m.hp;
        const size_t C = 2 * h.ssm_kh * h.ssm_state + h.ssm_vh * h.ssm_state, V4 = (size_t)V * 4, tail = (size_t)h.hc * h.n_embd * 4;
        size_t recr = 0;
        for (auto& L : m.layers) recr += L.recr;
        const size_t attn = m.layers.size() - recr, own = m.state_bytes() / m.page_parts();
        const size_t conv = recr * 3 * C * 4, ssm = recr * h.ssm_vh * h.ssm_state * h.ssm_state * 4, ple = (size_t)(h.ple_kernel - 1) * h.ple_ngram * tail;
        const size_t ring = own - V4 - tail - conv - ssm - ple, row = (size_t)h.idx_dim * 4, a_layer = ring / attn / row;
        const std::pair<const char*, size_t> parts[] = {{"convolution", conv}, {"recurrent state", ssm}, {"embedding history", ple}, {"index keys", ring}, {"draft layer's input", tail}};
        for (int c = 0; c < m.page_parts(); ++c) {
            size_t at = c * own;
            for (auto& p : parts) {
                size_t n = 0, first = 0;
                for (size_t i = 0; i < p.second; i += 4)
                    if (memcmp(snap[0] + at + i, kept[q].data() + at + i, 4)) first = n++ ? first : i;
                if (n) {
                    printf("      conversation %d, card %d, %s: %zu of %zu values differ, the first at %zu", q, c, p.first, n, p.second / 4, first / 4);
                    if (p.second == ring)
                        for (size_t r = 0; r < ring / row; ++r)
                            if (memcmp(snap[0] + at + r * row, kept[q].data() + at + r * row, row)) printf("%s%zu.%zu", r * row <= first ? "; layer.place " : " ", r / a_layer, r % a_layer);
                    printf("\n");
                }
                at += p.second;
            }
        }
    };
    auto state = [&](int q) {
        m.use_seq(q);
        m.save_state(snap[0]);
        CK(cudaDeviceSynchronize());
        // without the logits, which end every card's part
        const size_t part = m.state_bytes() / m.page_parts() - (size_t)V * 4;
        uint64_t h = fnv(snap[0], part);
        if (m.page_parts() > 1) h = h * 31 + fnv((const uint8_t*)snap[0] + m.state_bytes() / 2, part);
        return h;
    };
    // logits rows of conversation q's last window (through the sampler's logprobs would hide bits: the raw rows)
    const std::vector<std::vector<int>> plans = {{2, 3, 4, 2, 5}, {4, 2, 2, 3}, {3, 3, 2}, {2, 4, 3, 2, 2}};
    for (int depth : depths) {
        std::vector<int> pos0 = {depth, depth / 2 + 37, depth - 5, depth / 4 + 2};
        // alone
        std::vector<std::vector<uint64_t>> ref(S), word(S), draft(S);
        // the words the sampler takes from a step's rows, and two drafts after it
        auto words = [&](int n) {
            int t[16];
            m.sample(n, SampleParams(), 0, t, nullptr);
            return fnv(t, (size_t)n * 4);
        };
        int last_drafts[2] = {};
        auto drafts = [&](int q, int p) {
            int t[2];
            m.use_seq(q);
            m.mtp_draft(conv(q)[p], p, 0), m.sample(1, SampleParams(), 0, t, nullptr);
            m.mtp_draft(t[0], p + 1, 1), m.sample(1, SampleParams(), 0, t + 1, nullptr);
            last_drafts[0] = t[0], last_drafts[1] = t[1];
            return fnv(t, 8);
        };
        std::vector<uint64_t> ref_state(S);
        std::vector<int> endp(S);
        for (int q = 0; q < S; ++q) {
            read(q, pos0[q]);
            int p = pos0[q];
            for (int i = 0; i < steps; ++i) {
                const int n = plans[q][i % plans[q].size()], keep = 1 + (i * 7 + q) % n;
                m.use_seq(q);
                m.forward(conv(q) + p, n, p, lg.data(), true, true);
                ref[q].push_back(fnv(lg.data(), (size_t)n * V * 4));
                word[q].push_back(words(n));
                m.commit(keep);
                m.mtp_catchup(conv(q) + p, keep, p);
                p += keep;
                draft[q].push_back(drafts(q, p));
            }
            endp[q] = p;
            ref_state[q] = state(q);
            kept[q].assign(snap[0], snap[0] + m.state_bytes());
        }
        // in shared steps
        for (int K = 2; K <= S; ++K) {
            for (int q = 0; q < K; ++q) read(q, pos0[q]);
            std::vector<int> p = pos0;
            int diff = 0, dword = 0, ddraft = 0;
            for (int i = 0; i < steps; ++i) {
                std::vector<Seg> segs;
                // a different order of columns every step
                for (int k = 0; k < K; ++k) {
                    const int q = (k + i) % K;
                    segs.push_back({q, conv(q) + p[q], plans[q][i % plans[q].size()], p[q]});
                }
                // as the server packs them (gate.cpp): as many as one step takes
                for (size_t at = 0; at < segs.size();) {
                    std::vector<Seg> now;
                    int cols = 0;
                    while (at < segs.size() && cols + segs[at].T <= m.most_columns()) cols += segs[at].T, now.push_back(segs[at++]);
                    m.forward_segs(now);
                    for (Seg& s : now) {
                        m.use_seq(s.seq);
                        dword += words(s.T) != word[s.seq][i];
                        m.read_logits(s.T, lg.data());
                        diff += fnv(lg.data(), (size_t)s.T * V * 4) != ref[s.seq][i];
                        const int keep = 1 + (i * 7 + s.seq) % s.T;
                        m.commit(keep);
                        m.mtp_catchup(conv(s.seq) + p[s.seq], keep, p[s.seq]);
                        p[s.seq] += keep;
                    }
                }
                for (const Seg& s : segs) {
                    const bool other = drafts(s.seq, p[s.seq]) != draft[s.seq][i];
                    if (other) printf("      conversation %d, step %d, cell %d: other drafts, %d and %d\n", s.seq, i, p[s.seq], last_drafts[0], last_drafts[1]);
                    ddraft += other;
                }
            }
            check(fmt("depth %d: %d conversations in shared steps: %d of %d windows differ", depth, K, diff, K * steps), diff == 0);
            check(fmt("depth %d: %d conversations in shared steps: %d of %d windows' words differ", depth, K, dword, K * steps), dword == 0);
            check(fmt("depth %d: %d conversations in shared steps: %d of %d windows' drafts differ", depth, K, ddraft, K * steps), ddraft == 0);
            int sd = 0;
            for (int q = 0; q < K; ++q)
                if (state(q) != ref_state[q]) ++sd, where(q);
            check(fmt("depth %d: %d conversations: %d states differ at the end", depth, K, sd), sd == 0);
        }
        // a prompt read while another conversation writes between its layers
        {
            const int R = 1, W = 0, n = std::min(2 * B + 777, mo.max_ctx - 64);
            read(R, n);
            m.save_state(snap[0]);
            CK(cudaDeviceSynchronize());
            const uint64_t want = fnv(snap[0], m.state_bytes());
            read(W, pos0[W]);
            int p = pos0[W], i = 0, diff = 0;
            m.set_on_layer([&] {
                if (i >= steps) return;
                m.use_seq(W);
                const int k = plans[W][i % plans[W].size()], keep = 1 + (i * 7 + W) % k;
                m.mtp_draft(conv(W)[p], p, 0);  // what a step does before it, too
                m.forward(conv(W) + p, k, p, lg.data(), true, true);
                diff += fnv(lg.data(), (size_t)k * V * 4) != ref[W][i];
                m.commit(keep);
                m.mtp_catchup(conv(W) + p, keep, p);
                p += keep;
                ++i;
            });
            const double t0 = now_s();
            read(R, n);
            const double t1 = now_s();
            m.set_on_layer(nullptr);
            m.save_state(snap[0]);
            CK(cudaDeviceSynchronize());
            check(fmt("depth %d: a prompt of %d tokens read with %d steps of another conversation between its layers (%.2f s)", depth, n, i, t1 - t0),
                  fnv(snap[0], m.state_bytes()) == want);
            check(fmt("depth %d: those steps: %d of %d windows differ", depth, diff, i), diff == 0);
        }
    }
    // layers timed: what a writer waits for while a prompt is read
    if (cost) {
        printf("depth,conversations,columns each,total,ms mean,ms best\n");
        SampleParams greedy;
        std::vector<int> s(64);
        for (int depth : depths) {
            for (int q = 0; q < S; ++q) read(q, depth - q);
            for (int K = 1; K <= S; ++K)
                for (int n : {1, 2, 3, 4, 5, 6, 8}) {
                    if (K * n > (K > 1 ? m.most_columns() : 16) || (K > 1 && n < 2)) continue;
                    double best = 1e9, sum = 0;
                    for (int r = 0; r <= reps; ++r) {
                        const double t0 = now_s();
                        if (K == 1) {
                            m.use_seq(0);
                            m.forward(conv(0) + depth + r % 7, n, depth, nullptr, n > 1, n > 1);
                            m.sample(n, greedy, 0, s.data(), nullptr);
                        } else {
                            std::vector<Seg> segs;
                            for (int q = 0; q < K; ++q) segs.push_back({q, conv(q) + depth - q + r % 7, n, depth - q});
                            m.forward_segs(segs);
                            for (int q = 0; q < K; ++q) {
                                m.use_seq(q);
                                m.sample(n, greedy, 0, s.data(), nullptr);
                            }
                        }
                        const double ms = (now_s() - t0) * 1e3;
                        if (r) sum += ms, best = std::min(best, ms);
                    }
                    printf("%d,%d,%d,%d,%.2f,%.2f\n", depth, K, n, K * n, sum / reps, best);
                    fflush(stdout);
                    if (n == 1) read(0, depth);
                }
            // the rest of a writing step
            m.use_seq(0);
            double td = 0, tc = 0, tm = 0;
            for (int r = 0; r < reps; ++r) {
                double t0 = now_s();
                int t;
                float pr;
                m.mtp_draft(conv(0)[depth], depth, 0);
                m.sample(1, greedy, 0, &t, &pr);
                td += now_s() - t0;
                m.forward(conv(0) + depth, 3, depth, nullptr, true, true);
                t0 = now_s();
                m.commit(2);
                CK(cudaDeviceSynchronize());
                tc += now_s() - t0;
                t0 = now_s();
                m.mtp_catchup(conv(0) + depth, 2, depth);
                CK(cudaDeviceSynchronize());
                tm += now_s() - t0;
            }
            printf("depth %d: one draft %.2f ms, commit %.2f ms, MTP catch-up %.2f ms\n", depth, td / reps * 1e3, tc / reps * 1e3, tm / reps * 1e3);
            for (int n : {17, 32, 64, 128, 256, 512, 1024, 2048}) {
                if (n > B) continue;
                double best = 1e9;
                for (int r = 0; r < 3; ++r) {
                    read(0, depth);
                    const double t0 = now_s();
                    m.forward(conv(0) + depth, n, depth, nullptr, false);
                    best = std::min(best, (now_s() - t0) * 1e3);
                }
                printf("depth %d: chunk of %d tokens %.1f ms, %.0f tok/s\n", depth, n, best, n / best * 1e3);
                fflush(stdout);
            }
        }
    }
    size_t f, t;
    cudaMemGetInfo(&f, &t);
    printf("free VRAM %.0f MiB\n%s\n", f / 1048576.0, bad ? "FAILED" : "all ok");
    return bad ? 1 : 0;
}
