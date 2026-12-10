// Project Neo: speculative generation.
// Each step feeds [last, d_1..d_K] in one forward (deferred: the recurrent state is kept), samples every row on the
// GPU, and accepts drafts while the sampled token equals the draft (sample-and-match: the output is a sample of the
// model itself, draft quality only changes the speed). The recurrent state then commits the accepted prefix, and
// the MTP block catches up on it.
#include "gen.h"
#include "util.h"

#include <algorithm>
#include <cmath>

namespace solo {

namespace {
inline uint64_t h3(int a, int b, int c) {
    uint64_t x = (uint64_t)(uint32_t)a * 0x9E3779B97F4A7C15ull;
    x ^= (uint64_t)(uint32_t)b * 0xC2B2AE3D27D4EB4Full + (x << 7);
    x ^= (uint64_t)(uint32_t)c * 0x165667B19E3779F9ull + (x >> 5);
    return x;
}
}  // namespace

void Generator::reset() {
    seq_.clear();
    last_ = -1;
    idx3_.clear();
    indexed_ = 0;
    m_.reset();
    if (opt_.mtp && m_.opt.load_mtp) m_.mtp_reset();
    // per-request acceptance priors (SOLO_ACC_RESET=0 keeps them across requests): acceptance learned on one task
    // (fresh reasoning) cut the next task's lookup drafts (bench.py edits after fresh: 124/130 -> 102/101 tok/s)
    static const bool acc_reset = !getenv("SOLO_ACC_RESET") || atoi(getenv("SOLO_ACC_RESET"));
    if (acc_reset) {
        acc_s_[0] = 6; acc_s_[1] = 5; acc_t_[0] = 10; acc_t_[1] = 10;
    }
}

void Generator::index_upto(int n) {
    // the sequence for lookup is seq_ followed by last_; index 3-grams ending at positions [indexed_, n)
    for (int i = std::max(indexed_, 2); i < n; ++i) idx3_[h3(seq_[i - 2], seq_[i - 1], seq_[i])].push_back(i);
    indexed_ = std::max(indexed_, n);
}

// Find earlier occurrences of the context's last 3 tokens (seq_ + last_), take the one with the longest
// backward match (latest on ties), and propose what followed it.
int Generator::lookup_draft(int ctx_last, int maxlen, std::vector<int>& d) {
    d.clear();
    const int n = (int)seq_.size();
    if (n < 3 || maxlen <= 0) return 0;
    index_upto(n);
    auto tok = [&](int i) { return i == n ? ctx_last : seq_[i]; };  // the context, length n + 1
    auto it = idx3_.find(h3(tok(n - 2), tok(n - 1), tok(n)));
    if (it == idx3_.end()) return 0;
    int best = -1, best_m = 0;
    const auto& v = it->second;
    for (int k = (int)v.size() - 1, tried = 0; k >= 0 && tried < 32; --k, ++tried) {
        const int e = v[k];  // end of the earlier 3-gram, < n
        if (e >= n) continue;
        int m = 0;
        while (m < 64 && e - m >= 0 && n - m >= 0 && seq_[e - m] == tok(n - m)) ++m;
        if (m > best_m) {
            best_m = m;
            best = e;
        }
    }
    if (best < 0 || best_m < std::max(3, opt_.lookup_min)) return 0;
    // longer matches earn longer drafts
    const int len = std::min({maxlen, n - 1 - best, 2 * best_m});
    for (int i = 1; i <= len; ++i) d.push_back(seq_[best + i]);
    return (int)d.size();
}

// ---------------------------------------------------------------- loop guard
// position p of the history seq_ ++ ext (ext[0] at position seq_.size()); updates s after observing token p
void Generator::loop_observe(LoopState& s, const int* ext, int p) {
    const int n = (int)seq_.size();
    auto tok = [&](int i) { return i < n ? seq_[i] : ext[i - n]; };
    const LoopCfg& c = loop_cfg;
    ++loop_obs;
    if (p < gen0_) return;
    if (s.active) {
        const int P = s.period;
        s.m = (p - P >= gen0_ && tok(p) == tok(p - P)) ? std::min(s.m + 1, 1 << 20) : 0;
        if (s.m >= c.allowed) {
            s.last_hit = p;
        } else if (p - s.last_hit > c.decay) {
            s.active = false;
            s.m = 0;
        }
    }
    if (p + 1 - gen0_ < c.min_rep || p < 2) return;
    if (s.active && p - s.last_detect < c.min_rep) return;  // one detection per run of min_rep tokens
    index_upto(n);
    const uint64_t key = h3(tok(p - 2), tok(p - 1), tok(p));
    int tried = 0;
    // 1 fired, 0 next candidate, -1 stop (the first candidate whose span matches decides)
    auto try_e = [&](int e) -> int {
        if (tried >= c.cands || p - e > c.window / 2) return -1;
        ++tried;
        if (e - c.span + 1 < gen0_) return 0;
        for (int k = 0; k < c.span; ++k)
            if (tok(e - k) != tok(p - k)) return 0;
        const int P = p - e, need = std::max(2 * P, c.min_rep);
        int r = 0;
        while (r < need && p - r - P >= gen0_ && tok(p - r) == tok(p - r - P)) ++r;
        if (r < need) return -1;
        s.active = true;
        s.period = P;
        s.m = r;
        s.last_hit = s.last_detect = p;
        if (s.first_pos < 0) {
            s.first_pos = p;
            s.first_period = P;
        }
        s.n_detect++;
        return 1;
    };
    // candidates most recent first: 3-grams ending in the unindexed tail (verify rows), then the index
    for (int e = p - 1; e >= std::max(n, 2); --e)
        if (h3(tok(e - 2), tok(e - 1), tok(e)) == key) {
            const int r = try_e(e);
            if (r) return;
        }
    auto it = idx3_.find(key);
    if (it == idx3_.end()) return;
    const auto& v = it->second;
    for (int k = (int)v.size() - 1; k >= 0; --k) {
        if (v[k] >= p) continue;
        if (try_e(v[k])) return;
    }
}

bool Generator::loop_pen(const LoopState& s, const int* ext, int p, int* tok, float* val) const {
    const LoopCfg& c = loop_cfg;
    if (c.mode < 2 || !s.active || s.m < c.allowed) return false;
    const int n = (int)seq_.size(), q = p + 1 - s.period;
    *tok = q < n ? seq_[q] : ext[q - n];
    *val = c.mult * powf(c.base, (float)(std::min(s.m, c.cap) - c.allowed));
    return true;
}

void Generator::force(int tok) {
    const int pos = (int)seq_.size();
    m_.forward(&last_, 1, pos, nullptr, false);
    if (opt_.mtp && m_.opt.load_mtp) m_.mtp_catchup(&last_, 1, pos);
    if (loop_cfg.mode > 0) {
        const int e = last_;
        loop_observe(loop_, &e, pos);
    }
    seq_.push_back(last_);
    last_ = tok;
}

int Generator::prefill(const std::vector<int>& prompt, const SampleParams& sp, uint64_t seed) {
    sp_ = sp;
    seed_ = seed;
    ncall_ = 0;
    // continue only if the prompt extends seq_ + last_
    size_t keep = 0;
    if (last_ >= 0 && prompt.size() > seq_.size() && std::equal(seq_.begin(), seq_.end(), prompt.begin()) &&
        prompt[seq_.size()] == last_)
        keep = seq_.size();
    if (keep == 0) reset();
    const int B = m_.opt.max_batch;
    int computed = 0;
    for (size_t c = keep; c < prompt.size(); c += B) {
        const int n = (int)std::min<size_t>(B, prompt.size() - c);
        m_.forward(prompt.data() + c, n, (int)c, nullptr, false);
        if (opt_.mtp && m_.opt.load_mtp) m_.mtp_catchup(prompt.data() + c, n, (int)c);
        computed += n;
    }
    seq_.assign(prompt.begin(), prompt.end());
    gen0_ = (int)prompt.size();
    loop_ = LoopState();
    loop_nudged = loop_obs = 0;
    loop_secs = 0;
    int tok;
    m_.sample(1, sp_, seed_ ^ (++ncall_ * 0x2545F4914F6CDD1Dull), &tok, nullptr);
    last_ = tok;
    return computed;
}

static double g_t[6];
static const bool g_prof = getenv("SOLO_GEN_PROF") != nullptr;
void gen_prof_dump() {
    if (g_prof)
        fprintf(stderr, "gen profile s: lookup %.3f mtp_draft %.3f verify %.3f commit %.3f catchup %.3f\n", g_t[0],
                g_t[1], g_t[2], g_t[3], g_t[4]);
}

// Draft length: choose K to maximize expected tokens per unit of time, (1 + sum_k a^k) / cost(K + 1), with a the
// running per-token acceptance of the draft source and cost(T) the measured time of a verify window of T rows.
int Generator::best_len(int avail, double a) const {
    int best = 0;
    double best_v = 1.0 / cost_[1];
    double e = 1.0, ak = 1.0;
    for (int k = 1; k <= avail && k + 1 <= 16; ++k) {
        ak *= a;
        e += ak;
        const double v = e / cost_[k + 1];
        if (v > best_v) {
            best_v = v;
            best = k;
        }
    }
    return best;
}

void Generator::learn(bool lookup, int K, int i) {
    // per-token acceptance: i successes, then one failure unless all K were accepted; decayed counts
    double& s = lookup ? acc_s_[1] : acc_s_[0];
    double& t = lookup ? acc_t_[1] : acc_t_[0];
    const double dec = 0.97;
    s = s * dec + i;
    t = t * dec + i + (i < K ? 1 : 0);
}

int Generator::step(std::vector<int>& out) {
    double tq = now_s();
    auto lap = [&](int k) { if (g_prof) { cudaDeviceSynchronize(); double t = now_s(); g_t[k] += t - tq; tq = t; } };
    const int pos = (int)seq_.size();
    const int maxT = 16;
    std::vector<int> d;
    bool from_lookup = false;
    if (opt_.lookup && lookup_draft(last_, std::min(opt_.lookup_max, maxT - 1), d) > 0) {
        const int K = best_len((int)d.size(), acc_s_[1] / std::max(acc_t_[1], 1e-9));
        d.resize(K);
        from_lookup = K > 0;
    }
    lap(0);
    if (d.empty() && opt_.mtp && m_.opt.load_mtp) {
        const int kmax = std::min(opt_.mtp_max, std::max(1, best_len(opt_.mtp_max, acc_s_[0] / std::max(acc_t_[0], 1e-9))));
        SampleParams greedy;
        int prev = last_;
        for (int k = 0; k < kmax; ++k) {
            m_.mtp_draft(prev, pos + k, k);
            int t;
            float p;
            m_.sample(1, greedy, 0, &t, &p);
            if (k > 0 && p < opt_.mtp_gate) break;
            d.push_back(t);
            prev = t;
            if (p < opt_.mtp_gate) break;
        }
    }
    lap(1);
    const int K = (int)d.size();
    std::vector<int> in(1 + K);
    in[0] = last_;
    for (int k = 0; k < K; ++k) in[1 + k] = d[k];
    int s[32];
    // loop guard: the state after each row's input token, and that row's penalty (if any)
    LoopState snap[17];
    RowPen pen;
    bool any_pen = false;
    if (loop_cfg.mode > 0) {
        const double tg = now_s();
        LoopState ls = loop_;
        for (int j = 0; j <= K; ++j) {
            loop_observe(ls, in.data(), pos + j);
            snap[j] = ls;
            pen.tok[j] = -1;
            if (loop_pen(ls, in.data(), pos + j, &pen.tok[j], &pen.val[j])) any_pen = true;
        }
        loop_secs += now_s() - tg;
    }
    const double tv0 = now_s();
    if (K == 0) {
        m_.forward(in.data(), 1, pos, nullptr, false);
        m_.sample(1, sp_, seed_ ^ (++ncall_ * 0x2545F4914F6CDD1Dull), s, nullptr, any_pen ? &pen : nullptr);
    } else {
        m_.forward(in.data(), 1 + K, pos, nullptr, true, true);
        m_.sample(1 + K, sp_, seed_ ^ (++ncall_ * 0x2545F4914F6CDD1Dull), s, nullptr, any_pen ? &pen : nullptr);
    }
    const double tv = (now_s() - tv0) * 1e3;
    // online update of the chosen window size only (SOLO_COST_ONLINE=1): entries measured at long context stay
    // stale for sizes that are no longer chosen and skew the choice later (bench.py edits after fresh: -18%); a
    // context-wide scaling of all sizes cancels in best_len, so the calibrated costs are used as they are
    static const bool online = getenv("SOLO_COST_ONLINE") && atoi(getenv("SOLO_COST_ONLINE"));
    if (online) cost_[1 + K] = 0.9 * cost_[1 + K] + 0.1 * tv;
    lap(2);
    int i = 0;
    while (i < K && s[i] == d[i]) ++i;
    const int n = i + 1;  // tokens consumed: last_ and the accepted drafts
    if (K > 0) m_.commit(n);
    lap(3);
    if (opt_.mtp && m_.opt.load_mtp) m_.mtp_catchup(in.data(), n, pos);
    lap(4);
    if (loop_cfg.mode > 0) {
        loop_ = snap[i];
        for (int k = 0; k <= i; ++k) loop_nudged += any_pen && pen.tok[k] >= 0;
    }
    for (int k = 0; k < n; ++k) seq_.push_back(in[k]);
    for (int k = 0; k < i; ++k) out.push_back(d[k]);
    out.push_back(s[i]);
    last_ = s[i];
    stats.steps++;
    stats.drafted += K;
    stats.accepted += i;
    stats.emitted += n;
    if (K) {
        learn(from_lookup, K, i);
        if (from_lookup) {
            stats.lookup_steps++;
            stats.lookup_acc += i;
        } else {
            stats.mtp_steps++;
            stats.mtp_acc += i;
        }
    }
    return n;
}

}  // namespace solo

namespace solo {

// time verify windows of 1..16 rows (deferred, never committed; the state is reset after) to seed the cost model
void Generator::calibrate() {
    SampleParams greedy;
    // varied tokens: real windows route to different experts (repeating one token would keep them in L2)
    std::vector<int> toks(16);
    for (int i = 0; i < 16; ++i) toks[i] = 1000 + 7919 * i % 90000;
    int s[32];
    for (int T = 1; T <= 16; ++T) {
        double best = 1e9;
        for (int r = 0; r < 3; ++r) {
            const double t0 = now_s();
            m_.forward(toks.data(), T, 0, nullptr, T > 1, T > 1);
            m_.sample(T, greedy, 0, s, nullptr);
            best = std::min(best, (now_s() - t0) * 1e3);
        }
        cost_[T] = best;
    }
    reset();
    if (getenv("SOLO_GEN_VERBOSE")) {
        fprintf(stderr, "solo: verify window cost (ms):");
        for (int T = 1; T <= 16; ++T) fprintf(stderr, " %d:%.1f", T, cost_[T]);
        fprintf(stderr, "\n");
    }
}

}  // namespace solo
