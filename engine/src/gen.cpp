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

Generator::Generator(Model& m, const GenOptions& o, int snapshots) : m_(m), opt_(o) {
    snaps_.resize(std::max(0, snapshots));
    for (Snap& s : snaps_)
        if (cudaMallocHost((void**)&s.host, m.state_bytes()) != cudaSuccess) {
            fprintf(stderr, "solo: cannot pin memory for state snapshots; edited or shortened conversations are read from the start\n");
            s.host = nullptr;
            break;
        }
    while (!snaps_.empty() && !snaps_.back().host) snaps_.pop_back();
}
Generator::~Generator() {
    for (Snap& s : snaps_) cudaFreeHost(s.host);
}

void Generator::snapshot(int pos) {
    if (snaps_.empty()) return;
    Snap* o = &snaps_[0];
    for (Snap& s : snaps_) {
        if (s.pos == pos) return;
        if (s.pos < o->pos) o = &s;
    }
    if (o->pos > pos) return;
    o->pos = pos;
    m_.save_state(o->host);
}

void Generator::reset() {
    for (Snap& s : snaps_) s.pos = -1;
    seq_.clear();
    last_ = -1;
    idx3_.clear();
    indexed_ = 0;
    m_.reset();
    if (opt_.mtp && m_.opt.load_mtp) m_.mtp_reset();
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
    // per-request acceptance priors (SOLO_ACC_RESET=0 keeps them across requests), also when a conversation goes on: the draft
    // lengths, and with them the last bits of the logits, must not depend on what the server did before: acceptance learned on one task
    // (fresh reasoning) cut the next task's lookup drafts (bench.py edits after fresh: 124/130 -> 102/101 tok/s)
    static const bool acc_reset = !getenv("SOLO_ACC_RESET") || atoi(getenv("SOLO_ACC_RESET"));
    if (acc_reset) {
        acc_s_[0] = 6; acc_s_[1] = 5; acc_t_[0] = 10; acc_t_[1] = 10;
    }
    // continue only if the prompt extends seq_ + last_
    size_t keep = 0;
    if (last_ >= 0 && prompt.size() > seq_.size() && std::equal(seq_.begin(), seq_.end(), prompt.begin()) &&
        prompt[seq_.size()] == last_)
        keep = seq_.size();
    restored = -1;
    const size_t had = seq_.size();
    size_t lcp = had;
    int differ[2] = {-1, -1};  // the first token that differs: in the stored sequence, in the prompt
    if (keep == 0) {
        // the latest snapshot inside the common prefix
        lcp = 0;
        auto have = [&](size_t i) { return i < seq_.size() ? seq_[i] : last_; };  // the stored sequence ends with last_
        const size_t len = last_ >= 0 ? seq_.size() + 1 : 0;
        while (lcp < len && lcp < prompt.size() && have(lcp) == prompt[lcp]) ++lcp;
        if (lcp < len) differ[0] = have(lcp);
        if (lcp < prompt.size()) differ[1] = prompt[lcp];
        lcp = std::min(lcp, seq_.size());
        Snap* best = nullptr;
        for (Snap& s : snaps_)
            if (s.pos > 0 && (size_t)s.pos <= lcp && (!best || s.pos > best->pos)) best = &s;
        if (best) {
            m_.load_state(best->host);
            keep = restored = best->pos;
            for (Snap& s : snaps_)
                if (s.pos > best->pos) s.pos = -1;  // their K/V rows are about to be overwritten
            // the lookup index knows only the kept tokens
            seq_.resize(keep);
            idx3_.clear();
            indexed_ = 0;
        }
    }
    if (keep == 0) reset();
    reused = (int)keep;
    if (had > 0 && restored < 0 && keep > 0) {
    } else if (had > 0 && (lcp > 64 || restored >= 0))  // a conversation that was changed, not just another one
        fprintf(stderr, "solo: the prompt shares %zu tokens with the last sequence (%zu tokens; then token %d there, %d here): %s%d of %zu tokens kept%c",
                lcp, had, differ[0], differ[1], restored >= 0 ? "continuing from a snapshot, " : "", (int)keep, prompt.size(), 10);
    read_total = (long)prompt.size();
    read_pos = (long)keep;
    // chunk ends: every max_batch tokens from the last turn mark or the start of the read, and at the turn marks themselves
    const int nm = (int)turn_mark.size();
    auto mark_at = [&](size_t e) {  // a turn mark ends at token e
        return nm > 0 && !snaps_.empty() && e >= (size_t)nm && std::equal(turn_mark.begin(), turn_mark.end(), prompt.begin() + (e - nm));
    };
    // SOLO_SNAP_SPLIT: 0 (default) = a read ends its chunks nowhere else than without snapshots, only the end of the prompt is saved;
    // 1 = chunks end at every turn mark, so a conversation is read in the same chunks whether or not earlier turns are still held (the
    // last bits of the logits then never depend on that), at ~0.15 s per earlier turn when it is read from scratch; 2 = at the
    // last marks only, those that get a snapshot
    static const int split = env_int("SOLO_SNAP_SPLIT", 0);
    std::vector<size_t> marks;
    for (size_t e = keep + 1; split && e < prompt.size(); ++e)
        if (mark_at(e)) marks.push_back(e);
    if (split == 2 && marks.size() + 1 > snaps_.size()) marks.erase(marks.begin(), marks.end() - (snaps_.size() - 1));
    const int B = m_.opt.max_batch;
    int computed = 0;
    size_t im = 0;
    for (size_t c = keep; c < prompt.size();) {
        while (im < marks.size() && marks[im] <= c) ++im;
        const size_t stop = im < marks.size() ? marks[im] : prompt.size();
        const int n = (int)std::min<size_t>(B, stop - c);
        if (c + n < prompt.size()) m_.prefetch_rows(prompt.data(), (int)c + n, (int)std::min<size_t>(B, prompt.size() - c - n));
        m_.forward(prompt.data() + c, n, (int)c, nullptr, false);
        if (opt_.mtp && m_.opt.load_mtp) m_.mtp_catchup(prompt.data() + c, n, (int)c);
        computed += n;
        c += n;
        read_pos = (long)c;
        // the last turns' starts, and the end of the prompt (its logits too, for the same request again)
        if (c == prompt.size() || (c == stop && marks.size() - im < snaps_.size())) snapshot((int)c);
        if (cancel && c < prompt.size()) {
            seq_.assign(prompt.begin(), prompt.begin() + c);
            last_ = prompt[c];
            return -1;
        }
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
    const int accepted = i;
    for (int k = 0; k < i; ++k)
        if (std::find(stop_toks.begin(), stop_toks.end(), d[k]) != stop_toks.end()) i = k;  // s[k] = d[k] is the last token
    if (budget >= 0) {
        i = std::min(i, std::max(0, budget - 1));
        budget -= i + 1;
    }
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
    stats.accepted += accepted;
    stats.emitted += n;
    if (K) {
        learn(from_lookup, K, accepted);
        if (from_lookup) {
            stats.lookup_steps++;
            stats.lookup_acc += accepted;
        } else {
            stats.mtp_steps++;
            stats.mtp_acc += accepted;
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
