// Project Neo: speculative generation.
// Each step feeds [last, d_1..d_K] in one forward (deferred: the recurrent state is kept), samples every row on the
// GPU, and accepts drafts while the sampled token equals the draft (sample-and-match: the output is a sample of the
// model itself, draft quality only changes the speed). The recurrent state then commits the accepted prefix, and
// the MTP block catches up on it.
#include "gen.h"
#include "gate.h"
#include "constrain.h"
#include "util.h"

#include <algorithm>
#include <fstream>
#include <iterator>
#include <set>
#include <cmath>
#include <cstring>

namespace neo {

namespace {
inline uint64_t h3(int a, int b, int c) {
    uint64_t x = (uint64_t)(uint32_t)a * 0x9E3779B97F4A7C15ull;
    x ^= (uint64_t)(uint32_t)b * 0xC2B2AE3D27D4EB4Full + (x << 7);
    x ^= (uint64_t)(uint32_t)c * 0x165667B19E3779F9ull + (x >> 5);
    return x;
}
}  // namespace

Generator::Generator(Model& m, const GenOptions& o, int snapshots, Generator* same_card)
    : opt_(o), n_turn_(std::max(0, snapshots)), lot_(same_card ? same_card->lot_ : std::make_shared<Lot>()), parked_(lot_->list),
      parked_mu_(lot_->mu), m_(m) {
    lot_->slots.push_back(this);
}

Generator::~Generator() {
    if (adj_) cudaFreeHost(adj_);
    leave_card();
    disk.reset();  // finishes writing; stored conversations stay for the next start
    if (lot_.use_count() == 1) {  // the last conversation slot of the card
        for (Conv& c : parked_) free_conv(c);
        parked_.clear();
    }
    drop_snaps(snaps_, -1);
}

void Generator::drop_snaps(std::vector<Snap>& v, int above) {
    size_t n = 0;
    for (Snap& s : v) {
        if (s.pos > above) m_.store->unref(s.slab);
        else v[n++] = s;
    }
    v.resize(n);
}

void Generator::free_conv(Conv& c) {
    for (int id : c.pages) m_.store->unref(id);
    drop_snaps(c.snaps, -1);
}

static uint64_t conv_id(const std::vector<int>& seq) { return checksum(seq.data(), seq.size() * sizeof(int)) ^ seq.size(); }

std::vector<Generator::Listed> Generator::listed() {
    std::vector<Listed> r;
    {
        std::lock_guard<std::mutex> l(idle_mu_);
        if (!serving_ && !seq_.empty())
            r.push_back({conv_id(seq_), (int)seq_.size(), (seq_.size() / PAGE_TOKENS + 1) * m_.store->slab_bytes(SlabStore::PAGE), now_s() - active_at_, true,
                         file_ ? DiskStore::file_of(*file_) : ""});
    }
    if (slot > 0) return r;  // as in forget()
    std::lock_guard<std::mutex> l(parked_mu_);
    for (const Conv& c : parked_)
        r.push_back({conv_id(c.seq), (int)c.seq.size(), conv_bytes(c), now_s() - c.used, false, c.file ? DiskStore::file_of(*c.file) : ""});
    return r;
}

std::vector<int> Generator::tokens_of(uint64_t id) {
    {
        std::lock_guard<std::mutex> l(idle_mu_);
        if (!serving_ && !seq_.empty() && conv_id(seq_) == id) return seq_;
    }
    std::lock_guard<std::mutex> l(parked_mu_);
    for (const Conv& c : parked_) if (conv_id(c.seq) == id) return c.seq;
    return {};
}

void Generator::forget(double older_s, bool dry, long& n, size_t& bytes, const std::set<uint64_t>* only) {
    {
        std::lock_guard<std::mutex> l(idle_mu_);  // no request can begin here meanwhile
        if (!serving_ && !seq_.empty() && now_s() - active_at_ >= older_s && (!only || only->count(conv_id(seq_)))) {
            ++n, bytes += (seq_.size() / PAGE_TOKENS + 1) * m_.store->slab_bytes(SlabStore::PAGE);
            if (!dry) reset();
        }
    }
    if (slot > 0) return;  // the card's slots share one list: its first slot answers for it
    std::lock_guard<std::mutex> l(parked_mu_);
    for (auto it = parked_.begin(); it != parked_.end();) {
        if (now_s() - it->used < older_s || (only && !only->count(conv_id(it->seq)))) {
            ++it;
            continue;
        }
        ++n, bytes += conv_bytes(*it);
        if (dry) {
            ++it;
            continue;
        }
        free_conv(*it);
        it = parked_.erase(it);
    }
}

void Generator::drop_parked() {
    std::lock_guard<std::mutex> l(parked_mu_);
    for (Conv& c : parked_) free_conv(c);
    parked_.clear();
    if (disk) disk->clear();
    file_.reset();
    file_pages_ = 0;
}

// Handover between cards: the parked conversation that shares the longest start with `prompt`, moved out of this list with its
// references. The same matching rule prefill uses, so a conversation that moved is the one the engine would have continued.
// A start of 64 tokens or less is not that conversation (prefill's own threshold): a handover would cost more than the
// re-read it saves, and could move the wrong one.
Generator::Conv Generator::export_conv(const std::vector<int>& prompt) {
    std::lock_guard<std::mutex> l(parked_mu_);
    auto common = [&](const std::vector<int>& q) {
        size_t n = 0;
        while (n < q.size() && n < prompt.size() && q[n] == prompt[n]) ++n;
        return n;
    };
    auto best = parked_.end();
    size_t bl = 0;
    for (auto it = parked_.begin(); it != parked_.end(); ++it) {
        const size_t l = common(it->seq);
        if (!next_of(*it, (int)l)) continue;  // only starts alike (the same system prompt and tools): another card's conversation, left there
        if (best == parked_.end() || l > bl) best = it, bl = l;
    }
    if (best == parked_.end() || bl <= 64) return {};
    Conv c = std::move(*best);
    parked_.erase(best);
    return c;
}

// the last tokens of a prompt ask for the reply (<|im_start|>assistant ...): the next request may have them otherwise
static constexpr int REPLY = 16;
static int shared(const std::vector<int>& q, const int* prompt, int n) {
    int k = 0;
    const int m = std::min((int)q.size(), n);
    while (k < m && q[k] == prompt[k]) ++k;
    return k;
}

int Generator::continues(const int* prompt, int n) const {
    const int k = shared(seq_, prompt, n);
    return k > 0 && gen0_ > 0 && k + REPLY >= std::min(gen0_, (int)seq_.size()) ? k : 0;
}

void Generator::begin() {
    std::lock_guard<std::mutex> l(idle_mu_);
    serving_ = true;
}
void Generator::end() {
    std::lock_guard<std::mutex> l(idle_mu_);
    serving_ = false;
}
bool Generator::idle_continues(const int* prompt, int n) const {
    std::lock_guard<std::mutex> l(idle_mu_);
    return !serving_ && continues(prompt, n) > 0;
}
bool Generator::park_idle() {
    std::lock_guard<std::mutex> l(idle_mu_);
    return !serving_ && park();
}

bool Generator::next_of(const Conv& c, int k) {
    int p = 0;
    for (const Snap& s : c.snaps)
        if (s.turn && s.pos < (int)c.seq.size()) p = std::max(p, s.pos);
    return k > 64 && k + REPLY >= p;
}

int Generator::holds(const int* prompt, int n, bool running, bool* here) const {
    int best = 0;
    if (running) {
        std::lock_guard<std::mutex> l(idle_mu_);
        if (!serving_) best = continues(prompt, n);
    }
    if (here) *here = best > 0;
    std::lock_guard<std::mutex> l(parked_mu_);
    for (const Conv& c : parked_) {
        const int k = shared(c.seq, prompt, n);
        if (k > best && next_of(c, k)) {
            best = k;
            if (here) *here = false;
        }
    }
    return best;
}

// what this slot has in place of a conversation: while a prompt is read, that prompt (its first read_pos tokens)
const std::vector<int>& Generator::held() const { return reading_ ? *reading_.load() : seq_; }

// the first pos tokens of another slot's conversation (pos: one of its snapshots), as a parked one; the card is this thread's
Generator::Conv Generator::share_from(Generator& g, int pos) {
    Conv c;
    m_.use_seq(g.slot);
    c.pages = m_.share_pages(pos);
    m_.use_seq(slot);
    const std::vector<int>& q = g.held();
    c.seq.assign(q.begin(), q.begin() + pos);
    c.last = (size_t)pos < q.size() ? q[pos] : g.last_;
    for (const Snap& s : g.snaps_)
        if (s.pos <= pos) {
            m_.store->ref(s.slab);
            c.snaps.push_back(s);
        }
    c.used = now_s();
    return c;
}

// a copy for another card: what the conversations in this card's slots (being served, or about to make room) share with prompt
Generator::Conv Generator::share_best(const std::vector<int>& prompt) {
    Generator* from = nullptr;
    int pos = 64;
    for (Generator* g : lot_->slots) {
        int k = shared(g->held(), prompt.data(), (int)prompt.size());
        if (g->reading_) k = std::min(k, (int)g->read_pos.load());
        for (const Snap& s : g->snaps_)
            if (s.pos <= k && s.pos < (int)prompt.size() && s.pos > pos) pos = s.pos, from = g;
    }
    return from ? share_from(*from, pos) : Conv{};
}

bool Generator::park_if(const std::vector<int>& prompt) {
    std::lock_guard<std::mutex> l(idle_mu_);
    return !serving_ && continues(prompt.data(), (int)prompt.size()) > 64 && park();
}

void Generator::leave_card() { lot_->slots.erase(std::remove(lot_->slots.begin(), lot_->slots.end(), this), lot_->slots.end()); }

Generator::Conv Generator::export_next() {
    park_idle();  // the running one joins the list (when it is long enough to be worth keeping)
    std::lock_guard<std::mutex> l(parked_mu_);
    if (parked_.empty()) return {};
    Conv c = std::move(parked_.front());
    parked_.pop_front();
    return c;
}

void Generator::import_conv(Conv& c) {
    if (!parking_) throw std::runtime_error("this context cannot park conversations");
    std::lock_guard<std::mutex> l(parked_mu_);
    c.used = now_s();
    put_parked(std::move(c));
    park_stats.parked++;
}

// The eviction order is "used longest ago first", across cards too (api.cpp compares the fronts of every card's list). A
// conversation counts as used when it last read a prompt or wrote a token: on several cards one stays on its card until
// that card serves another, so the time it was parked can be much later than its last use (0.8.0; it was the park time).
void Generator::put_parked(Conv&& c) {
    auto it = parked_.end();
    while (it != parked_.begin() && std::prev(it)->used > c.used) --it;
    parked_.insert(it, std::move(c));
}

void Generator::set_storage(const std::string& dir, size_t limit, const std::string& fp) {
    if (parking_ && limit > 0)
        disk.reset(new DiskStore(*m_.store, dir, limit, fp, m_.store->slab_bytes(SlabStore::PAGE), m_.store->slab_bytes(SlabStore::SNAP)));
}

// several cards: one store, made once by the pool
void Generator::set_storage(std::shared_ptr<DiskStore> d) { disk = std::move(d); }

void Generator::evict(Conv& c, const char* why) {
    park_stats.evicted++;
    const bool drop = !disk || c.snaps.empty() || c.seq.size() < 2048;
    // one line per decision, when it is made (the drive's "stored" line comes later, from its writer)
    const SlabStore& st = *m_.store;
    fprintf(stderr, "neo: evicted: parked conversation of %zu tokens, last used %.2f s ago, card %d, by %s: %s (memory %.2f GB used, "
            "%.2f GB being written, budget %.2f GB)%c", c.seq.size(), now_s() - c.used, m_.opt.device, why,
            drop ? "dropped" : "to the drive", st.used() / 1e9, disk ? disk->pending_bytes() / 1e9 : 0.0, st.budget() / 1e9, 10);
    if (drop) return free_conv(c);
    DiskJob j;
    j.conv = c.file;
    j.same_pages = c.file_pages;
    j.seq.swap(c.seq);
    j.pages.swap(c.pages);  // with their references
    j.last = c.last;
    for (Snap& s : c.snaps) {
        j.snap_pos.push_back(s.pos);
        j.snap_slab.push_back(s.slab);
        j.snap_turn.push_back(s.turn);
    }
    c.snaps.clear();
    disk->put(std::move(j));
}

void Generator::store_all() {
    if (!disk) return;
    park_idle();
    {
        std::lock_guard<std::mutex> l(parked_mu_);
        for (Conv& c : parked_) evict(c, "the stop");
        parked_.clear();
    }
    disk->drain();
}

size_t Generator::conv_bytes(const Conv& c) const {
    return c.pages.size() * m_.store->slab_bytes(SlabStore::PAGE) + c.snaps.size() * m_.store->slab_bytes(SlabStore::SNAP);
}

std::vector<Generator::ConvInfo> Generator::parked_info() const {
    std::lock_guard<std::mutex> l(parked_mu_);
    std::vector<ConvInfo> r;
    for (const Conv& c : parked_) r.push_back({(int)c.seq.size(), conv_bytes(c), now_s() - c.used, (int)c.snaps.size()});
    return r;
}

void Generator::set_parking(size_t budget, bool set_store_budget) {
    parking_ = budget > 0 && m_.can_park() && n_turn_ > 0;
    set_store_budget_ = set_store_budget;
    if (parking_ && set_store_budget_) m_.store->set_budget(budget);
}

// The store is over budget and this worker's own parked conversations are gone: the pool evicts from the other workers.
bool Generator::reclaim(size_t target) {
    SlabStore& st = *m_.store;
    while (st.used() > target) {
        std::lock_guard<std::mutex> l(parked_mu_);
        if (parked_.empty()) return false;
        evict(parked_.front(), "Generator::reclaim");
        parked_.pop_front();
    }
    return true;
}

bool Generator::evict_oldest(const char* why) {
    std::lock_guard<std::mutex> l(parked_mu_);
    if (parked_.empty()) return false;
    evict(parked_.front(), why);
    parked_.pop_front();
    return true;
}

int Generator::slab_for(SlabStore::Kind k, bool must) {
    SlabStore& st = *m_.store;
    const size_t n = st.slab_bytes(k);
    auto used = [&] { return st.used() - (disk ? std::min(st.used(), disk->pending_bytes()) : 0); };  // what is being stored is as good as free
    // several cards share the store: first this worker's own parked conversations, then the pool's hook (pages.h)
    // (0.8.0: api.cpp sets that hook, which evicts the oldest parked conversation of all cards, and before each prefill it
    // evicts other cards' conversations that are older than this worker's oldest, so that the loop below rarely has to
    // drop a recent one of its own. A change of the order here should keep to that rule: oldest of all cards first.)
    auto make_room = [&] {
        while (used() + n > st.budget()) {
            std::lock_guard<std::mutex> l(parked_mu_);
            if (parked_.empty()) return;
            evict(parked_.front(), "this card's slab_for");
            parked_.pop_front();
        }
    };
    make_room();
    if (used() + n > st.budget() && st.reclaim(st.budget() - n)) make_room();
    if (used() + n > st.budget() && !must) return -1;
    int id = st.get(k, true);
    if (disk && (id < 0 || disk->pending_bytes() > ((size_t)4 << 30))) {  // memory is really short, or the drive does not keep up: wait for it
        disk->drain();
        if (id < 0) id = st.get(k, true);
    }
    return id;
}

// which snapshots to keep: the last n_turn_ prompt ends; the first other one (the system prompt's end); the 32K grid for the last 128K
// tokens, every 128K before that
void Generator::thin(std::vector<Snap>& v, int end) {
    int turns = 0;
    std::vector<char> keep(v.size(), 0);
    for (size_t i = v.size(); i-- > 0;)
        if (v[i].turn) keep[i] = ++turns <= n_turn_;
    int last = -1 << 30;
    bool first = true;
    for (size_t i = 0; i < v.size(); ++i) {
        if (v[i].turn) continue;
        keep[i] = first || end - v[i].pos <= 128 * 1024 || v[i].pos - last >= 126 * 1024;
        if (keep[i]) last = v[i].pos;
        first = false;
    }
    size_t n = 0;
    for (size_t i = 0; i < v.size(); ++i) {
        if (keep[i]) v[n++] = v[i];
        else m_.store->unref(v[i].slab);
    }
    v.resize(n);
}

void Generator::snapshot(int pos, bool turn) {
    if (n_turn_ <= 0) return;
    if (!snaps_.empty() && snaps_.back().pos == pos) {
        snaps_.back().turn |= turn;
        return;
    }
    Snap s;
    s.pos = pos;
    s.turn = turn;
    snaps_.push_back(s);
    // make room first: the oldest prompt end's slab can serve again (its copy has finished: every forward waits for the stream)
    thin(snaps_, pos);
    if (snaps_.empty() || snaps_.back().pos != pos) return;
    const int id = slab_for(SlabStore::SNAP, true);
    if (id < 0) {
        snaps_.pop_back();
        return;
    }
    snaps_.back().slab = id;
    m_.save_state(m_.store->ptr(id));
}

// the running sequence becomes a parked conversation
bool Generator::park() {
    if (!parking_ || seq_.size() < 256) return false;
    const double t0 = now_s();
    const int n = (int)seq_.size();
    // its state now, so that it can go on exactly where it is
    const int id = slab_for(SlabStore::SNAP, false);
    if (id >= 0) {
        m_.save_state(m_.store->ptr(id), n);
        Snap s;
        s.pos = n;
        s.slab = id;
        s.turn = true;
        if (!snaps_.empty() && snaps_.back().pos == n) drop_snaps(snaps_, n - 1);
        snaps_.push_back(s);
        thin(snaps_, n);
    }
    Conv c;
    c.pages = m_.park_seq(n);
    c.seq.swap(seq_);
    c.last = last_;
    c.snaps.swap(snaps_);
    c.used = active_at_ > 0 ? active_at_ : now_s();
    c.file.swap(file_);
    c.file_pages = file_pages_;
    file_pages_ = 0;
    {
        std::lock_guard<std::mutex> l(parked_mu_);
        put_parked(std::move(c));
        park_stats.parked++;
        park_stats.park_ms = (now_s() - t0) * 1e3;
    }
    // over the budget (the running conversation may exceed it): the least recently used ones go, of all cards when they
    // share the store (another card's older one first), and never the last one of this card's list
    auto over = [&] { return m_.store->used() - std::min(m_.store->used(), disk ? disk->pending_bytes() : 0) > m_.store->budget(); };
    for (int guard = 0; guard < 1000 && over(); ++guard) {
        double age;
        {
            std::lock_guard<std::mutex> l(parked_mu_);
            if (parked_.empty()) break;
            age = now_s() - parked_.front().used;
        }
        if (evict_older_elsewhere && evict_older_elsewhere(age)) continue;  // without parked_mu_: api.cpp takes its own locks
        std::lock_guard<std::mutex> l(parked_mu_);
        if (parked_.size() <= 1 || !over()) break;
        evict(parked_.front(), "park (over budget)");
        parked_.pop_front();
    }
    park_stats.park_ms = (now_s() - t0) * 1e3;
    return true;
}

void Generator::set_embed_override(const float* rows, int n_rows) {
    embd_override_ = rows;
    embd_override_n_ = rows ? n_rows : 0;
}

void Generator::set_pos_override(const int* pos4, int n) {
    // copied: the caller's array need not outlive this call. (The server passed a temporary, which was freed before the
    // prefill read it: the image's positions then came from whatever reused that memory, the prompt's token ids among
    // others, and an answer changed with what had run before it.)
    if (pos4 && n > 0) pos_buf_.assign(pos4, pos4 + (size_t)4 * n);
    else pos_buf_.clear();
    pos_override_ = pos_buf_.empty() ? nullptr : pos_buf_.data();
    pos_override_n_ = pos_override_ ? n : 0;
}

void Generator::reset() {
    drop_snaps(snaps_, -1);
    file_.reset();
    file_pages_ = 0;
    seq_.clear();
    gen0_ = 0;
    last_ = -1;
    idx3_.clear();
    indexed_ = 0;
    m_.reset();
    if (opt_.mtp && m_.opt.load_mtp) m_.mtp_reset();
}

// NEO_DRAFT_TRACE=file (test): a line per prompt and step, for bench/draft_sim.py. With NEO_DRAFT_CHAINS=n (5 at most) nothing is
// drafted; instead each step records what the MTP block would propose n tokens ahead, each with its probability.
static FILE* trace() {
    static FILE* f = [] {
        FILE* g = getenv("NEO_DRAFT_TRACE") ? fopen(getenv("NEO_DRAFT_TRACE"), "a") : nullptr;
        if (g) setvbuf(g, nullptr, _IOLBF, 1 << 16);
        return g;
    }();
    return f;
}
static const int g_chains = std::min(5, env_int("NEO_DRAFT_CHAINS", 0));

void Generator::trace_prompt() {
    FILE* f = trace();
    if (!f) return;
    fprintf(f, "P %g %g %d", sp_.temp, sp_.top_p, sp_.top_k);
    for (int t : seq_) fprintf(f, " %d", t);
    fprintf(f, "\n");
    fflush(f);
}

void Generator::trace_chains() {
    const int pos = (int)seq_.size();
    fprintf(trace(), "S %d %d", pos, last_);
    int prev = last_;
    for (int k = 0; k < g_chains; ++k) {
        m_.mtp_draft(prev, pos + k, k);
        float p;
        m_.sample(1, SampleParams(), 0, &prev, &p);
        fprintf(trace(), " %d %.4f", prev, p);
    }
    fprintf(trace(), "\n");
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
    const bool mtp = opt_.mtp && m_.opt.load_mtp;
    if (best < 0 || best_m < std::max(3, mtp ? opt_.lookup_min : 3)) return 0;
    // longer matches earn longer drafts
    const int len = std::min({maxlen, n - 1 - best, 2 * best_m});
    for (int i = 1; i <= len && seq_[best + i] < m_.hp.n_vocab; ++i) d.push_back(seq_[best + i]);  // never an image token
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
    if (*tok >= m_.hp.n_vocab) return false;  // an image token: nothing to penalise
    *val = c.mult * powf(c.base, (float)(std::min(s.m, c.cap) - c.allowed));
    return true;
}

void Generator::force(int tok) {
    const int pos = (int)seq_.size();
    m_.forward(&last_, 1, pos, nullptr, false);
    lp_out.clear();
    if (logprobs_k >= 0) {  // the forced token's probability in the row it now takes
        lp_out.resize(1);
        m_.logprobs(1, logprobs_k, lp_out.data(), &tok);
    }
    if (opt_.mtp && m_.opt.load_mtp) m_.mtp_catchup(&last_, 1, pos);
    if (loop_cfg.mode > 0) {
        const int e = last_;
        loop_observe(loop_, &e, pos);
    }
    seq_.push_back(last_);
    last_ = tok;
    if (constraint) constraint->advance(tok);  // forced: it counts whether the constraint takes it or not
    if (adjust.on) adj_write(tok);
}

// the row drawn again among the tokens the constraint allows. The mask may be a superset (constrain.cpp, fill): a token it
// gives that the constraint refuses is taken out and the row drawn again, which with the same noise is still the exact
// constrained draw. When nothing is left, the first end token in the mask ends the answer.
int Generator::constrained_draw(int row, uint64_t seed) {
    const int V = constraint->n_vocab();
    const uint32_t* allowed = constraint->next_allowed();
    std::vector<uint32_t> mask(allowed, allowed + (V + 31) / 32);
    cons_stats.redrawn++;
    for (int tries = 0; tries < 256; ++tries) {
        const int t = m_.resample(row, sp_, seed, mask.data());
        if (t < 0) break;
        if (constraint->allows(t)) return t;
        mask[t >> 5] &= ~(1u << (t & 31));
        cons_stats.extra++;
    }
    for (int t : stop_toks)  // the request's end tokens
        if (t >= 0 && t < V && constraint->allows(t)) return t;
    return stop_toks.empty() ? 0 : stop_toks[0];
}

int Generator::prefill(const std::vector<int>& prompt, const SampleParams& sp, uint64_t seed) {
    sp_ = sp;
    seed_ = seed;
    // M-RoPE positions for every cell of this prompt (an image's 2-D grid, and the shift of the text after it), and for the
    // answer after it; without an image every cell is its index, as text has always been
    if (pos_override_ && pos_override_n_ == (int)prompt.size() && !prompt.empty()) {
        const int n = pos_override_n_;
        m_.set_positions(pos_override_, n, pos_override_[n - 1] + 1 - n);
    } else {
        m_.set_positions(nullptr, 0, 0);
    }
    pos_override_ = nullptr;  // one request only
    pos_override_n_ = 0;
    const float* img_rows = embd_override_;  // the same: image rows, by prompt index, for this prefill only
    const int img_rows_n = embd_override_n_;
    embd_override_ = nullptr;
    embd_override_n_ = 0;
    ImageSource src = std::move(img_src_);  // the same: image rows on demand, for this prefill only
    img_src_ = ImageSource();
    // per-request acceptance priors (NEO_ACC_RESET=0 keeps them across requests), also when a conversation goes on: the draft
    // lengths, and with them the last bits of the logits, must not depend on what the server did before: acceptance learned on one task
    // (fresh reasoning) cut the next task's lookup drafts (bench.py edits after fresh: 124/130 -> 102/101 tok/s)
    static const bool acc_reset = !getenv("NEO_ACC_RESET") || atoi(getenv("NEO_ACC_RESET"));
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
        auto common = [&](const std::vector<int>& q) {
            size_t n = 0;
            while (n < q.size() && n < prompt.size() && q[n] == prompt[n]) ++n;
            return n;
        };
        // a snapshot at the prompt's very end must hold the logits that choose the next token (Model::save_state)
        auto usable = [&](const Snap& s) { return (size_t)s.pos < prompt.size() || m_.state_has_logits(m_.store->ptr(s.slab)); };
        auto best_of = [&](const std::vector<Snap>& v, size_t lcp) {
            int p = 0;
            for (const Snap& s : v)
                if ((size_t)s.pos <= lcp && s.pos > p && usable(s)) p = s.pos;
            return p;
        };
        lcp = common(seq_);
        const bool to_end = lcp == seq_.size() && lcp < prompt.size();  // it ends with last_, which is not in seq_
        if (last_ >= 0 && lcp < seq_.size()) differ[0] = seq_[lcp];
        else if (to_end) differ[0] = last_;
        if (lcp < prompt.size()) differ[1] = prompt[lcp];
        int pos = best_of(snaps_, lcp);
        // A parked conversation that shares more; switching costs ~20-50 ms, reading 64 tokens about as much. It is moved
        // out of the list while it is used: parking below cannot evict it then, and another thread handing a conversation
        // over sees a consistent list. Its slabs stay referenced, so it is valid either way.
        Conv from_conv;
        bool have_from = false;
        size_t from_lcp = 0;
        auto pick = [&] {
            std::lock_guard<std::mutex> l(parked_mu_);
            auto best = parked_.end();
            size_t bl = 0;
            for (auto it = parked_.begin(); it != parked_.end(); ++it) {
                const size_t l = common(it->seq);
                const int p = best_of(it->snaps, l);
                if (p > pos + 64) pos = p, best = it, bl = l;
            }
            if (best == parked_.end()) return;
            from_lcp = bl;
            from_conv = std::move(*best);
            parked_.erase(best);
            have_from = true;
        };
        pick();
        // several slots: the conversation another slot holds, or the prompt it is reading, may share more (the same request sent twice,
        // the same system prompt, a branch). Its pages up to one of its snapshots are shared, as a parked conversation's are; it goes on
        // undisturbed
        Generator* sib = nullptr;
        size_t sl = 0;
        auto with = [&](const Generator* g) {  // the tokens prompt shares with what g's slot has in place
            const size_t l = common(g->held());
            return g->reading_ ? std::min(l, (size_t)g->read_pos.load()) : l;
        };
        if (gate && parking_) {
            // a part that another slot is reading right now is not read twice: wait for it, if that saves more than a chunk
            Generator* ahead = nullptr;
            long to = pos + m_.opt.max_batch;
            for (Generator* g : lot_->slots) {
                if (g == this || !g->reading_) continue;
                const size_t l = common(*g->reading_.load());
                long p = 0;  // the last snapshot it will make in the shared part
                if (l == g->reading_.load()->size()) p = (long)l;
                else if (g->sys_end >= 2048 && (size_t)g->sys_end <= l) p = g->sys_end;
                if (p > to && g->read_pos < p) ahead = g, to = p;
            }
            if (ahead) gate->wait(slot, [&] { return cancel || !ahead->reading_ || ahead->read_pos >= to; });
        }
        for (Generator* g : lot_->slots) {
            if (g == this || !parking_) continue;
            const size_t l = with(g);
            const int p = best_of(g->snaps_, l);
            if (p > pos + 64) pos = p, sib = g, sl = l;
        }
        if (sib) {
            Conv c = share_from(*sib, pos);
            if (have_from) {
                std::lock_guard<std::mutex> l(parked_mu_);
                put_parked(std::move(from_conv));
            }
            from_conv = std::move(c);
            have_from = true;
            from_lcp = sl;
        }
        // the drive's part needs no card: other conversations go on meanwhile
        auto off_card = [&](auto&& f) {
            if (!gate) return f();
            gate->release(slot);
            try {
                f();
            } catch (...) {
                gate->acquire(slot);
                throw;
            }
            gate->acquire(slot);
        };
        // stored conversations: reading one back takes ~0.5 to 3 s, so it must save more than that
        // their copy at the prompt's end cannot choose the next token. Nor can one where the stored conversation itself ends: versions
        // before 0.10.0 stored the wrong logits there, without a mark; the last turn is read again instead
        std::set<const DiskConv*> no_logits;
        for (int tries = 0; disk && tries < 4; ++tries) {  // again only after a damaged copy
            if (disk->pending_match(prompt) > (size_t)pos + 2048) off_card([&] { disk->drain(); });
            std::shared_ptr<DiskConv> dc;
            int ds = -1, dp = 0;
            size_t dl = 0;
            {
                std::lock_guard<std::mutex> l(disk->lock());
                for (auto& x : disk->list) {
                    const size_t lc = common(x->seq);
                    for (size_t i = 0; i < x->snaps.size(); ++i)
                        if ((size_t)x->snaps[i].pos <= lc && !((size_t)x->snaps[i].pos == prompt.size() && (x->seq.size() == prompt.size() || no_logits.count(x.get()))) && x->snaps[i].pos > std::max(dp, pos + 2048)) dc = x, ds = (int)i, dp = x->snaps[i].pos, dl = lc;
                }
            }
            if (!dc) break;
            {
                const double t0 = now_s();
                Conv c;
                const int np = (dp + PAGE_TOKENS - 1) / PAGE_TOKENS;
                std::vector<int> which(np);
                bool ok = true;
                Snap sn;
                sn.pos = dp;
                sn.turn = dc->snaps[ds].turn;
                // the conversation that would be switched to must not be pushed out for this
                for (int i = 0; i < np && ok; ++i) {
                    which[i] = i;
                    const int id = slab_for(SlabStore::PAGE, true);
                    ok = id >= 0;
                    if (ok) c.pages.push_back(id);
                }
                if (ok) ok = (sn.slab = slab_for(SlabStore::SNAP, true)) >= 0;
                if (ok) c.snaps.push_back(sn);
                bool loaded = false;
                if (ok) off_card([&] { loaded = disk->load(*dc, which, c.pages, ds, sn.slab); });
                if (ok && !loaded) {
                    fprintf(stderr, "neo: the stored copy of a conversation of %zu tokens is damaged; it is dropped and read again%c", dc->seq.size(), 10);
                    disk->erase(dc);
                    ok = false;
                }
                if (ok && (size_t)dp == prompt.size() && !m_.state_has_logits(m_.store->ptr(sn.slab))) no_logits.insert(dc.get()), ok = false;
                if (ok) {
                    fprintf(stderr, "neo: %d tokens of a conversation read back from storage (%.2f GB in %.2f s)%c", dp,
                            (np * (double)m_.store->slab_bytes(SlabStore::PAGE) + m_.store->slab_bytes(SlabStore::SNAP)) / 1e9, now_s() - t0, 10);
                    c.seq.assign(dc->seq.begin(), dc->seq.begin() + dp);
                    c.last = (size_t)dp == dc->seq.size() ? dc->last : dc->seq[dp];
                    c.used = now_s();
                    if ((int)dc->seq.size() - dp < 4096) {  // the same conversation goes on: its file too
                        c.file = dc;
                        c.file_pages = dp / PAGE_TOKENS;
                    }
                    if (have_from) {
                        std::lock_guard<std::mutex> l(parked_mu_);
                        put_parked(std::move(from_conv));
                    }
                    from_conv = std::move(c);
                    have_from = true;
                    from_lcp = dl;
                    pos = dp;
                    break;
                } else {
                    free_conv(c);
                    // slab_for may have pushed the earlier choice out: choose again
                    if (have_from) {
                        std::lock_guard<std::mutex> l(parked_mu_);
                        put_parked(std::move(from_conv));
                        have_from = false;
                    }
                    from_lcp = 0, pos = best_of(snaps_, lcp);
                    pick();
                }
            }
        }
        const size_t shared = have_from ? from_lcp : lcp;
        if (pos > 0) (shared - pos <= 4096 ? park_stats.hits : park_stats.partial)++;
        else park_stats.misses++;
        constexpr int KEEP_TAIL = 4096;  // what a conversation holds past the point where the prompt leaves it is worth a place of its own
        if (!have_from) {
            const int tail = (int)seq_.size() - pos;
            if (pos > 0 && (!parking_ || tail < KEEP_TAIL)) {  // go back in place
                for (Snap& s : snaps_)
                    if (s.pos == pos) m_.load_state(m_.store->ptr(s.slab));
                m_.rollback(pos);
                drop_snaps(snaps_, pos);
                seq_.resize(pos);
                file_pages_ = std::min(file_pages_, pos / PAGE_TOKENS);
                keep = pos;
            } else {
                // and branch off from it: pos is the snapshot the parked conversation now holds, so pick() must not
                // require a better one than that (it would find none, and the whole prompt would be read again)
                if (park() && pos > 0) {
                    pos = 0;
                    pick();
                }
            }
        } else {
            park();  // it is out of the list, so this cannot evict it
        }
        if (keep == 0 && pos > 0 && have_from) {
            const double t0 = now_s();
            Conv& c = from_conv;
            const bool take = (int)c.seq.size() - pos < KEEP_TAIL;
            reset();
            m_.resume_seq(c.pages, pos, c.seq.data(), take);
            for (Snap& s : c.snaps)
                if (s.pos <= pos) {
                    if (s.pos == pos) m_.load_state(m_.store->ptr(s.slab));
                    m_.store->ref(s.slab);
                    snaps_.push_back(s);
                }
            seq_.assign(c.seq.begin(), c.seq.begin() + pos);
            c.used = now_s();
            if (take) {
                file_ = c.file;
                file_pages_ = std::min(c.file_pages, pos / PAGE_TOKENS);
                free_conv(c);
                have_from = false;
            }
            keep = pos;
            park_stats.resume_ms = (now_s() - t0) * 1e3;
            fprintf(stderr, "neo: back to a parked conversation at token %d of %zu (%.0f ms)%c", pos, prompt.size(), park_stats.resume_ms, 10);
        }
        if (have_from) {  // it stays parked, most recently used
            std::lock_guard<std::mutex> l(parked_mu_);
            put_parked(std::move(from_conv));
        }
        if (keep > 0) {
            restored = (int)keep;
            idx3_.clear();  // the lookup index knows only the kept tokens
            indexed_ = 0;
        }
    }
    if (keep == 0) reset();
    reused = (int)keep;
    if (had > 0 && restored < 0 && keep > 0) {
    } else if (had > 0 && (lcp > 64 || restored >= 0))  // a conversation that was changed, not just another one
        fprintf(stderr, "neo: the prompt shares %zu tokens with the last sequence (%zu tokens; then token %d there, %d here): %s%d of %zu tokens kept%c",
                lcp, had, differ[0], differ[1], restored >= 0 ? "continuing from a snapshot, " : "", (int)keep, prompt.size(), 10);
    read_total = (long)prompt.size();
    read_pos = (long)keep;
    struct Reading {  // for the other slots: what is being read (only while this runs)
        std::atomic<const std::vector<int>*>& r;
        ~Reading() { r = nullptr; }
    } reading{reading_};
    if (gate) reading_ = &prompt;
    if (gate && keep < prompt.size()) gate->pass(slot, (long)(prompt.size() - keep), true);  // now it is known how much there is to read
    // What is read stays read, and the next prompt continues there, as after a cancel; -2 says why.
    auto stop_at = [&](size_t c) {
        seq_.assign(prompt.begin(), prompt.begin() + c);
        last_ = prompt[c];
        gen0_ = (int)c;
        active_at_ = now_s();
        return -2;
    };
    // The images of the part still to read, and only those: a resumed or parked conversation keeps its images' K/V, so they
    // are never asked for (and never encoded) again. Without rows for them the prompt is not read: an image token would
    // otherwise go in as the plain <|image_pad|> row, a silent drop of the image.
    const int V = m_.hp.n_vocab;
    bool img_ahead = false;
    for (size_t i = keep; i < prompt.size() && !img_ahead; ++i) img_ahead = prompt[i] >= V;
    if (img_ahead && !img_rows) {
        if (!src.prepare || !src.row) {
            fprintf(stderr, "neo: the prompt has image tokens but no image rows%c", 10);
            return stop_at(keep);
        }
        if (gate) gate->release(slot);  // encoding them takes seconds of processor time: the card serves others meanwhile
        const bool got = src.prepare((int)keep);
        if (gate) gate->acquire(slot);
        if (!got) return stop_at(keep);
    }
    // chunk ends: every max_batch tokens from the last turn mark or the start of the read, and at the turn marks themselves
    const int nm = (int)turn_mark.size();
    auto mark_at = [&](size_t e) {  // a turn mark ends at token e
        return nm > 0 && n_turn_ > 0 && e >= (size_t)nm && std::equal(turn_mark.begin(), turn_mark.end(), prompt.begin() + (e - nm));
    };
    // NEO_SNAP_SPLIT: 0 (default) = a read ends its chunks nowhere else than without snapshots, only the end of the prompt is saved;
    // 1 = chunks end at every turn mark, so a conversation is read in the same chunks whether or not earlier turns are still held (the
    // last bits of the logits then never depend on that), at ~0.15 s per earlier turn when it is read from scratch; 2 = at the
    // last marks only, those that get a snapshot
    static const int split = env_int("NEO_SNAP_SPLIT", 0);
    std::vector<size_t> marks;
    for (size_t e = keep + 1; split && e < prompt.size(); ++e)
        if (mark_at(e)) marks.push_back(e);
    if (split == 2 && (int)marks.size() + 1 > n_turn_) marks.erase(marks.begin(), marks.end() - (n_turn_ - 1));
    // a long system prompt (with its tools) ends a chunk, for the conversations that start with the same one
    if (n_turn_ > 0 && sys_end >= 2048 && (size_t)sys_end > keep && (size_t)sys_end < prompt.size()) {
        marks.push_back(sys_end);
        std::sort(marks.begin(), marks.end());
        marks.erase(std::unique(marks.begin(), marks.end()), marks.end());
    }
    static const int grid = std::max(4096, env_int("NEO_SNAP_EVERY", 32768));
    const int B = m_.opt.max_batch;
    int computed = 0;
    size_t im = 0;
    for (size_t c = keep; c < prompt.size();) {
        while (im < marks.size() && marks[im] <= c) ++im;
        const size_t stop = im < marks.size() ? marks[im] : prompt.size();
        const int n = (int)std::min<size_t>(B, stop - c);
        if (c + n < prompt.size()) m_.prefetch_rows(prompt.data(), (int)c + n, (int)std::min<size_t>(B, prompt.size() - c - n));
        if (img_rows && (size_t)img_rows_n >= c + n) m_.set_embed_override(img_rows + c * m_.hp.n_embd, n);
        else if (img_ahead && !img_rows) {
            // this chunk's image rows, gathered (the model reads the override only at image tokens)
            const int E = m_.hp.n_embd;
            bool any = false;
            for (int t = 0; t < n; ++t) {
                if (prompt[c + t] < V) continue;
                if (!any) img_chunk_.resize((size_t)n * E), any = true;
                int run = 0;
                const float* r = src.row((int)(c + t), &run);
                if (!r || run < 1) return stop_at(c);
                int k = 0;
                for (; k < run && t + k < n && prompt[c + t + k] >= V; ++k) memcpy(img_chunk_.data() + (size_t)(t + k) * E, r + (size_t)k * E, (size_t)E * 4);
                t += k - 1;
            }
            if (any) m_.set_embed_override(img_chunk_.data(), n);
        }
        m_.forward(prompt.data() + c, n, (int)c, nullptr, false);
        m_.set_embed_override(nullptr, 0);  // one chunk only: the rows are indexed from the prompt's start
        if (opt_.mtp && m_.opt.load_mtp) m_.mtp_catchup(prompt.data() + c, n, (int)c);
        computed += n;
        c += n;
        read_pos = (long)c;
        // the last turns' starts, and the end of the prompt (its logits too, for the same request again)
        if (c == prompt.size()) snapshot((int)c, true);
        else if (sys_end >= 2048 && c == (size_t)sys_end) snapshot((int)c, false);
        else if (c == stop && (int)(marks.size() - im) < n_turn_) snapshot((int)c, true);
        else if (parking_ && c / grid != (c - n) / grid) snapshot((int)c, false);
        if (cancel && c < prompt.size()) {
            seq_.assign(prompt.begin(), prompt.begin() + c);
            last_ = prompt[c];
            gen0_ = (int)c;
            return -1;
        }
        if (gate && c < prompt.size()) gate->pass(slot, (long)(prompt.size() - c));
    }
    seq_.assign(prompt.begin(), prompt.end());
    gen0_ = (int)prompt.size();
    if (trace()) trace_prompt();
    if (opt_.mtp_odds) {  // each answer starts from the same: a request sent again is drafted the same way, whatever ran before it
        static const double us = env_int("NEO_MTP_US", 400), tok_us = env_int("NEO_TOK_US", 8000);
        MTP_MS = us * 1e-3;
        recent_ = .75, gain_ms_ = 20 * tok_us * 1e-3, gain_n_ = 20;
        acc_s_[1] = 9, acc_t_[1] = 10;
    }
    loop_ = LoopState();
    loop_nudged = loop_obs = 0;
    loop_secs = 0;
    int tok;
    const uint64_t sd = noise_seed(seed_, (int)prompt.size());
    if (adjust.on) adj_begin(prompt);
    m_.sample(1, sp_, sd, &tok, nullptr, nullptr, adjust.on ? adj_ : nullptr, &adj_par_);
    cons_stats = ConstraintStats();
    if (constraint) {
        const double t0 = now_s();
        if (!constraint->allows(tok)) tok = constrained_draw(0, sd);
        constraint->advance(tok);
        cons_stats.ms += (now_s() - t0) * 1e3;
    }
    last_ = tok;
    if (adjust.on) adj_write(tok);
    lp_out.clear();
    if (logprobs_k >= 0) {
        lp_out.resize(1);
        m_.logprobs(1, logprobs_k, lp_out.data());
    }
    active_at_ = now_s();  // the time this conversation counts as used, when it is parked (put_parked)
    return computed;
}

// ---- penalties and logit_bias (sample.h, adjust_rows)
int Generator::adj_entry(int tok) {
    if (tok < 0 || tok >= (int)adj_at_.size()) return -1;  // an image's token
    if (adj_at_[tok] < 0) {
        adj_at_[tok] = adj_par_.n;
        const bool c = tok < (int)adjust.control.size() && adjust.control[tok];
        adj_[adj_par_.n++] = {tok, 0.f, 0, c ? ADJ_CONTROL : 0};
    }
    return adj_at_[tok];
}
void Generator::adj_write(int tok) {
    const int i = adj_entry(tok);
    if (i >= 0) ++adj_[i].count;
}
void Generator::adj_begin(const std::vector<int>& prompt) {
    const int V = m_.hp.n_vocab;
    if (!adj_) CK(cudaHostAlloc((void**)&adj_, (size_t)V * sizeof(AdjEntry), cudaHostAllocDefault));  // 4 MB of system memory, for the first such request
    adj_at_.assign(V, -1);
    adj_par_ = AdjPar();
    adj_par_.presence = adjust.presence, adj_par_.frequency = adjust.frequency, adj_par_.repetition = adjust.repetition;
    for (auto& b : adjust.bias) {
        const int i = adj_entry(b.first);
        if (i >= 0) adj_[i].bias += b.second;
    }
    const size_t from = adjust.out_from < 0 ? prompt.size() : std::min(prompt.size(), (size_t)adjust.out_from);
    if (adjust.repetition != 1.f)
        for (size_t k = 0; k < from; ++k) {
            const int i = adj_entry(prompt[k]);
            if (i >= 0) adj_[i].flags |= ADJ_PROMPT;
        }
    if (adjust.repetition != 1.f || adjust.presence != 0.f || adjust.frequency != 0.f)
        for (size_t k = from; k < prompt.size(); ++k) adj_write(prompt[k]);
}

static double g_t[6];
static long g_win[17], g_acc[17];  // by window size: steps, tokens they gave
static const bool g_prof = getenv("NEO_GEN_PROF") != nullptr;
void gen_prof_dump() {
    if (g_prof)
        fprintf(stderr, "gen profile s: lookup %.3f mtp_draft %.3f verify %.3f commit %.3f catchup %.3f\n", g_t[0],
                g_t[1], g_t[2], g_t[3], g_t[4]);
    if (g_prof)
        for (int k = 1; k <= 16; ++k)
            if (g_win[k]) fprintf(stderr, "gen profile window %d: %ld steps, %.2f tokens a step\n", k, g_win[k], (double)g_acc[k] / g_win[k]);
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

static double g_tq;
static void lap(int k) {
    if (!g_prof) return;
    cudaDeviceSynchronize();
    const double t = now_s();
    g_t[k] += t - g_tq;
    g_tq = t;
}

int Generator::step(std::vector<int>& out) {
    if (gate) return gate->step(*this, out);
    step_plan();
    step_run();
    return step_finish(out);
}

// How the draft of the word at place `at` is drawn: a sampled answer's with the noise that word will be drawn with, so that the two agree
// as often as the distributions allow. Only the draft depends on it, never the answer
DraftDraw Generator::draft_draw(int at) const {
    static const int on = env_int("NEO_DRAFT_DRAW", 1);
    static const double rel = env_int("NEO_DRAFT_CUT", 50) * 1e-2;
    DraftDraw dd;
    if (!on || sp_.temp <= 0.f) return dd;
    static const double sharp = env_int("NEO_DRAFT_SHARP", 150) * 1e-2;
    dd.it = (float)(sharp / sp_.temp);
    dd.cut = (float)(sp_.temp * std::log(std::max({(double)sp_.min_p, (1. - sp_.top_p) * rel, 1e-6})));
    dd.key = noise_seed(seed_, at);
    return dd;
}

// The MTP block's drafts: a token goes into the window while its chance of being accepted, times what a token is worth now, pays for
// its column, counting what drafting on may bring
void Generator::draft_chain(std::vector<int>& d) {
    const int pos = (int)seq_.size();
    const double worth = gain_ms_ / gain_n_;  // ms per token, lately
    const SampleParams greedy;
    double cum = 1;
    int prev = last_;
    for (int k = 0; k < opt_.mtp_max; ++k) {
        // Upper bound on the existing post-draft test: acceptance cannot exceed one.
        // Forced drafts retain their diagnostic behavior.
        if (k > 0 && !env_int("NEO_DRAFT_ALWAYS", 0)) {
            double ahead = 0, v = 0, q = cum;
            for (int i = k + 1; i < opt_.mtp_max; ++i) {
                q *= .88;
                v += q * worth - MTP_MS;
                ahead = std::max(ahead, v - (cost_[i + 2] - cost_[k + 2]));
            }
            if (cum * worth + ahead < cost_[k + 2] - cost_[k + 1]) break;
        }
        m_.mtp_draft(prev, pos + k, k, draft_draw(pos + 1 + k));
        int t;
        float p;
        m_.sample(1, greedy, 0, &t, &p);
        // its chance, fitted on traces (bench/draft_sim.py): the block's own probability says too much
        const double z = -.861 + .588 * std::min(9.0, std::log(p / (1 - p + 1e-5))) - (k == 0 ? 0 : k == 1 ? .361 : .618) +
                         .337 * std::log(recent_ / (1 - recent_));
        const double a = 1 / (1 + std::exp(-z));
        static const int always = env_int("NEO_DRAFT_ALWAYS", 0);  // test: so many drafts whatever their chance, and what they were
        if (always) {
            if (trace()) fprintf(trace(), "D %d %.5f %.4f\n", k, p, recent_);
            d.push_back(t), prev = t;
            if (k + 1 == always) return;
            continue;
        }
        cum *= a;
        double ahead = 0, v = 0, q = cum;
        for (int i = k + 1; i < opt_.mtp_max; ++i) {
            q *= a > .9 ? .88 : .6;  // how often the next one is accepted after a sure, a doubtful one
            v += q * worth - MTP_MS;
            ahead = std::max(ahead, v - (cost_[i + 2] - cost_[k + 2]));
        }
        // several conversations on the card: a lone token cannot share a step with the others, so one draft always goes
        if ((k > 0 || !gate) && cum * worth + ahead < cost_[k + 2] - cost_[k + 1]) break;
        d.push_back(t);
        prev = t;
        if (ahead <= 0) break;
    }
}

Seg Generator::step_seg() const { return {slot, plan_.in.data(), (int)plan_.in.size(), (int)seq_.size()}; }

// the window of the next step: the last token and its drafts
void Generator::step_plan() {
    if (g_prof) g_tq = now_s();
    const int pos = (int)seq_.size();
    const int maxT = 16;
    std::vector<int> d;
    bool from_lookup = false;
    const bool draft = this->draft && !g_chains;
    if (trace() && g_chains) trace_chains();
    const double tp = now_s();
    if (draft && opt_.lookup && lookup_draft(last_, std::min(opt_.lookup_max, maxT - 1), d) > 0) {
        const int K = best_len((int)d.size(), acc_s_[1] / std::max(acc_t_[1], 1e-9));
        d.resize(K);
        from_lookup = K > 0;
    }
    lap(0);
    if (draft && d.empty() && opt_.mtp && m_.opt.load_mtp) {
        if (opt_.mtp_odds) draft_chain(d);
        const int kmax = opt_.mtp_odds ? 0 : std::min(opt_.mtp_max, std::max(1, best_len(opt_.mtp_max, acc_s_[0] / std::max(acc_t_[0], 1e-9))));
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
    static const int fuzz = env_int("NEO_DRAFT_FUZZ", 0);  // test: drafts of 1 to 15 arbitrary tokens, nearly all rejected
    if (fuzz) {
        d.assign(1 + (pos * 7L) % 15, 0);
        for (size_t k = 0; k < d.size(); ++k) d[k] = 1000 + (int)((pos * 7919L + k * 104729L) % 90000);
    }
    if (constraint && !d.empty()) {  // drafts end at the first token the constraint refuses: it could never be accepted
        const double t0 = now_s();
        const uint64_t s0 = constraint->save();
        size_t keep = 0;
        for (; keep < d.size() && constraint->allows(d[keep]); ++keep) constraint->advance(d[keep]);
        constraint->restore(s0);
        cons_stats.drafts_cut += d.size() - keep;
        d.resize(keep);
        cons_stats.ms += (now_s() - t0) * 1e3;
    }
    lap(1);
    const int K = (int)d.size();
    std::vector<int>& in = plan_.in;
    in.resize(1 + K);
    in[0] = last_;
    for (int k = 0; k < K; ++k) in[1 + k] = d[k];
    plan_.from_lookup = from_lookup;
    plan_.draft_ms = (now_s() - tp) * 1e3;
    // loop guard: the state after each row's input token, and that row's penalty (if any)
    RowPen& pen = plan_.pen;
    bool& any_pen = plan_.any_pen;
    any_pen = false;
    if (loop_cfg.mode > 0) {
        const double tg = now_s();
        LoopState ls = loop_;
        for (int j = 0; j <= K; ++j) {
            loop_observe(ls, in.data(), pos + j);
            plan_.snap[j] = ls;
            pen.tok[j] = -1;
            if (loop_pen(ls, in.data(), pos + j, &pen.tok[j], &pen.val[j])) any_pen = true;
        }
        loop_secs += now_s() - tg;
    }
}

void Generator::step_run() {
    const int n = (int)plan_.in.size();
    plan_.t0 = now_s();
    m_.forward(plan_.in.data(), n, (int)seq_.size(), nullptr, n > 1, n > 1);
}

// the window's logits are there: sample, accept, commit
int Generator::step_finish(std::vector<int>& out) {
    const int pos = (int)seq_.size();
    const std::vector<int>& in = plan_.in;
    const int K = (int)in.size() - 1;
    const int* d = in.data() + 1;
    const bool from_lookup = plan_.from_lookup, any_pen = plan_.any_pen;
    const RowPen& pen = plan_.pen;
    int s[32];
    const uint64_t sd = noise_seed(seed_, pos + 1);  // row j draws the word at pos + 1 + j
    if (adjust.on)
        for (int j = 0; j < K; ++j) adj_entry(d[j]), adj_par_.d[j] = d[j];
    m_.sample(1 + K, sp_, sd, s, nullptr, any_pen ? &pen : nullptr, adjust.on ? adj_ : nullptr, &adj_par_);
    const double tv = (now_s() - plan_.t0) * 1e3;
    // test (replay): the answer is that text whatever the rows say, so that two builds do the same steps
    if (!replay.empty() && replay_says)  // where the model would have written another word than the text (rows behind right drafts only)
        for (int j = 0; j <= K; ++j) {
            const size_t at = (size_t)std::max(0, pos + 1 + j - gen0_);
            if (at >= replay.size()) break;
            if (s[j] != replay[at]) replay_says((int)at, K + 1, j, s[j]);
            if (j < K && d[j] != replay[at]) break;
        }
    if (!replay.empty())
        for (int j = 0; j <= K; ++j) s[j] = replay[std::min((size_t)std::max(0, pos + 1 + j - gen0_), replay.size() - 1)];
    if (constraint) {
        // row j decides the token after the drafts before it: each row's token in the state those drafts lead to, drawn again
        // if refused; a draft that the (new) token equals is accepted and the next row is checked, as below
        const double t0 = now_s();
        const uint64_t s0 = constraint->save();
        for (int j = 0; j <= K; ++j) {
            if (!constraint->allows(s[j])) s[j] = constrained_draw(j, sd);
            if (j == K || s[j] != d[j]) break;
            constraint->advance(d[j]);
        }
        constraint->restore(s0);
        cons_stats.ms += (now_s() - t0) * 1e3;
    }
    TokLogprob lpr[17];
    if (logprobs_k >= 0) m_.logprobs(1 + K, logprobs_k, lpr);  // every verify row; the accepted ones are kept below
    // online update of the chosen window size only (NEO_COST_ONLINE=1): entries measured at long context stay
    // stale for sizes that are no longer chosen and skew the choice later (bench.py edits after fresh: -18%); a
    // context-wide scaling of all sizes cancels in best_len, so the calibrated costs are used as they are
    static const bool online = getenv("NEO_COST_ONLINE") && atoi(getenv("NEO_COST_ONLINE"));
    if (online && !gate) cost_[1 + K] = 0.9 * cost_[1 + K] + 0.1 * tv;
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
    if (g_prof) {
        static long steps = 0;
        ++g_win[K + 1], g_acc[K + 1] += n;
        static const long every = std::max(1, atoi(getenv("NEO_GEN_PROF")) > 1 ? atoi(getenv("NEO_GEN_PROF")) : 1000);
        if (++steps % every == 0) gen_prof_dump();
    }
    if (K > 0) m_.commit(n);
    lap(3);
    if (opt_.mtp && m_.opt.load_mtp) m_.mtp_catchup(in.data(), n, pos);
    lap(4);
    if (loop_cfg.mode > 0) {
        loop_ = plan_.snap[i];
        for (int k = 0; k <= i; ++k) loop_nudged += any_pen && pen.tok[k] >= 0;
    }
    for (int k = 0; k < n; ++k) seq_.push_back(in[k]);
    for (int k = 0; k < i; ++k) out.push_back(d[k]);
    out.push_back(s[i]);
    last_ = s[i];
    if (adjust.on) {
        for (int k = 0; k < i; ++k) adj_write(d[k]);
        adj_write(s[i]);
    }
    if (constraint) {
        for (int k = 0; k < i; ++k) constraint->advance(d[k]);
        constraint->advance(s[i]);
    }
    lp_out.clear();
    if (logprobs_k >= 0) lp_out.assign(lpr, lpr + n);
    if (K > 0 && !from_lookup) recent_ = std::min(.97, std::max(.2, recent_ * .95 + .05 * (accepted > 0)));
    gain_ms_ = gain_ms_ * .98 + cost_[1 + K] + (from_lookup ? 0 : MTP_MS * K);
    gain_n_ = gain_n_ * .98 + n;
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
    active_at_ = now_s();
    if (trace() && !g_chains) fprintf(trace(), "T %d %d %d %d %.3f %.3f\n", pos, K, accepted, (int)from_lookup, plan_.draft_ms, (active_at_ - plan_.t0) * 1e3);
    return n;
}

}  // namespace neo

namespace neo {

// time verify windows of 1..16 rows (deferred, never committed; the state is reset after) to seed the cost model
void Generator::calibrate() {
    m_.set_rough(false);  // random tokens leave nearly every word possible: 6 ms instead of 0.3 (rough.cuh)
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
    m_.set_rough(true);
    reset();
    if (getenv("NEO_GEN_VERBOSE")) {
        fprintf(stderr, "neo: verify window cost (ms):");
        for (int T = 1; T <= 16; ++T) fprintf(stderr, " %d:%.1f", T, cost_[T]);
        fprintf(stderr, "\n");
    }
}

}  // namespace neo
