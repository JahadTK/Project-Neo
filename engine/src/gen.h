// Project Neo: generation with speculative drafting (MTP chain and n-gram lookup); a draft is
// accepted only when it matches the model's own choice.
#pragma once
#include "model.h"
#include "disk.h"
#include "sample.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <iterator>
#include <list>
#include <mutex>
#include <set>
#include <unordered_map>
#include <vector>

namespace neo {

struct TokenConstraint;  // constrain.h
class CardGate;          // gate.h

struct GenOptions {
    bool mtp = true;          // draft with the MTP block
    int mtp_max = 13;         // at most 14 verify columns, within the 16-column fallback and 32-row index ring
    float mtp_gate = 0.7f;    // continue the chain while the draft's top probability is at least this
    bool lookup = true;       // draft by matching the recent tokens against the sequence so far
    int lookup_max = 15;      // longest lookup draft
    int lookup_min = 10;      // shortest context match that counts while the MTP block drafts too (3 without it)
    bool mtp_odds = true;     // the window's length by each draft's chance and worth (draft_chain); false: mtp_gate
};

// Loop guard (Project Neo). mode 0: nothing runs (the plain engine, byte-identical); 1: detect only; 2: detect and
// nudge. Detector (rule P): at a generated position p, the last `span` tokens also end at an earlier position e
// (most recent of at most `cands` 3-gram candidates, p - e <= window / 2) and the text is exactly (p - e)-periodic
// for max(2 (p - e), min_rep) tokens back from p, i.e. three or more verbatim copies of one period. Nudge (DRY-style,
// only after a detection): while the text keeps following the period (m >= allowed periodic matches in a row), the
// token one period back, the one that would extend the loop, loses mult * base^(min(m, cap) - allowed) of logit.
// The nudge ends when no periodic run of `allowed` tokens has been seen for `decay` tokens. The state is a function
// of the token history at each position (verify rows included), so drafting does not change the guard.
struct LoopCfg {
    int mode = 0;
    int span = 32, min_rep = 256, window = 8192, cands = 32;
    float mult = 1.0f, base = 1.75f;
    int allowed = 4, cap = 24, decay = 512;
};

struct LoopState {
    bool active = false;
    int period = 0, m = 0, last_hit = -1, last_detect = -1, first_pos = -1, n_detect = 0, first_period = 0;
};

struct GenStats {
    long steps = 0, drafted = 0, accepted = 0, emitted = 0;
    long mtp_steps = 0, lookup_steps = 0, mtp_acc = 0, lookup_acc = 0;
};

class Generator {
public:
    // snapshots: how many state snapshots of the latest prompt ends to keep per conversation (67 MB each), 0 = none
    // same_card: another conversation slot of the same card: they share the list of parked conversations
    Generator(Model& m, const GenOptions& o, int snapshots = 0, Generator* same_card = nullptr);
    // several conversations on one card: this one's slot, and who hands the card out (null: this one has it to itself)
    CardGate* gate = nullptr;
    int slot = 0;
    // Parked conversations: a prompt that does not continue the running sequence parks it, and goes on from the parked conversation that
    // shares the longest start with it, if any. Needs K/V streaming. 0 = off
    // set_store_budget false: several cards share one store and the pool sets its one budget (neo_store_budget)
    void set_parking(size_t budget_bytes, bool set_store_budget = true);
    bool parking() const { return parking_; }
    struct ParkStats { long hits = 0, partial = 0, misses = 0, parked = 0, evicted = 0; double park_ms = 0, resume_ms = 0; };
    ParkStats park_stats;
    struct ConvInfo { int tokens; size_t bytes; double age_s; int snaps; };
    std::vector<ConvInfo> parked_info() const;
    // The card's conversations that serve no request and were last used older_s seconds ago or earlier (0: all) are dropped: the parked ones, and
    // the one this slot holds. dry: only counts them. Stored ones: DiskStore::forget, after this on every slot of every card
    // only: just these, by Listed::id
    void forget(double older_s, bool dry, long& n, size_t& bytes, const std::set<uint64_t>* only = nullptr);
    // The conversations forget() sees. id: of their tokens, so one that has gone on since has another; file: its copy on the drive, if any
    struct Listed { uint64_t id; int tokens; size_t bytes; double age_s; bool on_card; std::string file; };
    std::vector<Listed> listed();
    std::vector<int> tokens_of(uint64_t id);
    void drop_parked();  // forget all parked conversations, stored ones too
    // One conversation as the store holds it: its tokens, its pages and snapshots (numbers of the store), its last decided
    // token. Public because the C API hands it between cards (api.cpp); nothing else outside this class touches it.
    struct Snap {
        int pos = -1;   // tokens before it (seq_[0, pos))
        int slab = -1;  // of the model's store
        bool turn = false;  // the end of a prompt (the last n_turn_ are kept), else a point of the 32K grid or the system prompt's end
    };
    struct Conv {
        std::vector<int> seq, pages;
        int last = -1;
        std::vector<Snap> snaps;
        double used = 0;
        std::shared_ptr<DiskConv> file;  // its stored copy, whose first file_pages pages are still right
        int file_pages = 0;
    };
    // Several cards share one store: when it is over budget and this worker has nothing left to evict, the store asks the
    // pool to make room (pages.h). Returns false when nothing could be given back.
    bool reclaim(size_t target);
    // The parked conversation used longest ago goes out of RAM (to storage, or dropped): exactly one, whatever storage is
    // doing. False when none is parked. For the several-card order in api.cpp (the oldest of all cards first).
    bool evict_oldest(const char* why = "the reclaim hook");
    // several cards on one store (api.cpp sets it): evicts another card's parked conversation if it was used more than
    // age_s seconds ago, and says whether it did; called without this generator's locks
    std::function<bool(double age_s)> evict_older_elsewhere;
    // Handover between cards: the parked conversation that shares the longest start with `prompt`, moved out of this list
    // with its references (the engine's own matching rule, the same one prefill uses). A default Conv when none is parked.
    Conv export_conv(const std::vector<int>& prompt);
    void import_conv(Conv& c);
    // A request is being served here, from begin() to end(): the prompt is read, tokens are written, the next step may come any
    // moment. Its conversation then belongs to the request's thread: nothing else may park, move or drop it, whoever asks; others
    // take a copy of a part that no longer changes (share_best). Outside, the running conversation may be parked by any
    // thread that has the card. begin() waits for such a one to finish.
    void begin();
    void end();
    bool serving() const { return serving_; }
    // parks the running conversation if prompt goes on with it and no request is served here (a handover may follow)
    bool park_if(const std::vector<int>& prompt);
    // the card's other slots forget this one (it is about to go); with the card in hand
    void leave_card();
    // where is the conversation prompt goes on with? The tokens prompt shares with the running conversation (only for a slot that
    // serves nothing now: running) or with a parked one, if it has all of that one's last prompt (what follows may differ: clients
    // drop the reasoning, or send the answer again in other tokens); else 0. here: it is the running one
    Conv share_best(const std::vector<int>& prompt);
    int holds(const int* prompt, int n, bool running, bool* here) const;
    bool idle_continues(const int* prompt, int n) const;  // the same for the running one alone; false while a request is served
    // A card being taken out: the running conversation parked first, then the parked one used longest ago, out of the list
    // with its references (empty when none is left). For moving them all to another card.
    Conv export_next();  // takes it over; the caller must not use it afterwards
    // conversations that the memory budget pushes out go to files in dir, up to limit bytes (disk.h); fingerprint: everything their bits depend on
    void set_storage(const std::string& dir, size_t limit, const std::string& fingerprint);
    void set_storage(std::shared_ptr<DiskStore> d);  // one store for several cards (the pool makes it)
    void store_all();    // everything in RAM, the running conversation included, to storage (before the engine ends)
    // One store for several cards: the pool makes it and gives every worker the same one, so a conversation that spilled to
    // the drive can be picked up by any card. Empty: this worker makes its own (set_storage below).
    std::shared_ptr<DiskStore> disk;
    ~Generator();

    // Prompt: continues the current sequence if prompt extends it, else starts over. Samples the first token.
    // Returns the number of prompt tokens actually computed.
    // cancel (set from another thread) stops the read after the current chunk: returns -1. What was read is kept, so the same
    // prompt sent again continues there. -2: an image the prompt needs could not be had (set_image_source)
    int prefill(const std::vector<int>& prompt, const SampleParams& sp, uint64_t seed);
    // Image rows for the next prefill: fp32 [n][n_embd], host, one row per prompt token from index 0. Empty: the token
    // table is used, as always. See Model::set_embed_override.
    void set_embed_override(const float* rows, int n_rows);
    // M-RoPE positions for the next prefill: four blocks of n ints (t, h, w, sequential), one per prompt token from index 0.
    void set_pos_override(const int* pos4, int n);
    // Image rows on demand, for the next prefill only: the server's way (set_embed_override is the whole-prompt way of the
    // tools). An image token is an id >= n_vocab (it carries the image's content hash). Once the prefill knows how much of the
    // prompt it reuses (the running sequence, a parked or stored conversation), it calls prepare(from) with the first index
    // it will compute, if an image token lies at or after it; images before that point are never asked for. row(i, &run)
    // then gives image token i's row (n_embd floats) and how many consecutive rows follow it in the same buffer. prepare
    // returning false, or row returning null, fails the prefill (it returns -2) with what was read kept, as a cancel does.
    struct ImageSource {
        std::function<bool(int from)> prepare;
        std::function<const float*(int i, int* run)> row;
    };
    void set_image_source(ImageSource s) { img_src_ = std::move(s); }
    std::atomic<bool> cancel{false};
    std::atomic<long> read_pos{0}, read_total{0};  // progress of prefill, for other threads: prompt tokens in place, all of them
    // One verify step: appends the newly decided tokens (1 or more) to out.
    int step(std::vector<int>& out);
    // its parts, for the gate: the window (last token and drafts), the window's forward pass alone, and what follows it
    void step_plan();
    int step_columns() const { return (int)plan_.in.size(); }
    Seg step_seg() const;
    void step_run();
    int step_finish(std::vector<int>& out);
    int last() const { return last_; }     // the most recent decided token (not yet fed to the model)
    // loop guard: feed the decided token and make tok the next decided token (end_reasoning action)
    void force(int tok);
    LoopCfg loop_cfg;
    LoopState loop_;
    long loop_nudged = 0, loop_obs = 0;  // committed tokens sampled with a penalty; positions observed
    double loop_secs = 0;                // host time spent in the guard
    int gen0() const { return gen0_; }
    int pos() const { return (int)seq_.size(); }
    void reset();

    GenStats stats;
    GenOptions opt_;
    // The tokens a prompt ends with before the model replies (the start of an assistant turn). Prompts are read in chunks that also
    // end there, and the state is saved there: the next prompt of the conversation, which often replaces the reply (clients drop
    // the reasoning) or the message before it, continues from the last such point that it shares
    std::vector<int> turn_mark;
    // where the caller will stop: a step never commits past the first of these tokens, nor past `budget` more tokens (< 0: no
    // limit), so that the next request can continue from exactly the text that was returned
    std::vector<int> stop_toks;
    int budget = -1;
    bool draft = true;  // false: one token per step (the MTP block still follows, so drafting can resume)
    // penalties and logit_bias for the next requests (set_adjust; off: nothing of them runs). They count the answer's tokens, which begin
    // at out_from of the prompt (an answer may be generated in parts), the repetition penalty the prompt's too; control tokens only get a bias
    struct Adjust {
        bool on = false;
        float presence = 0, frequency = 0, repetition = 1;
        std::vector<std::pair<int, float>> bias;
        std::vector<char> control;  // by token
        int out_from = -1;          // -1: the prompt's end
    } adjust;
    // logprobs for the next requests: < 0 off (nothing runs), else the top-k count (0..LP_TOP). lp_out: one entry per token
    // the last prefill, step or force decided, in order (a step: the verify rows of the accepted drafts and the next token)
    int logprobs_k = -1;
    std::vector<TokLogprob> lp_out;
    // constrained output for the next requests (constrain.h), or null: nothing of it runs. Not owned. Drafts are cut at the
    // first token it refuses; a sampled token it refuses is drawn again with its mask (the same noise, so the draw is the
    // exact constrained sample); the decided tokens advance it.
    TokenConstraint* constraint = nullptr;
    struct ConstraintStats {
        long redrawn = 0, extra = 0, drafts_cut = 0;  // rows drawn again, again after a superset mask, drafts cut
        double ms = 0;                                 // host time in the constraint and its draws
    } cons_stats;  // since the last prefill
    int sys_end = 0;  // the system prompt's end in the next prompt (0: none): long ones get a snapshot there, for conversations that share it
    int reused = 0, restored = -1;  // the last prefill: tokens not read again; the snapshot's position if one was used

private:
    std::shared_ptr<DiskConv> file_;  // of the running sequence
    int file_pages_ = 0;
    std::vector<Snap> snaps_;  // of the running sequence, by position
    int n_turn_ = 0;
    const float* embd_override_ = nullptr;  // image rows for the next prefill (see set_embed_override)
    const int* pos_override_ = nullptr;     // its M-RoPE positions (see set_pos_override): pos_buf_, the engine's own copy
    std::vector<int> pos_buf_;
    int pos_override_n_ = 0;
    int embd_override_n_ = 0;
    ImageSource img_src_;
    std::vector<float> img_chunk_;  // one chunk's image rows, gathered from img_src_
    int continues(const int* prompt, int n) const;
    // the adjustments' entries for the text so far, in memory the card reads in place; adj_at_: a token's entry, -1 none
    AdjEntry* adj_ = nullptr;
    std::vector<int> adj_at_;
    AdjPar adj_par_;
    int adj_entry(int tok);  // its index, made if there is none; -1: not a token of the vocabulary
    void adj_begin(const std::vector<int>& prompt);
    void adj_write(int tok);  // the answer goes on with tok
    mutable std::mutex idle_mu_;  // serving_, and the running conversation while nothing is served: looking at it, parking it
    std::atomic<bool> serving_{false};
    bool park_idle();  // park(), unless a request is served here
    bool parking_ = false;
    bool set_store_budget_ = true;  // false: the pool owns the one budget of a shared store
    // the card's parked conversations: one list for all its slots
    struct Lot {
        std::list<Conv> list;
        std::mutex mu;
        std::vector<Generator*> slots;  // the card's conversations, read only by the thread that has the card
    };
    std::shared_ptr<Lot> lot_;
    std::list<Conv>& parked_;  // least recently used first (by Conv.used; put_parked keeps that order)
    std::atomic<const std::vector<int>*> reading_{nullptr};  // several slots: the prompt prefill is reading; read_pos tokens are in place
    void put_parked(Conv&& c);  // into parked_ by c.used (parked_mu_ held)
    double active_at_ = 0;  // when the running conversation last read a prompt or wrote a token (0: not yet)
    // Handover between cards reads and moves parked conversations from another thread while this one is mid-prefill on a
    // different conversation, and prefill mutates the list (park, resume, evict). Held only around list operations, never
    // around a request. Slabs are refcounted, so a Conv moved out under it stays valid.
    std::mutex& parked_mu_;
    void snapshot(int pos, bool turn);
    void thin(std::vector<Snap>& v, int end);
    void drop_snaps(std::vector<Snap>& v, int above);  // those with pos > above
    int slab_for(SlabStore::Kind k, bool must);        // evicts parked conversations for it
    void free_conv(Conv& c);
    void evict(Conv& c, const char* why);  // out of RAM: to storage, or gone; why: the path that chose it (logged)
    const std::vector<int>& held() const;
    Conv share_from(Generator& g, int pos);
    static bool next_of(const Conv& c, int k);  // a prompt that shares k tokens with c goes on with it: it has c's last prompt
    bool park();  // false: parking is off, or the sequence is too short to matter
    size_t conv_bytes(const Conv& c) const;
    Model& m_;
    SampleParams sp_;
    uint64_t seed_ = 0;
    DraftDraw draft_draw(int at) const;
    std::vector<int> seq_;  // tokens fed and committed, position = index
    int gen0_ = 0;          // first generated position of the current request
    void loop_observe(LoopState& s, const int* ext, int p);
    bool loop_pen(const LoopState& s, const int* ext, int p, int* tok, float* val) const;
    int last_ = -1;
    // lookup index: hash of 3 tokens ending at i -> most recent end positions
    std::unordered_map<uint64_t, std::vector<int>> idx3_;
    void index_upto(int n);
    int indexed_ = 0;
    int lookup_draft(int ctx_last, int maxlen, std::vector<int>& d);
    int best_len(int avail, double a) const;
    void draft_chain(std::vector<int>& d);
    double MTP_MS = 0.9;                    // one step of the MTP block
    double gain_ms_ = 160, gain_n_ = 20, recent_ = 0.75;     // decayed: time and tokens of the last steps; first drafts accepted
    struct Plan {
        std::vector<int> in;
        bool from_lookup = false, any_pen = false;
        LoopState snap[17];
        RowPen pen;
        double t0 = 0, draft_ms = 0;
    } plan_;
    void trace_prompt();  // NEO_DRAFT_TRACE (gen.cpp)
    void trace_chains();
public:
    std::function<void(int at, int window, int row, int word)> replay_says;  // tests: each place where the model's word is another
    std::vector<int> replay;  // tests: the answers' tokens, whatever the model says (neo_cli: NEO_REPLAY, NEO_REPLAYS)
    void calibrate();
    void costs_from(const Generator& g) { std::copy(std::begin(g.cost_), std::end(g.cost_), std::begin(cost_)); }
private:
    void learn(bool lookup, int K, int i);
    int constrained_draw(int row, uint64_t seed);  // row drawn again among the allowed tokens
    // measured verify cost per window size (ms; prior: a single row 25, each extra row +40%)
    double cost_[17] = {0, 25, 35, 45, 55, 65, 75, 85, 95, 105, 115, 125, 135, 145, 155, 165, 175};
    double acc_s_[2] = {6, 5}, acc_t_[2] = {10, 10};  // per-token acceptance counts: [mtp, lookup]
};

}  // namespace neo
