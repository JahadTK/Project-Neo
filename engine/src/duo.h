// Project Neo: one model on two cards ("duo", NEO_DUO). Each card runs its own Model in lockstep on its own thread and
// holds half of what is large: half of every expert's inner width, half of the GDN heads, one of the two K/V heads with its 8
// query heads. The rest (residual streams, hc mixers, router, indexer, output) both compute alike, bit for bit. A layer needs two
// exchanges: each block's output is the sum of the cards' halves. They go through page-locked system memory, which both cards
// map: one 2,048-value row takes 2 to 3 us that way, less than starting a kernel (writing it straight into the other card takes longer).
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "pages.h"

namespace neo {

// Conversation pages of two cards (pages.h). A page holds both cards' halves, the first card's first; the first card gets and gives back
// pages (DuoStore, rank 0), the second one makes the same calls in the same order and is told what they returned
struct PageTalk {
    static constexpr unsigned N = 1 << 16;
    std::vector<int> v = std::vector<int>(N);
    std::atomic<unsigned> in{0}, out{0};
    void say(int x);
    int hear();
    // a card whose call has ended with an error says so: the other one, which waits for its half, then stops at once and tells why
    std::atomic<bool> gave_up[2] = {};     // [rank]
    std::string why[2];
    void give_up(int rank, const char* w) {
        if (gave_up[rank].load()) return;
        why[rank] = w;
        gave_up[rank].store(true, std::memory_order_release);
    }
    void begin() { gave_up[0] = false, gave_up[1] = false; }  // before a call, while neither card runs one
};
class DuoStore : public SlabStore {
public:
    DuoStore(std::shared_ptr<SlabStore> s, std::shared_ptr<PageTalk> t, int rank, size_t half) : s_(std::move(s)), t_(std::move(t)), rank_(rank), half_(half) {}
    int get(Kind k, bool over) override;
    void ref(int id) override { if (!rank_) s_->ref(id); }
    void unref(int id) override { if (!rank_) gone_.push_back(id); }  // not before the other card is done with it (flush)
    int refs(int id) const override;
    uint8_t* ptr(int id) const override { return s_->ptr(id) + (rank_ ? half_ : 0); }
    size_t slab_bytes(Kind k) const override { return k == PAGE ? half_ : s_->slab_bytes(k); }
    size_t used() const override { return s_->used(); }
    size_t pinned() const override { return s_->pinned(); }
    size_t budget() const override { return s_->budget(); }
    void set_budget(size_t b) override { s_->set_budget(b); }
    double pin_seconds() const override { return s_->pin_seconds(); }
    void set_reclaim(std::function<bool(size_t)> f) override { s_->set_reclaim(std::move(f)); }
    bool reclaim(size_t target) override { return s_->reclaim(target); }
    void flush();  // both cards have finished the call

private:
    std::shared_ptr<SlabStore> s_;
    std::shared_ptr<PageTalk> t_;
    int rank_;
    size_t half_;
    std::vector<int> gone_;
};

struct DuoLink {
    // the first card's mapping of the n-gram table and of the token embedding. Each model maps the file, but only the first one's pages are read in ahead (NEO_NGRAM_WARM): the second card's thread took a
    // page fault a row, and every step began 0.1 ms later there, with the first card waiting
    const uint8_t *table = nullptr, *embd = nullptr;
    std::shared_ptr<PageTalk> talk = std::make_shared<PageTalk>();
    static constexpr int SMALL_T = 16;     // rows sent as tagged words; more are copied from card to card
    unsigned long long* mail[2] = {};      // [rank]: [2 sets][SMALL_T * 2048] words, value | round << 32
    unsigned long long* box[2] = {};       // [rank]: [2 sets][BOX] words, for the mixers
    static constexpr size_t BOX = 16 * (260 + 1024);
    // a set of them: the rows, then what the mixer exchanges, each at the start of a 64 KB page of the receiving card: rows that lie on two pages took four times as long
    // behind both sets: the lists of the best logits (sample.h), again two sets, a page each: 4 rows
    static constexpr size_t PAGE = 65536 / 8, IN_BOX = (SMALL_T * (size_t)2048 + PAGE - 1) / PAGE * PAGE, IN_SET = IN_BOX + (BOX + PAGE - 1) / PAGE * PAGE, IN_BEST = 2 * IN_SET, IN4 = IN_BEST + 2 * PAGE, IN_ALL = IN4 + 3 * PAGE;  // IN4: rows of 4-byte values (mailput.cuh), three buffers of 8 rows
    unsigned round4[2] = {};
    unsigned best_tag[2] = {};
    std::atomic<unsigned long long*> inbox[2] = {};  // [rank]: the same mailboxes in that card's memory, written by the other
    int direct[2] = {0, 0};                // [rank]: 1: they are used, -1: the cards cannot reach each other's memory
    std::atomic<int> at[2] = {}, good[2] = {};  // [rank]: how far its test of that is, and what it found
    unsigned* err = nullptr;               // [rank]: rounds that gave up waiting
    // many rows (duo_start): what the host threads tell each other about a round
    static constexpr int NOTES = 256;
    struct Note {
        std::atomic<unsigned> tag{0}, sent{0};
        float* p = nullptr;                // where this card wants the other's rows
        cudaEvent_t ready = nullptr;       // in this card's stream: p is free, and the rows it sends are computed
        cudaEvent_t done = nullptr;        // in its lane: its copy has arrived
        cudaEvent_t clear = nullptr;       // in this card's stream: p is free (duo_open), if that was known earlier than `ready`
        unsigned opened = 0;
        // through system memory (the cards cannot reach each other): what this card has put into `stage` for the other to fetch
        const float* stage = nullptr;
        size_t n = 0, at = 0, stride = 0;
        int rows = 0;
        std::atomic<unsigned> landed{0};
        cudaEvent_t part[4] = {};          // in this card's lane: that piece of the copy is in `stage`
        int parts = 0;                     // pieces of n / parts values, rounded up to 1,024 (rows = 1), or 1: all of it at once
        cudaEvent_t fetched = nullptr;     // in this card's `pull`: it has fetched the other's
    };
    static constexpr int STAGES = 8;       // more than the copies under way at once: a mixer's 4 pieces and the routing's 2
    float* stage[2][STAGES] = {};
    size_t stage_n[2][STAGES] = {};        // floats
    Note board[2][NOTES];
    cudaStream_t lane[2] = {};             // [rank]: the copies' own stream
    cudaStream_t pull[2] = {};             // [rank]: through system memory: the copies from there into this card
    unsigned sent[2] = {0, 0}, sums[2] = {0, 0};
    float* tmp[2] = {};                    // [rank]: on that card: [2 sets][max rows * 2048]
    float* sum_buffer(int rank);           // the set for the next sum
    int dev[2] = {0, 0};
    size_t max_rows = 0;
    size_t free = 0;                       // VRAM both cards plan with: that of the one with less
    static size_t bytes(int rows) { return (size_t)2 * rows * 2048 * 4 + ((size_t)2 << 20); }  // on each card: the sums' buffers and the mailboxes
    uint64_t hash[2] = {0, 0};             // tests (NEO_DUO_CHECK)
    unsigned round[2] = {0, 0};            // of each rank's calls (both make the same ones in the same order)
    ~DuoLink();
    void open(int max_rows);  // once, when the prompt step is known
    void check() const;       // throws if a card gave up waiting for the other
};

// a window's sum in two steps: this round's mailboxes; the last kernel of a block sends its rows itself (Scratch::mail) or duo_send
// does; the next mixer adds the other card's while its weights are on their way (hctail.cuh), or duo_receive does
struct DuoMail {
    unsigned long long* mine = nullptr;
    const unsigned long long* other = nullptr;
    unsigned tag = 0;
    unsigned* err = nullptr;
    // for a mixer halved between the cards (hctail2.cuh)
    unsigned long long* box = nullptr;
    const unsigned long long* obox = nullptr;
    int rank = 0;
    bool rows_direct = false, box_direct = false;  // in the receiving card's memory
    unsigned long long* old = nullptr;  // 4-byte values: the buffer the receiver has to clear
};
DuoMail duo_mail(DuoLink& L, int rank, int T, bool four = false);  // four: k_mix receives (mailput.cuh)
bool duo_rows_direct(DuoLink& L, int rank);  // short windows' rows go straight into the other card's memory
void duo_send(const DuoMail& m, const float* y, int T, cudaStream_t st);
void duo_receive(const DuoMail& m, float* y, int T, cudaStream_t st);

// y[T][2048] = rank 0's y + rank 1's y, on both cards (the same bits: the order is always rank 0 first)
void duo_sum(DuoLink& L, int rank, float* y, int T, cudaStream_t st);

// Copies beside the computation. duo_start: src's n values go to the other card's `into` + at (both cards call it, in the same
// order); duo_finish: st goes on when the other card's rows of that call are here. duo_give: both, for x's rows [a, a + n)
// rows, stride: that many pieces of n values, stride apart on both cards
unsigned duo_start(DuoLink& L, int rank, const float* src, size_t n, float* into, size_t at, cudaStream_t st, int rows = 1, size_t stride = 0);
void duo_finish(DuoLink& L, int rank, unsigned tag, cudaStream_t st);
// where the other card's rows of the next n duo_start calls go is free from here on: it need not wait until this card's own rows are ready
// (n at most 8; what an earlier call said of later ones no longer holds)
void duo_open(DuoLink& L, int rank, int n, cudaStream_t st);
void duo_add(float* y, const float* b, int rows, cudaStream_t st);  // y += b, rows of 2048
void duo_give(DuoLink& L, int rank, float* x, int width, int a, int n, cudaStream_t st);

// A prompt step on two cards (NEO_DUO_SPLIT): each has the residual and the mixers of its own half of the tokens. A block works on
// all rows: its input's other half comes from the other card, its output is the sum of both cards'. The rows travel in P pieces
// while the cards compute: a mixer starts with the first piece of the sum, a block with its own rows
struct DuoHalf {
    struct Rows {
        int a = 0, n = 0;
    };
    static constexpr int PMAX = 8;
    DuoLink* L = nullptr;
    int rank = 0, P = 1;
    cudaStream_t st = nullptr;
    Rows own, oth, po[PMAX], pt[PMAX];     // this card's tokens and the other's, and their pieces
    DuoHalf(DuoLink* l, int r, int T, int cut, int pieces, cudaStream_t s) : L(l), rank(r), P(pieces), st(s) {
        const Rows h[2] = {{0, cut}, {cut, T - cut}};
        own = h[r], oth = h[1 - r];
        for (int k = 0; k < 2; ++k) {
            const Rows& x = k ? oth : own;
            const int q = ((x.n + P - 1) / P + 127) / 128 * 128;
            for (int p = 0, c = 0; p < P; ++p) {
                const int n = p + 1 < P ? (q < x.n - c ? q : x.n - c) : x.n - c;
                (k ? pt : po)[p] = {x.a + c, n};
                c += n;
            }
        }
        base = P;
        if (P == 2) hb[0] = po[0], hb[1] = po[1], hb[2] = pt[0], hb[3] = pt[1];
    }
    void open(int n) { duo_open(*L, rank, n, st); }
    // the smallest of the pieces a block's output matrix gets (out): below 17 rows it runs in another kernel, which reads fp32 rows
    int least() const {
        int m = own.n;
        for (int p = 0; p < P; ++p)
            if (pt[p].n && pt[p].n < m) m = pt[p].n;
        return m;
    }
    // the mixed rows of piece p to the other card
    void give(float* x, int width, int p) {
        gt[p] = duo_start(*L, rank, x + (size_t)po[p].a * width, (size_t)po[p].n * width, x, (size_t)po[p].a * width, st);
        gives = p + 1;
    }
    void got() {
        for (int p = 0; p < gives; ++p) duo_finish(*L, rank, gt[p], st);
        gives = 0;
    }
    // a block's input: f(first row, rows) on this card's rows, then on the other's once they are here
    template <class F> void in(F&& f) {
        f(own.a, own.n);
        got();
        f(oth.a, oth.n);
    }
    // a block's output y: f on the other's rows, each piece sent when it is done, then on this card's
    template <class F> void out(float* y, F&& f) {
        send(y, f);
        f(own.a, own.n);
    }
    template <class F> void send(float* y, F&& f) {
        t = L->sum_buffer(rank);
        sP = P;
        for (int p = 0; p < P; ++p) {
            sp[p] = po[p];
            if (pt[p].n) f(pt[p].a, pt[p].n);
            sm[p] = duo_start(*L, rank, y + (size_t)pt[p].a * 2048, (size_t)pt[p].n * 2048, t, (size_t)(pt[p].a - oth.a) * 2048, st);
        }
        open(0);
    }
    // How the mixers and the sums cut the rows from here on. The two halves of a card's rows decide the order of the sums (like[p]: the
    // rows of the half a piece belongs to); a long step can go in smaller pieces, so that less is waited for:
    enum Cut {
        HALVES,    // a block's output, whose last rows are its own card's: the sums travel meanwhile
        QUARTERS,  // after the experts there is little left to compute while the sums travel: the mixer starts with a quarter
        LAST2,     // before the experts there is little to compute until the other card's rows are here: the last ones are few
    };
    int like[PMAX] = {};
    void cut(Cut c) {
        if (base != 2 || hb[0].n < 1024 || hb[1].n < 1024 || hb[2].n < 1024 || hb[3].n < 1024) return;
        P = 0;
        for (int k = 0; k < 2; ++k) {
            const bool two = c == QUARTERS || (c == LAST2 && k);
            const int n = hb[k].n, h = two ? (n / 2 + 127) / 128 * 128 : n, m = hb[2 + k].n, g = two ? (m / 2 + 127) / 128 * 128 : m;
            po[P] = {hb[k].a, h}, pt[P] = {hb[2 + k].a, g}, like[P++] = n;
            if (two) po[P] = {hb[k].a + h, n - h}, pt[P] = {hb[2 + k].a + g, m - g}, like[P++] = n;
        }
    }
    // rows of x (4-byte values) this card made, for the other
    template <class V> unsigned start(V* x, int width) {
        return duo_start(*L, rank, (const float*)x + (size_t)own.a * width, (size_t)own.n * width, (float*)x, (size_t)own.a * width, st);
    }
    void finish(unsigned tag) { duo_finish(*L, rank, tag, st); }
    const float* half(int p) {  // the other card's half of the sum for piece p of this card's rows
        for (int k = 0; k < sP; ++k)  // the pieces it came in
            if (sp[k].n && sp[k].a < po[p].a + po[p].n && po[p].a < sp[k].a + sp[k].n) duo_finish(*L, rank, sm[k], st), sp[k].n = 0;
        return t + (size_t)(po[p].a - own.a) * 2048;
    }
    void add(float* y, int p) {
        const float* b = half(p);
        duo_add(y + (size_t)po[p].a * 2048, b, po[p].n, st);
    }

private:
    unsigned gt[PMAX] = {}, sm[PMAX] = {};
    Rows hb[4], sp[PMAX];  // the halves: this card's two, the other's two; the pieces of the sum under way
    int base = 0, sP = 0;
    float* t = nullptr;
    int gives = 0;
};

// which part of a tensor a card holds: ranges of its rows (dim 1), or of the values within every row (dim 0)
struct DuoSlice {
    int dim = -1;  // -1: all of it
    std::vector<std::pair<int64_t, int64_t>> r;
};

class Model;
// the second card's model and the thread that runs it
class DuoPeer {
public:
    explicit DuoPeer(std::function<std::unique_ptr<Model>()> make);
    ~DuoPeer();
    void start(std::function<void(Model&)> f);
    void wait();  // rethrows what the call threw
    // several slots: between two layers of a prompt chunk both cards stop here (Model::between_layers), and the second one serves the
    // calls of other conversations until the first one lets the chunk go on
    void pause();   // on the second card's thread
    void resume();  // on the first one's
    std::shared_ptr<PageTalk> talk;
    Model* lead = nullptr;  // the first card's model, whose conversation the calls are for
    bool busy = false;

private:
    void loop(std::function<std::unique_ptr<Model>()> make);
    bool serve();
    std::unique_ptr<Model> m_;
    std::thread th_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::function<void(Model&)> job_;
    bool resume_ = false;
    std::atomic<int> state_{0};  // 0 idle, 1 a job waits or runs, 2 end
    std::exception_ptr ex_;
};

int duo_seq(const DuoPeer* p);  // the conversation the first card serves
void duo_use_seq(Model& m, int q);
// Both b(peer, [=](Model& m) { m.call(...); }): the same call on the second card while this scope runs the first one's; the
// end of the scope waits for it. Calls made by a call that is already mirrored are not mirrored again
class Both {
public:
    template <class F> Both(DuoPeer* p, F&& f) : p_(p && !p->busy ? p : nullptr), n_(std::uncaught_exceptions()) {
        if (!p_) return;
        p_->busy = true;
        if (p_->talk) p_->talk->begin();
        p_->start([f = std::forward<F>(f), q = duo_seq(p_)](Model& m) mutable {
            duo_use_seq(m, q);
            f(m);
        });
    }
    ~Both() noexcept(false) {
        if (!p_) return;
        p_->busy = false;
        if (std::uncaught_exceptions() > n_) {
            if (p_->talk) p_->talk->give_up(0, "the first card's part of the step failed");
            try { p_->wait(); } catch (...) {}
        } else p_->wait();
    }

private:
    DuoPeer* p_;
    int n_;
};

}  // namespace neo
