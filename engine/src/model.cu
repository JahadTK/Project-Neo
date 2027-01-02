// Project Neo: model loading and the forward pass (qwen4exp, as in llama.cpp src/models/qwen4exp.cpp, MIT).
#include "pkfmt.h"
#include "experts.h"
#include "model.h"
#include "duo.h"
#include "mailput.cuh"
#include "ops.h"
#include "matvec.h"
#include "mem.h"
#include "gemm.h"
#include "sample.h"
#include "qtypes.h"
#include "util.h"

#include "draft8.h"
#include <list>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <atomic>
#include <fstream>
#include <map>
#include <mutex>
#include <thread>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <vector>

namespace neo {
constexpr int ONE_DRAFT_CTX = 786432;  // one card: the longest context beside which the draft layer's matrices are made 8-bit ones

// What one conversation on the card owns (a slot). Impl derives from it: its members are the conversation being served now,
// and use_seq() swaps another one in, which moves pointers only. One slot: there is never another.
struct SeqState {
    // state
    float* conv_state = nullptr;  // [n_recr][3][8192]
    float* ssm_state = nullptr;   // [n_recr][32][128][128]
    float* ple_hist = nullptr;    // [9][8192]
    void* kcache = nullptr;       // [n_attn][max_ctx][n_kv] rows
    void* vcache = nullptr;
    uint8_t* pk = nullptr;        // the indexer's pooled keys (pkfmt.h)
    float* ring = nullptr;        // its open blocks
    // K/V streaming (kvs.h)
    struct Stream {
        bool on = false;
        int ring = 0, blocks = 0, stage = 0, n_attn = 0;  // stage: staging slots
        int slots = 0;             // per layer: cache slots with no index keys yet
        uint8_t* pool = nullptr;   // index keys from the start, cached blocks from the end (kvs.h)
        size_t pool_bytes = 0;
        std::vector<int> cur;      // per layer: cache slots still there
        size_t host_bytes = 0;         // pages of a full context
        std::vector<int> pages;        // the running sequence's slabs of the store
        uint8_t** d_pt = nullptr;      // their addresses, on the card
        uint8_t** h_pt = nullptr;      // pinned staging of the same
        int *slot_of = nullptr, *blk_of = nullptr, *used = nullptr;  // [n_attn][blocks / slots]
        int *mark = nullptr, *first = nullptr, *stage_of = nullptr, *list = nullptr, *empties = nullptr;
        long long* cnt = nullptr;  // device counters (kvs_fetch)
        int* res = nullptr;        // mapped: results of kvs_stage_plan
        std::vector<int> flushed;  // per layer: tokens already in system memory
        std::vector<int> lo;       // per layer: cells below this have been overwritten in the ring, also by rejected drafts
        std::vector<int> stamp;
        int mark_stamp = 0;
        long long staged = 0;
    } ks;
    std::vector<int> history;     // tokens of the sequence (for the PLE n-grams)
    int pos_n = 0, pos_delta = 0;  // M-RoPE: cells below pos_n have given positions, later ones index + pos_delta
    int pos_dirty = 0;             // cells [0, pos_dirty) of h_pos_all may hold positions other than their index
    // the four M-RoPE positions per *position* of the sequence, kept for the indexer: a pooled block is rotated to the
    // positions of its first member, which may lie before the current window (llama.cpp keeps them per cache cell)
    int *h_pos_all = nullptr, *d_pos_all = nullptr;
    std::list<std::vector<uint8_t>> draft8;  // the draft layer's matrices that were converted (draft8.h), until they are on the card
    int mtp_made = -1, mtp_made_tok = -1;  // the first draft of a chain has made the draft layer's K/V row of this position, from this token and the trunk's own residual: a catch-up need not repeat it
    float* mtp_pending = nullptr;  // trunk residual of the last committed position (MTP input of the next token)
    bool shared_step = false;  // its last call was a step shared with others (forward_segs)
    // the row of the logits that decides the token after position lg_pos, while no later call has written logits (lg_gen)
    long lg_gen = -1;
    int lg_pos = -1, lg_row = 0, win_pos0 = 0;
    bool penalized = false;  // the last sample() changed its rows (loop guard)
    int col0 = 0;  // the conversation's first column in the last call that served it (0 but in a step shared with others)
};

// What one call needs while it runs. With several slots there are two: the large one for prompt chunks, and a small one for
// steps of up to 16 tokens, which shares every buffer of the large one that is dead between two layers of a chunk. So a
// chunk can stop between layers, let other conversations write, and go on as if nothing had happened.
struct Workspace {
    // scratch (sized for max_T tokens)
    float *x0, *res, *xn, *li, *lo, *inject, *gate, *mixed, *blk_out;
    float *qkvz, *ba, *conv_out, *beta, *g, *gdn_o, *gdn_n;
    float *qf, *kk, *vv, *qatt, *att_o, *part;
    float *kraw, *qidx, *iscore;
    size_t iscore_cap = 0;  // floats
    int *cells, *ncell;
    int lmax = 0;
    float *rlog, *ew, *eh, *moe, *sh_g, *sh_u, *sh_h, *sh_o, *sg;
    int* eid;
    int *pairs, *ntiles, *xrow_tok;
    GTile* tiles;
    float *eg, *eu, *yp;
    float *ple_emb, *ple_key, *ple_val, *ple_scr;
    float* ple_early = nullptr;  // two cards, up to 8 tokens: the same three, made at a step's start (the others lie in memory that the layers before use)
    // M-RoPE: four positions per token (t, h, w, sequential), one block of max_T each; text-only they are equal
    int *h_pos = nullptr, *d_pos = nullptr;
    float* h_all = nullptr;  // final residual of all tokens (MTP)
    float *mtp_hin = nullptr, *eh_in = nullptr;  // MTP: input rows of the trunk residual
    uint16_t* h_rows = nullptr;  // pinned staging for embedding rows
    uint16_t* d_rows = nullptr;
    // the last upload from h_rows (and the position arrays) has finished once this event has: the next call can fill them
    // while earlier GPU work still runs (NEO_UP_EV)
    cudaEvent_t up_ev = nullptr;
    // the token rows now in d_rows (forward's, without image rows): the MTP catch-up of the same tokens uses them as they are
    std::vector<int> rows_tok;
    int rows_pos0 = -1;
    bool rows_ok = false;
    int max_T = 0;
};

struct Model::Impl : SeqState, Workspace {
    cudaStream_t st = nullptr;
    uint8_t* arena = nullptr;
    size_t arena_size = 0, arena_used = 0;
    std::vector<void*> allocs;

    // several conversations on the card: those not being served now, and the workspace not in use
    std::vector<SeqState> seqs;
    int cur = 0;
    Workspace other;
    bool two_ws = false, small = false;  // a small workspace exists; it is the one in use
    std::vector<Seg> segs;  // the conversations that share the step being run (empty: the one being served)
    bool ring_all = false;  // K/V streaming with a ring of the whole context: system memory only for conversations set aside
    // two cards: the recurrent state after each token of a short window; commit puts one in the place of ssm_state
    float* ssm_alt[GdnKeep::N] = {};
    int kept = 0;  // tokens of the last window whose states are there
    // two cards, a window: the sum under way (duo.h). mail_on: the block now running ends in one that the next mixer completes
    DuoMail mail;
    bool mail_on = false, mail_armed = false;
    void mail_arm(int T) {  // before the block's last kernel, which takes the mail if it makes all T rows
        if (mail_on) mail_armed = true, neo::scratch().mail_rows = T, neo::scratch().mail = mail.mine, neo::scratch().mail_tag = mail.tag;
    }
    DuoHalf* half = nullptr;  // two cards: the prompt step being run is split by token
    int res_cut = 0, res_T = 0;  // after such a step res has this card's rows only (before or from res_cut on), and the last row
    bool mtp_split = false;      // the MTP catch-up being run is split the same way: rows [mtp_a, mtp_a + mtp_n)
    int mtp_a = 0, mtp_n = 0;
    float* h_keep = nullptr;  // residual rows of a shared step: each conversation's MTP catch-up overwrites res
    SeqState& seq() { return *this; }
    Workspace& ws() { return *this; }
    GdnLazy lazy_of(int ri, int C, int nvh) const {
        const float* p = lz[lz_set];
        return {p + (size_t)ri * GRAPH_T * C, p + lz_c + ri * GRAPH_T * nvh, p + lz_c + lz_b + ri * GRAPH_T * nvh, lz_n};
    }
    int lz_c = 0, lz_b = 0;  // floats of pend_c and of pend_b in a set
    void lazy_set(int k) {
        lz_cur = k;
        pend_c = lz[k], pend_b = pend_c + lz_c, pend_g = pend_b + lz_b;
    }
    void use_ws(bool sm) {
        if (!two_ws || sm == small) return;
        std::swap(ws(), other);
        small = sm;
    }
    long lg_gen = 0;  // counts the calls that write logits (SeqState::lg_gen)

    size_t kv_row_bytes = 0;      // bytes of one (pos, kv head) row
    int kv_rows = 0;              // rows of a layer's K (or V) area: the context, or the ring when streaming
    size_t kst = 0;               // bytes between groups of 1,024 index keys (idx.cu)
    std::vector<int> recr_index;  // layer -> index among GDN layers
    Experts ex;                   // expert streaming (experts.h); off when all experts are on the card
    std::vector<size_t> ex_eb;    // bytes of one expert of each expert matrix
    size_t ex_all = 0;            // bytes of all of them in the arena
    std::string file;
    // image rows for the next forward call (see Model::set_embed_override): fp32 [n][n_embd], host
    const float* embd_override = nullptr;
    int embd_override_n = 0;
    float* d_embd_override = nullptr;  // device copy, allocated with the other buffers
    std::vector<float> h_ovr;          // host staging for it: image rows and table rows together

    float* logits;  // [LOGIT_T][n_vocab]
    float* h_logits = nullptr;  // pinned copy of logits
    float* ext_logits = nullptr;  // caller buffer for long all-logits calls
    float* h_last = nullptr;  // final residual of the last token
    bool use_graphs = true;
    static constexpr int GRAPH_T = 16, GRAPH_NCH = 64;
    cudaGraphExec_t graphs[GRAPH_T + 1][2][2][2][2] = {};  // [T][all_logits][sparse][deferred][host copy]
    bool copy_logits = true;
    // two linked cards: rows whose other half still lies on the second card (head: the first has the best of it), and calls that want them whole
    int half_n = 0;
    Rough rough;                 // the output matrix in 4 bits (rough.cuh)
    uint8_t* rough_mem = nullptr;
    bool draft2_one = false;  // one card: drafts from the copies in 2 bits, where memory is left
    unsigned long long* d2_words = nullptr;
    unsigned rough_tag = 0;  // one card: its launches' numbers
    int rough_V = 0, rough_n = 0;  // words, where it is used; rows of the last step whose best word it finds, the logits not being there
    bool want_rough = false, lp_used = false, rough_ok = true;
    static constexpr int NONE = -77;
    DraftDraw dd;        // how the draft being made is drawn
    const int* d_dmap = nullptr;  // one card: the draft set's words, on it
    bool drawn = false;  // the last head was a draft's whose best word is on its way to h_tok (draft_out)
    bool lg_whole = false, want_whole[2] = {};  // this forward copies them to the host; the last draw of a window, of a draft needed them
    float *best = nullptr, *best_in = nullptr;
    unsigned long long* best_words = nullptr;  // the second card's lists as words in the first one's memory, or null: in best_in
    unsigned best_tag = 0;
    static constexpr int UP_SETS = 4, UP_WORDS = 8192;
    uint32_t* h_up = nullptr;  // pinned: mtp_fast's rows and positions
    int up_set = 0, up_used = 0;  // used since the last sample()
    bool tok_host = false;  // the last sample()'s tokens are in h_tok only
    int mix_q8 = -1;  // every mixer's matrices are Q8L
    int cu_n = 0, cu_pos = 0, cu_toks[16] = {};  // a catch-up put off for the next draft: its tokens, their residual rows in mtp_hin (Model::mtp_fast)
    bool qkv_in = false;  // attn_layer: queries, keys and values are there already
    int last_V = 0, draft_V = 0;  // vocabulary of the last head call; of the MTP draft head (0: all)
    // draft set (NEO_DRAFT_SET): the chosen output rows gathered into dset_w; dset_map[i] = token id of row i
    DW dset_w;
    std::vector<int> dset_map;
    std::vector<int> dset_rest;  // the other words, numbers dset_near .. of a draft (draft2.cuh's tail)
    int tail_n = 0, tail_a = 0;  // this card's: how many, from which on
    int dset_near = 0;           // draft2: the draft set's first words, in the finer copy; all others are in the tail
    bool by_tail = false;        // the last draft's number counts that way
    bool last_draft = false;  // the last head call used dset_w (sampled indices need dset_map)
    // n-gram table warming (NEO_NGRAM_WARM): a low-priority thread pages the mapped table into the page cache
    std::thread warm;
    std::atomic<bool> warm_stop{false};
    // NEO_NGRAM=ssd: the n-gram table is not read into memory; its rows come from the disk, and the token embedding is an
    // anonymous copy that memory pressure cannot evict
    bool ngram_ssd = false;
    std::shared_ptr<const std::vector<uint8_t>> embd_copy;  // the token embedding in memory while the n-gram table stays on the drive: one for all cards
    const uint8_t* table = nullptr;  // the n-gram table's rows (two cards: the first one's mapping, DuoLink)
    const uint8_t* embd = nullptr;
    int* d_tok = nullptr;
    float* d_p = nullptr;
    int* h_tok = nullptr;
    float* h_p = nullptr;
    cudaGraphExec_t mtp_graphs[2][2] = {};  // [logits][sparse], T = 1
    // deferred commit (draft verification): per GDN layer the conv inputs, conv outputs, beta and g of each token,
    // and the PLE conv inputs; commit(n) replays the first n tokens into the recurrent state
    float *pend_x = nullptr, *pend_c = nullptr, *pend_b = nullptr, *pend_g = nullptr, *pend_ple = nullptr;
    // one conversation on one card, where memory is left (NEO_GDN_LAZY): two sets of pend_c, pend_b and pend_g. A commit leaves its tokens
    // in one of them (lz_n of set lz_set), and the next window, which loads the recurrent state anyway, applies them first
    float* lz[2] = {};
    int lz_cur = 0, lz_set = 0, lz_n = 0;
    float* pend0[3] = {};  // where they are without it
    int pend_T = 0;
    float* mtp_hout = nullptr;  // MTP: output residual rows
    // NEO_PROF=1: time the parts of each forward call with events (graphs off)
    bool prof = false;
    std::vector<cudaEvent_t> ev;
    std::vector<const char*> evn;
    size_t evi = 0;
    std::map<std::string, double> pacc;
    std::vector<std::string> porder;
    int pcount = 0;
    int prof_T = 1;
    void mark(const char* n) {
        if (evi >= ev.size()) {
            cudaEvent_t e;
            CK(cudaEventCreate(&e));
            ev.push_back(e);
            evn.push_back(n);
        }
        evn[evi] = n;
        CK(cudaEventRecord(ev[evi++], st));
    }
    static constexpr int LOGIT_T = 32;

    bool dry = false;      // count only
    size_t dry_bytes = 0;
    std::vector<std::pair<void*, size_t>> blocks;
    void* dalloc(size_t n, const char* what = "scratch") {
        if (dry) {
            dry_bytes += gpu_round(n);
            return nullptr;
        }
        void* p = gpu_alloc(n, what);
        CK(cudaMemset(p, 0, n));
        allocs.push_back(p);
        blocks.push_back({p, n});
        return p;
    }
    uint8_t *dset_mem = nullptr, *dset2 = nullptr, *dtail = nullptr;  // dset2: this card's half of its rows in 2 bits (draft2.cuh); dtail: of the words that are not in it
    size_t dset_row = 0;
    float* fbuf(size_t n) { return (float*)dalloc(n * sizeof(float)); }
};

#define MARK(n) do { if (im->prof) im->mark(n); } while (0)
// finer parts, in timing builds only (NEO_PROF_FINE=1)
#ifdef NEO_TIMING
static const bool g_prof_fine = getenv("NEO_PROF_FINE") != nullptr;
#define MARKF(n) do { if (g_prof_fine && im->prof) im->mark(n); } while (0)
#else
#define MARKF(n) do { } while (0)
#endif
namespace {

DW to_dw(const GTensor& t, const uint8_t* dev) {
    DW w;
    w.type = t.type;
    w.K = t.ne[0];
    w.M = t.ne[1];
    w.E = t.ne[2];
    w.d = dev;
    w.row_bytes = row_bytes(t.type, t.ne[0]);
    return w;
}

size_t output_rows_bytes(GGUF& G) {
    const GTensor& t = G.need("output.weight");
    return row_bytes(t.type, t.ne[0]);
}

// draft set: the first draft_V token ids of the file NEO_DRAFT_SET (one per line); no file: the first draft_V token ids
template <class I>
void load_draft_set(I& im, size_t row, int n_vocab) {
    im.draft_V = env_int("NEO_DRAFT_VOCAB", 32768);
    im.dset_row = row;
    const char* ds = getenv("NEO_DRAFT_SET");
    if (!ds || !*ds) return;
    std::ifstream f(ds);
    int t;
    while ((int)im.dset_map.size() < im.draft_V && f >> t)
        if (t >= 0 && t < n_vocab) im.dset_map.push_back(t);
    if (im.dset_map.empty()) throw std::runtime_error(fmt("draft set %s: no token ids", ds));
    im.draft_V = (int)im.dset_map.size();
}

}  // namespace

namespace {
size_t page_bytes(int n_attn, int blk);  // of a conversation page, see pages.h

// A tensor that is loaded otherwise than the file has it: a part of it (two cards, duo.h), or Q8_0 widened to fp32
struct Made {
    GTensor src;       // as in the file
    DuoSlice s;
    size_t rb = 0;     // bytes from one row to the next on the card
    bool f32 = false;
    std::vector<uint8_t> bytes(const GTensor& t) const {  // t: as loaded
        const size_t rs = row_bytes(src.type, src.ne[0]);
        std::vector<std::pair<int64_t, int64_t>> all{{0, src.ne[1]}}, cols{{0, src.ne[0]}};
        const auto& rows = s.dim == 1 ? s.r : all;
        const auto& cs = s.dim == 0 ? s.r : cols;
        const QInfo q = qinfo(src.type);
        const bool wide = src.type == T_IQ1_S;  // cut and written as IQ1_M, the same values (qtypes.h)
        const size_t qb = wide ? 56 : q.bytes;
        size_t w = 0;
        for (auto& c : cs) {
            if (c.first % q.block || c.second % q.block) throw std::runtime_error("two cards: " + src.name + " cannot be cut there");
            w += c.second / q.block * qb;
        }
        const size_t step = rb ? rb : w;
        std::vector<uint8_t> o((size_t)t.ne[1] * t.ne[2] * step);
        uint8_t* d = o.data();
        for (int64_t e = 0; e < src.ne[2]; ++e)
            for (auto& r : rows)
                for (int64_t i = r.first; i < r.first + r.second; ++i, d += step) {
                    const uint8_t* p = src.data + ((size_t)e * src.ne[1] + i) * rs;
                    uint8_t* x = d;
                    for (auto& c : cs) {
                        const size_t n = c.second / q.block;
                        if (wide) iq1s_to_m(p + c.first / q.block * q.bytes, x, n);
                        else memcpy(x, p + c.first / q.block * q.bytes, n * q.bytes);
                        x += n * qb;
                    }
                }
        if (d != o.data() + o.size()) throw std::runtime_error("two cards: " + src.name + ": wrong size");
        if (!f32) return o;
        if (src.type != T_Q8_0) throw std::runtime_error(src.name + ": only Q8_0 is widened");
        std::vector<uint8_t> f(o.size() / 34 * 32 * 4);
        float* y = (float*)f.data();
        for (size_t b = 0; b < o.size() / 34; ++b) {
            uint16_t h;
            memcpy(&h, o.data() + b * 34, 2);
            const float sc = fp16_f32(h);
            for (int i = 0; i < 32; ++i) y[b * 32 + i] = sc * (float)(int8_t)o[b * 34 + 2 + i];
        }
        return f;
    }
    static float fp16_f32(uint16_t h) {
        const int e = h >> 10 & 31, m = h & 1023;
        const float v = e == 0 ? ldexpf((float)m, -24) : e == 31 ? (m ? NAN : INFINITY) : ldexpf((float)(m + 1024), e - 25);
        return h >> 15 ? -v : v;
    }
};

// Two cards: what card `rank` holds. Halved: the inner width of the experts and the shared expert; the GDN's 16 key heads
// with the two value heads of each; the attention's two K/V heads with the 8 query heads of each. hp becomes one card's share.
void cut_model(GGUF& G, HParams& hp, int rank, std::map<std::string, Made>& made) {
    const int64_t r = rank, FF = hp.n_ff / 2, FS = hp.n_ff_sh / 2, SD = hp.ssm_state, KH = hp.ssm_kh / 2, HD = hp.head_dim, NH = hp.n_head / 2;
    if (hp.n_kv != 2 || hp.ssm_vh != 2 * hp.ssm_kh || hp.ssm_kh % 2 || FF % 256 || FS % 256) throw std::runtime_error("two cards: unexpected shape");
    const int64_t k0 = r * KH, KA = hp.ssm_kh, VA = hp.ssm_vh;  // value head h reads key head h % KA
    const DuoSlice heads{0, {{k0, KH}, {KA + k0, KH}}};
    const DuoSlice conv{1, {{k0 * SD, KH * SD}, {(KA + k0) * SD, KH * SD}, {(2 * KA + k0) * SD, KH * SD}, {(3 * KA + k0) * SD, KH * SD}}};
    DuoSlice qkvz = conv;
    qkvz.r.push_back({(2 * KA + VA + k0) * SD, KH * SD});
    qkvz.r.push_back({(2 * KA + VA + KA + k0) * SD, KH * SD});
    const std::map<std::string, DuoSlice> what = {
        {"ffn_gate_exps.weight", {1, {{r * FF, FF}}}},
        {"ffn_up_exps.weight", {1, {{r * FF, FF}}}},
        {"ffn_down_exps.weight", {0, {{r * FF, FF}}}},
        {"ffn_gate_shexp.weight", {1, {{r * FS, FS}}}},
        {"ffn_up_shexp.weight", {1, {{r * FS, FS}}}},
        {"ffn_down_shexp.weight", {0, {{r * FS, FS}}}},
        {"attn_qkv_gate.weight", qkvz},
        {"ssm_conv1d.weight", conv},
        {"ssm_beta_alpha.weight", {1, {{k0, KH}, {KA + k0, KH}, {VA + k0, KH}, {VA + KA + k0, KH}}}},
        {"ssm_dt.bias", heads},
        {"ssm_a", heads},
        {"ssm_out.weight", {0, {{k0 * SD, KH * SD}, {(KA + k0) * SD, KH * SD}}}},
        {"attn_q.weight", {1, {{r * NH * 2 * HD, NH * 2 * HD}}}},
        {"attn_k.weight", {1, {{r * HD, HD}}}},
        {"attn_v.weight", {1, {{r * HD, HD}}}},
        {"attn_output.weight", {0, {{r * NH * HD, NH * HD}}}},
    };
    for (auto& kv : G.tensors) {
        GTensor& t = kv.second;
        const size_t d = kv.first.find('.', 4);
        if (kv.first.rfind("blk.", 0) || d == std::string::npos) continue;
        const auto it = what.find(kv.first.substr(d + 1));
        if (it == what.end()) continue;
        Made& m = made[kv.first];
        m.src = t, m.s = it->second;
        if (t.type == T_IQ1_S) t.type = T_IQ1_M;
        int64_t n = 0;
        for (auto& p : m.s.r) n += p.second;
        t.ne[m.s.dim] = n;
        size_t rb = row_bytes(t.type, t.ne[0]);
        if (t.type != T_F32) m.rb = rb = t.ne[0] == 256 ? (rb + 15) / 16 * 16 : (rb + 3) / 4 * 4;  // the expert kernels read 4-byte words (16-byte: kq.cuh)
        t.nbytes = (size_t)t.ne[1] * t.ne[2] * rb;
    }
    hp.n_ff = (int)FF, hp.n_ff_sh = (int)FS, hp.ssm_kh = (int)KH, hp.ssm_vh /= 2, hp.n_head = (int)NH, hp.n_kv = 1;
}
}  // namespace

Model::Model(const std::string& path, const ModelOptions& o) : opt(o), im(new Impl) {
    const char* ng = getenv("NEO_NGRAM");
    if (ng && *ng && strcmp(ng, "ssd") && strcmp(ng, "ram")) throw std::runtime_error(fmt("NEO_NGRAM=%s: must be ram or ssd", ng));
    im->ngram_ssd = ng && !strcmp(ng, "ssd");
    // all kernels are loaded with the context, not at their first use (that would allocate VRAM during a request)
    setenv("CUDA_MODULE_LOADING", "EAGER", 0);
    int ndev = 0;
    const cudaError_t ce = cudaGetDeviceCount(&ndev);
    if (ce != cudaSuccess || ndev <= opt.device)
        throw std::runtime_error(fmt("no CUDA device %d (%s)", opt.device, ce != cudaSuccess ? cudaGetErrorString(ce) : "not found"));
    cudaDeviceProp dp;
    CK(cudaGetDeviceProperties(&dp, opt.device));
    if (dp.major != 6)
        throw std::runtime_error(fmt("%s is not a Tesla P100: the engine is built for that card only (sm_60)", dp.name));
    const cudaError_t se = cudaSetDevice(opt.device);
    cudaError_t xe = cudaSuccess;
    if (se != cudaSuccess || (xe = cudaStreamCreateWithFlags(&im->st, cudaStreamNonBlocking)) != cudaSuccess)
        throw std::runtime_error(fmt("cannot start CUDA on %s: %s (is another program filling the card?)", dp.name,
                                     cudaGetErrorString(se != cudaSuccess ? se : xe)));
    CK(cudaEventCreateWithFlags(&im->up_ev, cudaEventDisableTiming));
    CK(cudaEventRecord(im->up_ev, im->st));
    // this model's scratch, and this thread on this card, before anything allocates (scratch.h)
    set_current_scratch(&scratch);
    double t0 = now_s();
    gguf.reset(new GGUF(path));
    GGUF& G = *gguf;
    if (G.kv("general.architecture")->str != "qwen4exp") throw std::runtime_error("not a qwen4exp model");
    const std::string a = "qwen4exp.";
    hp.n_embd = (int)G.get_int(a + "embedding_length");
    hp.n_layer = (int)G.get_int(a + "block_count") - (int)G.get_int(a + "nextn_predict_layers", 0);
    hp.n_head = (int)G.get_int(a + "attention.head_count");
    hp.n_kv = (int)G.get_int(a + "attention.head_count_kv");
    hp.head_dim = (int)G.get_int(a + "attention.key_length");
    hp.n_rot = (int)G.get_int(a + "rope.dimension_count");
    hp.rope_base = (float)G.get_float(a + "rope.freq_base");
    if (G.has(a + "rope.dimension_sections")) {
        const auto rs = G.kv(a + "rope.dimension_sections")->as_ints();
        for (size_t i = 0; i < 4 && i < rs.size(); ++i) hp.rope_sections[i] = (int)rs[i];
    }
    hp.eps = (float)G.get_float(a + "attention.layer_norm_rms_epsilon");
    hp.n_expert = (int)G.get_int(a + "expert_count");
    hp.n_used = (int)G.get_int(a + "expert_used_count");
    hp.n_ff = (int)G.get_int(a + "expert_feed_forward_length");
    hp.n_ff_sh = (int)G.get_int(a + "expert_shared_feed_forward_length");
    hp.ssm_conv = (int)G.get_int(a + "ssm.conv_kernel");
    hp.ssm_state = (int)G.get_int(a + "ssm.state_size");
    hp.ssm_kh = (int)G.get_int(a + "ssm.group_count");
    hp.ssm_vh = (int)G.get_int(a + "ssm.time_step_rank");
    hp.hc = (int)G.get_int(a + "hyper_connection.count");
    hp.hc_lr = (int)G.get_int(a + "hyper_connection.low_rank");
    hp.idx_heads = (int)G.get_int(a + "attention.indexer.head_count");
    hp.idx_dim = (int)G.get_int(a + "attention.indexer.key_length");
    hp.idx_topk = (int)G.get_int(a + "attention.indexer.top_k");
    hp.ple_layer = (int)G.kv(a + "ple.layers")->as_ints()[0];
    hp.ple_ngram = (int)G.get_int(a + "ple.ngram_size");
    hp.ple_heads_per = (int)G.get_int(a + "ple.heads_per_ngram");
    hp.ple_heads = (hp.ple_ngram - 1) * hp.ple_heads_per;
    hp.ple_kernel = (int)G.get_int(a + "ple.conv_kernel");
    hp.ple_eos = (int)G.get_int(a + "ple.eos_token_id");
    hp.ple_image = (int)G.get_int(a + "ple.image_token_id", 0);
    if (hp.ple_image == 0) hp.ple_image = hp.ple_eos;  // as llama.cpp does without the key
    hp.ple_dim = (int)G.get_int(a + "embedding_length_per_layer_input");
    {
        auto m = G.kv(a + "ple.layer_multipliers")->as_ints();
        auto off = G.kv(a + "ple.head_offsets")->as_ints();
        auto voc = G.kv(a + "ple.head_vocab_sizes")->as_ints();
        for (int i = 0; i < hp.ple_ngram; ++i) hp.ple_mult[i] = (uint64_t)m[i];
        for (int i = 0; i < hp.ple_heads; ++i) {
            hp.ple_off[i] = (uint32_t)off[i];
            hp.ple_vocab[i] = (uint32_t)voc[i];
        }
    }
    {
        auto cr = G.kv(a + "attention.compress_ratios")->as_ints();
        for (auto r : cr) if (r) hp.kpool = (int)r;
        auto rl = G.kv(a + "attention.recurrent_layers")->as_ints();
        hp.recurrent.resize(rl.size());
        for (size_t i = 0; i < rl.size(); ++i) hp.recurrent[i] = rl[i] != 0;
    }
    if (hp.hc != 4 || hp.head_dim != 256 || hp.ssm_state != 128 || hp.n_embd != 2048)
        throw std::runtime_error("unexpected qwen4exp shape");

    tok_embd = &G.need("token_embd.weight");
    ple_table = &G.need("per_layer_token_embd.weight");
    // the n-gram table: BF16, or Q8_0 (about half the size, lossy). Its rows go to the card as they are in the file
    if ((tok_embd->type != T_BF16 && tok_embd->type != T_IQ4_NL) || (ple_table->type != T_BF16 && ple_table->type != T_Q8_0 && ple_table->type != T_IQ4_NL) ||
        ple_table->ne[0] != hp.ple_dim || hp.ple_dim % 32)
        throw std::runtime_error(fmt("the token embedding must be BF16 or IQ4_NL and the n-gram table BF16, Q8_0 or IQ4_NL (here %s and %s)",
                                     qinfo(tok_embd->type).name, qinfo(ple_table->type).name));
    ple_rb = row_bytes(ple_table->type, hp.ple_dim);
    tok_rb = row_bytes(tok_embd->type, hp.n_embd);
    std::map<std::string, Made> made;  // tensors that do not go to the card as they are in the file
    if (const char* d = getenv("NEO_DUO"); d && *d && opt.rank == 0 && opt.duo < 0) opt.duo = atoi(d);
    const bool two = opt.duo >= 0 || opt.rank > 0;
    if (two) {
        if (opt.duo == opt.device) throw std::runtime_error("two cards as one: the second card is the first one");
        if (!opt.link) opt.link = std::make_shared<DuoLink>();
    }
    if (two || (opt.slots <= 1 && opt.max_ctx <= ONE_DRAFT_CTX && env_int("NEO_ONE_DRAFT", 1))) {  // (one card: 22 MB that the longest contexts do not leave)
        if (opt.load_mtp && env_int("NEO_DRAFT8", 1)) {  // the draft layer's small matrices in 8 bits (draft8.h)
            const std::string pre = fmt("blk.%d.", hp.n_layer);
            for (auto& kv : G.tensors) {
                GTensor& t = kv.second;
                if (kv.first.rfind(pre, 0) || kv.first.find("_exps.") != std::string::npos || !Draft8::takes(t.type) || t.ne[0] % 256 || t.ne[2] != 1) continue;
                if (!two && kv.first.find("attn_output.") != std::string::npos) continue;  // one card: the usual attention, whose output matrix is faster as it is
                im->draft8.emplace_back();
                Draft8::convert(t, im->draft8.back());
            }
        }
    }
    if (two) cut_model(G, hp, opt.rank, made);
    // the GDN gates' weights: the fused kernels read BF16 or fp32, and d q of Q8_0 is exact in fp32. Only for what no earlier version
    // ran: every other file loads and computes as it always did
    for (auto& kv : G.tensors) {
        if (!two && tok_embd->type != T_IQ4_NL) break;
        GTensor& t = kv.second;
        if (t.type != T_Q8_0 || kv.first.find(".ssm_beta_alpha.") == std::string::npos) continue;
        Made& m = made[kv.first];
        if (!m.src.data) m.src = t;
        m.f32 = true;
        t.type = T_F32;
        t.nbytes = t.nelem() * 4;
    }
    for (auto& kv : G.tensors) {  // IQ1_S is loaded as IQ1_M: the same values (qtypes.h)
        GTensor& t = kv.second;
        if (t.type != T_IQ1_S) continue;
        t.iq1s = t.data;
        t.type = T_IQ1_M;
        t.nbytes = t.nbytes / 50 * 56;
    }
    hp.n_vocab = (int)tok_embd->ne[1];

    // which tensors go to the GPU
    const int n_all = hp.n_layer + (opt.load_mtp ? 1 : 0);
    std::vector<const GTensor*> up;
    for (auto& kv : G.tensors) {
        const std::string& n = kv.first;
        if (n == "token_embd.weight" || n == "per_layer_token_embd.weight") continue;
        if (n.rfind("blk.", 0) == 0) {
            int il = atoi(n.c_str() + 4);
            if (il >= n_all) continue;
        }
        up.push_back(&kv.second);
    }
    size_t total = 0;
    for (auto* t : up) total += (t->type == T_BF16 && t->ne[1] == 1 ? t->nbytes * 2 : t->nbytes) + 256;
    // ple_conv1d (BF16 [4, 8192]) is stored as f32
    total += 4 * 8192 * 4;
    total += 256;  // slack: 16-byte matvec loads may read up to 12 bytes past the last row
    im->file = path;
    auto is_exps = [](const std::string& n) { return n.find("_exps.weight") != std::string::npos; };
    for (auto* t : up)
        if (is_exps(t->name)) im->ex_eb.push_back(t->nbytes / t->ne[2]), im->ex_all += t->nbytes + 256;
    im->arena_size = total;
    {
        int na = 0, nr = 0;
        for (int il = 0; il < n_all; ++il) (il < (int)hp.recurrent.size() && hp.recurrent[il] ? nr : na)++;
        load_draft_set(*im, output_rows_bytes(G), hp.n_vocab);
        if (env_int("NEO_ROUTE", 4) && (two ? env_int("NEO_MIX_ROUTE", 8) : opt.slots <= 1 && env_int("NEO_ONE_ROUTE", 4) && env_int("NEO_ONE_MIX", 8))) {  // the routers once more in 16 bits (ops.cu, router_bf16), where the mixer takes them (mix.cuh)
            for (int il = 0; il < n_all; ++il) {
                const std::string b = fmt("blk.%d.", il);
                const GTensor *r = G.tensor(b + "ffn_gate_inp.weight"), *d = G.tensor(b + "hc_ffn_down_inject.weight"), *g = G.tensor(b + "ffn_gate_shexp.weight");
                scratch.router16_n += r && d && g && r->type == T_F32 && d->type == T_Q8_0 && g->type == T_Q8_0;
            }
        }
        if (const GTensor& o = G.need("output.weight"); (two || env_int("NEO_ONE_ROUGH", 1)) && opt.slots <= 1 && env_int("NEO_ROUGH", 1) && o.ne[0] == 2048 && (o.type == T_Q6_K || o.type == T_IQ4_XS)) im->rough_V = hp.n_vocab;
        reserve(total, na, nr);
        if (two) opt.link->open(opt.max_batch);
    }
    std::map<std::string, const uint8_t*> dev;
    {
        const size_t CH = 64 << 20;
        uint8_t* pin[2];
        CK(cudaMallocHost(&pin[0], CH));
        CK(cudaMallocHost(&pin[1], CH));
        cudaEvent_t ev[2];
        CK(cudaEventCreate(&ev[0]));
        CK(cudaEventCreate(&ev[1]));
        CK(cudaEventRecord(ev[0], im->st));
        CK(cudaEventRecord(ev[1], im->st));
        int slot = 0;
        auto put = [&](const uint8_t* src, size_t n, uint8_t* dst) {
            for (size_t o = 0; o < n; o += CH) {
                size_t m = std::min(CH, n - o);
                CK(cudaEventSynchronize(ev[slot]));
                memcpy(pin[slot], src + o, m);
                CK(cudaMemcpyAsync(dst + o, pin[slot], m, cudaMemcpyHostToDevice, im->st));
                CK(cudaEventRecord(ev[slot], im->st));
                slot ^= 1;
            }
        };
        for (auto* t : up) {
            if (im->ex.on && is_exps(t->name)) continue;  // below
            uint8_t* dst = im->arena + im->arena_used;
            if (t->name.find("ple_conv1d") != std::string::npos) {
                // BF16 -> f32
                std::vector<float> f(t->nelem());
                const uint16_t* s = (const uint16_t*)t->data;
                if (t->type != T_BF16 && t->type != T_F16) throw std::runtime_error("ple_conv1d: BF16 or F16 expected");
                for (int64_t i = 0; i < t->nelem(); ++i) {
                    uint32_t u = ((uint32_t)s[i]) << 16;
                    memcpy(&f[i], &u, 4);
                    if (t->type == T_F16) f[i] = Made::fp16_f32(s[i]);
                }
                CK(cudaStreamSynchronize(im->st));
                CK(cudaMemcpy(dst, f.data(), f.size() * 4, cudaMemcpyHostToDevice));
                im->arena_used += (f.size() * 4 + 255) / 256 * 256;
            } else if (made.count(t->name)) {
                const std::vector<uint8_t> b = made[t->name].bytes(*t);
                if (b.size() != t->nbytes) throw std::runtime_error(t->name + ": unexpected size");
                put(b.data(), b.size(), dst);
                im->arena_used += (t->nbytes + 255) / 256 * 256;
            } else if (t->iq1s) {
                const size_t nb = t->nbytes / 56, CB = 1 << 18;
                std::vector<uint8_t> m(std::min(nb, CB) * 56);
                for (size_t o = 0; o < nb; o += CB) {
                    const size_t c = std::min(CB, nb - o);
                    iq1s_to_m(t->iq1s + o * 50, m.data(), c);
                    put(m.data(), c * 56, dst + o * 56);  // put copies before it returns
                }
                im->arena_used += (t->nbytes + 255) / 256 * 256;
            } else {
                put(t->data, t->nbytes, dst);
                im->arena_used += (t->nbytes + 255) / 256 * 256;
            }
            dev[t->name] = dst;
        }
        CK(cudaStreamSynchronize(im->st));
        cudaFreeHost(pin[0]);
        cudaFreeHost(pin[1]);
        cudaEventDestroy(ev[0]);
        cudaEventDestroy(ev[1]);
    }
    const bool own8 = !two && !im->draft8.empty();  // one card's draft layer was converted above
    im->draft8.clear();
    std::map<std::string, uint32_t> ls_t;
    if (im->ex.on) load_experts(up, dev, ls_t, n_all);
    if (im->ex.on && two) throw std::runtime_error("two cards: the experts must fit");
    vram_weights = im->arena_used;
    // lane-sliced layouts (ls.cuh) for the dense matrices that only go through mm/matvec and the GEMM
    const bool ls_eh = env_int("NEO_LS_EH", 1) != 0;  // MTP input projection lane-sliced too
    if (env_int("NEO_LS", 1)) {
        const double t0 = now_s();
        size_t nb = 0;
        auto ends = [](const std::string& a, const char* b) {
            const size_t n = strlen(b);
            return a.size() >= n && a.compare(a.size() - n, n, b) == 0;
        };
        for (auto& kv : dev) {
            const std::string& n = kv.first;
            const GTensor& t = G.need(n);
            const bool cand = n == "output.weight" || ends(n, ".attn_qkv_gate.weight") || ends(n, ".ssm_out.weight") ||
                              ends(n, ".attn_q.weight") || ends(n, ".attn_output.weight") ||
                              (ls_eh && ends(n, ".nextn.eh_proj.weight"));
            if (!cand || !ls_of(t.type) || t.ne[0] % 2048 || t.ne[2] != 1 || t.nbytes != t.ne[1] * row_bytes(t.type, t.ne[0])) continue;
            ls_t[n] = ls_repack(t.type, (uint8_t*)kv.second, t.ne[0], t.ne[1], im->st);
            nb += t.nbytes;
        }
        fprintf(stderr, "neo: %zu matrices (%.2f GB) in lane-sliced layouts, rows checked (%.1f s)\n", ls_t.size(),
                nb / 1e9, now_s() - t0);
    }
    // Q8L (ls.cuh): the small Q8_0 matrices of the hc mixers and the shared expert, each super-block's scales moved
    // behind its quants so lanes read 8-byte-aligned quants; same values (rows checked)
    if (env_int("NEO_Q8L", 1)) {
        const double t0 = now_s();
        size_t nb = 0, nm = 0;
        auto ends = [](const std::string& a, const char* b) {
            const size_t n = strlen(b);
            return a.size() >= n && a.compare(a.size() - n, n, b) == 0;
        };
        const std::string mtp = fmt("blk.%d.", hp.n_layer);
        for (auto& kv : dev) {
            const std::string& n = kv.first;
            const GTensor& t = G.need(n);
            const bool cand = ends(n, "_down_inject.weight") || ends(n, ".hc_attn_up.weight") ||
                              ends(n, ".hc_ffn_up.weight") || ends(n, "_shexp.weight") || (own8 && !n.rfind(mtp, 0)) || (two && (n == "output_hc_down.weight" || n == "output_hc_up.weight" || ends(n, ".nextn.hc_head_down.weight") || ends(n, ".nextn.hc_head_up.weight") || ends(n, ".nextn.eh_proj.weight"))) ||
                              // files no earlier version ran: their large Q8_0 matrices too
                              ((two || tok_embd->type == T_IQ4_NL) && (t.ne[0] == 2048 || (!two && t.ne[0] == 4096 && env_int("NEO_Q8L_4096", 1))) &&
                               (ends(n, ".attn_qkv_gate.weight") || ends(n, ".ssm_out.weight") || ends(n, ".attn_q.weight") || ends(n, ".attn_k.weight") || ends(n, ".attn_v.weight") || ends(n, ".attn_output.weight")));
            if (!cand || t.type != T_Q8_0 || t.ne[0] % 256 || t.ne[2] != 1) continue;
            ls_t[n] = ls_repack(t.type, (uint8_t*)kv.second, t.ne[0], t.ne[1], im->st);
            nb += t.nbytes;
            ++nm;
        }
        fprintf(stderr, "neo: %zu Q8_0 matrices (%.2f GB) in Q8L, rows checked (%.1f s)\n", nm, nb / 1e9, now_s() - t0);
    }
    // I3L (i3l.cuh): the IQ3_S expert matrices lane-sliced for the decode kernels; same values (every row checked)
    if (env_int("NEO_I3L", 1) && !env_int("NEO_MOE_GROUPED", 0)) {
        const double t0 = now_s();
        size_t nb = 0, nm = 0;
        auto ends = [](const std::string& a, const char* b) {
            const size_t n = strlen(b);
            return a.size() >= n && a.compare(a.size() - n, n, b) == 0;
        };
        for (auto& kv : dev) {
            const std::string& n = kv.first;
            if (im->ex.on && is_exps(n)) continue;
            const GTensor& t = G.need(n);
            const bool gu = ends(n, "ffn_gate_exps.weight") || ends(n, "ffn_up_exps.weight");
            // down (K = 512) too since round 4 (k_xe_dn); NEO_I3L_DOWN=0 keeps down in IQ3_S
            static const int i3_down = env_int("NEO_I3L_DOWN", 1);
            const bool dn = i3_down && ends(n, "ffn_down_exps.weight");
            if (t.type != T_IQ3_S || !((gu && t.ne[0] == 2048) || (dn && t.ne[0] == 512))) continue;
            if (gu) {  // gate and up must share a type
                std::string o = n;
                const bool g = ends(n, "ffn_gate_exps.weight");
                o.replace(o.size() - strlen(g ? "ffn_gate_exps.weight" : "ffn_up_exps.weight"),
                          strlen(g ? "ffn_gate_exps.weight" : "ffn_up_exps.weight"),
                          g ? "ffn_up_exps.weight" : "ffn_gate_exps.weight");
                const GTensor* ot = G.tensor(o);
                if (!ot || ot->type != T_IQ3_S || ot->ne[0] != 2048) continue;
            }
            ls_t[n] = i3l_repack((uint8_t*)kv.second, t.ne[0], t.ne[1] * t.ne[2], im->st);
            nb += t.nbytes;
            ++nm;
        }
        fprintf(stderr, "neo: %zu IQ3_S expert matrices (%.2f GB) in I3L, every row checked (%.1f s)\n", nm, nb / 1e9,
                now_s() - t0);
    }
    // the "down" halves of two cards in IQ2 / IQ3 (half.cuh)
    if (two && gemm_takes_halves() && !env_int("NEO_MOE_GROUPED", 0)) {
        const double t0 = now_s();
        size_t nb = 0, nm = 0;
        for (auto& kv : dev) {
            const GTensor& t = G.need(kv.first);
            if (t.ne[0] != 256 || kv.first.find("ffn_down_exps.weight") == std::string::npos) continue;
            if (const uint32_t lt = half_repack(t.type, (uint8_t*)kv.second, t.nbytes / (size_t)(t.ne[1] * t.ne[2]), t.ne[1] * t.ne[2], im->st)) ls_t[kv.first] = lt, nb += t.nbytes, ++nm;
        }
        if (nm) fprintf(stderr, "neo: %zu halved IQ2 / IQ3 expert matrices (%.2f GB) in slices, every row checked (%.1f s)\n", nm, nb / 1e9, now_s() - t0);
    }
    // D2L (d2l.cuh): the IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS expert matrices lane-sliced (gate and up share a type)
    if (env_int("NEO_D2L", 1) && !env_int("NEO_MOE_GROUPED", 0)) {
        const double t0 = now_s();
        size_t nb = 0, nm = 0;
        for (auto& kv : dev) {
            const std::string& n = kv.first;
            const GTensor& t = G.need(n);
            const size_t p = n.find("ffn_");
            if (p == std::string::npos || !d2l_of(t.type) || (im->ex.on && is_exps(n))) continue;
            const std::string s = n.substr(p);
            const bool gu = s == "ffn_gate_exps.weight" || s == "ffn_up_exps.weight";
            if (!(gu && t.ne[0] == 2048) && !(s == "ffn_down_exps.weight" && t.ne[0] == 512)) continue;
            ls_t[n] = d2l_repack(t.type, (uint8_t*)kv.second, t.ne[0], t.ne[1] * t.ne[2], im->st);
            nb += t.nbytes;
            ++nm;
        }
        fprintf(stderr, "neo: %zu IQ2 / IQ3_XXS expert matrices (%.2f GB) in D2L, every row checked (%.1f s)\n", nm,
                nb / 1e9, now_s() - t0);
    }
    auto W = [&](const std::string& n) {
        DW w = to_dw(G.need(n), dev.at(n));
        const auto it = ls_t.find(n);
        if (it != ls_t.end()) w.type = it->second;
        const auto mt = made.find(n);
        if (mt != made.end() && mt->second.rb && !mt->second.f32) w.row_bytes = mt->second.rb;
        return w;
    };
    auto F = [&](const std::string& n) { G.need(n); return (const float*)dev.at(n); };
    auto has = [&](const std::string& n) { return G.tensor(n) != nullptr; };
    if (env_int("NEO_GEMM_H2", 1)) {  // half2 prompt GEMM (default): every value of every matrix as d q - m, checked
        const double t0 = now_s();
        for (auto& kv : dev) {
            const GTensor& t = G.need(kv.first);
            if (t.type == T_F32 || t.type == T_F16 || t.type == T_BF16 || (im->ex.on && is_exps(kv.first))) continue;
            gemm_h2_check(W(kv.first), kv.first.c_str());
        }
        CK(cudaDeviceSynchronize());
        fprintf(stderr, "neo: half2 GEMM decomposition checked on every value (%.1f s)\n", now_s() - t0);
    }

    output = W("output.weight");
    head_down = W("output_hc_down.weight");
    head_up = W("output_hc_up.weight");
    head_norm = F("output_hc_norm.weight");
    layers.resize(n_all);
    int n_attn = 0, n_recr = 0;
    im->recr_index.assign(n_all, -1);
    for (int il = 0; il < n_all; ++il) {
        Layer& L = layers[il];
        L.index = il;
        auto p = [&](const char* s) { return fmt("blk.%d.%s", il, s); };
        L.recr = il < (int)hp.recurrent.size() ? hp.recurrent[il] : false;
        L.ple = il == hp.ple_layer;
        L.hc_attn_norm = F(p("hc_attn_norm.weight"));
        L.hc_ffn_norm = F(p("hc_ffn_norm.weight"));
        L.hc_attn_di = W(p("hc_attn_down_inject.weight"));
        L.hc_attn_up = W(p("hc_attn_up.weight"));
        L.hc_ffn_di = W(p("hc_ffn_down_inject.weight"));
        L.hc_ffn_up = W(p("hc_ffn_up.weight"));
        if (L.recr) {
            L.qkvz = W(p("attn_qkv_gate.weight"));
            L.ba = W(p("ssm_beta_alpha.weight"));
            L.ssm_out = W(p("ssm_out.weight"));
            L.conv_w = F(p("ssm_conv1d.weight"));
            L.dt = F(p("ssm_dt.bias"));
            L.ssm_a = F(p("ssm_a"));
            L.ssm_norm = F(p("ssm_norm.weight"));
            im->recr_index[il] = n_recr++;
        } else {
            L.wq = W(p("attn_q.weight"));
            L.wk = W(p("attn_k.weight"));
            L.wv = W(p("attn_v.weight"));
            L.wo = W(p("attn_output.weight"));
            L.q_norm = F(p("attn_q_norm.weight"));
            L.k_norm = F(p("attn_k_norm.weight"));
            L.idx_q = W(p("indexer.q_proj.weight"));
            L.idx_k = W(p("indexer.k_proj.weight"));
            L.idx_q_norm = F(p("indexer.q_norm.weight"));
            L.idx_k_norm = F(p("indexer.k_norm.weight"));
            L.attn_index = n_attn++;
        }
        if (L.ple) {
            L.ple_key = W(p("ple_key.weight"));
            L.ple_value = W(p("ple_value.weight"));
            L.ple_norm_key = F(p("ple_norm_key.weight"));
            L.ple_norm_query = F(p("ple_norm_query.weight"));
            L.ple_norm_conv = F(p("ple_norm_conv.weight"));
            L.ple_conv = F(p("ple_conv1d.weight"));
        }
        L.router = W(p("ffn_gate_inp.weight"));
        L.gate_e = W(p("ffn_gate_exps.weight"));
        L.up_e = W(p("ffn_up_exps.weight"));
        L.down_e = W(p("ffn_down_exps.weight"));
        L.gate_sh = W(p("ffn_gate_shexp.weight"));
        L.up_sh = W(p("ffn_up_shexp.weight"));
        L.down_sh = W(p("ffn_down_shexp.weight"));
        L.sh_gate = F(p("ffn_gate_inp_shexp.weight"));
        if (il >= hp.n_layer && has(p("nextn.eh_proj.weight"))) {
            L.eh_proj = W(p("nextn.eh_proj.weight"));
            L.enorm = F(p("nextn.enorm.weight"));
            L.hnorm = F(p("nextn.hnorm.weight"));
            L.mtp_head_norm = F(p("nextn.hc_head_norm.weight"));
            L.mtp_head_down = W(p("nextn.hc_head_down.weight"));
            L.mtp_head_up = W(p("nextn.hc_head_up.weight"));
        }
    }

    // system memory for conversations: the running one, parked ones, state snapshots (their size depends on the layers).
    // Several cards in one process pass one store in ModelOptions, so that a parked conversation can move between them.
    if (opt.store) {
        store = opt.store;
        // the same sizes store_sizes() reports, so the pool's store and this model cannot disagree
        const StoreSizes want{(two ? 2 : 1) * page_bytes(n_attn, kvs_block(hp.n_kv)), state_bytes(), n_attn};
        if (opt.rank) {
        } else if (store->slab_bytes(SlabStore::PAGE) < want.page || store->slab_bytes(SlabStore::SNAP) < want.snap)
            throw std::runtime_error(fmt("the shared conversation store is too small for this model: pages %.1f MiB (need %.1f), snapshots %.1f MiB "
                                         "(need %.1f)", store->slab_bytes(SlabStore::PAGE) / 1048576.0, want.page / 1048576.0,
                                         store->slab_bytes(SlabStore::SNAP) / 1048576.0, want.snap / 1048576.0));
    } else {
        store.reset(make_local_store((two ? 2 : 1) * page_bytes(n_attn, kvs_block(hp.n_kv)), state_bytes(), (size_t)-1));
    }
    pstore = store;
    if (two) pstore = duo_pages = std::make_shared<DuoStore>(store, opt.link->talk, opt.rank, page_bytes(n_attn, kvs_block(hp.n_kv)));
    // loading is done with the lent buffers: clear them
    gpu_lend_end();
    for (auto& bl : im->blocks) CK(cudaMemset(bl.first, 0, bl.second));
    if (im->ex.on) { CK(cudaDeviceSynchronize()); ex_reset(im->ex, im->st); }  // the clearing is on another stream
    im->use_graphs = env_int("NEO_GRAPHS", 0) != 0 && !im->ks.on;  // off by default since 2026-12-09: plain launches measured faster (fresh +3.6%, edits +2%)
    im->prof = env_int("NEO_PROF", 0) != 0;
    im->prof_T = env_int("NEO_PROF_T", 1);
    im->embd = tok_embd->data;
    if (im->ngram_ssd) {
        bool made = false;
        {
            static std::mutex mu;
            static std::map<std::string, std::weak_ptr<const std::vector<uint8_t>>> have;  // by file; it goes with the last card that uses it
            std::lock_guard<std::mutex> l(mu);
            auto& w = have[path];
            im->embd_copy = w.lock();
            if (!im->embd_copy) {
                im->embd_copy = std::make_shared<const std::vector<uint8_t>>(tok_embd->data, tok_embd->data + tok_embd->nbytes);
                w = im->embd_copy;
                made = true;
            }
        }
        im->embd = im->embd_copy->data();
        const uintptr_t a0 = (uintptr_t)tok_embd->data & ~(uintptr_t)4095, e0 = (uintptr_t)tok_embd->data + tok_embd->nbytes;
        madvise((void*)a0, e0 - a0, MADV_DONTNEED);
        const uintptr_t t = (uintptr_t)ple_table->data & ~(uintptr_t)4095;
        madvise((void*)t, ple_table->nbytes + ((uintptr_t)ple_table->data - t), MADV_RANDOM);  // no read-around: one page per row
        fprintf(stderr, "neo: n-gram table stays on disk (NEO_NGRAM=ssd), token embedding %s (%.1f GB)\n", made ? "copied to RAM" : "shared with the other cards", tok_embd->nbytes / 1e9);
    } else if (opt.rank == 0 && env_int("NEO_NGRAM_WARM", 1)) {
        // page the n-gram table (and the token embedding) into the page cache in the background, so the first
        // requests after another program evicted it do not read rows from the disk one by one
        const uint8_t* p0 = ple_table->data;
        const size_t n0 = ple_table->nbytes;
        const uint8_t* p1 = tok_embd->data;
        const size_t n1 = tok_embd->nbytes;
        Impl* I = im.get();
        im->warm = std::thread([I, p0, n0, p1, n1] {
            setpriority(PRIO_PROCESS, (id_t)syscall(SYS_gettid), 19);
            const double t0 = now_s();
            volatile uint8_t sink = 0;
            for (auto [p, n] : {std::pair{p1, n1}, std::pair{p0, n0}}) {
                const uintptr_t a = (uintptr_t)p & ~(uintptr_t)4095;
                const size_t len = n + ((uintptr_t)p - a);
                const size_t chunk = (size_t)64 << 20;
                for (size_t o = 0; o < len && !I->warm_stop; o += chunk) {
                    const size_t c = std::min(chunk, len - o);
                    madvise((void*)(a + o), c, MADV_WILLNEED);
                    for (size_t q = 0; q < c; q += 4096) sink += ((const uint8_t*)(a + o))[q];
                }
            }
            (void)sink;
            if (!I->warm_stop) fprintf(stderr, "neo: n-gram table paged in (%.1f GB, %.1f s)\n", (n0 + n1) / 1e9,
                                       now_s() - t0);
        });
    }
    im->table = ple_table->data;
    if (opt.link && opt.rank && opt.link->table) im->table = opt.link->table, im->embd = (decltype(im->embd))opt.link->embd;  // the same file
    if (im->rough_mem && rough_fits(output.type, output.K)) {
        const int h = hp.n_vocab / 2 / 32 * 32;
        if (!opt.link) rough_pack(output, 0, hp.n_vocab, im->rough, im->rough_mem, im->st);
        else rough_pack(output, opt.rank ? h : 0, opt.rank ? hp.n_vocab - h : h, im->rough, im->rough_mem, im->st);
    }
    if (im->dset_mem) {  // the draft set's output rows gathered into one matrix
        DW w = output;
        w.M = im->draft_V;
        uint8_t* d = im->dset_mem;
        for (int i = 0; i < im->draft_V; ++i)
            CK(cudaMemcpy(d + (size_t)i * w.row_bytes, output.d + (size_t)im->dset_map[i] * output.row_bytes,
                          output.row_bytes, cudaMemcpyDeviceToDevice));
        w.d = d;
        im->dset_w = w;
        if (!opt.link) {
            CK(cudaMemcpy(d + (size_t)im->draft_V * w.row_bytes, im->dset_map.data(), (size_t)im->draft_V * 4, cudaMemcpyHostToDevice));
            im->d_dmap = (const int*)(d + (size_t)im->draft_V * w.row_bytes);
        }
        if (im->dset2 && rough_fits(w.type, w.K)) {
            const int d = im->dset_near, h = d / 2 / 32 * 32;
            if (!opt.link) CK(cudaMemsetAsync(im->d2_words, 0, draft2_words(), im->st));
            draft2_pack(w, opt.rank ? h : 0, opt.rank ? d - h : opt.link ? h : d, im->dset_map.data() + (opt.rank ? h : 0), im->dset2, im->st);
            if (im->dtail) {
                std::vector<char> in(hp.n_vocab, 0);
                for (int i = 0; i < d; ++i) in[im->dset_map[i]] = 1;
                for (int t = 0; t < hp.n_vocab; ++t)
                    if (!in[t]) im->dset_rest.push_back(t);
                if ((int)im->dset_rest.size() != hp.n_vocab - d) throw std::runtime_error("draft set: a word twice");
                else draft2_tail_pack(output, im->dset_rest.data() + im->tail_a, im->tail_n, im->dtail, im->st);
            }
        } else im->dset2 = im->dtail = nullptr;
        fprintf(stderr, "neo: draft set %s, %d tokens (%.1f MB)\n", getenv("NEO_DRAFT_SET"), im->draft_V, w.M * w.row_bytes / 1e6);
    }
    if (im->prof) im->use_graphs = false;
    for (const Layer& L : layers)
        if (im->lz[0] && L.recr && !gdn_lazy_ok(L.ba)) im->lz[0] = nullptr, im->pend_c = im->pend0[0], im->pend_b = im->pend0[1], im->pend_g = im->pend0[2];

    size_t fr, tot;
    gpu_mem_info(&fr, &tot);
    const double kvb = 2.0 * n_attn * im->kv_rows * hp.n_kv * im->kv_row_bytes;
    fprintf(stderr, "neo: loaded in %.1f s: weights %.2f GB in VRAM, K/V %.2f GB (%s, %d ctx), batch %d, free %.0f MiB\n",
            now_s() - t0, vram_weights / 1e9, kvb / 1e9, opt.kv_int8 ? "int8" : "f16", opt.max_ctx, opt.max_batch, fr / 1048576.0);
    if (opt.duo >= 0) {  // the same for the second card, on its own thread
        ModelOptions o2 = opt;
        o2.device = opt.duo, o2.duo = -1, o2.rank = 1, o2.store = store;
        fprintf(stderr, "neo: two cards as one: the second half goes to card %d%c", opt.duo, 10);
        opt.link->table = im->table, opt.link->embd = (const uint8_t*)im->embd;
        peer.reset(new DuoPeer([path, o2] { return std::unique_ptr<Model>(new Model(path, o2)); }));
        peer->lead = this;
        peer->talk = opt.link->talk;
        set_current_scratch(&scratch);
    }
}

namespace {
// ring size: the chunk, the dense range (positions below 2,051 are never wrapped) and the write-out margin
int kv_ring(int batch) {
    const int least = (batch + 2560 + 3) / 4 * 4;
    const int r = env_int("NEO_KV_RING", 0);
    return r > 0 ? std::max(least, r / 4 * 4) : least;
}
size_t pk_group() { return pk_group_bytes(pk_bits()); }  // bytes of the index keys of 4,096 tokens of one layer
// a layer's keys without streaming: whole groups with 8 bits (their scales come last)
size_t pk_layer(int ctx) { return pk_bits() == 8 ? (size_t)(ctx / 4 / 1024 + 1) * pk_group() : (size_t)(ctx / 4 + 1) * pk_key_bytes(pk_bits()); }
// VRAM for the index keys of n tokens, all layers
size_t pool_keys(int n_attn, int n) { return (size_t)((n / 4) / 1024 + 1) * n_attn * pk_group(); }
// cache slots per layer next to the keys of n tokens
int pool_slots(size_t pool, int n_attn, int n, int blk) {  // blk: bytes of a block's K and V (kvs_block)
    const size_t k = pool_keys(n_attn, n);
    return k >= pool ? 0 : (int)((pool - k) / ((size_t)n_attn * blk));
}
// tokens of K/V per layer in VRAM at position n
int kv_window_at(size_t pool, int n_attn, int ring, int ctx, int n, int blk) { return std::min(ctx, ring + 4 * std::min(ctx / 4 + 1, pool_slots(pool, n_attn, n, blk))); }
size_t page_keys_at(int n_attn, int blk) { return (size_t)PAGE_BLOCKS * n_attn * blk; }  // offset of the index keys in a page
size_t page_bytes(int n_attn, int blk) { return page_keys_at(n_attn, blk) + (size_t)n_attn * pk_group(); }  // a card's part of a page
constexpr int KV_MIN_SLOTS = 512;  // per layer, with the context full
constexpr int KV_FLUSH = 1024;  // tokens written out at once

}  // namespace

// The engine's buffers for a context of ctx tokens and prompt chunks of batch tokens. dry: only count their bytes.
// pool > 0: K/V streaming with a pool of that many bytes.
size_t Model::alloc_buffers(int n_attn, int n_recr, int ctx, int batch, size_t pool, bool dry) {
    im->dry = dry;
    im->dry_bytes = 0;
    // state, one set per slot (pool: bytes of one slot's)
    const int C = 2 * hp.ssm_kh * hp.ssm_state + hp.ssm_vh * hp.ssm_state;  // 8192 conv channels
    for (int q = std::max(1, opt.slots) - 1; q >= 0; --q) {
        if (!dry) use_seq(q);
        im->conv_state = im->fbuf((size_t)n_recr * 3 * C);
        im->ssm_state = im->fbuf((size_t)n_recr * hp.ssm_vh * hp.ssm_state * hp.ssm_state);
        // two cards, one conversation: the accepted tokens reach the state with the next window (lz, counted here, so that it is always there), or, as in 1.2, each token's state is kept
        static const bool duo_lazy = env_int("NEO_GDN_LAZY", 1) == 1 && env_int("NEO_GDN_LAZY_DUO", 1) && !env_int("NEO_GRAPHS", 0) && env_int("NEO_PEND_DIRECT", 1) && env_int("NEO_FUSED_GDN", 1);
        if (im->rough_V && (dry || !im->rough_mem)) im->rough_mem = (uint8_t*)im->dalloc(rough_bytes(im->rough_V, !opt.link), "output matrix in 2 bits");
        if ((opt.duo >= 0 || opt.rank > 0) && opt.slots <= 1 && duo_lazy && opt.load_mtp) {
            if (dry || !im->lz[0])
                for (auto& p : im->lz) p = im->fbuf((size_t)n_recr * Impl::GRAPH_T * (C + 2 * hp.ssm_vh));
        } else if ((opt.duo >= 0 || opt.rank > 0) && opt.slots <= 1 && !im->ssm_alt[0])  // several slots: a step may be shared, and is replayed
            for (auto& p : im->ssm_alt) p = im->fbuf((size_t)n_recr * hp.ssm_vh * hp.ssm_state * hp.ssm_state);
        if (opt.link) im->ple_early = im->fbuf((size_t)8 * (hp.ple_heads * hp.ple_dim + (size_t)(hp.hc + 1) * hp.n_embd));
        im->ple_hist = im->fbuf((size_t)(hp.ple_kernel - 1) * hp.ple_ngram * hp.hc * hp.n_embd);
        im->kv_row_bytes = opt.kv_int8 ? (size_t)(hp.head_dim / 32) * 34 : (size_t)hp.head_dim * 2;
        im->kv_rows = pool > 0 ? (im->ring_all ? (ctx + 3) / 4 * 4 : kv_ring(batch)) : ctx;
        const size_t kv_bytes = (size_t)n_attn * im->kv_rows * hp.n_kv * im->kv_row_bytes;
        im->kcache = im->dalloc(2 * kv_bytes, "K/V cache");
        im->vcache = (uint8_t*)im->kcache + kv_bytes;
        if (pool > 0) {
            Impl::Stream& K = im->ks;
            K.ring = im->kv_rows;
            K.blocks = ctx / 4 + 1;
            K.n_attn = n_attn;
            K.pool_bytes = pool;
            K.slots = std::min(K.blocks, pool_slots(pool, n_attn, 0, kvs_block(hp.n_kv)));
            K.pool = (uint8_t*)im->dalloc(pool, "index keys and K/V blocks");
            im->pk = K.pool;
            im->kst = n_attn * pk_group();
            auto ib = [&](size_t n) { return (int*)im->dalloc(n * 4, "K/V streaming tables"); };
            K.slot_of = ib((size_t)n_attn * K.blocks);
            K.blk_of = ib((size_t)n_attn * K.slots);
            K.used = ib((size_t)n_attn * K.slots);
            K.mark = ib(K.blocks);
            K.first = ib(K.blocks);
            K.stage_of = ib(K.blocks);
            K.list = ib(2 * (size_t)std::max(K.blocks, 16 * hp.idx_topk / hp.kpool) + 2);
            K.empties = ib(K.slots);
            K.cnt = (long long*)ib(8);
            K.d_pt = (uint8_t**)ib(2 * (size_t)(ctx / PAGE_TOKENS + 2));
        } else {
            im->pk = (uint8_t*)im->fbuf((size_t)n_attn * pk_layer(ctx) / 4);
            im->kst = pk_group();
        }
        im->ring = im->fbuf((size_t)n_attn * IDX_RING * hp.idx_dim);
        im->d_pos_all = (int*)im->dalloc(4 * (size_t)opt.max_ctx * sizeof(int));
        im->mtp_pending = im->fbuf((size_t)hp.hc * hp.n_embd);
    }

    // scratch
    const int T = batch;
    im->max_T = T;
    const int E = hp.n_embd, HC = hp.hc * E;
    im->res = im->fbuf((size_t)T * HC);
    im->xn = im->fbuf((size_t)T * HC);
    im->li = im->fbuf((size_t)T * (hp.hc_lr + hp.hc));
    im->lo = im->fbuf((size_t)T * hp.hc_lr);
    im->inject = im->fbuf((size_t)T * hp.hc);
    im->mixed = im->fbuf((size_t)T * E);
    im->x0 = im->mixed;  // the embedding rows, spread over res before the first mix
    // a layer's attention / GDN output and its FFN output are each consumed before the other is written; the indexer's cell lists
    // (attention only) are done before that layer's output is written
    im->blk_out = im->fbuf((size_t)T * std::max(E, hp.idx_topk + hp.kpool - 1));
    // qkvz, conv_out, gdn_o, gdn_n in one region of T*28672 floats, shared with the PLE buffers
    const bool two = opt.duo >= 0 || opt.rank > 0;
    const size_t gdn_region = (size_t)T * (two ? 28672 : C + hp.ssm_vh * hp.ssm_state + C + 2 * hp.ssm_vh * hp.ssm_state);
    im->qkvz = im->fbuf(gdn_region);
    im->ba = im->fbuf((size_t)T * 2 * hp.ssm_vh);
    im->conv_out = im->qkvz + (size_t)T * (C + hp.ssm_vh * hp.ssm_state);
    im->beta = im->fbuf((size_t)T * hp.ssm_vh);
    im->g = im->fbuf((size_t)T * hp.ssm_vh);
    im->gdn_o = im->conv_out + (size_t)T * C;
    im->gdn_n = im->gdn_o + (size_t)T * hp.ssm_vh * hp.ssm_state;
    // qf, qatt, att_o in one region of T*16384 floats, shared with yp and the MTP input eh_in
    im->qf = im->fbuf((size_t)T * (two ? 16384 : hp.n_head * 2 * hp.head_dim + 2 * hp.n_head * hp.head_dim));
    im->kk = im->xn;  // K and V rows on their way into the cache; xn is free until the partial sums below
    im->vv = im->kk + (size_t)T * hp.n_kv * hp.head_dim;
    im->qatt = im->qf + (size_t)T * hp.n_head * 2 * hp.head_dim;
    im->att_o = im->qatt + (size_t)T * hp.n_head * hp.head_dim;
    // attention partial sums (at most 64 MB, see qsa_attend) in xn, which is free between a layer's mix and its next norm
    {
        const size_t pn = 64 * 1024 * 1024 / 4;
        im->part = (size_t)T * HC >= pn ? im->xn : im->fbuf(pn + (size_t)hp.n_head * 64 * (hp.head_dim + 2));
    }
    im->kraw = im->fbuf((size_t)T * hp.idx_dim);
    im->qidx = im->fbuf((size_t)T * hp.idx_heads * hp.idx_dim);
    im->lmax = hp.idx_topk + hp.kpool - 1;
    im->cells = (int*)im->blk_out;
    im->ncell = (int*)im->dalloc((size_t)T * sizeof(int));
    im->rlog = im->fbuf((size_t)T * hp.n_expert);
    im->eid = (int*)im->dalloc((size_t)T * hp.n_used * sizeof(int));
    im->pairs = (int*)im->dalloc((size_t)T * hp.n_used * sizeof(int));
    im->ntiles = (int*)im->dalloc(2 * sizeof(int));  // two lists with NEO_ETINY
    im->xrow_tok = (int*)im->dalloc((size_t)T * hp.n_used * sizeof(int));
    im->tiles = (GTile*)im->dalloc(std::max(((size_t)moe_max_tiles(T, hp.n_used, hp.n_expert, 16) + hp.n_expert) * sizeof(GTile), moe_share_bytes()));
    if (opt.expert_slots > 0) {  // expert streaming only
        Experts& X = im->ex;
        const int nl = (int)im->ex_eb.size() / 3, mt = moe_max_tiles(T, hp.n_used, hp.n_expert, 16) + hp.n_expert;
        auto ib = [&](size_t n) { return (int*)im->dalloc(n * 4, "expert tables"); };
        X.slot_of = ib((size_t)nl * EX_N), X.exp_of = ib((size_t)nl * EX_N), X.used = (long long*)ib((size_t)nl * EX_N * 2);
        X.plan = ib(2 * EX_N + 4), X.res = X.plan, X.fetch = X.plan ? X.plan + 4 : nullptr, X.ids = ib(128), X.cls = ib(2 * EX_N), X.cnt = (long long*)ib(32);
        for (int k = 0; k < 3; ++k) X.tiles[k] = (GTile*)ib((size_t)mt * 3), X.nt[k] = ib(2);
    }
    im->yp = im->qf;  // expert pair outputs alias the attention buffers (attention is done before the FFN)
    im->ew = im->fbuf((size_t)T * hp.n_used);
    im->moe = im->blk_out;
    im->sh_h = im->fbuf((size_t)T * hp.n_ff_sh);
    im->sg = im->fbuf((size_t)T);
    // PLE buffers alias the GDN buffers: PLE runs at the start of layer 1, before its GDN
    // round 7: more scratch in the GDN region (qkvz .. gdn_n, T*28672 floats), which is dead outside the GDN block and
    // the PLE step at a layer's start: the hc gate (hc_pre, T > 8), the indexer scores (attention layers) and the
    // expert buffers eg / eu / eh (FFN). Lets batch 2048 fit in about the memory batch 1024 needed.
    {
        const size_t region = gdn_region;
        const size_t ex = (size_t)T * hp.n_used * hp.n_ff;
        static const int alias = env_int("NEO_SCRATCH_ALIAS", 1);
        im->iscore_cap = std::max(region, (size_t)(ctx / 4 + 1) * 32);  // idx_select scores in as many groups as fit
        if (alias && (size_t)T * HC <= region && im->iscore_cap == region && 3 * ex <= region) {
            im->gate = im->qkvz;
            im->iscore = im->qkvz;
            im->eg = im->qkvz;
            im->eu = im->qkvz + ex;
            im->eh = im->qkvz + 2 * ex;
        } else {
            im->gate = im->fbuf((size_t)T * HC);
            im->iscore = im->fbuf(im->iscore_cap);
            im->eg = im->fbuf(ex);
            im->eu = im->fbuf(ex);
            im->eh = im->fbuf(ex);
        }
    }
    im->sh_g = im->qkvz;  // shared expert, after the experts
    im->sh_u = im->sh_g + (size_t)T * hp.n_ff_sh;
    im->sh_o = im->sh_u + (size_t)T * hp.n_ff_sh;
    im->ple_emb = im->qkvz;
    im->ple_key = im->ple_emb + (size_t)T * hp.ple_heads * hp.ple_dim;
    im->ple_val = im->ple_key + (size_t)T * HC;
    im->ple_scr = im->ple_val + (size_t)T * E;
    im->logits = im->fbuf((size_t)opt.logit_rows * hp.n_vocab);
    if (opt.link) im->best = im->fbuf((size_t)Impl::GRAPH_T * BEST_ROW), im->best_in = im->fbuf((size_t)Impl::GRAPH_T * BEST_ROW);
    im->d_rows = (uint16_t*)im->dalloc((size_t)T * (E + hp.ple_heads * hp.ple_dim) * 2);
    im->d_embd_override = (float*)im->dalloc((size_t)T * E * 4);  // image rows, when there are any
    if (im->draft_V && !im->dset_map.empty()) {
        im->dset_mem = (uint8_t*)im->dalloc((size_t)im->draft_V * (im->dset_row + (opt.link ? 0 : 4)), "draft head");
        if ((opt.link || im->draft2_one) && env_int("NEO_DRAFT2", 1) && hp.n_embd == 2048) {
            // With the whole vocabulary in the coarser copy 16,384 words in the finer one draft as well as 65,536
            const bool all = env_int("NEO_DRAFT_ALL", 1) != 0;
            im->dset_near = all ? std::min(im->draft_V, env_int("NEO_DRAFT_NEAR", 16384)) : im->draft_V;
            const int d = im->dset_near, n = all ? hp.n_vocab - d : 0, h = opt.link ? n / 2 : 0;
            im->dset2 = (uint8_t*)im->dalloc(draft2_bytes(opt.link ? d - d / 2 / 32 * 32 : d), "draft head, 2 bits");
            im->tail_a = opt.rank ? h : 0, im->tail_n = opt.rank || !opt.link ? n - h : h;
            if (!opt.link) im->d2_words = (unsigned long long*)im->dalloc(draft2_words(), "draft head's words");
            if (n > 0) im->dtail = (uint8_t*)im->dalloc(draft2_tail_bytes(n - h), "draft head, the other words");
        }
    }
    im->d_pos = (int*)im->dalloc(4 * (size_t)batch * sizeof(int));
    im->h_last = im->fbuf((size_t)HC);
    im->h_all = im->res;  // read by mtp_catchup only, before the MTP block reuses res
    {
        const int GT = Impl::GRAPH_T;
        // the deferred windows' rows (at most 16 tokens) and the prompt GEMM's split-K sums (17 and more) are never needed together
        const size_t px = (size_t)n_recr * GT * C, pb = (size_t)n_recr * GT * hp.ssm_vh, pp = (size_t)GT * HC;
        im->pend_x = (float*)im->dalloc(std::max((2 * px + 2 * pb + pp) * 4, gemm_kpart_bytes()));
        im->pend_c = im->pend_x + px;
        im->pend_b = im->pend_c + px;
        im->pend_g = im->pend_b + pb;
        im->pend_ple = im->pend_g + pb;
        im->mtp_hin = im->qkvz;  // consumed by mtp_prep, the first kernel of the MTP block
        im->d_tok = (int*)im->dalloc(Impl::LOGIT_T * sizeof(int));
        im->d_p = im->fbuf(Impl::LOGIT_T);
        im->mtp_hout = im->fbuf((size_t)(env_int("NEO_MTP_KV", 1) ? 1 : T) * HC);  // drafts: one row
        im->eh_in = im->qf;  // aliases the attention buffers (MTP input, consumed before the MTP attention)
    }
    if (opt.slots > 1) {
        // the small workspace: its own residual, norm, inputs and positions (what a chunk holds between two layers); the rest is
        // the large one's. part: xn at full batch, which a chunk needs; the GDN region is dead when attention runs
        const int S = Impl::GRAPH_T;
        Workspace w = im->ws();
        w.rows_tok.clear();
        w.rows_ok = false;
        w.max_T = S;
        w.res = im->fbuf((size_t)S * HC);
        w.xn = im->fbuf((size_t)S * HC);
        w.kk = w.xn;
        w.vv = w.kk + (size_t)S * hp.n_kv * hp.head_dim;
        w.h_all = w.res;
        if (w.part == im->xn) w.part = w.qkvz;
        w.d_rows = (uint16_t*)im->dalloc((size_t)S * (E + hp.ple_heads * hp.ple_dim) * 2);
        w.d_pos = (int*)im->dalloc(4 * (size_t)S * sizeof(int));
        im->h_keep = im->fbuf((size_t)S * HC);
        if (!dry) im->other = w, im->two_ws = true;
    }
    im->dry = false;
    const size_t other = gemm_vram(batch) + matvec_vram() + hc_tail_vram();
    if (dry) return im->dry_bytes + other;
    matvec_init();
    gemm_init(batch, im->pend_x);
    hc_tail_init();
    return 0;
}

// Choose the batch, then reserve all VRAM: weights, state, scratch. Nothing is allocated after this except load-time
// scratch that does not fit in the lent buffers.
void Model::reserve(size_t weights, int n_attn, int n_recr) {
    const bool autob = opt.max_batch == 0;
    if (const int most = opt.link ? 8192 : 4096; opt.max_batch < 0 || opt.max_batch > most) throw std::runtime_error(fmt("batch %d: must be 1 to %d", opt.max_batch, most));
    if (opt.max_ctx < 64) throw std::runtime_error(fmt("context %d: must be at least 64 tokens", opt.max_ctx));
    size_t fr, tot;
    scratch.pair = opt.link != nullptr;
    scratch.many = opt.slots > 1;
    scratch.exact = (opt.link || tok_embd->type == T_IQ4_NL) && opt.slots > 1;  // UD-Q4_K_XL, whose kernels differ by the width of a window
    gpu_mem_info(&fr, &tot);
    if (opt.duo >= 0) {  // two cards as one: both halves get the same layout, also when something else has a little of one card
        size_t f2, t2;
        CK(cudaSetDevice(opt.duo));
        gpu_mem_info(&f2, &t2);
        CK(cudaSetDevice(opt.device));
        opt.link->free = fr = std::min(fr, f2);
    } else if (opt.link) fr = opt.link->free;
    // left to the driver: kernel stacks, pooling of small allocations (measured: 2-6 MiB)
    const size_t margin = (size_t)env_int("NEO_VRAM_MARGIN", 24) << 20;
    size_t smargin = std::max(margin, (size_t)env_int("NEO_KV_MARGIN", opt.link ? 120 : 150) << 20);  // streaming takes all but this
    const double MB = 1048576.0;
    const int BLK = kvs_block(hp.n_kv);
    const size_t page_all = opt.rank ? 0 : (opt.link ? 2 : 1) * page_bytes(n_attn, BLK);  // of both cards, where there are two
    const int NS = std::max(1, opt.slots);
    // expert streaming: the weights with only so many experts of each layer on the card
    const size_t weights_all = weights;
    auto with_slots = [&](int S) {
        size_t w = weights_all - im->ex_all;
        for (size_t eb : im->ex_eb) w += (S * eb + 255) / 256 * 256;
        return w;
    };
    opt.expert_slots = std::min(env_int("NEO_EXPERT_SLOTS", 0), EX_N);  // test: so many, also where all would fit
    if (opt.expert_slots > 0) opt.expert_slots = std::max(opt.expert_slots, EX_MIN), weights = with_slots(opt.expert_slots);
    auto kvb = [&](int rows) { return (size_t)2 * n_attn * rows * hp.n_kv * im->kv_row_bytes; };
    im->kv_row_bytes = opt.kv_int8 ? (size_t)(hp.head_dim / 32) * 34 : (size_t)hp.head_dim * 2;
    auto need = [&](int ctx, int b, size_t pool = 0) {
        // streaming: the driver's page tables for the mapped system memory come on top (14 MiB for 9.4 GB)
        const size_t maps = pool ? (size_t)NS * n_attn * (ctx / 4 + 1) * BLK / 512 : 0;
        return gpu_round(weights) + (scratch.router16_n ? gpu_round(scratch.router16_n * Scratch::ROUTER16 + 16) : 0) + alloc_buffers(n_attn, n_recr, ctx, b, pool, true) + (pool ? smargin : margin) + maps + (opt.link ? DuoLink::bytes(b) : 0);
    };
    const int mode = NS > 1 && opt.kv_int8 ? 1 : opt.kv_int8 ? (getenv("NEO_KV_STREAM") ? env_int("NEO_KV_STREAM", -1) : opt.kv_stream) : 0;
    const int want = env_int("NEO_KV_WINDOW", opt.kv_window);
    const bool explicit_stream = mode == 1 || want > 0 || NS > 1;  // several slots: parking needs streaming
    const size_t GR = (size_t)2 << 20;
    auto least = [&](int ctx) { return gpu_round(pool_keys(n_attn, ctx) + (size_t)n_attn * BLK * std::min(KV_MIN_SLOTS, ctx / 4 + 1)); };
    // the pool that fits at batch b, no larger than everything would need; 0: too small to stream
    auto pool_for = [&](int ctx, int b) -> size_t {
        const size_t all = gpu_round(pool_keys(n_attn, ctx) + (size_t)n_attn * BLK * (ctx / 4 + 1));
        if (want > 0) {  // the window with the context full
            const size_t p = std::min(all, pool_keys(n_attn, ctx) + (size_t)n_attn * BLK * std::max(64, (want - kv_ring(b)) / 4));
            return need(ctx, b, p) <= fr ? p : 0;
        }
        size_t lo = least(ctx) / GR - 1, hi = all / GR + 1;
        if (need(ctx, b, (lo + 1) * GR) > fr) return 0;
        while (hi - lo > 1) {
            const size_t mid = (lo + hi) / 2;
            (need(ctx, b, mid * GR) <= fr ? lo : hi) = mid;
        }
        return lo * GR;
    };
    std::vector<int> cand = !autob ? std::vector<int>{opt.max_batch} : opt.link ? std::vector<int>{6144, 4096, 3072, 2048, 1024, 512} : std::vector<int>{2048, 1024, 512};
    // two cards, one conversation at a time: 7,168 tokens, 28 tiles of 128 a card, so that most launches are a multiple of the 56 SMs. Not with
    // several conversations: a step is also how long the others wait
    static const int most = env_int("NEO_DUO_STEP", 7168);
    if (autob && opt.link && NS == 1 && most > cand[0]) cand.insert(cand.begin(), std::min(most, 8192));
    int pick = 0;
    size_t pool = 0;
    // One card: the output matrix in 2 bits and the routers in 16 save 1 ms a step, 135 and 41 MB. Only where the context is on the card whole at the largest batch beside them, with room
    // for the accepted tokens' windows (lz, below), which save half a millisecond, or where it is streamed and the card still keeps the newest 65,536 tokens and more when it is full
    im->draft2_one = !opt.link && NS <= 1 && opt.load_mtp && env_int("NEO_ONE_DRAFT2", 1);
    if (!opt.link && (im->rough_V || scratch.router16_n || im->draft2_one)) {
        const size_t C0 = 2 * hp.ssm_kh * hp.ssm_state + hp.ssm_vh * hp.ssm_state, extra = 2 * gpu_round((size_t)n_recr * Impl::GRAPH_T * (C0 + 2 * hp.ssm_vh) * 4) + ((size_t)110 << 20);
        static const int keep = env_int("NEO_ONE_EXTRA_KEEP", 65536);
        bool none = false;
        const int rough_V = im->rough_V, routers = scratch.router16_n;
        im->rough_V = scratch.router16_n = 0, std::swap(im->draft2_one, none);
        const bool whole = !explicit_stream && need(opt.max_ctx, cand[0]) <= fr;  // without them nothing is streamed: so none that would change that
        im->rough_V = rough_V, scratch.router16_n = routers, std::swap(im->draft2_one, none);
        auto fits = [&] {
            if (opt.expert_slots > 0) return false;
            if (!explicit_stream && need(opt.max_ctx, cand[0]) + extra <= fr) return true;
            if (mode == 0 || NS > 1 || whole) return false;
            const size_t p = pool_for(opt.max_ctx, cand[0]);
            return p > 0 && kv_window_at(p, n_attn, kv_ring(cand[0]), opt.max_ctx, opt.max_ctx, BLK) >= std::min(keep, opt.max_ctx);
        };
        const int rv = im->rough_V, rn = scratch.router16_n;
        const bool d2 = im->draft2_one;
        auto take = [&](int k) { im->rough_V = k & 1 ? rv : 0, im->draft2_one = k & 2 && d2, scratch.router16_n = k & 4 ? rn : 0; };
        // a model larger than a 16 GB card (its experts are streamed, below): they take the place of 3 of 153 experts a layer and save much more than those cost
        static const int ex_want = env_int("NEO_EXPERTS", -1), ex_extra = env_int("NEO_EXPERT_EXTRA", 7);
        const bool big = !whole && NS <= 1 && ex_want != 0 && !im->ex_eb.empty() && weights_all > tot && tot >= ((size_t)14 << 30);
        if (big) take(ex_extra);
        else
        for (int k : {7, 5, 6, 4, 0}) {  // the routers bring most for their size
            take(k);
            if (!k || fits()) break;
        }
        if (env_int("NEO_MEM_LOG", 0)) fprintf(stderr, "neo: one card: output matrix in 2 bits %s, draft's %s, routers in 16 %s%c", im->rough_V ? "yes" : "no", im->draft2_one ? "yes" : "no", scratch.router16_n ? "yes" : "no", 10);
    }
    // two cards: a ring of the whole context where it fits. Then nothing is read from system memory while a conversation runs, and it
    // can still be set aside
    if (opt.link && explicit_stream && want <= 0 && env_int("NEO_KV_ALL", 1)) {
        im->ring_all = true;
        for (int b : cand)
            if (b >= 2048 || !autob)  // (steps above 6,144 only here: they never cost a part of the context its place)
                if (const size_t p = least(opt.max_ctx) + GR; need(opt.max_ctx, b, p) <= fr) {
                    pick = b, pool = p;
                    break;
                }
        im->ring_all = pick > 0;
    }
    if (!pick && !explicit_stream)
        for (int b : cand) {
            if (need(opt.max_ctx, b) <= fr) {
                pick = b;
                break;
            }
            if (mode < 0 && b <= 1024 && autob) break;  // smaller batches: streaming at a larger one is faster
        }
    auto stream = [&] {
        for (int b : cand)
            if ((!autob || b <= 6144) && (pool = pool_for(opt.max_ctx, b)) > 0) return b;
        return 0;
    };
    if (!pick && mode != 0) pick = stream();
    if (!pick && mode != 0 && !getenv("NEO_KV_MARGIN")) {
        // the largest context is within a few MiB of what a card has (a 1M context missed by less than 1 MiB when the kernels
        // grew): rather a little less in reserve than no start. 150 leaves about 125 MiB free once everything runs
        const size_t full = smargin;
        smargin = std::max(margin, (size_t)120 << 20);
        pick = stream();
        if (!pick) smargin = full;
    }
    // A 12 GB card: as many experts of each layer as fit beside the rest, with room for the newest text of each conversation (what is
    // older is read from system memory). On its own on a 16 GB card only for a model that is larger than the card (UD-Q4_K_XL): with the
    // others a context that does not fit is refused, as it always was
    const int ex_env = env_int("NEO_EXPERTS", -1);
    if (!pick && !opt.expert_slots && !im->ex_eb.empty() && (ex_env > 0 || (ex_env < 0 && (tot < ((size_t)14 << 30) || weights_all > tot)))) {
        const int win = env_int("NEO_EXPERT_WINDOW", EX_WINDOW[std::min(NS, 4) - 1]);
        auto slots_at = [&](int ctx, int b, size_t* p) {
            const size_t keys = pool_keys(n_attn, ctx), full = gpu_round(keys + (size_t)n_attn * BLK * (ctx / 4 + 1));
            *p = mode == 0 ? 0 : std::min(full, std::max(least(ctx) + GR, gpu_round(keys + (size_t)n_attn * BLK * (win / 4))));
            int lo = 0, hi = EX_N;  // the most slots
            while (hi - lo > 1) {
                const int mid = (lo + hi) / 2;
                weights = with_slots(mid);
                (need(ctx, b, *p) <= fr ? lo : hi) = mid;
            }
            return lo;
        };
        // the larger prompt step reads faster, unless it leaves so few experts that writing suffers
        auto plan = [&] {
            for (int least_slots : {EX_GOOD, EX_MIN})
                for (int b : cand) {
                    if (pick) break;
                    size_t p = 0;
                    const int s = slots_at(opt.max_ctx, b, &p);
                    if (s < least_slots) continue;
                    pick = b, pool = p, opt.expert_slots = s;
                }
        };
        plan();
        if (!pick && (im->rough_V || im->draft2_one || (!opt.link && scratch.router16_n))) {  // one card: no room for the copies that only save time
            im->rough_V = 0, im->draft2_one = false;
            if (!opt.link) scratch.router16_n = 0;
            plan();
        }
        weights = with_slots(opt.expert_slots);
        if (!pick) {
            int lo = 0, hi = opt.max_ctx / 1024 + 1;
            size_t p = 0;
            while (hi - lo > 1) {
                const int mid = (lo + hi) / 2;
                (slots_at(mid * 1024, cand.back(), &p) >= EX_MIN ? lo : hi) = mid;
            }
            throw OutOfVram(fmt("%d conversation%s at once with a context of %d tokens each do not fit on this card (%.0f MiB free), even with experts "
                                "streamed. %d at once fit with a context of up to %d tokens", NS, NS > 1 ? "s" : "", opt.max_ctx, fr / MB, NS, lo * 1024));
        }
    }
    if (opt.expert_slots > 0 && pick) {
        const double gb = im->ex_all / 1e9;
        const size_t avail = mem_available(), want = im->ex_all + ((size_t)2 << 30);
        if (avail && avail < want && !host_experts_there(im->file))
            throw std::runtime_error(fmt("this card holds only a part of the experts; all of them (%.1f GB) must then stay in system memory, and only %.1f GB "
                                         "is free (2 GB is left for the rest)", gb, avail / 1e9));
        im->ex.on = true;
        im->ex.slots = opt.expert_slots;
        fprintf(stderr, "neo: expert streaming: the card holds %d of the %d experts of each layer (%.1f of %.1f GB); all of them stay in %.1f GB of system "
                "memory%c", opt.expert_slots, EX_N, (with_slots(opt.expert_slots) - (weights_all - im->ex_all)) / 1e9, gb, gb, 10);
        im->arena_size = weights;
    }
    if (!pick && NS > 1) {
        // the largest context that this many slots can have, and the most slots for this context
        const int b = cand.back();
        int lo = 0, hi = opt.max_ctx / 1024 + 1;
        while (hi - lo > 1) {
            const int mid = (lo + hi) / 2;
            (pool_for(mid * 1024, b) > 0 ? lo : hi) = mid;
        }
        const int asked = opt.slots;
        int most = asked;
        while (--opt.slots > 1 && !pool_for(opt.max_ctx, b)) {}
        most = opt.slots;
        opt.slots = asked;
        throw OutOfVram(fmt("%d conversations at once with a context of %d tokens each do not fit on this card (%.0f MiB free). %d at once "
                            "fit with a context of up to %d tokens%s", asked, opt.max_ctx, fr / MB, asked, lo * 1024,
                            most > 1 ? fmt("; %d at once fit with %d tokens", most, opt.max_ctx).c_str() : "; this context fits with one at a time"));
    }
    if (!pick) {
        const int b = cand.back();
        std::string m = fmt("not enough VRAM for a context of %d tokens at batch %d: %.0f MiB needed%s, %.0f MiB free of %.0f MiB",
                            opt.max_ctx, b, need(opt.max_ctx, b, mode == 0 ? 0 : least(opt.max_ctx)) / MB,
                            mode == 0 ? "" : " with K/V streaming", fr / MB, tot / MB);
        auto largest = [&](int bb) {  // in steps of 1024 tokens
            int lo = 0, hi = opt.max_ctx / 1024 + 1;
            while (hi - lo > 1) {
                const int mid = (lo + hi) / 2;
                (need(mid * 1024, bb) <= fr || (mode != 0 && pool_for(mid * 1024, bb) > 0) ? lo : hi) = mid;
            }
            return lo * 1024;
        };
        if (!autob)
            for (int bb : {1024, 512})
                if (bb < b && (need(opt.max_ctx, bb) <= fr || (mode != 0 && pool_for(opt.max_ctx, bb) > 0))) {
                    m += fmt(". Batch %d would fit (or leave the batch unset to choose it automatically)", bb);
                    break;
                }
        const int c = largest(b);
        if (c >= 1024) m += fmt(". A context of %d tokens would fit at batch %d", c, b);
        else m += fmt(". The weights alone need %.0f MiB; free the card and try again", weights / MB);
        throw OutOfVram(m);
    }
    if (pool > 0) {
        Impl::Stream& K = im->ks;
        K.on = true;
        const size_t host1 = (size_t)(opt.max_ctx / PAGE_TOKENS + 1) * page_all;
        K.host_bytes = im->ring_all ? 0 : NS * host1;
        const size_t avail = mem_available(), keep = (size_t)2 << 30;
        if (avail && K.host_bytes + keep > avail)
            throw std::runtime_error(fmt("a context of %d tokens keeps up to %.1f GB of K/V in pinned system memory, but only %.1f GB is available "
                                         "(2 GB is left for the rest). A context of %zu tokens would fit", opt.max_ctx, K.host_bytes / 1e9, avail / 1e9,
                                         avail > keep ? (avail - keep) / NS / page_all * PAGE_TOKENS : (size_t)0));
        const size_t table = ple_table->nbytes + tok_embd->nbytes;
        if (NS > 1) fprintf(stderr, "neo: %d conversations at once, each with its own context of %d tokens and its own part of the VRAM%c", NS, opt.max_ctx, 10);
        if (im->ring_all) fprintf(stderr, "neo: the cards keep the whole context of %d tokens; system memory holds conversations that are set aside%c", opt.max_ctx, 10);
        else fprintf(stderr, "neo: K/V streaming: VRAM keeps %d tokens of each layer, %d with the context full (the newest %d and the blocks used "
                "last); older ones are read from system memory (pinned as the conversation grows, %.1f GB when full)%c", kv_window_at(pool, n_attn, kv_ring(pick), opt.max_ctx, 0, BLK),
                kv_window_at(pool, n_attn, kv_ring(pick), opt.max_ctx, opt.max_ctx, BLK), kv_ring(pick), K.host_bytes / 1e9, 10);
        if (avail && K.host_bytes + table > avail)
            fprintf(stderr, "neo: note: that leaves %.0f GB for the page cache, less than the %.0f GB n-gram table: some rows will come "
                    "from the disk%c", (avail - K.host_bytes) / 1e9, table / 1e9, 10);
    }
    if (pick != cand[0])
        fprintf(stderr, "neo: reading prompts %d tokens at a time instead of %d: not enough VRAM for more (%.0f MiB free, context %d)%c", pick,
                cand[0], fr / MB, opt.max_ctx, 10);
    opt.max_batch = pick;
    const size_t planned = need(opt.max_ctx, pick, pool) - (pool ? smargin : margin) - (opt.link ? DuoLink::bytes(pick) : 0);
    im->arena = (uint8_t*)gpu_alloc(weights, "weights");
    alloc_buffers(n_attn, n_recr, opt.max_ctx, pick, pool, false);
    // pinned host buffers
    auto hp_alloc = [&](size_t n) {
        void* p = nullptr;
        if (cudaMallocHost(&p, n) != cudaSuccess) throw std::runtime_error(fmt("cannot pin %.1f MiB of system memory", n / MB));
        return p;
    };
    im->h_logits = (float*)hp_alloc((size_t)Impl::LOGIT_T * hp.n_vocab * 4);
    im->h_pos = (int*)hp_alloc(4 * (size_t)pick * sizeof(int));
    if (im->two_ws) im->other.h_pos = (int*)hp_alloc(4 * (size_t)Impl::GRAPH_T * sizeof(int));
    for (int q = NS - 1; q >= 0; --q) {
        use_seq(q);
        im->h_pos_all = (int*)hp_alloc(4 * (size_t)opt.max_ctx * sizeof(int));
        // every cell its index from the start, as set_positions assumes: a conversation taken up from storage or from another card
        // closes its open block with the position of a cell this model never read (tests/test_restore.cu)
        for (int k = 0; k < 4; ++k)
            for (int p = 0; p < opt.max_ctx; ++p) im->h_pos_all[(size_t)k * opt.max_ctx + p] = p;
    }
    if (opt.link || opt.slots <= 1) im->h_up = (uint32_t*)hp_alloc((size_t)Impl::UP_SETS * Impl::UP_WORDS * 4);
    im->h_tok = (int*)hp_alloc(Impl::LOGIT_T * sizeof(int));
    if (im->ex.on) im->ex.h_plan = (int*)hp_alloc((2 * EX_N + 4) * 4), ex_open(im->ex);
    im->h_p = (float*)hp_alloc(Impl::LOGIT_T * sizeof(float));
    for (int q = NS - 1; q >= 0 && pool > 0; --q) {
        const size_t host = im->ks.host_bytes;
        use_seq(q);
        Impl::Stream& K = im->ks;
        K.on = true;
        K.host_bytes = std::max(K.host_bytes, host);
        K.h_pt = (uint8_t**)hp_alloc((size_t)(opt.max_ctx / PAGE_TOKENS + 2) * 8);
        K.res = (int*)hp_alloc(16);
        K.stage = (int)(im->iscore_cap * 4 / BLK);  // the indexer's score scratch, free once the blocks are selected
        K.flushed.assign(n_attn, 0);
        K.lo.assign(n_attn, 0);
        K.stamp.assign(n_attn, 0);
        K.cur.assign(n_attn, K.slots);
        if (K.stage < hp.idx_topk / hp.kpool) throw std::runtime_error("K/V streaming: staging area too small");
    }
    im->h_rows = (uint16_t*)hp_alloc((size_t)pick * (hp.n_embd + hp.ple_heads * hp.ple_dim) * 2);
    if (im->two_ws) {
        im->other.h_rows = (uint16_t*)hp_alloc((size_t)Impl::GRAPH_T * (hp.n_embd + hp.ple_heads * hp.ple_dim) * 2);
        CK(cudaEventCreateWithFlags(&im->other.up_ev, cudaEventDisableTiming));
        CK(cudaEventRecord(im->other.up_ev, im->st));
    }
    size_t f2;
    gpu_mem_info(&f2, &tot);
    static const int lazy = env_int("NEO_GDN_LAZY", 1);  // 0: gdn_delta at once, as in 1.1; tests: 2: with the memory, but at once; 3: without it
    static const int lazy2 = env_int("NEO_GDN_LAZY_DUO", 1);  // 1: two linked cards too, instead of gdn_delta after a wide window
    bool lazy_ok = lazy && lazy != 3 && NS <= 1 && (lazy2 || (!opt.link && opt.duo < 0 && opt.rank == 0)) && opt.load_mtp && !env_int("NEO_GRAPHS", 0) && env_int("NEO_PEND_DIRECT", 1) && env_int("NEO_FUSED_GDN", 1);
    const size_t C0 = 2 * hp.ssm_kh * hp.ssm_state + hp.ssm_vh * hp.ssm_state, lzn = (size_t)n_recr * Impl::GRAPH_T * (C0 + 2 * hp.ssm_vh);
    if (lazy_ok && (im->lz[0] || f2 >= 2 * gpu_round(lzn * 4) + ((size_t)100 << 20))) {
        if (!im->lz[0]) for (auto& p : im->lz) p = (float*)im->dalloc(lzn * 4, "recurrent layers' windows");
        im->pend0[0] = im->pend_c, im->pend0[1] = im->pend_b, im->pend0[2] = im->pend_g;
        im->lz_c = (int)((size_t)n_recr * Impl::GRAPH_T * C0), im->lz_b = n_recr * Impl::GRAPH_T * hp.ssm_vh;
        im->lazy_set(0);
        gpu_mem_info(&f2, &tot);
        if (env_int("NEO_MEM_LOG", 0)) fprintf(stderr, "neo: accepted tokens reach the recurrent state with the next window (%.1f MiB)\n", 2 * lzn * 4 / MB);
    }
    if (env_int("NEO_MEM_LOG", 0))
        fprintf(stderr, "neo: VRAM: %.1f MiB planned, %.1f MiB taken, %.1f MiB free\n", planned / MB, (fr - (double)f2) / MB, f2 / MB);
    // load-time scratch comes from buffers whose contents are set later
    gpu_lend(im->kcache, kvb(im->kv_rows));
    for (auto& b : im->blocks)
        if (b.second >= ((size_t)32 << 20) && b.first != im->kcache) gpu_lend(b.first, b.second);
}

int Model::seq() const { return im->cur; }

// conversation i of the card is the one the next calls serve: pointers only, nothing is copied
void Model::use_seq(int i) {
    Impl& I = *im;
    if (i == I.cur) return;
    if ((int)I.seqs.size() < std::max(1, opt.slots)) I.seqs.resize(std::max(1, opt.slots));
    I.seqs[I.cur] = std::move(I.seq());
    I.seq() = std::move(I.seqs[i]);
    I.cur = i;
}

// Between two layers of a prompt chunk, with several slots: other conversations may write now (gate.h). What the chunk holds
// is its own (its workspace, its conversation's state); the rest is put back. The card is idle when they start, so that they wait for
// one layer at most.
void Model::between_layers() {
    Impl& I = *im;
    CK(cudaStreamSynchronize(I.st));
    const int q = I.cur, V = I.last_V, on = I.embd_override_n;
    const bool sm = I.small, cl = I.copy_logits;
    float* ext = I.ext_logits;
    const float* ov = I.embd_override;
    I.embd_override = nullptr;
    I.embd_override_n = 0;
    DuoHalf* const half = I.half;
    I.half = nullptr;
    if (peer) {  // the other card stops at the same place, and takes part in what runs now
        peer->wait();
        peer->busy = false;
        on_layer();
        peer->busy = true;
        peer->resume();
    } else
        on_layer();
    use_seq(q);
    I.use_ws(sm);
    I.half = half;
    I.last_V = V;
    I.copy_logits = cl;
    I.ext_logits = ext;
    I.embd_override = ov;
    I.embd_override_n = on;
}
void Model::set_on_layer(std::function<void()> f) {
    Both both(peer.get(), [p = peer.get(), on = (bool)f](Model& m) { m.on_layer = on ? std::function<void()>([p] { p->pause(); }) : nullptr; });
    on_layer = std::move(f);
}

void Model::activate() {
    CK(cudaSetDevice(opt.device));
    set_current_scratch(&scratch);
}

Model::~Model() {
    peer.reset();
    im->warm_stop = true;
    if (im->warm.joinable()) im->warm.join();
    if (im->prof && im->pcount) {
        double tot = 0;
        for (auto& k : im->porder) tot += im->pacc[k];
        fprintf(stderr, "neo profile, %d single-token calls, ms per token:\n", im->pcount);
        for (auto& k : im->porder)
            fprintf(stderr, "  %-14s %8.3f  %5.1f%%\n", k.c_str(), im->pacc[k] / im->pcount, 100 * im->pacc[k] / tot);
        fprintf(stderr, "  %-14s %8.3f\n", "total", tot / im->pcount);
    }
    // this model's scratch is its own (scratch.h), and the card must be current before anything is freed: a worker thread
    // may have left another one current
    CK(cudaSetDevice(opt.device));
    gpu_seal(false);
    for (void* p : im->allocs) gpu_free(p);
    gpu_free(im->arena);
    if (current_scratch() == &scratch) set_current_scratch(nullptr);
    auto drop = [](auto*& p) {
        if (p) gpu_free(p);
        p = nullptr;
    };
    drop(scratch.xh);
    drop(scratch.xsinv);
    drop(scratch.xs16);
    drop(scratch.kpart);  // not kpart_borrowed: the model owns that one (pend_x)
    drop(scratch.mv_xh);
    drop(scratch.mv_xaux);
    drop(scratch.mv_xhl);
    drop(scratch.mv_xauxl);
    drop(scratch.part);
    drop(scratch.cnt);
    drop(scratch.hct_part);
    drop(scratch.hct_words);
    drop(scratch.hcw_words);
    drop(scratch.rt_words);
    drop(scratch.router16_buf);
    drop(scratch.atp_words);
    drop(scratch.mxj_words);
    drop(scratch.mxz);
    drop(scratch.gdn_words);
    drop(scratch.xo_hid);
    drop(scratch.rec1_hid);
    drop(scratch.hct_bar);
    drop(scratch.dense_tiles);
    drop(scratch.dense_n);
    if (im->h_rows) cudaFreeHost(im->h_rows);
    if (im->up_ev) cudaEventDestroy(im->up_ev);
    if (im->two_ws) cudaFreeHost(im->other.h_rows), cudaEventDestroy(im->other.up_ev);
    if (im->st) cudaStreamDestroy(im->st);
}

void Model::set_positions(const int* pos4, int n, int delta) {
    Both both(peer.get(), [=](Model& m) { m.set_positions(pos4, n, delta); });
    Impl& I = *im;
    if (!pos4) {
        // text: every cell its index. Only cells an image conversation left otherwise need writing back.
        for (int p = 0; p < I.pos_dirty; ++p)
            for (int k = 0; k < 4; ++k) I.h_pos_all[(size_t)k * opt.max_ctx + p] = p;
        I.pos_dirty = I.pos_n = I.pos_delta = 0;
        return;
    }
    n = std::min(n, opt.max_ctx);
    for (int p = 0; p < n; ++p) {
        for (int k = 0; k < 3; ++k) I.h_pos_all[(size_t)k * opt.max_ctx + p] = pos4[(size_t)k * n + p];
        I.h_pos_all[(size_t)3 * opt.max_ctx + p] = p;  // the fourth is always the cell index (the kernels' pos0 and causality)
    }
    I.pos_n = n;
    I.pos_delta = delta;
    I.pos_dirty = opt.max_ctx;  // the answer's cells follow the shifted positions too
}

// The four M-RoPE positions of cells [pos0, pos0 + T) into h_pos (this call) and h_pos_all (every cell, for the
// indexer's pooled keys): the given ones below pos_n, the cell index plus pos_delta from there on.
void Model::fill_positions(int pos0, int T, int c) {
    Impl& I = *im;
    for (int t = 0; t < T; ++t) {
        const int p = pos0 + t;
        if (p >= I.pos_n) {
            for (int k = 0; k < 3; ++k) I.h_pos_all[(size_t)k * opt.max_ctx + p] = p + I.pos_delta;
            I.h_pos_all[(size_t)3 * opt.max_ctx + p] = p;
        }
        for (int k = 0; k < 4; ++k) I.h_pos[k * I.max_T + c + t] = I.h_pos_all[(size_t)k * opt.max_ctx + p];
    }
}

// h_pos_all's cells of a step to the card: four separate blocks of max_ctx. The kernels read only the first cell of each block of 4 that the
// step completes (k_idx_pool), so nothing before the open block has to go again (NEO_POS_ALL=1: all of them, as in 1.1; 8 MB at 500K tokens,
// for every step, draft and catch-up)
void Model::push_positions(int pos0, int T) {
    Impl& I = *im;
    // a single-token step that does not finish a 4-cell indexer block writes no pooled key: k_idx_pool reads
    // d_pos_all only when the window completes a block, and k_idx_ring reads d_pos only
    if (T == 1 && pos0 % 4 != 3) return;
    static const int all = env_int("NEO_POS_ALL", 0);
    const int a = all ? 0 : pos0 / 4 * 4;
    // four full-width position planes in one 2D copy: same bytes as four separate copies
    CK(cudaMemcpy2DAsync(I.d_pos_all + a, (size_t)opt.max_ctx * sizeof(int), I.h_pos_all + a, (size_t)opt.max_ctx * sizeof(int),
                         (size_t)(pos0 + T - a) * sizeof(int), 4, cudaMemcpyHostToDevice, I.st));
}

void Model::set_embed_override(const float* rows, int n_rows) {
    Both both(peer.get(), [=](Model& m) { m.set_embed_override(rows, n_rows); });
    im->embd_override = rows;
    im->embd_override_n = rows ? n_rows : 0;
}

void Model::warm_up() {
    Both both(peer.get(), [=](Model& m) { m.warm_up(); });
    im->lg_whole = false;  // each card runs its own loop here: the first does not tell the second, whose last step may have been one with all logits (arith_probe)
    const int T = std::min(opt.max_batch, opt.max_ctx / 2);
    std::vector<int> toks(T);
    for (int i = 0; i < T; ++i) toks[i] = 1000 + (int)(7919L * i % 90000);
    int s[Impl::LOGIT_T];
    float p[Impl::LOGIT_T];
    SampleParams greedy, samp;
    samp.temp = 1.0f;
    samp.top_k = 20;
    samp.top_p = 0.95f;
    // the last positions: block selection over the whole context (streaming: their older blocks are not read, nothing is cached yet)
    const int far = opt.max_ctx - std::max(T, 16) - 1;
    for (int pos : {0, far}) {
        if (im->ks.on && pos) {
            // empty tables and all-zero keys: every score ties at 0 and the first blocks are chosen, which the first page holds
            reset();
            CK(cudaMemsetAsync(im->ks.pool, 0, im->ks.pool_bytes, im->st));
            need_pages(PAGE_TOKENS);
        }
        if (im->ks.on) std::fill(im->ks.flushed.begin(), im->ks.flushed.end(), pos > 64 ? (pos - 64) / 4 * 4 : 0);
        for (int n : {T, std::min(T, 200), 16, 1}) {
            const bool draft = n == 16;
            forward(toks.data(), n, pos, nullptr, draft, draft);
            sample(draft ? n : 1, n == 1 ? samp : greedy, 1, s, p);
            if (draft) commit(n);
            if (opt.load_mtp) {
                mtp_catchup(toks.data(), n, pos);
                mtp_draft(toks[0], pos, 0);
                sample(1, greedy, 0, s, p);
            }
        }
    }
    for (int q = std::max(1, opt.slots) - 1; q >= 0; --q) {
        use_seq(q);
        reset();
        if (opt.load_mtp) mtp_reset();
    }
    size_t tot;
    gpu_mem_info(&vram_free_ready, &tot);
    gpu_seal();
    fprintf(stderr, "neo: ready: all VRAM reserved, %.0f MiB of %.0f MiB left free\n", vram_free_ready / 1048576.0, tot / 1048576.0);
}

namespace {
struct StatePart {
    void* p;
    size_t n;
};
}  // namespace
static std::vector<StatePart> state_parts(const Model& m) {
    const HParams& hp = m.hp;
    Model::Impl& I = *m.im;
    const int C = 2 * hp.ssm_kh * hp.ssm_state + hp.ssm_vh * hp.ssm_state;
    size_t n_recr = 0, n_attn = 0;
    for (auto& L : m.layers) (L.recr ? n_recr : n_attn)++;
    return {{I.conv_state, n_recr * 3 * C * 4},
            {I.ssm_state, n_recr * hp.ssm_vh * hp.ssm_state * hp.ssm_state * 4},
            {I.ple_hist, (size_t)(hp.ple_kernel - 1) * hp.ple_ngram * hp.hc * hp.n_embd * 4},
            {I.ring, n_attn * IDX_RING * hp.idx_dim * 4},
            {I.mtp_pending, (size_t)hp.hc * hp.n_embd * 4},
            {I.logits, (size_t)hp.n_vocab * 4}};
}
static size_t state_own(const Model& m) {
    size_t n = 0;
    for (auto& p : state_parts(m)) n += p.n;
    return n;
}
// two cards: the second one's snapshot lies behind the first one's
size_t Model::state_bytes() const { return state_own(*this) * (opt.duo >= 0 ? 2 : 1); }

// The same two sizes as page_bytes() and state_bytes(), from the file alone: the pool makes one store for every card before
// the first model loads, so it cannot ask a loaded model. Both use the same formulas, and Model's constructor checks the
// store it is given against them, so a disagreement shows up at load rather than as a wrong page later.
Model::StoreSizes Model::store_sizes(const std::string& path, bool mtp, bool two) {
    GGUF G(path);
    const std::string a = "qwen4exp.";
    if (G.kv("general.architecture")->str != "qwen4exp") throw std::runtime_error("not a qwen4exp model");
    HParams hp;
    hp.n_layer = (int)G.get_int(a + "block_count") - (int)G.get_int(a + "nextn_predict_layers", 0);
    hp.n_embd = (int)G.get_int(a + "embedding_length");
    hp.hc = (int)G.get_int(a + "hyper_connection.count");
    hp.ssm_kh = (int)G.get_int(a + "ssm.group_count");
    hp.ssm_vh = (int)G.get_int(a + "ssm.time_step_rank");
    hp.ssm_state = (int)G.get_int(a + "ssm.state_size");
    hp.idx_dim = (int)G.get_int(a + "attention.indexer.key_length");
    hp.ple_kernel = (int)G.get_int(a + "ple.conv_kernel");
    hp.ple_ngram = (int)G.get_int(a + "ple.ngram_size");
    hp.n_vocab = (int)G.need("token_embd.weight").ne[1];
    const char* de = getenv("NEO_DUO");
    two |= de && *de;  // each card has half the GDN heads and its own copy of the rest
    if (two) hp.ssm_kh /= 2, hp.ssm_vh /= 2;
    // attention layers: those the model does not mark as recurrent (the MTP block is an attention layer)
    const int n_all = hp.n_layer + (mtp ? 1 : 0);
    int n_attn = 0, n_recr = 0;
    if (G.has(a + "attention.recurrent_layers")) {
        const auto rl = G.kv(a + "attention.recurrent_layers")->as_ints();
        for (int il = 0; il < n_all; ++il) (il < (int)rl.size() && rl[il] ? n_recr : n_attn)++;
    } else {
        n_attn = n_all;
    }
    StoreSizes s;
    s.n_attn = n_attn;
    s.page = (two ? 2 : 1) * page_bytes(n_attn, kvs_block(two ? 1 : 2));
    const int C = 2 * hp.ssm_kh * hp.ssm_state + hp.ssm_vh * hp.ssm_state;
    s.snap = (size_t)n_recr * 3 * C * 4 + (size_t)n_recr * hp.ssm_vh * hp.ssm_state * hp.ssm_state * 4 +
             (size_t)(hp.ple_kernel - 1) * hp.ple_ngram * hp.hc * hp.n_embd * 4 + (size_t)n_attn * IDX_RING * hp.idx_dim * 4 +
             (size_t)hp.hc * hp.n_embd * 4 + (size_t)hp.n_vocab * 4;
    if (two) s.snap *= 2;
    return s;
}
// what stands in place of a snapshot's logits when they were not at hand any more (two quiet NaNs no computation gives)
static const uint32_t NO_LOGITS[2] = {0x7fc04e45, 0x7fc04f21};
void Model::save_state(uint8_t* h, int pos) {
    whole_logits();
    const size_t own = state_own(*this);
    Both both(peer.get(), [=](Model& m) { m.save_state(h + own, pos); });
    mtp_flush();
    Impl& I = *im;
    settle();
    // the logits are a conversation's own only until the next call writes some: a draft of its own, or another conversation's step
    const bool have = pos >= 0 && I.SeqState::lg_gen == I.Impl::lg_gen && I.lg_pos == pos;
    for (auto& p : state_parts(*this)) {
        if (p.p == I.logits && opt.rank) {  // the second card's are never read, and what is there depends on the steps before
            memset(h, 0, p.n);
        } else if (p.p == I.logits && pos >= 0 && !have) {
            memset(h, 0, p.n);
            memcpy(h, NO_LOGITS, 8);
        } else {
            const uint8_t* from = (const uint8_t*)p.p + (p.p == I.logits && have ? (size_t)I.lg_row * hp.n_vocab * 4 : 0);
            CK(cudaMemcpyAsync(h, from, p.n, cudaMemcpyDeviceToHost, im->st));
        }
        h += p.n;
    }
}
bool Model::state_has_logits(const uint8_t* h) const {
    return memcmp(h + state_own(*this) - (size_t)hp.n_vocab * 4, NO_LOGITS, 8) != 0;
}
void Model::load_state(const uint8_t* h) {
    const size_t own = state_own(*this);
    im->mtp_made = -1;
    Both both(peer.get(), [=](Model& m) { m.load_state(h + own); });
    mtp_flush();
    im->lz_n = 0;
    for (auto& p : state_parts(*this)) {
        CK(cudaMemcpyAsync(p.p, h, p.n, cudaMemcpyHostToDevice, im->st));
        h += p.n;
    }
    im->last_V = hp.n_vocab;
    im->last_draft = false;
    im->col0 = 0;
    ++im->Model::Impl::lg_gen;
    im->half_n = 0, im->rough_n = 0;
    CK(cudaStreamSynchronize(im->st));
}

void Model::reset() {
    {
        Both both(peer.get(), [=](Model& m) { m.reset1(); });
        reset1();
    }
    give_back();
}
// two cards: pages given back during the call that has just ended on both
void Model::give_back() {
    if (duo_pages && !(peer && peer->busy)) duo_pages->flush();
}
void Model::reset1() {
    im->mtp_made = -1;
    mtp_flush();
    const int C = 2 * hp.ssm_kh * hp.ssm_state + hp.ssm_vh * hp.ssm_state;
    int n_recr = 0;
    for (auto& L : layers) n_recr += L.recr && (&L - &layers[0]) < hp.n_layer;
    CK(cudaMemsetAsync(im->conv_state, 0, (size_t)n_recr * 3 * C * 4, im->st));
    im->lz_n = 0;
    CK(cudaMemsetAsync(im->ssm_state, 0, (size_t)n_recr * hp.ssm_vh * hp.ssm_state * hp.ssm_state * 4, im->st));
    CK(cudaMemsetAsync(im->ple_hist, 0, (size_t)(hp.ple_kernel - 1) * hp.ple_ngram * hp.hc * hp.n_embd * 4, im->st));
    im->history.clear();
    if (im->ks.on) {
        Impl::Stream& K = im->ks;
        for (int id : K.pages) pstore->unref(id);
        K.pages.clear();
        std::fill(K.flushed.begin(), K.flushed.end(), 0);
        std::fill(K.lo.begin(), K.lo.end(), 0);
        std::fill(K.stamp.begin(), K.stamp.end(), 0);
        std::fill(K.cur.begin(), K.cur.end(), K.slots);
        K.mark_stamp = 0;
        K.staged = 0;
        CK(cudaMemsetAsync(K.slot_of, 0xff, (size_t)K.n_attn * K.blocks * 4, im->st));
        CK(cudaMemsetAsync(K.blk_of, 0xff, (size_t)K.n_attn * K.slots * 4, im->st));
        CK(cudaMemsetAsync(K.used, 0x80, (size_t)K.n_attn * K.slots * 4, im->st));  // long ago
        CK(cudaMemsetAsync(K.mark, 0xff, (size_t)K.blocks * 4, im->st));
        CK(cudaMemsetAsync(K.cnt, 0, 32, im->st));
    }
    CK(cudaStreamSynchronize(im->st));
}

namespace {

// y[T][ldy] = W x for T columns of x [T][K]
int g_gemm_min = env_int("NEO_GEMM_MIN", 17);  // token count from which the GEMM path is used (windows up to 16 use matvec)
bool g_dense_attn = getenv("NEO_DENSE_ATTN") != nullptr;  // test switch: ignore the QSA selection
bool g_moe_grouped = env_int("NEO_MOE_GROUPED", 0) != 0;  // windows: experts grouped across tokens
bool g_fused_shared = env_int("NEO_FUSED_SHARED", 1) != 0;  // decode: shared expert in two launches
bool g_fused_hc = env_int("NEO_FUSED_HC", 1) != 0;  // decode: hc mixer tail in one launch
bool g_fused_gdn = env_int("NEO_FUSED_GDN", 1) != 0;  // decode: GDN gates, delta and norm in one launch
// reuse: x as in the last mm (gemm.h)
void mm(const DW& w, const float* x, float* y, int T, int ldy, cudaStream_t st, int mode = 0, bool reuse = false) {
    static const int dense_min = env_int("NEO_GEMM_DENSE", 0);  // the 8-bit matrices: from this many tokens on
    if (T >= g_gemm_min || (dense_min && T >= dense_min && w.type == T_Q8L && w.K == 2048 && w.M >= 2048)) {
        // the half2 GEMM's activation scratch holds max_batch x 8192 values: more rows (MTP eh_proj: 4 per token) in parts
        static const bool split = env_int("NEO_MM_SPLIT", 1) != 0;
        const int cap = split ? gemm_row_cap(w) : T;
        for (int c = 0; c < T; c += cap) gemm(w, x + (size_t)c * w.K, y + (size_t)c * ldy, std::min(cap, T - c), ldy, mode, st, reuse);
        return;
    }
    static const int cap = matvec_max_cols();
    for (int c = 0; c < T; c += cap) {
        const int n = std::min(cap, T - c);
        matvec(w, x + (size_t)c * w.K, y + (size_t)c * ldy, n, ldy, mode, st);
    }
}

// the same for a step that several conversations share (segs; empty: mm). A column's arithmetic must be the one it has alone, where
// its window has 2 to 8 columns: the lane-sliced kernels take up to 16 columns, each computed alike whatever their number;
// the other layouts take 8 per call, and a single left-over column would go through the one-token kernel, so the calls end
// between conversations
void mmj(const std::vector<Seg>& segs, const DW& w, const float* x, float* y, int T, int ldy, cudaStream_t st) {
    if (segs.empty() || T <= 8 || w.type == T_Q4L || w.type == T_Q5L || w.type == T_Q6L || w.type == T_I4L) {
        mm(w, x, y, T, ldy, st);
        return;
    }
    for (size_t i = 0; i < segs.size();) {
        const int c = segs[i].c;
        int n = 0;
        while (i < segs.size() && (n == 0 || n + segs[i].T <= 8)) n += segs[i++].T;
        mm(w, x + (size_t)c * w.K, y + (size_t)c * ldy, n, ldy, st);
    }
}

}  // namespace

void Model::ngram_rows(const int* seq, int p, size_t* rows) const {
    int64_t ctx[8];
    ctx[0] = real_tok(seq[p]);
    bool cut = false;
    for (int s = 1; s < hp.ple_ngram; ++s) {
        const int q = p - s;
        const int64_t tk = cut || q < 0 ? -1 : real_tok(seq[q]);
        cut = cut || tk < 0 || tk == hp.ple_eos;
        ctx[s] = cut ? hp.ple_eos : tk;
    }
    for (int n = 2; n <= hp.ple_ngram; ++n) {
        uint64_t mixed = (uint64_t)ctx[0] * hp.ple_mult[0];
        for (int j = 1; j < n; ++j) mixed ^= (uint64_t)ctx[j] * hp.ple_mult[j];
        for (int gq = 0; gq < hp.ple_heads_per; ++gq) {
            const int h = (n - 2) * hp.ple_heads_per + gq;
            rows[h] = mixed % hp.ple_vocab[h] + hp.ple_off[h];
        }
    }
}

void Model::prefetch_rows(const int* seq, int pos, int T) {
    if (!im->ngram_ssd) return;
    size_t rows[64];
    const size_t rb = ple_rb;
    for (int t = 0; t < T; ++t) {
        ngram_rows(seq, pos + t, rows);
        for (int h = 0; h < hp.ple_heads; ++h) {
            const uintptr_t a = (uintptr_t)im->table + rows[h] * rb, p = a & ~(uintptr_t)4095;
            madvise((void*)p, a + rb - p, MADV_WILLNEED);  // starts the read and returns
        }
    }
}

void Model::share_out(float* y, int T) {
    if (opt.link) duo_sum(*opt.link, opt.rank, y, T, im->st);
}
void Model::rows_f32(int T) {
    if (tok_embd->type == T_IQ4_NL) iq4nl_rows_to_f32((const uint8_t*)im->d_rows, im->x0, T * hp.n_embd, im->st);
    else bf16_rows_to_f32(im->d_rows, im->x0, T * hp.n_embd, im->st);
}

void Model::forward(const int* tokens, int T, int pos0, float* logits_host, bool all_logits, bool deferred) {
    {
        const bool whole = logits_host != nullptr;
        if (!opt.rank) im->lg_whole = whole;  // the second card's is set by the first, whose caller asks
        Both b(peer.get(), [=](Model& m) { m.im->lg_whole = whole, m.forward(tokens, T, pos0, nullptr, all_logits, deferred); });
        forward1(tokens, T, pos0, logits_host, all_logits, deferred);
    }
    if (!opt.link) return;
    opt.link->check();
    static const int chk = env_int("NEO_DUO_CHECK", 0);  // test: the residuals of both cards have the same bits
    if (chk) {
        std::vector<float> h((size_t)hp.hc * hp.n_embd);
        CK(cudaMemcpy(h.data(), im->h_last, h.size() * 4, cudaMemcpyDeviceToHost));
        uint64_t x = 1469598103934665603ull;
        for (float f : h) {
            uint32_t u;
            memcpy(&u, &f, 4);
            x = (x ^ u) * 1099511628211ull;
        }
        opt.link->hash[opt.rank] = x;
        if (peer && !peer->busy && opt.link->hash[1] != x) throw std::runtime_error(fmt("two cards: their residuals differ after token %d", pos0 + T));
    }
}

void Model::forward1(const int* tokens, int T, int pos0, float* logits_host, bool all_logits, bool deferred) {
    mtp_flush();
    Impl& I = *im;
    cudaStream_t st = I.st;
    I.use_ws(T <= Impl::GRAPH_T);
    if (T > I.max_T) {
        // split into chunks; image rows are indexed from this call's first token, so each chunk takes its own part
        const float* rows = I.embd_override;
        const int nrows = I.embd_override_n;
        for (int c = 0; c < T; c += I.max_T) {
            const int n = std::min(I.max_T, T - c);
            set_embed_override(rows && nrows >= c + n ? rows + (size_t)c * hp.n_embd : nullptr, n);
            forward(tokens + c, n, pos0 + c, all_logits && logits_host ? logits_host + (size_t)c * hp.n_vocab : logits_host,
                    all_logits);
        }
        set_embed_override(rows, nrows);
        return;
    }
    if (pos0 + T > opt.max_ctx) throw std::runtime_error("context full");
    I.col0 = 0;
    I.shared_step = false;
    if ((int)I.history.size() != pos0) I.history.resize(pos0, hp.ple_eos);
    for (int t = 0; t < T; ++t) I.history.push_back(real_tok(tokens[t]));

    // inputs: token embedding rows, PLE n-gram rows (both BF16, from the host maps) and the position, one upload
    const int E = hp.n_embd, NH = hp.ple_heads, D = hp.ple_dim;
    // the pinned staging buffer is reused: the rows are gathered once its last upload has finished, while the earlier
    // GPU work (the MTP catch-up of the last chunk) may still run; everything else waits for the stream as before
    static const int upev = env_int("NEO_UP_EV", 1);  // 0: wait for the stream before gathering
    CK(upev ? cudaEventSynchronize(I.up_ev) : cudaStreamSynchronize(st));
    uint16_t* he = I.h_rows;
    uint8_t* hpl = (uint8_t*)(I.h_rows + (size_t)I.max_T * E);
    const size_t RB = ple_rb;  // bytes of a table row
#ifdef NEO_TIMING
    const double tng0 = now_s();
#endif
    if (I.ngram_ssd) prefetch_rows(I.history.data(), pos0, T);  // all pages at once, so the copies below wait for one parallel read
    const bool ov = I.embd_override && I.embd_override_n >= T;
    auto gather = [&](int t0, int t1) {
        size_t rows[64];
        for (int t = t0; t < t1; ++t) {
            if (!ov) memcpy((uint8_t*)he + (size_t)t * tok_rb, I.embd + (size_t)real_tok(tokens[t]) * tok_rb, tok_rb);
            ngram_rows(I.history.data(), pos0 + t, rows);
            for (int h = 0; h < NH; ++h) memcpy(hpl + ((size_t)t * NH + h) * RB, im->table + rows[h] * RB, RB);
        }
    };
    if (opt.link && T >= 512) {  // two cards: both wait for the same rows of the table, which come from all over system memory
        std::vector<std::thread> th;
        for (int k = 1; k < 4; ++k) th.emplace_back(gather, T * k / 4, T * (k + 1) / 4);
        gather(0, T / 4);
        for (auto& x : th) x.join();
    } else gather(0, T);
#ifdef NEO_TIMING
    if (I.prof && T == I.prof_T) {  // the host's part: token rows and the n-gram table's rows (bench_steps)
        if (!I.pacc.count("host_rows")) I.porder.push_back("host_rows");
        I.pacc["host_rows"] += (now_s() - tng0) * 1e3;
    }
#endif
    I.rows_ok = !ov;
    if (!ov) I.rows_tok.assign(tokens, tokens + T), I.rows_pos0 = pos0;
    if (upev) CK(cudaStreamSynchronize(st));
    // M-RoPE: four positions per token, by cell (see set_positions). Text-only all four are the cell index, as always.
    fill_positions(pos0, T);
    static const int up_one = env_int("NEO_UP_ONE", 1) && !env_int("NEO_POS_ALL", 0);
    const bool one = up_one && opt.link && T <= 8 && !ov && !(tok_rb % 4) && !(RB % 4);
    if (one) {  // a short step's rows and positions in one launch that reads them from here: ten copies took 27 us
        const int a = pos0 / 4 * 4;
        UpFrom q[10];
        int k = 0;
        q[k++] = {I.h_rows, I.d_rows, (int)(T * tok_rb / 4)};
        q[k++] = {hpl, I.d_rows + (size_t)I.max_T * E, (int)((size_t)T * NH * RB / 4)};
        for (int j = 0; j < 4; ++j) q[k++] = {I.h_pos_all + (size_t)j * opt.max_ctx + a, I.d_pos_all + (size_t)j * opt.max_ctx + a, pos0 + T - a};
        for (int j = 0; j < 4; ++j) q[k++] = {I.h_pos + (size_t)j * I.max_T, I.d_pos + (size_t)j * I.max_T, T};
        upload_from(q, k, st);
    } else {
    push_positions(pos0, T);
    // two copies of the rows in use: one copy over both areas would move max_batch embedding rows (4 MB at batch 1024, 8 MB
    // at 2048) on every decode step
    CK(cudaMemcpyAsync(I.d_rows, I.h_rows, (size_t)T * tok_rb, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(I.d_rows + (size_t)I.max_T * E, hpl, (size_t)T * NH * RB, cudaMemcpyHostToDevice, st));
    }
    // image rows replace the token rows at the image's positions (body() then takes every row from d_embd_override): an
    // image token's row from the override, any other token's from the table (BF16 widened to fp32, exactly what
    // bf16_rows_to_f32 does)
    if (ov) {
        I.h_ovr.resize((size_t)T * E);
        for (int t = 0; t < T; ++t) {
            float* o = I.h_ovr.data() + (size_t)t * E;
            if (tokens[t] == hp.ple_image || tokens[t] >= hp.n_vocab) {
                memcpy(o, I.embd_override + (size_t)t * E, (size_t)E * 4);
            } else {
                const uint8_t* rw = I.embd + (size_t)tokens[t] * tok_rb;
                if (tok_embd->type == T_IQ4_NL) {
                    static const int lev[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
                    for (int e = 0; e < E; ++e) {
                        const uint8_t* b = rw + e / 32 * 18;
                        uint16_t h;
                        memcpy(&h, b, 2);
                        o[e] = Made::fp16_f32(h) * (float)lev[b[2 + e % 16] >> (e % 32 >= 16 ? 4 : 0) & 15];
                    }
                    continue;
                }
                const uint16_t* r = (const uint16_t*)rw;
                for (int e = 0; e < E; ++e) {
                    const uint32_t u = (uint32_t)r[e] << 16;
                    memcpy(o + e, &u, 4);
                }
            }
        }
        CK(cudaMemcpyAsync(I.d_embd_override, I.h_ovr.data(), (size_t)T * E * 4, cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));  // h_ovr is reused by the next call
    }
    // four separate blocks of max_T, not one contiguous run of 4*T
    if (!one) CK(cudaMemcpy2DAsync(I.d_pos, (size_t)I.max_T * sizeof(int), I.h_pos, (size_t)I.max_T * sizeof(int),
                                  (size_t)T * sizeof(int), 4, cudaMemcpyHostToDevice, st));
    CK(cudaEventRecord(I.up_ev, st));

    const int top_blocks = hp.idx_topk / hp.kpool;
    const bool sparse = (pos0 + T) / hp.kpool > top_blocks && !g_dense_attn;
    const int nlog = all_logits ? T : 1;
    // not with image rows: a captured graph would replay the token-table path it was captured with
    const bool graph = I.use_graphs && T <= Impl::GRAPH_T && nlog <= opt.logit_rows && !ov;
    I.copy_logits = logits_host != nullptr;
    I.last_V = hp.n_vocab;
    I.last_draft = false;
    if (graph) {
        cudaGraphExec_t& ge = I.graphs[T][all_logits ? 1 : 0][sparse ? 1 : 0][deferred ? 1 : 0][logits_host ? 1 : 0];
        if (!ge) {
            cudaGraph_t g;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            body(T, pos0, sparse, all_logits, true, deferred);
            CK(cudaStreamEndCapture(st, &g));
            CK(cudaGraphInstantiate(&ge, g, 0));
            CK(cudaGraphDestroy(g));
        }
        CK(cudaGraphLaunch(ge, st));
        // a deferred verify window is sampled next on this stream: let sample()'s sync wait for both
        const bool lazy = deferred && !logits_host && !I.prof && !opt.link;
        if (!lazy) CK(cudaStreamSynchronize(st));
        if (logits_host) memcpy(logits_host, I.h_logits, (size_t)nlog * hp.n_vocab * 4);
        return;
    }
    I.ext_logits = logits_host;
    I.win_pos0 = pos0;
    if (I.prof) {
        I.evi = 0;
        I.mark("start");
    }
    body(T, pos0, sparse, all_logits, false, deferred);
    // deferred verify windows are sampled next on this stream: sample()'s sync waits for the body too
    const bool lazy = deferred && !logits_host && !I.prof && !opt.link;
    if (!lazy) CK(cudaStreamSynchronize(st));
    I.SeqState::lg_gen = all_logits ? -1 : I.Impl::lg_gen;
    I.lg_pos = pos0 + T;
    I.lg_row = 0;
    if (I.prof && T == I.prof_T) {
        for (size_t i = 1; i < I.evi; ++i) {
            float ms;
            CK(cudaEventElapsedTime(&ms, I.ev[i - 1], I.ev[i]));
            if (!I.pacc.count(I.evn[i])) I.porder.push_back(I.evn[i]);
            I.pacc[I.evn[i]] += ms;
        }
        I.pcount++;
    }
    if (nlog <= opt.logit_rows && logits_host) {
        CK(cudaStreamSynchronize(st));
        memcpy(logits_host, I.h_logits, (size_t)nlog * hp.n_vocab * 4);
    }
}

// One step for several conversations: each brings a verify window of 2 to 8 tokens (its last token and its drafts), all of them
// together at most 16 columns. Deferred, all logits: conversation i's rows start at its column (Seg::c, set here), and
// with use_seq(i) current, sample(), logprobs(), resample(), commit() and mtp_catchup() work on them. A conversation's
// rows are computed as in a step of its own: what is joined is what does not mix columns.
int Model::most_columns() const {
    static const int on = env_int("NEO_SLOTS_FAST", 1);
    return scratch.exact && on && scratch.fast ? 8 : Impl::GRAPH_T;
}
// Two linked cards: whether every main layer has the formats that the joined launches take (UD-Q4_K_XL has)
bool Model::fast_model() const {
    if (!opt.link || !duo_rows_direct(*opt.link, opt.rank) || hp.n_expert <= 0) return false;
    auto q8 = [](const DW& w) { return w.type == T_Q8L; };
    bool ok = q8(head_down) && q8(head_up);
    for (int il = 0; ok && il < hp.n_layer; ++il) {
        const Layer& L = layers[il];
        ok = q8(L.hc_attn_di) && q8(L.hc_attn_up) && q8(L.hc_ffn_di) && q8(L.hc_ffn_up) && q8(L.down_sh) && (L.gate_e.type == T_Q4_K || L.gate_e.type == T_Q5_K) && L.up_e.type == L.gate_e.type &&
             (L.down_e.type == T_Q5_K || L.down_e.type == T_Q6_K);
        if (L.recr) ok = ok && q8(L.qkvz) && q8(L.ssm_out);
        else ok = ok && q8(L.wq) && q8(L.wk) && q8(L.wv) && q8(L.wo) && L.idx_k.type == T_BF16;
    }
    return ok;
}
void Model::forward_segs(std::vector<Seg>& segs) {
    Both both(peer.get(), [v = segs](Model& m) mutable { m.forward_segs(v); });
    Impl& I = *im;
    cudaStream_t st = I.st;
    const int E = hp.n_embd, NH = hp.ple_heads, D = hp.ple_dim, HC = hp.hc * E;
    int T = 0;
    for (Seg& s : segs) {
        if (s.T < 2 || s.T > 8) throw std::runtime_error("shared step: windows of 2 to 8 tokens only");
        if (s.pos0 + s.T > opt.max_ctx) throw std::runtime_error("context full");
        s.c = T;
        T += s.T;
    }
    if (T > Impl::GRAPH_T) throw std::runtime_error("shared step: more than 16 columns");
    I.use_ws(true);
    CK(cudaEventSynchronize(I.up_ev));
    uint16_t* he = I.h_rows;
    uint8_t* hpl = (uint8_t*)(I.h_rows + (size_t)I.max_T * E);
    const size_t RB = ple_rb;  // bytes of a table row
    size_t rows[64];
    for (Seg& s : segs) {
        use_seq(s.seq);
        I.col0 = s.c;
        I.shared_step = true;
        I.win_pos0 = s.pos0;
        if ((int)I.history.size() != s.pos0) I.history.resize(s.pos0, hp.ple_eos);
        for (int t = 0; t < s.T; ++t) I.history.push_back(real_tok(s.tokens[t]));
        if (I.ngram_ssd) prefetch_rows(I.history.data(), s.pos0, s.T);
        for (int t = 0; t < s.T; ++t) {
            const int c = s.c + t;
            memcpy((uint8_t*)he + (size_t)c * tok_rb, I.embd + (size_t)real_tok(s.tokens[t]) * tok_rb, tok_rb);
            ngram_rows(I.history.data(), s.pos0 + t, rows);
            for (int h = 0; h < NH; ++h) memcpy(hpl + ((size_t)c * NH + h) * RB, im->table + rows[h] * RB, RB);
        }
        fill_positions(s.pos0, s.T, s.c);
        push_positions(s.pos0, s.T);
    }
    I.rows_ok = false;
    CK(cudaMemcpyAsync(I.d_rows, I.h_rows, (size_t)T * tok_rb, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(I.d_rows + (size_t)I.max_T * E, hpl, (size_t)T * NH * RB, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpy2DAsync(I.d_pos, (size_t)I.max_T * sizeof(int), I.h_pos, (size_t)I.max_T * sizeof(int),
                         (size_t)T * sizeof(int), 4, cudaMemcpyHostToDevice, st));
    CK(cudaEventRecord(I.up_ev, st));
    I.copy_logits = false;
    I.last_V = hp.n_vocab;
    I.last_draft = false;
    I.segs = segs;
    try {
        body(T, 0, false, true, false, true);
    } catch (...) {
        I.segs.clear();
        throw;
    }
    I.segs.clear();
    CK(cudaMemcpyAsync(I.h_keep, I.res, (size_t)T * HC * 4, cudaMemcpyDeviceToDevice, st));
    CK(cudaStreamSynchronize(st));
}

// the GPU part of a forward call; capturable (inputs already uploaded, the position read from d_pos)
void Model::body(int T, int pos0, bool sparse, bool all_logits, bool graph, bool deferred) {
    Impl& I = *im;
    cudaStream_t st = I.st;
    const int E = hp.n_embd, HC = hp.hc * E, NH = hp.ple_heads, D = hp.ple_dim;
    if (I.embd_override && I.embd_override_n >= T) {
        CK(cudaMemcpyAsync(I.x0, I.d_embd_override, (size_t)T * E * 4, cudaMemcpyDeviceToDevice, st));
    } else {
        rows_f32(T);
    }
    hc_init(I.x0, I.res, T, E, hp.hc, st);
    MARK("embed");

    const int C = 2 * hp.ssm_kh * hp.ssm_state + hp.ssm_vh * hp.ssm_state;
    const int VD = hp.ssm_vh * hp.ssm_state;
    const int n_lo = hp.hc_lr;
    const int top_blocks = hp.idx_topk / hp.kpool;
    const int nvmax = opt.max_ctx / 4 + 1;

    static const int post_norm = env_int("NEO_HC_POSTNORM", 1);
    bool normed = false;  // xn already holds hc_norm(res) for the next hc_pre (fused into the hc_post before it)
    // round 7 (NEO_HC_TAIL): for T <= 8 the hc_post_norm before an hc_pre is folded into it (one persistent launch)
    static const int tail_on = env_int("NEO_HC_TAIL", 1);
    // NEO_HC_TAIL_MAX: windows up to this many tokens take the persistent kernel (16: 9-16 too, fp32 like 1-8; 8: as 0.7.0)
    static const int tail_max = std::min(16, env_int("NEO_HC_TAIL_MAX", 16));
    const bool tail = tail_on && post_norm && T <= tail_max && g_fused_hc;
    // the mixer whose fp16 activations hc_post_norm makes along the way: only prompts read them (smaller windows use matvec)
    auto prep = [&](const DW& di) { return T >= g_gemm_min ? &di : nullptr; };
    // two cards, a prompt step: DuoHalf (duo.h)
    static const int split_min = env_int("NEO_DUO_SPLIT", 512), pieces = std::max(1, std::min(DuoHalf::PMAX, env_int("NEO_DUO_PIECES", 2)));
    const bool half = opt.link && !graph && T >= split_min && post_norm && I.segs.empty() && !getenv("NEO_DUMP_RES");
    DuoHalf hs(opt.link.get(), opt.rank, T, (T / 2 + 127) / 128 * 128, pieces, st);
    struct HalfOn {  // the blocks' own code asks for it
        DuoHalf*& p;
        ~HalfOn() { p = nullptr; }
    } half_on{I.half};
    I.half = half ? &hs : nullptr;
    const float* sum = nullptr;  // halves: the block output whose sum and hc_post the next mixer makes, piece by piece
    // this card's rows of piece p: the sum, hc_post
    auto half_post = [&](int p, const float* y) { hs.add((float*)y, p); };
    static const int cut_env = env_int("NEO_DUO_CUT", 3);  // 0: the rows between the cards always travel in two pieces; 1: finer after the experts only
    static const bool mx_on = env_int("NEO_MIXED_KEEP", 1) && env_int("NEO_XH_REUSE", 1);  // 0: the mixed rows' fp16 form is made for each matrix
    auto keep_mixed = [&](bool on) {
        Scratch& S = neo::scratch();
        S.mx.src = on && mx_on && half && E == 2048 && S.xh_cap ? I.mixed : nullptr;
        S.mx.K = E, S.mx.a = S.mx.b = 0, S.mx.off = S.xh_cap / 4 * 3;
        if (half && S.xh_cap) stale(S.xh + S.mx.off, (S.xh_cap - S.mx.off) * 2, st);  // the rows of the block before
    };
    bool lean = false;  // hc_post_norm has left xn out
    const float* pend = nullptr;  // block output whose hc_post is still to be applied by the next hc_pre
    auto hc_pre = [&](const float* nw, const DW& di, const DW& upw) {
        if (half) {
            keep_mixed(true);
            hs.open(hs.P);
            for (int p = 0; p < hs.P; ++p) {
                const int a = hs.po[p].a, n = hs.po[p].n;
                float *r = I.res + (size_t)a * HC, *inj = I.inject + (size_t)a * hp.hc;
                const float* s2 = sum ? hs.half(p) : nullptr;
                MARKF("f_sum_wait");
                if (n) {
                    bool lp = false;
                    if (sum) lp = hc_post_norm(r, sum + (size_t)a * E, inj, nw, I.xn, n, E, hp.hc, hp.eps, st, prep(di), s2, n >= g_gemm_min);  // (fewer rows: a kernel that reads xn)
                    else hc_norm(r, nw, I.xn, n, E, hp.hc, hp.eps, st);
                    MARKF("f_hc_norm");
                    if (hs.like[p]) gemm(di, I.xn, I.li, n, (int)di.M, 0, st, sum != nullptr, hs.like[p]);
                    else mm(di, I.xn, I.li, n, (int)di.M, st, 0, sum != nullptr);
                    MARKF("f_hc_di");
                    hc_lo(I.li, (int)di.M, n_lo, hp.hc, di.M > n_lo, I.lo, inj, n, st);
                    mm(upw, I.lo, I.gate, n, HC, st);
                    MARKF("f_hc_up");
                    if (lp) hc_mix_prep(r, I.xn, nw, I.gate, I.mixed + (size_t)a * E, n, st);
                    else hc_mix(I.xn, I.gate, I.mixed + (size_t)a * E, n, E, hp.hc, st);
                }
                MARKF("f_hc_mix");
                hs.give(I.mixed, E, p);
            }
            sum = nullptr;
            return;
        }
        const bool rx = pend && I.mail_on;
        I.mail_on = false;
        if (tail && hc_tail(di, upw, I.res, pend, I.inject, nw, I.xn, I.mixed, I.inject, pend ? 2 : (normed ? 0 : 1), T,
                            E, hp.eps, st, rx ? &I.mail : nullptr)) {
            pend = nullptr;
            normed = false;
            return;
        }
        if (rx) duo_receive(I.mail, (float*)pend, T, st);
        if (pend) {
            hc_post_norm(I.res, pend, I.inject, nw, I.xn, T, E, hp.hc, hp.eps, st, prep(di));
            pend = nullptr;
            normed = true;
        }
        if (!normed) hc_norm(I.res, nw, I.xn, T, E, hp.hc, hp.eps, st);
        normed = false;
        MARKF("f_hc_norm");
        if (!(T <= 8 && g_fused_hc)) mm(di, I.xn, I.li, T, (int)di.M, st, 0, true);  // hc_post_norm may have made xn's fp16 form
        MARKF("f_hc_di");
        if (T <= 8 && g_fused_hc) {
            const float* part;
            const int P = matvec_partials(di, I.xn, T, &part, st);
            hc_up_mix(upw, part, P, (int)di.M, di.M > n_lo, I.xn, I.mixed, I.inject, T, E, st);
        } else {
            hc_lo(I.li, (int)di.M, n_lo, hp.hc, di.M > n_lo, I.lo, I.inject, T, st);
            MARKF("f_hc_lo");
            mm(upw, I.lo, I.gate, T, HC, st);
            MARKF("f_hc_up");
            if (lean) hc_mix_prep(I.res, I.xn, nw, I.gate, I.mixed, T, st), lean = false;
            else hc_mix(I.xn, I.gate, I.mixed, T, E, hp.hc, st);
        }
    };

    // test: NEO_DUMP_RES=DIR and NEO_DUMP_ROWS=FIRST,N write each layer's FFN output (llama.cpp's ffn_out-N) of tokens
    // [FIRST, FIRST + N) of a prompt call, as DIR/ffn_out-N.f32
    static const char* dump_res = getenv("NEO_DUMP_RES");
    int dump_a = 0, dump_n = 0;
    if (dump_res && getenv("NEO_DUMP_ROWS")) sscanf(getenv("NEO_DUMP_ROWS"), "%d,%d", &dump_a, &dump_n);
    const bool dump_now = dump_res && !graph && T > 8 && dump_a >= pos0 && dump_a + dump_n <= pos0 + T;
    const std::vector<Seg>& segs = I.segs;
    // what depends on a conversation's state runs once per conversation, on its columns [c, c + n); alone: all T columns
    auto each = [&](auto&& f) {
        if (segs.empty()) return f(0, T);
        for (const Seg& s : segs) {
            use_seq(s.seq);
            f(s.c, s.T);
        }
    };
    const bool two = opt.link != nullptr;
    static const int keep_env = env_int("NEO_GDN_KEEP", 1);
    if (I.lz_n && (T >= g_gemm_min || !g_fused_gdn)) settle();
    I.kept = keep_env && deferred && I.ssm_alt[0] && T <= GdnKeep::N && I.segs.empty() && !I.col0 ? T : 0;
    static const int mail_env = env_int("NEO_DUO_MAIL", 1);
    static const int mail_max = env_int("NEO_DUO_MIX", 1) ? 16 : 8;
    const bool mailing = mail_env && two && tail && T <= mail_max && !graph;
    if (I.mix_q8 < 0) {  // the first call
        scratch.fast = fast_model();
        for (const Layer& L : layers)
            if (two && L.recr && (L.qkvz.type == T_Q4L || L.qkvz.type == T_Q5L || L.qkvz.type == T_I4L)) scratch.ls_mix = env_int("NEO_LS_MIX", 1);
        // (not the last one, which has a condition of its own below: it is BF16 in IQ3_XXS and IQ2_S, and until 1.3 that kept all others from k_mix)
        I.mix_q8 = env_int("NEO_MIX_HEADLESS", 1) || (head_down.type == T_Q8L && head_up.type == T_Q8L);
        for (int il = 0; il < hp.n_layer; ++il)
            for (const DW* w : {&layers[il].hc_attn_di, &layers[il].hc_attn_up, &layers[il].hc_ffn_di, &layers[il].hc_ffn_up}) I.mix_q8 &= w->type == T_Q8L;
    }
    const bool four = mailing && I.mix_q8 && mix_takes(T) && duo_rows_direct(*opt.link, opt.rank);  // the rows between the cards as 4-byte values
    // a block's halves: by mail, for the next mixer to add, or summed here
    auto mail_begin = [&](bool to_mixer) {
        I.mail_on = mailing && to_mixer, I.mail_armed = false;
        if (I.mail_on) I.mail = duo_mail(*opt.link, opt.rank, T, four);
    };
    auto mail_end = [&](float* y) {
        if (!I.mail_on) return share_out(y, T);
        if (!I.mail_armed || neo::scratch().mail) duo_send(I.mail, y, T, st), neo::scratch().mail = nullptr;  // no kernel took it
    };
    const bool yields = on_layer && T > Impl::GRAPH_T && !graph;
    // two linked cards, a short window whose rows all go to the output: the mixer before the output takes the last experts' rows as every other mixer does
    static const int last_env = env_int("NEO_LAST_MIX", 1);
    const bool last_mix = last_env && mailing && mix_takes(T) && (all_logits || T == 1) && T <= opt.logit_rows && segs.empty() && !half && !neo::scratch().exact && !dump_now && duo_rows_direct(*opt.link, opt.rank) &&
                          head_down.type == T_Q8L && head_up.type == T_Q8L;
    // Two linked cards, a short step: the per-layer embedding's two matrices (42 MB) depend on the step's words only. Each card multiplies half of the rows before the first layer and sends them over
    // beside it; at the embedding's layer both have all
    static const int early_env = env_int("NEO_PLE_EARLY", 1);
    unsigned early[2] = {};
    float *eemb = I.ple_early, *ekey = eemb + (size_t)T * NH * D, *eval = ekey + (size_t)T * HC;
    const bool ple_first = early_env && I.ple_early && two && !half && segs.empty() && !graph && T <= 8 && !neo::scratch().exact && hp.ple_layer > 0;
    auto ple_rows = [&](float* to) {
        const uint8_t* const from = (const uint8_t*)(I.d_rows + (size_t)I.max_T * E);
        if (ple_table->type == T_Q8_0) q8_rows_to_f32(from, to, T * NH * D, st);
        else if (ple_table->type == T_IQ4_NL) iq4nl_rows_to_f32(from, to, T * NH * D, st);
        else bf16_rows_to_f32((const uint16_t*)from, to, T * NH * D, st);
    };
    if (ple_first) {
        ple_rows(eemb);
        const DW &wk = layers[hp.ple_layer].ple_key, &wv = layers[hp.ple_layer].ple_value;
        const bool both = ple_in(wk, wv, opt.rank ? (int)HC / 2 : 0, (int)HC / 2, opt.rank ? (int)E / 2 : 0, (int)E / 2, eemb, T, ekey, eval, st);
        auto part = [&](const DW& w, float* y, int m) {
            DW h = w;
            const int a = opt.rank ? m / 2 : 0;
            h.M = m / 2, h.d = w.d + (size_t)a * w.row_bytes;
            if (!both) mm(h, eemb, y + a, T, m, st);
            return duo_start(*opt.link, opt.rank, y + a, m / 2, y, a, st, T, m);
        };
        early[0] = part(wk, ekey, HC);
        early[1] = part(wv, eval, E);
    }
    for (int il = 0; il < hp.n_layer; ++il) {
        const Layer& L = layers[il];
        if (yields && il > 0) keep_mixed(false), between_layers();
        if (L.ple) {
            if (!ple_first) ple_rows(I.ple_emb);
            if (half) {  // own rows; the convolution looks 9 rows back: into the second card's first rows from the first card's last
                const int a = hs.own.a, n = hs.own.n, H9 = (hp.ple_kernel - 1) * hp.ple_ngram;
                const size_t hn = (size_t)H9 * HC;
                float *const emb = I.ple_emb + (size_t)a * NH * D, *const junk = I.ple_key + (size_t)a * HC;
                mm(L.ple_key, emb, I.ple_key + (size_t)a * HC, n, HC, st);
                mm(L.ple_value, emb, I.ple_val + (size_t)a * E, n, E, st);
                ple_apply(I.res + (size_t)a * HC, I.ple_key + (size_t)a * HC, I.ple_val + (size_t)a * E, L.ple_norm_key, L.ple_norm_query,
                          L.ple_norm_conv, L.ple_conv, I.ple_hist, I.ple_scr, n, E, hp.hc, hp.ple_kernel, hp.ple_ngram, hp.eps, st, opt.rank == 1, [&] {
                              duo_finish(*opt.link, opt.rank, duo_start(*opt.link, opt.rank, I.ple_scr + (size_t)(2 * n - H9) * HC, hn,
                                                                        opt.rank ? I.ple_hist : junk, 0, st), st);
                          });
                duo_finish(*opt.link, opt.rank, duo_start(*opt.link, opt.rank, I.ple_hist, hn, opt.rank ? junk : I.ple_hist, 0, st), st);
            } else {
            float *const key = ple_first ? ekey : I.ple_key, *const val = ple_first ? eval : I.ple_val;
            if (ple_first) duo_finish(*opt.link, opt.rank, early[0], st), duo_finish(*opt.link, opt.rank, early[1], st);
            else {
            mmj(segs, L.ple_key, I.ple_emb, I.ple_key, T, HC, st);
            mmj(segs, L.ple_value, I.ple_emb, I.ple_val, T, E, st);
            }
            each([&](int c, int n) {
                ple_apply(I.res + (size_t)c * HC, key + (size_t)c * HC, val + (size_t)c * E, L.ple_norm_key, L.ple_norm_query,
                          L.ple_norm_conv, L.ple_conv, I.ple_hist, I.ple_scr, n, E, hp.hc, hp.ple_kernel, hp.ple_ngram, hp.eps, st, !deferred);
                if (deferred)
                    CK(cudaMemcpyAsync(I.pend_ple + (size_t)c * HC, I.ple_scr + (size_t)n * HC, (size_t)n * HC * 4, cudaMemcpyDeviceToDevice, st));
            });
            }
        }

        MARKF("ple");
        // two linked cards, a short window: a recurrent layer's input matrix and its convolution go with the mixer in one launch (mix.cuh)
        static const int join_env = env_int("NEO_MIX_JOIN", 1) && env_int("NEO_GDN_FRONT", 1) && env_int("NEO_PEND_DIRECT", 1);
        static const int join_max = std::min(8, env_int("NEO_JOIN_MAX", 4));
        bool joined = false, front1 = false;
        const bool lsj = two && four && join_env && !half && T <= 4 && !neo::scratch().exact;  // two cards, the small files' formats
        if (two) neo::scratch().link_err = opt.link->err + opt.rank;
        auto fits = [&](const DW& w) { return w.type == T_Q8L && w.K == E && w.row_bytes == 2176; };
        if (join_env && L.recr && two && !half && (segs.empty() || four) && !graph && (T <= join_max || four) && g_fused_gdn && fits(L.qkvz) &&
            L.qkvz.M == C + VD && (L.ba.type == T_BF16 || L.ba.type == T_F32)) {
            Scratch& S = neo::scratch();
            const size_t ri = I.recr_index[il];
            S.front = {deferred ? I.pend_x + ri * Impl::GRAPH_T * C : nullptr, I.conv_state + ri * 3 * C, deferred ? I.pend_c + ri * Impl::GRAPH_T * C : I.conv_out, L.conv_w, C, T, !deferred};
            if (!segs.empty()) S.front = {};
            S.join = {{L.qkvz.d}, L.qkvz.row_bytes, {C + VD}, {I.qkvz}};
            hc_pre(L.hc_attn_norm, L.hc_attn_di, L.hc_attn_up);
            joined = S.join.done;
            S.join = {}, S.front.w = nullptr;
        } else if (join_env && !L.recr && two && !half && (segs.empty() || four) && !graph && (T <= join_max || four) && fits(L.wq) && fits(L.wk) && fits(L.wv)) {
            Scratch& S = neo::scratch();
            S.join = {{L.wq.d, L.wk.d, L.wv.d}, L.wq.row_bytes, {(int)L.wq.M, (int)L.wk.M, (int)L.wv.M}, {I.qf, I.kk, I.vv}};
            hc_pre(L.hc_attn_norm, L.hc_attn_di, L.hc_attn_up);
            joined = S.join.done;
            S.join = {};
        } else if (L.recr && (!two || lsj) && tail && segs.empty() && !graph && T < g_gemm_min && L.qkvz.K == E && ((!two && fits(L.qkvz)) || L.qkvz.type == T_Q4L || L.qkvz.type == T_Q5L || L.qkvz.type == T_I4L)) {  // one card
            Scratch& S = neo::scratch();
            const size_t ri = I.recr_index[il];
            S.front = {deferred ? I.pend_x + ri * Impl::GRAPH_T * C : nullptr, I.conv_state + ri * 3 * C, deferred ? I.pend_c + ri * Impl::GRAPH_T * C : I.conv_out, L.conv_w, C, T, !deferred};
            if (!(front1 = join_env && g_fused_gdn && (L.ba.type == T_BF16 || L.ba.type == T_F32))) S.front = {};
            S.join = {{L.qkvz.d}, L.qkvz.row_bytes, {C + VD}, {I.qkvz}};
            S.join.type = L.qkvz.type;
            hc_pre(L.hc_attn_norm, L.hc_attn_di, L.hc_attn_up);
            joined = S.join.done;
            S.join = {}, S.front.w = nullptr;
        } else if (!L.recr && (!two || lsj) && tail && segs.empty() && !graph && T < g_gemm_min && ((!two && fits(L.wq) && fits(L.wk) && fits(L.wv)) ||
                   (L.wq.K == E && (L.wq.type == T_Q4L || L.wq.type == T_Q5L || L.wq.type == T_I4L) && L.wk.type == T_BF16 && L.wv.type == T_BF16 && L.wk.K == E && L.wv.K == E && L.wk.row_bytes == 4096 && L.wv.row_bytes == 4096))) {
            Scratch& S = neo::scratch();
            S.front = {};
            S.join = {{L.wq.d, L.wk.d, L.wv.d}, L.wq.row_bytes, {(int)L.wq.M, (int)L.wk.M, (int)L.wv.M}, {I.qf, I.kk, I.vv}};
            S.join.type = L.wq.type;
            hc_pre(L.hc_attn_norm, L.hc_attn_di, L.hc_attn_up);
            joined = S.join.done;
            S.join = {};
        } else hc_pre(L.hc_attn_norm, L.hc_attn_di, L.hc_attn_up);
        MARK("hc_pre_attn");
        if (!half) mail_begin(true);
        else hs.open(4);  // the cell lists' two, and the sums' pieces
        if (L.recr) {
            const int ri = I.recr_index[il];
            bool fronted = false;  // the convolution, and the copy for a later commit, came with the matrix
            MARKF("f_hc_mix");
            static const int gdn8_one = env_int("NEO_GDN_BLOCK", 1) > 1;  // one card too
            auto gin = [&](int a, int n) {
                mm(L.qkvz, I.mixed + (size_t)a * E, I.qkvz + (size_t)a * (C + VD), n, C + VD, st);
                mm(L.ba, I.mixed + (size_t)a * E, I.ba + (size_t)a * 2 * hp.ssm_vh, n, 2 * hp.ssm_vh, st);
            };
            if (half) hs.in(gin);
            else {
                static const int front_env = env_int("NEO_GDN_FRONT", 1), direct_env = env_int("NEO_PEND_DIRECT", 1);
                Scratch::Front& f = neo::scratch().front;
                if (joined) fronted = (two || front1) && segs.empty();
                else {
                fronted = front_env && direct_env && two && segs.empty() && !graph && T <= Impl::GRAPH_T && g_fused_gdn && (L.ba.type == T_BF16 || L.ba.type == T_F32);
                if (fronted)
                    f = {deferred ? I.pend_x + (size_t)ri * Impl::GRAPH_T * C : nullptr, I.conv_state + (size_t)ri * 3 * C,
                         deferred ? I.pend_c + (size_t)ri * Impl::GRAPH_T * C : I.conv_out, L.conv_w, C, T, !deferred};
                mmj(segs, L.qkvz, I.mixed, I.qkvz, T, C + VD, st);
                fronted = fronted && !f.w;  // a kernel did it
                f.w = nullptr;
                }
            }
            MARKF("f_qkvz");
            const bool fused = T < g_gemm_min && g_fused_gdn && (L.ba.type == T_BF16 || L.ba.type == T_F32);
            if (!fused) {
                I.kept = 0;
                if (!half) mmj(segs, L.ba, I.mixed, I.ba, T, 2 * hp.ssm_vh, st);
                gdn_gates(I.ba, L.dt, L.ssm_a, I.beta, I.g, T, hp.ssm_vh, st);
            }
            // a window's state is brought up to date later (commit): the kernels leave what that needs where it looks for it
            const size_t po = (size_t)ri * Impl::GRAPH_T;
            static const int pend_direct = env_int("NEO_PEND_DIRECT", 1);
            const bool direct = deferred && fused && pend_direct;
            float *const cout = direct ? I.pend_c + po * C : I.conv_out, *const bout = direct ? I.pend_b + po * hp.ssm_vh : I.beta,
                  *const gout = direct ? I.pend_g + po * hp.ssm_vh : I.g;
            MARK("gdn_in_mm");
            bool out_done = false;  // the output matrix came with the core
            each([&](int c, int n) {
                float* sstate = I.ssm_state + (size_t)ri * hp.ssm_vh * hp.ssm_state * hp.ssm_state;
                const float* qk = I.qkvz + (size_t)c * (C + VD);
                float *co = cout + (size_t)c * C, *be = bout + (size_t)c * hp.ssm_vh, *gg = gout + (size_t)c * hp.ssm_vh;
                if (!fronted) gdn_conv(qk, C + VD, I.conv_state + (size_t)ri * 3 * C, L.conv_w, co, n, C, !deferred, st);
                MARKF("f_gdn_conv");
                if (fused)
                {
                    GdnKeep kp;
                    const GdnLazy lz = I.lazy_of(ri, C, hp.ssm_vh);
                    for (int k = 0; k < I.kept; ++k) kp.p[k] = I.ssm_alt[k] + (sstate - I.ssm_state);
                    if (I.mail_on && (segs.empty() || four) && !graph && !half)
                        out_done = gdn_out(co, I.mixed + (size_t)c * E, L.ba, L.dt, L.ssm_a, sstate, qk + C, C + VD, L.ssm_norm, n, hp.ssm_kh, hp.ssm_vh, E, hp.eps, !deferred, be, gg, st, I.kept ? &kp : nullptr,
                                           I.lz_n ? &lz : nullptr, L.ssm_out, I.blk_out + (size_t)c * E, mail_row(I.mail.mine, I.mail.tag, c), I.mail.tag, I.mail.err);
                    if (!out_done && two && I.mail_on && four && segs.empty() && !half && !graph && !I.kept)
                        out_done = gdn_one(co, I.mixed + (size_t)c * E, L.ba, L.dt, L.ssm_a, sstate, qk + C, C + VD, L.ssm_norm, n, hp.ssm_kh, hp.ssm_vh, E, hp.eps, !deferred, be, gg, st,
                                           I.lz_n ? &lz : nullptr, L.ssm_out, I.blk_out + (size_t)c * E, mail_row(I.mail.mine, I.mail.tag, c), I.mail.tag);
                    if (!two && !half && !graph && segs.empty() && !I.kept)
                        out_done = gdn_one(co, I.mixed + (size_t)c * E, L.ba, L.dt, L.ssm_a, sstate, qk + C, C + VD, L.ssm_norm, n, hp.ssm_kh, hp.ssm_vh, E, hp.eps, !deferred, be, gg, st,
                                           I.lz_n ? &lz : nullptr, L.ssm_out, I.blk_out + (size_t)c * E);
                    if (!out_done) gdn_fused(co, I.mixed + (size_t)c * E, L.ba, L.dt, L.ssm_a, sstate, qk + C, C + VD,
                              L.ssm_norm, I.gdn_n + (size_t)c * VD, n, hp.ssm_kh, hp.ssm_vh, E, hp.eps, !deferred, be, gg, st,
                              I.kept ? &kp : nullptr, I.lz_n ? &lz : nullptr);
                }
                else
                    gdn_delta(co, sstate, be, gg, I.gdn_o + (size_t)c * VD, n, hp.ssm_kh, hp.ssm_vh, !deferred, hp.eps, st,
                              I.qf, half || (gdn8_one && T >= 256) ? I.qf + (size_t)T * hp.ssm_kh * hp.ssm_state * 2 : nullptr);  // the attention buffers are free here
            });
            if (deferred) {
                const size_t o = (size_t)ri * Impl::GRAPH_T;
                if (!fronted) CK(cudaMemcpy2DAsync(I.pend_x + o * C, C * 4, I.qkvz, (size_t)(C + VD) * 4, C * 4, T,
                                     cudaMemcpyDeviceToDevice, st));
                if (!direct) {
                CK(cudaMemcpyAsync(I.pend_c + o * C, I.conv_out, (size_t)T * C * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(I.pend_b + o * hp.ssm_vh, I.beta, (size_t)T * hp.ssm_vh * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(I.pend_g + o * hp.ssm_vh, I.g, (size_t)T * hp.ssm_vh * 4, cudaMemcpyDeviceToDevice, st));
                }
            }
            MARKF("f_gdn_delta");
            if (half) hs.cut(DuoHalf::HALVES);
            if (!fused && !(segs.empty() && !(half && hs.least() < g_gemm_min) && gdn_out_prep(I.gdn_o, I.qkvz + C, C + VD, L.ssm_norm, I.gdn_n, T, hp.ssm_vh, hp.eps, L.ssm_out, st)))
                gdn_out_norm(I.gdn_o, I.qkvz + C, C + VD, L.ssm_norm, I.gdn_n, T, hp.ssm_vh, hp.eps, st);
            MARK("gdn_core");
            if (half) hs.out(I.blk_out, [&](int a, int n) { mm(L.ssm_out, I.gdn_n + (size_t)a * VD, I.blk_out + (size_t)a * E, n, E, st); });
            else if (out_done && !two) {  // one card: nothing to send
            } else if (out_done) I.mail_armed = true, neo::scratch().mail = nullptr;  // the rows are on their way
            else I.mail_arm(T), mmj(segs, L.ssm_out, I.gdn_n, I.blk_out, T, E, st);
            MARK("gdn_out_mm");
        } else {
            I.qkv_in = joined;  // its first three matrices came with the mixer
            attn_layer(L, T, pos0, sparse, graph);
            I.qkv_in = false;
            MARK("attn");
        }
        if (half) sum = I.blk_out;
        else mail_end(I.blk_out);
        if (two) MARK("xchg");
        if (half) {
        } else if (tail)
            pend = I.blk_out;
        else if (post_norm) {
            lean = hc_post_norm(I.res, I.blk_out, I.inject, L.hc_ffn_norm, I.xn, T, E, hp.hc, hp.eps, st, prep(L.hc_ffn_di), nullptr, true);
            normed = true;
        } else
            hc_post(I.res, I.blk_out, I.inject, T, E, hp.hc, st);

        if (half && cut_env > 1) hs.cut(cut_env == 2 ? DuoHalf::LAST2 : DuoHalf::QUARTERS);
        if (four && !half && !graph && I.mail_on && T < g_gemm_min && g_fused_shared && shared_router_fusable(L.gate_sh, L.up_sh, L.down_sh, L.router))
            route_with_mixer(L.gate_sh, L.up_sh, L.sh_gate, L.router, I.sh_h, I.sg, I.eid, I.ew, T, st);
        else if (!two && tail && !graph && T < g_gemm_min && g_fused_shared && shared_router_fusable(L.gate_sh, L.up_sh, L.down_sh, L.router))
            route_with_mixer(L.gate_sh, L.up_sh, L.sh_gate, L.router, I.sh_h, I.sg, I.eid, I.ew, T, st, true);
        hc_pre(L.hc_ffn_norm, L.hc_ffn_di, L.hc_ffn_up);
        neo::scratch().rjoin.wr = nullptr;
        MARK("hc_pre_ffn");
        if (!half) mail_begin(il + 1 < hp.n_layer ? !layers[il + 1].ple : last_mix);
        if (half) hs.open(6);  // the routing's two and the sums' pieces
        if (half && cut_env) hs.cut(DuoHalf::QUARTERS);
        ffn_layer(L, T);
        MARK("ffn");
        if (half) sum = I.moe;
        else mail_end(I.moe);
        if (two) MARK("xchg_ffn");
        if (dump_now) {
            std::vector<float> h((size_t)dump_n * E);
            CK(cudaMemcpyAsync(h.data(), I.moe + (size_t)(dump_a - pos0) * E, h.size() * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            if (FILE* f = fopen((std::string(dump_res) + "/ffn_out-" + std::to_string(il) + ".f32").c_str(), "wb")) {
                fwrite(h.data(), 4, h.size(), f);
                fclose(f);
            }
        }
        if (half) {
            if (il + 1 == hp.n_layer || layers[il + 1].ple || yields) {  // no mixer right behind it that would make the sum
                for (int p = 0; p < hs.P; ++p) {
                    const int a = hs.po[p].a, n = hs.po[p].n;
                    half_post(p, sum);
                    if (n) hc_post(I.res + (size_t)a * HC, sum + (size_t)a * E, I.inject + (size_t)a * hp.hc, n, E, hp.hc, st);
                }
                sum = nullptr;
            }
        } else if (tail && (il + 1 < hp.n_layer ? !layers[il + 1].ple : last_mix))
            pend = I.moe;
        else if (post_norm && il + 1 < hp.n_layer && !layers[il + 1].ple) {
            lean = hc_post_norm(I.res, I.moe, I.inject, layers[il + 1].hc_attn_norm, I.xn, T, E, hp.hc, hp.eps, st,
                                prep(layers[il + 1].hc_attn_di), nullptr, !yields);  // another conversation's step may use xh in between
            normed = true;
        } else
            hc_post(I.res, I.moe, I.inject, T, E, hp.hc, st);
        MARK("hc_post");
    }
    I.lz_n = 0;  // every recurrent layer has applied them
    bool head_mixed = false;
    if (last_mix && pend) {
        I.mail_on = false;
        if (!hc_tail(head_down, head_up, I.res, pend, I.inject, head_norm, I.xn, I.mixed, I.inject, 2, T, E, hp.eps, st, &I.mail)) throw std::runtime_error("last mixer: not taken");
        pend = nullptr, head_mixed = true;
    }
    keep_mixed(false);
    I.res_cut = 0;
    if (half && all_logits) duo_give(*opt.link, opt.rank, I.res, HC, hs.own.a, hs.own.n, st);
    else if (half) {  // the last row for the output, the row before the other card's first for its MTP catch-up; the rest on demand
        duo_give(*opt.link, opt.rank, I.res, HC, hs.own.a + hs.own.n - 1, 1, st);
        I.res_cut = opt.rank ? hs.own.a : hs.oth.a, I.res_T = T;
    }

    // the MTP head reads this residual (h_nextn) of the last token
    CK(cudaMemcpyAsync(I.h_last, I.res + (size_t)(T - 1) * HC, (size_t)HC * 4, cudaMemcpyDeviceToDevice, st));

    // the final mixer is the output norm; then the head
    MARK("layers_end");
    const int t_first = all_logits ? 0 : T - 1;
    for (int t0 = t_first; t0 < T; t0 += opt.logit_rows) {
        const int n = std::min(opt.logit_rows, T - t0);
        head(head_mixed ? nullptr : I.res + (size_t)t0 * HC, head_norm, head_down, head_up, n);
        if (!I.copy_logits) {
        } else if (T - t_first <= opt.logit_rows)
            CK(cudaMemcpyAsync(I.h_logits, I.logits, (size_t)n * hp.n_vocab * 4, cudaMemcpyDeviceToHost, st));
        else
            CK(cudaMemcpyAsync(I.ext_logits + (size_t)(t0 - t_first) * hp.n_vocab, I.logits,
                               (size_t)n * hp.n_vocab * 4, cudaMemcpyDeviceToHost, st));
    }
    MARK("head");
}

// the last call's logits, all of them on the first card (head may have left the second card's half there)
void Model::set_rough(bool on) {
    im->rough_ok = on;  // (sample() tells the second card)
}
void Model::whole_logits() {
    if (im->drawn) {  // a draft's logits, of which only the best was looked for
        Both both(peer.get(), [](Model& m) { m.whole_logits(); });
        im->want_whole[1] = true;
        head(nullptr, nullptr, head_down, head_up, 1, im->last_V);
        return;
    }
    if (!im->half_n && !im->rough_n) return;
    Both both(peer.get(), [](Model& m) { m.whole_logits(); });
    Impl& I = *im;
    const int V = I.last_V, h = V / 2 / 32 * 32;
    if (I.rough_n) {  // a greedy step of which only the best words were looked for
        if (!opt.link) {
            matvec_rows(output, 0, V, I.rough.x, I.logits, I.rough_n, V, 0, I.st);
            I.rough_n = 0;
            return;
        }
        matvec_rows(output, opt.rank ? h : 0, opt.rank ? V - h : h, I.rough.x, I.logits, I.rough_n, V, 0, I.st);
        I.half_n = I.rough_n, I.rough_n = 0;
    }
    duo_finish(*opt.link, opt.rank, duo_start(*opt.link, opt.rank, I.logits + h, opt.rank ? V - h : 0, I.logits, h, I.st, I.half_n, V), I.st);
    I.half_n = 0;
}

// final hc mixer of n residual rows, then the output head into I.logits
void Model::head(const float* res, const float* norm, const DW& down, const DW& up, int n, int nv) {  // res null: I.mixed is there already (two cards)
    Impl& I = *im;
    cudaStream_t st = I.st;
    const int E = hp.n_embd, HC = hp.hc * E, n_lo = hp.hc_lr;
    ++I.Impl::lg_gen;
    I.rough_n = 0;
    I.half_n = 0;
    I.drawn = false;
    // two cards, a window: each makes the logits of half the vocabulary, and the second sends its half to the first, whose are read
    static const int hsplit = env_int("NEO_DUO_HEAD", 1);
    const bool halves = hsplit && opt.link && n <= Impl::GRAPH_T && I.segs.empty();
    if (opt.rank > 0 && !halves) return;
    if (!res) {
        if (!halves && opt.link) throw std::runtime_error("head: two cards expected");
    } else if (!I.segs.empty()) {
        for (const Seg& s : I.segs) {
            hc_norm(res + (size_t)s.c * HC, norm, I.xn, s.T, E, hp.hc, hp.eps, st);
            if (g_fused_hc) {
                const float* part;
                const int P = matvec_partials(down, I.xn, s.T, &part, st);
                hc_up_mix(up, part, P, n_lo, false, I.xn, I.mixed + (size_t)s.c * E, nullptr, s.T, E, st);
            } else {
                mm(down, I.xn, I.li, s.T, n_lo, st);
                hc_lo(I.li, n_lo, n_lo, hp.hc, false, I.lo, nullptr, s.T, st);
                mm(up, I.lo, I.gate, s.T, HC, st);
                hc_mix(I.xn, I.gate, I.mixed + (size_t)s.c * E, s.T, E, hp.hc, st);
            }
        }
        mmj(I.segs, output, I.mixed, I.logits, n, hp.n_vocab, st);
        return;
    }
    if (res) {
    hc_norm(res, norm, I.xn, n, E, hp.hc, hp.eps, st);
    if (!(n <= 8 && g_fused_hc)) mm(down, I.xn, I.li, n, n_lo, st);
    if (n <= 8 && g_fused_hc) {
        const float* part;
        const int P = matvec_partials(down, I.xn, n, &part, st);
        hc_up_mix(up, part, P, n_lo, false, I.xn, I.mixed, nullptr, n, E, st);
    } else {
        hc_lo(I.li, n_lo, n_lo, hp.hc, false, I.lo, nullptr, n, st);
        mm(up, I.lo, I.gate, n, HC, st);
        hc_mix(I.xn, I.gate, I.mixed, n, E, hp.hc, st);
    }
    }
    static const char* dump_mixed = getenv("NEO_DUMP_MIXED");  // test: append the output matrices' inputs (int: 1 draft, rows; rows of 2,048 floats) of the first card
    if (dump_mixed && !opt.rank) {
        std::vector<float> h((size_t)n * E);
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(h.data(), I.mixed, h.size() * 4, cudaMemcpyDeviceToHost));
        FILE* f = fopen(dump_mixed, "ab");
        const int hd[2] = {nv > 0 && nv < hp.n_vocab, n};
        fwrite(hd, 4, 2, f), fwrite(h.data(), 4, h.size(), f), fclose(f);
    }
    if (halves) {
        const bool part = nv > 0 && nv < hp.n_vocab, ds = part && I.dset_w.d && nv == I.draft_V;
        const int V = part ? nv : hp.n_vocab, h = V / 2 / 32 * 32, a = opt.rank ? h : 0, m = opt.rank ? V - h : h;
        I.last_draft = ds;
        I.last_V = V;
        // a draft: its best word straight away, for the greedy sample() that follows; the logits only if somebody asks (whole_logits)
        static const int one = env_int("NEO_DRAFT_OUT", 1) && !getenv("NEO_DUMP_DRAFT");
        if (one && ds && n == 1 && !I.want_whole[1] && duo_rows_direct(*opt.link, opt.rank)) {
            DuoLink& K = *opt.link;
            const unsigned tag = ++K.best_tag[opt.rank];
            I.h_tok[0] = Impl::NONE;
            unsigned long long* const words = K.inbox[0].load() + DuoLink::IN_BEST + (tag & 1) * DuoLink::PAGE;
            const int d = I.dset_near, dh = d / 2 / 32 * 32;
            I.by_tail = draft_out2(I.dset_w, I.dset2, opt.rank ? dh : 0, opt.rank ? d - dh : dh, opt.rank ? dh : d - dh, I.mixed, words, tag, opt.rank, I.h_tok, I.h_p, st, I.dtail, &output, I.tail_n, d + I.tail_a, I.dd);
            if (I.by_tail || draft_out(I.dset_w, a, m, V - m, I.mixed, words, tag, opt.rank, I.h_tok, I.h_p, st)) {
                I.drawn = true;
                return;
            }
        }
        if (I.want_rough && !part && n <= 8 && !I.lg_whole && I.rough.P && duo_rows_direct(*opt.link, opt.rank)) {  // a greedy step: only its best words. 7 and 8 tokens: in two halves
            DuoLink& K = *opt.link;
            if (!opt.rank)
                for (int i = 0; i < n; ++i) I.h_tok[i] = Impl::NONE;
            bool ok = true;
            for (int f = 0, c = n > 6 ? 4 : n; ok && f < n; f += c) {
                const unsigned tag = ++K.best_tag[opt.rank];
                const size_t at = DuoLink::IN_BEST + (tag & 1) * DuoLink::PAGE;
                ok = rough_best(output, I.rough, I.mixed, std::min(c, n - f), K.inbox[opt.rank].load() + at, K.inbox[1 - opt.rank].load() + at, tag, opt.rank, I.h_tok, st, f);
            }
            if (ok) {
                I.rough_n = n;
                return;
            }
        }
        matvec_rows(ds ? I.dset_w : output, a, m, I.mixed, I.logits, n, V, 0, st);
        static const int lists = env_int("NEO_HEAD_BEST", 1);  // 0: always the second card's whole half
        if (lists && I.best && !I.lg_whole && !I.want_whole[ds]) {
            if (n <= 4 && n * BEST_ROW <= (int)DuoLink::PAGE && duo_rows_direct(*opt.link, opt.rank)) {
                DuoLink& K = *opt.link;
                const unsigned tag = ++K.best_tag[opt.rank];
                const size_t at = DuoLink::IN_BEST + (tag & 1) * DuoLink::PAGE;
                I.best_words = K.inbox[0].load() + at, I.best_tag = tag;
                best_rows(I.logits, n, V, a, m, opt.rank ? nullptr : I.best, st, opt.rank ? I.best_words : nullptr, tag, ds);
                I.half_n = n;
                return;
            }
            I.best_words = nullptr;
            best_rows(I.logits, n, V, a, m, I.best, st);
            duo_finish(*opt.link, opt.rank, duo_start(*opt.link, opt.rank, I.best, opt.rank ? (size_t)n * BEST_ROW : 0, I.best_in, 0, st), st);
            I.half_n = n;
        } else
            duo_finish(*opt.link, opt.rank, duo_start(*opt.link, opt.rank, I.logits + h, opt.rank ? m : 0, I.logits, h, st, n, V), st);
        return;
    }
    if (nv <= 0 || nv >= hp.n_vocab) {
        I.last_draft = false;
        I.last_V = hp.n_vocab;
        if (I.want_rough && res && n <= 8 && !I.lg_whole && I.rough.P) {  // one card, a greedy step: only its best words. More than 4 tokens: in two halves
            for (int i = 0; i < n; ++i) I.h_tok[i] = Impl::NONE;
            bool ok = true;
            for (int f = 0, c = n > 4 ? 4 : n; ok && f < n; f += c) ok = rough_best(output, I.rough, I.mixed, std::min(c, n - f), nullptr, nullptr, ++I.rough_tag, 0, I.h_tok, st, f);
            if (ok) {
                I.rough_n = n;
                return;
            }
        }
        mm(output, I.mixed, I.logits, n, hp.n_vocab, st);
    } else {
        const bool ds = I.dset_w.d && nv == I.draft_V;
        static const int one = env_int("NEO_DRAFT_OUT", 1) && !getenv("NEO_DUMP_DRAFT");
        if (one && ds && n == 1 && !I.want_whole[1] && I.dset2 && !opt.link) {  // one card: a draft's best word straight away
            I.last_draft = ds;
            I.last_V = nv;
            I.h_tok[0] = Impl::NONE;
            I.by_tail = draft_out2(I.dset_w, I.dset2, 0, I.dset_near, 0, I.mixed, I.d2_words, ++I.rough_tag, 0, I.h_tok, I.h_p, st, I.dtail, &output, I.tail_n, I.dset_near, I.dd);
            if (I.by_tail) {
                I.drawn = true;
                return;
            }
        }
        matvec_rows(ds ? I.dset_w : output, 0, nv, I.mixed, I.logits, n, nv, 0, st);
        I.last_draft = ds;
        I.last_V = nv;
    }
}

// the K/V cache of attention layer ai as the kernels see it for T tokens from pos0 on. Streaming: first writes the rows these
// tokens will overwrite in the ring to system memory. Rows below pos0 - 32 are final (drafts reach back at most 16)
KVView Model::kv_view(int ai, int T, int pos0) {
    Impl& I = *im;
    KVView kv = kv_base(ai);
    Impl::Stream& K = I.ks;
    if (!K.on) return kv;
    // never moves back: a window of 16 rows overwrites 16 old rows, whatever part of it is accepted
    K.lo[ai] = std::max(K.lo[ai], (std::max(0, pos0 + T - K.ring) + 3) / 4 * 4);
    // the keys of these tokens may need memory that the caches of ALL layers use: drop those slots first
    const int fit = std::min(K.slots, pool_slots(K.pool_bytes / 256 * 256, K.n_attn, pos0 + T, kvs_block(hp.n_kv)));
    for (int l = 0; l < K.n_attn; ++l)
        if (K.cur[l] > fit) {
            kvs_drop({K.slot_of + (size_t)l * K.blocks, K.blk_of + (size_t)l * K.slots, K.used + (size_t)l * K.slots, 0}, fit, K.cur[l], I.st);
            K.cur[l] = fit;
        }
    if (K.lo[ai] > K.flushed[ai]) write_out(ai, std::max(K.lo[ai], std::min(K.lo[ai] + KV_FLUSH, (pos0 - 32) / 4 * 4)));
    kv.lo = K.lo[ai];
    // the ring has never wrapped: its rows lie as they would without streaming
    static const int flat = env_int("NEO_KV_FLAT", 1);
    if (flat && !kv.lo && pos0 + T <= K.ring) kv.ring = 0;
    return kv;
}

KVView Model::kv_base(int ai) {
    Impl& I = *im;
    KVView kv;
    kv.int8 = opt.kv_int8;
    const int BLK = kvs_block(hp.n_kv);
    kv.half = BLK / 2;
    const size_t layer = (size_t)ai * I.kv_rows * hp.n_kv * I.kv_row_bytes;
    kv.k = (uint8_t*)I.kcache + layer;
    kv.v = (uint8_t*)I.vcache + layer;
    Impl::Stream& K = I.ks;
    if (!K.on) return kv;
    kv.ring = K.ring;
    kv.lo = K.lo[ai];
    kv.slot = K.slot_of + (size_t)ai * K.blocks;
    kv.ck = K.pool + K.pool_bytes / 256 * 256 - (size_t)(ai + 1) * BLK;
    kv.cv = kv.ck + kv.half;
    kv.cstep = -(long)K.n_attn * BLK;
    kv.sk = (uint8_t*)I.iscore;
    kv.sv = kv.sk + (size_t)K.stage * kv.half;
    kv.pages = K.d_pt;
    kv.hstep = (size_t)K.n_attn * BLK;
    kv.hoff = (size_t)ai * BLK;
    return kv;
}

// pages for the first n tokens of the running sequence
void Model::need_pages(int n) {
    Impl::Stream& K = im->ks;
    const size_t want = (size_t)(n + PAGE_TOKENS - 1) / PAGE_TOKENS, had = K.pages.size();
    if (want <= had) return;
    while (K.pages.size() < want) {
        const int id = pstore->get(SlabStore::PAGE, true);
        if (id < 0)
            throw std::runtime_error(fmt("out of system memory for older K/V at %d tokens (%.1f GB held, %.1f GB available)", n,
                                         pstore->used() / 1e9, mem_available() / 1e9));
        K.h_pt[K.pages.size()] = pstore->ptr(id);
        K.pages.push_back(id);
    }
    CK(cudaMemcpyAsync(K.d_pt + had, K.h_pt + had, (want - had) * 8, cudaMemcpyHostToDevice, im->st));
}

// layer ai: rows [flushed, end) and the index keys of those blocks to the pages
void Model::write_out(int ai, int end) {
    Impl::Stream& K = im->ks;
    if (end <= K.flushed[ai]) return;
    need_pages(end);
    const int b0 = K.flushed[ai] / 4, b1 = end / 4;
    kvs_write_out(kv_base(ai), b0, b1, im->st);
    kvs_keys(im->pk + (size_t)ai * pk_group(), im->kst, K.d_pt, page_keys_at(K.n_attn, kvs_block(hp.n_kv)) + (size_t)ai * pk_group(), b0, b1, true, im->st);
    K.flushed[ai] = end;
}

// attention of tokens that select cells outside the ring
// c0: the row of the cell lists and of the results; q0: that of the queries, if another (the draft layer's last token: its list is in row 0)
void Model::kv_attend(const KVView& kv0, int ai, int T, int pos0, const int* dpos, int c0, int q0) {
    if (q0 < 0) q0 = c0;
    Impl& I = *im;
    cudaStream_t st = I.st;
    Impl::Stream& K = I.ks;
    const int top = hp.idx_topk / hp.kpool;
    const float scale = 1.0f / sqrtf((float)hp.head_dim);
    KVView kv = kv0;
    const KvsCache c{K.slot_of + (size_t)ai * K.blocks, K.blk_of + (size_t)ai * K.slots, K.used + (size_t)ai * K.slots, K.cur[ai]};
    const int stamp = ++K.stamp[ai];
    if (T <= 16) {
        const int HH = hp.n_head * hp.head_dim;
        const int* cl = I.cells + (size_t)c0 * I.lmax;
        kvs_fetch(kv, c, cl, I.ncell + c0, T, I.lmax, top, K.mark, ++K.mark_stamp, stamp, K.list, K.cnt, st);
        MARK("a_fetch");
        qsa_attend(I.qatt + (size_t)q0 * HH, kv, I.att_o + (size_t)c0 * HH, I.part, pos0, dpos + 3 * I.max_T, T, hp.n_head, hp.n_kv, scale, st,
                   cl, I.ncell + c0, I.lmax);
        return;
    }
    kv.slot = K.stage_of;
    for (int t1 = 0; t1 < T;) {
        kvs_stage_plan(kv, c, I.cells, T, t1, I.lmax, top, K.stage, K.first, K.stage_of, K.list, K.empties, stamp, K.res, st);
        CK(cudaStreamSynchronize(st));
        const int t2 = K.res[0];
        K.staged += K.res[1];
        if (t2 <= t1) throw std::runtime_error("K/V streaming: no progress");
        MARK("a_fetch");
        qsa_attend(I.qatt, kv, I.att_o, I.part, pos0, dpos + 3 * I.max_T, T, hp.n_head, hp.n_kv, scale, st, I.cells, I.ncell, I.lmax, 0, t1, t2);
        t1 = t2;
    }
}

// The ring holds the rows [lo, end). Going on from pos: cached blocks and written-out rows from pos on are void, and the ring gets back
// the rows before pos that it can hold (from system memory, where everything below lo is), as if the sequence had just reached pos.
void Model::rollback(int pos) {
    {
        Both both(peer.get(), [=](Model& m) { m.rollback1(pos); });
        rollback1(pos);
    }
    give_back();
}
void Model::rollback1(int pos) {
    mtp_flush();
    Impl& I = *im;
    Impl::Stream& K = I.ks;
    if (!K.on) return;
    const int p4 = pos / 4 * 4, a = (std::max(0, pos - K.ring + 4) + 3) / 4 * 4;
    for (int ai = 0; ai < K.n_attn; ++ai) {
        // the block of pos itself may be half old, half new: below lo it comes back whole, its rows from pos on are rewritten
        const int lo = K.lo[ai], top = std::min(lo, (pos + 3) / 4 * 4);
        if (top > a) kvs_read_in(kv_base(ai), a / 4, top / 4, I.st);
        K.lo[ai] = std::min(lo, a);
        K.flushed[ai] = std::min(K.flushed[ai], p4);
        kvs_forget({K.slot_of + (size_t)ai * K.blocks, K.blk_of + (size_t)ai * K.slots, K.used + (size_t)ai * K.slots, K.slots}, p4 / 4, I.st);
    }
    // pages past pos go back; the one pos is in must be this sequence's own
    const size_t np = (size_t)(pos + PAGE_TOKENS - 1) / PAGE_TOKENS;
    const bool copy = pos % PAGE_TOKENS && K.pages.size() >= np && pstore->refs(K.pages[np - 1]) > 1;
    if (K.pages.size() > np || copy) CK(cudaStreamSynchronize(I.st));
    for (; K.pages.size() > np; K.pages.pop_back()) pstore->unref(K.pages.back());
    if (copy) {
        K.pages[np - 1] = own_page(K.pages[np - 1]);
        K.h_pt[np - 1] = pstore->ptr(K.pages[np - 1]);
        CK(cudaMemcpyAsync(K.d_pt + np - 1, K.h_pt + np - 1, 8, cudaMemcpyHostToDevice, I.st));
    }
}

bool Model::can_park() const { return im->ks.on; }

#ifdef NEO_TIMING
void Model::prof_set_T(int T) { im->prof_T = T; }
std::vector<std::pair<std::string, double>> Model::prof_take(int* calls) {
    std::vector<std::pair<std::string, double>> out;
    for (auto& k : im->porder) out.emplace_back(k, im->pacc[k]);
    *calls = im->pcount;
    im->pacc.clear();
    im->porder.clear();
    im->pcount = 0;
    return out;
}
#endif

std::vector<int> Model::park_seq(int pos) {
    Both both(peer.get(), [=](Model& m) { m.park_seq(pos); });
    mtp_flush();
    Impl::Stream& K = im->ks;
    // the last block may be open: its rows so far go out with it, its raw index keys are part of the state snapshot
    for (int ai = 0; ai < K.n_attn; ++ai) write_out(ai, (pos + 3) / 4 * 4);
    CK(cudaStreamSynchronize(im->st));
    std::vector<int> p;
    p.swap(K.pages);
    return p;
}

std::vector<int> Model::share_pages(int pos) {
    Both both(peer.get(), [=](Model& m) { m.share_pages(pos); });
    mtp_flush();
    Impl::Stream& K = im->ks;
    for (int ai = 0; ai < K.n_attn; ++ai) {
        write_out(ai, pos / 4 * 4);
        if (pos % 4 && K.flushed[ai] <= pos / 4 * 4) {  // the open block too, but the sequence will still write it out itself
            need_pages(pos);
            kvs_write_out(kv_base(ai), pos / 4, pos / 4 + 1, im->st);
        }
    }
    CK(cudaStreamSynchronize(im->st));
    const size_t np = (size_t)(pos + PAGE_TOKENS - 1) / PAGE_TOKENS;
    std::vector<int> p(K.pages.begin(), K.pages.begin() + np);
    for (int id : p) pstore->ref(id);
    return p;
}

size_t Model::kv_host_bytes() const { return im->ks.on ? im->ks.host_bytes : 0; }
size_t Model::page_count() const { return im->ks.pages.size(); }

// a private copy of a page that others use too; gives up one reference to the original
int Model::own_page(int id) {
    const int c = pstore->get(SlabStore::PAGE, true);
    if (c < 0) throw std::runtime_error("out of system memory for a conversation's last page");
    memcpy(pstore->ptr(c), pstore->ptr(id), pstore->slab_bytes(SlabStore::PAGE));
    pstore->unref(id);
    return c;
}

void Model::resume_seq(const std::vector<int>& from, int pos, const int* tokens, bool taken) {
    {
        Both both(peer.get(), [&from, pos, tokens, taken](Model& m) { m.resume_seq1(from, pos, tokens, taken); });
        resume_seq1(from, pos, tokens, taken);
    }
    give_back();
}
void Model::resume_seq1(const std::vector<int>& from, int pos, const int* tokens, bool taken) {
    mtp_flush();
    Impl& I = *im;
    Impl::Stream& K = I.ks;
    reset();
    I.history.resize(pos);
    for (int i = 0; i < pos; ++i) I.history[i] = real_tok(tokens[i]);
    const size_t np = (size_t)(pos + PAGE_TOKENS - 1) / PAGE_TOKENS;
    if (from.size() < np) throw std::runtime_error("resume: pages missing");
    for (size_t i = 0; i < np; ++i) {
        int id = from[i];
        pstore->ref(id);
        if (i + 1 == np && pos % PAGE_TOKENS && pstore->refs(id) > (taken ? 2 : 1)) id = own_page(id);  // this sequence will write in it
        K.h_pt[i] = pstore->ptr(id);
        K.pages.push_back(id);
    }
    CK(cudaMemcpyAsync(K.d_pt, K.h_pt, np * 8, cudaMemcpyHostToDevice, I.st));
    const int a = (std::max(0, pos - K.ring + 4) + 3) / 4 * 4;
    for (int ai = 0; ai < K.n_attn; ++ai) {
        kvs_keys(I.pk + (size_t)ai * pk_group(), I.kst, K.d_pt, page_keys_at(K.n_attn, kvs_block(hp.n_kv)) + (size_t)ai * pk_group(), 0, pos / 4, false, I.st);
        kvs_read_in(kv_base(ai), a / 4, (pos + 3) / 4, I.st);
        K.lo[ai] = a;
        K.flushed[ai] = pos / 4 * 4;
        // the caches are empty; those slots whose memory the keys took are gone
        K.cur[ai] = std::min(K.slots, pool_slots(K.pool_bytes / 256 * 256, K.n_attn, pos, kvs_block(hp.n_kv)));
    }
}

// The experts of a prompt chunk with expert streaming. The missing ones (C) take the slots of experts this chunk does not need and, where those
// are too few, of the needed ones with the fewest tokens (A). So: A first, then C is copied in by the copy engine while the others (B)
// are computed, then C. gate and up go before down, each with its own copy, so that two copies hide behind two computations.
// The same tiles, the same kernels and the same sums as without streaming (ffn_layer_t<false>).
void Model::ex_prompt(const Layer& L, int T) {
    Impl& I = *im;
    Experts& X = I.ex;
    cudaStream_t st = I.st;
    const int E = hp.n_embd, NU = hp.n_used, NE = hp.n_expert;
    static const int etiny = std::min(env_int("NEO_ETINY", 8), 8), ebt = env_int("NEO_EBT", 0);
    const bool ec = gemm_c_expert(L.gate_e) && gemm_c_expert(L.up_e) && gemm_c_expert(L.down_e);
    const int MBT = T >= 768 ? (ebt ? ebt : ec ? 64 : 32) : 16;
    const bool mix = etiny > 0 && T * NU <= 32 * 1024 && gemm_small_ok(L.gate_e) && gemm_small_ok(L.up_e) && gemm_small_ok(L.down_e);
    const int moff = mix ? moe_mix_off(T, NU, NE, MBT) : moe_max_tiles(T, NU, NE, MBT);
    if (mix) {
        moe_build_tiles_mixed(I.eid, T, NU, NE, MBT, etiny, I.pairs, I.xrow_tok, I.tiles, I.ntiles, st);
    } else {
        moe_build_tiles(I.eid, T, NU, NE, MBT, I.pairs, I.xrow_tok, I.tiles, I.ntiles, st);
        CK(cudaMemsetAsync(I.ntiles + 1, 0, 4, st));
    }
    const ExPlan p = ex_plan_prompt(X, L.index, I.eid, T * NU, I.tiles, I.ntiles, moff, st);  // waits for the card
    MARK("ex_plan");
    auto gt = [&](const DW& w, const float* x, int ldx, const int* xr, float* y, int ldy, int xn, bool prep, int k) {  // k: A, B or C
        const GTile* tl = X.tiles[k];
        const int* tn = X.nt[k];
        gemm_tiles(w, x, ldx, xr, y, ldy, I.pairs, tl, tn, moff, 0, st, MBT, 1, nullptr, 0, xn, prep);
        if (mix) gemm_tiles(w, x, ldx, xr, y, ldy, I.pairs, tl + moff, tn + 1, NE, 0, st, 8, 1, nullptr, 0, xn, false);
    };
    bool prep = true;
    auto gu = [&](int k) {
        gt(L.gate_e, I.mixed, E, I.xrow_tok, I.eg, hp.n_ff, T, prep, k);
        gt(L.up_e, I.mixed, E, I.xrow_tok, I.eu, hp.n_ff, T, false, k);
        prep = false;
    };
    auto dn = [&](int k) {
        gt(L.down_e, I.eh, hp.n_ff, I.pairs, I.yp, E, T * NU, prep, k);
        prep = false;
    };
    if (p.a) gu(0);
    ex_copy(X, L.index, p, 0, 2, st);
    gu(1);
    if (p.c) ex_wait(X, 0, st), gu(2);
    prep = !silu_mul_prep(I.eg, I.eu, I.eh, T * NU, hp.n_ff, L.down_e, st);
    if (p.a) dn(0);
    ex_copy(X, L.index, p, 2, 3, st);
    dn(1);
    if (p.c) ex_wait(X, 1, st), dn(2);
    moe_combine(I.yp, I.ew, I.moe, T, NU, E, st);
}
void Model::expert_stats(long long* out) {
    for (int i = 0; i < 16; ++i) out[i] = 0;
    if (im->ex.on) CK(cudaMemcpy(out, im->ex.cnt, 128, cudaMemcpyDeviceToHost));
}

Model::KvStats Model::kv_stats() {
    Impl::Stream& K = im->ks;
    if (!K.on) return {0, 0, 0, 0, 0, 0, 0};
    long long c[4];
    CK(cudaMemcpy(c, K.cnt, 32, cudaMemcpyDeviceToHost));
    return {K.ring + 4 * K.cur[0], K.ring, store->pinned(), c[1], c[2], c[3], K.staged};
}

// kv_only: store the tokens' K/V rows and index keys and stop (the MTP catch-up; no query, no output)
// last_only: K/V and index keys for all T tokens, the attention and its output (row 0 of blk_out) for the last one
void Model::attn_layer(const Layer& L, int T, int pos0, bool sparse, bool graph, const int* dpos, bool kv_only, bool last_only) {
    Impl& I = *im;
    cudaStream_t st = I.st;
    if (!dpos) dpos = I.d_pos;
    const int E = hp.n_embd;
    const int ai = L.attn_index;
    MARKF("f_hc_mix");
    const auto own_pre = [&](int c, int n, const int* dp, uint8_t* pk) {
        const size_t KK = (size_t)hp.n_kv * hp.head_dim;
        AttPre a;
        a.qf = I.qf + (size_t)c * L.wq.M, a.kin = I.kk + c * KK, a.vin = I.vv + c * KK, a.qn = L.q_norm, a.kn = L.k_norm, a.dpos = dp, a.max_T = I.max_T, a.n_rot = hp.n_rot, a.eps = hp.eps;
        a.base = hp.rope_base, a.Wi = (const uint16_t*)L.idx_k.d, a.x = I.mixed + (size_t)c * E, a.w = L.idx_k_norm, a.ring = I.ring + (size_t)ai * IDX_RING * hp.idx_dim, a.pk = pk, a.kst = I.kst;
        a.dpos_all = I.d_pos_all, a.max_ctx = opt.max_ctx;
        a.rope = rope_rows(I.h_pos + c, I.max_T, n, hp.n_rot, hp.rope_base, st);
        for (int i = 0; i < 4; ++i) a.sect[i] = hp.rope_sections[i];
        return a;
    };
    // the indexer in one launch: for tokens c .. c + n of the window; keys: their index keys are not made yet
    const auto picks = [&](AttPre& a, int c, int n, const int* dp, uint8_t* pk, bool keys) {
        PickPar k;
        if (keys) k.Wk = (const uint16_t*)L.idx_k.d;
        k.Wq = (const uint16_t*)L.idx_q.d, k.x = I.mixed + (size_t)c * E, k.wk = L.idx_k_norm, k.wq = L.idx_q_norm, k.rope = a.rope, k.ring = I.ring + (size_t)ai * IDX_RING * hp.idx_dim, k.pk = pk, k.kst = I.kst;
        k.dpos = dp, k.dpos_all = I.d_pos_all, k.max_T = I.max_T, k.max_ctx = opt.max_ctx, k.n_rot = hp.n_rot, k.top = hp.idx_topk / hp.kpool, k.eps = hp.eps, k.base = hp.rope_base;
        for (int i = 0; i < 4; ++i) k.sect[i] = hp.rope_sections[i];
        if (n > 4) {  // two groups, each with a list of its own; the second's keys and queries need nothing of the first's attention
            const int g = n / 2;
            PickPar k2 = k;
            a.list = idx_pick(k, g, st), a.split = g;
            k2.x += (size_t)g * E, k2.dpos += g;
            a.list2 = idx_pick(k2, n - g, st, 1), a.Wi = nullptr;
            return;
        }
        a.list = idx_pick(k, n, st), a.Wi = nullptr;
        static const bool check = env_int("NEO_PICK_CHECK", 0);  // tests: against the choice of the seven launches
        if (check) {
            static std::atomic<long> tokens{0}, other{0}, wrong{0};
            const int top = k.top, U = 4 + 4 * top + 64;
            mm(L.idx_q, k.x, I.qidx, n, hp.idx_heads * hp.idx_dim, st);
            const int q0 = I.h_pos[3 * I.max_T + (dp - I.d_pos)];
            idx_select(I.qidx, L.idx_q_norm, pk, I.kst, I.iscore, I.iscore_cap, opt.max_ctx / 4 + 1, I.cells, I.ncell, dp, q0, n, hp.idx_heads, top, I.lmax, hp.eps, hp.rope_base, hp.n_rot, I.max_T, hp.rope_sections, st);
            CK(cudaStreamSynchronize(st));
            std::vector<int> l(U), cl((size_t)n * I.lmax), nc(n);
            CK(cudaMemcpy(l.data(), a.list, U * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(cl.data(), I.cells, cl.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(nc.data(), I.ncell, n * 4, cudaMemcpyDeviceToHost));
            for (int t = 0; t < n; ++t) {
                std::vector<int> x, y;
                for (int i = 0; i < l[0] && 4 + i < U; ++i)
                    if ((unsigned)l[4 + i] >> 27 >> t & 1)
                        for (int j = 0; j < 4; ++j)
                            if ((l[4 + i] & 0x7ffffff) * 4 + j <= q0 + t) x.push_back((l[4 + i] & 0x7ffffff) * 4 + j);
                if (nc[t] < 0) for (int j = 0; j <= q0 + t; ++j) y.push_back(j);
                else y.assign(cl.begin() + (size_t)t * I.lmax, cl.begin() + (size_t)t * I.lmax + nc[t]);
                std::vector<int> d;
                std::set_symmetric_difference(x.begin(), x.end(), y.begin(), y.end(), std::back_inserter(d));
                const long a1 = ++tokens, b1 = other += (long)d.size() / 8, w1 = wrong += x.size() != y.size() || !std::is_sorted(x.begin(), x.end());
                if (a1 % 500 == 0) fprintf(stderr, "neo: choices checked %ld, other blocks %ld, wrong numbers %ld (the last: %zu cells, %d in the list)\n", a1, b1, w1, x.size(), l[0]);
            }
        }
    };
    const auto pick_fits = [&](int n, int p0) { return hp.kpool == 4 && idx_pick_fits(n, p0, hp.idx_heads, hp.idx_dim, hp.idx_topk / hp.kpool, hp.n_rot, L.idx_k, L.idx_q); };
    // a step several conversations share: the matrices for all columns, the rest for each conversation's own
    const std::vector<Seg>& segs = I.segs;
    if (!segs.empty()) {
        const int HH = hp.n_head * hp.head_dim, KK = hp.n_kv * hp.head_dim, ID = hp.idx_dim, nvmax = opt.max_ctx / 4 + 1;
        if (!I.qkv_in) {
            mmj(segs, L.wq, I.mixed, I.qf, T, (int)L.wq.M, st);
            mmj(segs, L.wk, I.mixed, I.kk, T, (int)L.wk.M, st);
            mmj(segs, L.wv, I.mixed, I.vv, T, (int)L.wv.M, st);
        }
        MARK("a_qkv");
        // a conversation's own launches are those it has alone: att_pre up to 8 tokens, whose index keys are summed in another order than the matrix for all columns;
        // two linked cards: att_out too, each with its rows for the other card
        const bool lone = !neo::scratch().exact || fast_exact(), mine = opt.link && fast_exact();
        bool wide = !lone;
        for (const Seg& s : segs) wide |= s.T > 8;
        if (wide) mmj(segs, L.idx_k, I.mixed, I.kraw, T, ID, st);
        auto is_sparse = [&](const Seg& s) { return (s.pos0 + s.T) / hp.kpool > hp.idx_topk / hp.kpool && !g_dense_attn; };
        // the K and V rows lie in xn, which the attention sums may use: every conversation's go into its cache first
        std::vector<KVView> kvs;
        // Each one's launches as alone (attn_layer below). With this card's rows in the mail no sum is written over xn, so one that makes its cache's rows later finds them there
        std::vector<AttPre> pres(segs.size());
        bool own = mine && !wide && I.mail_on, any = false;
        for (const Seg& s : segs) use_seq(s.seq), kvs.push_back(kv_view(ai, s.T, s.pos0)), own &= !kvs.back().lo;
        for (size_t i = 0; i < segs.size(); ++i) {
            const Seg& s = segs[i];
            const bool sp = is_sparse(s);
            use_seq(s.seq);
            if (own && (!sp || pick_fits(s.T, s.pos0)) && att_one_fits(s.T, s.pos0, kvs[i], hp.n_head, hp.n_kv, hp.n_rot, L.wo, L.idx_k))
                pres[i] = own_pre(s.c, s.T, I.d_pos + s.c, I.pk + (size_t)ai * (I.ks.on ? pk_group() : pk_layer(opt.max_ctx)));
            any |= sp && !pres[i].rope;
        }
        if (any) mmj(segs, L.idx_q, I.mixed, I.qidx, T, hp.idx_heads * ID, st);
        for (size_t i = 0; i < segs.size(); ++i) {
            if (pres[i].rope) continue;
            const Seg& s = segs[i];
            use_seq(s.seq);
            const int* dp = I.d_pos + s.c;
            uint8_t* pk = I.pk + (size_t)ai * (I.ks.on ? pk_group() : pk_layer(opt.max_ctx));
            if (lone && att_pre(I.qf + (size_t)s.c * L.wq.M, I.kk + (size_t)s.c * KK, I.vv + (size_t)s.c * KK, L.q_norm, L.k_norm, I.qatt + (size_t)s.c * HH, kvs[i], dp, s.T, hp.n_head, hp.n_kv,
                                hp.eps, hp.rope_base, hp.n_rot, I.max_T, hp.rope_sections, L.idx_k, I.mixed + (size_t)s.c * E, I.ring + (size_t)ai * IDX_RING * ID, pk, I.kst, L.idx_k_norm, I.d_pos_all,
                                opt.max_ctx, st))
                continue;
            if (!wide) mm(L.idx_k, I.mixed + (size_t)s.c * E, I.kraw + (size_t)s.c * ID, s.T, ID, st);
            qsa_prep(I.qf + (size_t)s.c * L.wq.M, I.kk + (size_t)s.c * KK, I.vv + (size_t)s.c * KK, L.q_norm, L.k_norm, I.qatt + (size_t)s.c * HH,
                     kvs[i], dp, s.T, hp.n_head, hp.n_kv, hp.eps, hp.rope_base, hp.n_rot, I.max_T, hp.rope_sections, st);
            idx_pool(I.kraw + (size_t)s.c * ID, I.ring + (size_t)ai * IDX_RING * ID, pk, I.kst, L.idx_k_norm, dp, s.T, hp.eps, hp.rope_base, hp.n_rot,
                     I.max_T, I.d_pos_all, opt.max_ctx, hp.rope_sections, st);
        }
        MARK("a_prep");
        std::vector<char> sent(segs.size(), 0);
        for (size_t i = 0; i < segs.size(); ++i) {
            const Seg& s = segs[i];
            use_seq(s.seq);
            const int* dp = I.d_pos + s.c;
            const bool sp = is_sparse(s);
            int* cl = I.cells + (size_t)s.c * I.lmax;
            // the table of angles is a ring: another conversation of this step, some multiple of its length away, may have taken these rows since
            if (pres[i].rope) rope_rows(I.h_pos + s.c, I.max_T, s.T, hp.n_rot, hp.rope_base, st);
            if (sp && pres[i].rope) picks(pres[i], s.c, s.T, dp, I.pk + (size_t)ai * (I.ks.on ? pk_group() : pk_layer(opt.max_ctx)), true);
            else if (sp) {
                const uint8_t* pk = I.pk + (size_t)ai * (I.ks.on ? pk_group() : pk_layer(opt.max_ctx));
                idx_select(I.qidx + (size_t)s.c * hp.idx_heads * ID, L.idx_q_norm, pk, I.kst, I.iscore, I.iscore_cap, nvmax, cl, I.ncell + s.c, dp,
                           s.pos0, s.T, hp.idx_heads, hp.idx_topk / hp.kpool, I.lmax, hp.eps, hp.rope_base, hp.n_rot, I.max_T,
                           hp.rope_sections, st);
                MARK("a_select");
            }
            if (sp && kvs[i].lo > 0)
                kv_attend(kvs[i], ai, s.T, s.pos0, dp, s.c);
            else {
                AttGate ag{I.qf + (size_t)s.c * L.wq.M, &L.wo};
                if (mine && I.mail_on) ag.y = I.blk_out + (size_t)s.c * E, ag.mail = mail_row(I.mail.mine, I.mail.tag, s.c), ag.tag = I.mail.tag, ag.err = I.mail.err;
                if (pres[i].rope) ag.pre = &pres[i];
                const bool lists = sp && !pres[i].rope;
                qsa_attend(I.qatt + (size_t)s.c * HH, kvs[i], I.att_o + (size_t)s.c * HH, I.part, s.pos0, dp + 3 * I.max_T, s.T, hp.n_head, hp.n_kv,
                           1.0f / sqrtf((float)hp.head_dim), st, lists ? cl : nullptr, lists ? I.ncell + s.c : nullptr, I.lmax, 0, 0, 0, -1, ag.mail ? &ag : nullptr);
                sent[i] = ag.sent;
            }
            MARK("a_attend");
        }
        if (std::count(sent.begin(), sent.end(), 0) == (long)segs.size()) {
            gate_sigmoid_mul(I.att_o, I.qf, T, hp.n_head, hp.head_dim, st);
            mmj(segs, L.wo, I.att_o, I.blk_out, T, E, st);
            return;
        }
        for (size_t i = 0; i < segs.size(); ++i) {
            const Seg& s = segs[i];
            if (sent[i]) continue;
            gate_sigmoid_mul(I.att_o + (size_t)s.c * HH, I.qf + (size_t)s.c * L.wq.M, s.T, hp.n_head, hp.head_dim, st);
            mm(L.wo, I.att_o + (size_t)s.c * HH, I.blk_out + (size_t)s.c * E, s.T, E, st);
            DuoMail d = I.mail;
            d.mine = mail_row(d.mine, d.tag, s.c);
            duo_send(d, I.blk_out + (size_t)s.c * E, s.T, st);
        }
        I.mail_armed = true, neo::scratch().mail = nullptr;
        return;
    }
    if (I.qkv_in) {
    } else if (I.half) I.half->in([&](int a, int n) { mm(L.wq, I.mixed + (size_t)a * E, I.qf + (size_t)a * L.wq.M, n, (int)L.wq.M, st); });
    else if (!kv_only) mm(L.wq, I.mixed, I.qf, T, (int)L.wq.M, st);
    MARKF("f_wq");
     // kv_only: qsa_prep's query output is not used
    if (!I.qkv_in) {
    mm(L.wk, I.mixed, I.kk, T, (int)L.wk.M, st);
    mm(L.wv, I.mixed, I.vv, T, (int)L.wv.M, st, 0, true);
    }
    MARK("a_qkv");
    const KVView kv = kv_view(ai, T, pos0);
    static const int by8 = env_int("NEO_ATTN_PREP8", 1);
    if (kv_only && by8 && T >= 17) stale(I.qatt, (size_t)T * hp.n_head * hp.head_dim * 4, st);
    // indexer: pool the blocks this chunk completes; select blocks once a token sees more than the budget
    const int ID = hp.idx_dim;
    const int nvmax = opt.max_ctx / 4 + 1;
    uint8_t* pk = I.pk + (size_t)ai * (I.ks.on ? pk_group() : pk_layer(opt.max_ctx));
    AttPre pre;
    // two linked cards, a short window: the attention's launch makes its queries and the cache's rows itself
    const bool one = !graph && !I.half && !kv_only && (!last_only || T == 1) && (!sparse || pick_fits(T, pos0)) && kv.lo == 0 && opt.link && I.mail_on && att_one_fits(T, pos0, kv, hp.n_head, hp.n_kv, hp.n_rot, L.wo, L.idx_k);
    if (one) pre = own_pre(0, T, dpos, pk);
    if (pre.rope && sparse) picks(pre, 0, T, dpos, pk, true);
    if (!pre.rope && (graph || I.half || !att_pre(I.qf, I.kk, I.vv, L.q_norm, L.k_norm, I.qatt, kv, dpos, T, hp.n_head, hp.n_kv, hp.eps, hp.rope_base, hp.n_rot, I.max_T, hp.rope_sections, L.idx_k, I.mixed,
                                    I.ring + (size_t)ai * IDX_RING * ID, pk, I.kst, L.idx_k_norm, I.d_pos_all, opt.max_ctx, st))) {
    qsa_prep(I.qf, I.kk, I.vv, L.q_norm, L.k_norm, kv_only && by8 && T >= 17 && kv.int8 ? nullptr : I.qatt, kv, dpos, T, hp.n_head, hp.n_kv, hp.eps, hp.rope_base,
             hp.n_rot, I.max_T, hp.rope_sections, st);
    MARK("a_prep");
    MARKF("f_a_prep");
    mm(L.idx_k, I.mixed, I.kraw, T, ID, st);
    MARKF("f_idx_k");
    idx_pool(I.kraw, I.ring + (size_t)ai * IDX_RING * ID, pk, I.kst, L.idx_k_norm, dpos, T, hp.eps, hp.rope_base, hp.n_rot,
             I.max_T, I.d_pos_all, opt.max_ctx, hp.rope_sections, st);
    MARK("a_idxpool");
    }
    if (kv_only) return;
    static const int sel_split = env_int("NEO_DUO_SEL", 1);
    if (I.half && sel_split && sparse && kv.lo == 0 && kv.int8) {  // each card selects for its own rows, and attends for them while the lists travel
        DuoHalf& H = *I.half;
        const int a = H.own.a, n = H.own.n;
        mm(L.idx_q, I.mixed + (size_t)a * E, I.qidx + (size_t)a * hp.idx_heads * ID, n, hp.idx_heads * ID, st);
        MARKF("f_idx_q");
        idx_select(I.qidx + (size_t)a * hp.idx_heads * ID, L.idx_q_norm, pk, I.kst, I.iscore, I.iscore_cap, nvmax, I.cells + (size_t)a * I.lmax,
                   I.ncell + a, dpos + a, pos0 + a, n, hp.idx_heads, hp.idx_topk / hp.kpool, I.lmax, hp.eps, hp.rope_base, hp.n_rot, I.max_T,
                   hp.rope_sections, st);
        const unsigned c0 = H.start(I.cells, I.lmax), c1 = H.start(I.ncell, 1);
        MARK("a_select");
        AttGate ag{I.qf, &L.wo};
        H.cut(DuoHalf::HALVES);
        const bool all = H.least() >= g_gemm_min;  // the output matrix reads fp16 rows in every piece
        for (int k = 0; k < 2; ++k) {
            const DuoHalf::Rows& r = k ? H.oth : H.own;
            if (k) H.finish(c0), H.finish(c1);
            qsa_attend(I.qatt, kv, I.att_o, I.part, pos0, dpos + 3 * I.max_T, T, hp.n_head, hp.n_kv, 1.0f / sqrtf((float)hp.head_dim), st, I.cells,
                       I.ncell, I.lmax, 0, r.a, r.a + r.n, k, all ? &ag : nullptr);
        }
        MARK("a_attend");
        if (!ag.done) gate_sigmoid_mul(I.att_o, I.qf, T, hp.n_head, hp.head_dim, st);
        H.out(I.blk_out, [&](int a, int n) { mm(L.wo, I.att_o + (size_t)a * L.wo.K, I.blk_out + (size_t)a * E, n, E, st); });
        return;
    }
    // from here on the tokens [o, o + T) only
    const int o = last_only ? T - 1 : 0;
    T -= o, pos0 += o, dpos += o;
    float *const mixed = I.mixed + (size_t)o * E, *const qatt = I.qatt + (size_t)o * hp.n_head * hp.head_dim, *const qf = I.qf + (size_t)o * L.wq.M;
    if (sparse && !pre.rope && last_only && o > 0 && kv.lo == 0 && opt.link && I.mail_on && !graph && !I.half && pick_fits(T, pos0) && att_one_fits(T, pos0, kv, hp.n_head, hp.n_kv, hp.n_rot, L.wo, L.idx_k)) {
        // the draft layer behind accepted drafts: att_pre has made all tokens' rows, the last one attends
        pre = own_pre(o, T, dpos, pk);
        if (pre.rope) picks(pre, o, T, dpos, pk, false), pre.made = true;
    }
    if (sparse && !pre.list) {
        mm(L.idx_q, mixed, I.qidx, T, hp.idx_heads * ID, st);
        MARKF("f_idx_q");
        idx_select(I.qidx, L.idx_q_norm, pk, I.kst, I.iscore, I.iscore_cap, nvmax, I.cells, I.ncell, dpos, graph ? -1 : pos0, T, hp.idx_heads,
                   hp.idx_topk / hp.kpool, I.lmax, hp.eps, hp.rope_base, hp.n_rot, I.max_T, hp.rope_sections, st);
        MARK("a_select");
        // test: append the block selections (first cell of each block) of the calls from position NEO_DUMP_FROM on to FILE.<layer>
        static const char* dump = getenv("NEO_DUMP_CELLS");
        static const int dump_l = env_int("NEO_DUMP_LAYER", -1), dump_from = env_int("NEO_DUMP_FROM", 0);  // layer -1: all
        if (dump && (ai == dump_l || dump_l < 0) && pos0 >= dump_from) {
            const int nb = hp.idx_topk / hp.kpool;
            std::vector<int> nc(T), cl((size_t)T * I.lmax), bl((size_t)T * nb);
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(nc.data(), I.ncell, T * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(cl.data(), I.cells, cl.size() * 4, cudaMemcpyDeviceToHost));
            for (int t = 0; t < T; ++t)
                for (int i = 0; i < nb; ++i) bl[(size_t)t * nb + i] = nc[t] < 0 ? -1 : cl[(size_t)t * I.lmax + 4 * i] / 4;
            FILE* f = fopen(fmt("%s.%d", dump, ai).c_str(), "ab");
            const int hdr[2] = {T, pos0};
            fwrite(hdr, 4, 2, f);
            fwrite(bl.data(), 4, bl.size(), f);
            fclose(f);
        }
    }
    AttGate ag{qf, &L.wo};
    if (pre.rope) ag.pre = &pre;
    if (I.half) I.half->cut(DuoHalf::HALVES);
    else if (I.mail_on && !graph) ag.y = I.blk_out, ag.mail = I.mail.mine, ag.tag = I.mail.tag, ag.err = I.mail.err;
    const bool all = !I.half || I.half->least() >= g_gemm_min;
    if (sparse && kv.lo > 0)
        last_only ? kv_attend(kv, ai, T, pos0, dpos, 0, o) : kv_attend(kv, ai, T, pos0, dpos);
    else
        // The K and V rows on their way into the cache lie at the front of the sums' memory (xn). A launch that makes the cache's rows itself reads them there, and with 4 tokens and more a second
        // one does so after the first has written its sums: these go behind the rows then. (Until 31 Dec 2026 they did not: from the third token on K and V were rubbish at 4 tokens, KL .23 for .015)
        qsa_attend(qatt, kv, I.att_o, pre.rope && I.part == I.kk ? I.vv + 16 * hp.n_kv * hp.head_dim : I.part, pos0, dpos + 3 * I.max_T, T, hp.n_head, hp.n_kv, 1.0f / sqrtf((float)hp.head_dim), st,
               sparse && !pre.list ? I.cells : nullptr, sparse && !pre.list ? I.ncell : nullptr, I.lmax, graph ? Impl::GRAPH_NCH : 0, 0, 0, -1, all ? &ag : nullptr);
    MARK("a_attend");
    if (ag.sent) {
        I.mail_armed = true, neo::scratch().mail = nullptr;
        return;
    }
    if (!ag.done) gate_sigmoid_mul(I.att_o, qf, T, hp.n_head, hp.head_dim, st);
    MARKF("f_att_gate");
    if (I.half) I.half->out(I.blk_out, [&](int a, int n) { mm(L.wo, I.att_o + (size_t)a * L.wo.K, I.blk_out + (size_t)a * E, n, E, st); });
    else I.mail_arm(T), mm(L.wo, I.att_o, I.blk_out, T, E, st);
}

// The expert matrices of a model that streams them: to system memory as the kernels read them, by way of the card (whose slots
// serve as the scratch), and the first experts into the slots.
void Model::load_experts(const std::vector<const GTensor*>& up, std::map<std::string, const uint8_t*>& dev, std::map<std::string, uint32_t>& ls_t, int n_all) {
    Impl& I = *im;
    Experts& X = I.ex;
    const double t0 = now_s();
    std::vector<const GTensor*> ts;
    size_t bytes = 0;
    for (auto* t : up)
        if (t->name.find("_exps.weight") != std::string::npos) ts.push_back(t), bytes += (t->nbytes + 4095) / 4096 * 4096;
    X.host = host_experts(I.file, bytes);
    X.layers = n_all;
    X.L.assign(n_all, {});
    size_t off = 0;
    for (auto* t : ts) {
        const int il = atoi(t->name.c_str() + 4), k = t->name.find("ffn_gate_") != std::string::npos ? 0 : t->name.find("ffn_up_") != std::string::npos ? 1 : 2;
        const size_t eb = t->nbytes / EX_N;
        if (t->ne[2] != EX_N || eb % 16) throw std::runtime_error("expert streaming: unexpected shape of " + t->name);
        uint8_t* dst = I.arena + I.arena_used;
        I.arena_used += (X.slots * eb + 255) / 256 * 256;
        HostExperts::Mat& M = X.host->mats[t->name];
        uint8_t* h = X.host->p + off;
        if (!M.filled) {
            M.off = off, M.eb = eb, M.type = t->type;
            const bool gu = k < 2;
            std::vector<uint8_t> m;
            for (int e0 = 0; e0 < EX_N; e0 += X.slots) {
                const int n = std::min(X.slots, EX_N - e0);
                const uint8_t* src = t->data + e0 * eb;
                if (t->iq1s) {
                    m.resize(n * eb);
                    iq1s_to_m(t->iq1s + e0 * eb / 56 * 50, m.data(), n * eb / 56);
                    src = m.data();
                }
                memcpy(h + e0 * eb, src, n * eb);  // pinned: the copy to the card is at full speed from there
                CK(cudaMemcpyAsync(dst, h + e0 * eb, n * eb, cudaMemcpyHostToDevice, I.st));
                uint32_t ty = t->type;
                const int64_t rows = t->ne[1] * n;
                if (!env_int("NEO_MOE_GROUPED", 0) && t->ne[0] == (gu ? 2048 : 512)) {
                    if (ty == T_IQ3_S && env_int("NEO_I3L", 1)) ty = i3l_repack(dst, t->ne[0], rows, I.st);
                    else if (d2l_of(ty) && env_int("NEO_D2L", 1)) ty = d2l_repack(ty, dst, t->ne[0], rows, I.st);
                }
                if (env_int("NEO_GEMM_H2", 1)) {
                    DW w = to_dw(*t, dst);
                    w.type = ty, w.E = n;
                    CK(cudaStreamSynchronize(I.st));  // the check runs on the default stream: the matrix has to be there (a repack waits, not every type has one)
                    gemm_h2_check(w, t->name.c_str());
                }
                CK(cudaMemcpyAsync(h + e0 * eb, dst, n * eb, cudaMemcpyDeviceToHost, I.st));
                CK(cudaStreamSynchronize(I.st));
                M.type = ty;
            }
            M.filled = true;
        } else if (M.eb != eb || M.off != off) {
            throw std::runtime_error("expert streaming: the shared copy is of another file");
        }
        CK(cudaMemcpyAsync(dst, h, X.slots * eb, cudaMemcpyHostToDevice, I.st));
        off += (t->nbytes + 4095) / 4096 * 4096;
        dev[t->name] = dst;
        if (M.type != t->type) ls_t[t->name] = M.type;
        X.L[il].host[k] = h, X.L[il].dev[k] = dst, X.L[il].eb[k] = eb;
    }
    CK(cudaStreamSynchronize(I.st));
    fprintf(stderr, "neo: %zu expert matrices (%.2f GB) in system memory, every row checked (%.1f s)%c", ts.size(), bytes / 1e9, now_s() - t0, 10);
}

void Model::ffn_layer(const Layer& L, int T) { im->ex.on ? ffn_layer_t<true>(L, T) : ffn_layer_t<false>(L, T); }

template <bool X>  // X: experts are streamed
void Model::ffn_layer_t(const Layer& L, int T) {
    Impl& I = *im;
    cudaStream_t st = I.st;
    const int E = hp.n_embd;
    float* sho = I.sh_o;
    std::function<void()> own_shared;  // two cards: what is left of the shared expert for this card's rows, done while the experts' sums travel
    const bool srf = T < g_gemm_min && g_fused_shared && shared_router_fusable(L.gate_sh, L.up_sh, L.down_sh, L.router);
    bool& with = neo::scratch().rjoin.done;  // it came with the mixer
    const bool routed = with || (srf && opt.link && route(L.gate_sh, L.up_sh, L.sh_gate, L.router, I.mixed, I.sh_h, I.sg, I.eid, I.ew, T, st));
    with = false;
    if (routed) {
    } else if (srf)
        shared_gu_router(L.gate_sh, L.up_sh, L.sh_gate, L.router, I.mixed, I.sh_h, I.sg, I.rlog, T, st);
    else if (I.half) {  // the shared expert too, before the others: its rows lie behind theirs
        // eg, eu and eh are laid out for the largest step, not for this one
        float* const s0 = I.qkvz + std::max((size_t)3 * I.max_T * hp.n_used * hp.n_ff, (size_t)T * E * hp.hc);
        const int F = hp.n_ff_sh;
        sho = s0 + (size_t)2 * T * F;
        unsigned rt[2] = {};
        DW sgw;
        sgw.type = T_F32, sgw.K = E, sgw.M = 1, sgw.d = (const uint8_t*)L.sh_gate, sgw.row_bytes = (size_t)E * 4;
        I.half->in([&](int a, int n) {
            const float* x = I.mixed + (size_t)a * E;
            float *sg = s0 + (size_t)a * F, *su = sg + (size_t)T * F, *sh = I.sh_h + (size_t)a * F;
            if (a == I.half->own.a) {  // the routing of the other rows comes from the other card
                mm(L.router, x, I.rlog + (size_t)a * hp.n_expert, n, hp.n_expert, st);
                router_topk(I.rlog + (size_t)a * hp.n_expert, I.eid + (size_t)a * hp.n_used, I.ew + (size_t)a * hp.n_used, n, hp.n_expert, hp.n_used, st);
                rt[0] = I.half->start(I.eid, hp.n_used), rt[1] = I.half->start(I.ew, hp.n_used);
            }
            mm(L.gate_sh, x, sg, n, F, st);
            mm(L.up_sh, x, su, n, F, st, 0, true);
            silu_mul(sg, su, sh, n * F, st);
            auto rest = [=, &I, &L] {
                mm(L.down_sh, sh, sho + (size_t)a * E, n, E, st);
                mm(sgw, x, I.sg + a, n, 1, st);
            };
            static const int late = env_int("NEO_DUO_LATE", 1);  // 0: before the experts, with the rest
            if (late && a == I.half->own.a && T >= 4096) own_shared = rest;
            else rest();
        });
        I.half->finish(rt[0]), I.half->finish(rt[1]);
        MARKF("f_router_shared");
    } else
        { MARKF("f_hc_mix"); mm(L.router, I.mixed, I.rlog, T, hp.n_expert, st); MARKF("f_router_mm"); }
    if (!I.half && !routed) router_topk(I.rlog, I.eid, I.ew, T, hp.n_expert, hp.n_used, st);
    MARK("router");
    static const char* dump_eid = getenv("NEO_DUMP_EIDS");  // test: append each prompt chunk's expert ids to a file
    static const int dump_min = env_int("NEO_DUMP_EIDS_MIN", g_gemm_min);
    if (dump_eid && T >= dump_min && !opt.rank) {
        std::vector<int> ids((size_t)T * hp.n_used);
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(ids.data(), I.eid, ids.size() * 4, cudaMemcpyDeviceToHost));
        FILE* f = fopen(dump_eid, "ab");
        const int hdr[2] = {T, hp.n_used};
        fwrite(hdr, 4, 2, f);
        fwrite(ids.data(), 4, ids.size(), f);
        fclose(f);
    }
    if (X && T >= g_gemm_min) {
        ex_prompt(L, T);
    } else if (T >= g_gemm_min) {
        // tokens grouped by expert, 64-token tiles
        // about T*8/256 tokens per expert: 32-token tiles once that reaches ~24, else 16
        // NEO_ETINY=n (<= 8): an expert's last tile of at most n tokens goes to k_gemmS (gemms.cuh), the rest to k_gemmN
        static const int etiny = std::min(env_int("NEO_ETINY", 8), 8);
        static const int ebt_env = env_int("NEO_EBT_MIN", 0);
        const int ebt_min = ebt_env ? ebt_env : opt.link ? 17 : 768;
        static const int ebt = env_int("NEO_EBT", 0);  // test: expert tile width from 768 tokens on (0: 32)
        // k_gemmC (NEO_GN_CE) takes tiles of 64 and computes only the token columns a tile fills
        const bool ec = gemm_c_expert(L.gate_e) && gemm_c_expert(L.up_e) && gemm_c_expert(L.down_e);
        const int NU = hp.n_used, MBT = T >= ebt_min ? (ebt ? ebt : ec ? 64 : 32) : 16, mt = moe_max_tiles(T, NU, hp.n_expert, MBT);
        if (etiny > 0 && T * NU <= 32 * 1024 && gemm_small_ok(L.gate_e) && gemm_small_ok(L.up_e) && gemm_small_ok(L.down_e)) {
            const int moff = moe_mix_off(T, NU, hp.n_expert, MBT);
            moe_build_tiles_mixed(I.eid, T, NU, hp.n_expert, MBT, etiny, I.pairs, I.xrow_tok, I.tiles, I.ntiles, st);
            MARKF("f_e_tiles");
            static const int sfirst = env_int("NEO_SMALL_FIRST", 0);  // test: the tiny tiles before the others
            auto gt = [&](const DW& w, const float* x, int ldx, const int* xr, float* y, int ldy, int xn, bool prep) {
                if (sfirst) {
                    gemm_tiles(w, x, ldx, xr, y, ldy, I.pairs, I.tiles + moff, I.ntiles + 1, hp.n_expert, 0, st, 8, 1,
                               nullptr, 0, xn, prep);
                    MARKF("f_e_small");
                    gemm_tiles(w, x, ldx, xr, y, ldy, I.pairs, I.tiles, I.ntiles, moff, 0, st, MBT, 1, nullptr, 0, xn, false);
                    return;
                }
                gemm_tiles(w, x, ldx, xr, y, ldy, I.pairs, I.tiles, I.ntiles, moff, 0, st, MBT, 1, nullptr, 0, xn, prep);
                MARKF("f_e_main");
                gemm_tiles(w, x, ldx, xr, y, ldy, I.pairs, I.tiles + moff, I.ntiles + 1, hp.n_expert, 0, st, 8, 1,
                           nullptr, 0, xn, false);
            };
            gt(L.gate_e, I.mixed, E, I.xrow_tok, I.eg, hp.n_ff, T, true);
            MARKF("f_e_gate");
            gt(L.up_e, I.mixed, E, I.xrow_tok, I.eu, hp.n_ff, T, false);  // the gate's activations
            MARKF("f_e_up");
            const bool sp = silu_mul_prep(I.eg, I.eu, I.eh, T * NU, hp.n_ff, L.down_e, st);
            MARKF("f_e_silu");
            gt(L.down_e, I.eh, hp.n_ff, I.pairs, I.yp, E, T * NU, !sp);
            MARKF("f_e_down");
        } else {
            moe_build_tiles(I.eid, T, NU, hp.n_expert, MBT, I.pairs, I.xrow_tok, I.tiles, I.ntiles, st);
            gemm_tiles(L.gate_e, I.mixed, E, I.xrow_tok, I.eg, hp.n_ff, I.pairs, I.tiles, I.ntiles, mt, 0, st, MBT, 1, nullptr, 0, T);
            MARKF("f_e_gate");
            gemm_tiles(L.up_e, I.mixed, E, I.xrow_tok, I.eu, hp.n_ff, I.pairs, I.tiles, I.ntiles, mt, 0, st, MBT, 1, nullptr, 0, T,
                       false);
            MARKF("f_e_up");
            const bool sp = silu_mul_prep(I.eg, I.eu, I.eh, T * NU, hp.n_ff, L.down_e, st);
            gemm_tiles(L.down_e, I.eh, hp.n_ff, I.pairs, I.yp, E, I.pairs, I.tiles, I.ntiles, mt, 0, st, MBT, 1, nullptr, 0, T * NU, !sp);
        }
        MARKF("f_e_pre_comb");
        if (I.half) {
            I.half->out(I.moe, [&](int a, int n) {
                if (own_shared && a == I.half->own.a) own_shared();
                if (NU == 8) return moe_combine_shared(I.yp + (size_t)a * NU * E, I.ew + (size_t)a * NU, sho + (size_t)a * E, I.sg + a, I.moe + (size_t)a * E, n, E, st);
                moe_combine(I.yp + (size_t)a * NU * E, I.ew + (size_t)a * NU, I.moe + (size_t)a * E, n, NU, E, st);
                ffn_combine(I.moe + (size_t)a * E, sho + (size_t)a * E, I.sg + a, n, E, st);
            });
            return;
        }
        moe_combine(I.yp, I.ew, I.moe, T, NU, E, st);
        MARKF("f_e_comb");
    } else if (!X && T >= 2 && g_moe_grouped && !moe_halves(L.gate_e, L.down_e)) {
        // a window: tokens grouped by expert, each expert read once
        const int NU = hp.n_used, mt = std::min(hp.n_expert, T * NU);
        moe_build_tiles(I.eid, T, NU, hp.n_expert, 16, I.pairs, I.xrow_tok, I.tiles, I.ntiles, st);
        moe_gate_up_g(L.gate_e, L.up_e, I.mixed, I.pairs, I.xrow_tok, I.tiles, I.ntiles, mt, I.eg, I.eu, st);
        silu_mul(I.eg, I.eu, I.eh, T * NU * hp.n_ff, st);
        moe_down_g(L.down_e, I.eh, I.pairs, I.tiles, I.ntiles, mt, I.yp, st);
        moe_combine(I.yp, I.ew, I.moe, T, NU, E, st);
    } else {
        const int NU = hp.n_used;
        const int* id = I.eid;
        if constexpr (X) {
            ex_load(I.ex, L.index, I.eid, T * NU, I.ex.ids, st);
            id = I.ex.ids;
            MARK("ex_load");
        }
        if (srf && !X && (T > 4 || (T > 1 && neo::scratch().exact))) {  // several slots: every size the same program, or a token's bits change with the step's size
            I.mail_arm(T);
            if (experts_one(L.gate_e, L.up_e, L.down_e, L.down_sh, I.mixed, id, I.ew, I.sh_h, I.sg, I.moe, T, NU, st)) return;
        }
        if (!X && moe_window_ok(L.gate_e, L.up_e, L.down_e, T, NU)) {
            moe_window(L.gate_e, L.up_e, L.down_e, I.mixed, id, I.eh, I.yp, T, I.pairs, I.tiles, I.ntiles, st);
            moe_combine(I.yp, I.ew, I.moe, T, NU, E, st);
        } else {
            if (srf && !X) {  // all experts, the shared one's down and the rows for the other card in one launch
                I.mail_arm(T);
                if (experts_one(L.gate_e, L.up_e, L.down_e, L.down_sh, I.mixed, id, I.ew, I.sh_h, I.sg, I.moe, T, NU, st)) return;
                if (opt.link && experts_half(L.gate_e, L.up_e, L.down_e, L.down_sh, I.mixed, id, I.ew, I.sh_h, I.sg, I.moe, T, NU, st)) return;
                if (!opt.link && !neo::scratch().many && experts_low(L.gate_e, L.up_e, L.down_e, L.down_sh, I.mixed, id, I.ew, I.sh_h, I.sg, I.moe, T, NU, st)) return;
            }
            if (srf && !opt.link && experts_whole(L.gate_e, L.up_e, L.down_e, L.down_sh, I.mixed, id, I.ew, I.sh_h, I.sg, I.moe, T, NU, st)) return;
            const int sh = moe_share(L.gate_e, L.up_e, L.down_e, T, NU);
            if (sh & 3) moe_share_list(I.mixed, id, T, I.tiles, st);
            if (sh & 1) moe_share_gate_up(L.gate_e, L.up_e, I.mixed, I.eh, I.tiles, T, st);
            else moe_gate_up(L.gate_e, L.up_e, I.mixed, id, I.eh, T, NU, st);
            MARKF("f_e_gate_up");
            if (sh & 2) moe_share_down(L.down_e, I.eh, I.ew, I.yp, I.moe, I.tiles, T, sh & 1, st);
            else moe_down(L.down_e, I.eh, id, I.ew, I.moe, T, NU, st, sh & 4);
        }
    }
    MARK("experts");
    if (srf) {
        I.mail_arm(T);
        shared_down_q8l(L.down_sh, I.sh_h, I.sg, I.moe, T, st);
        return;
    }
    if (T < g_gemm_min && g_fused_shared) {
        shared_ffn(L.gate_sh, L.up_sh, L.down_sh, L.sh_gate, I.mixed, I.sh_h, I.sg, I.moe, T, st);
        return;
    }
    mm(L.gate_sh, I.mixed, I.sh_g, T, hp.n_ff_sh, st);
    MARKF("f_sh_gate");
    mm(L.up_sh, I.mixed, I.sh_u, T, hp.n_ff_sh, st, 0, true);
    MARKF("f_sh_up");
    silu_mul(I.sh_g, I.sh_u, I.sh_h, T * hp.n_ff_sh, st);
    mm(L.down_sh, I.sh_h, I.sh_o, T, E, st);
    MARKF("f_sh_down");
    {
        DW sgw;
        sgw.type = T_F32;
        sgw.K = E;
        sgw.M = 1;
        sgw.d = (const uint8_t*)L.sh_gate;
        sgw.row_bytes = (size_t)E * 4;
        mm(sgw, I.mixed, I.sg, T, 1, st);
        MARKF("f_sh_sg");
    }
    ffn_combine(I.moe, I.sh_o, I.sg, T, E, st);
}

}  // namespace neo

namespace neo {

void Model::apply_accepted(int il, const GdnLazy& lz) {
    Impl& I = *im;
    const Layer& L = layers[il];
    gdn_fused(nullptr, nullptr, L.ba, L.dt, L.ssm_a, I.ssm_state + (size_t)I.recr_index[il] * hp.ssm_vh * hp.ssm_state * hp.ssm_state, nullptr, 0, L.ssm_norm,
              nullptr, 0, hp.ssm_kh, hp.ssm_vh, hp.n_embd, hp.eps, true, nullptr, nullptr, I.st, nullptr, &lz);
}
// the recurrent state with the last commit's tokens applied: before anything but the next window reads it
void Model::settle() {
    Impl& I = *im;
    if (!I.lz_n) return;
    for (int il = 0; il < hp.n_layer; ++il)
        if (layers[il].recr) apply_accepted(il, I.lazy_of(I.recr_index[il], 2 * hp.ssm_kh * hp.ssm_state + hp.ssm_vh * hp.ssm_state, hp.ssm_vh));
    I.lz_n = 0;
}

// replay the first n tokens of the last deferred forward into the recurrent state (GDN conv + delta, PLE conv)
void Model::commit(int n) {
    Both both(peer.get(), [=](Model& m) { m.commit(n); });
    Impl& I = *im;
    cudaStream_t st = I.st;
    const int C = 2 * hp.ssm_kh * hp.ssm_state + hp.ssm_vh * hp.ssm_state;
    if (n <= 0) return;
    I.SeqState::lg_gen = I.penalized ? -1 : I.Impl::lg_gen;
    I.lg_pos = I.win_pos0 + n;
    I.lg_row = I.col0 + n - 1;
    const bool kept = n <= I.kept && !I.col0;
    I.kept = 0;
    if (kept) {
        std::swap(I.ssm_state, I.ssm_alt[n - 1]);
        gdn_conv_commit(I.conv_state, I.pend_x, (int)std::count_if(layers.begin(), layers.begin() + hp.n_layer, [](const Layer& L) { return L.recr; }), Impl::GRAPH_T, n, C, st);
    }
    // the accepted tokens take the steps on the state that the window's kernel took (gdn_fused): with the next window where memory for that is
    // left, else now. The same bits either way (NEO_GDN_LAZY=0: gdn_delta, as in 1.1). Two linked cards keep the state of each token of a short
    // window and do this for longer ones with NEO_GDN_LAZY_DUO=1 (off: gdn_delta, 1.9 ms after each, the bits of 1.1; no gain was measured)
    static const int lazy = env_int("NEO_GDN_LAZY", 1);
    static const int lazy2 = env_int("NEO_GDN_LAZY_DUO", 1);
    const bool same = lazy && (lazy2 || !opt.link) && !kept && g_fused_gdn && gdn_lazy_ok(layers[std::find_if(layers.begin(), layers.end(), [](const Layer& L) { return L.recr; }) - layers.begin()].ba);
    if (same) {
        gdn_conv_commit(I.conv_state, I.pend_x + (size_t)I.col0 * C, (int)std::count_if(layers.begin(), layers.begin() + hp.n_layer, [](const Layer& L) { return L.recr; }), Impl::GRAPH_T, n, C, st);
        if (I.lz[0]) {
            I.lz_set = I.lz_cur, I.lz_n = n;
            I.lazy_set(1 - I.lz_cur);
            if (lazy == 2) settle();
        } else
            for (int il = 0; il < hp.n_layer; ++il)
                if (layers[il].recr) {
                    const size_t ri = I.recr_index[il], o = ri * Impl::GRAPH_T + I.col0;
                    apply_accepted(il, {I.pend_c + o * C, I.pend_b + o * hp.ssm_vh, I.pend_g + o * hp.ssm_vh, n});
                }
    }
    static const int conv1 = env_int("NEO_CONV_COMMIT", 1);  // 0: a kernel for each layer's convolution state. The same bits
    if (!kept && !same && conv1)
        gdn_conv_commit(I.conv_state, I.pend_x + (size_t)I.col0 * C, (int)std::count_if(layers.begin(), layers.begin() + hp.n_layer, [](const Layer& L) { return L.recr; }), Impl::GRAPH_T, n, C, st);
    for (int il = 0; il < hp.n_layer && !kept && !same; ++il) {
        const Layer& L = layers[il];
        if (!L.recr) continue;
        const int ri = I.recr_index[il];
        const size_t o = (size_t)ri * Impl::GRAPH_T + I.col0;
        if (!conv1) gdn_conv(I.pend_x + o * C, C, I.conv_state + (size_t)ri * 3 * C, L.conv_w, I.conv_out, n, C, true, st);
        gdn_delta(I.pend_c + o * C, I.ssm_state + (size_t)ri * hp.ssm_vh * hp.ssm_state * hp.ssm_state,
                  I.pend_b + o * hp.ssm_vh, I.pend_g + o * hp.ssm_vh, I.gdn_o, n, hp.ssm_kh, hp.ssm_vh, true, hp.eps,
                  st);
    }
    ple_commit(I.pend_ple + (size_t)I.col0 * hp.hc * hp.n_embd, layers[hp.ple_layer].ple_conv, I.ple_hist, n, hp.hc * hp.n_embd, st);
}

// the raw logits of the conversation's last call, rows [0, rows) (tests)
void Model::read_logits(int rows, float* out) {
    whole_logits();
    CK(cudaStreamSynchronize(im->st));
    CK(cudaMemcpy(out, im->logits + (size_t)im->col0 * hp.n_vocab, (size_t)rows * hp.n_vocab * 4, cudaMemcpyDeviceToHost));
}

const float* Model::h_rows_dev() const { return im->h_all; }
const float* Model::mtp_out_dev() const { return im->mtp_hout; }

// The MTP block on two linked cards for the tokens of a catch-up and the first draft at once, or for a later draft: toks[0 .. T) at pos0, their residual rows in mtp_hin. The K/V rows
// and index keys of all, the output of the last one (its residual in mtp_hout, its logits). The launches of the main layers (mix.cuh, attn_layer, ffn_layer), whose matrices this
// layer has in the same 8 bits (draft8.h)
bool Model::mtp_fast_ok(int T) const {
    static const int on = env_int("NEO_MTP_FAST", 4);  // up to this many tokens (0: never)
    const Impl& I = *im;
    const Layer& L = layers[hp.n_layer];
    auto q8 = [](const DW& w, int K) { return w.type == T_Q8L && w.K == K; };
    static const int alone = env_int("NEO_ONE_DRAFT", 1);  // one card too
    const Scratch& S = neo::scratch();
    const bool link = opt.link ? duo_rows_direct(*opt.link, opt.rank) && (!S.exact || fast_exact()) : alone && I.h_up && S.mxz && !S.many && !S.exact && S.hct_nsm == 56;
    return T <= std::min(on, 4) && link && I.segs.empty() && !I.use_graphs && g_fused_hc && q8(L.eh_proj, 4096) && q8(L.wq, 2048) &&
           q8(L.wk, 2048) && q8(L.wv, 2048) && (!opt.link || q8(L.wo, 2048)) && q8(L.hc_attn_di, 8192) && q8(L.hc_ffn_di, 8192) && q8(L.mtp_head_down, 8192) && q8(L.mtp_head_up, 256) && L.idx_k.type == T_BF16;
}
// at: the first of their rows in mtp_hin; kv_only: no output
void Model::mtp_fast(const int* toks, int T, int pos0, int at, bool kv_only) {
    Impl& I = *im;
    cudaStream_t st = I.st;
    const int E = hp.n_embd, HC = hp.hc * E, o = T - 1;
    const Layer& L = layers[hp.n_layer];
    // a draft's launches are never shared, so with several slots too they are those of one (its windows then have the same drafts beside others as alone)
    struct Alone {
        bool& e;
        const bool was = e;
        Alone(bool& x) : e(x) { e = false; }
        ~Alone() { e = was; }
    } alone(neo::scratch().exact);
    // the tokens' rows and positions in one launch from a buffer of their own, used in turn: every sample() waits for all launches before it
    if (I.up_used == Impl::UP_SETS) {
        CK(cudaStreamSynchronize(st));
        I.up_used = 0;
    }
    uint32_t* const h = I.h_up + (size_t)(I.up_set = (I.up_set + 1) % Impl::UP_SETS) * Impl::UP_WORDS;
    ++I.up_used;
    // the rows of a catch-up are those the main layers have read (NEO_MTP_ROWS)
    const bool same = T > 1 && I.rows_ok && I.rows_pos0 == pos0 && (int)I.rows_tok.size() >= (kv_only ? T : o) && !memcmp(I.rows_tok.data(), toks, (size_t)(kv_only ? T : o) * sizeof(int));
    const int r0 = same ? (kv_only ? T : o) : 0, pa = pos0 / 4 * 4;
    UpSeg seg[UP_SEGS];
    int k = 0, w = 0;
    auto piece = [&](void* dst, const void* src, size_t bytes) { memcpy(h + w, src, bytes), seg[k++] = {dst, w, (int)(bytes / 4)}, w += (int)(bytes / 4); };
    for (int t = r0; t < T; ++t) memcpy((uint8_t*)(h + w) + (size_t)(t - r0) * tok_rb, I.embd + (size_t)real_tok(toks[t]) * tok_rb, tok_rb);
    if (r0 < T) seg[k++] = {(uint8_t*)I.d_rows + (size_t)r0 * tok_rb, w, (int)((T - r0) * tok_rb / 4)}, w += (int)((T - r0) * tok_rb / 4);
    I.rows_ok = false;
    fill_positions(pos0, T);
    for (int q = 0; q < 4; ++q) piece(I.d_pos_all + (size_t)q * opt.max_ctx + pa, I.h_pos_all + (size_t)q * opt.max_ctx + pa, (size_t)(pos0 + T - pa) * 4);
    for (int q = 0; q < 4; ++q) piece(I.d_pos + (size_t)q * I.max_T, I.h_pos + (size_t)q * I.max_T, (size_t)T * 4);
    upload(h, seg, k, st);
    if (!kv_only) {  // a catch-up has no logits: those that are there may still be sampled (the next conversation of a shared step)
        I.last_V = (I.draft_V > 0 && I.draft_V < hp.n_vocab) ? I.draft_V : hp.n_vocab;
        I.last_draft = I.dset_w.d && I.last_V == I.draft_V;
    }
    const bool sparse = (pos0 + T) / hp.kpool > hp.idx_topk / hp.kpool && !g_dense_attn;
    auto need = [](bool ok, const char* what) { if (!ok) throw std::runtime_error(std::string("draft layer: ") + what); };
    rows_f32(T);
    mtp_prep(I.x0, I.mtp_hin + (size_t)at * HC, L.enorm, L.hnorm, I.eh_in, T, E, hp.hc, hp.eps, st);
    need(mtp_in(L.eh_proj, I.eh_in, I.xn, I.gate, T, st), "input matrix");
    Scratch& S = neo::scratch();
    S.front.w = nullptr;
    S.join = {{L.wq.d, L.wk.d, L.wv.d}, L.wq.row_bytes, {(int)L.wq.M, (int)L.wk.M, (int)L.wv.M}, {I.qf, I.kk, I.vv}};
    const bool two = opt.link != nullptr;
    auto mail = [&] { if (two) I.mail_on = true, I.mail_armed = false, I.mail = duo_mail(*opt.link, opt.rank, 1, mix_takes(1)); };
    auto sent = [&](float* y) { if (two) if (!I.mail_armed || S.mail) duo_send(I.mail, y, 1, st), S.mail = nullptr; };
    need(mix_fresh(L.hc_attn_di, L.hc_attn_up, I.res, I.xn, I.gate, I.inject, L.hc_attn_norm, I.mixed, T, hp.eps, two ? opt.link->err + opt.rank : (unsigned*)(S.mxz + mix_zeros()), st), "mixer");
    S.join = {};
    I.qkv_in = true;
    if (kv_only) {
        attn_layer(L, T, pos0, sparse, false, nullptr, true);
        I.qkv_in = false;
        return;
    }
    mail();
    attn_layer(L, T, pos0, sparse, false, nullptr, false, true);
    I.qkv_in = false;
    sent(I.blk_out);
    float *const res = I.res + (size_t)o * HC, *const inj = I.inject + (size_t)o * hp.hc;
    static const int draft_route = env_int("NEO_DRAFT_ROUTE", 1);  // the router with this mixer, as in the main layers
    if (draft_route && g_fused_shared && shared_router_fusable(L.gate_sh, L.up_sh, L.down_sh, L.router)) route_with_mixer(L.gate_sh, L.up_sh, L.sh_gate, L.router, I.sh_h, I.sg, I.eid, I.ew, 1, st, !two);
    need(hc_tail(L.hc_ffn_di, L.hc_ffn_up, res, I.blk_out, inj, L.hc_ffn_norm, I.xn, I.mixed, inj, 2, 1, E, hp.eps, st, two ? &I.mail : nullptr), "second mixer");
    S.rjoin.wr = nullptr;
    mail();
    ffn_layer(L, 1);
    sent(I.moe);
    need(hc_tail(L.mtp_head_down, L.mtp_head_up, res, I.moe, inj, L.mtp_head_norm, I.xn, I.mixed, inj, 2, 1, E, hp.eps, st, two ? &I.mail : nullptr), "last mixer");
    I.mail_on = false;
    CK(cudaMemcpyAsync(I.mtp_hout, res, (size_t)HC * 4, cudaMemcpyDeviceToDevice, st));
    head(nullptr, L.mtp_head_norm, L.mtp_head_down, L.mtp_head_up, 1, I.draft_V);
}
void Model::mtp_flush() {
    Impl& I = *im;
    if (!I.cu_n) return;
    const int n = I.cu_n;
    I.cu_n = 0;
    for (int a = 0; a < n; a += 4) mtp_fast(I.cu_toks + a, std::min(4, n - a), I.cu_pos + a, a, true);
}

// The MTP block (blk.40, llama.cpp graph_mtp): token t at position pos0+t paired with the trunk residual h_dev[t]
// of the position before it. Leaves its output residual rows in mtp_out_dev(); logits (of the last token) if asked.
// kv_only: the block's K/V rows and index keys for these tokens, nothing else (no residual rows, no logits)
void Model::mtp_forward(const int* tokens, int T, int pos0, const float* h_dev, float* logits_host, bool kv_only, bool sync_in) {
    Impl& I = *im;
    cudaStream_t st = I.st;
    if (!opt.load_mtp) throw std::runtime_error("MTP layer not loaded");
    if (T > I.max_T) throw std::runtime_error("mtp_forward: too many tokens");
    const int E = hp.n_embd, HC = hp.hc * E;
    // a draft after the first follows a sample() that already synchronized the stream; kv_only catch-up and
    // draft 0 (after an asynchronous catch-up) still wait here before reusing the pinned staging rows
    if (sync_in || opt.link || I.rough.P || I.dset2) CK(cudaStreamSynchronize(st));  // (the last two: sample() may have looked for its word without waiting for the stream)
    // the catch-up of the tokens the trunk just read: their rows are in d_rows already (NEO_MTP_ROWS=0 copies them again)
    static const int reuse = env_int("NEO_MTP_ROWS", 1);
    const bool same = reuse && kv_only && I.rows_ok && I.rows_pos0 == pos0 && (int)I.rows_tok.size() == T &&
                      !memcmp(I.rows_tok.data(), tokens, (size_t)T * sizeof(int));
    if (!same)
        for (int t = 0; t < T; ++t)
            memcpy((uint8_t*)I.h_rows + (size_t)t * tok_rb, I.embd + (size_t)real_tok(tokens[t]) * tok_rb, tok_rb);
    fill_positions(pos0, T);  // the same positions as the main model's cells
    push_positions(pos0, T);
    if (!same) {
        CK(cudaMemcpyAsync(I.d_rows, I.h_rows, (size_t)T * tok_rb, cudaMemcpyHostToDevice, st));
        I.rows_ok = false;
    }
    // four max_T-pitched position planes in one 2D copy (same bytes as four separate copies)
    CK(cudaMemcpy2DAsync(I.d_pos, (size_t)I.max_T * sizeof(int), I.h_pos, (size_t)I.max_T * sizeof(int),
                         (size_t)T * sizeof(int), 4, cudaMemcpyHostToDevice, st));
    CK(cudaEventRecord(I.up_ev, st));
    if (h_dev != I.mtp_hin)
        CK(cudaMemcpyAsync(I.mtp_hin, h_dev, (size_t)T * HC * 4, cudaMemcpyDeviceToDevice, st));
    const bool sparse = (pos0 + T) / hp.kpool > hp.idx_topk / hp.kpool && !g_dense_attn;
    const bool logits = logits_host != nullptr;
    if (logits) I.last_V = (I.draft_V > 0 && I.draft_V < hp.n_vocab) ? I.draft_V : hp.n_vocab;
    if (logits) I.last_draft = I.dset_w.d && I.last_V == I.draft_V;
    if (kv_only) {
        mtp_body(T, pos0, sparse, false, false, true);
        return;  // asynchronous: the next call waits before it reuses the host buffers
    }
    if (I.use_graphs && T == 1) {
        cudaGraphExec_t& ge = I.mtp_graphs[logits ? 1 : 0][sparse ? 1 : 0];
        if (!ge) {
            cudaGraph_t g;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            mtp_body(T, pos0, sparse, logits, true);
            CK(cudaStreamEndCapture(st, &g));
            CK(cudaGraphInstantiate(&ge, g, 0));
            CK(cudaGraphDestroy(g));
        }
        CK(cudaGraphLaunch(ge, st));
    } else {
        mtp_body(T, pos0, sparse, logits, false);
    }
    if (opt.link) CK(cudaStreamSynchronize(st));
    // Single-card drafts are sampled next on this stream; linked-card sampling can poll host results instead.
}

// NEO_PROF_MTP=n (timing builds): what the parts of a draft take, each waited for, printed every n drafts
#ifdef NEO_TIMING
static void mtp_lap(const char* n) {
    static const int every = env_int("NEO_PROF_MTP", 0);
    static std::map<std::string, double> sum;
    static double t = 0;
    static int calls = 0;
    if (!every) return;
    cudaDeviceSynchronize();
    if (n) sum[n] += (now_s() - t) * 1e3;
    if (n && !strcmp(n, "head") && ++calls % every == 0) {
        for (auto& [k, v] : sum) fprintf(stderr, "mtp %s %.3f ms\n", k.c_str(), v / calls);
    }
    t = now_s();
}
#define MLAP(n) mtp_lap(n)
#else
#define MLAP(n) do { } while (0)
#endif
void Model::mtp_body(int T, int pos0, bool sparse, bool logits, bool graph, bool kv_only) {
    Impl& I = *im;
    cudaStream_t st = I.st;
    const int E = hp.n_embd, HC = hp.hc * E, n_lo = hp.hc_lr;
    const Layer& L = layers[hp.n_layer];
    MLAP(nullptr);
    rows_f32(T);
    if (I.mtp_split) {
        const int a = I.mtp_a, n = I.mtp_n;
        mtp_prep(I.x0 + (size_t)a * E, I.mtp_hin + (size_t)a * HC, L.enorm, L.hnorm, I.eh_in, n, E, hp.hc, hp.eps, st);
        mm(L.eh_proj, I.eh_in, I.res, n * hp.hc, E, st);
        hc_norm(I.res, L.hc_attn_norm, I.xn, n, E, hp.hc, hp.eps, st);
        mm(L.hc_attn_di, I.xn, I.li, n, (int)L.hc_attn_di.M, st);
        hc_lo(I.li, (int)L.hc_attn_di.M, n_lo, hp.hc, L.hc_attn_di.M > n_lo, I.lo, I.inject, n, st);
        mm(L.hc_attn_up, I.lo, I.gate, n, HC, st);
        hc_mix(I.xn, I.gate, I.mixed + (size_t)a * E, n, E, hp.hc, st);
        duo_give(*opt.link, opt.rank, I.mixed, E, a, n, st);
        attn_layer(L, T, pos0, sparse, graph, nullptr, true);
        return;
    }
    mtp_prep(I.x0, I.mtp_hin, L.enorm, L.hnorm, I.eh_in, T, E, hp.hc, hp.eps, st);
    MLAP("prep");
    mm(L.eh_proj, I.eh_in, I.res, T * hp.hc, E, st);
    MLAP("eh_proj");
    auto hc_pre = [&](const float* nw, const DW& di, const DW& upw) {
        hc_norm(I.res, nw, I.xn, T, E, hp.hc, hp.eps, st);
        if (!(T <= 8 && g_fused_hc)) mm(di, I.xn, I.li, T, (int)di.M, st);
        if (T <= 8 && g_fused_hc) {
            const float* part;
            const int P = matvec_partials(di, I.xn, T, &part, st);
            hc_up_mix(upw, part, P, (int)di.M, di.M > n_lo, I.xn, I.mixed, I.inject, T, E, st);
        } else {
            hc_lo(I.li, (int)di.M, n_lo, hp.hc, di.M > n_lo, I.lo, I.inject, T, st);
            mm(upw, I.lo, I.gate, T, HC, st);
            hc_mix(I.xn, I.gate, I.mixed, T, E, hp.hc, st);
        }
    };
    hc_pre(L.hc_attn_norm, L.hc_attn_di, L.hc_attn_up);
    MLAP("mixer");
    attn_layer(L, T, pos0, sparse, graph, nullptr, kv_only);
    if (kv_only) return;
    MLAP("attention");
    share_out(I.blk_out, T);
    hc_post(I.res, I.blk_out, I.inject, T, E, hp.hc, st);
    MLAP("hc_post");
    hc_pre(L.hc_ffn_norm, L.hc_ffn_di, L.hc_ffn_up);
    MLAP("mixer");
    ffn_layer(L, T);
    MLAP("experts");
    share_out(I.moe, T);
    hc_post(I.res, I.moe, I.inject, T, E, hp.hc, st);
    CK(cudaMemcpyAsync(I.mtp_hout, I.res, (size_t)T * HC * 4, cudaMemcpyDeviceToDevice, st));
    MLAP("hc_post");
    if (logits) {
        head(I.res + (size_t)(T - 1) * HC, L.mtp_head_norm, L.mtp_head_down, L.mtp_head_up, 1, I.draft_V);
        MLAP("head");
    }
}

}  // namespace neo

namespace neo {

// sample the logits rows of the last forward (or MTP) call on the GPU
// the drawn tokens on the card too, where logprobs and resample expect them
void Model::tok_back() {
    if (!im->tok_host) return;
    im->tok_host = false;
    CK(cudaMemcpyAsync(im->d_tok, im->h_tok, Impl::LOGIT_T * sizeof(int), cudaMemcpyHostToDevice, im->st));
}
void Model::sample(int rows, const SampleParams& sp, uint64_t seed, int* tok, float* top_p, const RowPen* pen,
                   const AdjEntry* adj, const AdjPar* adj_par) {
    im->tok_host = false;
    im->up_used = 0;
    Impl& I = *im;
    if (opt.link || I.rough.P || I.dset2) {
        const bool ds = I.last_draft, does = best_does(sp) && (ds || (!pen && !adj));
        if (I.want_whole[ds] == does) {  // the next head does what this draw would have liked
            Both both(peer.get(), [=](Model& m) { m.im->want_whole[ds] = !does; });
            I.want_whole[ds] = !does;
        }
        const bool plain = sp.temp <= 0.f && !pen && !adj && !top_p;
        if (!ds) {
            const bool want = plain && I.rough_ok && !I.lp_used && !neo::scratch().exact;
            I.lp_used = false;
            if (I.want_rough != want) {
                Both both(peer.get(), [=](Model& m) { m.im->want_rough = want; });
                I.want_rough = want;
            }
        }
        const bool drawn = (I.drawn && rows == 1 && sp.temp <= 0.f) || (I.rough_n >= rows && plain);
        if (drawn || (I.half_n >= rows && does)) {
            I.penalized = false;
            // the results go straight into system memory, and this thread looks for them there: copies and a wait for the stream take 10 us more
            constexpr int NONE = Impl::NONE;
            if (!drawn) {
                for (int i = 0; i < rows; ++i) I.h_tok[i] = NONE;
                sample_best(I.best, I.best_in, rows, sp, seed, I.h_tok, I.h_p, I.st, I.best_words, I.best_tag);
            }
            const double t0 = now_s();
            for (int i = 0; i < rows; ++i)
                for (unsigned k = 0; *(volatile int*)&I.h_tok[i] == NONE; ++k)
                    if (!(~k & 0xffff) && now_s() - t0 > .05) {  // something else is slow or wrong: the usual way
                        CK(cudaStreamSynchronize(I.st));
                        break;
                    }
            std::atomic_thread_fence(std::memory_order_acquire);
            I.tok_host = true;
            if (std::find(I.h_tok, I.h_tok + rows, -1) == I.h_tok + rows) {
                for (int i = 0; i < rows; ++i) tok[i] = !ds ? I.h_tok[i] : !I.by_tail || I.h_tok[i] < I.dset_near ? I.dset_map[I.h_tok[i]] : I.dset_rest[I.h_tok[i] - I.dset_near];
                if (top_p) memcpy(top_p, I.h_p, rows * sizeof(float));
                static const bool check = env_int("NEO_ROUGH_CHECK", 0);  // tests: the words of rough.cuh against the whole logits' best
                if (check && ds && I.drawn) {  // a draft: its word may be another than the matrix's best, seldom; its probability a little off
                    static long n = 0, bad = 0;
                    static double off = 0, sq = 0;
                    const int id = ds ? tok[0] : 0, t = (int)(std::find(I.dset_map.begin(), I.dset_map.end(), id) - I.dset_map.begin());  // (draft_V: a word that the logits here do not have)
                    const float q = I.h_p[0];
                    whole_logits();
                    sample_rows(I.logits + (size_t)I.col0 * hp.n_vocab, 1, I.last_V, sp, seed, I.d_tok, I.d_p, I.st);
                    int w;
                    float r;
                    CK(cudaMemcpyAsync(&w, I.d_tok, 4, cudaMemcpyDeviceToHost, I.st));
                    CK(cudaMemcpyAsync(&r, I.d_p, 4, cudaMemcpyDeviceToHost, I.st));
                    CK(cudaStreamSynchronize(I.st));
                    auto odds = [](double x) { return std::min(9.0, std::log(x / (1 - x + 1e-5))); };
                    const double d = odds(q) - odds(r);
                    ++n, bad += w != t && t < I.draft_V, off += d, sq += d * d;
                    if (n % 50 == 0) fprintf(stderr, "neo: drafts checked %ld, other words %ld, log odds off by %.3f, rms %.3f\n", n, bad, off / n, std::sqrt(sq / n));
                }
                if (check && !ds && I.rough_n >= rows) {
                    static long n = 0, bad = 0;
                    whole_logits();
                    sample_rows(I.logits + (size_t)I.col0 * hp.n_vocab, rows, I.last_V, sp, seed, I.d_tok, I.d_p, I.st);
                    std::vector<int> w(rows);
                    CK(cudaMemcpyAsync(w.data(), I.d_tok, rows * sizeof(int), cudaMemcpyDeviceToHost, I.st));
                    CK(cudaStreamSynchronize(I.st));
                    for (int i = 0; i < rows; ++i) {
                        n++, bad += w[i] != tok[i];
                        if (w[i] == tok[i]) continue;
                        float a = 0.f, b = 0.f;
                        const float* const l = I.logits + (size_t)(I.col0 + i) * hp.n_vocab;
                        CK(cudaMemcpy(&a, l + w[i], 4, cudaMemcpyDeviceToHost));
                        CK(cudaMemcpy(&b, l + tok[i], 4, cudaMemcpyDeviceToHost));
                        fprintf(stderr, "neo: best word %d at %.6f, found %d at %.6f\n", w[i], a, tok[i], b);
                        if (const char* f = getenv("NEO_ROUGH_DUMP")) {
                            std::vector<float> x(2048);
                            CK(cudaMemcpy(x.data(), I.rough.x + (size_t)i * 2048, 8192, cudaMemcpyDeviceToHost));
                            FILE* o = fopen(f, "ab");
                            const int hd[2] = {w[i], tok[i]};
                            fwrite(hd, 4, 2, o), fwrite(x.data(), 4, 2048, o), fclose(o);
                        }
                    }
                    fprintf(stderr, "neo: best words checked %ld, different %ld\n", n, bad);
                }
                return;
            }
        }
        whole_logits();
    }
    float* lg = I.logits + (size_t)I.col0 * hp.n_vocab;
    I.penalized = pen != nullptr || adj != nullptr;
    if (I.penalized) I.SeqState::lg_gen = -1;  // changed rows are nobody's logits: no snapshot may keep them
    if (adj && !I.last_draft) adjust_rows(lg, rows, I.last_V, adj, *adj_par, I.st);
    if (pen && !I.last_draft) penalize_rows(lg, rows, I.last_V, *pen, I.st);
    if (I.last_draft && rows == 1 && sp.temp <= 0.f && I.dd.it > 0.f && I.d_dmap) draw_draft(lg, I.last_V, I.d_dmap, I.dd, I.d_tok, I.d_p, I.st);
    else sample_rows(lg, rows, I.last_V, sp, seed, I.d_tok, top_p ? I.d_p : nullptr, I.st);
    CK(cudaMemcpyAsync(I.h_tok, I.d_tok, rows * sizeof(int), cudaMemcpyDeviceToHost, I.st));
    if (top_p) CK(cudaMemcpyAsync(I.h_p, I.d_p, rows * sizeof(float), cudaMemcpyDeviceToHost, I.st));
    CK(cudaStreamSynchronize(I.st));
    memcpy(tok, I.h_tok, rows * sizeof(int));
    if (I.last_draft)
        for (int i = 0; i < rows; ++i) tok[i] = I.dset_map[tok[i]];
    if (top_p) memcpy(top_p, I.h_p, rows * sizeof(float));
}

void Model::logprobs(int rows, int k, TokLogprob* out, const int* chosen) {
    im->lp_used = true;  // the next steps' logits are wanted too
    whole_logits();
    tok_back();
    Impl& I = *im;
    if (chosen) CK(cudaMemcpyAsync(I.d_tok, chosen, rows * sizeof(int), cudaMemcpyHostToDevice, I.st));
    logprob_rows(I.logits + (size_t)I.col0 * hp.n_vocab, rows, I.last_V, I.d_tok, k, out, I.st);
}

void Model::lend(VisLent o[4]) {
    Impl& I = *im;
    I.use_ws(false);  // several slots: the large workspace
    CK(cudaDeviceSynchronize());
    const size_t T = I.max_T, HC = (size_t)hp.hc * hp.n_embd, C = 2 * hp.ssm_kh * hp.ssm_state + hp.ssm_vh * hp.ssm_state;
    o[0] = {I.qkvz, T * (C + hp.ssm_vh * hp.ssm_state + C + 2 * hp.ssm_vh * hp.ssm_state) * 4};  // the sizes of alloc_buffers
    o[1] = {I.qf, T * (hp.n_head * 2 * hp.head_dim + 2 * hp.n_head * hp.head_dim) * 4};
    o[2] = {I.res, T * HC * 4};
    o[3] = {I.xn, T * HC * 4};
    I.rows_ok = false;
}

int Model::resample(int row, const SampleParams& sp, uint64_t seed, const uint32_t* mask) {
    whole_logits();
    tok_back();
    Impl& I = *im;
    return sample_row_masked(I.logits + (size_t)I.col0 * hp.n_vocab, row, I.last_V, sp, seed, mask, I.d_tok, I.h_tok, I.st);
}

// MTP catch-up after a trunk forward of n tokens at pos0: token k pairs with the residual of position pos0+k-1
// (the pending row for k = 0); the pending row becomes the residual of the last of the n positions
void Model::mtp_catchup(const int* toks, int n, int pos0) {
    Both both(peer.get(), [=](Model& m) { m.mtp_catchup(toks, n, pos0); });
    mtp_flush();
    Impl& I = *im;
    const int HC = hp.hc * hp.n_embd;
    const float* h = I.shared_step ? I.h_keep + (size_t)I.col0 * HC : I.h_all;
    const int cut = I.shared_step ? 0 : I.res_cut;
    static const int skip_on = env_int("NEO_MTP_SKIP", 1);
    const bool skip = skip_on && !cut && n <= 16 && I.mtp_made == pos0 && I.mtp_made_tok == toks[0] && mtp_fast_ok(4);
    I.mtp_made = -1;
    static const int msplit = env_int("NEO_DUO_MTP", 1), kv_env = env_int("NEO_MTP_KV", 1);
    I.mtp_split = cut && msplit && kv_env && n == I.res_T;
    const int a = cut && opt.rank ? cut : 0, m = cut ? (opt.rank ? I.res_T - cut : cut) : n;  // this card's rows
    if (cut && !I.mtp_split) duo_give(*opt.link, opt.rank, I.res, HC, a, m, I.st);
    I.res_cut = 0;
    if (!skip) CK(cudaMemcpyAsync(I.mtp_hin, I.mtp_pending, (size_t)HC * 4, cudaMemcpyDeviceToDevice, I.st));
    if (I.mtp_split) {
        const int f = std::max(a, 1);
        CK(cudaMemcpyAsync(I.mtp_hin + (size_t)f * HC, h + (size_t)(f - 1) * HC, (size_t)(a + m - f) * HC * 4, cudaMemcpyDeviceToDevice, I.st));
        I.mtp_a = a, I.mtp_n = m;
    } else if (n > 1)
        CK(cudaMemcpyAsync(I.mtp_hin + (skip ? 0 : HC), h, (size_t)(n - 1) * HC * 4, cudaMemcpyDeviceToDevice, I.st));
    CK(cudaMemcpyAsync(I.mtp_pending, h + (size_t)(n - 1) * HC, (size_t)HC * 4, cudaMemcpyDeviceToDevice, I.st));
    // a later draft step 0 starts from the trunk residual (mtp_pending), so only the K/V rows of these tokens matter
    static const bool kv_only = env_int("NEO_MTP_KV", 1);  // 0 = the whole block
    static const int defer = env_int("NEO_MTP_DEFER", 1);
    if (defer && kv_only && !cut && n <= 16 && mtp_fast_ok(4)) {
        I.cu_n = n - skip, I.cu_pos = pos0 + skip;
        memcpy(I.cu_toks, toks + skip, (size_t)(n - skip) * sizeof(int));
        if (opt.slots > 1) mtp_flush();  // another conversation may use mtp_hin before this one drafts
        return;
    }
    if (n > skip) mtp_forward(toks + skip, n - skip, pos0 + skip, I.mtp_hin, nullptr, kv_only);
    I.mtp_split = false;
    static const char* dump = getenv("NEO_DUMP_MTP");  // test: the MTP layer's K/V rows, index keys and ring after this call
    if (dump && !I.ks.on && pk_bits() == 32) {
        const int ai = layers[hp.n_layer].attn_index, N = pos0 + n;
        const size_t rb = (size_t)hp.n_kv * I.kv_row_bytes, off = (size_t)ai * opt.max_ctx * rb;
        std::vector<uint8_t> b(N * rb * 2);
        std::vector<float> k((size_t)(N / hp.kpool) * hp.idx_dim + IDX_RING * hp.idx_dim);
        CK(cudaStreamSynchronize(I.st));
        CK(cudaMemcpy(b.data(), (uint8_t*)I.kcache + off, N * rb, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b.data() + N * rb, (uint8_t*)I.vcache + off, N * rb, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(k.data(), I.pk + (size_t)ai * pk_layer(opt.max_ctx), (size_t)(N / hp.kpool) * hp.idx_dim * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(k.data() + (size_t)(N / hp.kpool) * hp.idx_dim, I.ring + (size_t)ai * IDX_RING * hp.idx_dim, (size_t)IDX_RING * hp.idx_dim * 4, cudaMemcpyDeviceToHost));
        FILE* f = fopen(dump, "wb");
        fwrite(b.data(), 1, b.size(), f);
        fwrite(k.data(), 4, k.size(), f);
        fclose(f);
    }
}

// one MTP draft step: token at pos with the pending residual (step 0) or the previous step's output; the logits
// stay on the device for sample()
void Model::mtp_draft(int tok, int pos, int step, const DraftDraw& dd) {
    Both both(peer.get(), [=](Model& m) { m.mtp_draft(tok, pos, step, dd); });
    Impl& I = *im;
    I.dd = dd;
    const int HC = hp.hc * hp.n_embd;
    I.use_ws(true);
    I.col0 = 0;  // its logits are row 0
    if (step || I.cu_pos + I.cu_n != pos) mtp_flush();
    if (mtp_fast_ok(4)) {
        const int n = I.cu_n;
        I.cu_n = 0;
        int a = 0, t[4];
        for (; n - a > 3; a += 4) mtp_fast(I.cu_toks + a, 4, I.cu_pos + a, a, true);
        memcpy(t, I.cu_toks + a, (size_t)(n - a) * sizeof(int));
        t[n - a] = tok;
        CK(cudaMemcpyAsync(I.mtp_hin + (size_t)n * HC, step == 0 ? I.mtp_pending : I.mtp_hout, (size_t)HC * 4, cudaMemcpyDeviceToDevice, I.st));
        mtp_fast(t, n - a + 1, pos - (n - a), a, false);
        if (step == 0) I.mtp_made = pos, I.mtp_made_tok = tok;
        static const char* dump1 = getenv("NEO_DUMP_DRAFT");
        if (!dump1) return;
    } else {
    mtp_flush();
    CK(cudaMemcpyAsync(I.mtp_hin, step == 0 ? I.mtp_pending : I.mtp_hout, (size_t)HC * 4, cudaMemcpyDeviceToDevice,
                       I.st));
    mtp_forward(&tok, 1, pos, I.mtp_hin, (float*)1, false, step == 0);  // non-null: compute logits (not copied, see mtp_body)
    }
    static const char* dump = getenv("NEO_DUMP_DRAFT");  // test: append the draft logits of every draft step
    if (dump) {
        whole_logits();
        std::vector<float> lg(I.last_V);
        CK(cudaStreamSynchronize(I.st));
        CK(cudaMemcpy(lg.data(), I.logits, lg.size() * 4, cudaMemcpyDeviceToHost));
        FILE* f = fopen(dump, "ab");
        fwrite(lg.data(), 4, lg.size(), f);
        fclose(f);
    }
}

void Model::mtp_reset() {
    Both both(peer.get(), [=](Model& m) { m.mtp_reset(); });
    mtp_flush();
    im->mtp_made = -1;
    CK(cudaMemset(im->mtp_pending, 0, (size_t)hp.hc * hp.n_embd * 4));
}

}  // namespace neo
