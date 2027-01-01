// Project Neo: Qwen4-35B-A3B (qwen4exp) on one P100. Weights, state and the forward pass.
#pragma once
#include "vision_gpu.h"
#include "gguf.h"
#include "kvs.h"
#include "matvec.h"
#include "pages.h"
#include "sample.h"
#include "scratch.h"

#include <cuda_runtime.h>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace neo {

struct HParams {
    int n_embd = 2048, hc = 4, hc_lr = 256, n_layer = 40, n_vocab = 248320;
    int n_head = 16, n_kv = 2, head_dim = 256, n_rot = 64;
    // M-RoPE: how the rotated pairs are split between the t, h and w positions (qwen4exp.rope.dimension_sections).
    // Text-only the four positions are equal, so these change nothing; an image makes them diverge.
    int rope_sections[4] = {0, 0, 0, 0};
    float rope_base = 1e7f, eps = 1e-6f;
    int n_expert = 256, n_used = 8, n_ff = 512, n_ff_sh = 512;
    int ssm_conv = 4, ssm_state = 128, ssm_kh = 16, ssm_vh = 32;  // GDN: 16 key heads, 32 value heads of 128
    int idx_heads = 4, idx_dim = 128, idx_topk = 2048, kpool = 4;
    // PLE n-gram embedding
    int ple_layer = 1, ple_ngram = 3, ple_heads_per = 8, ple_heads = 16, ple_kernel = 4, ple_dim = 128;
    int ple_eos = 248044, ple_image = 248056;
    uint64_t ple_mult[8] = {};
    uint32_t ple_off[64] = {}, ple_vocab[64] = {};
    std::vector<bool> recurrent;  // per layer
};

struct Layer {
    bool recr = false, ple = false;
    // hyper-connections
    const float *hc_attn_norm = nullptr, *hc_ffn_norm = nullptr;  // [4*2048]
    DW hc_attn_di, hc_attn_up, hc_ffn_di, hc_ffn_up;             // down|inject [8192 -> 260], up [256 -> 8192]
    // gated delta net
    DW qkvz, ba, ssm_out;
    const float *conv_w = nullptr, *dt = nullptr, *ssm_a = nullptr, *ssm_norm = nullptr;
    // QSA
    DW wq, wk, wv, wo, idx_q, idx_k;
    const float *q_norm = nullptr, *k_norm = nullptr, *idx_q_norm = nullptr, *idx_k_norm = nullptr;
    int attn_index = -1;  // 0..9 among the attention layers
    // PLE
    DW ple_key, ple_value;
    const float *ple_norm_key = nullptr, *ple_norm_query = nullptr, *ple_norm_conv = nullptr, *ple_conv = nullptr;
    // MoE
    DW router, gate_e, up_e, down_e, gate_sh, up_sh, down_sh;  // expert streaming: gate_e, up_e and down_e hold the slots
    int index = 0;
    const float* sh_gate = nullptr;  // [2048]
    // MTP block only
    DW eh_proj, mtp_head_down, mtp_head_up;
    const float *enorm = nullptr, *hnorm = nullptr, *mtp_head_norm = nullptr;
};

// One conversation's part of a step that several share (Model::forward_segs)
struct Seg {
    int seq;            // the slot
    const int* tokens;  // its last token and its drafts
    int T, pos0;
    int c = 0;          // its first column (set by forward_segs)
};

struct DuoLink;
class DuoStore;
class DuoPeer;

struct ModelOptions {
    // two cards as one (duo.h): the second card's device (-1: one card). link and rank are set for the second one's own model
    int duo = -1;
    int rank = 0;
    std::shared_ptr<DuoLink> link;
    int max_ctx = 65536;
    int slots = 1;            // conversations on the card at once, each with a context of max_ctx
    int max_batch = 512;      // tokens per forward call; 0: the largest of 2048, 1024, 512 that fits
    bool kv_int8 = true;      // q8_0 K/V with Hadamard rotation (as llama.cpp's q8_0 cache); else f16
    bool load_mtp = false;
    int logit_rows = 32;      // logits kept in VRAM at once (a draft window has up to 16)
    int kv_stream = -1;       // K/V streaming from system RAM (kvs.h): 1 on, 0 off, -1 when the K/V cache does not fit in VRAM
    int kv_window = 0;        // streaming: tokens of K/V per layer kept in VRAM with the context full; 0 = all that fit
    int device = 0;
    int expert_slots = 0;     // set by the plan: experts of each layer on the card, 0 = all (experts.h)
    // Several cards in one process share one store (pages.h), so that a parked conversation can move between them. Empty:
    // this model makes its own, which is what one card does. The sizes must match the model (checked on attach).
    std::shared_ptr<SlabStore> store;
};

class Model {
public:
    Model(const std::string& path, const ModelOptions& opt);
    ~Model();

    // Run T tokens at positions pos0..pos0+T-1 of the single sequence. Writes logits for the last token, or for all
    // T tokens if all_logits (host buffer, T*n_vocab floats).
    // deferred: draft verification, the recurrent state is not advanced until commit(n) (n <= T <= 8)
    void forward(const int* tokens, int T, int pos0, float* logits_host, bool all_logits, bool deferred = false);
    // Image input: the next forward call takes the token embedding rows from here (fp32, [T][n_embd], host) instead of from
    // the token table. Used for the positions of an image, whose rows are the vision encoder's output; the tokens at those
    // positions are still the image token, so the n-gram table and the K/V pages see what they expect. Cleared after use.
    void set_embed_override(const float* rows, int n_rows);
    // M-RoPE positions by cell: cells [0, n) take pos4 (four blocks of n: t, h, w, and the fourth, which no section uses),
    // later cells their index plus delta (for the text after the last image: its last given position + 1 - n). Null pos4:
    // every cell its index, which is what text-only has always been. Call before each request's prefill.
    void set_positions(const int* pos4, int n, int delta);
    // Ids at or above n_vocab stand for an image token, with the image's content hash in them, so prefix matching and
    // parking tell images apart. The model itself sees hp.ple_image there (its rows come from set_embed_override).
    int real_tok(int t) const { return t >= hp.n_vocab ? hp.ple_image : t; }
    // NEO_NGRAM=ssd: ask the disk for the n-gram rows of tokens [pos, pos + T) of a sequence (returns at once)
    void prefetch_rows(const int* seq, int pos, int T);
    void ngram_rows(const int* seq, int p, size_t* rows) const;  // the table rows of token p: hp.ple_heads of them
    void commit(int n);
    void forward_segs(std::vector<Seg>& segs);
    bool fast_model() const;
    void set_rough(bool on);   // false: greedy steps make all logits (calibration)
    int most_columns() const;  // of a shared step: those that give a token the same result as alone
    void read_logits(int rows, float* out);
    void whole_logits();
    // trunk residual rows of the last forward call (T rows of hc*n_embd, device), the MTP input
    const float* h_rows_dev() const;
    // MTP block over T tokens (see model.cu); logits_host (n_vocab floats, last token) may be null
    void mtp_forward(const int* tokens, int T, int pos0, const float* h_dev, float* logits_host, bool kv_only = false, bool sync_in = true);
    const float* mtp_out_dev() const;
    void mtp_catchup(const int* toks, int n, int pos0);
    void mtp_draft(int tok, int pos, int step, const DraftDraw& dd = DraftDraw());  // dd: the draft is drawn as the answer is (sample.h)
    void mtp_reset();
    void mtp_flush();  // a catch-up that was put off for the next draft (mtp_fast) is done now, by itself
    // sample rows of the last call's logits on the GPU (tok: ids; top_p: top probability at temperature 1)
    // pen (optional): loop guard penalties per row, applied to the logits before sampling (trunk logits only)
    void sample(int rows, const SampleParams& sp, uint64_t seed, int* tok, float* top_p, const RowPen* pen = nullptr,
                const AdjEntry* adj = nullptr, const AdjPar* adj_par = nullptr);  // penalties and logit_bias (sample.h)
    // logprobs of the rows the last sample() drew (trunk logits only); chosen (host, optional): other tokens than the drawn ones
    void logprobs(int rows, int k, TokLogprob* out, const int* chosen = nullptr);
    // constrained output: row `row` of the last sample() drawn again among the tokens of mask (host bitset); -1: none allowed
    int resample(int row, const SampleParams& sp, uint64_t seed, const uint32_t* mask);
    // the prompt's working memory, for other work of the thread that has the card to itself: nothing in it lasts from one chunk to the next
    void lend(VisLent out[4]);
    void reset();  // clear the sequence state
    // Snapshot of everything that cannot be rolled back to an earlier token: GDN and PLE state, the indexer's open block, the MTP
    // input row, and the last logits. K/V rows and index keys below the position stay in place. save_state returns at once
    // (the copy is ordered before any later work); both need state_bytes() of pinned memory
    size_t state_bytes() const;
    // pos: the position the state is at, when it is saved later than right after the prompt was read: the logits of that
    // position if they are still there, else a mark that they are not (state_has_logits)
    void save_state(uint8_t* host, int pos = -1);
    bool state_has_logits(const uint8_t* host) const;
    void load_state(const uint8_t* host);
    void rollback(int pos);  // K/V streaming: the sequence goes on from token pos, earlier than its end
    // Conversations (K/V streaming only). The running sequence owns pages of the store (pages.h). park_seq writes out what is only in
    // VRAM and hands the pages over: the first `pos` tokens of the sequence are then complete in them. resume_seq goes on from token
    // pos of a sequence parked in `pages` with its tokens; load_state() is separate. The caller keeps its references; taken: it
    // gives them up right after, so a partly filled page need not be copied for it
    bool can_park() const;
    std::vector<int> park_seq(int pos);
    // the pages of the sequence's first pos tokens, complete and with a reference each, for another one to go on from there
    // (resume_seq copies the last if it is partly filled); the sequence itself goes on as it was
    std::vector<int> share_pages(int pos);
    void resume_seq(const std::vector<int>& pages, int pos, const int* tokens, bool taken);
    size_t kv_host_bytes() const;  // system memory the older K/V of a full context takes (0: no streaming)
    size_t page_count() const;  // pages the running sequence holds
    // The store this model uses. With ModelOptions::store it is the shared one; the sizes are checked here, so that a
    // model never hands pages to a store that would hand them to another model of a different size.
    std::shared_ptr<SlabStore> store;
    std::shared_ptr<SlabStore> pstore;   // the same for this card's part of the pages: store itself, or with two cards duo_pages
    std::shared_ptr<DuoStore> duo_pages;
    int page_parts() const { return opt.link ? 2 : 1; }  // cards whose K/V a page holds, one behind the other
    // run every kernel path once at full size (the driver sizes its own buffers then), seal the GPU memory (mem.h)
    void warm_up();
#ifdef NEO_TIMING
    // bench_steps (built with -DNEO_TIMING=ON, NEO_PROF=1): the profile of the calls of T tokens, by part, taken and cleared
    void prof_set_T(int T);
    std::vector<std::pair<std::string, double>> prof_take(int* calls);
#endif
    struct KvStats { int window, ring; size_t host_bytes; long long fetched, unslotted, hits, staged; };
    // expert streaming, since the load, for steps [0-7] and prompts [8-15]: experts asked for, fetched, bytes, layers that fetched, layers
    void expert_stats(long long* out);
    KvStats kv_stats();  // window 0: streaming is off; block counts since the last reset
    size_t vram_free_ready = 0;  // free VRAM after warm_up()

    HParams hp;
    ModelOptions opt;
    std::unique_ptr<GGUF> gguf;
    // The GPU scratch of this model (gemm, matvec, hc). Several cards in one process each have their own; the calling
    // thread points at the one it serves (scratch.h). Made before the first allocation, freed with the model.
    Scratch scratch;
    // Several conversations on the card (ModelOptions::slots): the one the next calls serve. Moves pointers only.
    void use_seq(int i);
    int seq() const;
    // set with several slots: called between two layers of a prompt chunk (card idle), where other conversations may run steps of
    // up to 16 tokens, from any thread that holds the card (gate.h)
    std::function<void()> on_layer;
    void set_on_layer(std::function<void()> f);
    // Make this model's scratch and card current for the calling thread. Every request does this first.
    void activate();
    // The sizes of the conversation store's slabs for a model file, without loading it (the pool makes one store for all
    // cards before the first one loads). Throws if the file is not a qwen4exp model.
    struct StoreSizes {
        size_t page = 0, snap = 0;  // one 4,096-token page, one state snapshot
        int n_attn = 0;             // attention layers (the rest are recurrent)
    };
    static StoreSizes store_sizes(const std::string& path, bool mtp, bool two = false);  // two: two cards as one
    std::vector<Layer> layers;  // n_layer (+1 for MTP)
    DW output, head_down, head_up;
    const float* head_norm = nullptr;
    const GTensor* tok_embd = nullptr;  // BF16 or IQ4_NL, host (mmap)
    size_t tok_rb = 0;                  // bytes of one of its rows
    const GTensor* ple_table = nullptr; // BF16, Q8_0 or IQ4_NL, host (mmap)
    size_t ple_rb = 0;                  // bytes of one of its rows
    size_t vram_weights = 0;

    struct Impl;
    std::unique_ptr<Impl> im;
    std::unique_ptr<DuoPeer> peer;  // the second card's model, in lockstep (rank 0 only)

private:
    void rollback1(int pos);
    void reset1();
    void resume_seq1(const std::vector<int>& pages, int pos, const int* tokens, bool taken);
    void give_back();
    void forward1(const int* tokens, int T, int pos0, float* logits_host, bool all_logits, bool deferred);
    void rows_f32(int T);  // the uploaded token rows to x0
    void share_out(float* y, int T);  // two cards: y becomes the sum of both cards' y
    void fill_positions(int pos0, int T, int c = 0);
    void push_positions(int pos0, int T);
    void settle();
    void apply_accepted(int il, const struct GdnLazy& lz);
    void between_layers();
    size_t alloc_buffers(int n_attn, int n_recr, int ctx, int batch, size_t pool, bool dry);
    KVView kv_base(int ai);
    void need_pages(int n);
    int own_page(int id);
    void write_out(int ai, int end);
    KVView kv_view(int ai, int T, int pos0);
    void kv_attend(const KVView& kv, int ai, int T, int pos0, const int* dpos, int c0 = 0, int q0 = -1);
    void reserve(size_t weights, int n_attn, int n_recr);
    void body(int T, int pos0, bool sparse, bool all_logits, bool graph, bool deferred);
    void mtp_fast(const int* toks, int T, int pos0, int at, bool kv_only);
    void tok_back();
    bool mtp_fast_ok(int T) const;
    void mtp_body(int T, int pos0, bool sparse, bool logits, bool graph, bool kv_only = false);
    void head(const float* res, const float* norm, const DW& down, const DW& up, int n, int nv = 0);
    void attn_layer(const Layer& L, int T, int pos0, bool sparse, bool graph, const int* dpos = nullptr, bool kv_only = false, bool last_only = false);
    void ffn_layer(const Layer& L, int T);
    // expert streaming (experts.h): only used when not all experts fit on the card
    template <bool X> void ffn_layer_t(const Layer& L, int T);
    void load_experts(const std::vector<const GTensor*>& up, std::map<std::string, const uint8_t*>& dev, std::map<std::string, uint32_t>& ls_t, int n_all);
    void ex_prompt(const Layer& L, int T);
};

}  // namespace neo
