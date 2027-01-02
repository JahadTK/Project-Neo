// Project Neo: the model's non-matmul kernels. All take T tokens laid out token-major.
#pragma once
#include <functional>
#include <cstdint>
#include <cuda_runtime.h>
#include "matvec.h"
#include "kvs.h"

namespace neo {

// hyper-connections
void hc_init(const float* x0, float* res, int T, int n_embd, int hc, cudaStream_t st);
void hc_norm(const float* res, const float* w, float* xn, int T, int n_embd, int hc, float eps, cudaStream_t st);
void hc_lo(const float* li, int ld, int n_lo, int hc, bool has_inject, float* lo, float* inject, int T,
           cudaStream_t st);
void hc_mix(const float* xn, const float* gate, float* mixed, int T, int n_embd, int hc, cudaStream_t st);
bool shared_router_fusable(const DW& g, const DW& u, const DW& d, const DW& router);
void shared_gu_router(const DW& g, const DW& u, const float* wsg, const DW& router, const float* x, float* h, float* sg,
                      float* rlog, int T, cudaStream_t st);
void shared_down_q8l(const DW& d, const float* h, const float* sg, float* moe, int T, cudaStream_t st);
void hc_post(float* res, const float* out, const float* inject, int T, int n_embd, int hc, cudaStream_t st);
// hc_post, then hc_norm of the updated residual into xn (one launch, same values). prep: the mixer that reads xn next;
// if the half2 prompt GEMM runs it, xn's fp16 form is made in the same launch (NEO_HC_NORM_PREP)
// Returns whether xn was left out: then it holds only the 4 T scales, and hc_mix_prep makes it again from the residual on the way
bool hc_post_norm(float* res, const float* out, const float* inject, const float* w, float* xn, int T, int n_embd,
                  int hc, float eps, cudaStream_t st, const DW* prep = nullptr, const float* out2 = nullptr, bool may = false);  // may: leave it out
void hc_mix_prep(const float* res, const float* scales, const float* w, const float* gate, float* mixed, int T, cudaStream_t st);

// gated delta net
void gdn_conv(const float* qkvz, int ld, float* conv_state, const float* w, float* out, int T, int channels, bool commit,
              cudaStream_t st);
void gdn_gates(const float* ba, const float* dt, const float* a, float* beta, float* g, int T, int nvh,
               cudaStream_t st);
void gdn_delta(const float* qkv, float* state, const float* beta, const float* g, float* out, int T, int nkh, int nvh, bool commit,
               float eps, cudaStream_t st, float* kq = nullptr,
               float* blk = nullptr);  // blk (T * nkh * 272 floats): eight tokens at a time (k_gdn_delta8)  // kq: 2 T nkh 128 floats of scratch, for T >= 17
void gdn_out_norm(const float* o, const float* z, int ldz, const float* w, float* out, int T, int nvh, float eps,
                  cudaStream_t st);

// QSA attention. K/V cache per layer: [ctx][n_kv][256] as f16, or q8_0 blocks (Hadamard-rotated) when int8.
// KVView: kvs.h
// dpos: four positions per token (t, h, w, sequential), one block of max_T each; sect: the rope sections (M-RoPE)
void qsa_prep(const float* qf, const float* kin, const float* vin, const float* q_norm, const float* k_norm,
              float* q_out, KVView kv, const int* dpos, int T, int n_head, int n_kv, float eps, float rope_base,
              int n_rot, int max_T, const int* sect, cudaStream_t st);
// cells/ncell (optional): per token a list of cache positions to attend (QSA selection), ncell[t] < 0 = dense.
// dpos: device position of the first token; pos0 (host) sizes the grid unless nch_force > 0.
// ag: the combined rows go on through the gate (gate_sigmoid_mul) to the output matrix W; done: qsa_attend did that too, and out is not
// written, only its fp16 form for the prompt GEMM
bool mix_takes(int T);
// asks the next mixer to do route()'s work too (two linked cards, short windows; scratch().rjoin.done says whether it did)
void route_with_mixer(const DW& g, const DW& u, const float* wsg, const DW& router, float* h, float* sg, int* ids, float* w, int T, cudaStream_t st, bool one = false);
size_t mix_zeros();
struct Scratch;
void route_words(Scratch& S, cudaStream_t st);
bool mix_one(const DW& di, const DW& up, float* res, const float* out, const float* inject_in, const float* nw, float* mixed, float* inject_out, int T, float eps, const float* mail, unsigned* err, cudaStream_t st, unsigned mtag = 0, float* old4 = nullptr,
             const float* zeros = nullptr);  // mixj.cu. mtag, old4: two cards, the other's half comes as 4-byte values; zeros: nothing is under way, the residual as it is
bool route(const DW& g, const DW& u, const float* wsg, const DW& router, const float* x, float* h, float* sg, int* ids, float* w, int T, cudaStream_t st);
// several small copies from pinned system memory in one launch: words [off, off + n) of src to dst, one after the other
struct UpSeg {
    void* dst;
    int off, n;
};
constexpr int UP_SEGS = 12;
void upload(const uint32_t* src, const UpSeg* seg, int k, cudaStream_t st);
// the same from several places of pinned memory: n words from src to dst, in one launch
struct UpFrom {
    const void* src;
    void* dst;
    int n;
};
void upload_from(const UpFrom* seg, int k, cudaStream_t st);
// the draft layer's input matrix for 1 to 4 tokens (eh: mtp_prep's rows): the four streams' residual as the sum of f0 and f1; then the mixer that takes it from there, with what
// Scratch::join asks for (mix.cuh). false: not done
// rows [a0, a0 + n0) of W0 and [a1, a1 + n1) of W1 (bf16, 2,048 columns) times 1 to 4 rows x, into their places in y0 and y1: one launch (plein.cuh). false: not such matrices
bool ple_in(const DW& W0, const DW& W1, int a0, int n0, int a1, int n1, const float* x, int T, float* y0, float* y1, cudaStream_t st);
bool mtp_in(const DW& W, const float* eh, float* f0, float* f1, int T, cudaStream_t st);
bool mix_fresh(const DW& di, const DW& up, float* res, const float* f0, const float* f1, float* inject, const float* nw, float* mixed, int T, float eps, unsigned* err, cudaStream_t st);
// qsa_prep, the index keys' matrix and idx_pool in one launch, for short windows; false: not done
bool att_pre(const float* qf, const float* kin, const float* vin, const float* q_norm, const float* k_norm, float* q_out, KVView kv, const int* dpos, int T, int n_head, int n_kv, float eps,
             float rope_base, int n_rot, int max_T, const int* sect, const DW& Wi, const float* x, float* ring, uint8_t* pk, size_t kst, const float* w, const int* dpos_all, int max_ctx, cudaStream_t st);
// What an attention layer does before it attends (k_att_pre), for a launch that does it itself: the matrices' results and their norms, and the index keys' part (attidx.cuh)
struct AttPre {
    const float *qf = nullptr, *kin = nullptr, *vin = nullptr, *qn = nullptr, *kn = nullptr;
    const int* dpos = nullptr;
    int max_T = 0, n_rot = 0;
    float eps = 0.f, base = 0.f;
    int sect[4] = {};
    const float* rope = nullptr;   // rope_rows
    const uint16_t* Wi = nullptr;  // null: no index keys
    const float *x = nullptr, *w = nullptr;
    float* ring = nullptr;
    uint8_t* pk = nullptr;
    size_t kst = 0;
    const int* dpos_all = nullptr;
    int max_ctx = 0;
    unsigned long long* words = nullptr;
    unsigned tag = 0, *err = nullptr;
    const int* list = nullptr;     // idx_pick's: not every cell is read
    const int* list2 = nullptr;    // more than 4 tokens: that of the tokens from split on
    int split = 0;
    int tok0 = 0;                  // the first token's bit in it
    bool made = false;             // queries and the cache's rows are there already: only the list
};
// the indexer of a short window in one launch (idxpick.cuh)
struct PickPar {
    const uint16_t *Wk = nullptr, *Wq = nullptr;  // Wk null: the keys of the window are made already
    const float *x = nullptr, *wk = nullptr, *wq = nullptr, *rope = nullptr;
    float* ring = nullptr;
    uint8_t* pk = nullptr;
    size_t kst = 0;
    const int *dpos = nullptr, *dpos_all = nullptr;
    int max_T = 0, max_ctx = 0, n_rot = 0, top = 0;
    float eps = 0.f, base = 0.f;
    int sect[4] = {};
    unsigned long long* words = nullptr;
    unsigned *hist = nullptr, *clear = nullptr;
    int* list = nullptr;
    unsigned tag = 0, *err = nullptr;
};
size_t idx_pick_bytes();
bool idx_pick_fits(int T, int pos0, int heads, int dim, int top, int n_rot, const DW& Wk, const DW& Wq);
const int* idx_pick(PickPar a, int T, cudaStream_t st, int which = 0);  // the list, for AttPre
struct AttGate {
    const float* qf;
    const DW* W;
    bool done = false;
    // two cards, a short window: set, the output matrix may come in the same launch too, with its rows in y and on their way to the other card; sent says so
    float* y = nullptr;
    unsigned long long* mail = nullptr;
    unsigned tag = 0, *err = nullptr;
    bool sent = false;
    AttPre* pre = nullptr;  // set (att_one_fits): att_pre was not called, the attention does its work
};
void qsa_attend(const float* q, KVView kv, float* out, float* part, int pos0, const int* dpos, int T, int n_head,
                int n_kv, float scale, cudaStream_t st, const int* cells = nullptr, const int* ncell = nullptr,
                int lmax = 0, int nch_force = 0, int t1 = 0, int t2 = 0, int last = -1, AttGate* ag = nullptr);  // last: this group combines the chunk (-1: the one that ends it)
// t1, t2 (t2 > 0; cells lists, T > 16): only the tokens [t1, t2) of the chunk
// the rotation's cosines and sines of a window whose tokens have one position each (text, no picture before): row (position % ROPE_ROWS) of a table, HD / 2 cosines and as many sines; made a few
// hundred positions ahead. pos4: the window's four positions, max_T apart, in system memory. null: other positions
constexpr int ROPE_ROWS = 1024;
const float* rope_rows(const int* pos4, int max_T, int T, int n_rot, float base, cudaStream_t st);
// two cards, 1 to 3 tokens, every cell read: may qsa_attend do att_pre's work?
bool att_one_fits(int T, int pos0, const KVView& kv, int n_head, int n_kv, int n_rot, const DW& W, const DW& Wi);
void qsa_set_c(int on);  // prompt attention in k_qsa_attend_c (attnc.cu): 1, 0 k_qsa_attend_s, -1 NEO_ATTN_C (default 1). Same results

// QSA indexer (llama.cpp build_qsa_sel): blocks of kpool=4 cells, each scored by one pooled key = rope(rms(mean of
// the members' raw keys)) at the block's first position; a token at p sees floor((p+1)/4) blocks plus its
// (p+1)%4-cell tail; when it sees more than top_blocks blocks it attends to the top_blocks best plus the tail.
// kraw [T][128]: raw keys of this chunk; ring [4][128]: raw keys of the not yet pooled cells; pk [blocks][128].
// kst: bytes between groups of 1,024 blocks in pk; the keys are stored with pk_bits() bits (pkfmt.h)
// dpos: four positions per token (t, h, w, sequential), one block of max_T each; sect: the rope sections (M-RoPE)
// dpos_all: the four positions per sequence position (max_ctx each), for a pooled block whose first member is older
// rows of raw index keys kept a layer: the open block's up to 3 before a window must outlive all of its rows (16), as those may be rejected. (8 up to 1.2.1: one of them could be overwritten from
// 7 rows on)
constexpr int IDX_RING = 32;
void idx_pool(const float* kraw, float* ring, uint8_t* pk, size_t kst, const float* k_norm, const int* dpos, int T, float eps,
              float rope_base, int n_rot, int max_T, const int* dpos_all, int max_ctx, const int* sect, cudaStream_t st);
// q [T][heads][128] normalized+roped in place; cells [T][lmax], ncell [T]. scores: scratch of score_cap floats; the tokens are
// scored in as many groups as fit. pos0 < 0: not known to the host (graph capture), the whole context is covered
void idx_select(float* q, const float* q_norm, const uint8_t* pk, size_t kst, float* scores, size_t score_cap, int nvmax, int* cells, int* ncell,
                const int* dpos, int pos0, int T, int heads, int top_blocks, int lmax, float eps, float rope_base, int n_rot,
                int max_T, const int* sect, cudaStream_t st);
void gate_sigmoid_mul(float* o, const float* qf, int T, int n_head, int head_dim, cudaStream_t st);

// MoE
void router_topk(const float* logits, int* ids, float* w, int T, int n_expert, int n_used, cudaStream_t st);
bool moe_halves(const DW& g, const DW& d);  // halves of K-quant experts (two cards): moe_gate_up and moe_down have kernels for windows too
// wide windows on two cards: the pairs of tokens and experts grouped by expert (kqwin.cuh); yp[pair][2048], for moe_combine
struct GTile;
// two cards, 1 to 4 tokens: moe_gate_up, moe_down and shared_down_q8l in one launch (exone.cuh); sends the rows if there is mail. false: not for these matrices
bool experts_one(const DW& g, const DW& u, const DW& d, const DW& sd, const float* x, const int* ids, const float* w, const float* hs, const float* sg, float* y, int T, int n_used, cudaStream_t st);
// the same on one card for the small formats (exlow.cu); false: not done
bool experts_low(const DW& g, const DW& u, const DW& d, const DW& sd, const float* x, const int* ids, const float* w, const float* hs, const float* sg, float* y, int T, int n_used, cudaStream_t st);
bool experts_whole(const DW& g, const DW& u, const DW& d, const DW& sd, const float* x, const int* ids, const float* w, const float* hs, const float* sg, float* y, int T, int n_used, cudaStream_t st);  // whole experts in Q4_K to Q6_K, one card (exwhole.cu)
bool experts_half(const DW& g, const DW& u, const DW& d, const DW& sd, const float* x, const int* ids, const float* w, const float* hs, const float* sg, float* y, int T, int n_used, cudaStream_t st);  // on two cards (exhalf.cu)
bool moe_window_ok(const DW& g, const DW& u, const DW& d, int T, int n_used);
void moe_window(const DW& g, const DW& u, const DW& d, const float* x, const int* ids, float* h, float* yp, int T, int* order, GTile* tiles,
                int* ntiles, cudaStream_t st);
// Windows of 2 to 16 tokens with whole IQ2 / IQ3 experts on one card (wholek.cuh; NEO_GW=0: none of it). moe_share: what to use; 1: gate and
// up grouped by expert, the same bits as moe_gate_up; 2: down grouped by expert; 4: moe_down with slots, the same bits as 2 (a token's
// result must not depend on how many others are in the step). 1 and 2 need the list first. yp: room for [T * 8][2048]
size_t moe_share_bytes();
int moe_share(const DW& g, const DW& u, const DW& d, int T, int n_used);
void moe_share_list(const float* x, const int* ids, int T, void* list, cudaStream_t st);
void moe_share_gate_up(const DW& g, const DW& u, const float* x, float* h, void* list, int T, cudaStream_t st);
void moe_share_down(const DW& d, const float* h, const float* w, float* yp, float* y, void* list, int T, bool after_gate, cudaStream_t st);
void moe_gate_up(const DW& g, const DW& u, const float* x, const int* ids, float* h, int T, int n_used,
                 cudaStream_t st);
void moe_down(const DW& d, const float* h, const int* ids, const float* w, float* y, int T, int n_used,
              cudaStream_t st, bool slots = false);
// gdn_out_norm for the prompt GEMM that reads `out` next: true if only its fp16 form was made
bool gdn_out_prep(const float* o, const float* z, int ldz, const float* w, const float* out, int T, int nvh, float eps, const DW& W, cudaStream_t st);
void silu_mul(const float* g, const float* u, float* h, int n, cudaStream_t st);
// the same for the rows the matrix `down` reads next: only their fp16 form for the prompt GEMM (h is then not written; returns true)
bool silu_mul_prep(const float* g, const float* u, float* h, int rows, int K, const DW& down, cudaStream_t st);
void ffn_combine(float* moe, const float* sh, const float* sg, int T, int n_embd, cudaStream_t st);

// PLE: gate, the gated value, the normalized conv input; then the dilated conv and the residual update
void ple_apply(float* res, const float* key, const float* value, const float* nk, const float* nq,
               const float* nc, const float* conv_w, float* hist, float* scratch, int T, int n_embd, int hc,
               int kern, int dil, float eps, cudaStream_t st, bool commit = true,
               const std::function<void()>& before_conv = {});
void ple_commit(const float* B, const float* conv_w, float* hist, int n, int C, cudaStream_t st);

// misc
void bf16_rows_to_f32(const uint16_t* src, float* dst, int n, cudaStream_t st);
void iq4nl_rows_to_f32(const uint8_t* src, float* dst, int n, cudaStream_t st);  // IQ4_NL blocks, n a multiple of 32
void q8_rows_to_f32(const uint8_t* src, float* dst, int n, cudaStream_t st);  // Q8_0 blocks, n a multiple of 32

}  // namespace neo

namespace neo {
void mtp_prep(const float* x0, const float* hin, const float* enorm, const float* hnorm, float* eh, int T, int n_embd,
              int hc, float eps, cudaStream_t st);
}

#include "gemm.h"
namespace neo {
// expert kernels for windows grouped by expert (tiles from moe_build_tiles with tile width 16): each expert's rows
// are read and decoded once per window. eg/eu/yp are indexed by pair (token*n_used + slot).
void moe_gate_up_g(const DW& g, const DW& u, const float* x, const int* pairs, const int* toks, const GTile* tiles,
                   const int* ntiles, int max_tiles, float* eg, float* eu, cudaStream_t st);
void moe_down_g(const DW& d, const float* h, const int* pairs, const GTile* tiles, const int* ntiles, int max_tiles,
                float* yp, cudaStream_t st);
}
namespace neo {
// shared expert for small windows: moe[t] += (Wd silu(Wg x) (Wu x)) * sigmoid(w_sg . x), two launches
void shared_ffn(const DW& g, const DW& u, const DW& d, const float* wsg, const float* x, float* h, float* sg,
                float* moe, int T, cudaStream_t st);
}
namespace neo {
// hc mixer tail (hc_lo + up-projection + hc_mix) in one launch, for small windows
uint32_t i3l_repack(uint8_t* d, int64_t K, int64_t nrows, cudaStream_t st);
uint32_t d2l_repack(uint32_t type, uint8_t* d, int64_t K, int64_t nrows, cudaStream_t st);
uint32_t half_repack(uint32_t type, uint8_t* d, size_t rb, int64_t nrows, cudaStream_t st);  // two cards' "down" halves (half.cuh)
// round 7: hc_post_norm (mode 2) / hc_norm (mode 1) / nothing (mode 0) + down_inject matvec + hc_up_mix in one
// persistent launch (hctail.cuh); Q8L di (K = 4 n_embd, M = 256 or 260) and up (K = 256), T <= 8. False if not usable.
bool hc_tail(const DW& di, const DW& up, float* res, const float* out, const float* inject_in, const float* nw,
             float* xn, float* mixed, float* inject_out, int mode, int T, int n_embd, float eps, cudaStream_t st,
             const struct DuoMail* mail = nullptr);  // mail: out is this card's half of a sum, the other's comes there (duo.h)
void hc_tail_init();      // its scratch (allocated once)
size_t hc_tail_vram();    // bytes hc_tail_init takes
void hc_up_mix(const DW& up, const float* part, int P, int nr, bool has_inject, const float* xn, float* mixed, float* inject,
               int T, int n_embd, cudaStream_t st);
}
namespace neo {
// GDN core for small windows in one launch: beta/alpha from W_ba (BF16), gates, delta rule, gated RMS norm;
// writes beta and g (for the deferred-commit replay) and the normalized outputs
struct GdnKeep {
    static constexpr int N = 4;
    float* p[N] = {};  // where the state after token t goes
};
// the accepted tokens of the last window, which the next kernel applies to the state before its own (n = 0: none): their rows of the
// convolution's output, beta and g
struct GdnLazy {
    const float *c = nullptr, *b = nullptr, *g = nullptr;
    int n = 0;
};
bool gdn_lazy_ok(const DW& ba);
// two cards: gdn_fused, its output matrix W and the rows for the other card (mail) in one launch; y: this card's sums. false: not for this shape
bool gdn_out(const float* qkv, const float* x, const DW& ba, const float* dt, const float* a, float* state, const float* z, int ldz, const float* nw, int T, int nkh, int nvh, int K,
             float eps, bool commit, float* beta_out, float* g_out, cudaStream_t st, const GdnKeep* keep, const GdnLazy* lazy, const struct DW& W, float* y, unsigned long long* mail, unsigned tag,
             unsigned* err);
bool gdn_one(const float* qkv, const float* x, const DW& ba, const float* dt, const float* a, float* state, const float* z, int ldz, const float* nw, int T, int nkh, int nvh, int K, float eps,
             bool commit, float* beta_out, float* g_out, cudaStream_t st, const GdnLazy* lazy, const struct DW& W, float* y, unsigned long long* mail = nullptr, unsigned mtag = 0);  // mail: two cards
void gdn_fused(const float* qkv, const float* x, const DW& ba, const float* dt, const float* a, float* state,
               const float* z, int ldz, const float* nw, float* out, int T, int nkh, int nvh, int K, float eps,
               bool commit, float* beta_out, float* g_out, cudaStream_t st, const GdnKeep* keep = nullptr, const GdnLazy* lazy = nullptr);
void gdn_conv_commit(float* state, const float* x, int layers, int stride, int n, int C, cudaStream_t st);
}
