// Project Neo: model loading and the forward pass (qwen4exp, as in llama.cpp src/models/qwen4exp.cpp, MIT).
#include "model.h"
#include "ops.h"
#include "matvec.h"
#include "mem.h"
#include "gemm.h"
#include "sample.h"
#include "qtypes.h"
#include "util.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <atomic>
#include <fstream>
#include <thread>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <vector>

namespace neo {

// What one conversation on the card owns (a slot). Impl derives from it: its members are the conversation being served now,
// and use_seq() swaps another one in, which moves pointers only. One slot: there is never another.
struct SeqState {
    // state
    float* conv_state = nullptr;  // [n_recr][3][8192]
    float* ssm_state = nullptr;   // [n_recr][32][128][128]
    float* ple_hist = nullptr;    // [9][8192]
    void* kcache = nullptr;       // [n_attn][max_ctx][n_kv] rows
    void* vcache = nullptr;
    float *pk = nullptr, *ring = nullptr;  // the indexer's pooled keys; its open blocks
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
    float* h_keep = nullptr;  // residual rows of a shared step: each conversation's MTP catch-up overwrites res
    SeqState& seq() { return *this; }
    Workspace& ws() { return *this; }
    void use_ws(bool sm) {
        if (!two_ws || sm == small) return;
        std::swap(ws(), other);
        small = sm;
    }
    long lg_gen = 0;  // counts the calls that write logits (SeqState::lg_gen)

    size_t kv_row_bytes = 0;      // bytes of one (pos, kv head) row
    int kv_rows = 0;              // rows of a layer's K (or V) area: the context, or the ring when streaming
    size_t kst = 0;               // floats between groups of 1,024 index keys (idx.cu)
    std::vector<int> recr_index;  // layer -> index among GDN layers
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
    int last_V = 0, draft_V = 0;  // vocabulary of the last head call; of the MTP draft head (0: all)
    // draft set (NEO_DRAFT_SET): the chosen output rows gathered into dset_w; dset_map[i] = token id of row i
    DW dset_w;
    std::vector<int> dset_map;
    bool last_draft = false;  // the last head call used dset_w (sampled indices need dset_map)
    // n-gram table warming (NEO_NGRAM_WARM): a low-priority thread pages the mapped table into the page cache
    std::thread warm;
    std::atomic<bool> warm_stop{false};
    // NEO_NGRAM=ssd: the n-gram table is not read into memory; its rows come from the disk, and the token embedding is an
    // anonymous copy that memory pressure cannot evict
    bool ngram_ssd = false;
    std::vector<uint8_t> embd_copy;
    const uint8_t* embd = nullptr;
    int* d_tok = nullptr;
    float* d_p = nullptr;
    int* h_tok = nullptr;
    float* h_p = nullptr;
    cudaGraphExec_t mtp_graphs[2][2] = {};  // [logits][sparse], T = 1
    // deferred commit (draft verification): per GDN layer the conv inputs, conv outputs, beta and g of each token,
    // and the PLE conv inputs; commit(n) replays the first n tokens into the recurrent state
    float *pend_x = nullptr, *pend_c = nullptr, *pend_b = nullptr, *pend_g = nullptr, *pend_ple = nullptr;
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
    uint8_t* dset_mem = nullptr;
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
size_t page_bytes(int n_attn);  // of a conversation page, see pages.h
}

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
    im->arena_size = total;
    {
        int na = 0, nr = 0;
        for (int il = 0; il < n_all; ++il) (il < (int)hp.recurrent.size() && hp.recurrent[il] ? nr : na)++;
        load_draft_set(*im, output_rows_bytes(G), hp.n_vocab);
        reserve(total, na, nr);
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
            uint8_t* dst = im->arena + im->arena_used;
            if (t->name.find("ple_conv1d") != std::string::npos) {
                // BF16 -> f32
                std::vector<float> f(t->nelem());
                const uint16_t* s = (const uint16_t*)t->data;
                for (int64_t i = 0; i < t->nelem(); ++i) {
                    uint32_t u = ((uint32_t)s[i]) << 16;
                    memcpy(&f[i], &u, 4);
                }
                CK(cudaStreamSynchronize(im->st));
                CK(cudaMemcpy(dst, f.data(), f.size() * 4, cudaMemcpyHostToDevice));
                im->arena_used += (f.size() * 4 + 255) / 256 * 256;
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
    vram_weights = im->arena_used;
    // lane-sliced layouts (ls.cuh) for the dense matrices that only go through mm/matvec and the GEMM
    std::map<std::string, uint32_t> ls_t;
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
            if (!cand || !ls_of(t.type) || t.ne[0] % 2048 || t.ne[2] != 1) continue;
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
        for (auto& kv : dev) {
            const std::string& n = kv.first;
            const GTensor& t = G.need(n);
            const bool cand = ends(n, "_down_inject.weight") || ends(n, ".hc_attn_up.weight") ||
                              ends(n, ".hc_ffn_up.weight") || ends(n, "_shexp.weight");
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
    // D2L (d2l.cuh): the IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS expert matrices lane-sliced (gate and up share a type)
    if (env_int("NEO_D2L", 1) && !env_int("NEO_MOE_GROUPED", 0)) {
        const double t0 = now_s();
        size_t nb = 0, nm = 0;
        for (auto& kv : dev) {
            const std::string& n = kv.first;
            const GTensor& t = G.need(n);
            const size_t p = n.find("ffn_");
            if (p == std::string::npos || !d2l_of(t.type)) continue;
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
        return w;
    };
    auto F = [&](const std::string& n) { G.need(n); return (const float*)dev.at(n); };
    auto has = [&](const std::string& n) { return G.tensor(n) != nullptr; };
    if (env_int("NEO_GEMM_H2", 1)) {  // half2 prompt GEMM (default): every value of every matrix as d q - m, checked
        const double t0 = now_s();
        for (auto& kv : dev) {
            const GTensor& t = G.need(kv.first);
            if (t.type == T_F32 || t.type == T_F16 || t.type == T_BF16) continue;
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
        const StoreSizes want{page_bytes(n_attn), state_bytes(), n_attn};
        if (store->slab_bytes(SlabStore::PAGE) < want.page || store->slab_bytes(SlabStore::SNAP) < want.snap)
            throw std::runtime_error(fmt("the shared conversation store is too small for this model: pages %.1f MiB (need %.1f), snapshots %.1f MiB "
                                         "(need %.1f)", store->slab_bytes(SlabStore::PAGE) / 1048576.0, want.page / 1048576.0,
                                         store->slab_bytes(SlabStore::SNAP) / 1048576.0, want.snap / 1048576.0));
    } else {
        store.reset(make_local_store(page_bytes(n_attn), state_bytes(), (size_t)-1));
    }
    // loading is done with the lent buffers: clear them
    gpu_lend_end();
    for (auto& bl : im->blocks) CK(cudaMemset(bl.first, 0, bl.second));
    im->use_graphs = env_int("NEO_GRAPHS", 0) != 0 && !im->ks.on;  // off by default since 2026-12-09: plain launches measured faster (fresh +3.6%, edits +2%)
    im->prof = env_int("NEO_PROF", 0) != 0;
    im->prof_T = env_int("NEO_PROF_T", 1);
    im->embd = tok_embd->data;
    if (im->ngram_ssd) {
        im->embd_copy.assign(tok_embd->data, tok_embd->data + tok_embd->nbytes);
        im->embd = im->embd_copy.data();
        const uintptr_t a0 = (uintptr_t)tok_embd->data & ~(uintptr_t)4095, e0 = (uintptr_t)tok_embd->data + tok_embd->nbytes;
        madvise((void*)a0, e0 - a0, MADV_DONTNEED);
        const uintptr_t t = (uintptr_t)ple_table->data & ~(uintptr_t)4095;
        madvise((void*)t, ple_table->nbytes + ((uintptr_t)ple_table->data - t), MADV_RANDOM);  // no read-around: one page per row
        fprintf(stderr, "neo: n-gram table stays on disk (NEO_NGRAM=ssd), token embedding copied to RAM (%.1f GB)\n", tok_embd->nbytes / 1e9);
    } else if (env_int("NEO_NGRAM_WARM", 1)) {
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
    if (im->dset_mem) {  // the draft set's output rows gathered into one matrix
        DW w = output;
        w.M = im->draft_V;
        uint8_t* d = im->dset_mem;
        for (int i = 0; i < im->draft_V; ++i)
            CK(cudaMemcpy(d + (size_t)i * w.row_bytes, output.d + (size_t)im->dset_map[i] * output.row_bytes,
                          output.row_bytes, cudaMemcpyDeviceToDevice));
        w.d = d;
        im->dset_w = w;
        fprintf(stderr, "neo: draft set %s, %d tokens (%.1f MB)\n", getenv("NEO_DRAFT_SET"), im->draft_V, w.M * w.row_bytes / 1e6);
    }
    if (im->prof) im->use_graphs = false;

    size_t fr, tot;
    gpu_mem_info(&fr, &tot);
    const double kvb = 2.0 * n_attn * im->kv_rows * hp.n_kv * im->kv_row_bytes;
    fprintf(stderr, "neo: loaded in %.1f s: weights %.2f GB in VRAM, K/V %.2f GB (%s, %d ctx), batch %d, free %.0f MiB\n",
            now_s() - t0, vram_weights / 1e9, kvb / 1e9, opt.kv_int8 ? "int8" : "f16", opt.max_ctx, opt.max_batch, fr / 1048576.0);
}

namespace {
// ring size: the chunk, the dense range (positions below 2,051 are never wrapped) and the write-out margin
int kv_ring(int batch) {
    const int least = (batch + 2560 + 3) / 4 * 4;
    const int r = env_int("NEO_KV_RING", 0);
    return r > 0 ? std::max(least, r / 4 * 4) : least;
}
constexpr size_t PK_GROUP = (size_t)1024 * 128 * 4;  // bytes of the index keys of 4,096 tokens of one layer
// VRAM for the index keys of n tokens, all layers
size_t pool_keys(int n_attn, int n) { return (size_t)((n / 4) / 1024 + 1) * n_attn * PK_GROUP; }
// cache slots per layer next to the keys of n tokens
int pool_slots(size_t pool, int n_attn, int n) {
    const size_t k = pool_keys(n_attn, n);
    return k >= pool ? 0 : (int)((pool - k) / ((size_t)n_attn * KVS_BLOCK));
}
// tokens of K/V per layer in VRAM at position n
int kv_window_at(size_t pool, int n_attn, int ring, int ctx, int n) { return std::min(ctx, ring + 4 * std::min(ctx / 4 + 1, pool_slots(pool, n_attn, n))); }
size_t page_keys_at(int n_attn) { return (size_t)PAGE_BLOCKS * n_attn * KVS_BLOCK; }  // offset of the index keys in a page
size_t page_bytes(int n_attn) { return page_keys_at(n_attn) + (size_t)n_attn * PAGE_BLOCKS * 512; }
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
        im->ple_hist = im->fbuf((size_t)(hp.ple_kernel - 1) * hp.ple_ngram * hp.hc * hp.n_embd);
        im->kv_row_bytes = opt.kv_int8 ? (size_t)(hp.head_dim / 32) * 34 : (size_t)hp.head_dim * 2;
        im->kv_rows = pool > 0 ? kv_ring(batch) : ctx;
        const size_t kv_bytes = (size_t)n_attn * im->kv_rows * hp.n_kv * im->kv_row_bytes;
        im->kcache = im->dalloc(2 * kv_bytes, "K/V cache");
        im->vcache = (uint8_t*)im->kcache + kv_bytes;
        if (pool > 0) {
            Impl::Stream& K = im->ks;
            K.ring = im->kv_rows;
            K.blocks = ctx / 4 + 1;
            K.n_attn = n_attn;
            K.pool_bytes = pool;
            K.slots = std::min(K.blocks, pool_slots(pool, n_attn, 0));
            K.pool = (uint8_t*)im->dalloc(pool, "index keys and K/V blocks");
            im->pk = (float*)K.pool;
            im->kst = n_attn * (PK_GROUP / 4);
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
            im->pk = im->fbuf((size_t)n_attn * (ctx / 4 + 1) * hp.idx_dim);
            im->kst = PK_GROUP / 4;
        }
        im->ring = im->fbuf((size_t)n_attn * 8 * hp.idx_dim);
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
    im->qkvz = im->fbuf((size_t)T * (C + hp.ssm_vh * hp.ssm_state + C + 2 * hp.ssm_vh * hp.ssm_state));
    im->ba = im->fbuf((size_t)T * 2 * hp.ssm_vh);
    im->conv_out = im->qkvz + (size_t)T * (C + hp.ssm_vh * hp.ssm_state);
    im->beta = im->fbuf((size_t)T * hp.ssm_vh);
    im->g = im->fbuf((size_t)T * hp.ssm_vh);
    im->gdn_o = im->conv_out + (size_t)T * C;
    im->gdn_n = im->gdn_o + (size_t)T * hp.ssm_vh * hp.ssm_state;
    // qf, qatt, att_o in one region of T*16384 floats, shared with yp and the MTP input eh_in
    im->qf = im->fbuf((size_t)T * (hp.n_head * 2 * hp.head_dim + 2 * hp.n_head * hp.head_dim));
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
    im->tiles = (GTile*)im->dalloc(((size_t)moe_max_tiles(T, hp.n_used, hp.n_expert, 16) + hp.n_expert) * sizeof(GTile));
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
        const size_t region = (size_t)T * (C + hp.ssm_vh * hp.ssm_state + C + 2 * hp.ssm_vh * hp.ssm_state);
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
    im->d_rows = (uint16_t*)im->dalloc((size_t)T * (E + hp.ple_heads * hp.ple_dim) * 2);
    im->d_embd_override = (float*)im->dalloc((size_t)T * E * 4);  // image rows, when there are any
    if (im->draft_V && !im->dset_map.empty())
        im->dset_mem = (uint8_t*)im->dalloc((size_t)im->draft_V * im->dset_row, "draft head");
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
    if (opt.max_batch < 0 || opt.max_batch > 4096) throw std::runtime_error(fmt("batch %d: must be 1 to 4096", opt.max_batch));
    if (opt.max_ctx < 64) throw std::runtime_error(fmt("context %d: must be at least 64 tokens", opt.max_ctx));
    size_t fr, tot;
    gpu_mem_info(&fr, &tot);
    // left to the driver: kernel stacks, pooling of small allocations (measured: 2-6 MiB)
    const size_t margin = (size_t)env_int("NEO_VRAM_MARGIN", 24) << 20;
    size_t smargin = std::max(margin, (size_t)env_int("NEO_KV_MARGIN", 150) << 20);  // streaming takes all but this
    const double MB = 1048576.0;
    const int NS = std::max(1, opt.slots);
    auto kvb = [&](int rows) { return (size_t)2 * n_attn * rows * hp.n_kv * im->kv_row_bytes; };
    im->kv_row_bytes = opt.kv_int8 ? (size_t)(hp.head_dim / 32) * 34 : (size_t)hp.head_dim * 2;
    auto need = [&](int ctx, int b, size_t pool = 0) {
        // streaming: the driver's page tables for the mapped system memory come on top (14 MiB for 9.4 GB)
        const size_t maps = pool ? (size_t)NS * n_attn * (ctx / 4 + 1) * KVS_BLOCK / 512 : 0;
        return gpu_round(weights) + alloc_buffers(n_attn, n_recr, ctx, b, pool, true) + (pool ? smargin : margin) + maps;
    };
    const int mode = NS > 1 && opt.kv_int8 ? 1 : opt.kv_int8 ? (getenv("NEO_KV_STREAM") ? env_int("NEO_KV_STREAM", -1) : opt.kv_stream) : 0;
    const int want = env_int("NEO_KV_WINDOW", opt.kv_window);
    const bool explicit_stream = mode == 1 || want > 0 || NS > 1;  // several slots: parking needs streaming
    const size_t GR = (size_t)2 << 20;
    auto least = [&](int ctx) { return gpu_round(pool_keys(n_attn, ctx) + (size_t)n_attn * KVS_BLOCK * std::min(KV_MIN_SLOTS, ctx / 4 + 1)); };
    // the pool that fits at batch b, no larger than everything would need; 0: too small to stream
    auto pool_for = [&](int ctx, int b) -> size_t {
        const size_t all = gpu_round(pool_keys(n_attn, ctx) + (size_t)n_attn * KVS_BLOCK * (ctx / 4 + 1));
        if (want > 0) {  // the window with the context full
            const size_t p = std::min(all, pool_keys(n_attn, ctx) + (size_t)n_attn * KVS_BLOCK * std::max(64, (want - kv_ring(b)) / 4));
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
    std::vector<int> cand = autob ? std::vector<int>{2048, 1024, 512} : std::vector<int>{opt.max_batch};
    int pick = 0;
    size_t pool = 0;
    if (!explicit_stream)
        for (int b : cand) {
            if (need(opt.max_ctx, b) <= fr) {
                pick = b;
                break;
            }
            if (mode < 0 && b <= 1024 && autob) break;  // smaller batches: streaming at a larger one is faster
        }
    auto stream = [&] {
        for (int b : cand)
            if ((pool = pool_for(opt.max_ctx, b)) > 0) return b;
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
        const size_t host1 = (size_t)(opt.max_ctx / PAGE_TOKENS + 1) * page_bytes(n_attn);
        K.host_bytes = NS * host1;
        const size_t avail = mem_available(), keep = (size_t)2 << 30;
        if (avail && K.host_bytes + keep > avail)
            throw std::runtime_error(fmt("a context of %d tokens keeps up to %.1f GB of K/V in pinned system memory, but only %.1f GB is available "
                                         "(2 GB is left for the rest). A context of %zu tokens would fit", opt.max_ctx, K.host_bytes / 1e9, avail / 1e9,
                                         avail > keep ? (avail - keep) / NS / page_bytes(n_attn) * PAGE_TOKENS : (size_t)0));
        const size_t table = ple_table->nbytes + tok_embd->nbytes;
        if (NS > 1) fprintf(stderr, "neo: %d conversations at once, each with its own context of %d tokens and its own part of the VRAM%c", NS, opt.max_ctx, 10);
        fprintf(stderr, "neo: K/V streaming: VRAM keeps %d tokens of each layer, %d with the context full (the newest %d and the blocks used "
                "last); older ones are read from system memory (pinned as the conversation grows, %.1f GB when full)%c", kv_window_at(pool, n_attn, kv_ring(pick), opt.max_ctx, 0),
                kv_window_at(pool, n_attn, kv_ring(pick), opt.max_ctx, opt.max_ctx), kv_ring(pick), K.host_bytes / 1e9, 10);
        if (avail && K.host_bytes + table > avail)
            fprintf(stderr, "neo: note: that leaves %.0f GB for the page cache, less than the %.0f GB n-gram table: some rows will come "
                    "from the disk%c", (avail - K.host_bytes) / 1e9, table / 1e9, 10);
    }
    if (pick != cand[0])
        fprintf(stderr, "neo: reading prompts %d tokens at a time instead of %d: not enough VRAM for more (%.0f MiB free, context %d)%c", pick,
                cand[0], fr / MB, opt.max_ctx, 10);
    opt.max_batch = pick;
    const size_t planned = need(opt.max_ctx, pick, pool) - (pool ? smargin : margin);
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
    im->h_tok = (int*)hp_alloc(Impl::LOGIT_T * sizeof(int));
    im->h_p = (float*)hp_alloc(Impl::LOGIT_T * sizeof(float));
    for (int q = NS - 1; q >= 0 && pool > 0; --q) {
        const size_t host = im->ks.host_bytes;
        use_seq(q);
        Impl::Stream& K = im->ks;
        K.on = true;
        K.host_bytes = std::max(K.host_bytes, host);
        K.h_pt = (uint8_t**)hp_alloc((size_t)(opt.max_ctx / PAGE_TOKENS + 2) * 8);
        K.res = (int*)hp_alloc(16);
        K.stage = (int)(im->iscore_cap * 4 / KVS_BLOCK);  // the indexer's score scratch, free once the blocks are selected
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
    on_layer();
    use_seq(q);
    I.use_ws(sm);
    I.last_V = V;
    I.copy_logits = cl;
    I.ext_logits = ext;
    I.embd_override = ov;
    I.embd_override_n = on;
}

void Model::activate() {
    CK(cudaSetDevice(opt.device));
    set_current_scratch(&scratch);
}

Model::~Model() {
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
    drop(scratch.hct_bar);
    drop(scratch.dense_tiles);
    drop(scratch.dense_n);
    if (im->h_rows) cudaFreeHost(im->h_rows);
    if (im->up_ev) cudaEventDestroy(im->up_ev);
    if (im->two_ws) cudaFreeHost(im->other.h_rows), cudaEventDestroy(im->other.up_ev);
    if (im->st) cudaStreamDestroy(im->st);
}

void Model::set_positions(const int* pos4, int n, int delta) {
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

void Model::set_embed_override(const float* rows, int n_rows) {
    im->embd_override = rows;
    im->embd_override_n = rows ? n_rows : 0;
}

void Model::warm_up() {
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
            {I.ring, n_attn * 8 * hp.idx_dim * 4},
            {I.mtp_pending, (size_t)hp.hc * hp.n_embd * 4},
            {I.logits, (size_t)hp.n_vocab * 4}};
}
size_t Model::state_bytes() const {
    size_t n = 0;
    for (auto& p : state_parts(*this)) n += p.n;
    return n;
}

// The same two sizes as page_bytes() and state_bytes(), from the file alone: the pool makes one store for every card before
// the first model loads, so it cannot ask a loaded model. Both use the same formulas, and Model's constructor checks the
// store it is given against them, so a disagreement shows up at load rather than as a wrong page later.
Model::StoreSizes Model::store_sizes(const std::string& path, bool mtp) {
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
    s.page = page_bytes(n_attn);
    const int C = 2 * hp.ssm_kh * hp.ssm_state + hp.ssm_vh * hp.ssm_state;
    s.snap = (size_t)n_recr * 3 * C * 4 + (size_t)n_recr * hp.ssm_vh * hp.ssm_state * hp.ssm_state * 4 +
             (size_t)(hp.ple_kernel - 1) * hp.ple_ngram * hp.hc * hp.n_embd * 4 + (size_t)n_attn * 8 * hp.idx_dim * 4 +
             (size_t)hp.hc * hp.n_embd * 4 + (size_t)hp.n_vocab * 4;
    return s;
}
// what stands in place of a snapshot's logits when they were not at hand any more (two quiet NaNs no computation gives)
static const uint32_t NO_LOGITS[2] = {0x7fc04e45, 0x7fc04f21};
void Model::save_state(uint8_t* h, int pos) {
    Impl& I = *im;
    // the logits are a conversation's own only until the next call writes some: a draft of its own, or another conversation's step
    const bool have = pos >= 0 && I.SeqState::lg_gen == I.Impl::lg_gen && I.lg_pos == pos;
    for (auto& p : state_parts(*this)) {
        if (p.p == I.logits && pos >= 0 && !have) {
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
    return memcmp(h + state_bytes() - (size_t)hp.n_vocab * 4, NO_LOGITS, 8) != 0;
}
void Model::load_state(const uint8_t* h) {
    for (auto& p : state_parts(*this)) {
        CK(cudaMemcpyAsync(p.p, h, p.n, cudaMemcpyHostToDevice, im->st));
        h += p.n;
    }
    im->last_V = hp.n_vocab;
    im->last_draft = false;
    im->col0 = 0;
    ++im->Model::Impl::lg_gen;
    CK(cudaStreamSynchronize(im->st));
}

void Model::reset() {
    const int C = 2 * hp.ssm_kh * hp.ssm_state + hp.ssm_vh * hp.ssm_state;
    int n_recr = 0;
    for (auto& L : layers) n_recr += L.recr && (&L - &layers[0]) < hp.n_layer;
    CK(cudaMemsetAsync(im->conv_state, 0, (size_t)n_recr * 3 * C * 4, im->st));
    CK(cudaMemsetAsync(im->ssm_state, 0, (size_t)n_recr * hp.ssm_vh * hp.ssm_state * hp.ssm_state * 4, im->st));
    CK(cudaMemsetAsync(im->ple_hist, 0, (size_t)(hp.ple_kernel - 1) * hp.ple_ngram * hp.hc * hp.n_embd * 4, im->st));
    im->history.clear();
    if (im->ks.on) {
        Impl::Stream& K = im->ks;
        for (int id : K.pages) store->unref(id);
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
    if (T >= g_gemm_min) {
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
    const size_t rb = (size_t)hp.ple_dim * 2;
    for (int t = 0; t < T; ++t) {
        ngram_rows(seq, pos + t, rows);
        for (int h = 0; h < hp.ple_heads; ++h) {
            const uintptr_t a = (uintptr_t)ple_table->data + rows[h] * rb, p = a & ~(uintptr_t)4095;
            madvise((void*)p, a + rb - p, MADV_WILLNEED);  // starts the read and returns
        }
    }
}

void Model::forward(const int* tokens, int T, int pos0, float* logits_host, bool all_logits, bool deferred) {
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
            forward(tokens + c, n, pos0 + c, all_logits ? logits_host + (size_t)c * hp.n_vocab : logits_host,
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
    uint16_t* hpl = I.h_rows + (size_t)I.max_T * E;
#ifdef NEO_TIMING
    const double tng0 = now_s();
#endif
    if (I.ngram_ssd) prefetch_rows(I.history.data(), pos0, T);  // all pages at once, so the copies below wait for one parallel read
    size_t rows[64];
    const bool ov = I.embd_override && I.embd_override_n >= T;
    for (int t = 0; t < T; ++t) {
        if (!ov) memcpy(he + (size_t)t * E, I.embd + (size_t)real_tok(tokens[t]) * E * 2, E * 2);
        ngram_rows(I.history.data(), pos0 + t, rows);
        for (int h = 0; h < NH; ++h) memcpy(hpl + ((size_t)t * NH + h) * D, ple_table->data + rows[h] * D * 2, D * 2);
    }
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
    // four separate blocks of max_ctx, not one contiguous run
    for (int k = 0; k < 4; ++k)
        CK(cudaMemcpyAsync(I.d_pos_all + (size_t)k * opt.max_ctx, I.h_pos_all + (size_t)k * opt.max_ctx,
                           (size_t)(pos0 + T) * sizeof(int), cudaMemcpyHostToDevice, st));
    // two copies of the rows in use: one copy over both areas would move max_batch embedding rows (4 MB at batch 1024, 8 MB
    // at 2048) on every decode step
    CK(cudaMemcpyAsync(I.d_rows, I.h_rows, (size_t)T * E * 2, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(I.d_rows + (size_t)I.max_T * E, hpl, (size_t)T * NH * D * 2, cudaMemcpyHostToDevice, st));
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
                const uint16_t* r = (const uint16_t*)(I.embd + (size_t)tokens[t] * E * 2);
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
    for (int k = 0; k < 4; ++k)
        CK(cudaMemcpyAsync(I.d_pos + (size_t)k * I.max_T, I.h_pos + (size_t)k * I.max_T, (size_t)T * sizeof(int),
                           cudaMemcpyHostToDevice, st));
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
        CK(cudaStreamSynchronize(st));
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
    CK(cudaStreamSynchronize(st));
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
    if (nlog <= opt.logit_rows) {
        CK(cudaStreamSynchronize(st));
        if (logits_host) memcpy(logits_host, I.h_logits, (size_t)nlog * hp.n_vocab * 4);
    }
}

// One step for several conversations: each brings a verify window of 2 to 8 tokens (its last token and its drafts), all of them
// together at most 16 columns. Deferred, all logits: conversation i's rows start at its column (Seg::c, set here), and
// with use_seq(i) current, sample(), logprobs(), resample(), commit() and mtp_catchup() work on them. A conversation's
// rows are computed as in a step of its own: what is joined is what does not mix columns.
void Model::forward_segs(std::vector<Seg>& segs) {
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
    uint16_t* hpl = I.h_rows + (size_t)I.max_T * E;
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
            memcpy(he + (size_t)c * E, I.embd + (size_t)real_tok(s.tokens[t]) * E * 2, E * 2);
            ngram_rows(I.history.data(), s.pos0 + t, rows);
            for (int h = 0; h < NH; ++h) memcpy(hpl + ((size_t)c * NH + h) * D, ple_table->data + rows[h] * D * 2, D * 2);
        }
        fill_positions(s.pos0, s.T, s.c);
        for (int k = 0; k < 4; ++k)
            CK(cudaMemcpyAsync(I.d_pos_all + (size_t)k * opt.max_ctx, I.h_pos_all + (size_t)k * opt.max_ctx,
                               (size_t)(s.pos0 + s.T) * sizeof(int), cudaMemcpyHostToDevice, st));
    }
    I.rows_ok = false;
    CK(cudaMemcpyAsync(I.d_rows, I.h_rows, (size_t)T * E * 2, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(I.d_rows + (size_t)I.max_T * E, hpl, (size_t)T * NH * D * 2, cudaMemcpyHostToDevice, st));
    for (int k = 0; k < 4; ++k)
        CK(cudaMemcpyAsync(I.d_pos + (size_t)k * I.max_T, I.h_pos + (size_t)k * I.max_T, (size_t)T * sizeof(int),
                           cudaMemcpyHostToDevice, st));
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
        bf16_rows_to_f32(I.d_rows, I.x0, T * E, st);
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
    const float* pend = nullptr;  // block output whose hc_post is still to be applied by the next hc_pre
    auto hc_pre = [&](const float* nw, const DW& di, const DW& upw) {
        if (tail && hc_tail(di, upw, I.res, pend, I.inject, nw, I.xn, I.mixed, I.inject, pend ? 2 : (normed ? 0 : 1), T,
                            E, hp.eps, st)) {
            pend = nullptr;
            normed = false;
            return;
        }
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
            hc_mix(I.xn, I.gate, I.mixed, T, E, hp.hc, st);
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
    const bool yields = on_layer && T > Impl::GRAPH_T && !graph;
    for (int il = 0; il < hp.n_layer; ++il) {
        const Layer& L = layers[il];
        if (yields && il > 0) between_layers();
        if (L.ple) {
            bf16_rows_to_f32(I.d_rows + (size_t)I.max_T * E, I.ple_emb, T * NH * D, st);
            mmj(segs, L.ple_key, I.ple_emb, I.ple_key, T, HC, st);
            mmj(segs, L.ple_value, I.ple_emb, I.ple_val, T, E, st);
            each([&](int c, int n) {
                ple_apply(I.res + (size_t)c * HC, I.ple_key + (size_t)c * HC, I.ple_val + (size_t)c * E, L.ple_norm_key, L.ple_norm_query,
                          L.ple_norm_conv, L.ple_conv, I.ple_hist, I.ple_scr, n, E, hp.hc, hp.ple_kernel, hp.ple_ngram, hp.eps, st, !deferred);
                if (deferred)
                    CK(cudaMemcpyAsync(I.pend_ple + (size_t)c * HC, I.ple_scr + (size_t)n * HC, (size_t)n * HC * 4, cudaMemcpyDeviceToDevice, st));
            });
        }

        hc_pre(L.hc_attn_norm, L.hc_attn_di, L.hc_attn_up);
        MARK("hc_pre_attn");
        if (L.recr) {
            const int ri = I.recr_index[il];
            MARKF("f_hc_mix");
            mmj(segs, L.qkvz, I.mixed, I.qkvz, T, C + VD, st);
            MARKF("f_qkvz");
            const bool fused = T < g_gemm_min && g_fused_gdn && L.ba.type == T_BF16;
            if (!fused) {
                mmj(segs, L.ba, I.mixed, I.ba, T, 2 * hp.ssm_vh, st);
                gdn_gates(I.ba, L.dt, L.ssm_a, I.beta, I.g, T, hp.ssm_vh, st);
            }
            MARK("gdn_in_mm");
            each([&](int c, int n) {
                float* sstate = I.ssm_state + (size_t)ri * hp.ssm_vh * hp.ssm_state * hp.ssm_state;
                const float* qk = I.qkvz + (size_t)c * (C + VD);
                float *co = I.conv_out + (size_t)c * C, *be = I.beta + (size_t)c * hp.ssm_vh, *gg = I.g + (size_t)c * hp.ssm_vh;
                gdn_conv(qk, C + VD, I.conv_state + (size_t)ri * 3 * C, L.conv_w, co, n, C, !deferred, st);
                MARKF("f_gdn_conv");
                if (fused)
                    gdn_fused(co, I.mixed + (size_t)c * E, (const uint16_t*)L.ba.d, L.dt, L.ssm_a, sstate, qk + C, C + VD,
                              L.ssm_norm, I.gdn_n + (size_t)c * VD, n, hp.ssm_kh, hp.ssm_vh, E, hp.eps, !deferred, be, gg, st);
                else
                    gdn_delta(co, sstate, be, gg, I.gdn_o + (size_t)c * VD, n, hp.ssm_kh, hp.ssm_vh, !deferred, hp.eps, st,
                              I.qf);  // the attention buffers are free here
            });
            if (deferred) {
                const size_t o = (size_t)ri * Impl::GRAPH_T;
                CK(cudaMemcpy2DAsync(I.pend_x + o * C, C * 4, I.qkvz, (size_t)(C + VD) * 4, C * 4, T,
                                     cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(I.pend_c + o * C, I.conv_out, (size_t)T * C * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(I.pend_b + o * hp.ssm_vh, I.beta, (size_t)T * hp.ssm_vh * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(I.pend_g + o * hp.ssm_vh, I.g, (size_t)T * hp.ssm_vh * 4, cudaMemcpyDeviceToDevice, st));
            }
            MARKF("f_gdn_delta");
            if (!fused) gdn_out_norm(I.gdn_o, I.qkvz + C, C + VD, L.ssm_norm, I.gdn_n, T, hp.ssm_vh, hp.eps, st);
            MARK("gdn_core");
            mmj(segs, L.ssm_out, I.gdn_n, I.blk_out, T, E, st);
            MARK("gdn_out_mm");
        } else {
            attn_layer(L, T, pos0, sparse, graph);
            MARK("attn");
        }
        if (tail)
            pend = I.blk_out;
        else if (post_norm) {
            hc_post_norm(I.res, I.blk_out, I.inject, L.hc_ffn_norm, I.xn, T, E, hp.hc, hp.eps, st, prep(L.hc_ffn_di));
            normed = true;
        } else
            hc_post(I.res, I.blk_out, I.inject, T, E, hp.hc, st);

        hc_pre(L.hc_ffn_norm, L.hc_ffn_di, L.hc_ffn_up);
        MARK("hc_pre_ffn");
        ffn_layer(L, T);
        MARK("ffn");
        if (dump_now) {
            std::vector<float> h((size_t)dump_n * E);
            CK(cudaMemcpyAsync(h.data(), I.moe + (size_t)(dump_a - pos0) * E, h.size() * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            if (FILE* f = fopen((std::string(dump_res) + "/ffn_out-" + std::to_string(il) + ".f32").c_str(), "wb")) {
                fwrite(h.data(), 4, h.size(), f);
                fclose(f);
            }
        }
        if (tail && il + 1 < hp.n_layer && !layers[il + 1].ple)
            pend = I.moe;
        else if (post_norm && il + 1 < hp.n_layer && !layers[il + 1].ple) {
            hc_post_norm(I.res, I.moe, I.inject, layers[il + 1].hc_attn_norm, I.xn, T, E, hp.hc, hp.eps, st,
                         prep(layers[il + 1].hc_attn_di));
            normed = true;
        } else
            hc_post(I.res, I.moe, I.inject, T, E, hp.hc, st);
        MARK("hc_post");
    }

    // the MTP head reads this residual (h_nextn) of the last token
    CK(cudaMemcpyAsync(I.h_last, I.res + (size_t)(T - 1) * HC, (size_t)HC * 4, cudaMemcpyDeviceToDevice, st));

    // the final mixer is the output norm; then the head
    MARK("layers_end");
    const int t_first = all_logits ? 0 : T - 1;
    for (int t0 = t_first; t0 < T; t0 += opt.logit_rows) {
        const int n = std::min(opt.logit_rows, T - t0);
        head(I.res + (size_t)t0 * HC, head_norm, head_down, head_up, n);
        if (!I.copy_logits) {
        } else if (T - t_first <= opt.logit_rows)
            CK(cudaMemcpyAsync(I.h_logits, I.logits, (size_t)n * hp.n_vocab * 4, cudaMemcpyDeviceToHost, st));
        else
            CK(cudaMemcpyAsync(I.ext_logits + (size_t)(t0 - t_first) * hp.n_vocab, I.logits,
                               (size_t)n * hp.n_vocab * 4, cudaMemcpyDeviceToHost, st));
    }
    MARK("head");
}

// final hc mixer of n residual rows, then the output head into I.logits
void Model::head(const float* res, const float* norm, const DW& down, const DW& up, int n, int nv) {
    Impl& I = *im;
    cudaStream_t st = I.st;
    const int E = hp.n_embd, HC = hp.hc * E, n_lo = hp.hc_lr;
    ++I.Impl::lg_gen;
    if (!I.segs.empty()) {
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
    if (nv <= 0 || nv >= hp.n_vocab) {
        mm(output, I.mixed, I.logits, n, hp.n_vocab, st);
        I.last_draft = false;
        I.last_V = hp.n_vocab;
    } else {
        const bool ds = I.dset_w.d && nv == I.draft_V;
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
    const int fit = std::min(K.slots, pool_slots(K.pool_bytes / 256 * 256, K.n_attn, pos0 + T));
    for (int l = 0; l < K.n_attn; ++l)
        if (K.cur[l] > fit) {
            kvs_drop({K.slot_of + (size_t)l * K.blocks, K.blk_of + (size_t)l * K.slots, K.used + (size_t)l * K.slots, 0}, fit, K.cur[l], I.st);
            K.cur[l] = fit;
        }
    if (K.lo[ai] > K.flushed[ai]) write_out(ai, std::max(K.lo[ai], std::min(K.lo[ai] + KV_FLUSH, (pos0 - 32) / 4 * 4)));
    kv.lo = K.lo[ai];
    return kv;
}

KVView Model::kv_base(int ai) {
    Impl& I = *im;
    KVView kv;
    kv.int8 = opt.kv_int8;
    const size_t layer = (size_t)ai * I.kv_rows * hp.n_kv * I.kv_row_bytes;
    kv.k = (uint8_t*)I.kcache + layer;
    kv.v = (uint8_t*)I.vcache + layer;
    Impl::Stream& K = I.ks;
    if (!K.on) return kv;
    kv.ring = K.ring;
    kv.lo = K.lo[ai];
    kv.slot = K.slot_of + (size_t)ai * K.blocks;
    kv.ck = K.pool + K.pool_bytes / 256 * 256 - (size_t)(ai + 1) * KVS_BLOCK;
    kv.cv = kv.ck + KVS_HALF;
    kv.cstep = -(long)K.n_attn * KVS_BLOCK;
    kv.sk = (uint8_t*)I.iscore;
    kv.sv = kv.sk + (size_t)K.stage * KVS_HALF;
    kv.pages = K.d_pt;
    kv.hstep = (size_t)K.n_attn * KVS_BLOCK;
    kv.hoff = (size_t)ai * KVS_BLOCK;
    return kv;
}

// pages for the first n tokens of the running sequence
void Model::need_pages(int n) {
    Impl::Stream& K = im->ks;
    const size_t want = (size_t)(n + PAGE_TOKENS - 1) / PAGE_TOKENS, had = K.pages.size();
    if (want <= had) return;
    while (K.pages.size() < want) {
        const int id = store->get(SlabStore::PAGE, true);
        if (id < 0)
            throw std::runtime_error(fmt("out of system memory for older K/V at %d tokens (%.1f GB held, %.1f GB available)", n,
                                         store->used() / 1e9, mem_available() / 1e9));
        K.h_pt[K.pages.size()] = store->ptr(id);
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
    kvs_keys(im->pk + (size_t)ai * (PK_GROUP / 4), im->kst, K.d_pt, page_keys_at(K.n_attn) + (size_t)ai * PAGE_BLOCKS * 512, b0, b1, true, im->st);
    K.flushed[ai] = end;
}

// attention of tokens that select cells outside the ring
void Model::kv_attend(const KVView& kv0, int ai, int T, int pos0, const int* dpos, int c0) {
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
        qsa_attend(I.qatt + (size_t)c0 * HH, kv, I.att_o + (size_t)c0 * HH, I.part, pos0, dpos + 3 * I.max_T, T, hp.n_head, hp.n_kv, scale, st,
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
    const bool copy = pos % PAGE_TOKENS && K.pages.size() >= np && store->refs(K.pages[np - 1]) > 1;
    if (K.pages.size() > np || copy) CK(cudaStreamSynchronize(I.st));
    for (; K.pages.size() > np; K.pages.pop_back()) store->unref(K.pages.back());
    if (copy) {
        K.pages[np - 1] = own_page(K.pages[np - 1]);
        K.h_pt[np - 1] = store->ptr(K.pages[np - 1]);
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
    Impl::Stream& K = im->ks;
    // the last block may be open: its rows so far go out with it, its raw index keys are part of the state snapshot
    for (int ai = 0; ai < K.n_attn; ++ai) write_out(ai, (pos + 3) / 4 * 4);
    CK(cudaStreamSynchronize(im->st));
    std::vector<int> p;
    p.swap(K.pages);
    return p;
}

std::vector<int> Model::share_pages(int pos) {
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
    for (int id : p) store->ref(id);
    return p;
}

size_t Model::kv_host_bytes() const { return im->ks.on ? im->ks.host_bytes : 0; }
size_t Model::page_count() const { return im->ks.pages.size(); }

// a private copy of a page that others use too; gives up one reference to the original
int Model::own_page(int id) {
    const int c = store->get(SlabStore::PAGE, true);
    if (c < 0) throw std::runtime_error("out of system memory for a conversation's last page");
    memcpy(store->ptr(c), store->ptr(id), store->slab_bytes(SlabStore::PAGE));
    store->unref(id);
    return c;
}

void Model::resume_seq(const std::vector<int>& from, int pos, const int* tokens, bool taken) {
    Impl& I = *im;
    Impl::Stream& K = I.ks;
    reset();
    I.history.resize(pos);
    for (int i = 0; i < pos; ++i) I.history[i] = real_tok(tokens[i]);
    const size_t np = (size_t)(pos + PAGE_TOKENS - 1) / PAGE_TOKENS;
    if (from.size() < np) throw std::runtime_error("resume: pages missing");
    for (size_t i = 0; i < np; ++i) {
        int id = from[i];
        store->ref(id);
        if (i + 1 == np && pos % PAGE_TOKENS && store->refs(id) > (taken ? 2 : 1)) id = own_page(id);  // this sequence will write in it
        K.h_pt[i] = store->ptr(id);
        K.pages.push_back(id);
    }
    CK(cudaMemcpyAsync(K.d_pt, K.h_pt, np * 8, cudaMemcpyHostToDevice, I.st));
    const int a = (std::max(0, pos - K.ring + 4) + 3) / 4 * 4;
    for (int ai = 0; ai < K.n_attn; ++ai) {
        kvs_keys(I.pk + (size_t)ai * (PK_GROUP / 4), I.kst, K.d_pt, page_keys_at(K.n_attn) + (size_t)ai * PAGE_BLOCKS * 512, 0, pos / 4, false, I.st);
        kvs_read_in(kv_base(ai), a / 4, (pos + 3) / 4, I.st);
        K.lo[ai] = a;
        K.flushed[ai] = pos / 4 * 4;
        // the caches are empty; those slots whose memory the keys took are gone
        K.cur[ai] = std::min(K.slots, pool_slots(K.pool_bytes / 256 * 256, K.n_attn, pos));
    }
}

Model::KvStats Model::kv_stats() {
    Impl::Stream& K = im->ks;
    if (!K.on) return {0, 0, 0, 0, 0, 0, 0};
    long long c[4];
    CK(cudaMemcpy(c, K.cnt, 32, cudaMemcpyDeviceToHost));
    return {K.ring + 4 * K.cur[0], K.ring, store->pinned(), c[1], c[2], c[3], K.staged};
}

// kv_only: store the tokens' K/V rows and index keys and stop (the MTP catch-up; no query, no output)
void Model::attn_layer(const Layer& L, int T, int pos0, bool sparse, bool graph, const int* dpos, bool kv_only) {
    Impl& I = *im;
    cudaStream_t st = I.st;
    if (!dpos) dpos = I.d_pos;
    const int E = hp.n_embd;
    const int ai = L.attn_index;
    MARKF("f_hc_mix");
    // a step several conversations share: the matrices for all columns, the rest for each conversation's own
    const std::vector<Seg>& segs = I.segs;
    if (!segs.empty()) {
        const int HH = hp.n_head * hp.head_dim, KK = hp.n_kv * hp.head_dim, ID = hp.idx_dim, nvmax = opt.max_ctx / 4 + 1;
        mmj(segs, L.wq, I.mixed, I.qf, T, (int)L.wq.M, st);
        mmj(segs, L.wk, I.mixed, I.kk, T, (int)L.wk.M, st);
        mmj(segs, L.wv, I.mixed, I.vv, T, (int)L.wv.M, st);
        MARK("a_qkv");
        mmj(segs, L.idx_k, I.mixed, I.kraw, T, ID, st);
        auto is_sparse = [&](const Seg& s) { return (s.pos0 + s.T) / hp.kpool > hp.idx_topk / hp.kpool && !g_dense_attn; };
        bool any = false;
        for (const Seg& s : segs) any |= is_sparse(s);
        if (any) mmj(segs, L.idx_q, I.mixed, I.qidx, T, hp.idx_heads * ID, st);
        // the K and V rows lie in xn, which the attention sums may use: every conversation's go into its cache first
        std::vector<KVView> kvs;
        for (const Seg& s : segs) {
            use_seq(s.seq);
            const int* dp = I.d_pos + s.c;
            kvs.push_back(kv_view(ai, s.T, s.pos0));
            qsa_prep(I.qf + (size_t)s.c * L.wq.M, I.kk + (size_t)s.c * KK, I.vv + (size_t)s.c * KK, L.q_norm, L.k_norm, I.qatt + (size_t)s.c * HH,
                     kvs.back(), dp, s.T, hp.n_head, hp.n_kv, hp.eps, hp.rope_base, hp.n_rot, I.max_T, hp.rope_sections, st);
            float* pk = I.pk + (size_t)ai * (I.ks.on ? PK_GROUP / 4 : (size_t)nvmax * ID);
            idx_pool(I.kraw + (size_t)s.c * ID, I.ring + (size_t)ai * 8 * ID, pk, I.kst, L.idx_k_norm, dp, s.T, hp.eps, hp.rope_base, hp.n_rot,
                     I.max_T, I.d_pos_all, opt.max_ctx, hp.rope_sections, st);
        }
        MARK("a_prep");
        for (size_t i = 0; i < segs.size(); ++i) {
            const Seg& s = segs[i];
            use_seq(s.seq);
            const int* dp = I.d_pos + s.c;
            const bool sp = is_sparse(s);
            int* cl = I.cells + (size_t)s.c * I.lmax;
            if (sp) {
                const float* pk = I.pk + (size_t)ai * (I.ks.on ? PK_GROUP / 4 : (size_t)nvmax * ID);
                idx_select(I.qidx + (size_t)s.c * hp.idx_heads * ID, L.idx_q_norm, pk, I.kst, I.iscore, I.iscore_cap, nvmax, cl, I.ncell + s.c, dp,
                           s.pos0, s.T, hp.idx_heads, hp.idx_topk / hp.kpool, I.lmax, hp.eps, hp.rope_base, hp.n_rot, I.max_T,
                           hp.rope_sections, st);
                MARK("a_select");
            }
            if (sp && kvs[i].lo > 0)
                kv_attend(kvs[i], ai, s.T, s.pos0, dp, s.c);
            else
                qsa_attend(I.qatt + (size_t)s.c * HH, kvs[i], I.att_o + (size_t)s.c * HH, I.part, s.pos0, dp + 3 * I.max_T, s.T, hp.n_head, hp.n_kv,
                           1.0f / sqrtf((float)hp.head_dim), st, sp ? cl : nullptr, sp ? I.ncell + s.c : nullptr, I.lmax);
            MARK("a_attend");
        }
        gate_sigmoid_mul(I.att_o, I.qf, T, hp.n_head, hp.head_dim, st);
        mmj(segs, L.wo, I.att_o, I.blk_out, T, E, st);
        return;
    }
    if (!kv_only) mm(L.wq, I.mixed, I.qf, T, (int)L.wq.M, st);
    MARKF("f_wq");
     // kv_only: qsa_prep's query output is not used
    mm(L.wk, I.mixed, I.kk, T, (int)L.wk.M, st);
    mm(L.wv, I.mixed, I.vv, T, (int)L.wv.M, st);
    MARK("a_qkv");
    const KVView kv = kv_view(ai, T, pos0);
    qsa_prep(I.qf, I.kk, I.vv, L.q_norm, L.k_norm, I.qatt, kv, dpos, T, hp.n_head, hp.n_kv, hp.eps, hp.rope_base,
             hp.n_rot, I.max_T, hp.rope_sections, st);
    MARK("a_prep");
    // indexer: pool the blocks this chunk completes; select blocks once a token sees more than the budget
    const int ID = hp.idx_dim;
    const int nvmax = opt.max_ctx / 4 + 1;
    float* pk = I.pk + (size_t)ai * (I.ks.on ? PK_GROUP / 4 : (size_t)nvmax * ID);
    MARKF("f_a_prep");
    mm(L.idx_k, I.mixed, I.kraw, T, ID, st);
    MARKF("f_idx_k");
    idx_pool(I.kraw, I.ring + (size_t)ai * 8 * ID, pk, I.kst, L.idx_k_norm, dpos, T, hp.eps, hp.rope_base, hp.n_rot,
             I.max_T, I.d_pos_all, opt.max_ctx, hp.rope_sections, st);
    MARK("a_idxpool");
    if (kv_only) return;
    if (sparse) {
        mm(L.idx_q, I.mixed, I.qidx, T, hp.idx_heads * ID, st);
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
    if (sparse && kv.lo > 0)
        kv_attend(kv, ai, T, pos0, dpos);
    else
        qsa_attend(I.qatt, kv, I.att_o, I.part, pos0, dpos + 3 * I.max_T, T, hp.n_head, hp.n_kv, 1.0f / sqrtf((float)hp.head_dim), st,
               sparse ? I.cells : nullptr, sparse ? I.ncell : nullptr, I.lmax, graph ? Impl::GRAPH_NCH : 0);
    MARK("a_attend");
    gate_sigmoid_mul(I.att_o, I.qf, T, hp.n_head, hp.head_dim, st);
    MARKF("f_att_gate");
    mm(L.wo, I.att_o, I.blk_out, T, E, st);
}

void Model::ffn_layer(const Layer& L, int T) {
    Impl& I = *im;
    cudaStream_t st = I.st;
    const int E = hp.n_embd;
    const bool srf = T < g_gemm_min && g_fused_shared && shared_router_fusable(L.gate_sh, L.up_sh, L.down_sh, L.router);
    if (srf)
        shared_gu_router(L.gate_sh, L.up_sh, L.sh_gate, L.router, I.mixed, I.sh_h, I.sg, I.rlog, T, st);
    else
        { MARKF("f_hc_mix"); mm(L.router, I.mixed, I.rlog, T, hp.n_expert, st); MARKF("f_router_mm"); }
    router_topk(I.rlog, I.eid, I.ew, T, hp.n_expert, hp.n_used, st);
    MARK("router");
    static const char* dump_eid = getenv("NEO_DUMP_EIDS");  // test: append each prompt chunk's expert ids to a file
    if (dump_eid && T >= g_gemm_min) {
        std::vector<int> ids((size_t)T * hp.n_used);
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(ids.data(), I.eid, ids.size() * 4, cudaMemcpyDeviceToHost));
        FILE* f = fopen(dump_eid, "ab");
        const int hdr[2] = {T, hp.n_used};
        fwrite(hdr, 4, 2, f);
        fwrite(ids.data(), 4, ids.size(), f);
        fclose(f);
    }
    if (T >= g_gemm_min) {
        // tokens grouped by expert, 64-token tiles
        // about T*8/256 tokens per expert: 32-token tiles once that reaches ~24, else 16
        // NEO_ETINY=n (<= 8): an expert's last tile of at most n tokens goes to k_gemmS (gemms.cuh), the rest to k_gemmN
        static const int etiny = std::min(env_int("NEO_ETINY", 8), 8);
        static const int ebt = env_int("NEO_EBT", 0);  // test: expert tile width from 768 tokens on (0: 32)
        // k_gemmC (NEO_GN_CE) takes tiles of 64 and computes only the token columns a tile fills
        const bool ec = gemm_c_expert(L.gate_e) && gemm_c_expert(L.up_e) && gemm_c_expert(L.down_e);
        const int NU = hp.n_used, MBT = T >= 768 ? (ebt ? ebt : ec ? 64 : 32) : 16, mt = moe_max_tiles(T, NU, hp.n_expert, MBT);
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
            silu_mul(I.eg, I.eu, I.eh, T * NU * hp.n_ff, st);
            MARKF("f_e_silu");
            gt(L.down_e, I.eh, hp.n_ff, I.pairs, I.yp, E, T * NU, true);
            MARKF("f_e_down");
        } else {
            moe_build_tiles(I.eid, T, NU, hp.n_expert, MBT, I.pairs, I.xrow_tok, I.tiles, I.ntiles, st);
            gemm_tiles(L.gate_e, I.mixed, E, I.xrow_tok, I.eg, hp.n_ff, I.pairs, I.tiles, I.ntiles, mt, 0, st, MBT, 1, nullptr, 0, T);
            gemm_tiles(L.up_e, I.mixed, E, I.xrow_tok, I.eu, hp.n_ff, I.pairs, I.tiles, I.ntiles, mt, 0, st, MBT, 1, nullptr, 0, T,
                       false);
            silu_mul(I.eg, I.eu, I.eh, T * NU * hp.n_ff, st);
            gemm_tiles(L.down_e, I.eh, hp.n_ff, I.pairs, I.yp, E, I.pairs, I.tiles, I.ntiles, mt, 0, st, MBT, 1, nullptr, 0, T * NU);
        }
        MARKF("f_e_pre_comb");
        moe_combine(I.yp, I.ew, I.moe, T, NU, E, st);
        MARKF("f_e_comb");
    } else if (T >= 2 && g_moe_grouped) {
        // a window: tokens grouped by expert, each expert read once
        const int NU = hp.n_used, mt = std::min(hp.n_expert, T * NU);
        moe_build_tiles(I.eid, T, NU, hp.n_expert, 16, I.pairs, I.xrow_tok, I.tiles, I.ntiles, st);
        moe_gate_up_g(L.gate_e, L.up_e, I.mixed, I.pairs, I.xrow_tok, I.tiles, I.ntiles, mt, I.eg, I.eu, st);
        silu_mul(I.eg, I.eu, I.eh, T * NU * hp.n_ff, st);
        moe_down_g(L.down_e, I.eh, I.pairs, I.tiles, I.ntiles, mt, I.yp, st);
        moe_combine(I.yp, I.ew, I.moe, T, NU, E, st);
    } else {
        const int NU = hp.n_used;
        moe_gate_up(L.gate_e, L.up_e, I.mixed, I.eid, I.eh, T, NU, st);
        moe_down(L.down_e, I.eh, I.eid, I.ew, I.moe, T, NU, st);
    }
    MARK("experts");
    if (srf) {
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

// replay the first n tokens of the last deferred forward into the recurrent state (GDN conv + delta, PLE conv)
void Model::commit(int n) {
    Impl& I = *im;
    cudaStream_t st = I.st;
    const int C = 2 * hp.ssm_kh * hp.ssm_state + hp.ssm_vh * hp.ssm_state;
    if (n <= 0) return;
    I.SeqState::lg_gen = I.penalized ? -1 : I.Impl::lg_gen;
    I.lg_pos = I.win_pos0 + n;
    I.lg_row = I.col0 + n - 1;
    for (int il = 0; il < hp.n_layer; ++il) {
        const Layer& L = layers[il];
        if (!L.recr) continue;
        const int ri = I.recr_index[il];
        const size_t o = (size_t)ri * Impl::GRAPH_T + I.col0;
        gdn_conv(I.pend_x + o * C, C, I.conv_state + (size_t)ri * 3 * C, L.conv_w, I.conv_out, n, C, true, st);
        gdn_delta(I.pend_c + o * C, I.ssm_state + (size_t)ri * hp.ssm_vh * hp.ssm_state * hp.ssm_state,
                  I.pend_b + o * hp.ssm_vh, I.pend_g + o * hp.ssm_vh, I.gdn_o, n, hp.ssm_kh, hp.ssm_vh, true, hp.eps,
                  st);
    }
    ple_commit(I.pend_ple + (size_t)I.col0 * hp.hc * hp.n_embd, layers[hp.ple_layer].ple_conv, I.ple_hist, n, hp.hc * hp.n_embd, st);
}

// the raw logits of the conversation's last call, rows [0, rows) (tests)
void Model::read_logits(int rows, float* out) {
    CK(cudaStreamSynchronize(im->st));
    CK(cudaMemcpy(out, im->logits + (size_t)im->col0 * hp.n_vocab, (size_t)rows * hp.n_vocab * 4, cudaMemcpyDeviceToHost));
}

const float* Model::h_rows_dev() const { return im->h_all; }
const float* Model::mtp_out_dev() const { return im->mtp_hout; }

// The MTP block (blk.40, llama.cpp graph_mtp): token t at position pos0+t paired with the trunk residual h_dev[t]
// of the position before it. Leaves its output residual rows in mtp_out_dev(); logits (of the last token) if asked.
// kv_only: the block's K/V rows and index keys for these tokens, nothing else (no residual rows, no logits)
void Model::mtp_forward(const int* tokens, int T, int pos0, const float* h_dev, float* logits_host, bool kv_only) {
    Impl& I = *im;
    cudaStream_t st = I.st;
    if (!opt.load_mtp) throw std::runtime_error("MTP layer not loaded");
    if (T > I.max_T) throw std::runtime_error("mtp_forward: too many tokens");
    const int E = hp.n_embd, HC = hp.hc * E;
    CK(cudaStreamSynchronize(st));
    // the catch-up of the tokens the trunk just read: their rows are in d_rows already (NEO_MTP_ROWS=0 copies them again)
    static const int reuse = env_int("NEO_MTP_ROWS", 1);
    const bool same = reuse && kv_only && I.rows_ok && I.rows_pos0 == pos0 && (int)I.rows_tok.size() == T &&
                      !memcmp(I.rows_tok.data(), tokens, (size_t)T * sizeof(int));
    if (!same)
        for (int t = 0; t < T; ++t)
            memcpy(I.h_rows + (size_t)t * E, I.embd + (size_t)real_tok(tokens[t]) * E * 2, E * 2);
    fill_positions(pos0, T);  // the same positions as the main model's cells
    // four separate blocks of max_ctx, not one contiguous run
    for (int k = 0; k < 4; ++k)
        CK(cudaMemcpyAsync(I.d_pos_all + (size_t)k * opt.max_ctx, I.h_pos_all + (size_t)k * opt.max_ctx,
                           (size_t)(pos0 + T) * sizeof(int), cudaMemcpyHostToDevice, st));
    if (!same) {
        CK(cudaMemcpyAsync(I.d_rows, I.h_rows, (size_t)T * E * 2, cudaMemcpyHostToDevice, st));
        I.rows_ok = false;
    }
    // four separate blocks of max_T, not one contiguous run of 4*T
    for (int k = 0; k < 4; ++k)
        CK(cudaMemcpyAsync(I.d_pos + (size_t)k * I.max_T, I.h_pos + (size_t)k * I.max_T, (size_t)T * sizeof(int),
                           cudaMemcpyHostToDevice, st));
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
    CK(cudaStreamSynchronize(st));
    // logits stay on the device (sample())
}

void Model::mtp_body(int T, int pos0, bool sparse, bool logits, bool graph, bool kv_only) {
    Impl& I = *im;
    cudaStream_t st = I.st;
    const int E = hp.n_embd, HC = hp.hc * E, n_lo = hp.hc_lr;
    const Layer& L = layers[hp.n_layer];
    bf16_rows_to_f32(I.d_rows, I.x0, T * E, st);
    mtp_prep(I.x0, I.mtp_hin, L.enorm, L.hnorm, I.eh_in, T, E, hp.hc, hp.eps, st);
    mm(L.eh_proj, I.eh_in, I.res, T * hp.hc, E, st);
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
    attn_layer(L, T, pos0, sparse, graph, nullptr, kv_only);
    if (kv_only) return;
    hc_post(I.res, I.blk_out, I.inject, T, E, hp.hc, st);
    hc_pre(L.hc_ffn_norm, L.hc_ffn_di, L.hc_ffn_up);
    ffn_layer(L, T);
    hc_post(I.res, I.moe, I.inject, T, E, hp.hc, st);
    CK(cudaMemcpyAsync(I.mtp_hout, I.res, (size_t)T * HC * 4, cudaMemcpyDeviceToDevice, st));
    if (logits) {
        head(I.res + (size_t)(T - 1) * HC, L.mtp_head_norm, L.mtp_head_down, L.mtp_head_up, 1, I.draft_V);
    }
}

}  // namespace neo

namespace neo {

// sample the logits rows of the last forward (or MTP) call on the GPU
void Model::sample(int rows, const SampleParams& sp, uint64_t seed, int* tok, float* top_p, const RowPen* pen) {
    Impl& I = *im;
    float* lg = I.logits + (size_t)I.col0 * hp.n_vocab;
    I.penalized = pen != nullptr;
    if (pen) I.SeqState::lg_gen = -1;
    if (pen && !I.last_draft) penalize_rows(lg, rows, I.last_V, *pen, I.st);
    sample_rows(lg, rows, I.last_V, sp, seed, I.d_tok, I.d_p, I.st);
    CK(cudaMemcpyAsync(I.h_tok, I.d_tok, rows * sizeof(int), cudaMemcpyDeviceToHost, I.st));
    CK(cudaMemcpyAsync(I.h_p, I.d_p, rows * sizeof(float), cudaMemcpyDeviceToHost, I.st));
    CK(cudaStreamSynchronize(I.st));
    memcpy(tok, I.h_tok, rows * sizeof(int));
    if (I.last_draft)
        for (int i = 0; i < rows; ++i) tok[i] = I.dset_map[tok[i]];
    if (top_p) memcpy(top_p, I.h_p, rows * sizeof(float));
}

void Model::logprobs(int rows, int k, TokLogprob* out, const int* chosen) {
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
    Impl& I = *im;
    return sample_row_masked(I.logits + (size_t)I.col0 * hp.n_vocab, row, I.last_V, sp, seed, mask, I.d_tok, I.h_tok, I.st);
}

// MTP catch-up after a trunk forward of n tokens at pos0: token k pairs with the residual of position pos0+k-1
// (the pending row for k = 0); the pending row becomes the residual of the last of the n positions
void Model::mtp_catchup(const int* toks, int n, int pos0) {
    Impl& I = *im;
    const int HC = hp.hc * hp.n_embd;
    const float* h = I.shared_step ? I.h_keep + (size_t)I.col0 * HC : I.h_all;
    CK(cudaMemcpyAsync(I.mtp_hin, I.mtp_pending, (size_t)HC * 4, cudaMemcpyDeviceToDevice, I.st));
    if (n > 1)
        CK(cudaMemcpyAsync(I.mtp_hin + HC, h, (size_t)(n - 1) * HC * 4, cudaMemcpyDeviceToDevice, I.st));
    CK(cudaMemcpyAsync(I.mtp_pending, h + (size_t)(n - 1) * HC, (size_t)HC * 4, cudaMemcpyDeviceToDevice, I.st));
    // a later draft step 0 starts from the trunk residual (mtp_pending), so only the K/V rows of these tokens matter
    static const bool kv_only = env_int("NEO_MTP_KV", 1);  // 0 = the whole block
    mtp_forward(toks, n, pos0, I.mtp_hin, nullptr, kv_only);
    static const char* dump = getenv("NEO_DUMP_MTP");  // test: the MTP layer's K/V rows, index keys and ring after this call
    if (dump && !I.ks.on) {
        const int ai = layers[hp.n_layer].attn_index, nvmax = opt.max_ctx / 4 + 1, N = pos0 + n;
        const size_t rb = (size_t)hp.n_kv * I.kv_row_bytes, off = (size_t)ai * opt.max_ctx * rb;
        std::vector<uint8_t> b(N * rb * 2);
        std::vector<float> k((size_t)(N / hp.kpool) * hp.idx_dim + 8 * hp.idx_dim);
        CK(cudaStreamSynchronize(I.st));
        CK(cudaMemcpy(b.data(), (uint8_t*)I.kcache + off, N * rb, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b.data() + N * rb, (uint8_t*)I.vcache + off, N * rb, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(k.data(), I.pk + (size_t)ai * nvmax * hp.idx_dim, (size_t)(N / hp.kpool) * hp.idx_dim * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(k.data() + (size_t)(N / hp.kpool) * hp.idx_dim, I.ring + (size_t)ai * 8 * hp.idx_dim, (size_t)8 * hp.idx_dim * 4, cudaMemcpyDeviceToHost));
        FILE* f = fopen(dump, "wb");
        fwrite(b.data(), 1, b.size(), f);
        fwrite(k.data(), 4, k.size(), f);
        fclose(f);
    }
}

// one MTP draft step: token at pos with the pending residual (step 0) or the previous step's output; the logits
// stay on the device for sample()
void Model::mtp_draft(int tok, int pos, int step) {
    Impl& I = *im;
    const int HC = hp.hc * hp.n_embd;
    I.use_ws(true);
    I.col0 = 0;  // its logits are row 0
    CK(cudaMemcpyAsync(I.mtp_hin, step == 0 ? I.mtp_pending : I.mtp_hout, (size_t)HC * 4, cudaMemcpyDeviceToDevice,
                       I.st));
    mtp_forward(&tok, 1, pos, I.mtp_hin, (float*)1);  // non-null: compute logits (not copied, see mtp_body)
    static const char* dump = getenv("NEO_DUMP_DRAFT");  // test: append the draft logits of every draft step
    if (dump) {
        std::vector<float> lg(I.last_V);
        CK(cudaStreamSynchronize(I.st));
        CK(cudaMemcpy(lg.data(), I.logits, lg.size() * 4, cudaMemcpyDeviceToHost));
        FILE* f = fopen(dump, "ab");
        fwrite(lg.data(), 4, lg.size(), f);
        fclose(f);
    }
}

void Model::mtp_reset() { CK(cudaMemset(im->mtp_pending, 0, (size_t)hp.hc * hp.n_embd * 4)); }

}  // namespace neo
