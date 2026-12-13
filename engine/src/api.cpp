// Project Neo: C API for the server (one model, one sequence at a time).
#include "gen.h"
#include "mem.h"
#include "model.h"
#include "scratch.h"
#include "util.h"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <sys/stat.h>

#include <memory>

using namespace solo;

struct SoloCtx {
    std::unique_ptr<Model> m;
    std::unique_ptr<Generator> g;
    std::vector<int> buf;
    std::string err;
    int device = 0;  // the card this context runs on, for solo_set_device
};

static std::string g_open_err;
// Model construction is serialised: mem.cpp keeps the allocator's state (sealed, lent buffers) for the whole process, so two
// cards must not load at the same time. Serving is not serialised.
static std::mutex g_load_mu;

// Everything the stored bits of a conversation depend on: the model files, this engine's arithmetic, and the settings that change it.
// NEO_ARITH: raise it with every change that alters K/V rows, index keys or recurrent state, also in the last bit
static constexpr int NEO_ARITH = 1;
extern char** environ;
static std::string fingerprint(const std::string& model, const ModelOptions& mo, int batch) {
    std::string s = fmt("arith %d batch %d kv8 %d mtp %d\n", NEO_ARITH, batch, mo.kv_int8, mo.load_mtp);
    struct stat st;
    const bool there = stat(model.c_str(), &st) == 0;
    s += fmt("%s %lld %lld\n", model.c_str(), there ? (long long)st.st_size : -1LL, there ? (long long)st.st_mtime : -1LL);
    // all SOLO_* settings but those that only say where things are kept or how much is logged
    static const char* harmless[] = {"SOLO_PARK", "SOLO_KV_", "SOLO_SNAP", "SOLO_LOG", "SOLO_MEM_LOG", "SOLO_NGRAM", "SOLO_VRAM_MARGIN", "SOLO_CALIBRATE", "SOLO_BATCH",
                                     "SOLO_LOOP", "SOLO_DRAFT", "SOLO_MTP_MAX", "SOLO_MTP_GATE", "SOLO_PROF", "SOLO_GEN", "SOLO_DUMP", "SOLO_WARMUP", "SOLO_ACC", "SOLO_COST", "SOLO_STOP", "SOLO_SEL_CHECK"};
    std::vector<std::string> v;
    for (char** e = environ; *e; ++e) {
        if (strncmp(*e, "SOLO_", 5)) continue;
        bool skip = false;
        for (const char* h : harmless) skip |= !strncmp(*e, h, strlen(h));
        if (!skip) v.push_back(*e);
    }
    std::sort(v.begin(), v.end());
    for (auto& x : v) s += x + "\n";
    return s;
}

extern "C" {

// why the last solo_open returned null
const char* solo_open_error() { return g_open_err.c_str(); }

// batch: prompt tokens per forward call, 0 = the largest of 2048, 1024, 512 that fits
// device: the card, as CUDA numbers them (CUDA_DEVICE_ORDER=PCI_BUS_ID makes that nvidia-smi's number)
// store: several cards in one process pass one store (pages.h), so a parked conversation can move between them; null: this
// model makes its own, which is what one card does
void* solo_open_dev(const char* path, int ctx, int batch, int mtp, int lookup, int device, void* store) {
    std::lock_guard<std::mutex> load(g_load_mu);
    try {
        auto c = std::make_unique<SoloCtx>();
        c->device = device;
        ModelOptions mo;
        mo.max_ctx = ctx;
        mo.max_batch = batch;
        mo.load_mtp = mtp != 0;
        mo.device = device;
        // The caller (the pool) owns the store and keeps it alive for the whole run; this context only borrows it.
        if (store) mo.store = std::shared_ptr<SlabStore>((SlabStore*)store, [](SlabStore*) {});
        mo.logit_rows = 16;
        c->m.reset(new Model(path, mo));
        GenOptions go;
        go.mtp = mtp != 0;
        go.lookup = lookup != 0;
        go.mtp_max = env_int("SOLO_MTP_MAX", 3);
        if (const char* v = getenv("SOLO_MTP_GATE")) go.mtp_gate = (float)atof(v);
        c->g.reset(new Generator(*c->m, go, env_int("SOLO_SNAPSHOTS", 3)));  // state snapshots, 67 MB of pinned memory each
        if (env_int("SOLO_CALIBRATE", 1)) c->g->calibrate();  // =0: prior costs (repeatable drafting, for A/B of outputs)
        c->m->warm_up();  // no GPU allocation after this point
        // parked conversations: SOLO_PARK_GB of system memory (0 = off); default: half of what is left next to the n-gram table, what
        // streaming can need itself, and 8 GB for everything else
        if (c->m->can_park()) {
            const double GB = 1e9;
            double b = -1;
            if (const char* v = getenv("SOLO_PARK_GB")) b = atof(v);
            if (b < 0) {
                const double free = mem_available() / GB, table = (getenv("SOLO_NGRAM") && !strcmp(getenv("SOLO_NGRAM"), "ssd")) ? 2 : 43;
                const double own = c->m->kv_host_bytes() / GB;
                b = std::max(0.0, (free - table - own - 8) / 2);
                if (b < 2)
                    fprintf(stderr, "solo: conversations are not parked: %.0f GB of system memory is free, of which the n-gram table takes %.0f, this "
                            "context's older K/V up to %.1f and the system 8 (SOLO_PARK_GB=N to set a budget)%c", free, table, own, 10), b = 0;
                else b += own;  // one budget for the running conversation and the parked ones
            }
            c->g->set_parking((size_t)(b * GB), !store);  // with a shared store the pool sets its one budget
            if (b > 0) fprintf(stderr, "solo: conversations are parked in up to %.1f GB of system memory%c", b, 10);
            const char *dir = getenv("SOLO_PARK_DIR"), *lim = getenv("SOLO_PARK_DISK_GB");
            if (b > 0 && dir && *dir && lim && atof(lim) > 0) {
                if (store)
                    fprintf(stderr, "solo: SOLO_PARK_DIR is ignored: several cards share one conversation store, which the pool sets up%c", 10);
                else {
                    c->g->set_storage(dir, (size_t)(atof(lim) * GB), fingerprint(path, mo, c->m->opt.max_batch));
                    fprintf(stderr, "solo: conversations that do not fit there go to %s, up to %.0f GB%c", dir, atof(lim), 10);
                }
            }
        }
        return c.release();
    } catch (const std::exception& e) {
        g_open_err = e.what();
        return nullptr;
    }
}

int solo_n_vocab(void* h) { return ((SoloCtx*)h)->m->hp.n_vocab; }
// the one card of 0.4.0: card 0, its own store
void* solo_open(const char* path, int ctx, int batch, int mtp, int lookup) {
    return solo_open_dev(path, ctx, batch, mtp, lookup, 0, nullptr);
}
// what the stored bits of a conversation depend on (disk.h): the pool computes it once and gives every card the same one
const char* solo_fingerprint(const char* path, int batch, int mtp) {
    ModelOptions mo;
    mo.max_batch = batch;
    mo.load_mtp = mtp != 0;
    static std::string s;
    s = fingerprint(path, mo, batch);
    return s.c_str();
}
int solo_n_ctx(void* h) { return ((SoloCtx*)h)->m->opt.max_ctx; }
int solo_n_batch(void* h) { return ((SoloCtx*)h)->m->opt.max_batch; }
// one card per context: make this one's card and scratch current for the calling thread. Called at the start of every
// request, so that a worker thread never depends on what another thread left current (scratch.h).
void solo_set_device(void* h) { ((SoloCtx*)h)->m->activate(); }
// the store this context uses, for the next context of a shared one (solo_open_dev)
void* solo_store(void* h) { return ((SoloCtx*)h)->m->store.get(); }
// several cards share one store: its budget is one number, set here instead of per context
void solo_store_budget(void* store, long bytes) { ((SlabStore*)store)->set_budget((size_t)bytes); }
// bytes of the store with references, pinned, its budget (the pool reports them)
void solo_store_stats(void* store, long* s) {
    auto* st = (SlabStore*)store;
    s[0] = (long)st->used();
    s[1] = (long)st->pinned();
    s[2] = (long)st->budget();
}
// 1: stop a running solo_prefill after its current chunk (from another thread); 0: before each request
void solo_cancel(void* h, int on) { ((SoloCtx*)h)->g->cancel = on != 0; }
// progress of solo_prefill, readable from another thread: prompt tokens read so far (reused ones included), the prompt's total
void solo_progress(void* h, long* s) {
    s[0] = ((SoloCtx*)h)->g->read_pos;
    s[1] = ((SoloCtx*)h)->g->read_total;
}
// before a request: its stop tokens, how many tokens it may write (< 0: no limit) and the tokens that start a reply (see gen.h)
void solo_request(void* h, const int* stop, int n_stop, int budget, const int* mark, int n_mark) {
    auto* g = ((SoloCtx*)h)->g.get();
    static const int cut = env_int("SOLO_STOP_CUT", 1);  // 0 = as before: a drafted step may commit tokens past the end of the answer
    g->stop_toks.assign(stop, stop + (cut ? n_stop : 0));
    g->budget = budget < 0 || !cut ? -1 : std::max(0, budget - 1);  // the first token comes from solo_prefill
    g->turn_mark.assign(mark, mark + n_mark);
}
// drafting for the next requests (the output does not depend on it beyond fp32 rounding)
void solo_draft(void* h, int on) { ((SoloCtx*)h)->g->draft = on != 0; }
// K/V streaming: window (tokens per layer in VRAM, 0 = off), newest tokens among them, pinned bytes; blocks since the last new
// sequence: fetched by decode steps, read from system memory for lack of a slot, found in the cache, staged for prompts
void solo_kv_stats(void* h, long* s) {
    const auto k = ((SoloCtx*)h)->m->kv_stats();
    s[0] = k.window, s[1] = k.ring, s[2] = (long)k.host_bytes, s[3] = k.fetched, s[4] = k.unslotted, s[5] = k.hits, s[6] = k.staged;
}
// the next prompt's system prompt (with its tools) ends at this token; 0: none
void solo_sys_end(void* h, int n) { ((SoloCtx*)h)->g->sys_end = n; }
// parked conversations: how many, their tokens, bytes of the store in use, pinned, its budget; hits (all but the end was there), partial,
// misses, parked, evicted; the last switch out and in, microseconds
void solo_park_stats(void* h, long* s) {
    auto* c = (SoloCtx*)h;
    const auto v = c->g->parked_info();
    long tok = 0;
    for (auto& x : v) tok += x.tokens;
    const auto& p = c->g->park_stats;
    s[0] = (long)v.size(), s[1] = tok, s[2] = (long)c->m->store->used(), s[3] = (long)c->m->store->pinned(), s[4] = (long)c->m->store->budget();
    s[5] = p.hits, s[6] = p.partial, s[7] = p.misses, s[8] = p.parked, s[9] = p.evicted, s[10] = (long)(p.park_ms * 1e3), s[11] = (long)(p.resume_ms * 1e3);
}
void solo_drop_parked(void* h) { ((SoloCtx*)h)->g->drop_parked(); }

// A parked conversation on its way to another card: its pages, snapshots, tokens and last token, with their references. Opaque:
// only solo_conv_import, solo_conv_tokens and solo_conv_free touch it.
struct ConvHandle {
    Generator::Conv c;
};

// Detach the parked conversation that shares the longest start with `prompt` (the engine's own rule), or null if none is
// parked. The source context keeps serving meanwhile: the conversation is out of its list while the handle holds it.
void* solo_conv_export(void* h, const int* prompt, int n) {
    auto* c = (SoloCtx*)h;
    try {
        Generator::Conv conv = c->g->export_conv(std::vector<int>(prompt, prompt + n));
        if (conv.seq.empty() && conv.pages.empty()) return nullptr;  // nothing parked that matches: the caller re-reads
        return new ConvHandle{std::move(conv)};
    } catch (const std::exception& e) {
        fprintf(stderr, "solo_conv_export: %s\n", e.what());
        return nullptr;
    }
}
// Attach it to this context's parked list. 0: ok; -1: this context cannot park (then free the handle).
int solo_conv_import(void* h, void* handle) {
    auto* c = (SoloCtx*)h;
    try {
        c->g->import_conv(((ConvHandle*)handle)->c);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "solo_conv_import: %s\n", e.what());
        return -1;
    }
}
int solo_conv_tokens(void* handle) { return (int)((ConvHandle*)handle)->c.seq.size(); }
// give the references back: after a failed import, or when the target already had a better copy
void solo_conv_free(void* handle) { delete (ConvHandle*)handle; }
// one store for the whole process, made by the pool before the first card loads (pages.h); sizes in bytes
void* solo_store_new(long page_bytes, long snap_bytes) {
    return make_local_store((size_t)page_bytes, (size_t)snap_bytes, (size_t)-1);
}
void solo_store_free(void* store) { delete (SlabStore*)store; }
// the store's slab sizes a model file needs, without loading it: page, snapshot, attention layers. -1 on error (see
// solo_open_error). The pool makes the one store from this before any card loads.
int solo_store_sizes(const char* path, int mtp, long* out) {
    try {
        const Model::StoreSizes s = Model::store_sizes(path, mtp != 0);
        out[0] = (long)s.page;
        out[1] = (long)s.snap;
        out[2] = s.n_attn;
        return 0;
    } catch (const std::exception& e) {
        g_open_err = e.what();
        return -1;
    }
}
// VRAM in bytes: free now, free when the engine became ready (equal unless something allocated since)
void solo_vram(void* h, long* s) {
    size_t f, t;
    gpu_mem_info(&f, &t);
    s[0] = (long)f;
    s[1] = (long)((SoloCtx*)h)->m->vram_free_ready;
}

// returns the first sampled token, -1 on error, -3 when cancelled (solo_cancel); *computed: prompt tokens actually run (prefix reuse)
int solo_prefill(void* h, const int* toks, int n, float temp, int top_k, float top_p, float min_p,
                 unsigned long long seed, int* computed) {
    auto* c = (SoloCtx*)h;
    try {
        solo_set_device(h);
        SampleParams sp;
        sp.temp = temp;
        sp.top_k = top_k;
        sp.top_p = top_p;
        sp.min_p = min_p;
        std::vector<int> p(toks, toks + n);
        const int k = c->g->prefill(p, sp, seed);
        if (k < 0) return -3;
        if (computed) *computed = k;
        return c->g->last();
    } catch (const std::exception& e) {
        fprintf(stderr, "solo_prefill: %s\n", e.what());
        c->g->reset();  // the recurrent state may be past the recorded sequence
        return -1;
    }
}

// one step; writes up to cap new tokens to out, returns their count; -1: the context is full, -2: error
int solo_step(void* h, int* out, int cap) {
    auto* c = (SoloCtx*)h;
    try {
        solo_set_device(h);
        if (c->g->pos() + 17 >= c->m->opt.max_ctx) return -1;
        c->buf.clear();
        c->g->step(c->buf);
        const int n = std::min<int>((int)c->buf.size(), cap);
        for (int i = 0; i < n; ++i) out[i] = c->buf[i];
        return n;
    } catch (const std::exception& e) {
        fprintf(stderr, "solo_step: %s\n", e.what());
        c->g->reset();
        return -2;
    }
}

// loop guard for the next requests: mode 0 off (nothing runs), 1 detect, 2 detect + nudge (see gen.h)
void solo_loop_config(void* h, int mode, int span, int min_rep, int window, float mult, float base, int allowed,
                      int decay) {
    LoopCfg& c = ((SoloCtx*)h)->g->loop_cfg;
    c.mode = mode;
    c.span = span;
    c.min_rep = min_rep;
    c.window = window;
    c.mult = mult;
    c.base = base;
    c.allowed = allowed;
    c.decay = decay;
}

// active, period, first detection (offset from the request's first generated token, -1 none), first period,
// detections, last periodic hit (offset), committed tokens sampled with a penalty, positions observed, guard ns
void solo_loop_status(void* h, long* s) {
    auto* g = ((SoloCtx*)h)->g.get();
    const LoopState& l = g->loop_;
    s[0] = l.active;
    s[1] = l.period;
    s[2] = l.first_pos < 0 ? -1 : l.first_pos - g->gen0();
    s[3] = l.first_period;
    s[4] = l.n_detect;
    s[5] = l.last_hit < 0 ? -1 : l.last_hit - g->gen0();
    s[6] = g->loop_nudged;
    s[7] = g->loop_obs;
    s[8] = (long)(g->loop_secs * 1e9);
}

// feeds the decided token and makes tok the next one (the server emits tok itself); 0 ok, -1 error
int solo_force(void* h, int tok) {
    auto* c = (SoloCtx*)h;
    try {
        solo_set_device(h);
        if (c->g->pos() + 17 >= c->m->opt.max_ctx) return -1;
        c->g->force(tok);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "solo_force: %s\n", e.what());
        return -1;
    }
}

// steps, drafted, accepted, emitted
void solo_stats(void* h, long* s) {
    auto* c = (SoloCtx*)h;
    s[0] = c->g->stats.steps;
    s[1] = c->g->stats.drafted;
    s[2] = c->g->stats.accepted;
    s[3] = c->g->stats.emitted;
}

// ends the engine; with storage, the conversations in RAM are stored first
void solo_close(void* h) {
    auto* c = (SoloCtx*)h;
    try {
        c->g->store_all();
    } catch (const std::exception& e) {
        fprintf(stderr, "solo_close: %s%c", e.what(), 10);
    }
    delete c;
}
// stored conversations: how many, bytes, limit, bytes written and read since the start, stored, loaded, evicted, refused, damaged; the last
// write and read, milliseconds
void solo_disk_stats(void* h, long* s) {
    auto* g = ((SoloCtx*)h)->g.get();
    std::fill(s, s + 12, 0L);
    if (!g->disk) return;
    const auto d = g->disk->stats();
    {
        std::lock_guard<std::mutex> l(g->disk->lock());
        s[0] = (long)g->disk->list.size();
    }
    s[1] = (long)d.bytes, s[2] = (long)g->disk->limit(), s[3] = (long)d.written, s[4] = (long)d.read, s[5] = d.stored, s[6] = d.loaded, s[7] = d.evicted;
    s[8] = d.refused, s[9] = d.bad, s[10] = (long)(d.last_write_s * 1e3), s[11] = (long)(d.last_read_s * 1e3);
}

}  // extern "C"
