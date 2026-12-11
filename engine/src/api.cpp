// Project Neo: C API for the server (one model, one sequence at a time).
#include "gen.h"
#include "mem.h"
#include "model.h"
#include "util.h"

#include <memory>

using namespace solo;

struct SoloCtx {
    std::unique_ptr<Model> m;
    std::unique_ptr<Generator> g;
    std::vector<int> buf;
    std::string err;
};

static std::string g_open_err;

extern "C" {

// why the last solo_open returned null
const char* solo_open_error() { return g_open_err.c_str(); }

// batch: prompt tokens per forward call, 0 = the largest of 2048, 1024, 512 that fits
void* solo_open(const char* path, int ctx, int batch, int mtp, int lookup) {
    try {
        auto c = std::make_unique<SoloCtx>();
        ModelOptions mo;
        mo.max_ctx = ctx;
        mo.max_batch = batch;
        mo.load_mtp = mtp != 0;
        c->m.reset(new Model(path, mo));
        GenOptions go;
        go.mtp = mtp != 0;
        go.lookup = lookup != 0;
        go.mtp_max = env_int("SOLO_MTP_MAX", 3);
        if (const char* v = getenv("SOLO_MTP_GATE")) go.mtp_gate = (float)atof(v);
        c->g.reset(new Generator(*c->m, go, env_int("SOLO_SNAPSHOTS", 3)));  // state snapshots, 67 MB of pinned memory each
        if (env_int("SOLO_CALIBRATE", 1)) c->g->calibrate();  // =0: prior costs (repeatable drafting, for A/B of outputs)
        c->m->warm_up();  // no GPU allocation after this point
        return c.release();
    } catch (const std::exception& e) {
        g_open_err = e.what();
        return nullptr;
    }
}

int solo_n_vocab(void* h) { return ((SoloCtx*)h)->m->hp.n_vocab; }
int solo_n_ctx(void* h) { return ((SoloCtx*)h)->m->opt.max_ctx; }
int solo_n_batch(void* h) { return ((SoloCtx*)h)->m->opt.max_batch; }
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

void solo_close(void* h) { delete (SoloCtx*)h; }

}  // extern "C"
