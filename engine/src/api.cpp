// Project Neo: C API for the server (one model, one sequence at a time).
#include "constrain.h"
#include "gen.h"
#include "kvs.h"
#include "mem.h"
#include "pages.h"
#include "model.h"
#include "scratch.h"
#include "util.h"
#include "vision.h"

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
    std::string path;   // the model file and the options, for the fingerprint of storage switched on later
    ModelOptions mo;
    SlabStore* shared = nullptr;  // the store several cards share (registered below), or null
    std::vector<int> last_prompt;  // the previous prompt, to estimate what the next one adds
};

// ---- several cards, one store: the oldest parked conversation of ALL cards goes first ---------------------------------------
// Each card's generator evicts its own parked conversations, least recently used first (gen.cpp, slab_for), and only then
// asks the store's reclaim hook. So without the two rules below, a card short of memory dropped its own conversation used a
// minute ago while another card kept one from an hour ago. The rules: (1) before a prefill that may need more than the
// budget leaves, the oldest parked conversations of the other cards go first, as long as they are older than this card's
// oldest; (2) the store's reclaim hook takes the oldest across all cards. Nothing of it runs while the store is within its
// budget, and with one card it does nothing.
static std::mutex g_reg_mu;
static std::vector<SoloCtx*> g_reg;  // contexts that share a store (any store; each knows its own)

// the parked conversation used longest ago among the contexts on store st (other than skip): its context and age, or null
static SoloCtx* oldest_parked(SlabStore* st, SoloCtx* skip, double* age) {
    SoloCtx* best = nullptr;
    for (SoloCtx* x : g_reg) {
        if (x == skip || x->shared != st) continue;
        const auto v = x->g->parked_info();  // least recently used first
        if (!v.empty() && (!best || v[0].age_s > *age)) best = x, *age = v[0].age_s;
    }
    return best;
}

// the store's bytes in use, less what is being written to the drive (given back once written), as gen.cpp's slab_for counts
static size_t used_now(SoloCtx* any, SlabStore* st) {
    const size_t u = st->used();
    const auto& d = any ? any->g->disk : nullptr;
    return d ? u - std::min(u, d->pending_bytes()) : u;
}

static void make_room_globally(SoloCtx* c, const int* toks, int n) {
    SlabStore* st = c->shared;
    if (!st) return;
    // what the prompt may add: the tokens after what it shares with the previous prompt, and room for what the switch itself
    // takes (the running conversation parked with a snapshot, a resumed one's last page copied, the prompt end's snapshot)
    auto need_for = [&](size_t fresh) { return (fresh / PAGE_TOKENS + 3) * st->slab_bytes(SlabStore::PAGE) + 3 * st->slab_bytes(SlabStore::SNAP); };
    if (st->used() + need_for(n) <= st->budget()) return;  // the usual case: room even for the whole prompt, one comparison
    size_t common = 0;
    while (common < c->last_prompt.size() && common < (size_t)n && c->last_prompt[common] == toks[common]) ++common;
    const size_t need = need_for(n - common);
    if (st->used() + need <= st->budget()) return;
    const double t0 = now_s();
    int evicted = 0;
    std::lock_guard<std::mutex> l(g_reg_mu);
    for (int guard = 0; guard < 1000 && used_now(c, st) + need > st->budget(); ++guard) {
        double age = 0, mine = -1;
        SoloCtx* x = oldest_parked(st, c, &age);
        const auto own = c->g->parked_info();
        if (!own.empty()) mine = own[0].age_s;
        if (!x || age <= mine) break;  // this card's own is the oldest now: its own eviction order is right from here
        x->g->evict_oldest("the pre-prefill check");  // to storage if it is on, else it is dropped
        ++evicted;
    }
    if (evicted)
        fprintf(stderr, "neo: memory for conversations is short: %d older one%s of other cards went first (%.2f ms)%c", evicted,
                evicted > 1 ? "s" : "", (now_s() - t0) * 1e3, 10);
}

// for a card's park() over budget: another card's parked conversation, if it was used longer ago than this card's oldest
static bool evict_older_elsewhere(SoloCtx* c, double age) {
    std::lock_guard<std::mutex> l(g_reg_mu);
    double a = 0;
    SoloCtx* x = oldest_parked(c->shared, c, &a);
    if (!x || a <= age) return false;
    return x->g->evict_oldest("park on another card (over budget)");
}

// the store's reclaim hook: down to target bytes, the oldest parked conversation of any card first
static bool reclaim_globally(SlabStore* st, size_t target) {
    std::lock_guard<std::mutex> l(g_reg_mu);
    SoloCtx* any = nullptr;
    for (SoloCtx* x : g_reg) if (x->shared == st) any = x;
    for (int guard = 0; guard < 1000 && used_now(any, st) > target; ++guard) {
        double age = 0;
        SoloCtx* x = oldest_parked(st, nullptr, &age);
        if (!x) return false;
        x->g->evict_oldest("the reclaim hook");  // to storage if it is on, else it is dropped
    }
    return used_now(any, st) <= target;
}

namespace solo {
extern std::string g_open_err;  // constrain_api.cpp, with solo_open_error
}
// Model construction is serialised: mem.cpp keeps the allocator's state (sealed, lent buffers) for the whole process, so two
// cards must not load at the same time. Serving is not serialised.
static std::mutex g_load_mu;

// Everything the stored bits of a conversation depend on: the model files, this engine's arithmetic, and the settings that change it.
// NEO_ARITH: the format of what is stored. The arithmetic itself no longer needs a hand-kept number: arith_probe() below
// measures it at load, and its hash is part of the fingerprint (0.8.0). Before that, NEO_ARITH had to be raised with every
// change that altered K/V rows, index keys or recurrent state (2: 0.7.0, H16; 3: 0.8.0, windows of 9-16 tokens with the hc
// chain in the fp32 tail kernel and 9 columns in one pass, and the probe in the fingerprint).
static constexpr int NEO_ARITH = 3;
// the probe's hash, from the first card that loaded (every card computes it; a card that disagrees says so)
static std::mutex g_arith_mu;
static std::string g_arith;
static std::string fingerprint(const std::string& model, const ModelOptions& mo, int batch) {
    std::string probe;
    {
        std::lock_guard<std::mutex> l(g_arith_mu);
        probe = g_arith.empty() ? "none" : g_arith;
    }
    std::string s = fmt("arith %d probe %s batch %d kv8 %d mtp %d\n", NEO_ARITH, probe.c_str(), batch, mo.kv_int8, mo.load_mtp);
    struct stat st;
    const bool there = stat(model.c_str(), &st) == 0;
    s += fmt("%s %lld %lld\n", model.c_str(), there ? (long long)st.st_size : -1LL, there ? (long long)st.st_mtime : -1LL);
    // all NEO_* engine settings but those that only say where things are kept or how much is logged. NEO_* is also the
    // prefix of setup's and the server's own variables (the model's path, the API key, ...): those are not the engine's,
    // and the second list leaves them out (server/tests/test_env_names.py checks it holds every one the code uses), as it
    // does any name that looks like a secret, since the fingerprint is written in plain text next to stored conversations
    static const char* harmless[] = {"NEO_PARK", "NEO_KV_", "NEO_SNAP", "NEO_LOG", "NEO_MEM_LOG", "NEO_NGRAM", "NEO_VRAM_MARGIN",
                                     "NEO_CALIBRATE", "NEO_BATCH", "NEO_LOOP", "NEO_DRAFT", "NEO_MTP_MAX", "NEO_MTP_GATE", "NEO_PROF",
                                     "NEO_GEN", "NEO_DUMP", "NEO_WARMUP", "NEO_ACC", "NEO_COST", "NEO_STOP", "NEO_SEL_CHECK"};
    static const char* not_engine[] = {"NEO_API_KEY", "NEO_CHART_OUT", "NEO_CTX", "NEO_DATA", "NEO_GPUS", "NEO_IMAGE_CACHE_MB",
                                       "NEO_IMAGE_FETCH", "NEO_IMAGE_MAX_MB", "NEO_INSTALL", "NEO_JOBS", "NEO_LIB", "NEO_MMPROJ",
                                       "NEO_MODEL", "NEO_OUT", "NEO_PID", "NEO_POOL_DEBUG", "NEO_PREVIEW", "NEO_PYTHON",
                                       "NEO_RELEASE_BASE", "NEO_RETRY_WAIT", "NEO_ROOT_OK", "NEO_SERVER_LOG", "NEO_UPDATE_API",
                                       "NEO_WAIT", "NEO_YES"};
    std::vector<std::string> v;
    for (char** e = environ; *e; ++e) {
        if (strncmp(*e, "NEO_", 4)) continue;
        const char* eq = strchr(*e, '=');
        const std::string name(*e, eq ? (size_t)(eq - *e) : strlen(*e));
        bool skip = false;
        for (const char* h : harmless) skip |= !strncmp(*e, h, strlen(h));
        for (const char* h : not_engine) skip |= name == h;
        for (const char* w : {"KEY", "TOKEN", "SECRET", "PASS"}) skip |= name.find(w) != std::string::npos;
        if (!skip) v.push_back(*e);
    }
    std::sort(v.begin(), v.end());
    for (auto& x : v) s += x + "\n";
    return s;
}

// 64-bit hash of bytes (FNV-1a over 8-byte words, then the tail): fast enough for the probe's ~70 MB
static void hash_bytes(uint64_t& h, const uint8_t* p, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        memcpy(&w, p + i, 8);
        h = (h ^ w) * 0x100000001b3ull;
        h ^= h >> 29;
    }
    for (; i < n; ++i) h = (h ^ p[i]) * 0x100000001b3ull;
}

// The arithmetic probe: a fixed 340-token input through the three paths that write what a stored conversation holds
// (a prompt chunk, one-token steps, and verify windows of 4, 9, 12 and 15 tokens that are committed, with the MTP block
// after each as the generator runs it), teacher-forced, so nothing depends on sampling, drafting or the measured costs. Hashed: the K/V rows
// and index keys of its 85 blocks in the page they were written to, the recurrent state (the snapshot a stored
// conversation keeps), and the logits of the steps. Any change of the engine's arithmetic that alters stored bits, even in
// the last bit, changes this hash, and with it the fingerprint, so stored conversations are read again instead of continued
// wrongly. Runs once per card at load, before calibration; the model is reset after it. Returns "" when the context
// cannot park (no K/V streaming), and so can never store a conversation either.
static std::string arith_probe(Model& m, const std::string& path) {
    if (!m.can_park() || !m.store) return "";
    const double t0 = now_s();
    // verify windows: 8 of 4 tokens, then one each of 9, 12 and 15 (the 9-16 paths: the hc tail kernel, 9 columns in one pass)
    constexpr int CYCLE = 16, PROMPT = 256, STEPS = 16, WIN = 16, NWIN = 11;
    constexpr int WINS[NWIN] = {4, 4, 4, 4, 4, 4, 4, 4, 9, 12, 15};
    constexpr int N = PROMPT + STEPS + 4 * 8 + 9 + 12 + 15;
    static_assert(N % 4 == 0, "whole K/V blocks");
    std::vector<int> toks(N);
    for (int i = 0; i < N; ++i) toks[i] = 1000 + 7919 * (i % CYCLE) % 90000;  // a repeated cycle: few n-gram rows to read
    const bool mtp = m.opt.load_mtp;
    const int nv = m.hp.n_vocab;
    std::vector<float> logits((size_t)WIN * nv);
    uint64_t h = 0xcbf29ce484222325ull;
    m.reset();
    if (mtp) m.mtp_reset();
    int pos = 0;
    for (int c = 0; c < PROMPT; c += m.opt.max_batch) {  // the prompt path
        const int n = std::min(m.opt.max_batch, PROMPT - c);
        m.forward(toks.data() + c, n, c, nullptr, false);
        if (mtp) m.mtp_catchup(toks.data() + c, n, c);
    }
    pos = PROMPT;
    for (int i = 0; i < STEPS; ++i, ++pos) {  // one token at a time
        m.forward(&toks[pos], 1, pos, logits.data(), false);
        if (mtp) m.mtp_catchup(&toks[pos], 1, pos);
        hash_bytes(h, (const uint8_t*)logits.data(), (size_t)nv * 4);
    }
    for (int i = 0; i < NWIN; ++i) {  // verify windows, all of them kept
        const int w = WINS[i];
        m.forward(&toks[pos], w, pos, logits.data(), true, true);
        m.commit(w);
        if (mtp) m.mtp_catchup(&toks[pos], w, pos);
        hash_bytes(h, (const uint8_t*)logits.data(), (size_t)w * nv * 4);
        pos += w;
    }
    // the recurrent state, as a snapshot holds it (pinned memory, as save_state needs)
    const int snap = m.store->get(SlabStore::SNAP, true);
    if (snap < 0) throw std::runtime_error("the arithmetic probe: no memory for a state snapshot");
    m.save_state(m.store->ptr(snap));
    CK(cudaDeviceSynchronize());
    hash_bytes(h, m.store->ptr(snap), m.store->slab_bytes(SlabStore::SNAP));
    m.store->unref(snap);
    // the K/V rows and index keys of its blocks, in the page they went to (only what was written: blocks [0, N / 4))
    const int n_attn = Model::store_sizes(path, mtp).n_attn;
    const std::vector<int> pages = m.park_seq(N);
    if (!pages.empty()) {
        const uint8_t* pg = m.store->ptr(pages[0]);
        hash_bytes(h, pg, (size_t)(N / 4) * n_attn * KVS_BLOCK);
        const size_t keys = (size_t)PAGE_BLOCKS * n_attn * KVS_BLOCK;
        for (int ai = 0; ai < n_attn; ++ai) hash_bytes(h, pg + keys + (size_t)ai * PAGE_BLOCKS * 512, (size_t)(N / 4) * 512);
    }
    for (int id : pages) m.store->unref(id);
    m.reset();
    if (mtp) m.mtp_reset();
    const std::string out = fmt("%016llx", (unsigned long long)h);
    fprintf(stderr, "neo: arithmetic probe %s (%.0f ms)%c", out.c_str(), (now_s() - t0) * 1e3, 10);
    return out;
}

// the old SOLO_* names (util.h): copied to NEO_* when the library is loaded, before any switch is read
__attribute__((constructor)) static void neo_env_init() { env_compat(); }

extern "C" {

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
        go.mtp_max = env_int("NEO_MTP_MAX", 3);
        if (const char* v = getenv("NEO_MTP_GATE")) go.mtp_gate = (float)atof(v);
        c->path = path;
        c->mo = mo;
        c->g.reset(new Generator(*c->m, go, env_int("NEO_SNAPSHOTS", 3)));  // state snapshots, 67 MB of pinned memory each
        if (env_int("NEO_ARITH_PROBE", 1)) {  // =0: skip it (the fingerprint then says "none": nothing stored is continued)
            const std::string a = arith_probe(*c->m, path);
            std::lock_guard<std::mutex> l(g_arith_mu);
            if (g_arith.empty()) g_arith = a;
            else if (!a.empty() && a != g_arith)
                fprintf(stderr, "neo: warning: card %d's arithmetic probe gives %s, the first card's %s: its stored conversations "
                        "would not match%c", device, a.c_str(), g_arith.c_str(), 10);
        }
        if (env_int("NEO_CALIBRATE", 1)) c->g->calibrate();  // =0: prior costs (repeatable drafting, for A/B of outputs)
        c->m->warm_up();  // no GPU allocation after this point
        // parked conversations: NEO_PARK_GB of system memory (0 = off); default: half of what is left next to the n-gram table, what
        // streaming can need itself, and 8 GB for everything else
        if (c->m->can_park()) {
            const double GB = 1e9;
            double b = -1;
            if (const char* v = getenv("NEO_PARK_GB")) b = atof(v);
            if (b < 0) {
                const double free = mem_available() / GB, table = (getenv("NEO_NGRAM") && !strcmp(getenv("NEO_NGRAM"), "ssd")) ? 2 : 43;
                const double own = c->m->kv_host_bytes() / GB;
                b = std::max(0.0, (free - table - own - 8) / 2);
                if (b < 2)
                    fprintf(stderr, "neo: conversations are not parked: %.0f GB of system memory is free, of which the n-gram table takes %.0f, this "
                            "context's older K/V up to %.1f and the system 8 (NEO_PARK_GB=N to set a budget)%c", free, table, own, 10), b = 0;
                else b += own;  // one budget for the running conversation and the parked ones
            }
            c->g->set_parking((size_t)(b * GB), !store);  // with a shared store the pool sets its one budget
            if (b > 0) fprintf(stderr, "neo: conversations are parked in up to %.1f GB of system memory%c", b, 10);
            const char *dir = getenv("NEO_PARK_DIR"), *lim = getenv("NEO_PARK_DISK_GB");
            if (b > 0 && dir && *dir && lim && atof(lim) > 0) {
                if (store)
                    fprintf(stderr, "neo: several cards share one conversation store, so the server sets up their storage once, for all of them%c", 10);
                else {
                    c->g->set_storage(dir, (size_t)(atof(lim) * GB), fingerprint(path, mo, c->m->opt.max_batch));
                    fprintf(stderr, "neo: conversations that do not fit there go to %s, up to %.0f GB%c", dir, atof(lim), 10);
                }
            }
        }
        if (store && c->g->parking()) {
            std::lock_guard<std::mutex> l(g_reg_mu);
            c->shared = (SlabStore*)store;
            bool first = true;
            for (SoloCtx* x : g_reg) first &= x->shared != c->shared;
            if (first) c->shared->set_reclaim([st = c->shared](size_t target) { return reclaim_globally(st, target); });
            g_reg.push_back(c.get());
            c->g->evict_older_elsewhere = [x = c.get()](double age) { return evict_older_elsewhere(x, age); };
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
    static const int cut = env_int("NEO_STOP_CUT", 1);  // 0 = as before: a drafted step may commit tokens past the end of the answer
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
// A card being taken out (several cards): its conversations one by one, the running one included, to be imported by another
// card (solo_conv_import). Null when none is left. Call it when the card serves nothing.
void* solo_conv_export_next(void* h) {
    auto* c = (SoloCtx*)h;
    try {
        solo_set_device(h);
        Generator::Conv conv = c->g->export_next();
        if (conv.seq.empty() && conv.pages.empty()) return nullptr;
        return new ConvHandle{std::move(conv)};
    } catch (const std::exception& e) {
        fprintf(stderr, "solo_conv_export_next: %s\n", e.what());
        return nullptr;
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

// Image rows for the next solo_prefill: fp32 [n][n_embd], host, one row per prompt token from index 0; n = 0 clears it.
// Only the rows at image tokens are read (the image token id, or an id >= n_vocab carrying the image's content hash, which
// is how prefix matching and parked conversations tell images apart); every other token takes its row from the table.
// The n-gram table sees the image token there, as llama.cpp does. Used by the next prefill only.
void solo_prefill_embd(void* h, const float* rows, int n) { ((SoloCtx*)h)->g->set_embed_override(rows, n); }
// M-RoPE positions for the next solo_prefill (copied: the array need not outlive the call): four blocks of n ints (t, h/y, w/x, and a fourth that is ignored: the engine
// keeps the cell index there), n = the whole prompt from index 0. An image's tokens take (t = pos_0, pos_0 + row,
// pos_0 + column), and the text after it continues at pos_0 + max(nx, ny), as llama.cpp's mtmd does; the answer continues
// from the last one. Without it (or for the next request) every position is the token's index, as text has always been.
void solo_prefill_pos(void* h, const int* pos4, int n) { ((SoloCtx*)h)->g->set_pos_override(pos4, n); }
// Image rows on demand for the next solo_prefill (the server's way). prepare(user, from): the prefill reuses the prompt up to
// `from` (the running sequence, or a parked or stored conversation) and an image token (an id >= n_vocab) lies at or after it;
// get the images from there on ready, 0 on success. row(user, i, &run): image token i's row (n_embd floats), and how many
// consecutive rows follow it in the same buffer. A nonzero prepare or a null row fails the prefill with -4. Images in the
// reused part are never asked for, which is what keeps a resumed conversation from encoding its images again. Called on the
// thread that called solo_prefill.
typedef int (*solo_img_prepare_fn)(void* user, int from);
typedef const float* (*solo_img_row_fn)(void* user, int i, int* run);
void solo_prefill_images(void* h, solo_img_prepare_fn prepare, solo_img_row_fn row, void* user) {
    Generator::ImageSource s;
    if (prepare && row) {
        s.prepare = [=](int from) { return prepare(user, from) == 0; };
        s.row = [=](int i, int* run) { return row(user, i, run); };
    }
    ((SoloCtx*)h)->g->set_image_source(std::move(s));
}

// ---- the vision encoder (vision.h): one per process, on the CPU, shared by every card; encodes are serialised inside it.
// Errors: solo_vis_error, per thread.
static thread_local std::string t_vis_err;
const char* solo_vis_error() { return t_vis_err.c_str(); }
// the projector file (mmproj-*.gguf); null on error (solo_vis_error)
void* solo_vis_open(const char* mmproj) {
    try {
        return new VisionEncoder(mmproj);
    } catch (const std::exception& e) {
        t_vis_err = e.what();
        return nullptr;
    }
}
void solo_vis_close(void* v) { delete (VisionEncoder*)v; }
// floats per image token (the text model's width), and the most tokens one image becomes
int solo_vis_dim(void* v) { return ((VisionEncoder*)v)->params().proj_dim; }
int solo_vis_max_tokens(void* v) { return ((VisionEncoder*)v)->params().max_tokens; }
// From the header alone: info = width, height, resized width, height, tokens across, down. 0, or -1 (solo_vis_error).
int solo_vis_probe(void* v, const unsigned char* data, long n, int* info) {
    try {
        const auto r = ((VisionEncoder*)v)->probe(data, (size_t)std::max(0L, n));
        info[0] = r.w, info[1] = r.h, info[2] = r.rw, info[3] = r.rh, info[4] = r.nx, info[5] = r.ny;
        return 0;
    } catch (const std::exception& e) {
        t_vis_err = e.what();
        return -1;
    }
}
// Encode: out gets nx*ny rows of solo_vis_dim floats (cap: floats it has room for), info as solo_vis_probe, ms = preprocess
// and encode milliseconds. 0, or -1 (solo_vis_error).
int solo_vis_encode(void* v, const unsigned char* data, long n, float* out, long cap, int* info, double* ms) {
    try {
        const VisionResult r = ((VisionEncoder*)v)->encode_bytes(data, (size_t)std::max(0L, n));
        if ((long)r.embd.size() > cap) throw std::runtime_error("vision: the output buffer is too small");
        memcpy(out, r.embd.data(), r.embd.size() * 4);
        info[0] = info[1] = 0, info[2] = r.width, info[3] = r.height, info[4] = r.nx, info[5] = r.ny;
        ms[0] = r.preprocess_ms, ms[1] = r.encode_ms;
        return 0;
    } catch (const std::exception& e) {
        t_vis_err = e.what();
        return -1;
    }
}

// the text model's width, so the caller knows how many floats a row is
int solo_n_embd(void* h) { return ((SoloCtx*)h)->m->hp.n_embd; }
// returns the first sampled token, -1 on error, -3 when cancelled (solo_cancel), -4 when an image could not be had
// (solo_prefill_images; what was read is kept, as with -3); *computed: prompt tokens actually run (prefix reuse)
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
        make_room_globally(c, toks, n);
        std::vector<int> p(toks, toks + n);
        if (c->shared) c->last_prompt = p;
        const int k = c->g->prefill(p, sp, seed);
        if (k == -2) return -4;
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

// logprobs for the next requests: k < 0 off (nothing runs), else the top-k count (at most solo_logprobs_top())
void solo_logprobs_config(void* h, int k) { ((SoloCtx*)h)->g->logprobs_k = k < 0 ? -1 : std::min(k, LP_TOP); }
int solo_logprobs_top() { return LP_TOP; }
int solo_logprobs_size() { return (int)sizeof(TokLogprob); }
// the logprobs of the tokens the last solo_prefill, solo_step or solo_force decided, in order (TokLogprob, sample.h); returns
// how many were written
int solo_logprobs(void* h, void* out, int cap) {
    const auto& v = ((SoloCtx*)h)->g->lp_out;
    const int n = std::min<int>((int)v.size(), cap);
    if (n > 0) memcpy(out, v.data(), n * sizeof(TokLogprob));
    return n;
}

// ---- constrained output (constrain.h): the vocabulary, grammars and constraints are in constrain_api.cpp, which builds
// without CUDA too (the CPU-only library of the tests); here only what needs a context
// the constraint of the next requests on this context (null: none; nothing of it runs then)
void solo_constrain(void* h, void* c) { ((SoloCtx*)h)->g->constraint = (Constraint*)c; }
// the constraint's figures: checks, masks, masks from its cache, mask time (us), configurations; and the context's last
// answer: rows drawn again, extra draws after a superset mask, drafts cut, host time (us)
void solo_constraint_stats(void* h, void* c, long* s) {
    auto* k = (Constraint*)c;
    s[0] = k->counters.checks, s[1] = k->counters.masks, s[2] = k->counters.mask_hits, s[3] = (long)(k->counters.mask_ms * 1e3);
    s[4] = k->configs();
    const auto& g = ((SoloCtx*)h)->g->cons_stats;
    s[5] = g.redrawn, s[6] = g.extra, s[7] = g.drafts_cut, s[8] = (long)(g.ms * 1e3);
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
    {
        std::lock_guard<std::mutex> l(g_reg_mu);  // no other card's eviction reaches into it from now on
        g_reg.erase(std::remove(g_reg.begin(), g_reg.end(), c), g_reg.end());
        c->g->evict_older_elsewhere = nullptr;  // storing its own conversations below must not push out other cards'
    }
    try {
        solo_set_device(h);  // its card and scratch: a card taken out is closed from another thread than the one that served it
        c->g->store_all();
    } catch (const std::exception& e) {
        fprintf(stderr, "solo_close: %s%c", e.what(), 10);
    }
    std::lock_guard<std::mutex> load(g_load_mu);  // the allocator's bookkeeping is shared with a card that may be loading now
    delete c;
}
// ---- storage for parked conversations (disk.h), switched on here rather than by NEO_PARK_DIR at load: by the pool for
// several cards, which share one DiskStore as they share one SlabStore, and by a running server that turns it on. Either way,
// conversations of fewer than 2,048 tokens are never stored, and what is stored survives a restart (it is matched by the
// fingerprint of the model file and the settings).

// One card, while it serves (call it between requests): conversations that do not fit in RAM go to dir, up to gb GB; what is
// stored there from an earlier run with the same model and settings is found again. 0; -1: this context does not park
// conversations, or the folder cannot be used (solo_open_error).
int solo_storage_attach(void* h, const char* dir, double gb) {
    auto* c = (SoloCtx*)h;
    try {
        if (!c->g->parking() || gb <= 0 || !dir || !*dir) throw std::runtime_error("conversations are not parked here, so none can be stored");
        c->g->set_storage(dir, (size_t)(gb * 1e9), fingerprint(c->path, c->mo, c->m->opt.max_batch));
        fprintf(stderr, "neo: conversations that do not fit in memory go to %s, up to %.0f GB%c", dir, gb, 10);
        return 0;
    } catch (const std::exception& e) {
        g_open_err = e.what();
        return -1;
    }
}
// Several cards: one DiskStore over the shared store (solo_store_new), for every card (solo_disk_attach). fp: solo_fingerprint's,
// the same for every card. Null on error (solo_open_error). The handle keeps it; solo_disk_free gives the handle's reference back
// (the cards keep theirs until they close).
void* solo_disk_new(void* store, const char* dir, double gb, const char* fp) {
    try {
        auto* st = (SlabStore*)store;
        if (!st || gb <= 0 || !dir || !*dir) throw std::runtime_error("storage needs a store, a folder and a size");
        auto d = std::make_shared<DiskStore>(*st, dir, (size_t)(gb * 1e9), fp ? fp : "", st->slab_bytes(SlabStore::PAGE), st->slab_bytes(SlabStore::SNAP));
        fprintf(stderr, "neo: conversations that do not fit in memory go to %s, up to %.0f GB, for every card%c", dir, gb, 10);
        return new std::shared_ptr<DiskStore>(std::move(d));
    } catch (const std::exception& e) {
        g_open_err = e.what();
        return nullptr;
    }
}
// give the shared DiskStore to a card (between requests); 0, or -1 if the card does not park conversations
int solo_disk_attach(void* h, void* disk) {
    auto* c = (SoloCtx*)h;
    if (!c->g->parking() || !disk) return -1;
    c->g->set_storage(*(std::shared_ptr<DiskStore>*)disk);
    return 0;
}
void solo_disk_free(void* disk) { delete (std::shared_ptr<DiskStore>*)disk; }
// The running conversation and every parked one of this card to storage (those of 2,048 tokens or more), and wait until it is
// written: what solo_close does first. Call it between requests; the card goes on serving afterwards.
void solo_store_all(void* h) {
    try {
        ((SoloCtx*)h)->g->store_all();
    } catch (const std::exception& e) {
        fprintf(stderr, "solo_store_all: %s%c", e.what(), 10);
    }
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
