// test_restore: a conversation taken up by a model that never read it (after a restart, or on another card) must go on exactly
// as in the model that did: the same K/V rows, index keys, recurrent state and logits, byte for byte.
//
//   test_restore MODEL.gguf IDS.txt     (IDS: at least 5,100 token ids; about 20 s on one card)
//
// For sequence lengths that end 3 to 0 tokens into a 4-token block: one model reads the sequence and parks it, then goes on from
// its pages; then a model in another process, which never saw the tokens, goes on from the same bytes. (A second model in the same
// process can be given the first one's freed memory, contents and all, and hides such a fault.) Until 0.9.0 the second one differed whenever the
// length was not a multiple of 4: the block that was open at the end got its index key at position 0, because the table of the
// cells' positions started empty and only held the cells the model had read itself.
#include "../src/gguf.h"
#include "../src/kvs.h"
#include "../src/model.h"
#include "../src/pages.h"
#include "../src/pkfmt.h"
#include "../src/util.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

using namespace neo;

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: test_restore MODEL.gguf IDS.txt\n");
        return 2;
    }
    std::vector<int> toks;
    {
        std::ifstream f(argv[2]);
        for (int v; f >> v;) toks.push_back(v);
    }
    constexpr int BASE = 5000, FIRST = 30, STEPS = 12, NL = 4;  // then a 30-token prompt chunk and 12 single tokens
    constexpr int N = BASE + 4 + FIRST + STEPS;
    // 5003, 4902, 4801, 4700 tokens: 3, 2, 1 and 0 into a block, and far enough apart that going on from one does not give the
    // model the positions the next one needs
    auto len = [](int l) { return BASE + 3 - 101 * l; };
    if ((int)toks.size() < N) {
        fprintf(stderr, "test_restore: %d token ids needed, %zu given\n", N, toks.size());
        return 2;
    }
    const std::string path = argv[1];
    const Model::StoreSizes sz = Model::store_sizes(path, true);
    int NV;
    {
        GGUF g(path);
        NV = (int)g.need("token_embd.weight").ne[1];
    }
    // what the first process leaves for the second (made before CUDA starts: a process that uses it cannot fork)
    const size_t box_n = (size_t)3 << 30;
    uint8_t* const box = (uint8_t*)mmap(nullptr, box_n, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (box == MAP_FAILED) {
        fprintf(stderr, "test_restore: no shared memory\n");
        return 2;
    }
    size_t at = 0;
    auto put = [&](const void* p, size_t n) {
        if (at + n > box_n) throw std::runtime_error("test_restore: the shared memory is too small");
        memcpy(box + at, p, n);
        at += n;
    };
    auto take = [&](void* p, size_t n) {
        memcpy(p, box + at, n);
        at += n;
    };
    fflush(stdout);
    const pid_t child = fork();
    if (child < 0) return 2;
    if (child > 0) {
        int rc = 0;
        waitpid(child, &rc, 0);
        if (!WIFEXITED(rc) || WEXITSTATUS(rc) != 0) {
            fprintf(stderr, "test_restore: the first process failed\n");
            return 2;
        }
    }
    std::shared_ptr<SlabStore> store(make_local_store(sz.page, sz.snap, (size_t)-1));
    ModelOptions mo;
    mo.max_ctx = 32768;
    mo.max_batch = 2048;
    mo.load_mtp = true;
    mo.logit_rows = 16;
    mo.kv_stream = 1;
    mo.store = store;

    struct Saved {
        std::vector<int> pages;
        int snap = -1;
    };
    struct Result {
        std::vector<uint8_t> rows, keys, state;
        std::vector<float> logits;
    };
    auto save = [&](Model& m) {
        const int id = store->get(SlabStore::SNAP, true);
        if (id < 0) throw std::runtime_error("no memory for a snapshot");
        m.save_state(store->ptr(id));
        CK(cudaDeviceSynchronize());
        return id;
    };
    // the sequence [0, n) goes on from s: a prompt chunk, then single tokens; then everything it left
    auto go_on = [&](Model& m, const Saved& s, int n) {
        Result r;
        const int nv = NV;
        r.logits.resize((size_t)(STEPS + 1) * nv);
        m.reset();
        m.mtp_reset();
        m.resume_seq(s.pages, n, toks.data(), false);
        m.load_state(store->ptr(s.snap));
        m.forward(&toks[n], FIRST, n, r.logits.data(), false);
        m.mtp_catchup(&toks[n], FIRST, n);
        for (int i = 0; i < STEPS; ++i) {
            const int p = n + FIRST + i;
            m.forward(&toks[p], 1, p, r.logits.data() + (size_t)(i + 1) * nv, false);
            m.mtp_catchup(&toks[p], 1, p);
        }
        const int id = save(m), end = n + FIRST + STEPS, blocks = end / 4;
        r.state.assign(store->ptr(id), store->ptr(id) + m.state_bytes());
        store->unref(id);
        const std::vector<int> pages = m.park_seq(end);
        const size_t kv = (size_t)sz.n_attn * kvs_block(2), k0 = (size_t)PAGE_BLOCKS * kv;
        for (int b = 0; b < blocks; ++b) {
            const uint8_t* pg = store->ptr(pages[b / PAGE_BLOCKS]);
            const size_t i = b % PAGE_BLOCKS;
            r.rows.insert(r.rows.end(), pg + i * kv, pg + (i + 1) * kv);
            for (int l = 0; l < sz.n_attn; ++l) {
                const uint8_t *g = pg + k0 + (size_t)l * pk_group_bytes(pk_bits()), *k = g + i * pk_key_bytes(pk_bits()), *sc = g + PK_SCALES + i * 4;
                r.keys.insert(r.keys.end(), k, k + pk_key_bytes(pk_bits()));
                if (pk_bits() == 8) r.keys.insert(r.keys.end(), sc, sc + 4);
            }
        }
        for (int p : pages) store->unref(p);
        return r;
    };

    const int np = (BASE + PAGE_TOKENS + 2) / PAGE_TOKENS;
    if (child == 0) {
        Model m(path, mo);
        m.warm_up();
        for (int l = 0; l < NL; ++l) {
            const int n = len(l);
            m.reset();
            m.mtp_reset();
            for (int c = 0; c < n; c += mo.max_batch) {
                const int t = std::min(mo.max_batch, n - c);
                m.forward(&toks[c], t, c, nullptr, false);
                m.mtp_catchup(&toks[c], t, c);
            }
            Saved s;
            s.snap = save(m);
            s.pages = m.park_seq(n);
            put(store->ptr(s.snap), sz.snap);
            for (int p : s.pages) put(store->ptr(p), sz.page);
            const Result r = go_on(m, s, n);
            for (const std::vector<uint8_t>* v : {&r.rows, &r.keys, &r.state}) {
                const size_t k = v->size();
                put(&k, sizeof k);
                put(v->data(), k);
            }
            put(r.logits.data(), r.logits.size() * 4);
        }
        fflush(stderr);
        _exit(0);
    }
    Saved saved[NL];
    Result same[NL];
    for (int l = 0; l < NL; ++l) {
        saved[l].snap = store->get(SlabStore::SNAP, true);
        take(store->ptr(saved[l].snap), sz.snap);
        for (int i = 0; i < np; ++i) {
            saved[l].pages.push_back(store->get(SlabStore::PAGE, true));
            take(store->ptr(saved[l].pages.back()), sz.page);
        }
        for (std::vector<uint8_t>* v : {&same[l].rows, &same[l].keys, &same[l].state}) {
            size_t k = 0;
            take(&k, sizeof k);
            v->resize(k);
            take(v->data(), k);
        }
        same[l].logits.resize((size_t)(STEPS + 1) * NV);
        take(same[l].logits.data(), same[l].logits.size() * 4);
    }
    int bad = 0;
    Model m(path, mo);
    m.warm_up();
    for (int l = 0; l < NL; ++l) {
        const Result r = go_on(m, saved[l], len(l));
        const bool rows = r.rows == same[l].rows, keys = r.keys == same[l].keys, state = r.state == same[l].state;
        const bool logits = !memcmp(r.logits.data(), same[l].logits.data(), r.logits.size() * 4);
        std::string where;
        const size_t kb = pk_key_bytes(pk_bits()) + (pk_bits() == 8 ? 4 : 0);
        for (size_t i = 0; i + kb <= r.keys.size() && where.empty(); i += kb)
            if (memcmp(&r.keys[i], &same[l].keys[i], kb)) where = fmt(" (first at block %zu, the open one is %d)", i / kb / sz.n_attn, len(l) / 4);
        const bool ok = rows && keys && state && logits;
        bad += !ok;
        printf("%s %d tokens: K/V rows %s, index keys %s%s, state %s, logits %s\n", ok ? "ok   " : "FAIL ", len(l), rows ? "same" : "DIFFER",
               keys ? "same" : "DIFFER", where.c_str(), state ? "same" : "DIFFER", logits ? "same" : "DIFFER");
        fflush(stdout);
    }
    for (Saved& s : saved) {
        for (int p : s.pages) store->unref(p);
        store->unref(s.snap);
    }
    printf("%s\n", bad ? "FAILED" : "passed");
    return bad != 0;
}
