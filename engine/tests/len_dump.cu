// len_dump: a hash of the logits after prompts of many lengths, all in one process. Two builds, or two ways to compute the same, are compared with
// diff. The lengths are chosen so that the last step, the last tile and the last piece of a card's half (duo.h) have every size that a kernel
// treats differently: 1 to 40 rows, and around 128, 512 and the prompt step.
//   len_dump MODEL.gguf TOKENS.txt OUT.txt [--step 6144] [--only plain,slots,writer,restored]
// plain: from an empty context, and behind a first prompt of 492 or 3,001 tokens (a quarter of the lengths)
// slots: a conversation in the second slot; then both write in one step
// writer: another conversation writes between the layers of the prompt (its windows are hashed too)
// restored: the first prompt is set aside and taken up again before the second one: the lines are those of `plain`
// Two linked cards: NEO_DUO=1 and two CUDA_VISIBLE_DEVICES. NEO_DEBUG_STALE=1 fills what a kernel leaves out with numbers that are none
// (gemm.h): the hashes must stay the same. Exit code 1: a logit is not a number.
#include "../src/model.h"
#include "../src/pages.h"
#include "../src/util.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>
using namespace neo;

int main(int argc, char** argv) {
    if (argc < 4) return 2;
    int step = 6144;
    std::string only = "plain,slots,writer,restored";
    for (int i = 4; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--step")) step = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--only")) only = argv[i + 1];
        else return fprintf(stderr, "unknown argument %s\n", argv[i]), 2;
    }
    auto on = [&](const char* m) { return ("," + only + ",").find(std::string(",") + m + ",") != std::string::npos; };
    std::vector<int> t;
    {
        std::ifstream f(argv[2]);
        int v;
        while (f >> v) t.push_back(v);
    }
    std::vector<int> ns;
    for (int b : {0, 256, 512, 768, 1024, 1536, 2048}) {
        for (int d : {1, 2, 3, 7, 15, 16, 17, 18, 24, 31, 32, 33, 40, 63, 65, 100, 127, 129, 200}) ns.push_back(b + d);
        if (b) ns.push_back(b), ns.push_back(b - 1);
    }
    for (int d : {-1, 0, 1, 2, 15, 16, 17, 33, 130, 513, 530, 1025, 1300}) ns.push_back(step + d);
    std::sort(ns.begin(), ns.end());
    ns.erase(std::unique(ns.begin(), ns.end()), ns.end());
    std::vector<int> few;
    for (size_t i = 0; i < ns.size(); i += 4) few.push_back(ns[i]);
    for (int b : {512, 1024, 2048}) for (int d : {1, 5, 16, 257, 270}) few.push_back(b + d);
    FILE* f = fopen(argv[3], "w");
    bool bad = false;
    for (int two = 0; two < 2; ++two) {  // one slot, then two
        if (two ? !(on("slots") || on("writer")) : !(on("plain") || on("restored"))) continue;
        const std::string path = argv[1];
        const Model::StoreSizes sz = Model::store_sizes(path, true, env_int("NEO_DUO", 0) != 0);
        std::shared_ptr<SlabStore> store(make_local_store(sz.page, sz.snap, (size_t)-1));
        ModelOptions mo;
        mo.max_ctx = 16384;
        mo.max_batch = step;
        mo.load_mtp = true;
        mo.logit_rows = 16;
        mo.kv_stream = 1;
        mo.store = store;
        mo.slots = two ? 2 : 1;
        Model m(argv[1], mo);
        m.warm_up();
        const int V = m.hp.n_vocab;
        std::vector<float> lg((size_t)16 * V);
        auto hash = [&](int rows) {
            uint64_t x = 1469598103934665603ull;
            for (size_t i = 0; i < (size_t)rows * V; ++i) {
                uint32_t u;
                memcpy(&u, &lg[i], 4);
                x = (x ^ u) * 1099511628211ull;
                bad |= lg[i] != lg[i];
            }
            return (unsigned long long)x;
        };
        auto conv = [&](int q) { return t.data() + 20000L * q; };
        auto start = [&](int q) {
            m.use_seq(q);
            m.reset();
            m.mtp_reset();
            m.set_positions(nullptr, 0, 0);
        };
        auto read = [&](int q, int from, int n) {
            m.use_seq(q);
            for (int p = 0; p < n; p += step) {
                const int k = std::min(step, n - p);
                m.forward(conv(q) + from + p, k, from + p, nullptr, false);
                m.use_seq(q);
                m.mtp_catchup(conv(q) + from + p, k, from + p);
            }
            m.read_logits(1, lg.data());
            return hash(1);
        };
        if (!two) {
            for (int first : {0, 492, 3001})
                for (int n : first ? few : ns) {
                    if (on("plain")) {
                        start(0);
                        if (first) read(0, 0, first);
                        fprintf(f, "plain %d + %d: %016llx\n", first, n, read(0, first, n));
                    }
                    if (on("restored") && first) {
                        start(0);
                        read(0, 0, first);
                        const int id = store->get(SlabStore::SNAP, true);
                        m.save_state(store->ptr(id));
                        CK(cudaDeviceSynchronize());
                        const std::vector<int> pages = m.park_seq(first);
                        start(0);
                        read(0, 0, 777);  // something else in between
                        start(0);
                        m.resume_seq(pages, first, t.data(), false);
                        m.load_state(store->ptr(id));
                        fprintf(f, "restored %d + %d: %016llx\n", first, n, read(0, first, n));
                        store->unref(id);
                        for (int p : pages) store->unref(p);
                    }
                    fflush(f);
                }
            continue;
        }
        for (int n : few) {
            const int first = 492;
            if (on("slots")) {
                start(0), read(0, 0, first);
                start(1);
                const auto a = read(1, 0, n);
                std::vector<Seg> segs = {{1, conv(1) + n, 3, n}, {0, conv(0) + first, 4, first}};
                m.forward_segs(segs);
                m.use_seq(1), m.read_logits(3, lg.data());
                const auto b = hash(3);
                m.use_seq(0), m.read_logits(4, lg.data());
                fprintf(f, "slots %d: %016llx then %016llx and %016llx\n", n, a, b, hash(4));
            }
            if (on("writer")) {
                start(0), read(0, 0, first);
                start(1), read(1, 0, 300);
                int p = first, i = 0;
                uint64_t w = 0;
                m.set_on_layer([&] {
                    if (i >= 40) return;
                    m.use_seq(0);
                    const int k = 1 + i % 5, keep = 1 + i % k;
                    m.mtp_draft(conv(0)[p], p, 0);
                    m.forward(conv(0) + p, k, p, lg.data(), k > 1, k > 1);
                    w = w * 31 + hash(k > 1 ? k : 1);
                    if (k > 1) m.commit(keep);
                    m.mtp_catchup(conv(0) + p, k > 1 ? keep : 1, p);
                    p += k > 1 ? keep : 1, ++i;
                });
                const auto a = read(1, 300, n);
                m.set_on_layer(nullptr);
                fprintf(f, "writer 300 + %d: %016llx, the other's %d windows %016llx\n", n, a, i, (unsigned long long)w);
            }
            fflush(f);
        }
    }
    fclose(f);
    if (bad) fprintf(stderr, "len_dump: a logit is not a number\n");
    return bad;
}
