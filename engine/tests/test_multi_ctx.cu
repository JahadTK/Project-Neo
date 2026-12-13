// test_multi_ctx: two cards, one process, one store. A conversation parked on card A is handed to card B, and the answer
// that B continues with must be bit-identical to the answer A would have given.
//
//   test_multi_ctx MODEL.gguf [--cards 0,1] [--ctx 65536] [--tokens 4096] [--gen 32]
//
// This is the claim the multi-card server rests on (docs/UNITY-PLAN.md section 9.1). It uses the C API only, so it tests
// exactly what the server calls.
#include "../src/util.h"

#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

using namespace solo;

namespace {

struct Api {
    void* L;
    void* (*open_dev)(const char*, int, int, int, int, int, void*);
    void* (*store_new)(long, long);
    void (*store_free)(void*);
    void (*store_budget)(void*, long);
    void (*set_device)(void*);
    void (*request)(void*, const int*, int, int, const int*, int);
    int (*prefill)(void*, const int*, int, float, int, float, float, unsigned long long, int*);
    int (*step)(void*, int*, int);
    void* (*conv_export)(void*, const int*, int);
    int (*conv_import)(void*, void*);
    int (*conv_tokens)(void*);
    void (*conv_free)(void*);
    void (*close)(void*);
    const char* (*open_error)();

    explicit Api(const char* lib) {
        L = dlopen(lib, RTLD_NOW);
        if (!L) { fprintf(stderr, "cannot load %s: %s\n", lib, dlerror()); exit(2); }
        auto sym = [&](const char* n) {
            void* p = dlsym(L, n);
            if (!p) { fprintf(stderr, "%s is missing from %s: this is not the engine of this version\n", n, lib); exit(2); }
            return p;
        };
        open_dev = (decltype(open_dev))sym("solo_open_dev");
        store_new = (decltype(store_new))sym("solo_store_new");
        store_free = (decltype(store_free))sym("solo_store_free");
        store_budget = (decltype(store_budget))sym("solo_store_budget");
        set_device = (decltype(set_device))sym("solo_set_device");
        request = (decltype(request))sym("solo_request");
        prefill = (decltype(prefill))sym("solo_prefill");
        step = (decltype(step))sym("solo_step");
        conv_export = (decltype(conv_export))sym("solo_conv_export");
        conv_import = (decltype(conv_import))sym("solo_conv_import");
        conv_tokens = (decltype(conv_tokens))sym("solo_conv_tokens");
        conv_free = (decltype(conv_free))sym("solo_conv_free");
        close = (decltype(close))sym("solo_close");
        open_error = (decltype(open_error))sym("solo_open_error");
    }
};

// A prompt of `n` tokens that is the same every run, and a second one that shares its first half (the same conversation
// continued, as a client sends it).
std::vector<int> prompt_of(int n, int seed) {
    std::vector<int> v(n);
    unsigned s = (unsigned)seed;
    for (int i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        v[i] = (int)(s % 100000) + 1000;  // inside the vocabulary, away from control tokens
    }
    return v;
}

// Greedy continuation of `n` tokens after a prompt, through the same calls the server makes.
std::vector<int> generate(Api& a, void* h, const std::vector<int>& prompt, int n, int* computed = nullptr) {
    a.set_device(h);
    a.request(h, nullptr, 0, -1, nullptr, 0);
    int comp = 0;
    const int first = a.prefill(h, prompt.data(), (int)prompt.size(), 0.f, 0, 1.f, 0.f, 1, &comp);
    if (computed) *computed = comp;
    if (first < 0) { fprintf(stderr, "prefill failed\n"); exit(1); }
    std::vector<int> out{first};
    while ((int)out.size() < n) {
        int buf[64];
        const int k = a.step(h, buf, 64);
        if (k <= 0) break;
        for (int i = 0; i < k && (int)out.size() < n; ++i) out.push_back(buf[i]);
    }
    return out;
}

bool same(const std::vector<int>& a, const std::vector<int>& b, const char* what) {
    if (a == b) {
        printf("ok    %s (%zu tokens)\n", what, a.size());
        return true;
    }
    size_t i = 0;
    while (i < a.size() && i < b.size() && a[i] == b[i]) ++i;
    printf("FAIL  %s: differs at token %zu of %zu/%zu\n", what, i, a.size(), b.size());
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: test_multi_ctx MODEL.gguf [--cards 0,1] [--ctx N] [--tokens N] [--gen N] [--lib PATH]\n");
        return 2;
    }
    std::string model = argv[1], lib;
    int ctx = 65536, nt = 4096, gen = 32, c0 = 0, c1 = 1;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&] { return std::string(argv[++i]); };
        if (a == "--ctx") ctx = atoi(val().c_str());
        else if (a == "--tokens") nt = atoi(val().c_str());
        else if (a == "--gen") gen = atoi(val().c_str());
        else if (a == "--lib") lib = val();
        else if (a == "--cards") {
            const std::string v = val();
            const size_t k = v.find(',');
            c0 = atoi(v.c_str());
            c1 = k == std::string::npos ? c0 + 1 : atoi(v.c_str() + k + 1);
        }
    }
    if (lib.empty()) lib = "./libsolo_api.so";
    // parking (and so handover) needs K/V streaming, which the server always sets; the engine reads it from the environment
    setenv("SOLO_KV_STREAM", "1", 0);
    Api a(lib.c_str());

    // one store for both cards, as the pool makes it; the model checks the sizes on attach
    void* store = a.store_new(64L << 20, 96L << 20);
    a.store_budget(store, 4L << 30);
    void* A = a.open_dev(model.c_str(), ctx, 0, 1, 1, c0, store);
    if (!A) { fprintf(stderr, "card %d: %s\n", c0, a.open_error()); return 1; }
    void* B = a.open_dev(model.c_str(), ctx, 0, 1, 1, c1, store);
    if (!B) { fprintf(stderr, "card %d: %s\n", c1, a.open_error()); return 1; }
    printf("two contexts on cards %d and %d, one store\n", c0, c1);

    const std::vector<int> p1 = prompt_of(nt, 1);
    std::vector<int> p2 = p1;
    p2.resize(nt + 64);
    for (int i = nt; i < (int)p2.size(); ++i) p2[i] = 2000 + i;

    // 1. the same prompt on both cards: the cards are identical, so the answers must be
    const std::vector<int> a1 = generate(a, A, p1, gen);
    const std::vector<int> b1 = generate(a, B, p1, gen);
    bool ok = same(a1, b1, "the same prompt on both cards");

    // 2. park the conversation on A by asking B for it (A is idle, so its conversation is parked when it is asked again)
    //    then hand it to B and continue there
    const std::vector<int> a2 = generate(a, A, p2, gen);  // A continues p1 -> p2: the conversation is in A
    // ask A for something else, so that the p1/p2 conversation is parked
    generate(a, A, prompt_of(nt, 7), 4);
    void* h = a.conv_export(A, p2.data(), (int)p2.size());
    if (!h) { printf("FAIL  the conversation was not parked on card %d\n", c0); ok = false; }
    else {
        printf("ok    exported %d tokens from card %d\n", a.conv_tokens(h), c0);
        if (a.conv_import(B, h) != 0) { printf("FAIL  import into card %d\n", c1); a.conv_free(h); ok = false; }
        else {
            a.conv_free(h);  // imported: B owns it now
            // B continues the same conversation; it must be exactly what A would have written
            const std::vector<int> b2 = generate(a, B, p2, gen);
            ok = same(a2, b2, "a conversation handed to the other card") && ok;
        }
    }

    // 3. a conversation that is not parked: export finds nothing, and the caller re-reads (the fallback). The prompt must
    //    share no start with the parked one, or the engine's prefix matching finds it, which is the right answer then.
    //    B still holds the conversation that was handed to it, so export it first: it is the only one there.
    void* again = a.conv_export(B, p2.data(), (int)p2.size());
    if (again) a.conv_free(again);
    std::vector<int> other(nt);
    for (int i = 0; i < nt; ++i) other[i] = 200000 + i * 7;  // a different vocabulary region, no common prefix
    void* none = a.conv_export(B, other.data(), nt);
    printf(none ? "FAIL  export found a conversation that is not there\n" : "ok    export of an unknown conversation is null\n");
    ok = ok && !none;
    if (none) a.conv_free(none);

    a.close(A);
    a.close(B);
    a.store_free(store);
    printf(ok ? "PASS\n" : "FAIL\n");
    return ok ? 0 : 1;
}
