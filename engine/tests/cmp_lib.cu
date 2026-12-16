// cmp_lib: the same prompt and seed through two engine libraries, printing the token ids. Used to check that a change to
// the engine (the per-model scratch, docs/UNITY-PLAN.md) does not change a single token on one card.
//
//   cmp_lib MODEL.gguf LIB --tokens N --gen N [--card N] [--tokfile FILE]
#include "../src/util.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

// a function of the library: neo_NAME, or solo_NAME in libraries before 0.10.0
static void* sym(void* L, const char* name) {
    void* f = dlsym(L, (std::string("neo_") + name).c_str());
    return f ? f : dlsym(L, (std::string("solo_") + name).c_str());
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: cmp_lib MODEL LIB [--tokens N] [--gen N] [--card N]\n"); return 2; }
    const char* model = argv[1];
    const char* lib = argv[2];
    int nt = 4096, gen = 32, card = 0;
    std::string tokfile;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--tokens") nt = atoi(argv[++i]);
        else if (a == "--gen") gen = atoi(argv[++i]);
        else if (a == "--card") card = atoi(argv[++i]);
        else if (a == "--tokfile") tokfile = argv[++i];
    }
    setenv("NEO_KV_STREAM", "1", 0);
    void* L = dlopen(lib, RTLD_NOW);
    if (!L) { fprintf(stderr, "cannot load %s: %s\n", lib, dlerror()); return 2; }
    auto open_ = (void*(*)(const char*, int, int, int, int))sym(L, "open");
    auto set_dev = (void(*)(void*))sym(L, "set_device");
    auto request = (void(*)(void*, const int*, int, int, const int*, int))sym(L, "request");
    auto prefill = (int(*)(void*, const int*, int, float, int, float, float, unsigned long long, int*))sym(L, "prefill");
    auto step = (int(*)(void*, int*, int))sym(L, "step");
    auto close_ = (void(*)(void*))sym(L, "close");
    auto err = (const char*(*)())sym(L, "open_error");
    void* h = open_(model, 65536, 0, 1, 1);
    if (!h) { fprintf(stderr, "open failed: %s\n", err()); return 1; }
    if (set_dev) set_dev(h);
    std::vector<int> p;
    if (!tokfile.empty()) {  // real text, as the perplexity runs use it
        FILE* f = fopen(tokfile.c_str(), "r");
        if (!f) { fprintf(stderr, "cannot read %s\n", tokfile.c_str()); return 2; }
        int t;
        while ((int)p.size() < nt && fscanf(f, "%d", &t) == 1) p.push_back(t);
        fclose(f);
        nt = (int)p.size();
    } else {
        p.resize(nt);
        unsigned s = 1;
        for (int i = 0; i < nt; ++i) { s = s * 1664525u + 1013904223u; p[i] = (int)(s % 100000) + 1000; }
    }
    request(h, nullptr, 0, -1, nullptr, 0);
    int comp = 0;
    const int first = prefill(h, p.data(), nt, 0.f, 0, 1.f, 0.f, 1, &comp);
    if (first < 0) { fprintf(stderr, "prefill failed\n"); return 1; }
    std::vector<int> out{first};
    while ((int)out.size() < gen) {
        int buf[64];
        const int k = step(h, buf, 64);
        if (k <= 0) break;
        for (int i = 0; i < k && (int)out.size() < gen; ++i) out.push_back(buf[i]);
    }
    for (size_t i = 0; i < out.size(); ++i) printf("%s%d", i ? " " : "", out[i]);
    printf("\n");
    close_(h);
    return 0;
}
