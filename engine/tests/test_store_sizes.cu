// test_store_sizes: the store sizes computed from the model file alone (solo_store_sizes) must be exactly what the loaded
// model uses (page_bytes, state_bytes). The pool makes the one shared store from the former before any card loads, so a
// disagreement would show up as a wrong page or a snapshot that does not fit.
//
//   test_store_sizes MODEL.gguf [--lib PATH]
#include "../src/util.h"

#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <string>

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: test_store_sizes MODEL.gguf [--lib PATH]\n"); return 2; }
    const char* model = argv[1];
    std::string lib = "./libsolo_api.so";
    for (int i = 2; i < argc; ++i)
        if (std::string(argv[i]) == "--lib" && i + 1 < argc) lib = argv[++i];
    setenv("SOLO_KV_STREAM", "1", 0);
    void* L = dlopen(lib.c_str(), RTLD_NOW);
    if (!L) { fprintf(stderr, "cannot load %s: %s\n", lib.c_str(), dlerror()); return 2; }
    auto sizes = (int(*)(const char*, int, long*))dlsym(L, "solo_store_sizes");
    auto open_dev = (void*(*)(const char*, int, int, int, int, int, void*))dlsym(L, "solo_open_dev");
    auto store_new = (void*(*)(long, long))dlsym(L, "solo_store_new");
    auto store_free = (void(*)(void*))dlsym(L, "solo_store_free");
    auto close_ = (void(*)(void*))dlsym(L, "solo_close");
    auto err = (const char*(*)())dlsym(L, "solo_open_error");
    if (!sizes || !open_dev || !store_new) { fprintf(stderr, "this library has no store API\n"); return 2; }

    long s[3] = {0, 0, 0};
    if (sizes(model, 1, s) != 0) { fprintf(stderr, "solo_store_sizes: %s\n", err()); return 1; }
    printf("from the file: page %ld bytes, snapshot %ld bytes, %ld attention layers\n", s[0], s[1], s[2]);

    // a store of exactly those sizes must be accepted, and one page short must be refused. (One byte less would not do:
    // the store rounds its slab sizes up to 4 KB, so the check has to be a whole page.)
    void* store = store_new(s[0], s[1]);
    void* h = open_dev(model, 65536, 0, 1, 1, 0, store);
    if (!h) { fprintf(stderr, "FAIL  the model refused a store of exactly the computed sizes: %s\n", err()); return 1; }
    printf("ok    a store of exactly those sizes is accepted\n");
    close_(h);
    store_free(store);

    void* small = store_new(s[0] - 4096, s[1]);
    void* h2 = open_dev(model, 65536, 0, 1, 1, 0, small);
    if (h2) {
        printf("FAIL  a store 4 KB too small was accepted\n");
        close_(h2);
        store_free(small);
        return 1;
    }
    printf("ok    a store 4 KB too small is refused: %s\n", err());
    store_free(small);
    printf("PASS\n");
    return 0;
}
