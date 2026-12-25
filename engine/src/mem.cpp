// Project Neo: GPU memory bookkeeping (see mem.h).
#include "mem.h"
#include "scratch.h"
#include "util.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <vector>

namespace neo {
namespace {
std::mutex mu;
std::map<void*, size_t> live;
std::map<void*, std::string> live_what;  // what each allocation was for, so a bad free names it
size_t total = 0;
struct Lent {
    uint8_t* p;
    size_t n, used;
};
std::vector<Lent> lent;
std::map<void*, int> tmp_at;  // temporary -> lent region
std::map<int, int> tmp_cnt;
}  // namespace

size_t gpu_round(size_t n) {
    const size_t G = (size_t)2 << 20;
    return n >= G / 2 ? (n + G - 1) / G * G : (n + 255) / 256 * 256;
}

// NEO_TEST_VRAM=MiB (tests): behave like a card with that much memory. 12190 is a 12 GB P100: the driver shows 12198 MiB there, and of a
// 16 GB card's 16276 a program sees 16269. What is in use counts against it, as on the smaller card
// A list (0,12190) is one number for each card, 0: as it is
static size_t test_vram() {
    static const std::vector<size_t> v = [] {
        std::vector<size_t> r;
        for (const char* p = getenv("NEO_TEST_VRAM"); p && *p; p = strchr(p, ',') ? strchr(p, ',') + 1 : nullptr) r.push_back((size_t)std::max(0, atoi(p)) << 20);
        return r;
    }();
    if (v.empty()) return 0;
    int d = 0;
    if (v.size() > 1) CK(cudaGetDevice(&d));
    return v.size() == 1 ? v[0] : d < (int)v.size() ? v[d] : 0;
}
void gpu_mem_info(size_t* f, size_t* t) {
    CK(cudaMemGetInfo(f, t));
    if (const size_t v = test_vram(); v && v < *t) {
        const size_t used = *t - *f;
        *t = v;
        *f = v > used ? v - used : 0;
    }
}
size_t gpu_allocated() { return total; }
// The seal belongs to the model this thread serves (scratch.h): card 0 serving does not stop card 1 from loading.
void gpu_seal(bool on) {
    if (Scratch* s = current_scratch()) s->sealed = on;
}
bool gpu_sealed() {
    Scratch* s = current_scratch();
    return s && s->sealed;
}

void* gpu_alloc(size_t n, const char* what) {
    std::lock_guard<std::mutex> lk(mu);
    if (gpu_sealed()) {
        fprintf(stderr, "neo: BUG: GPU allocation of %zu bytes (%s) after start-up\n", n, what);
        throw std::runtime_error(fmt("GPU allocation after start-up (%s)", what));
    }
    void* p = nullptr;
    size_t f0 = 0, t0 = 0;
    if (test_vram()) gpu_mem_info(&f0, &t0);
    const cudaError_t e = test_vram() && gpu_round(n) > f0 ? cudaErrorMemoryAllocation : cudaMalloc(&p, n);
    if (e != cudaSuccess) {
        size_t f = 0, t = 0;
        gpu_mem_info(&f, &t);
        throw OutOfVram(fmt("not enough VRAM: %s needs %.0f MiB, %.0f MiB of %.0f MiB is free (%s)", what, n / 1048576.0,
                            f / 1048576.0, t / 1048576.0, cudaGetErrorString(e)));
    }
    live[p] = gpu_round(n);
    live_what[p] = what;
    total += gpu_round(n);
    return p;
}

void gpu_free(void* p) {
    if (!p) return;
    std::lock_guard<std::mutex> lk(mu);
    std::string what = "not allocated by gpu_alloc";
    const auto it = live.find(p);
    if (it != live.end()) {
        what = live_what[p];
        total -= it->second;
        live.erase(it);
        live_what.erase(p);
    }
    const cudaError_t e = cudaFree(p);
    if (e != cudaSuccess)
        fprintf(stderr, "gpu_free: %p (%s) is not known to this card (%s); it was allocated on another one, or freed twice\n", p,
                what.c_str(), cudaGetErrorString(e));
    CK(e);
}

void gpu_lend(void* p, size_t n) { lent.push_back({(uint8_t*)p, n, 0}); }
void gpu_lend_end() {
    if (!tmp_at.empty()) throw std::runtime_error("gpu_lend_end: temporaries still in use");
    lent.clear();
    tmp_cnt.clear();
}
void* gpu_tmp(size_t n) {
    n = (n + 255) / 256 * 256;
    for (size_t i = 0; i < lent.size(); ++i) {
        Lent& l = lent[i];
        if (l.n - l.used < n) continue;
        uint8_t* p = l.p + l.used;
        l.used += n;
        tmp_at[p] = (int)i;
        tmp_cnt[(int)i]++;
        return p;
    }
    return gpu_alloc(n, "load-time scratch");
}
void gpu_tmp_free(void* p) {
    const auto it = tmp_at.find(p);
    if (it == tmp_at.end()) return gpu_free(p);
    const int i = it->second;
    tmp_at.erase(it);
    if (--tmp_cnt[i] == 0) lent[i].used = 0;  // a region is reused once all its temporaries are gone
}
}  // namespace neo
