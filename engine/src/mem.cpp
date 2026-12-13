// Project Neo: GPU memory bookkeeping (see mem.h).
#include "mem.h"
#include "scratch.h"
#include "util.h"

#include <map>
#include <mutex>
#include <vector>

namespace solo {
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

void gpu_mem_info(size_t* f, size_t* t) { CK(cudaMemGetInfo(f, t)); }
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
        fprintf(stderr, "solo: BUG: GPU allocation of %zu bytes (%s) after start-up\n", n, what);
        throw std::runtime_error(fmt("GPU allocation after start-up (%s)", what));
    }
    void* p = nullptr;
    const cudaError_t e = cudaMalloc(&p, n);
    if (e != cudaSuccess) {
        size_t f = 0, t = 0;
        cudaMemGetInfo(&f, &t);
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
}  // namespace solo
