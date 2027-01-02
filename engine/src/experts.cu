// Project Neo: expert streaming (see experts.h).
#include "experts.h"
#include "bscan.cuh"
#include "util.h"

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

namespace neo {
namespace {

// One block of 256 threads. Which experts of ids are missing, which slots they take (those used longest ago, never one this call
// needs), and the tables with that done.
__global__ void __launch_bounds__(256) k_ex_plan(const int* __restrict__ ids, int n, int slots, long long stamp, int* __restrict__ slot_of,
                                                 int* __restrict__ exp_of, long long* __restrict__ used, int* __restrict__ fetch, int* __restrict__ res,
                                                 int* __restrict__ out, long long bytes, long long* __restrict__ cnt) {
    __shared__ int need[256], pick[256], cs[8];
    __shared__ long long age[256];
    const int e = threadIdx.x, lane = e & 31, w = e >> 5;
    need[e] = 0;
    __syncthreads();
    for (int i = e; i < n; i += 256) need[ids[i]] = 1;
    __syncthreads();
    const int s0 = slot_of[e];
    const bool want = need[e];
    if (want && s0 >= 0) used[s0] = stamp;
    __syncthreads();
    age[e] = e < slots ? used[e] : stamp;
    __syncthreads();
    // miss number of this thread's expert
    const bool miss = want && s0 < 0;
    int m;
    {
        const unsigned bits = __ballot_sync(0xffffffffu, miss);
        if (lane == 0) cs[w] = __popc(bits);
        __syncthreads();
        m = __popc(bits & ((1u << lane) - 1));
        for (int i = 0; i < w; ++i) m += cs[i];
    }
    int nm = 0;
    for (int i = 0; i < 8; ++i) nm += cs[i];
    __syncthreads();
    int nf = 0;
    if (nm > 0) {
        // slots by age: rank r = how many free ones are older
        const long long a = age[e];
        const bool fr = e < slots && a != stamp;
        const unsigned fb = __ballot_sync(0xffffffffu, fr);
        if (lane == 0) cs[w] = __popc(fb);
        __syncthreads();
        int nfree = 0;
        for (int i = 0; i < 8; ++i) nfree += cs[i];
        if (fr) {
            int r = 0;
            for (int i = 0; i < slots; ++i) r += age[i] != stamp && (age[i] < a || (age[i] == a && i < e));
            pick[r] = e;
        }
        nf = min(nm, nfree);
        __syncthreads();
        if (miss && m < nf) {
            const int s = pick[m], old = exp_of[s];
            if (old >= 0) slot_of[old] = -1;
            exp_of[s] = e;
            slot_of[e] = s;
            used[s] = stamp;
            fetch[2 * m] = e;
            fetch[2 * m + 1] = s;
        }
        __syncthreads();
    }
    if (e == 0) {
        res[0] = nf;
        res[1] = nm - nf;
        cnt[1] += nf;
        cnt[2] += nf * bytes;
        cnt[3] += nf > 0;
        cnt[4] += 1;
    }
    if (want) atomicAdd((unsigned long long*)&cnt[0], 1ull);
    if (out)
        for (int i = e; i < n; i += 256) out[i] = slot_of[ids[i]];
}

// copies the listed experts' three matrices from system memory into their slots
template <bool HOLD>  // HOLD (tests): the kernel lasts at least hold clocks for each expert and wait more
__global__ void k_ex_fetch(unsigned hold, unsigned wait, const int* __restrict__ fetch, const int* __restrict__ res, const uint8_t* h0, const uint8_t* h1, const uint8_t* h2,
                           uint8_t* d0, uint8_t* d1, uint8_t* d2, size_t b0, size_t b1, size_t b2) {
    const int nf = res[0];
    if (!nf) return;
    const unsigned t0 = HOLD ? (unsigned)clock() : 0;
    const long w0 = b0 / 16, w1 = b1 / 16, w = w0 + w1 + b2 / 16, tot = w * nf;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < tot; i += (long)gridDim.x * blockDim.x) {
        const int j = (int)(i / w);
        const long o = i % w;
        const int e = fetch[2 * j], s = fetch[2 * j + 1];
        if (o < w0) ((uint4*)(d0 + s * b0))[o] = ((const uint4*)(h0 + e * b0))[o];
        else if (o < w0 + w1) ((uint4*)(d1 + s * b1))[o - w0] = ((const uint4*)(h1 + e * b1))[o - w0];
        else ((uint4*)(d2 + s * b2))[o - w0 - w1] = ((const uint4*)(h2 + e * b2))[o - w0 - w1];
    }
    if (HOLD)
        while ((unsigned)clock() - t0 < hold * nf + wait) {}
}

// One block of 256 threads: the experts of a prompt chunk. C: the missing ones, A: needed ones that give up their slots, B: the others
__global__ void __launch_bounds__(256) k_ex_plan_p(const int* __restrict__ ids, int n, int slots, long long stamp, int* __restrict__ slot_of,
                                                   int* __restrict__ exp_of, long long* __restrict__ used, int* __restrict__ fetch, int* __restrict__ res,
                                                   int* __restrict__ cls, long long bytes, long long* __restrict__ cnt) {
    __shared__ int tok[256], pick[256], cs[8], cq[8];
    __shared__ long long key[256];
    constexpr long long NEED = 1ll << 62;
    const int e = threadIdx.x, lane = e & 31, w = e >> 5;
    tok[e] = 0;
    __syncthreads();
    for (int i = e; i < n; i += 256) atomicAdd(&tok[ids[i]], 1);
    __syncthreads();
    const int s0 = slot_of[e];
    const bool want = tok[e] > 0, miss = want && s0 < 0;
    cls[e] = want ? (miss ? 3 : 2) : 0;
    cls[EX_N + e] = s0;
    // the order in which slots are given up: not needed ones by age, then needed ones by their tokens
    const int x = e < slots ? exp_of[e] : -1;
    key[e] = e >= slots ? 0x7fffffffffffffffll : tok[x] > 0 ? NEED + tok[x] : used[e];
    const unsigned bits = __ballot_sync(0xffffffffu, miss), wb = __ballot_sync(0xffffffffu, want);
    if (lane == 0) cs[w] = __popc(bits), cq[w] = __popc(wb);
    __syncthreads();
    int m = __popc(bits & ((1u << lane) - 1)), nm = 0, nw = 0;
    for (int i = 0; i < w; ++i) m += cs[i];
    for (int i = 0; i < 8; ++i) nm += cs[i], nw += cq[i];
    bool gives = false;
    if (nm > 0 && e < slots) {
        const long long k = key[e];
        int r = 0;
        for (int i = 0; i < slots; ++i) r += key[i] < k || (key[i] == k && i < e);
        if (r < nm) pick[r] = e, gives = k >= NEED;
    }
    const unsigned gb = __ballot_sync(0xffffffffu, gives);
    __syncthreads();
    if (lane == 0) cs[w] = __popc(gb);
    if (gives) cls[x] = 1;
    __syncthreads();
    int na = 0;
    for (int i = 0; i < 8; ++i) na += cs[i];
    if (e < slots && tok[x] > 0) used[e] = stamp + min(tok[x], 4095);
    __syncthreads();
    if (miss) {
        const int s = pick[m], old = exp_of[s];
        slot_of[old] = -1;
        exp_of[s] = e;
        used[s] = stamp + min(tok[e], 4095);
        fetch[2 * m] = e;
        fetch[2 * m + 1] = s;
        cls[EX_N + e] = s;
    }
    __syncthreads();
    if (miss) slot_of[e] = cls[EX_N + e];
    if (e == 0) {
        res[0] = nm;
        res[1] = na;
        cnt[0] += nw;
        cnt[1] += nm;
        cnt[2] += nm * bytes;
        cnt[3] += nm > 0;
        cnt[4] += 1;
    }
}
__global__ void __launch_bounds__(1024) k_ex_split(const GTile* __restrict__ t, const int* __restrict__ n, int moff, const int* __restrict__ cls,
                                                   GTile* __restrict__ a, GTile* __restrict__ b, GTile* __restrict__ c, int* __restrict__ na,
                                                   int* __restrict__ nb, int* __restrict__ nc) {
    for (int k = 0; k < 2; ++k) {
        const int o = k * moff, m = n[k];
        int sa = 0, sb = 0, sc = 0;
        for (int i0 = 0; i0 < m; i0 += 1024) {
            const int i = i0 + threadIdx.x;
            GTile g{0, 0, 0};
            int q = 0;
            if (i < m) {
                g = t[o + i];
                q = cls[g.e];
                g.e = cls[EX_N + g.e];
            }
            int ta, tb, tc;
            const int pa = bscan(q == 1, &ta), pb = bscan(q == 2, &tb), pc = bscan(q == 3, &tc);
            if (q == 1) a[o + sa + pa] = g;
            if (q == 2) b[o + sb + pb] = g;
            if (q == 3) c[o + sc + pc] = g;
            sa += ta, sb += tb, sc += tc;
        }
        if (threadIdx.x == 0) na[k] = sa, nb[k] = sb, nc[k] = sc;
    }
}
__global__ void k_ex_reset(int* slot_of, int* exp_of, long long* used, int n, int slots) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int s = i % EX_N;
        slot_of[i] = exp_of[i] = s < slots ? s : -1;
        used[i] = -1;
    }
}

std::mutex g_mu;
std::map<std::string, std::weak_ptr<HostExperts>> g_host;
}  // namespace

HostExperts::~HostExperts() {
    if (p) cudaFreeHost(p);
}

bool host_experts_there(const std::string& file) {
    std::lock_guard<std::mutex> l(g_mu);
    return !g_host[file].expired();
}

std::shared_ptr<HostExperts> host_experts(const std::string& file, size_t bytes) {
    std::lock_guard<std::mutex> l(g_mu);
    if (auto h = g_host[file].lock()) return h;
    auto h = std::make_shared<HostExperts>();
    void* p = nullptr;
    if (cudaHostAlloc(&p, bytes, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess)
        throw std::runtime_error(fmt("this card holds only a part of the experts, and the others need %.1f GB of system memory that stays reserved; "
                                     "that much could not be reserved", bytes / 1e9));
    h->p = (uint8_t*)p;
    h->bytes = bytes;
    g_host[file] = h;
    return h;
}

Experts::~Experts() {
    for (auto e : {ready[0], ready[1], done[0], done[1]})
        if (e) cudaEventDestroy(e);
    if (cs) cudaStreamDestroy(cs);
}
void ex_open(Experts& X) {
    CK(cudaStreamCreateWithFlags(&X.cs, cudaStreamNonBlocking));
    for (cudaEvent_t* e : {&X.ready[0], &X.ready[1], &X.done[0], &X.done[1]}) CK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
    if (const char* v = getenv("NEO_EXPERT_GBS")) X.hold_gbs = atof(v);
    if (const char* v = getenv("NEO_EXPERT_US")) X.hold_us = atof(v);
}

void ex_load(Experts& X, int layer, const int* ids, int n, int* out, cudaStream_t st) {
    const ExLayer& L = X.L[layer];
    const size_t o = (size_t)layer * EX_N, eb = L.eb[0] + L.eb[1] + L.eb[2];
#ifdef NEO_TIMING
    static const char* const dump = getenv("NEO_DUMP_EXPERTS");  // tests: which experts every step wants: layer, number, ids
    if (dump) {
        static FILE* f = fopen(dump, "wb");
        std::vector<int> v(n + 2);
        v[0] = layer, v[1] = n;
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(v.data() + 2, ids, (size_t)n * 4, cudaMemcpyDeviceToHost));
        fwrite(v.data(), 4, v.size(), f), fflush(f);
    }
#endif
    k_ex_plan<<<1, 256, 0, st>>>(ids, n, X.slots, X.stamp += 4096, X.slot_of + o, X.exp_of + o, X.used + o, X.fetch, X.res, out, (long long)eb, X.cnt);
#define EX_F(H, h, w) k_ex_fetch<H><<<112, 256, 0, st>>>(h, w, X.fetch, X.res, L.host[0], L.host[1], L.host[2], L.dev[0], L.dev[1], L.dev[2], L.eb[0], L.eb[1], L.eb[2])
    if (X.hold_gbs > 0) EX_F(true, (unsigned)(eb / X.hold_gbs * 1.328), (unsigned)(X.hold_us * 1328));  // 1,328 clocks a microsecond
    else EX_F(false, 0, 0);
#undef EX_F
    CK(cudaGetLastError());
}

ExPlan ex_plan_prompt(Experts& X, int layer, const int* ids, int n, const GTile* tiles, const int* nt, int moff, cudaStream_t st) {
    const ExLayer& L = X.L[layer];
    const size_t o = (size_t)layer * EX_N;
    k_ex_plan_p<<<1, 256, 0, st>>>(ids, n, X.slots, X.stamp += 4096, X.slot_of + o, X.exp_of + o, X.used + o, X.fetch, X.res, X.cls,
                                   (long long)(L.eb[0] + L.eb[1] + L.eb[2]), X.cnt + 8);
    k_ex_split<<<1, 1024, 0, st>>>(tiles, nt, moff, X.cls, X.tiles[0], X.tiles[1], X.tiles[2], X.nt[0], X.nt[1], X.nt[2]);
    CK(cudaMemcpyAsync(X.h_plan, X.plan, (4 + 2 * EX_N) * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    ExPlan p;
    p.c = X.h_plan[0], p.a = X.h_plan[1];
    return p;
}
void ex_copy(Experts& X, int layer, const ExPlan& p, int m0, int m1, cudaStream_t st) {
    if (!p.c) return;
    const ExLayer& L = X.L[layer];
    const int k = m0 > 0, *f = X.h_plan + 4;
    CK(cudaEventRecord(X.ready[k], st));
    CK(cudaStreamWaitEvent(X.cs, X.ready[k], 0));
    const double t0 = now_s();
    size_t b = 0;
    for (int m = m0; m < m1; ++m)
        for (int i = 0; i < p.c; ++i) {  // runs of neighbours in one piece
            int n = 1;
            while (i + n < p.c && f[2 * (i + n)] == f[2 * i] + n && f[2 * (i + n) + 1] == f[2 * i + 1] + n) ++n;
            CK(cudaMemcpyAsync(L.dev[m] + f[2 * i + 1] * L.eb[m], L.host[m] + f[2 * i] * L.eb[m], n * L.eb[m], cudaMemcpyHostToDevice, X.cs));
            b += n * L.eb[m];
            i += n - 1;
        }
    if (X.hold_gbs > 0) {  // test: the copy is not there before it would be over a link that slow
        struct W {
            double t0, s;
        };
        CK(cudaLaunchHostFunc(X.cs, [](void* v) {
            W* q = (W*)v;
            while (now_s() - q->t0 < q->s) {}
            delete q;
        }, new W{t0, b / (X.hold_gbs * 1e9) + X.hold_us * 1e-6}));
    }
    CK(cudaEventRecord(X.done[k], X.cs));
}
void ex_wait(Experts& X, int copy, cudaStream_t st) { CK(cudaStreamWaitEvent(st, X.done[copy], 0)); }

void ex_reset(Experts& X, cudaStream_t st) {
    X.stamp = 0;
    k_ex_reset<<<X.layers, 256, 0, st>>>(X.slot_of, X.exp_of, X.used, X.layers * EX_N, X.slots);
    CK(cudaMemsetAsync(X.cnt, 0, 16 * 8, st));
}

}  // namespace neo
