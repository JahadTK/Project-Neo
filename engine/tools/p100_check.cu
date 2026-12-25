// p100_check: what a Tesla P100 and its computer can do for Project Neo, in about a minute, without a model file: the memory a program gets,
// the speed of that memory, the speed and latency of the computer's memory, PCIe both ways (whole buffers, pieces of an expert's size, and
// while the processor also reads memory), and the expert kernels on made-up weights. For the 12 GB card above all, which streams
// experts from the computer's memory: it has three of the 16 GB card's four memory stacks. It writes nothing and sends nothing; the output
// names the card's model, its memory and the driver, nothing else of the computer.
//   p100_check [CARD]        memory only: p100_check memory
#include "../src/gemm.h"
#include "../src/matvec.h"
#include "../src/ops.h"
#include "../src/qtypes.h"
#include "../src/scratch.h"
#include "../src/util.h"

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <thread>
#include <cstdio>
#include <functional>
#include <cstring>
#include <random>
#include <vector>

using namespace neo;

namespace {
__global__ void k_read(const uint4* __restrict__ p, size_t n, uint32_t* out) {
    uint32_t s = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const uint4 v = p[i];
        s ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (s == 0x12345678) *out = s;  // keeps the reads
}
double timed(cudaStream_t st, int n, const std::function<void()>& f) {  // seconds of one call, the best of three rounds of n
    double best = 1e30;
    f();
    for (int r = 0; r < 3; ++r) {
        CK(cudaStreamSynchronize(st));
        const double t = now_s();
        for (int i = 0; i < n; ++i) f();
        CK(cudaStreamSynchronize(st));
        best = std::min(best, (now_s() - t) / n);
    }
    return best;
}
// the computer's memory: threads that read their own buffers, a cache line at a time
struct Readers {
    std::vector<std::thread> t;
    std::vector<uint8_t*> b;
    std::atomic<bool> go{false}, stop{false};
    std::atomic<long> lines{0};
    std::atomic<uint64_t> sink{0};
    static constexpr size_t N = (size_t)128 << 20;
    explicit Readers(int n) {
        for (int i = 0; i < n; ++i) {
            b.push_back((uint8_t*)mmap(nullptr, N, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
            if (b.back() == MAP_FAILED) throw std::runtime_error("no memory for the memory test");
            madvise(b.back(), N, MADV_HUGEPAGE);
            memset(b.back(), 1, N);
        }
        for (int i = 0; i < n; ++i)
            t.emplace_back([this, i] {
                while (!go) std::this_thread::yield();
                const uint8_t* p = b[i];
                uint64_t s = 0;
                for (size_t o = 0; !stop; o = (o + (1 << 20)) % N) {
                    for (size_t k = 0; k < (1 << 20); k += 256) {
                        const uint8_t* q = p + o + k;
                        __builtin_prefetch(q + 1536), __builtin_prefetch(q + 1600), __builtin_prefetch(q + 1664), __builtin_prefetch(q + 1728);
                        s += *(const uint64_t*)q + *(const uint64_t*)(q + 64) + *(const uint64_t*)(q + 128) + *(const uint64_t*)(q + 192);
                    }
                    lines += (1 << 20) / 64;
                }
                sink += s;
            });
    }
    double rate(double s) {  // GB/s over the next s seconds
        go = true;
        const long a = lines;
        const double t0 = now_s();
        usleep((useconds_t)(s * 1e6));
        return (lines - a) * 64 / (now_s() - t0) / 1e9;
    }
    ~Readers() {
        go = stop = true;
        for (auto& x : t) x.join();
        for (auto* p : b) munmap(p, N);
    }
};
double latency_ns() {
    const size_t N = (size_t)256 << 20, L = N / 64;
    uint8_t* p = (uint8_t*)mmap(nullptr, N, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return 0;
    madvise(p, N, MADV_HUGEPAGE);
    std::vector<uint32_t> o(L);
    for (size_t i = 0; i < L; ++i) o[i] = (uint32_t)i;
    std::shuffle(o.begin(), o.end(), std::mt19937(1));
    for (size_t i = 0; i < L; ++i) *(void**)(p + (size_t)o[i] * 64) = p + (size_t)o[(i + 1) % L] * 64;
    void** q = (void**)p;
    for (int i = 0; i < 200000; ++i) q = (void**)*q;
    const double t = now_s();
    for (int i = 0; i < 2000000; ++i) q = (void**)*q;
    const double d = now_s() - t;
    if (!q) puts("");
    munmap(p, N);
    return d / 2e6 * 1e9;
}
double g_host_gbs = 0;
void host_memory() {
    const int n = std::max(1, (int)std::thread::hardware_concurrency());
    printf("computer: %d processor threads, AVX2 %s, memory read at", n, __builtin_cpu_supports("avx2") ? "yes" : "no");
    for (int k : {1, 4, n}) {
        if (k > n || (k == 4 && n <= 4)) continue;
        Readers r(k);
        r.rate(.1);
        const double g = r.rate(.8);
        g_host_gbs = std::max(g_host_gbs, g);
        printf("%s %.1f GB/s by %d", k > 1 ? "," : "", g, k);
    }
    printf(", latency %.0f ns\n", latency_ns());
}
std::string link_of(const cudaDeviceProp& p) {  // what the system says about the card's PCIe link: now, and at most
    char d[64];
    snprintf(d, sizeof d, "/sys/bus/pci/devices/%04x:%02x:%02x.0/", p.pciDomainID, p.pciBusID, p.pciDeviceID);
    auto get = [&](const char* f) {
        char b[64] = "?";
        if (FILE* h = fopen((std::string(d) + f).c_str(), "r")) {
            if (fgets(b, sizeof b, h)) b[strcspn(b, "\n")] = 0;
            fclose(h);
        }
        return std::string(b);
    };
    return get("current_link_speed") + " x" + get("current_link_width") + " (at most " + get("max_link_speed") + " x" + get("max_link_width") + ")";
}
template <class T> T* dev(size_t n) {
    T* p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T)));
    return p;
}
// made-up expert weights: random indices and signs, one sane scale
DW weights(uint32_t type, int64_t K, int64_t M, cudaStream_t st) {
    const QInfo q = qinfo(type);
    const size_t rb = row_bytes(type, K), n = rb * M * 256;
    std::vector<uint8_t> h(n);
    std::mt19937_64 r(type);
    for (size_t i = 0; i + 8 <= n; i += 8) {
        const uint64_t v = r();
        memcpy(&h[i], &v, 8);
    }
    for (size_t i = 0; i < n; i += q.bytes) h[i] = 0, h[i + 1] = 0x20;  // fp16 0.0078
    DW w;
    uint8_t* d = dev<uint8_t>(n + 256);
    CK(cudaMemcpy(d, h.data(), n, cudaMemcpyHostToDevice));
    w.type = type, w.K = K, w.M = M, w.E = 256, w.d = d, w.row_bytes = rb;
    w.type = type == T_IQ3_S ? i3l_repack(d, K, M * 256, st) : d2l_repack(type, d, K, M * 256, st);
    return w;
}
}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    try {
        if (argc > 1 && !strcmp(argv[1], "memory")) return host_memory(), 0;
        CK(cudaSetDevice(argc > 1 ? atoi(argv[1]) : 0));
        cudaDeviceProp p;
        CK(cudaGetDeviceProperties(&p, argc > 1 ? atoi(argv[1]) : 0));
        int drv = 0;
        CK(cudaDriverGetVersion(&drv));
        size_t f = 0, t = 0;
        CK(cudaMemGetInfo(&f, &t));
        const double MB = 1048576.0;
        printf("p100_check 2: %s, compute %d.%d, %d SMs at %d MHz, memory bus %d bits at %d MHz, ECC %s, driver for CUDA %d.%d\n", p.name, p.major, p.minor,
               p.multiProcessorCount, p.clockRate / 1000, p.memoryBusWidth, p.memoryClockRate / 1000, p.ECCEnabled ? "on" : "off", drv / 1000, drv % 1000 / 10);
        printf("memory: %.0f MiB for programs, %.0f MiB free with this one started", t / MB, f / MB);
        {
            std::vector<void*> a;
            size_t got = 0;
            for (size_t s : {(size_t)256 << 20, (size_t)16 << 20, (size_t)2 << 20})
                for (void* q; cudaMalloc(&q, s) == cudaSuccess; got += s) a.push_back(q);
            for (void* q : a) cudaFree(q);
            cudaGetLastError();  // the allocation that failed on purpose
            printf(", %.0f MiB of it can be allocated\n", got / MB);
        }
        cudaStream_t st;
        CK(cudaStreamCreate(&st));
        host_memory();
        {
            const size_t n = (size_t)2 << 30;
            uint8_t *a = dev<uint8_t>(n), *b = dev<uint8_t>(n);
            uint32_t* o = dev<uint32_t>(1);
            CK(cudaMemset(a, 1, n));
            const double r = timed(st, 4, [&] { k_read<<<p.multiProcessorCount * 16, 256, 0, st>>>((const uint4*)a, n / 16, o); });
            const double c = timed(st, 4, [&] { cudaMemcpyAsync(b, a, n, cudaMemcpyDeviceToDevice, st); });
            printf("card memory: %.0f GB/s read, %.0f GB/s copied (read + written)\n", n / r / 1e9, 2 * n / c / 1e9);
            CK(cudaFree(b));
            const size_t m = (size_t)256 << 20;
            uint8_t* h;
            CK(cudaMallocHost(&h, m));
            memset(h, 1, m);
            const double in = timed(st, 4, [&] { cudaMemcpyAsync(a, h, m, cudaMemcpyHostToDevice, st); });
            const double out = timed(st, 4, [&] { cudaMemcpyAsync(h, a, m, cudaMemcpyDeviceToHost, st); });
            const std::string link = link_of(p);  // right after a transfer: an idle link runs slower
            printf("PCIe %s: %.2f GB/s to the card, %.2f GB/s back", link.c_str(), m / in / 1e9, m / out / 1e9);
            for (size_t s : {(size_t)840 << 10, (size_t)270 << 10}) {  // an expert's three matrices, and one of them (IQ2_XXS)
                const int k = (int)(m / s);
                const double x = timed(st, 1, [&] {
                    for (int i = 0; i < k; ++i) cudaMemcpyAsync(a + (size_t)((i * 7919LL) % k) * s, h + (size_t)i * s, s, cudaMemcpyHostToDevice, st);
                });
                printf(", pieces of %zu KB %.2f GB/s", s >> 10, (double)k * s / x / 1e9);
            }
            const double one = timed(st, 200, [&] { cudaMemcpyAsync(a, h, (size_t)840 << 10, cudaMemcpyHostToDevice, st); cudaStreamSynchronize(st); });
            printf(", one alone %.0f us\n", one * 1e6);
            // read in place by the card, as Neo reads older conversation text
            const double z = timed(st, 4, [&] { k_read<<<p.multiProcessorCount * 16, 256, 0, st>>>((const uint4*)h, m / 16, o); });
            printf("system memory read by the card in place: %.2f GB/s\n", m / z / 1e9);
            {
                Readers r(std::max(1, (int)std::thread::hardware_concurrency() / 2));
                r.rate(.1);
                const long l0 = r.lines;
                const double t0 = now_s();
                const double in2 = timed(st, 4, [&] { cudaMemcpyAsync(a, h, m, cudaMemcpyHostToDevice, st); });
                const double z2 = timed(st, 4, [&] { k_read<<<p.multiProcessorCount * 16, 256, 0, st>>>((const uint4*)h, m / 16, o); });
                const double g = (r.lines - l0) * 64 / (now_s() - t0) / 1e9;
                printf("while half of the processor's threads read memory (%.1f GB/s): %.2f GB/s to the card, %.2f GB/s in place\n", g, m / in2 / 1e9, m / z2 / 1e9);
            }
            CK(cudaFree(a));
            cudaFreeHost(h);
        }
        CK(cudaMemGetInfo(&f, &t));
        if (getenv("CHECK_DEBUG")) printf("(free before the kernels: %.0f MiB)\n", f / MB);
        Scratch sc;
        set_current_scratch(&sc);
        gemm_init(2048);
        matvec_init();
        std::mt19937 rng(1);
        std::normal_distribution<float> nd(0.f, .5f);
        const int NU = 8, NE = 256, TP = 2048;
        std::vector<float> x((size_t)TP * 2048);
        for (auto& v : x) v = nd(rng);
        float *X = dev<float>(x.size()), *H = dev<float>((size_t)TP * NU * 512), *U = dev<float>((size_t)TP * NU * 512), *Y = dev<float>((size_t)TP * NU * 2048), *W = dev<float>(TP * NU);
        CK(cudaMemcpy(X, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        std::vector<float> ew(TP * NU, .125f);
        CK(cudaMemcpy(W, ew.data(), ew.size() * 4, cudaMemcpyHostToDevice));
        std::vector<int> ids;
        for (int i = 0; i < TP; ++i) {
            int s[NU], n = 0;
            while (n < NU) {
                const int e = (int)(rng() % NE);
                if (std::find(s, s + n, e) == s + n) s[n++] = e;
            }
            ids.insert(ids.end(), s, s + NU);
        }
        int *I = dev<int>(ids.size()), *pairs = dev<int>(ids.size()), *toks = dev<int>(ids.size()), *nt = dev<int>(2);
        CK(cudaMemcpy(I, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
        GTile* tiles = dev<GTile>(moe_max_tiles(TP, NU, NE, 16) + NE);
        for (uint32_t type : {(uint32_t)T_IQ2_XXS, (uint32_t)T_IQ2_S, (uint32_t)T_IQ3_S}) {
            const DW g = weights(type, 2048, 512, st), u = weights(type, 2048, 512, st), d = weights(type, 512, 2048, st);
            CK(cudaStreamSynchronize(st));
            printf("experts in %-7s", qinfo(type).name);
            for (int T : {1, 4}) {
                const double s = timed(st, 200, [&] {
                    moe_gate_up(g, u, X, I, H, T, NU, st);
                    moe_down(d, H, I, W, Y, T, NU, st);
                });
                printf(" | %d token%s: %.1f us a layer", T, T > 1 ? "s" : "", s * 1e6);
            }
            const int bt = 64, mt = moe_max_tiles(TP, NU, NE, bt);
            moe_build_tiles(I, TP, NU, NE, bt, pairs, toks, tiles, nt, st);
            const double s = timed(st, 5, [&] {
                gemm_tiles(g, X, 2048, toks, H, 512, pairs, tiles, nt, mt, 0, st, bt, 1, nullptr, 0, TP);
                gemm_tiles(u, X, 2048, toks, U, 512, pairs, tiles, nt, mt, 0, st, bt, 1, nullptr, 0, TP);
                gemm_tiles(d, H, 512, pairs, Y, 2048, pairs, tiles, nt, mt, 0, st, bt, 1, nullptr, 0, TP * NU);
            });
            printf(" | prompt of %d: %.2f ms a layer\n", TP, s * 1e3);
            for (const DW* w : {&g, &u, &d}) CK(cudaFree((void*)w->d));
        }
        printf("done\n");
        return 0;
    } catch (const std::exception& e) {
        printf("\nstopped: %s\n", e.what());
        return 1;
    }
}
