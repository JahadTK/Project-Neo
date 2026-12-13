// test_shared_store: can two cards in ONE process read the same pinned page of the conversation store?
//
// The multi-card server keeps one SlabStore for the whole process (pages.h): a parked conversation is a list of slab
// numbers, so any worker can resume it. That only works if a page registered once with cudaHostRegister is readable by
// every card at the same address. The 0.4.0 notes proved it for two PROCESSES (bench_shm.cu); this proves it for two
// cards in one process, which is what the server does.
//
//   test_shared_store [SECONDS] [PAGES]
//
// Exits 0 when both cards read the right contents at the same address, 1 otherwise (the plan's fallback then applies:
// register per device and copy on handover).
#include "../src/pages.h"
#include "../src/util.h"

#include <cstring>
#include <vector>

using namespace solo;

namespace {

// Copy one 4-byte word per thread out of the page and add it up, so that the result depends on every word read.
__global__ void k_sum(const uint8_t* __restrict__ p, size_t n, unsigned* out) {
    unsigned s = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n / 4; i += (size_t)gridDim.x * blockDim.x) s += ((const unsigned*)p)[i];
    atomicAdd(out, s);
}

// The same, but every thread reads a different offset first: a page that is only partly mapped would show up here.
__global__ void k_stride(const uint8_t* __restrict__ p, size_t n, unsigned* out) {
    unsigned s = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n / 4; i += (size_t)gridDim.x * blockDim.x) s += ((const unsigned*)p)[(i * 2654435761u) % (n / 4)];
    atomicAdd(out, s);
}

unsigned host_sum(const uint8_t* p, size_t n) {
    unsigned s = 0;
    for (size_t i = 0; i < n / 4; ++i) s += ((const unsigned*)p)[i];
    return s;
}

unsigned host_stride(const uint8_t* p, size_t n) {
    unsigned s = 0;
    for (size_t i = 0; i < n / 4; ++i) s += ((const unsigned*)p)[(i * 2654435761u) % (n / 4)];
    return s;
}

}  // namespace

int main(int argc, char** argv) {
    const double secs = argc > 1 ? atof(argv[1]) : 2.0;
    const int npages = argc > 2 ? atoi(argv[2]) : 8;
    int ndev = 0;
    CK(cudaGetDeviceCount(&ndev));
    if (ndev < 2) {
        fprintf(stderr, "test_shared_store: needs two cards, this computer shows %d\n", ndev);
        return 2;
    }
    const int devs[2] = {0, 1};
    // the real page size (54.8 MB for this model), rounded up to the 4 KB the store uses
    const size_t PG = (size_t)55 << 20;
    SlabStore* st = make_local_store(PG, (size_t)67 << 20, (size_t)-1);
    const size_t n = st->slab_bytes(SlabStore::PAGE);
    printf("page %.1f MiB, %d pages, cards 0 and 1\n", n / 1048576.0, npages);

    // Fill the pages through the store, as the engine would.
    std::vector<int> ids;
    for (int i = 0; i < npages; ++i) {
        const int id = st->get(SlabStore::PAGE, true);
        if (id < 0) { fprintf(stderr, "test_shared_store: the store gave no page %d\n", i); return 2; }
        ids.push_back(id);
        uint8_t* p = st->ptr(id);
        for (size_t k = 0; k < n / 4; ++k) ((unsigned*)p)[k] = (unsigned)((i + 1) * 2654435761u + k);
    }
    printf("registered %d pages in %.1f ms (%.1f ms each)\n", npages, st->pin_seconds() * 1e3, st->pin_seconds() / npages * 1e3);

    int bad = 0;
    for (int d : devs) {
        CK(cudaSetDevice(d));
        cudaDeviceProp dp;
        CK(cudaGetDeviceProperties(&dp, d));
        printf("card %d: %s\n", d, dp.name);
        for (int id : ids) {
            uint8_t* h = st->ptr(id);
            void* dp2 = nullptr;
            const cudaError_t e = cudaHostGetDevicePointer(&dp2, h, 0);
            if (e != cudaSuccess || dp2 != h) {
                printf("  page %d: the card sees it at %p, not %p (%s)\n", id, dp2, h, cudaGetErrorString(e));
                ++bad;
            }
        }
        // read every page on this card, and compare with what the host sees
        unsigned* sum = nullptr;
        CK(cudaMalloc(&sum, 4));
        for (int id : ids) {
            CK(cudaMemset(sum, 0, 4));
            k_sum<<<224, 256>>>(st->ptr(id), n, sum);
            CK(cudaDeviceSynchronize());
            unsigned got = 0;
            CK(cudaMemcpy(&got, sum, 4, cudaMemcpyDeviceToHost));
            const unsigned want = host_sum(st->ptr(id), n);
            CK(cudaMemset(sum, 0, 4));
            k_stride<<<224, 256>>>(st->ptr(id), n, sum);
            CK(cudaDeviceSynchronize());
            unsigned got2 = 0;
            CK(cudaMemcpy(&got2, sum, 4, cudaMemcpyDeviceToHost));
            const unsigned want2 = host_stride(st->ptr(id), n);
            if (got != want || got2 != want2) {
                printf("  page %d: contents differ (linear %u/%u, strided %u/%u)\n", id, got, want, got2, want2);
                ++bad;
            }
        }
        CK(cudaFree(sum));
    }

    // both cards at the same time, as the server does when two conversations are parked and one is handed over
    {
        unsigned *s0 = nullptr, *s1 = nullptr;
        CK(cudaSetDevice(devs[0]));
        CK(cudaMalloc(&s0, 4));
        CK(cudaSetDevice(devs[1]));
        CK(cudaMalloc(&s1, 4));
        const double t0 = now_s();
        long rounds = 0;
        double bytes = 0;
        while (now_s() - t0 < secs) {
            for (int id : ids) {
                CK(cudaSetDevice(devs[0]));
                k_sum<<<224, 256>>>(st->ptr(id), n, s0);
                CK(cudaSetDevice(devs[1]));
                k_sum<<<224, 256>>>(st->ptr(id), n, s1);
                bytes += 2.0 * n;
            }
            CK(cudaSetDevice(devs[0]));
            CK(cudaDeviceSynchronize());
            CK(cudaSetDevice(devs[1]));
            CK(cudaDeviceSynchronize());
            ++rounds;
        }
        unsigned a = 0, b = 0;
        CK(cudaSetDevice(devs[0]));
        CK(cudaMemcpy(&a, s0, 4, cudaMemcpyDeviceToHost));
        CK(cudaSetDevice(devs[1]));
        CK(cudaMemcpy(&b, s1, 4, cudaMemcpyDeviceToHost));
        CK(cudaFree(s0));
        CK(cudaFree(s1));
        printf("both cards at once: %.2f GB/s together over %ld rounds\n", bytes / (now_s() - t0) / 1e9, rounds);
    }

    delete st;
    printf(bad ? "FAIL: %d mismatches\n" : "OK: one registration, every card reads it at the same address\n", bad);
    return bad ? 1 : 0;
}
