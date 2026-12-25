// Project Neo: pinned slabs for conversations (see pages.h).
#include "pages.h"
#include "util.h"

#include <algorithm>
#include <fcntl.h>
#include <fstream>
#include <mutex>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace neo {

size_t mem_available() {
    std::ifstream f("/proc/meminfo");
    std::string k, u;
    size_t v;
    while (f >> k >> v >> u)
        if (k == "MemAvailable:") return v * 1024;
    return 0;
}

namespace {

class LocalStore : public SlabStore {
    struct Slab {
        int refs = 0;
        Kind kind = PAGE;
        size_t off = 0;
        uint8_t* own = nullptr;  // allocated by the driver, not in the reserved space
    };
    int fd_ = -1;
    uint8_t* base_ = nullptr;  // address space for max_ bytes; memory is taken slab by slab
    bool alloc_ = false;
    size_t max_ = 0, end_ = 0, size_[2], budget_, used_ = 0, pinned_ = 0;
    double pin_s_ = 0;
    std::vector<Slab> slabs_;
    mutable std::mutex mu_;  // the storage writer gives slabs back from its own thread
    std::vector<int> free_[2];
    std::function<bool(size_t)> reclaim_;  // see pages.h: makes room when this worker's own evictions are not enough

public:
    LocalStore(size_t page_bytes, size_t snap_bytes, size_t budget) : budget_(budget) {
        const size_t P = 4096;
        size_[PAGE] = (page_bytes + P - 1) / P * P;
        size_[SNAP] = (snap_bytes + P - 1) / P * P;
        max_ = (size_t)sysconf(_SC_PHYS_PAGES) * P;
        fd_ = (int)syscall(319 /* memfd_create on x86-64; glibc has it only from 2.27 */, "neo-pages", 1u /* MFD_CLOEXEC */);
        if (fd_ < 0 || ftruncate(fd_, (off_t)max_)) throw std::runtime_error("cannot create the conversation store's memory file");
        void* p = mmap(nullptr, max_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_NORESERVE, fd_, 0);
        if (p == MAP_FAILED) throw std::runtime_error("cannot reserve address space for conversations");
        base_ = (uint8_t*)p;
    }
    ~LocalStore() override {
        for (auto& s : slabs_)
            if (s.own) cudaFreeHost(s.own);
            else cudaHostUnregister(base_ + s.off);
        munmap(base_, max_);
        close(fd_);
    }
    int get(Kind k, bool over) override {
        std::lock_guard<std::mutex> l(mu_);
        const size_t n = size_[k];
        if (!over && used_ + n > budget_) return -1;
        if (!free_[k].empty()) {
            const int id = free_[k].back();
            free_[k].pop_back();
            slabs_[id].refs = 1;
            used_ += n;
            return id;
        }
        const size_t avail = mem_available();
        if (end_ + n > max_ || (avail && avail < n + ((size_t)1 << 30))) return -1;
        const double t0 = now_s();
        uint8_t* p = base_ + end_;
        // The kernels use the processor's addresses. On some computers a card sees registered memory at another one (NVIDIA promises the same address only
        // for memory that its driver allocates): then the driver allocates every slab from here on
        static const bool other = env_int("NEO_TEST_PIN_OTHER", 0) != 0;
        uint8_t* own = nullptr;
        if (!alloc_) {
            if (cudaHostRegister(p, n, cudaHostRegisterMapped) != cudaSuccess) return -1;
            void* d = nullptr;
            const cudaError_t e = cudaHostGetDevicePointer(&d, p, 0);
            if (e != cudaSuccess || d != p || other) {
                cudaHostUnregister(p);
                cudaGetLastError();
                alloc_ = true;
                fprintf(stderr, "neo: the card sees registered system memory at another address (%s), so the driver allocates the memory for conversations\n",
                        e != cudaSuccess ? cudaGetErrorString(e) : "a different one");
            }
        }
        if (alloc_) {
            void* q = nullptr;
            if (cudaHostAlloc(&q, n, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
                cudaGetLastError();
                return -1;
            }
            own = (uint8_t*)q;
        }
        pin_s_ += now_s() - t0;
        Slab s;
        s.refs = 1;
        s.kind = k;
        s.off = end_;
        s.own = own;
        end_ += n;
        pinned_ += n;
        used_ += n;
        slabs_.push_back(s);
        return (int)slabs_.size() - 1;
    }
    void ref(int id) override {
        std::lock_guard<std::mutex> l(mu_);
        slabs_.at(id).refs++;
    }
    void unref(int id) override {
        std::lock_guard<std::mutex> l(mu_);
        Slab& s = slabs_.at(id);
        if (s.refs <= 0) throw std::runtime_error("conversation store: slab released twice");
        if (--s.refs == 0) {
            free_[s.kind].push_back(id);
            used_ -= size_[s.kind];
        }
    }
    int refs(int id) const override {
        std::lock_guard<std::mutex> l(mu_);
        return slabs_.at(id).refs;
    }
    uint8_t* ptr(int id) const override {
        std::lock_guard<std::mutex> l(mu_);
        const Slab& s = slabs_.at(id);
        return s.own ? s.own : base_ + s.off;
    }
    size_t slab_bytes(Kind k) const override { return size_[k]; }
    size_t used() const override {
        std::lock_guard<std::mutex> l(mu_);
        return used_;
    }
    size_t pinned() const override { return pinned_; }
    size_t budget() const override { return budget_; }
    void set_budget(size_t b) override { budget_ = b; }
    double pin_seconds() const override { return pin_s_; }
    void set_reclaim(std::function<bool(size_t)> f) override {
        std::lock_guard<std::mutex> l(mu_);
        reclaim_ = std::move(f);
    }
    bool reclaim(size_t target) override {
        std::function<bool(size_t)> f;
        {
            std::lock_guard<std::mutex> l(mu_);
            f = reclaim_;
        }
        // called without the store's lock: the hook evicts conversations, which give slabs back through unref()
        return f && f(target);
    }
};

}  // namespace

SlabStore* make_local_store(size_t page_bytes, size_t snap_bytes, size_t budget) { return new LocalStore(page_bytes, snap_bytes, budget); }

}  // namespace neo
