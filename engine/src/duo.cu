// Project Neo: two cards as one, the exchange and the second card's thread (duo.h).
#include "duo.h"
#include "mem.h"
#include "model.h"
#include "util.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace neo {
namespace {
constexpr int W = 2048;
constexpr unsigned SPINS = 40000000u;  // about a minute: the other card's program is gone

__device__ __forceinline__ unsigned long long ld64(const unsigned long long* p) {
    unsigned long long v;
    asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(p));
    return v;
}

// 256 threads, 4 words each: send mine, then take the other card's as they come
__global__ void __launch_bounds__(256) k_duo_small(float* __restrict__ y, unsigned long long* mine, const unsigned long long* other,
                                                   int n, unsigned tag, unsigned* err) {
    float v[4];
    const int i0 = (blockIdx.x * 4) * 256 + threadIdx.x;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = i0 + 256 * k;
        v[k] = i < n ? y[i] : 0.f;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = i0 + 256 * k;
        if (i < n) *(volatile unsigned long long*)(mine + i) = (unsigned long long)__float_as_uint(v[k]) | ((unsigned long long)tag << 32);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = i0 + 256 * k;
        if (i >= n) continue;
        unsigned long long w = ld64(other + i);
        for (unsigned s = 0; (unsigned)(w >> 32) != tag; ++s) {
            if (s > SPINS) {
                *err = tag;
                break;
            }
            w = ld64(other + i);
        }
        y[i] = v[k] + __uint_as_float((unsigned)w);
    }
}
__global__ void k_duo_send(const float* __restrict__ y, unsigned long long* mine, unsigned tag) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    mine[i] = __float_as_uint(y[i]) | (unsigned long long)tag << 32;
}
__global__ void k_duo_add(float4* __restrict__ y, const float4* __restrict__ b, int n4) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
        const float4 u = __ldg(b + i);
        float4 a = y[i];
        a.x += u.x, a.y += u.y, a.z += u.z, a.w += u.w;
        y[i] = a;
    }
}
template <class T> T* pinned(size_t n) {
    void* p = nullptr;
    if (cudaHostAlloc(&p, n * sizeof(T), cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess)
        throw std::runtime_error(fmt("two cards: cannot pin %.1f MiB of system memory for the exchange", n * sizeof(T) / 1048576.0));
    memset(p, 0, n * sizeof(T));
    return (T*)p;
}
}  // namespace

namespace {
template <class F> void spin_until(const PageTalk& talk, int rank, F ok) {
    const auto t0 = std::chrono::steady_clock::now();
    for (unsigned i = 1; !ok(); ++i) {
#if defined(__x86_64__)
        _mm_pause();
#endif
        if (i % 1024 == 0 && talk.gave_up[1 - rank].load(std::memory_order_acquire) && !ok()) throw std::runtime_error("two cards: " + talk.why[1 - rank]);
        if (i % 65536 == 0 && std::chrono::steady_clock::now() - t0 > std::chrono::seconds(60))
            throw std::runtime_error("two cards: the other card's step never came");
    }
}
}  // namespace
void PageTalk::say(int x) {
    const unsigned i = in.load(std::memory_order_relaxed);
    spin_until(*this, 0, [&] { return i - out.load(std::memory_order_acquire) < N; });
    v[i % N] = x;
    in.store(i + 1, std::memory_order_release);
}
int PageTalk::hear() {
    const unsigned i = out.load(std::memory_order_relaxed);
    spin_until(*this, 1, [&] { return in.load(std::memory_order_acquire) != i; });
    const int x = v[i % N];
    out.store(i + 1, std::memory_order_release);
    return x;
}
int DuoStore::get(Kind k, bool over) {
    if (rank_) return t_->hear();
    const int id = s_->get(k, over);
    t_->say(id);
    return id;
}
int DuoStore::refs(int id) const {
    if (rank_) return t_->hear();
    const int n = s_->refs(id) - (int)std::count(gone_.begin(), gone_.end(), id);
    t_->say(n);
    return n;
}
void DuoStore::flush() {
    for (int id : gone_) s_->unref(id);
    gone_.clear();
}

void DuoLink::open(int n) {
    if (max_rows) return;
    max_rows = n;
    err = pinned<unsigned>(2);
    for (int r = 0; r < 2; ++r) {
        mail[r] = pinned<unsigned long long>((size_t)2 * SMALL_T * W);
        box[r] = pinned<unsigned long long>(2 * BOX);
    }
}
DuoLink::~DuoLink() {
    for (int r = 0; r < 2; ++r) {
        if (mail[r]) cudaFreeHost(mail[r]);
        if (box[r]) cudaFreeHost(box[r]);
        if (inbox[r]) gpu_free(inbox[r].load());
        if (tmp[r]) {
            gpu_free(tmp[r]);
            for (auto& n : board[r]) cudaEventDestroy(n.ready), cudaEventDestroy(n.done);
            cudaStreamDestroy(lane[r]);
        }
    }
    if (err) cudaFreeHost(err);
}
void DuoLink::check() const {
    if (err && (err[0] || err[1])) throw std::runtime_error("two cards: one card waited too long for the other (its half of a step never came)");
}

namespace {
void lane_open(DuoLink& L, int rank) {
    if (L.tmp[rank]) return;
    CK(cudaGetDevice(&L.dev[rank]));
    CK(cudaStreamCreateWithFlags(&L.lane[rank], cudaStreamNonBlocking));
    for (auto& n : L.board[rank]) {
        CK(cudaEventCreateWithFlags(&n.ready, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&n.done, cudaEventDisableTiming));
    }
    L.tmp[rank] = (float*)gpu_alloc((size_t)2 * L.max_rows * W * 4, "exchange between the cards");
}
}  // namespace
float* DuoLink::sum_buffer(int rank) {
    lane_open(*this, rank);
    return tmp[rank] + (size_t)(sums[rank]++ & 1) * max_rows * W;
}
// The host threads tell each other where the round's data goes and when that place is free (ready, in the receiver's own stream);
// the copy runs in the sender's second stream after both cards' ready, beside whatever either computes meanwhile
unsigned duo_start(DuoLink& L, int rank, const float* src, size_t n, float* into, size_t at, cudaStream_t st, int rows, size_t stride) {
    lane_open(L, rank);
    const unsigned tag = ++L.sent[rank];
    DuoLink::Note &me = L.board[rank][tag % DuoLink::NOTES], &he = L.board[1 - rank][tag % DuoLink::NOTES];
    me.p = into;
    CK(cudaEventRecord(me.ready, st));
    me.tag.store(tag, std::memory_order_release);
    spin_until(*L.talk, rank, [&] { return he.tag.load(std::memory_order_acquire) == tag; });
    CK(cudaStreamWaitEvent(L.lane[rank], me.ready, 0));
    CK(cudaStreamWaitEvent(L.lane[rank], he.ready, 0));
    for (int r = 0; n && r < rows; ++r) CK(cudaMemcpyPeerAsync(he.p + at + r * stride, L.dev[1 - rank], src + r * stride, L.dev[rank], n * 4, L.lane[rank]));
    CK(cudaEventRecord(me.done, L.lane[rank]));
    me.sent.store(tag, std::memory_order_release);
    return tag;
}
void duo_finish(DuoLink& L, int rank, unsigned tag, cudaStream_t st) {
    DuoLink::Note &me = L.board[rank][tag % DuoLink::NOTES], &he = L.board[1 - rank][tag % DuoLink::NOTES];
    spin_until(*L.talk, rank, [&] { return he.sent.load(std::memory_order_acquire) == tag; });
    CK(cudaStreamWaitEvent(st, he.done, 0));  // the other card's rows are here
    CK(cudaStreamWaitEvent(st, me.done, 0));  // and this card's source may change
}
void duo_add(float* y, const float* b, int rows, cudaStream_t st) {
    if (!rows) return;
    k_duo_add<<<224, 256, 0, st>>>((float4*)y, (const float4*)b, rows * W / 4);
    CK(cudaGetLastError());
}
void duo_give(DuoLink& L, int rank, float* x, int width, int a, int n, cudaStream_t st) {
    duo_finish(L, rank, duo_start(L, rank, x + (size_t)a * width, (size_t)n * width, x, (size_t)a * width, st), st);
}

namespace {
// the mailboxes in the cards' own memory: a card writes into the other's, and looks for what it waits for in its own. Returns
// whether both cards can do that; if not, they use the ones in system memory
bool inbox_open(DuoLink& L, int rank) {
    if (L.direct[rank]) return L.direct[rank] > 0;
    static const int on = env_int("NEO_DUO_INBOX", 1);
    lane_open(L, rank);
    const size_t n = 2 * (DuoLink::SMALL_T * W + DuoLink::BOX);
    auto* p = (unsigned long long*)gpu_alloc(n * 8, "exchange between the cards");
    CK(cudaMemset(p, 0, n * 8));
    CK(cudaDeviceSynchronize());
    L.inbox[rank].store(p, std::memory_order_release);  // L.dev[rank] is set before
    spin_until(*L.talk, rank, [&] { return L.inbox[1 - rank].load(std::memory_order_acquire) != nullptr; });
    int a = 0, b = 0;
    CK(cudaDeviceCanAccessPeer(&a, L.dev[0], L.dev[1]));
    CK(cudaDeviceCanAccessPeer(&b, L.dev[1], L.dev[0]));
    const bool ok = on && a && b;
    if (ok) {
        const cudaError_t e = cudaDeviceEnablePeerAccess(L.dev[1 - rank], 0);
        if (e == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();  // from an earlier load in this process: a later check must not find it
        else CK(e);
    }
    L.direct[rank] = ok ? 1 : -1;
    return ok;
}
}  // namespace
DuoMail duo_mail(DuoLink& L, int rank, int T) {
    const unsigned tag = ++L.round[rank];  // two sets in turn, as in duo_sum
    const size_t o = (size_t)(tag & 1) * DuoLink::SMALL_T * W, b = (tag & 1) * DuoLink::BOX;
    DuoMail m{L.mail[rank] + o, L.mail[1 - rank] + o, tag, L.err + rank, L.box[rank] + b, L.box[1 - rank] + b, rank};
    // windows of up to this many tokens; wider ones cross faster through system memory
    static const int rows = std::min(4, env_int("NEO_DUO_ROWS_DIRECT", 1)), box = std::min(4, env_int("NEO_DUO_BOX_DIRECT", 3));
    if (T <= std::max(rows, box) && inbox_open(L, rank)) {
        const size_t set = (tag & 1) * (DuoLink::SMALL_T * W + DuoLink::BOX);
        unsigned long long *in = L.inbox[rank].load() + set, *out = L.inbox[1 - rank].load() + set;
        if (T <= rows) m.mine = out, m.other = in, m.rows_direct = true;
        if (T <= box) m.box = out + DuoLink::SMALL_T * W, m.obox = in + DuoLink::SMALL_T * W, m.box_direct = true;
    }
    return m;
}
void duo_send(const DuoMail& m, const float* y, int T, cudaStream_t st) {
    k_duo_send<<<T * W / 256, 256, 0, st>>>(y, m.mine, m.tag);
    CK(cudaGetLastError());
}
void duo_receive(const DuoMail& m, float* y, int T, cudaStream_t st) {  // sends once more, the same values
    k_duo_small<<<T * W / 1024, 256, 0, st>>>(y, m.mine, m.other, T * W, m.tag, m.err);
    CK(cudaGetLastError());
}

void duo_sum(DuoLink& L, int rank, float* y, int T, cudaStream_t st) {
    const unsigned tag = ++L.round[rank];
    // two sets in turn: a card writes set s again only after it has seen the other's next round, which that one sends when it has read s
    const int s = tag & 1;
    if (T <= DuoLink::SMALL_T) {
        const size_t o = (size_t)s * DuoLink::SMALL_T * W;
        k_duo_small<<<T * W / 1024, 256, 0, st>>>(y, L.mail[rank] + o, L.mail[1 - rank] + o, T * W, tag, L.err + rank);
    } else {
        lane_open(L, rank);
        float* t = L.sum_buffer(rank);
        duo_finish(L, rank, duo_start(L, rank, y, (size_t)T * W, t, 0, st), st);
        duo_add(y, t, T, st);
    }
    CK(cudaGetLastError());
}

DuoPeer::DuoPeer(std::function<std::unique_ptr<Model>()> make) {
    state_ = 1;
    th_ = std::thread([this, make] { loop(make); });
    try {
        wait();
    } catch (...) {
        th_.join();
        throw;
    }
}
DuoPeer::~DuoPeer() {
    if (!th_.joinable()) return;
    {
        std::lock_guard<std::mutex> l(mu_);
        state_ = 2;
    }
    cv_.notify_all();
    th_.join();
}
bool DuoPeer::serve() {  // the next call
    // steps follow each other within microseconds: look for the next call for 2 ms before sleeping
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; state_.load(std::memory_order_acquire) == 0; ++i) {
#if defined(__x86_64__)
        _mm_pause();
#endif
        if (i % 64 == 63 && std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(2)) break;
    }
    if (state_ == 0) {
        std::unique_lock<std::mutex> l(mu_);
        cv_.wait(l, [this] { return state_ != 0; });
    }
    if (state_ == 2) return false;
    if (resume_) {  // the chunk under this pause goes on: the first card still waits for it, so the state stays 1
        resume_ = false;
        return false;
    }
    try {
        job_(*m_);
    } catch (const std::exception& e) {
        if (talk) talk->give_up(1, e.what());
        ex_ = std::current_exception();
    } catch (...) {
        if (talk) talk->give_up(1, "the second card's part of the step failed");
        ex_ = std::current_exception();
    }
    state_.store(0, std::memory_order_release);
    return true;
}
void DuoPeer::pause() {
    state_.store(0, std::memory_order_release);
    while (serve()) {}
}
void DuoPeer::resume() {
    resume_ = true;
    start({});
}
int duo_seq(const DuoPeer* p) { return p->lead ? p->lead->seq() : 0; }
void duo_use_seq(Model& m, int q) { m.use_seq(q); }
void DuoPeer::loop(std::function<std::unique_ptr<Model>()> make) {
    try {
        m_ = make();
    } catch (...) {
        ex_ = std::current_exception();
        state_ = 0;
        return;
    }
    state_ = 0;
    while (serve()) {}
    m_.reset();
}
void DuoPeer::start(std::function<void(Model&)> f) {
    job_ = std::move(f);
    {
        std::lock_guard<std::mutex> l(mu_);
        state_.store(1, std::memory_order_release);
    }
    cv_.notify_all();
}
void DuoPeer::wait() {
    for (int i = 0; state_.load(std::memory_order_acquire) == 1; ++i) {
#if defined(__x86_64__)
        _mm_pause();
#endif
        if (i > 200000) std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    if (ex_) std::rethrow_exception(std::exchange(ex_, nullptr));
}
}  // namespace neo
