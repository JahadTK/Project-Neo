// Project Neo: two cards as one, the exchange and the second card's thread (duo.h).
#include "duo.h"
#include "mailput.cuh"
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
            if (s > SPINS || (!(~s & 0xffff) && *(volatile unsigned*)err)) {  // one wait was in vain: the rest of the step does not wait as long again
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
    mail_put(mine, i, y[i], tag);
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
        for (float* p : stage[r]) if (p) cudaFreeHost(p);
        if (tmp[r]) {
            gpu_free(tmp[r]);
            for (auto& n : board[r]) cudaEventDestroy(n.ready), cudaEventDestroy(n.done), cudaEventDestroy(n.fetched), cudaEventDestroy(n.clear);
            for (auto& n : board[r]) for (auto& e : n.part) cudaEventDestroy(e);
            cudaStreamDestroy(lane[r]), cudaStreamDestroy(pull[r]);
        }
    }
    if (err) cudaFreeHost(err);
}
void DuoLink::check() const {
    if (err && (err[0] || err[1])) throw std::runtime_error("two cards: one card waited too long for the other (its half of a step never came)");
}

namespace {
bool inbox_open(DuoLink& L, int rank);
void lane_open(DuoLink& L, int rank) {
    if (L.tmp[rank]) return;
    CK(cudaGetDevice(&L.dev[rank]));
    CK(cudaStreamCreateWithFlags(&L.lane[rank], cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&L.pull[rank], cudaStreamNonBlocking));
    for (auto& n : L.board[rank]) {
        CK(cudaEventCreateWithFlags(&n.ready, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&n.done, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&n.clear, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&n.fetched, cudaEventDisableTiming));
        for (auto& e : n.part) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    }
    L.tmp[rank] = (float*)gpu_alloc((size_t)2 * L.max_rows * W * 4, "exchange between the cards");
    inbox_open(L, rank);  // before the first exchange: whether the cards reach each other
}
// this card's buffer for its copy `tag`, free again: the other card has fetched what was in it
float* stage_of(DuoLink& L, int rank, unsigned tag, size_t n) {
    const int k = tag % DuoLink::STAGES;
    const bool grow = L.stage_n[rank][k] < n;
    if (tag > DuoLink::STAGES) {
        const unsigned old = tag - DuoLink::STAGES;
        DuoLink::Note& he = L.board[1 - rank][old % DuoLink::NOTES];
        spin_until(*L.talk, rank, [&] { return he.landed.load(std::memory_order_acquire) == old; });
        if (grow) CK(cudaEventSynchronize(he.fetched));
        else CK(cudaStreamWaitEvent(L.lane[rank], he.fetched, 0));
    }
    if (grow) {
        CK(cudaStreamSynchronize(L.lane[rank]));
        if (L.stage[rank][k]) cudaFreeHost(L.stage[rank][k]);
        L.stage[rank][k] = nullptr, L.stage_n[rank][k] = 0;
        const size_t m = std::max(n, (size_t)1 << 20);
        L.stage[rank][k] = pinned<float>(m), L.stage_n[rank][k] = m;
    }
    return L.stage[rank][k];
}
// the large copies go through system memory here. NEO_DUO_DRIVER=1, for measuring: the driver finds their way, as in 1.0.0
bool staged(const DuoLink& L, int rank) {
    static const int driver = env_int("NEO_DUO_DRIVER", 0);
    return L.direct[rank] < 0 && !driver;
}
// where piece k of a copy of n values begins
size_t part_at(size_t n, int parts, int k) { return k >= parts ? n : std::min(n, (n / parts * k + 1023) / 1024 * 1024); }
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
    if (staged(L, rank)) {  // out of this card in its lane, into the other one in that one's `pull`, both beside the computation
        float* p = n ? stage_of(L, rank, tag, n * rows) : nullptr;
        CK(cudaStreamWaitEvent(L.lane[rank], me.ready, 0));
        me.stage = p, me.n = n, me.at = at, me.stride = stride, me.rows = rows;
        // a large copy in pieces: the first one goes on into the other card while the next ones leave this one
        static const int most = std::min(4, std::max(1, env_int("NEO_DUO_PARTS", 4)));
        me.parts = rows == 1 && n >= ((size_t)1 << 19) ? most : 1;
        if (rows == 1)
            for (int k = 0; k < me.parts; ++k) {
                const size_t o = part_at(n, me.parts, k), m = part_at(n, me.parts, k + 1) - o;
                if (m) CK(cudaMemcpyAsync(p + o, src + o, m * 4, cudaMemcpyDeviceToHost, L.lane[rank]));
                CK(cudaEventRecord(me.part[k], L.lane[rank]));
            }
        else {
            for (int r = 0; n && r < rows; ++r) CK(cudaMemcpyAsync(p + r * n, src + r * stride, n * 4, cudaMemcpyDeviceToHost, L.lane[rank]));
            CK(cudaEventRecord(me.part[0], L.lane[rank]));
        }
        CK(cudaEventRecord(me.done, L.lane[rank]));
        me.sent.store(tag, std::memory_order_release);
        // the other card's rows of this round, as soon as they are in system memory and their place here is free
        spin_until(*L.talk, rank, [&] { return he.sent.load(std::memory_order_acquire) == tag; });
        CK(cudaStreamWaitEvent(L.pull[rank], me.opened == tag ? me.clear : me.ready, 0));
        for (int k = 0; k < he.parts; ++k) {
            CK(cudaStreamWaitEvent(L.pull[rank], he.part[k], 0));
            if (he.rows == 1) {
                const size_t o = part_at(he.n, he.parts, k), m = part_at(he.n, he.parts, k + 1) - o;
                if (m) CK(cudaMemcpyAsync(into + he.at + o, he.stage + o, m * 4, cudaMemcpyHostToDevice, L.pull[rank]));
            } else
                for (int r = 0; he.n && r < he.rows; ++r) CK(cudaMemcpyAsync(into + he.at + r * he.stride, he.stage + r * he.n, he.n * 4, cudaMemcpyHostToDevice, L.pull[rank]));
        }
        CK(cudaEventRecord(me.fetched, L.pull[rank]));
        me.landed.store(tag, std::memory_order_release);
        return tag;
    }
    spin_until(*L.talk, rank, [&] { return he.tag.load(std::memory_order_acquire) == tag; });
    CK(cudaStreamWaitEvent(L.lane[rank], me.ready, 0));
    CK(cudaStreamWaitEvent(L.lane[rank], he.opened == tag ? he.clear : he.ready, 0));
    for (int r = 0; n && r < rows; ++r) CK(cudaMemcpyPeerAsync(he.p + at + r * stride, L.dev[1 - rank], src + r * stride, L.dev[rank], n * 4, L.lane[rank]));
    CK(cudaEventRecord(me.done, L.lane[rank]));
    me.sent.store(tag, std::memory_order_release);
    return tag;
}
void duo_open(DuoLink& L, int rank, int n, cudaStream_t st) {
    static const int on = env_int("NEO_DUO_OPEN", 1);  // 0: a copy waits until both cards' rows are ready
    if (!on) return;
    lane_open(L, rank);
    for (int i = n + 1; i <= 8; ++i) L.board[rank][(L.sent[rank] + i) % DuoLink::NOTES].opened = 0;  // more than n: not any longer
    for (int i = 1; i <= n; ++i) {
        DuoLink::Note& me = L.board[rank][(L.sent[rank] + i) % DuoLink::NOTES];
        CK(cudaEventRecord(me.clear, st));
        me.opened = L.sent[rank] + i;  // the other card reads it after me.tag has announced the round
    }
}
void duo_finish(DuoLink& L, int rank, unsigned tag, cudaStream_t st) {
    DuoLink::Note &me = L.board[rank][tag % DuoLink::NOTES], &he = L.board[1 - rank][tag % DuoLink::NOTES];
    if (staged(L, rank)) CK(cudaStreamWaitEvent(st, me.fetched, 0));  // the other card's rows are here
    else {
        spin_until(*L.talk, rank, [&] { return he.sent.load(std::memory_order_acquire) == tag; });
        CK(cudaStreamWaitEvent(st, he.done, 0));
    }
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
// What a card's driver says about reaching the other card's memory can be wrong: with an IOMMU between them, or behind some PCIe switches, the
// writes never arrive. So every word of a mailbox is written by the other card and looked for here, twice, before anything depends on it
__device__ __forceinline__ unsigned long long test_word(size_t i, int turn) { return (i + 1) * 0x9E3779B97F4A7C15ull ^ (unsigned long long)turn << 40; }
__global__ void k_peer_write(unsigned long long* there, size_t n, int turn) {
    for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < n; i += (size_t)gridDim.x * 256) *(volatile unsigned long long*)(there + i) = test_word(i, turn);
}
__global__ void k_peer_look(const unsigned long long* here, size_t n, int turn, unsigned* bad) {
    unsigned no = 0;
    for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < n; i += (size_t)gridDim.x * 256)
        for (unsigned s = 0; ld64(here + i) != test_word(i, turn); ++s)
            if (no || s > 200000) {  // some tenths of a second
                ++no;
                break;
            }
    if (no) atomicAdd(bad, no);
}
// both cards have come this far
void meet(DuoLink& L, int rank) {
    const int k = L.at[rank].fetch_add(1) + 1;
    spin_until(*L.talk, rank, [&] { return L.at[1 - rank].load(std::memory_order_acquire) >= k; });
}
bool peer_test(DuoLink& L, int rank, size_t n) {
    // tests: 1: as if the writes did not arrive; 2: the same, and nobody looks
    static const int lost = env_int("NEO_TEST_PEER_LOST", 0);
    if (lost == 2) return true;
    unsigned* bad = (unsigned*)gpu_tmp(4);
    unsigned no = 0;
    for (int turn = 1; turn <= 2; ++turn) {
        if (!lost) k_peer_write<<<64, 256>>>(L.inbox[1 - rank].load(), n, turn);
        CK(cudaDeviceSynchronize());
        meet(L, rank);  // the other card has written
        CK(cudaMemset(bad, 0, 4));
        k_peer_look<<<64, 256>>>(L.inbox[rank].load(), n, turn, bad);
        CK(cudaDeviceSynchronize());
        unsigned b = 0;
        CK(cudaMemcpy(&b, bad, 4, cudaMemcpyDeviceToHost));
        no += b;
        meet(L, rank);
    }
    gpu_tmp_free(bad);
    CK(cudaMemset(L.inbox[rank].load(), 0, n * 8));
    CK(cudaMemset(L.inbox[rank].load() + DuoLink::IN4, 0xff, 3 * DuoLink::PAGE * 8));
    CK(cudaDeviceSynchronize());
    L.good[rank].store(no ? -1 : 1, std::memory_order_release);
    meet(L, rank);  // the mailboxes are empty again, and both know what both found
    const bool ok = L.good[0].load() > 0 && L.good[1].load() > 0;
    if (!ok) {
        CK(cudaDeviceDisablePeerAccess(L.dev[1 - rank]));
        meet(L, rank);
        if (!rank)
            fprintf(stderr, "neo: cards %d and %d cannot write into each other's memory (the driver says they can, but the data did not arrive; often the IOMMU, "
                            "a BIOS setting, is on). They exchange data through system memory instead, which is a little slower\n", L.dev[0], L.dev[1]);
    }
    return ok;
}
// the large copies (duo_start), once: a wrong one is an error here and not wrong text later
void copy_test(DuoLink& L, int rank) {
    const size_t n = std::min<size_t>(L.max_rows, 64) * W;  // floats
    auto *a = (unsigned long long*)gpu_tmp(n * 4), *b = (unsigned long long*)gpu_tmp(n * 4);
    unsigned* bad = (unsigned*)gpu_tmp(4);
    CK(cudaMemset(b, 0, n * 4));
    CK(cudaMemset(bad, 0, 4));
    k_peer_write<<<64, 256>>>(a, n / 2, 3 + rank);
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    CK(cudaDeviceSynchronize());
    duo_finish(L, rank, duo_start(L, rank, (const float*)a, n, (float*)b, 0, st), st);
    k_peer_look<<<64, 256, 0, st>>>(b, n / 2, 3 + 1 - rank, bad);
    CK(cudaStreamSynchronize(st));
    CK(cudaDeviceSynchronize());
    unsigned no = 0;
    CK(cudaMemcpy(&no, bad, 4, cudaMemcpyDeviceToHost));
    meet(L, rank);
    CK(cudaStreamDestroy(st));
    gpu_tmp_free(a), gpu_tmp_free(b), gpu_tmp_free(bad);
    if (no) throw std::runtime_error("two cards: what one card sends the other arrives wrong. Please report this; the cards can be used one by one meanwhile");
}
// the mailboxes in the cards' own memory: a card writes into the other's, and looks for what it waits for in its own. Returns
// whether both cards can do that; if not, they use the ones in system memory
bool inbox_open(DuoLink& L, int rank) {
    if (!L.tmp[rank]) lane_open(L, rank);  // calls this again
    if (L.direct[rank]) return L.direct[rank] > 0;
    static const int on = env_int("NEO_DUO_INBOX", 1);  // 0: everything between the cards goes through system memory
    const size_t n = DuoLink::IN_ALL;
    auto* p = (unsigned long long*)gpu_alloc(n * 8, "exchange between the cards");
    if ((size_t)p % 65536) fprintf(stderr, "neo: note: the mailbox between the cards does not start at a page\n");
    CK(cudaMemset(p, 0, n * 8));
    CK(cudaDeviceSynchronize());
    L.inbox[rank].store(p, std::memory_order_release);  // L.dev[rank] is set before
    spin_until(*L.talk, rank, [&] { return L.inbox[1 - rank].load(std::memory_order_acquire) != nullptr; });
    int a = 0, b = 0;
    CK(cudaDeviceCanAccessPeer(&a, L.dev[0], L.dev[1]));
    CK(cudaDeviceCanAccessPeer(&b, L.dev[1], L.dev[0]));
    bool ok = on && a && b;
    if (ok) {
        const cudaError_t e = cudaDeviceEnablePeerAccess(L.dev[1 - rank], 0);
        if (e == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();  // from an earlier load in this process: a later check must not find it
        else CK(e);
        meet(L, rank);  // both ways are open
        ok = peer_test(L, rank, n);
    }
    L.direct[rank] = ok ? 1 : -1;
    copy_test(L, rank);
    return ok;
}
}  // namespace
static int env_rows_direct() {
    static const int rows = std::min(4, env_int("NEO_DUO_ROWS_DIRECT", 4));
    return rows;
}
DuoMail duo_mail(DuoLink& L, int rank, int T, bool four) {
    const unsigned tag = ++L.round[rank];  // two sets in turn, as in duo_sum
    if (four) {
        // three buffers in turn: the receiver of round n clears that of round n - 1, which the other card fills again in round n + 2, when it has seen our round n + 1
        const size_t at = DuoLink::IN4 + (L.round4[rank]++ % 3) * DuoLink::PAGE;
        DuoMail m{L.inbox[1 - rank].load() + at, L.inbox[rank].load() + at, tag | MAIL4, L.err + rank, nullptr, nullptr, rank};
        m.rows_direct = true, m.old = L.inbox[rank].load() + DuoLink::IN4 + ((L.round4[rank] + 1) % 3) * DuoLink::PAGE;
        return m;
    }
    const size_t o = (size_t)(tag & 1) * DuoLink::SMALL_T * W, b = (tag & 1) * DuoLink::BOX;
    DuoMail m{L.mail[rank] + o, L.mail[1 - rank] + o, tag, L.err + rank, L.box[rank] + b, L.box[1 - rank] + b, rank};
    // windows of up to this many tokens; wider ones cross faster through system memory
    const int rows = env_rows_direct();
    static const int box = std::min(4, env_int("NEO_DUO_BOX_DIRECT", 3));
    if (T <= std::max(rows, box) && inbox_open(L, rank)) {
        const size_t set = (tag & 1) * DuoLink::IN_SET;
        unsigned long long *in = L.inbox[rank].load() + set, *out = L.inbox[1 - rank].load() + set;
        static const bool lost = env_int("NEO_TEST_PEER_LOST", 0) == 2;
        if (lost) out = L.mail[rank] + set % (DuoLink::SMALL_T * W);  // where nobody looks
        if (T <= rows) m.mine = out, m.other = in, m.rows_direct = true;
        if (T <= box) m.box = out + DuoLink::IN_BOX, m.obox = in + DuoLink::IN_BOX, m.box_direct = true;
    }
    return m;
}
bool duo_rows_direct(DuoLink& L, int rank) { return env_rows_direct() >= 1 && inbox_open(L, rank); }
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
