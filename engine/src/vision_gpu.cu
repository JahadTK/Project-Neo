// Project Neo: the vision encoder's blocks on the card (see vision_gpu.h).
#include "vision_gpu.h"
#include "util.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace neo {
namespace {

// four values from i on, a multiple of 4
template <int TYPE>
__device__ __forceinline__ float4 vload4(const void* p, size_t i) {
    if (TYPE == 0) return *(const float4*)((const float*)p + i);
    const ushort4 h = *(const ushort4*)((const unsigned short*)p + i);
    if (TYPE == 1) {
        const float2 a = __half22float2(*(const __half2*)&h.x), b = __half22float2(*(const __half2*)&h.z);
        return make_float4(a.x, a.y, b.x, b.y);
    }
    // bf16: the top half of an fp32
    return make_float4(__uint_as_float((unsigned)h.x << 16), __uint_as_float((unsigned)h.y << 16), __uint_as_float((unsigned)h.z << 16), __uint_as_float((unsigned)h.w << 16));
}

// Y[z][t][m] = scale * sum_k X[z][t][k] W[z][m][k] (+ B[m]); z: grid.z copies at strides xz, wz, yz (values). Tiles of 128 x 128 for each
// block of 256 threads, 16 k at a time through two shared buffers; a thread owns 8 x 8 results. K and all strides: multiples of 4.
template <int TYPE>
__global__ void __launch_bounds__(256, 1) k_vgemm(const float* __restrict__ X, size_t ldx, size_t xz, const void* __restrict__ W, size_t ldw, size_t wz,
                                                  float* __restrict__ Y, size_t ldy, size_t yz, const float* __restrict__ B, float scale, int T, int M, int K) {
    constexpr int DS = 16, SP = DS + 4, R = 8;
    __shared__ __align__(16) float P[2][128][SP], Q[2][128][SP];
    const int t0 = blockIdx.y * 128, m0 = blockIdx.x * 128, tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const float* x = X + blockIdx.z * xz;
    const size_t wo = blockIdx.z * wz;
    float acc[R][R];
#pragma unroll
    for (int i = 0; i < R; ++i)
#pragma unroll
        for (int j = 0; j < R; ++j) acc[i][j] = 0.f;
    const int row = tid & 127, hi = (tid >> 7) * 8;  // two threads fill a row, 8 values each
    const bool tok = t0 + row < T, mok = m0 + row < M;
    const float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
    const size_t xr = (size_t)(t0 + row) * ldx, wr = wo + (size_t)(m0 + row) * ldw;
    float4 a[2], c[2];
    auto load = [&](int k0) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int k = k0 + hi + 4 * i;
            a[i] = tok && k < K ? *(const float4*)(x + xr + k) : zero;
            c[i] = mok && k < K ? vload4<TYPE>(W, wr + k) : zero;
        }
    };
    auto store = [&](int b) {
#pragma unroll
        for (int i = 0; i < 2; ++i) *(float4*)&P[b][row][hi + 4 * i] = a[i], *(float4*)&Q[b][row][hi + 4 * i] = c[i];
    };
    load(0);
    store(0);
    __syncthreads();
    const int S = (K + DS - 1) / DS;
    for (int s = 0; s < S; ++s) {
        const int b = s & 1;
        load((s + 1) * DS);
#pragma unroll
        for (int e = 0; e < DS; e += 2) {
            float2 w[R];
#pragma unroll
            for (int j = 0; j < R; ++j) w[j] = *(const float2*)&Q[b][tx + 16 * j][e];
#pragma unroll
            for (int i = 0; i < R; ++i) {
                const float2 v = *(const float2*)&P[b][R * ty + i][e];
#pragma unroll
                for (int j = 0; j < R; ++j) acc[i][j] = fmaf(v.x, w[j].x, acc[i][j]);
#pragma unroll
                for (int j = 0; j < R; ++j) acc[i][j] = fmaf(v.y, w[j].y, acc[i][j]);
            }
        }
        store(b ^ 1);
        __syncthreads();
    }
    float* y = Y + blockIdx.z * yz;
#pragma unroll
    for (int i = 0; i < R; ++i)
#pragma unroll
        for (int j = 0; j < R; ++j) {
            const int t = t0 + R * ty + i, m = m0 + tx + 16 * j;
            if (t < T && m < M) y[(size_t)t * ldy + m] = scale * acc[i][j] + (B ? B[m] : 0.f);
        }
}

__device__ __forceinline__ double wsumd(double v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float wsumf(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// one warp a token; the sums in fp64, as on the processor
__global__ void k_vnorm(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b, float* __restrict__ o, int N, int E, float eps) {
    const int lane = threadIdx.x & 31;
    for (int t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); t < N; t += gridDim.x * (blockDim.x >> 5)) {
        const float* r = x + (size_t)t * E;
        double s = 0, s2 = 0;
        for (int i = lane; i < E; i += 32) s += r[i], s2 += (double)r[i] * r[i];
        s = wsumd(s), s2 = wsumd(s2);
        const float mean = (float)(s / E), var = (float)(s2 / E) - mean * mean, inv = 1.f / sqrtf(var + eps);
        for (int i = lane; i < E; i += 32) o[(size_t)t * E + i] = (r[i] - mean) * inv * w[i] + b[i];
    }
}
// the rotation of q and k (qkv: [N][3][heads][HD]), pairs (i, i + nrot)
__global__ void k_vrope(float* __restrict__ qkv, const float* __restrict__ c, const float* __restrict__ s, int N, int E, int HD) {
    const int nrot = HD / 2, pairs = 2 * E / 2;  // of a token's q and k
    for (size_t n = (size_t)blockIdx.x * blockDim.x + threadIdx.x; n < (size_t)N * pairs; n += (size_t)gridDim.x * blockDim.x) {
        const int t = (int)(n / pairs), p = (int)(n % pairs), i = p % nrot;
        float* v = qkv + (size_t)t * 3 * E + (size_t)(p / nrot) * HD + i;
        const float a = v[0], b = v[nrot], cc = c[(size_t)t * nrot + i], ss = s[(size_t)t * nrot + i];
        v[0] = a * cc - b * ss;
        v[nrot] = a * ss + b * cc;
    }
}
// values of heads h0 .. h0 + 3, turned: o[head][HD][N]
__global__ void k_vturn(const float* __restrict__ qkv, float* __restrict__ o, int h0, int N, int E, int HD) {
    const int G = 4 * HD;
    for (size_t n = (size_t)blockIdx.x * blockDim.x + threadIdx.x; n < (size_t)N * G; n += (size_t)gridDim.x * blockDim.x) {
        const int d = (int)(n / N), t = (int)(n % N);
        o[n] = qkv[(size_t)t * 3 * E + 2 * (size_t)E + (size_t)h0 * HD + d];
    }
}
// rows of scores to weights that add up to 1
__global__ void k_vsoftmax(float* s, int rows, int N) {
    const int lane = threadIdx.x & 31;
    for (int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); r < rows; r += gridDim.x * (blockDim.x >> 5)) {
        float* p = s + (size_t)r * N;
        float mx = -INFINITY;
        for (int i = lane; i < N; i += 32) mx = fmaxf(mx, p[i]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        float sum = 0;
        for (int i = lane; i < N; i += 32) sum += p[i] = expf(p[i] - mx);
        sum = wsumf(sum);
        for (int i = lane; i < N; i += 32) p[i] /= sum;
    }
}
__global__ void k_vadd(float* __restrict__ x, const float* __restrict__ y, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) x[i] += y[i];
}
__global__ void k_vgelu(float* x, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
    }
}

size_t width(int type) { return type == 0 ? 4 : 2; }
size_t bytes(const VisTensor& t) { return t.n * width(t.type); }
size_t up(size_t n) { return (n + 255) / 256 * 256; }

void gemm(int type, const float* X, size_t ldx, size_t xz, const void* W, size_t ldw, size_t wz, float* Y, size_t ldy, size_t yz, const float* B, float scale,
          int T, int M, int K, int Z, cudaStream_t st) {
    const dim3 g((M + 127) / 128, (T + 127) / 128, Z);
    if (type == 0) k_vgemm<0><<<g, 256, 0, st>>>(X, ldx, xz, W, ldw, wz, Y, ldy, yz, B, scale, T, M, K);
    else if (type == 1) k_vgemm<1><<<g, 256, 0, st>>>(X, ldx, xz, W, ldw, wz, Y, ldy, yz, B, scale, T, M, K);
    else k_vgemm<30><<<g, 256, 0, st>>>(X, ldx, xz, W, ldw, wz, Y, ldy, yz, B, scale, T, M, K);
}

// Weights on their way to the card: copied from the file's pages into pinned memory by this thread, and from there by the card on a stream of
// its own, while it computes on the other one. Two halves of pinned memory take turns.
struct Feeder {
    static constexpr size_t HALF = (size_t)16 << 20;
    uint8_t* pin = nullptr;
    cudaStream_t st = nullptr;
    cudaEvent_t done[2] = {nullptr, nullptr};
    int dev = -1, at = 0;
    void open() {
        int d;
        CK(cudaGetDevice(&d));
        if (d != dev) {
            close();
            CK(cudaStreamCreate(&st));
            for (auto& e : done) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
            dev = d;
        }
        if (!pin) CK(cudaHostAlloc((void**)&pin, 2 * HALF, cudaHostAllocWriteCombined | cudaHostAllocPortable));  // one for all cards
    }
    void close() {
        if (st) cudaStreamDestroy(st);
        for (auto& e : done)
            if (e) cudaEventDestroy(e), e = nullptr;
        st = nullptr, dev = -1;
    }
    void send(void* to, const void* from, size_t n) {
        for (size_t o = 0; o < n; o += HALF) {
            const size_t k = std::min(HALF, n - o);
            CK(cudaEventSynchronize(done[at]));  // the half's last copy
            memcpy(pin + at * HALF, (const uint8_t*)from + o, k);
            CK(cudaMemcpyAsync((uint8_t*)to + o, pin + at * HALF, k, cudaMemcpyHostToDevice, st));
            CK(cudaEventRecord(done[at], st));
            at ^= 1;
        }
    }
};

struct Room {  // the lent pieces, handed out from the smallest that has room
    struct Piece { uint8_t* p; size_t n, used; };
    std::vector<Piece> v;
    explicit Room(const VisLent* l) {
        for (int i = 0; i < 4; ++i) v.push_back({(uint8_t*)l[i].p, l[i].n / 256 * 256, 0});
        std::sort(v.begin(), v.end(), [](const Piece& a, const Piece& b) { return a.n < b.n; });
    }
    void* get(size_t n) {
        for (auto& x : v)
            if (x.n - x.used >= up(n)) {
                uint8_t* r = x.p + x.used;
                x.used += up(n);
                return r;
            }
        return nullptr;
    }
    size_t largest() const {
        size_t m = 0;
        for (auto& x : v) m = std::max(m, x.n - x.used);
        return m;
    }
};
struct Layout {
    float *x, *h, *qkv, *c, *s, *turn, *ff, *score;
    uint8_t* w[2];
    int ff_rows = 0, score_rows = 0;
    float *mh, *m0, *mo;  // the merger's: after the blocks, over the same memory
    uint8_t *mw, *mb;
    bool ok = false;
};
size_t block_bytes(const VisBlock& b) {
    size_t s = 0;
    for (const VisTensor* t : {&b.ln1_w, &b.ln1_b, &b.qkv_w, &b.qkv_b, &b.out_w, &b.out_b, &b.ln2_w, &b.ln2_b, &b.up_w, &b.up_b, &b.down_w, &b.down_b}) s += up(bytes(*t));
    return s;
}
Layout layout(const VisJob& j, const VisLent* l, int buffers) {
    Layout L{};
    const size_t N = j.N, E = j.E, HD = E / j.n_head, M = N / 4, EW = 4 * E;
    size_t wb = 0;
    for (const VisBlock& b : *j.blk) wb = std::max(wb, block_bytes(b));
    wb = std::max(wb, up(bytes(j.pb)) + up(bytes(j.pw0)) + (j.pw1.data ? up(bytes(j.pw1)) : 0));
    Room r(l);
    L.qkv = (float*)r.get(N * 3 * E * 4);
    L.w[0] = (uint8_t*)r.get(wb);
    L.w[1] = buffers == 2 ? (uint8_t*)r.get(wb) : L.w[0];
    L.x = (float*)r.get(N * E * 4);
    L.h = (float*)r.get(N * E * 4);
    L.c = (float*)r.get(N * (HD / 2) * 4);
    L.s = (float*)r.get(N * (HD / 2) * 4);
    L.turn = (float*)r.get(N * 4 * HD * 4);
    if (!L.qkv || !L.w[0] || !L.w[1] || !L.x || !L.h || !L.c || !L.s || !L.turn) return L;
    // what is left: the FFN's hidden rows and the attention scores, as many rows at once as there is room for
    size_t big = r.largest();
    L.ff_rows = (int)std::min(N, big / 2 / (j.n_ff * 4) / 128 * 128);
    if (L.ff_rows < 128 && (size_t)L.ff_rows < N) return L;
    L.ff = (float*)r.get((size_t)L.ff_rows * j.n_ff * 4);
    big = r.largest();
    L.score_rows = (int)std::min(N, big / (4 * N * 4) / 128 * 128);
    if (L.score_rows < 128 && (size_t)L.score_rows < N) return L;
    L.score = (float*)r.get((size_t)L.score_rows * 4 * N * 4);
    // the merger starts from x alone, so everything else may be used again
    Room q(l);
    for (auto& p : q.v)
        if ((uint8_t*)L.x >= p.p && (uint8_t*)L.x < p.p + p.n) p.used = (size_t)((uint8_t*)L.x - p.p) + up(N * E * 4);  // (what lies before x in its piece is given up)
    L.mw = (uint8_t*)q.get(std::max(bytes(j.mm0_w), bytes(j.mm2_w)));
    L.mb = (uint8_t*)q.get(up(EW * 4) * 4);
    L.mh = (float*)q.get(N * E * 4);
    L.m0 = (float*)q.get(M * EW * 4);
    L.mo = (float*)q.get(M * j.proj * 4);
    L.ok = L.ff && L.score && L.mw && L.mb && L.mh && L.m0 && L.mo;
    return L;
}
// two buffers for the blocks' weights, so that one arrives while the other is used; one where a small prompt step lends too little
Layout layout(const VisJob& j, const VisLent* l) {
    const Layout two = layout(j, l, 2);
    return two.ok ? two : layout(j, l, 1);
}
std::mutex g_mu;  // one image at a time; the feeder is shared by the cards
Feeder g_feed;
}  // namespace

bool vision_gpu_fits(const VisJob& j, const VisLent* lent) {
    if (j.N < 4 || j.N % 4 || j.E % 32 || j.E % j.n_head || j.n_head % 4 || (j.E / j.n_head) % 4 || j.n_ff % 4 || j.K % 4 || j.proj % 4) return false;
    auto known = [](const VisTensor& t) { return t.type == 0 || t.type == 1 || t.type == 30; };
    auto plain = [](const VisTensor& t) { return t.type == 0; };  // norms and biases
    for (const VisBlock& b : *j.blk)
        if (!known(b.qkv_w) || !known(b.out_w) || !known(b.up_w) || !known(b.down_w) || !plain(b.ln1_w) || !plain(b.ln1_b) || !plain(b.qkv_b) || !plain(b.out_b) ||
            !plain(b.ln2_w) || !plain(b.ln2_b) || !plain(b.up_b) || !plain(b.down_b))
            return false;
    if (j.K > 3 * j.E || !known(j.pw0) || (j.pw1.data && !known(j.pw1)) || !plain(j.pb)) return false;
    if (!known(j.mm0_w) || !known(j.mm2_w) || !plain(j.mm0_b) || !plain(j.mm2_b) || !plain(j.post_w) || !plain(j.post_b)) return false;
    return layout(j, lent).ok;
}

void vision_gpu_run(const VisJob& j, const VisLent* lent) {
    std::lock_guard<std::mutex> lock(g_mu);
    const Layout L = layout(j, lent);
    if (!L.ok) throw std::runtime_error("vision: the card's lent memory is too small for this image");
    const int N = j.N, E = j.E, HD = E / j.n_head, F = j.n_ff, M = N / 4, EW = 4 * E;
    g_feed.open();
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    struct Close { cudaStream_t s; cudaEvent_t a[2], f[2]; ~Close() { cudaStreamSynchronize(s); cudaStreamDestroy(s); for (auto e : a) cudaEventDestroy(e); for (auto e : f) cudaEventDestroy(e); } } ev{st, {}, {}};
    for (auto& e : ev.a) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));  // a buffer's weights have arrived
    for (auto& e : ev.f) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));  // its block is computed
    CK(cudaMemcpyAsync(L.x, j.pos, (size_t)N * E * 4, cudaMemcpyHostToDevice, st));
    // the patches, [N][K] with K < 3 E, in the place of q, k and v
    CK(cudaMemcpyAsync(L.qkv, j.patches, (size_t)N * j.K * 4, cudaMemcpyHostToDevice, st));
    g_feed.send(L.w[0], j.pb.data, bytes(j.pb));
    g_feed.send(L.w[0] + up(bytes(j.pb)), j.pw0.data, bytes(j.pw0));
    if (j.pw1.data) g_feed.send(L.w[1] == L.w[0] ? L.w[0] + up(bytes(j.pb)) + up(bytes(j.pw0)) : L.w[1], j.pw1.data, bytes(j.pw1));
    CK(cudaEventRecord(ev.a[0], g_feed.st));
    CK(cudaStreamWaitEvent(st, ev.a[0], 0));
    CK(cudaMemcpyAsync(L.c, j.cosv, (size_t)N * (HD / 2) * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(L.s, j.sinv, (size_t)N * (HD / 2) * 4, cudaMemcpyHostToDevice, st));
    const auto el = [&](size_t n, int per) { return (int)std::min<size_t>((n + per - 1) / per, 2048); };
    const float scale = 1.f / sqrtf((float)HD);
    for (int c = 0; c < (j.pw1.data ? 2 : 1); ++c) {
        const VisTensor& w = c ? j.pw1 : j.pw0;
        gemm(w.type, L.qkv, j.K, 0, L.w[0] == L.w[1] || !c ? L.w[0] + up(bytes(j.pb)) + (c ? up(bytes(j.pw0)) : 0) : L.w[1], j.K, 0, L.h, E, 0, c ? nullptr : (const float*)L.w[0], 1.f, N, E, j.K, 1, st);
        k_vadd<<<el((size_t)N * E, 256), 256, 0, st>>>(L.x, L.h, (size_t)N * E);
    }
    for (auto& e : ev.f) CK(cudaEventRecord(e, st));
    for (size_t il = 0; il < j.blk->size(); ++il) {
        const VisBlock& b = (*j.blk)[il];
        const int k = L.w[1] == L.w[0] ? 0 : il & 1;
        CK(cudaStreamWaitEvent(g_feed.st, ev.f[k], 0));  // the block that used this buffer is done
        const VisTensor* ts[12] = {&b.ln1_w, &b.ln1_b, &b.qkv_w, &b.qkv_b, &b.out_w, &b.out_b, &b.ln2_w, &b.ln2_b, &b.up_w, &b.up_b, &b.down_w, &b.down_b};
        uint8_t* at[12];
        size_t o = 0;
        for (int i = 0; i < 12; ++i) {
            at[i] = L.w[k] + o;
            g_feed.send(at[i], ts[i]->data, bytes(*ts[i]));
            o += up(bytes(*ts[i]));
        }
        CK(cudaEventRecord(ev.a[k], g_feed.st));
        CK(cudaStreamWaitEvent(st, ev.a[k], 0));
        auto f = [&](int i) { return (const float*)at[i]; };
        k_vnorm<<<el(N, 8), 256, 0, st>>>(L.x, f(0), f(1), L.h, N, E, j.eps);
        gemm(b.qkv_w.type, L.h, E, 0, at[2], E, 0, L.qkv, 3 * E, 0, f(3), 1.f, N, 3 * E, E, 1, st);
        k_vrope<<<el((size_t)N * E, 256), 256, 0, st>>>(L.qkv, L.c, L.s, N, E, HD);
        for (int h0 = 0; h0 < j.n_head; h0 += 4) {  // four heads at a time
            k_vturn<<<el((size_t)N * 4 * HD, 256), 256, 0, st>>>(L.qkv, L.turn, h0, N, E, HD);
            for (int r = 0; r < N; r += L.score_rows) {
                const int n = std::min(L.score_rows, N - r);
                gemm(0, L.qkv + (size_t)r * 3 * E + (size_t)h0 * HD, 3 * E, HD, L.qkv + E + (size_t)h0 * HD, 3 * E, HD, L.score, N, (size_t)L.score_rows * N, nullptr, scale,
                     n, N, HD, 4, st);
                for (int q = 0; q < 4; ++q) k_vsoftmax<<<el(n, 8), 256, 0, st>>>(L.score + (size_t)q * L.score_rows * N, n, N);
                gemm(0, L.score, N, (size_t)L.score_rows * N, L.turn, N, (size_t)HD * N, L.h + (size_t)r * E + (size_t)h0 * HD, E, HD, nullptr, 1.f, n, HD, N, 4, st);
            }
        }
        // the output matrix writes over q, k and v, which are done
        gemm(b.out_w.type, L.h, E, 0, at[4], E, 0, L.qkv, E, 0, f(5), 1.f, N, E, E, 1, st);
        k_vadd<<<el((size_t)N * E, 256), 256, 0, st>>>(L.x, L.qkv, (size_t)N * E);
        k_vnorm<<<el(N, 8), 256, 0, st>>>(L.x, f(6), f(7), L.h, N, E, j.eps);
        for (int r = 0; r < N; r += L.ff_rows) {
            const int n = std::min(L.ff_rows, N - r);
            gemm(b.up_w.type, L.h + (size_t)r * E, E, 0, at[8], E, 0, L.ff, F, 0, f(9), 1.f, n, F, E, 1, st);
            k_vgelu<<<el((size_t)n * F, 256), 256, 0, st>>>(L.ff, (size_t)n * F);
            gemm(b.down_w.type, L.ff, F, 0, at[10], F, 0, L.qkv + (size_t)r * E, E, 0, f(11), 1.f, n, E, F, 1, st);
        }
        k_vadd<<<el((size_t)N * E, 256), 256, 0, st>>>(L.x, L.qkv, (size_t)N * E);
        CK(cudaEventRecord(ev.f[k], st));
    }
    // the merger: four patches in a row are one token
    auto wait = [&] {  // its weights, after everything before has left the memory they go to
        CK(cudaStreamSynchronize(st));
    };
    wait();
    uint8_t* mb = L.mb;
    const size_t part = up((size_t)EW * 4);
    g_feed.send(mb, j.post_w.data, bytes(j.post_w));
    g_feed.send(mb + part, j.post_b.data, bytes(j.post_b));
    g_feed.send(mb + 2 * part, j.mm0_b.data, bytes(j.mm0_b));
    g_feed.send(mb + 3 * part, j.mm2_b.data, bytes(j.mm2_b));
    g_feed.send(L.mw, j.mm0_w.data, bytes(j.mm0_w));
    CK(cudaStreamSynchronize(g_feed.st));
    k_vnorm<<<el(N, 8), 256, 0, st>>>(L.x, (float*)mb, (float*)(mb + part), L.mh, N, E, j.eps);
    gemm(j.mm0_w.type, L.mh, EW, 0, L.mw, EW, 0, L.m0, EW, 0, (float*)(mb + 2 * part), 1.f, M, EW, EW, 1, st);
    k_vgelu<<<el((size_t)M * EW, 256), 256, 0, st>>>(L.m0, (size_t)M * EW);
    wait();
    g_feed.send(L.mw, j.mm2_w.data, bytes(j.mm2_w));
    CK(cudaStreamSynchronize(g_feed.st));
    gemm(j.mm2_w.type, L.m0, EW, 0, L.mw, EW, 0, L.mo, j.proj, 0, (float*)(mb + 3 * part), 1.f, M, j.proj, EW, 1, st);
    CK(cudaMemcpyAsync(j.out, L.mo, (size_t)M * j.proj * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
}

}  // namespace neo
