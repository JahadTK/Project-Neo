// Project Neo: K/V streaming kernels (see kvs.h).
#include <stdexcept>
#include "kvs.h"
#include "bscan.cuh"
#include "pkfmt.h"
#include "util.h"

#include <algorithm>

namespace neo {
namespace {

__global__ void k_kvs_out(KVView kv, int b0, int b1) {
    for (int b = b0 + blockIdx.x; b < b1; b += gridDim.x) {
        const size_t r = (size_t)((4 * b) % kv.ring) * (kv.half / 4);
        const int HW = kv.half / 16;  // 16-byte words of a block's K (or V)
        const uint4 *k = (const uint4*)((const uint8_t*)kv.k + r), *v = (const uint4*)((const uint8_t*)kv.v + r);
        uint4* d = (uint4*)kvs_host(kv, b);
        for (int i = threadIdx.x; i < HW; i += blockDim.x) d[i] = k[i];
        for (int i = threadIdx.x; i < HW; i += blockDim.x) d[HW + i] = v[i];
    }
}

__global__ void k_kvs_in(KVView kv, int b0, int b1) {
    for (int b = b0 + blockIdx.x; b < b1; b += gridDim.x) {
        const size_t r = (size_t)((4 * b) % kv.ring) * (kv.half / 4);
        const int HW = kv.half / 16;  // 16-byte words of a block's K (or V)
        uint4 *k = (uint4*)((uint8_t*)kv.k + r), *v = (uint4*)((uint8_t*)kv.v + r);
        const uint4* h = (const uint4*)kvs_host(kv, b);
        for (int i = threadIdx.x; i < 2 * HW; i += blockDim.x) {
            const uint4 x = h[i];
            if (i < HW) k[i] = x;
            else v[i - HW] = x;
        }
    }
}
__global__ void k_kvs_keys(uint8_t* pk, size_t kst, uint8_t* const* __restrict__ pages, size_t koff, int b0, int b1, int bits, int out) {
    const int kb = (int)pk_key_bytes(bits);
    for (int b = b0 + blockIdx.x; b < b1; b += gridDim.x) {
        uint8_t *g = pk + (size_t)(b >> 10) * kst, *p = pages[b >> 10] + koff;  // the block's group, here and there
        if ((int)threadIdx.x < kb / 16) {
            const size_t o = (size_t)(b & 1023) * kb + threadIdx.x * 16;
            if (out) *(uint4*)(p + o) = *(const uint4*)(g + o);
            else *(uint4*)(g + o) = *(const uint4*)(p + o);
        }
        if (bits == 8 && threadIdx.x == 0) {
            const size_t o = PK_SCALES + (size_t)(b & 1023) * 4;
            if (out) *(float*)(p + o) = *(const float*)(g + o);
            else *(float*)(g + o) = *(const float*)(p + o);
        }
    }
}
__global__ void k_kvs_forget(KvsCache c, int b0) {
    for (int s = blockIdx.x * blockDim.x + threadIdx.x; s < c.slots; s += gridDim.x * blockDim.x) {
        const int b = c.blk_of[s];
        if (b < b0) continue;
        c.slot_of[b] = -1;
        c.blk_of[s] = -1;
        c.used[s] = (int)0x80808080;
    }
}

// list: (block, slot) pairs
__global__ void k_kvs_gather(KVView kv, const int* __restrict__ list, const int* __restrict__ n) {
    const int N = *n;
    for (int j = blockIdx.x; j < N; j += gridDim.x) {
        const int b = list[2 * j], s = list[2 * j + 1];
        const uint4* h = (const uint4*)kvs_host(kv, b);
        const bool sg = s & KVS_STAGE;
        const int HW = kv.half / 16;
        const long o = sg ? (long)(s & ~KVS_STAGE) * kv.half : s * kv.cstep;
        uint4 *k = (uint4*)((sg ? kv.sk : kv.ck) + o), *v = (uint4*)((sg ? kv.sv : kv.cv) + o);
        for (int i = threadIdx.x; i < 2 * HW; i += blockDim.x) {
            const uint4 x = h[i];
            if (i < HW) k[i] = x;
            else v[i - HW] = x;
        }
    }
}

// one block of 1024 threads
__global__ void __launch_bounds__(1024) k_kvs_plan(int lo, KvsCache c, const int* __restrict__ cells, const int* __restrict__ ncell,
                                                   int T, int lmax, int top, int* __restrict__ mark, int mark_stamp, int stamp,
                                                   int* __restrict__ list, long long* __restrict__ cnt) {
    const int tid = threadIdx.x;
    __shared__ int hist[256];
    __shared__ int sh_thr, sh_rem;
    int nm = 0, nhit = 0;
    for (int e0 = 0; e0 < T * top; e0 += 1024) {
        const int e = e0 + tid;
        int take = 0, b = -1, hit = 0;
        if (e < T * top && ncell[e / top] >= 0) {
            b = cells[(size_t)(e / top) * lmax + 4 * (e % top)] / 4;
            if (4 * b < lo) {
                const int s = c.slot_of[b];
                if (s >= 0) {
                    c.used[s] = stamp;
                    hit = 1;
                } else {
                    take = atomicExch(&mark[b], mark_stamp) != mark_stamp;
                }
            }
        }
        int tot, th;
        const int o = bscan(take, &tot);
        bscan(hit, &th);
        if (take) list[2 * (nm + o)] = b;
        nm += tot;
        nhit += th;
    }
    __syncthreads();
    int out = 0;
    // victims: the slots with the oldest stamps in a segment of 4,096 that moves on with every step (ages in 256 bins, the last one
    // open-ended), never one used in this step; more segments only if one has too few
    constexpr int SEG = 4096;
    const int nseg = (c.slots + SEG - 1) / SEG;
    for (int k = 0; k < nseg && out < nm; ++k) {
        const int lo_s = (int)(((long)stamp + k) % nseg) * SEG, hi_s = min(c.slots, lo_s + SEG), need = nm - out;
        __syncthreads();
        for (int i = tid; i < 256; i += 1024) hist[i] = 0;
        __syncthreads();
        for (int s = lo_s + tid; s < hi_s; s += 1024) atomicAdd(&hist[min(stamp - c.used[s], 255)], 1);
        __syncthreads();
        if (tid == 0) {
            int cum = 0, a = 255;
            for (; a > 1 && cum + hist[a] < need; --a) cum += hist[a];
            sh_thr = a;
            sh_rem = need - cum;  // slots to take of age a, in slot order
        }
        __syncthreads();
        const int thr = sh_thr, rem = sh_rem;
        __syncthreads();
        int eq_seen = 0;
        for (int s0 = lo_s; s0 < hi_s && out < nm; s0 += 1024) {
            const int s = s0 + tid;
            const int age = s < hi_s ? min(stamp - c.used[s], 255) : 0;
            const int is_eq = age == thr && age > 0;
            int te, tot;
            const int eo = bscan(is_eq, &te);
            const int take = age > thr || (is_eq && eq_seen + eo < rem);
            const int r = out + bscan(take, &tot);
            if (take && r < nm) {
                const int b = list[2 * r], old = c.blk_of[s];
                if (old >= 0) c.slot_of[old] = -1;
                c.blk_of[s] = b;
                c.slot_of[b] = s;
                c.used[s] = stamp;
                list[2 * r + 1] = s;
            }
            out += tot;
            eq_seen += te;
        }
    }
    out = min(out, nm);
    if (tid == 0) {
        *(int*)&cnt[0] = out;
        cnt[1] += out;
        cnt[2] += nm - out;
        cnt[3] += nhit;
    }
}

__global__ void k_kvs_drop(KvsCache c, int s1, int s0) {
    for (int s = s1 + blockIdx.x * blockDim.x + threadIdx.x; s < s0; s += gridDim.x * blockDim.x) {
        const int b = c.blk_of[s];
        if (b >= 0) c.slot_of[b] = -1;
        c.blk_of[s] = -1;
        c.used[s] = (int)0x80808080;
    }
}

// first[b]: the first token of [t1, T) that selects block b
__global__ void k_kvs_first(int lo, const int* __restrict__ cells, int t1, int lmax, int top, int* __restrict__ first) {
    const int t = t1 + blockIdx.x;
    const int* cl = cells + (size_t)t * lmax;
    for (int i = threadIdx.x; i < top; i += blockDim.x) {
        const int b = cl[4 * i] / 4;
        if (4 * b < lo && first[b] > t) atomicMin(&first[b], t);
    }
}

// MT: the most tokens of a step (4,096 on one card; two cards that work as one read up to 6,144)
template <int MT>
__global__ void __launch_bounds__(1024) k_kvs_stage(int lo, KvsCache c, int T, int t1, int cap, const int* __restrict__ first,
                                                    int* __restrict__ stage_of, int* __restrict__ list, int* __restrict__ empties,
                                                    int stamp, int* __restrict__ dn, int* __restrict__ res) {
    static_assert(MT % 1024 == 0, "cleared by 1,024 threads");
    __shared__ int hist[MT];
    __shared__ int sh_t2;
    const int tid = threadIdx.x, nb = lo / 4;
    for (int i = tid; i < MT; i += 1024) hist[i] = 0;
    __syncthreads();
    for (int b = tid; b < nb; b += 1024)
        if (first[b] < T && c.slot_of[b] < 0) atomicAdd(&hist[first[b] - t1], 1);
    __syncthreads();
    if (tid == 0) {
        int t2 = t1, cum = 0;
        while (t2 < T && cum + hist[t2 - t1] <= cap) cum += hist[t2++ - t1];
        sh_t2 = t2;
    }
    __syncthreads();
    const int t2 = sh_t2;
    int ne = 0;
    for (int s0 = 0; s0 < c.slots; s0 += 1024) {
        const int s = s0 + tid, e = s < c.slots && c.blk_of[s] < 0;
        int tot;
        const int o = bscan(e, &tot);
        if (e) empties[ne + o] = s;
        ne += tot;
    }
    __syncthreads();
    int n = 0;
    for (int b0 = 0; b0 < nb; b0 += 1024) {
        const int b = b0 + tid;
        const bool sel = b < nb && first[b] < t2;
        const int s = sel ? c.slot_of[b] : -1;
        const int take = sel && s < 0;
        int tot;
        const int j = n + bscan(take, &tot);
        if (take) {
            int d;
            if (j < ne) {
                d = empties[j];
                c.blk_of[d] = b;
                c.slot_of[b] = d;
                c.used[d] = stamp;
            } else {
                d = (j - ne) | KVS_STAGE;
            }
            stage_of[b] = d;
            list[2 * j] = b;
            list[2 * j + 1] = d;
        } else if (sel) {
            stage_of[b] = s;
        }
        n += tot;
    }
    if (tid == 0) {
        *dn = n;
        res[0] = t2;
        res[1] = n;
    }
}

}  // namespace

void kvs_write_out(const KVView& kv, int b0, int b1, cudaStream_t st) {
    if (b1 > b0) k_kvs_out<<<std::min(b1 - b0, 112), 128, 0, st>>>(kv, b0, b1);
}

void kvs_keys(uint8_t* pk, size_t kst, uint8_t* const* pages, size_t koff, int b0, int b1, bool out, cudaStream_t st) {
    if (b1 > b0) k_kvs_keys<<<std::min(b1 - b0, 448), 32, 0, st>>>(pk, kst, pages, koff, b0, b1, pk_bits(), out ? 1 : 0);
}
void kvs_read_in(const KVView& kv, int b0, int b1, cudaStream_t st) {
    if (b1 > b0) k_kvs_in<<<std::min(b1 - b0, 112), 128, 0, st>>>(kv, b0, b1);
}
void kvs_forget(const KvsCache& c, int b0, cudaStream_t st) { k_kvs_forget<<<(c.slots + 255) / 256, 256, 0, st>>>(c, b0); }

void kvs_drop(const KvsCache& c, int s1, int s0, cudaStream_t st) {
    if (s1 < s0) k_kvs_drop<<<(s0 - s1 + 255) / 256, 256, 0, st>>>(c, s1, s0);
}

void kvs_gather(const KVView& kv, const int* list, const int* n, int nmax, cudaStream_t st) {
    k_kvs_gather<<<std::min(nmax, 112), 128, 0, st>>>(kv, list, n);
}

void kvs_fetch(const KVView& kv, const KvsCache& c, const int* cells, const int* ncell, int T, int lmax, int top, int* mark,
               int mark_stamp, int stamp, int* list, long long* cnt, cudaStream_t st) {
    k_kvs_plan<<<1, 1024, 0, st>>>(kv.lo, c, cells, ncell, T, lmax, top, mark, mark_stamp, stamp, list, cnt);
    kvs_gather(kv, list, (const int*)cnt, 56, st);
}

void kvs_stage_plan(const KVView& kv, const KvsCache& c, const int* cells, int T, int t1, int lmax, int top, int cap, int* first,
                    int* stage_of, int* list, int* empties, int stamp, int* res, cudaStream_t st) {
    const int nb = kv.lo / 4;
    CK(cudaMemsetAsync(first, 0x7f, (size_t)nb * 4, st));
    k_kvs_first<<<T - t1, 128, 0, st>>>(kv.lo, cells, t1, lmax, top, first);
    if (T - t1 > 8192) throw std::runtime_error("K/V streaming: a step of more than 8,192 tokens");
    if (T - t1 > 4096)
        k_kvs_stage<8192><<<1, 1024, 0, st>>>(kv.lo, c, T, t1, cap, first, stage_of, list + 2, empties, stamp, list, res);
    else
        k_kvs_stage<4096><<<1, 1024, 0, st>>>(kv.lo, c, T, t1, cap, first, stage_of, list + 2, empties, stamp, list, res);
    kvs_gather(kv, list + 2, list, 112, st);
}

}  // namespace neo
