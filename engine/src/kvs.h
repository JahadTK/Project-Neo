// Project Neo: K/V streaming from system RAM, for contexts whose K/V cache does not fit in VRAM.
//
// Per attention layer, in VRAM: a ring with the newest `ring` tokens and a cache of older blocks (4 tokens, the indexer's unit).
// The caches share one pool with the index keys: keys grow from its start, 4,096 tokens at a time, and the caches of all
// layers shrink at its end. Everything older than the ring also lives in pinned, mapped system memory, in the same int8 bytes, written
// there before the ring overwrites it. GPU kernels read that memory directly at the full speed of the PCIe link, so the GPU
// manages the cache by itself and decode steps need no round trip to the host.
// Only addresses change: the cell lists, their order and all arithmetic are those of the all-in-VRAM path.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace neo {

// K/V bytes of one block (4 tokens x 272) of one head for K, and the same for V. In system memory a block is K of all heads, then V.
// A card has both K/V heads, or one of them (two cards as one, duo.h)
constexpr int KVS_HEAD = 4 * 272;
__host__ __device__ constexpr int kvs_block(int n_kv) { return 2 * n_kv * KVS_HEAD; }
constexpr int KVS_STAGE = 1 << 28;  // slot values: an index into the prompt's staging area instead of the cache

struct KVView {
    void* k = nullptr;
    void* v = nullptr;
    bool int8 = true;
    int half = 2 * KVS_HEAD;     // bytes of a block's K
    // streaming (ring > 0): k / v hold the ring's rows, position p at p % ring
    int ring = 0;
    int lo = 0;                  // cells below lo are no longer in the ring
    const int* slot = nullptr;   // [block]: cache slot, staging slot | KVS_STAGE, or -1 = read it from system memory
    uint8_t *ck = nullptr, *cv = nullptr;  // cache: K and V of slot 0
    long cstep = 0;                        // bytes from one slot to the next
    uint8_t *sk = nullptr, *sv = nullptr;  // staging rows
    // mapped system memory: block b of this layer at pages[b / 1024] + (b % 1024) * hstep + hoff
    const uint8_t* const* pages = nullptr;
    size_t hstep = 0, hoff = 0;
};

__device__ __forceinline__ const uint8_t* kvs_host(const KVView& kv, int b) {
    return kv.pages[b >> 10] + (size_t)(b & 1023) * kv.hstep + kv.hoff;
}

// device state of one layer's block cache
struct KvsCache {
    int* slot_of;  // [blocks] -> slot or -1
    int* blk_of;   // [slots] -> block or -1
    int* used;     // [slots] stamp of the last step that read the slot
    int slots;
};

// ring -> system memory, blocks [b0, b1)
void kvs_write_out(const KVView& kv, int b0, int b1, cudaStream_t st);
// Decode windows (T <= 16): find the selected blocks that are neither in the ring nor cached, give them the least recently used
// slots, fetch them. Blocks that get no slot stay -1 (attention reads them from system memory). cnt[0]: blocks fetched now;
// cnt[1..3]: totals of blocks fetched, left without a slot, and found in the cache.
void kvs_fetch(const KVView& kv, const KvsCache& c, const int* cells, const int* ncell, int T, int lmax, int top, int* mark,
               int mark_stamp, int stamp, int* list, long long* cnt, cudaStream_t st);
// Prompt chunks: stage the older blocks that tokens [t1, t2) select, with the largest t2 whose blocks fit in `cap` staging slots
// (t2 > t1 as long as cap >= top). Free cache slots are filled on the way. res (mapped): t2, blocks fetched. stage_of is
// then the slot table of these tokens' attention. Launches; res is valid after the stream is synchronized.
void kvs_stage_plan(const KVView& kv, const KvsCache& c, const int* cells, int T, int t1, int lmax, int top, int cap, int* first,
                    int* stage_of, int* list, int* empties, int stamp, int* res, cudaStream_t st);
// index keys of blocks [b0, b1) of one layer between the pool (pk, kst: see idx.cu) and the pages (at koff in each)
void kvs_keys(uint8_t* pk, size_t kst, uint8_t* const* pages, size_t koff, int b0, int b1, bool out, cudaStream_t st);
// system memory -> ring, blocks [b0, b1)
void kvs_read_in(const KVView& kv, int b0, int b1, cudaStream_t st);
// forget the cached blocks from b0 on (their tokens are about to change)
void kvs_forget(const KvsCache& c, int b0, cudaStream_t st);
// the cache loses its slots [s1, s0)
void kvs_drop(const KvsCache& c, int s1, int s0, cudaStream_t st);
void kvs_gather(const KVView& kv, const int* list, const int* n, int nmax, cudaStream_t st);

}  // namespace neo
