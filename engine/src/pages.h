// Project Neo: system memory for conversations.
//
// A conversation's K/V rows and index keys live in pages of 4,096 tokens; a page, once full, never changes, so several conversations
// (and later several cards) can share it. What cannot be rolled back (GDN, PLE, ...) lives in snapshots. Both are fixed-size slabs of
// pinned memory, handed out and counted here. Slabs are named by number, not by address: the store's memory is a shared
// memory file, so another process can map the same slab somewhere else (see SharedView).
//
// Page layout: K/V [1024 blocks][n_attn][KVS_BLOCK], then keys [n_attn][1024 blocks][128 floats].
//
// Who may write: a slab with one reference, by its owner. A shared slab is read-only; a conversation that goes on inside a shared,
// partly filled page gets its own copy of it first (Model::resume_seq).
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace solo {

constexpr int PAGE_TOKENS = 4096, PAGE_BLOCKS = PAGE_TOKENS / 4;

class SlabStore {
public:
    enum Kind { PAGE = 0, SNAP = 1 };
    virtual ~SlabStore() {}
    // a slab with one reference, or -1: the budget is used up (over = true asks for it all the same: the running conversation needs
    // it) or the system has no memory left
    virtual int get(Kind k, bool over = false) = 0;
    virtual void ref(int id) = 0;
    virtual void unref(int id) = 0;  // the last reference gives the slab back
    virtual int refs(int id) const = 0;
    virtual uint8_t* ptr(int id) const = 0;  // in this process; the same address on the card
    virtual size_t slab_bytes(Kind k) const = 0;
    virtual size_t used() const = 0;    // bytes of slabs with references
    virtual size_t pinned() const = 0;  // bytes pinned, free slabs kept for reuse included
    virtual size_t budget() const = 0;
    virtual void set_budget(size_t b) = 0;
    virtual double pin_seconds() const = 0;
    // Several cards share one store, so the budget is one number for all of them and a worker that needs a slab can only
    // evict its own parked conversations. When that is not enough, the store asks this hook to make room: it must evict
    // parked conversations until `used()` is at most the target, or return false if it cannot. Set once, by the pool.
    virtual void set_reclaim(std::function<bool(size_t target)> f) = 0;
    virtual bool reclaim(size_t target) = 0;  // false: nothing left to give back
};

// One process: a memory file mapped here, pinned slab by slab at first use.
SlabStore* make_local_store(size_t page_bytes, size_t snap_bytes, size_t budget);

size_t mem_available();  // bytes of system memory that can still be used, page cache included

}  // namespace solo
