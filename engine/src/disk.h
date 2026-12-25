// Project Neo: parked conversations on storage.
//
// Two files per conversation in a folder of the user's choice, readable by the owner only:
//   neo-XXXXXXXX.dat  slots of one page or snapshot each, exactly as they are in RAM (pages.h), at 4 KB boundaries
//   neo-XXXXXXXX.idx  header (format version, fingerprint), tokens, and which slot holds which page or snapshot with its checksum
// The index is written to a temporary name and renamed once the data is on the disk, and new data only ever goes to slots that the
// current index does not name: a crash leaves the old state or the new one. A conversation that grew writes its new pages only.
// A fingerprint or checksum that does not match means the file is ignored and the text read again.
#pragma once
#include "pages.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace neo {

struct DiskSnap {
    int pos = 0, slot = -1;
    bool turn = false;
    uint64_t sum = 0;
};

// what the index file holds
struct DiskConv {
    std::string name;  // path without extension
    std::vector<int> seq;
    int last = -1;
    double used = 0;  // wall clock
    std::vector<int> page_slot;
    std::vector<uint64_t> page_sum;
    std::vector<DiskSnap> snaps;
    int slots = 0;        // slots in the data file, used or not
    size_t bytes = 0;     // size of the data file
    size_t written = 0;   // bytes written for this conversation so far
};

// what to store: slabs of the store, the caller's references go with them
struct DiskJob {
    std::shared_ptr<DiskConv> conv;  // an earlier file of this conversation to go on with, or a new one
    int same_pages = 0;              // its first pages that are still right
    std::vector<int> seq, pages;
    int last = -1;
    double used = 0;
    std::vector<int> snap_pos, snap_slab;
    std::vector<char> snap_turn;
};

class DiskStore {
public:
    // limit: bytes of data files. Loads the index files that are already there and match
    DiskStore(SlabStore& s, const std::string& dir, size_t limit, const std::string& fingerprint, size_t page_bytes, size_t snap_bytes);
    ~DiskStore();  // finishes the queue

    void put(DiskJob&& j);  // returns at once; written in the background. The slabs' references are given up when done
    // page i / snapshot k of a stored conversation into a slab of the store (checked); false: unreadable or wrong
    bool load(const DiskConv& c, const std::vector<int>& pages, const std::vector<int>& page_slabs, int snap, int snap_slab);
    void erase(std::shared_ptr<DiskConv> c);
    void clear();
    // Deletes the conversations that were last used older_s seconds ago or earlier (0: all), also those of other models and settings,
    // but none that anything still holds: one a slot goes on with, one being read back or written. dry: only counts them.
    // only: just these, by the names of their files (neo-XXXXXXXXXXXXXXXX)
    void forget(double older_s, bool dry, long& n, size_t& bytes, const std::set<std::string>* only = nullptr);
    struct Listed { std::string file; int tokens; size_t bytes; double age_s; bool held; };  // tokens 0: another model's or setting's; held: in use
    std::vector<Listed> listed();
    std::vector<int> tokens_of(const std::string& file);
    static std::string file_of(const DiskConv& c) { return c.name.substr(c.name.rfind('/') + 1); }
    void drain();  // until nothing is being written
    size_t pending_bytes();  // of RAM that is given back once written
    // the longest common start of `prompt` with a conversation that is still being written
    size_t pending_match(const std::vector<int>& prompt);

    // stored conversations, least recently used first; hold lock() while using it
    std::vector<std::shared_ptr<DiskConv>> list;
    std::mutex& lock() { return mu_; }

    struct Stats { size_t bytes = 0, written = 0, read = 0; long stored = 0, loaded = 0, evicted = 0, refused = 0, bad = 0; double last_write_s = 0, last_read_s = 0; };
    Stats stats();
    size_t limit() const { return limit_; }
    void set_limit(size_t n);  // what is over it goes at once, the least recently used first

private:
    SlabStore& s_;
    std::string dir_, fp_;
    size_t limit_, page_, snap_;
    std::mutex mu_;
    std::condition_variable cv_, idle_;
    std::deque<DiskJob> q_;
    bool stop_ = false, working_ = false;
    struct Pending { std::vector<int> seq; size_t bytes; };
    std::deque<Pending> pend_;  // the one being written first
    Stats st_;
    std::thread th_;
    void run();
    void write(DiskJob& j);
    bool write_index(const DiskConv& c);
    enum Found { BAD, GOOD, OTHER };  // OTHER: written with another model, engine or setting
    Found read_index(const std::string& name, DiskConv& c);
    std::vector<DiskConv> others_;  // they count against the limit and go first
    void remove_files(const DiskConv& c);
    static bool ours(const std::string& dir, const std::string& file);
    bool room(size_t n, const DiskConv* keep);
    size_t slot_bytes() const { return page_ > snap_ ? page_ : snap_; }
};

uint64_t checksum(const void* p, size_t n);

}  // namespace neo
