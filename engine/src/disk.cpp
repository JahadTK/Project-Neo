// Project Neo: parked conversations on storage (see disk.h).
#include "disk.h"
#include "util.h"

#include <algorithm>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <random>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

namespace neo {

uint64_t checksum(const void* p, size_t n) {
    // eight multiply-xor lanes over 64-bit words: every bit of every word changes the result; ~10 GB/s, not meant against attackers
    const uint64_t* w = (const uint64_t*)p;
    uint64_t h[8];
    for (int i = 0; i < 8; ++i) h[i] = 0x9E3779B97F4A7C15ull * (i + 1) ^ n;
    size_t k = 0;
    for (; k + 8 <= n / 8; k += 8)
        for (int i = 0; i < 8; ++i) {
            h[i] = (h[i] ^ w[k + i]) * 0xD6E8FEB86659FD93ull;
            h[i] ^= h[i] >> 32;
        }
    for (; k < n / 8; ++k) h[0] = (h[0] ^ w[k]) * 0xD6E8FEB86659FD93ull, h[0] ^= h[0] >> 32;
    uint64_t r = 0;
    for (int i = 0; i < 8; ++i) r = (r ^ h[i]) * 0xC2B2AE3D27D4EB4Full, r ^= r >> 29;
    return r;
}

namespace {

constexpr char MAGIC[16] = "NEO-CONV 1\n";
double wall() { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); }

bool full_io(int fd, uint8_t* p, size_t n, off_t off, bool out) {
    constexpr size_t STEP = (size_t)8 << 20;
    while (n) {
        const size_t m = std::min(n, STEP);
        const ssize_t r = out ? pwrite(fd, p, m, off) : pread(fd, p, m, off);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return false;
        }
        if (r % 4096 && (size_t)r != n) return false;  // short O_DIRECT transfer
        p += r, n -= (size_t)r, off += r;
    }
    return true;
}

size_t space(const std::string& path) {  // bytes a file takes on the disk
    struct stat s;
    return stat(path.c_str(), &s) ? 0 : (size_t)s.st_blocks * 512;
}

int open_data(const std::string& path, int flags) {
    int fd = open(path.c_str(), flags | O_DIRECT | O_CLOEXEC, 0600);
    if (fd < 0 && errno == EINVAL) fd = open(path.c_str(), flags | O_CLOEXEC, 0600);  // a file system without O_DIRECT
    return fd;
}

template <class T> void put_raw(std::string& b, const T& v) { b.append((const char*)&v, sizeof v); }
template <class T> void put_vec(std::string& b, const std::vector<T>& v) {
    put_raw(b, (uint64_t)v.size());
    b.append((const char*)v.data(), v.size() * sizeof(T));
}
struct Reader {
    const std::string& b;
    size_t at = 0;
    bool ok = true;
    template <class T> void raw(T& v) {
        if (at + sizeof v > b.size()) { ok = false; return; }
        memcpy(&v, b.data() + at, sizeof v);
        at += sizeof v;
    }
    template <class T> void vec(std::vector<T>& v) {
        uint64_t n = 0;
        raw(n);
        if (!ok || n > (b.size() - at) / sizeof(T)) { ok = false; return; }
        v.resize(n);
        memcpy((void*)v.data(), b.data() + at, n * sizeof(T));
        at += n * sizeof(T);
    }
};

}  // namespace

// Whether a file in the folder is one of ours: exactly the names write() gives (neo-, 16 hex digits, .idx, .dat or .tmp), and a plain file.
// The folder is the user's choice, and may hold anything else
bool DiskStore::ours(const std::string& dir, const std::string& n) {
    if (n.size() != 24 || n.compare(0, 4, "neo-")) return false;
    for (int i = 4; i < 20; ++i)
        if (!strchr("0123456789abcdef", n[i])) return false;
    const std::string ext = n.substr(20);
    struct stat sb;
    return (ext == ".idx" || ext == ".dat" || ext == ".tmp") && !lstat((dir + "/" + n).c_str(), &sb) && S_ISREG(sb.st_mode);
}

DiskStore::DiskStore(SlabStore& s, const std::string& dir, size_t limit, const std::string& fp, size_t page_bytes, size_t snap_bytes)
    : s_(s), dir_(dir), fp_(fp), limit_(limit), page_(page_bytes), snap_(snap_bytes) {
    struct stat sb;
    if (stat(dir.c_str(), &sb) && mkdir(dir.c_str(), 0700)) throw std::runtime_error(fmt("conversation folder %s: cannot be made", dir.c_str()));
    if (stat(dir.c_str(), &sb) || !S_ISDIR(sb.st_mode) || access(dir.c_str(), W_OK | X_OK))
        throw std::runtime_error(fmt("conversation folder %s: not a folder this user can write to", dir.c_str()));
    // what an earlier run left
    DIR* d = opendir(dir.c_str());
    std::vector<std::string> idx, dat;
    for (dirent* e; d && (e = readdir(d));) {
        const std::string n = e->d_name;
        if (!ours(dir, n)) continue;
        const std::string ext = n.substr(n.size() - 4), base = dir + "/" + n.substr(0, n.size() - 4);
        if (ext == ".idx") idx.push_back(base);
        else if (ext == ".dat") dat.push_back(base);
        else if (ext == ".tmp") unlink((dir + "/" + n).c_str());
    }
    if (d) closedir(d);
    int bad = 0;
    for (auto& b : idx) {
        auto c = std::make_shared<DiskConv>();
        const Found f = read_index(b, *c);
        if (f == BAD) {
            remove_files(*c);
            ++bad;
            continue;
        }
        st_.bytes += c->bytes;
        if (f == GOOD) list.push_back(c);
        else others_.push_back(*c);  // it may be right for another server
    }
    for (auto& b : dat)
        if (std::find(idx.begin(), idx.end(), b) == idx.end()) unlink((b + ".dat").c_str());  // never finished
    std::sort(list.begin(), list.end(), [](auto& x, auto& y) { return x->used < y->used; });
    const int other = (int)others_.size();
    if (bad) fprintf(stderr, "neo: %d damaged conversation files deleted in %s%c", bad, dir.c_str(), 10);
    if (!list.empty() || other)
        fprintf(stderr, "neo: %zu parked conversations (%.1f GB) found in %s%s%c", list.size(), st_.bytes / 1e9, dir.c_str(),
                other ? fmt("; %d others do not fit this model or these settings and are ignored", other).c_str() : "", 10);
    room(0, nullptr);
    th_ = std::thread([this] { run(); });
}

DiskStore::~DiskStore() {
    {
        std::lock_guard<std::mutex> l(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (th_.joinable()) th_.join();
}

void DiskStore::run() {
    std::unique_lock<std::mutex> l(mu_);
    for (;;) {
        cv_.wait(l, [&] { return stop_ || !q_.empty(); });
        if (q_.empty()) return;
        DiskJob j = std::move(q_.front());
        q_.pop_front();
        working_ = true;
        l.unlock();
        write(j);
        l.lock();
        for (int id : j.pages) s_.unref(id);
        for (int id : j.snap_slab) s_.unref(id);
        working_ = false;
        pend_.pop_front();
        idle_.notify_all();
    }
}

void DiskStore::put(DiskJob&& j) {
    {
        size_t b = 0;
        for (int id : j.pages) b += s_.refs(id) == 1 ? page_ : 0;
        for (int id : j.snap_slab) b += s_.refs(id) == 1 ? snap_ : 0;
        std::lock_guard<std::mutex> l(mu_);
        pend_.push_back({j.seq, b});
        q_.push_back(std::move(j));
    }
    cv_.notify_all();
}

void DiskStore::drain() {
    std::unique_lock<std::mutex> l(mu_);
    idle_.wait(l, [&] { return q_.empty() && !working_; });
}
size_t DiskStore::pending_bytes() {
    std::lock_guard<std::mutex> l(mu_);
    size_t n = 0;
    for (auto& p : pend_) n += p.bytes;
    return n;
}
size_t DiskStore::pending_match(const std::vector<int>& q) {
    std::lock_guard<std::mutex> l(mu_);
    size_t best = 0;
    for (auto& p : pend_) {
        size_t n = 0;
        while (n < q.size() && n < p.seq.size() && q[n] == p.seq[n]) ++n;
        best = std::max(best, n);
    }
    return best;
}
DiskStore::Stats DiskStore::stats() {
    std::lock_guard<std::mutex> l(mu_);
    return st_;
}

void DiskStore::remove_files(const DiskConv& c) {
    unlink((c.name + ".idx").c_str());
    unlink((c.name + ".dat").c_str());
}

// caller holds mu_. Makes room for n more bytes under the limit: the least recently used ones go
bool DiskStore::room(size_t n, const DiskConv* keep) {
    if (n > limit_) return false;
    for (; st_.bytes + n > limit_ && !others_.empty(); others_.pop_back()) {
        st_.bytes -= std::min(st_.bytes, others_.back().bytes);
        st_.evicted++;
        remove_files(others_.back());
    }
    for (size_t i = 0; st_.bytes + n > limit_ && i < list.size();) {
        if (list[i].get() == keep) {
            ++i;
            continue;
        }
        st_.bytes -= std::min(st_.bytes, list[i]->bytes);
        st_.evicted++;
        remove_files(*list[i]);
        list.erase(list.begin() + i);
    }
    return st_.bytes + n <= limit_;
}

void DiskStore::set_limit(size_t n) {
    std::lock_guard<std::mutex> l(mu_);
    limit_ = n;
    room(0, nullptr);
}

void DiskStore::write(DiskJob& j) {
    const double t0 = now_s();
    if (j.conv && access((j.conv->name + ".idx").c_str(), F_OK)) j.conv.reset(), j.same_pages = 0;  // its files are gone (forget, room): all of it again
    const bool fresh = !j.conv;
    auto c = fresh ? std::make_shared<DiskConv>() : std::make_shared<DiskConv>(*j.conv);
    if (fresh) {
        std::random_device rd;
        c->name = fmt("%s/neo-%08x%08x", dir_.c_str(), rd(), rd());
    }
    const size_t SB = slot_bytes();
    // slots the current index names must stay as they are until the new index is in place
    std::vector<char> taken(c->slots, 0);
    for (int s : c->page_slot) taken[s] = 1;
    for (auto& s : c->snaps) taken[s.slot] = 1;
    const int same = std::min<int>({j.same_pages, (int)c->page_slot.size(), (int)j.pages.size()});
    size_t need = 0;
    struct W { int slab, slot; size_t n; int page, pos; uint64_t sum; };  // page >= 0: that page; else the snapshot at pos
    std::vector<W> todo;
    int next = 0;
    auto slot = [&](size_t n) {
        while (next < (int)taken.size() && taken[next]) ++next;
        if (next == (int)taken.size()) taken.push_back(0), need += n;  // a page leaves a hole in its slot, which takes no space
        taken[next] = 1;
        return next;
    };
    std::vector<int> ps(c->page_slot.begin(), c->page_slot.begin() + same);
    std::vector<uint64_t> sums(c->page_sum.begin(), c->page_sum.begin() + same);
    ps.resize(j.pages.size());
    sums.resize(j.pages.size());
    for (size_t i = same; i < j.pages.size(); ++i) {
        ps[i] = slot(page_);
        todo.push_back({j.pages[i], ps[i], page_, (int)i, 0, 0});
    }
    std::vector<DiskSnap> sn(j.snap_pos.size());
    for (size_t i = 0; i < sn.size(); ++i) {
        sn[i].pos = j.snap_pos[i];
        sn[i].turn = j.snap_turn[i];
        // a snapshot that is stored already: same position inside the pages that did not change
        for (auto& o : c->snaps)
            if (o.pos == sn[i].pos && o.pos <= same * PAGE_TOKENS) sn[i] = o;
        if (sn[i].slot >= 0) continue;
        sn[i].slot = slot(snap_);
        todo.push_back({j.snap_slab[i], sn[i].slot, snap_, -1, sn[i].pos, 0});
    }
    // stored snapshots further back that were not brought into RAM stay: all of the grid, and prompt ends up to three in all
    int turns = 0;
    for (auto& x : sn) turns += x.turn;
    for (size_t i = c->snaps.size(); i-- > 0;) {
        const DiskSnap& o = c->snaps[i];
        bool have = o.pos > same * PAGE_TOKENS || (o.turn && turns >= 3);
        for (auto& x : sn) have |= x.pos == o.pos;
        if (have) continue;
        turns += o.turn;
        sn.push_back(o);
    }
    std::sort(sn.begin(), sn.end(), [](const DiskSnap& x, const DiskSnap& y) { return x.pos < y.pos; });
    struct statvfs vf;
    const size_t spare = statvfs(dir_.c_str(), &vf) ? 0 : (size_t)vf.f_bavail * vf.f_frsize;
    // kept free on that drive: NEO_PARK_DISK_FREE_GB, else 5 GB or a twentieth of it, whichever is more
    const int fg = env_int("NEO_PARK_DISK_FREE_GB", -1);
    const size_t floor = fg >= 0 ? (size_t)fg * 1000000000 : statvfs(dir_.c_str(), &vf) ? 0 : std::max<size_t>((size_t)5 << 30, (size_t)vf.f_blocks * vf.f_frsize / 20);
    bool ok;
    {
        std::lock_guard<std::mutex> l(mu_);
        ok = room(need, j.conv.get());
        if (ok && spare < need + floor) {
            fprintf(stderr, "neo: a conversation of %zu tokens is not stored: only %.1f GB is free in %s (%.1f GB is kept free)%c", j.seq.size(),
                    spare / 1e9, dir_.c_str(), floor / 1e9, 10);
            ok = false;
        }
        if (ok) st_.bytes += need;
        else st_.refused++;
    }
    size_t wrote = 0;
    if (ok) {
        const int fd = open_data(c->name + ".dat", O_RDWR | O_CREAT);
        ok = fd >= 0;
        for (auto& w : todo) {
            if (!ok) break;
            uint8_t* p = s_.ptr(w.slab);
            const size_t n = (w.n + 4095) / 4096 * 4096;
            w.sum = checksum(p, w.n);
            if (w.page >= 0) sums[w.page] = w.sum;
            else
                for (auto& x : sn)
                    if (x.pos == w.pos) x.sum = w.sum;
            ok = full_io(fd, p, n, (off_t)w.slot * (off_t)SB, true);
            wrote += n;
        }
        if (ok && taken.size() > (size_t)c->slots) ok = ftruncate(fd, (off_t)taken.size() * (off_t)SB) == 0;
        if (ok) ok = fdatasync(fd) == 0;
        if (fd >= 0) close(fd);
    }
    if (ok) {
        c->seq.swap(j.seq);
        c->last = j.last;
        c->used = j.used > 0 ? j.used : wall();
        c->page_slot.swap(ps);
        c->page_sum.swap(sums);
        c->snaps.swap(sn);
        c->slots = (int)taken.size();
        c->bytes = space(c->name + ".dat");
        c->written += wrote;
        ok = write_index(*c);
    }
    std::lock_guard<std::mutex> l(mu_);
    if (ok) st_.bytes += c->bytes - (j.conv ? j.conv->bytes : 0) - need;  // the estimate, put right
    st_.written += wrote;
    st_.last_write_s = now_s() - t0;
    // the earlier entry of the same file goes in any case; on failure its files too (they may be half replaced)
    for (size_t i = 0; i < list.size(); ++i)
        if (list[i]->name == c->name) {
            list.erase(list.begin() + i);
            break;
        }
    if (ok) {
        list.push_back(c);
        st_.stored++;
        fprintf(stderr, "neo: conversation of %zu tokens stored: %.2f GB written in %.1f s (%.1f of %.1f GB used)%c", c->seq.size(), wrote / 1e9,
                st_.last_write_s, st_.bytes / 1e9, limit_ / 1e9, 10);
    } else {
        if (need || wrote) st_.bytes -= std::min(st_.bytes, j.conv ? j.conv->bytes + (wrote ? need : 0) : need);
        if (wrote || !fresh) remove_files(*c);
        else unlink((c->name + ".dat").c_str());
        if (wrote) fprintf(stderr, "neo: storing a conversation failed (%s); it will be read again if it comes back%c", strerror(errno), 10);
    }
}

bool DiskStore::write_index(const DiskConv& c) {
    std::string b(MAGIC, sizeof MAGIC);
    put_vec(b, std::vector<char>(fp_.begin(), fp_.end()));
    put_raw(b, (uint64_t)page_);
    put_raw(b, (uint64_t)snap_);
    put_vec(b, c.seq);
    put_raw(b, c.last);
    put_raw(b, c.used);
    put_vec(b, c.page_slot);
    put_vec(b, c.page_sum);
    put_vec(b, c.snaps);
    put_raw(b, c.slots);
    put_raw(b, (uint64_t)c.written);
    b.resize((b.size() + 7) / 8 * 8);
    const uint64_t s = checksum(b.data(), b.size());
    put_raw(b, s);
    const std::string t = c.name + ".tmp";
    const int fd = open(t.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) return false;
    size_t at = 0;
    bool ok = true;
    while (ok && at < b.size()) {
        const ssize_t r = ::write(fd, b.data() + at, b.size() - at);
        if (r <= 0) ok = false;
        else at += (size_t)r;
    }
    ok = ok && fdatasync(fd) == 0;
    close(fd);
    if (!ok || rename(t.c_str(), (c.name + ".idx").c_str())) {
        unlink(t.c_str());
        return false;
    }
    return true;
}

DiskStore::Found DiskStore::read_index(const std::string& name, DiskConv& c) {
    c.name = name;
    const int fd = open((name + ".idx").c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return BAD;
    struct stat sb;
    std::string b;
    if (!fstat(fd, &sb) && sb.st_size > (off_t)sizeof MAGIC + 16 && sb.st_size < ((off_t)1 << 30)) b.resize((size_t)sb.st_size);
    const bool got = !b.empty() && pread(fd, &b[0], b.size(), 0) == (ssize_t)b.size();
    close(fd);
    if (!got || b.size() % 8 || memcmp(b.data(), MAGIC, sizeof MAGIC)) return BAD;
    uint64_t s;
    memcpy(&s, b.data() + b.size() - 8, 8);
    if (checksum(b.data(), b.size() - 8) != s) return BAD;
    Reader r{b, sizeof MAGIC};
    std::vector<char> fp;
    uint64_t pg = 0, sn = 0, wr = 0;
    r.vec(fp);
    r.raw(pg);
    r.raw(sn);
    if (!r.ok) return BAD;
    if (std::string(fp.begin(), fp.end()) != fp_ || pg != page_ || sn != snap_) {
        c.bytes = space(name + ".dat");
        c.used = (double)sb.st_mtime;
        return OTHER;
    }
    r.vec(c.seq);
    r.raw(c.last);
    r.raw(c.used);
    c.used = std::max(c.used, (double)sb.st_mtime);  // read back since (load)
    r.vec(c.page_slot);
    r.vec(c.page_sum);
    r.vec(c.snaps);
    r.raw(c.slots);
    r.raw(wr);
    c.written = wr;
    c.bytes = space(name + ".dat");
    struct stat ds;
    if (!r.ok || c.page_slot.size() != c.page_sum.size() || c.page_slot.size() < (c.seq.size() + PAGE_TOKENS - 1) / PAGE_TOKENS ||
        stat((name + ".dat").c_str(), &ds) || (size_t)ds.st_size < (size_t)c.slots * slot_bytes())
        return BAD;
    for (int x : c.page_slot) if (x < 0 || x >= c.slots) return BAD;
    for (auto& x : c.snaps) if (x.slot < 0 || x.slot >= c.slots || x.pos < 0 || x.pos > (int)c.seq.size()) return BAD;
    return GOOD;
}

bool DiskStore::load(const DiskConv& c, const std::vector<int>& pages, const std::vector<int>& slabs, int snap, int snap_slab) {
    const double t0 = now_s();
    const int fd = open_data(c.name + ".dat", O_RDONLY);
    if (fd < 0) return false;
    const off_t SB = (off_t)slot_bytes();
    std::atomic<size_t> next{0};
    std::atomic<bool> ok{true};
    std::atomic<size_t> got{0};
    const size_t n = pages.size() + (snap >= 0 ? 1 : 0);
    auto work = [&] {
        for (size_t i; ok && (i = next++) < n;) {
            const bool pg = i < pages.size();
            uint8_t* p = s_.ptr(pg ? slabs[i] : snap_slab);
            const size_t b = pg ? page_ : snap_;
            const int slot = pg ? c.page_slot[pages[i]] : c.snaps[snap].slot;
            if (!full_io(fd, p, (b + 4095) / 4096 * 4096, (off_t)slot * SB, false) || checksum(p, b) != (pg ? c.page_sum[pages[i]] : c.snaps[snap].sum)) ok = false;
            got += b;
        }
    };
    std::vector<std::thread> t;
    for (int i = 0; i < 3 && (size_t)i + 1 < n; ++i) t.emplace_back(work);
    work();
    for (auto& x : t) x.join();
    close(fd);
    std::lock_guard<std::mutex> l(mu_);
    st_.read += got;
    st_.last_read_s = now_s() - t0;
    if (ok) {
        st_.loaded++;
        utimensat(AT_FDCWD, (c.name + ".idx").c_str(), nullptr, AT_SYMLINK_NOFOLLOW);  // used now, for forget() after a restart too
        for (size_t i = 0; i < list.size(); ++i)
            if (list[i]->name == c.name) {
                auto x = list[i];
                x->used = wall();
                list.erase(list.begin() + i);
                list.push_back(x);
                break;
            }
    } else {
        st_.bad++;
    }
    return ok;
}

void DiskStore::erase(std::shared_ptr<DiskConv> c) {
    std::lock_guard<std::mutex> l(mu_);
    for (size_t i = 0; i < list.size(); ++i)
        if (list[i]->name == c->name) {
            st_.bytes -= std::min(st_.bytes, list[i]->bytes);
            list.erase(list.begin() + i);
            break;
        }
    remove_files(*c);
}

std::vector<DiskStore::Listed> DiskStore::listed() {
    std::lock_guard<std::mutex> l(mu_);
    std::vector<Listed> r;
    for (auto& c : list) r.push_back({file_of(*c), (int)c->seq.size(), c->bytes, wall() - c->used, c.use_count() > 1});
    for (auto& c : others_) r.push_back({file_of(c), 0, c.bytes, wall() - c.used, false});
    return r;
}

std::vector<int> DiskStore::tokens_of(const std::string& file) {
    std::lock_guard<std::mutex> l(mu_);
    for (auto& c : list) if (file_of(*c) == file) return c->seq;
    return {};
}

void DiskStore::forget(double older_s, bool dry, long& n, size_t& bytes, const std::set<std::string>* only) {
    if (older_s <= 0) drain();  // what was just set aside is written first, and then deleted
    std::lock_guard<std::mutex> l(mu_);
    const double t = older_s > 0 ? wall() - older_s : 1e300;
    for (size_t i = 0; i < list.size();) {
        // whoever goes on with a stored conversation, reads it back or writes it has taken its pointer, from this list and under this lock
        if (list[i].use_count() > 1 || list[i]->used > t || (only && !only->count(file_of(*list[i])))) {
            ++i;
            continue;
        }
        ++n, bytes += list[i]->bytes;
        if (dry) {
            ++i;
            continue;
        }
        st_.bytes -= std::min(st_.bytes, list[i]->bytes);
        remove_files(*list[i]);
        list.erase(list.begin() + i);
    }
    for (size_t i = 0; i < others_.size();) {
        if (others_[i].used > t || (only && !only->count(file_of(others_[i])))) {
            ++i;
            continue;
        }
        ++n, bytes += others_[i].bytes;
        if (dry) {
            ++i;
            continue;
        }
        st_.bytes -= std::min(st_.bytes, others_[i].bytes);
        remove_files(others_[i]);
        others_.erase(others_.begin() + i);
    }
}

void DiskStore::clear() {
    drain();
    std::lock_guard<std::mutex> l(mu_);
    for (auto& c : list) remove_files(*c);
    for (auto& c : others_) remove_files(c);
    list.clear();
    others_.clear();
    st_.bytes = 0;
}

}  // namespace neo
