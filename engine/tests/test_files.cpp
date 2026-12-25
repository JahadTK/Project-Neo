// test_files: damaged model files (gguf.cpp) and stored conversations (disk.cpp) are refused with a reason, never read past their
// end. No card and no model: small files made here, whole ones first, then with single values changed. Most useful built with
// -fsanitize=address,undefined.
#include "../src/disk.h"
#include "../src/gguf.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <functional>
#include <random>
#include <sstream>
#include <unistd.h>

using namespace neo;

static int bad = 0;
static std::string dir;
static void ok(bool c, const std::string& name) {
    bad += !c;
    printf("%s %s\n", c ? "ok   " : "FAIL ", name.c_str());
}
static void save(const std::string& p, const std::string& b) { std::ofstream(p, std::ios::binary).write(b.data(), (std::streamsize)b.size()); }
static std::string load(const std::string& p) {
    std::stringstream s;
    s << std::ifstream(p, std::ios::binary).rdbuf();
    return s.str();
}

// ---- GGUF
struct W {
    std::string b;
    template <class T> W& n(T v) { b.append((const char*)&v, sizeof v); return *this; }
    W& s(const std::string& x) { n<uint64_t>(x.size()); b += x; return *this; }
};
struct File {  // the values the tests change
    uint64_t tensors = 1, kvs = 5, name = 0, arr = 3, strs = 2, ne0 = 8, ne1 = 2, off = 0, align = 32;
    uint32_t nd = 2, type = 0, arr_type = 5;
    std::string make() const {
        W w;
        w.n<uint32_t>(0x46554747).n<uint32_t>(3).n(tensors).n(kvs);
        w.s("general.architecture").n<uint32_t>(8);
        if (name) w.n(name); else w.s("test");
        w.s("general.alignment").n<uint32_t>(10).n(align);
        w.s("a").n<uint32_t>(9).n(arr_type).n(arr).n<int32_t>(1).n<int32_t>(2).n<int32_t>(3);
        w.s("b").n<uint32_t>(9).n<uint32_t>(8).n(strs).s("x").s("yz");
        w.s("c").n<uint32_t>(6).n(1.5f);
        w.s("t").n(nd).n(ne0).n(ne1).n(type).n(off);
        w.b.resize((w.b.size() + 31) / 32 * 32);
        for (int i = 0; i < 16; ++i) w.n((float)i);
        return w.b;
    }
};
// everything a reader can ask for, so that a wrong size shows
static double touch(const GGUF& g) {
    double sum = 0;
    for (auto& kv : g.kvs) {
        if (kv.second.type == 8) sum += kv.second.str.size();
        else if (kv.second.type == 9 && kv.second.arr_type == 8) for (auto& s : kv.second.strs) sum += s.size();
        else for (double v : kv.second.as_floats()) sum += v == v ? 1 : 0;
    }
    for (auto& t : g.tensors)
        for (size_t i = 0; i < t.second.nbytes; ++i) sum += t.second.data[i];
    return sum;
}
static std::string opened(const std::string& bytes) {  // "" or the reason
    const std::string p = dir + "/m.gguf";
    save(p, bytes);
    try {
        GGUF g(p);
        touch(g);
        return "";
    } catch (const std::exception& e) {
        return e.what();
    }
}

static void gguf_tests() {
    const File good;
    {
        const std::string p = dir + "/m.gguf";
        save(p, good.make());
        GGUF g(p);
        ok(g.get_float("c") == 1.5 && g.kv("a")->as_ints() == std::vector<int64_t>{1, 2, 3} && g.kv("b")->strs[1] == "yz" &&
               ((const float*)g.need("t").data)[15] == 15.f, "gguf: a whole file");
    }
    const uint64_t huge = ~0ull;
    auto refused = [&](const char* what, const std::function<void(File&)>& f) {
        File x;
        f(x);
        const std::string e = opened(x.make());
        ok(!e.empty(), std::string("gguf: ") + what + ": " + e);
    };
    refused("a string longer than the file", [&](File& f) { f.name = huge - 100; });
    refused("a string a little longer than the file", [&](File& f) { f.name = 100000; });
    refused("an array whose bytes wrap around", [&](File& f) { f.arr = (1ull << 62) + 3; });
    refused("an array of 8-byte numbers whose bytes wrap around", [&](File& f) { f.arr_type = 10, f.arr = (1ull << 61) + 1; });
    refused("a list of strings longer than the file", [&](File& f) { f.strs = 1ull << 40; });
    refused("an unknown element type", [&](File& f) { f.arr_type = 4000000000u; });
    refused("too many dimensions", [&](File& f) { f.nd = 5; });
    refused("a negative number of dimensions", [&](File& f) { f.nd = 0xFFFFFFFF; });
    refused("a tensor whose size wraps around", [&](File& f) { f.ne0 = 1ull << 32, f.ne1 = 1ull << 32; });
    refused("a tensor of negative size", [&](File& f) { f.ne0 = huge - 7; });
    refused("an empty tensor", [&](File& f) { f.ne1 = 0; });
    refused("a tensor past the end", [&](File& f) { f.ne1 = 3; });
    refused("an offset that wraps around", [&](File& f) { f.off = huge - 31; });
    refused("no alignment", [&](File& f) { f.align = 0; });
    refused("more tensors than there are", [&](File& f) { f.tensors = huge; });
    refused("more keys than there are", [&](File& f) { f.kvs = huge; });
    refused("an unknown tensor type", [&](File& f) { f.type = 77; });
    const std::string b = good.make();
    for (size_t n = 0; n < b.size(); ++n) opened(b.substr(0, n));
    std::mt19937 rng(1);
    for (int i = 0; i < 20000; ++i) {
        std::string x = b;
        for (int k = 1 + rng() % 3; k-- > 0;) x[rng() % x.size()] = (char)(rng() % 3 ? rng() : 0xFF);
        opened(x);
    }
    ok(true, "gguf: cut at every byte, and 20,000 with changed bytes");
}

// ---- stored conversations
struct Slabs : SlabStore {
    static constexpr size_t N = 8192;
    std::vector<uint8_t*> p;
    ~Slabs() { for (auto* x : p) free(x); }
    int get(Kind, bool) override {
        p.push_back((uint8_t*)aligned_alloc(4096, N));
        memset(p.back(), (int)p.size(), N);
        return (int)p.size() - 1;
    }
    void ref(int) override {}
    void unref(int) override {}
    int refs(int) const override { return 1; }
    uint8_t* ptr(int id) const override { return p.at(id); }
    size_t slab_bytes(Kind) const override { return N; }
    size_t used() const override { return 0; }
    size_t pinned() const override { return 0; }
    size_t budget() const override { return 0; }
    void set_budget(size_t) override {}
    double pin_seconds() const override { return 0; }
    void set_reclaim(std::function<bool(size_t)>) override {}
    bool reclaim(size_t) override { return false; }
};

static std::string base(const std::string& d) {  // the one conversation's path, without its ending
    std::string r;
    DIR* x = opendir(d.c_str());
    while (dirent* e = readdir(x))
        if (strstr(e->d_name, ".idx")) r = d + "/" + std::string(e->d_name).substr(0, 20);
    closedir(x);
    return r;
}

static void disk_tests() {
    setenv("NEO_PARK_DISK_FREE_GB", "0", 1);
    const std::string d = dir + "/conv";
    Slabs s;
    const std::string fp = "test";
    std::vector<int> seq(5000);
    for (int i = 0; i < 5000; ++i) seq[i] = i;
    {
        DiskStore st(s, d, 1 << 30, fp, s.N, s.N);
        DiskJob j;
        j.seq = seq;
        j.pages = {s.get(SlabStore::PAGE, true), s.get(SlabStore::PAGE, true)};
        j.last = 7;
        j.snap_pos = {5000};
        j.snap_slab = {s.get(SlabStore::SNAP, true)};
        j.snap_turn = {1};
        st.put(std::move(j));
        st.drain();
        ok(st.list.size() == 1, "disk: stored");
    }
    const std::string b = base(d), idx = load(b + ".idx"), dat = load(b + ".dat");
    auto found = [&](const std::string& i, const std::string& data) {  // how many the store takes from the folder, each then read back
        save(b + ".idx", i);
        save(b + ".dat", data);
        DiskStore st(s, d, 1 << 30, fp, s.N, s.N);
        int n = 0;
        const auto list = st.list;
        for (auto& c : list) {
            std::vector<int> which, to;
            for (int k = 0; k < (int)c->page_slot.size(); ++k) which.push_back(k), to.push_back(k % 2);
            n += st.load(*c, which, to, c->snaps.empty() ? -1 : 0, 2);
        }
        return n;
    };
    ok(found(idx, dat) == 1, "disk: found again and read back");
    ok(found(idx.substr(0, idx.size() / 2), dat) == 0, "disk: a cut index is dropped");
    ok(found(idx, dat.substr(0, dat.size() / 2)) == 0, "disk: cut data is dropped");
    std::string x = dat;
    x[100] ^= 1;
    ok(found(idx, x) == 0, "disk: changed data is noticed");
    auto sealed = [](std::string i) {  // with the right checksum: what another version, or somebody, could have written
        const uint64_t c = checksum(i.data(), i.size() - 8);
        memcpy(&i[i.size() - 8], &c, 8);
        return i;
    };
    ok(found(sealed(idx), dat) == 1, "disk: sealed again");
    int taken = 0;
    for (size_t at = 16; at + 8 < idx.size(); at = at > 200 && at < idx.size() - 200 ? idx.size() - 200 : at + 1)
        for (int v : {0xFF, 0x7F, 0x01}) {
            std::string y = idx;
            y[at] = (char)v;
            taken += found(sealed(y), dat);
        }
    ok(true, "disk: single bytes changed under a right checksum (" + std::to_string(taken) + " still made sense)");
}

int main() {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    char t[] = "/tmp/neo-files-XXXXXX";
    dir = mkdtemp(t);
    gguf_tests();
    disk_tests();
    if (system(("rm -rf '" + dir + "'").c_str())) {}
    printf(bad ? "FAIL (%d)\n" : "PASS\n", bad);
    return bad != 0;
}
