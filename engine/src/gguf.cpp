// Project Neo: GGUF reader (format: ggml-org/ggml docs/gguf.md).
#include "gguf.h"
#include "qtypes.h"
#include "util.h"

#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace neo {

namespace {

const int kScalarSize[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};

struct Reader {
    const uint8_t* p;
    const uint8_t* end;
    size_t left() const { return (size_t)(end - p); }  // sizes from the file are compared to this, never added to p first: they could wrap
    template <class T> T get() {
        if (sizeof(T) > left()) throw std::runtime_error("gguf: truncated header");
        T v;
        memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    std::string str() {
        uint64_t n = get<uint64_t>();
        if (n > left()) throw std::runtime_error("gguf: truncated string");
        std::string s((const char*)p, n);
        p += n;
        return s;
    }
};

void read_value(Reader& r, uint32_t t, GGUFValue& v) {
    v.type = t;
    if (t == 8) {
        v.str = r.str();
    } else if (t == 9) {
        v.arr_type = r.get<uint32_t>();
        v.n = r.get<uint64_t>();
        if (v.arr_type == 8) {
            if (v.n > r.left() / 8) throw std::runtime_error("gguf: truncated array");  // a string is 8 bytes or more
            v.strs.resize(v.n);
            for (uint64_t i = 0; i < v.n; ++i) v.strs[i] = r.str();
        } else if (v.arr_type < 13 && kScalarSize[v.arr_type] > 0) {
            if (v.n > r.left() / kScalarSize[v.arr_type]) throw std::runtime_error("gguf: truncated array");
            const size_t nb = kScalarSize[v.arr_type] * v.n;
            v.raw.assign(r.p, r.p + nb);
            r.p += nb;
        } else {
            throw std::runtime_error("gguf: nested arrays are not supported");
        }
    } else if (t < 13 && kScalarSize[t] > 0) {
        int nb = kScalarSize[t];
        if ((size_t)nb > r.left()) throw std::runtime_error("gguf: truncated value");
        v.raw.assign(r.p, r.p + nb);
        r.p += nb;
    } else {
        throw std::runtime_error(fmt("gguf: unknown value type %u", t));
    }
}

int64_t scalar_int(uint32_t t, const uint8_t* p) {
    switch (t) {
        case 0: return *(const uint8_t*)p;
        case 1: return *(const int8_t*)p;
        case 2: return *(const uint16_t*)p;
        case 3: return *(const int16_t*)p;
        case 4: return *(const uint32_t*)p;
        case 5: return *(const int32_t*)p;
        case 6: return (int64_t)*(const float*)p;
        case 7: return *(const uint8_t*)p;
        case 10: return (int64_t)*(const uint64_t*)p;
        case 11: return *(const int64_t*)p;
        case 12: return (int64_t)*(const double*)p;
    }
    throw std::runtime_error("gguf: not a number");
}

double scalar_float(uint32_t t, const uint8_t* p) {
    if (t == 6) return *(const float*)p;
    if (t == 12) return *(const double*)p;
    return (double)scalar_int(t, p);
}

}  // namespace

int64_t GGUFValue::as_int() const {
    if (type == 9 || type == 8) throw std::runtime_error("gguf: value is not a scalar");
    return scalar_int(type, raw.data());
}
double GGUFValue::as_float() const {
    if (type == 9 || type == 8) throw std::runtime_error("gguf: value is not a scalar");
    return scalar_float(type, raw.data());
}
std::vector<int64_t> GGUFValue::as_ints() const {
    if (type != 9) return {as_int()};
    if (arr_type == 8) throw std::runtime_error("gguf: not an array of numbers");
    std::vector<int64_t> out(n);
    for (uint64_t i = 0; i < n; ++i) out[i] = scalar_int(arr_type, raw.data() + i * kScalarSize[arr_type]);
    return out;
}
std::vector<double> GGUFValue::as_floats() const {
    if (type != 9) return {as_float()};
    if (arr_type == 8) throw std::runtime_error("gguf: not an array of numbers");
    std::vector<double> out(n);
    for (uint64_t i = 0; i < n; ++i) out[i] = scalar_float(arr_type, raw.data() + i * kScalarSize[arr_type]);
    return out;
}

GGUF::GGUF(const std::string& path) {
    try {
        open_all(path);
    } catch (...) {
        close_all();  // no destructor runs for an object that was never finished
        throw;
    }
}

void GGUF::open_all(const std::string& path) {
    open_one(path, 0);
    const GGUFValue* sc = kv("split.count");
    int nsplit = sc ? (int)sc->as_int() : 1;
    if (nsplit > 1000) throw std::runtime_error("gguf: more than 1000 split files");
    if (nsplit > 1) {
        // name-00001-of-0000N.gguf
        size_t pos = path.rfind("-00001-of-");
        if (pos == std::string::npos) throw std::runtime_error("gguf: split file name not recognised: " + path);
        for (int i = 2; i <= nsplit; ++i) {
            std::string p = path.substr(0, pos) + fmt("-%05d-of-%05d.gguf", i, nsplit);
            open_one(p, i - 1);
        }
    }
}

GGUF::~GGUF() { close_all(); }

void GGUF::close_all() {
    for (auto& m : maps_) {
        if (m.base) munmap(m.base, m.size);
        if (m.fd >= 0) close(m.fd);
    }
    maps_.clear();
}

void GGUF::open_one(const std::string& path, int idx) {
    Map m;
    m.fd = open(path.c_str(), O_RDONLY);
    if (m.fd < 0) throw std::runtime_error("gguf: cannot open " + path);
    struct stat st;
    fstat(m.fd, &st);
    m.size = st.st_size;
    m.base = mmap(nullptr, m.size, PROT_READ, MAP_SHARED, m.fd, 0);
    if (m.base == MAP_FAILED) {
        close(m.fd);
        throw std::runtime_error("gguf: mmap failed for " + path);
    }
    maps_.push_back(m);

    Reader r{(const uint8_t*)m.base, (const uint8_t*)m.base + m.size};
    if (r.get<uint32_t>() != 0x46554747) throw std::runtime_error("gguf: bad magic in " + path);
    uint32_t ver = r.get<uint32_t>();
    if (ver < 2) throw std::runtime_error("gguf: version too old");
    uint64_t nt = r.get<uint64_t>();
    uint64_t nkv = r.get<uint64_t>();
    size_t align = 32;
    for (uint64_t i = 0; i < nkv; ++i) {
        std::string k = r.str();
        uint32_t t = r.get<uint32_t>();
        GGUFValue v;
        read_value(r, t, v);
        if (k == "general.alignment") {
            const int64_t a = v.as_int();
            if (a < 1 || a > (1 << 20)) throw std::runtime_error("gguf: bad alignment");
            align = (size_t)a;
        }
        // split files repeat split.* keys; keep the first file's values for everything else
        if (idx == 0 || kvs.find(k) == kvs.end()) kvs[k] = std::move(v);
    }
    std::vector<GTensor> local;
    std::vector<uint64_t> offs;
    for (uint64_t i = 0; i < nt; ++i) {
        GTensor t;
        t.name = r.str();
        const uint32_t nd = r.get<uint32_t>();
        if (nd > 4) throw std::runtime_error("gguf: tensor with more than 4 dims");
        t.nd = (int)nd;
        uint64_t all = 1;
        for (int d = 0; d < t.nd; ++d) {
            const uint64_t n = r.get<uint64_t>();
            if (n < 1 || n > ((uint64_t)1 << 48) / all) throw std::runtime_error("gguf: bad size of tensor " + t.name);  // nelem() and nbytes cannot overflow
            all *= n;
            t.ne[d] = (int64_t)n;
        }
        t.type = r.get<uint32_t>();
        offs.push_back(r.get<uint64_t>());
        t.file = idx;
        local.push_back(t);
    }
    size_t hdr = (size_t)(r.p - (const uint8_t*)m.base);
    size_t data0 = (hdr + align - 1) / align * align;
    for (size_t i = 0; i < local.size(); ++i) {
        GTensor& t = local[i];
        if (!qtype_known(t.type))
            throw std::runtime_error(fmt("this model file uses the tensor type %s (%u, in %s), which Project Neo does not read. The files it runs are "
                                         "listed by ./neo config variant", qtype_other(t.type), t.type, t.name.c_str()));
        QInfo q = qinfo(t.type);
        if (t.ne[0] % q.block) throw std::runtime_error("gguf: row not a whole number of blocks: " + t.name);
        t.nbytes = (size_t)(t.nelem() / q.block) * q.bytes;
        if (data0 > m.size || offs[i] > m.size - data0 || t.nbytes > m.size - data0 - offs[i]) throw std::runtime_error("gguf: tensor past end of file: " + t.name);
        t.data = (const uint8_t*)m.base + data0 + offs[i];
        tensors[t.name] = t;
    }
}

const GGUFValue* GGUF::kv(const std::string& key) const {
    auto it = kvs.find(key);
    return it == kvs.end() ? nullptr : &it->second;
}
int64_t GGUF::get_int(const std::string& key) const {
    const GGUFValue* v = kv(key);
    if (!v) throw std::runtime_error("gguf: missing key " + key);
    return v->as_int();
}
int64_t GGUF::get_int(const std::string& key, int64_t def) const {
    const GGUFValue* v = kv(key);
    return v ? v->as_int() : def;
}
double GGUF::get_float(const std::string& key) const {
    const GGUFValue* v = kv(key);
    if (!v) throw std::runtime_error("gguf: missing key " + key);
    return v->as_float();
}
const GTensor* GGUF::tensor(const std::string& name) const {
    auto it = tensors.find(name);
    return it == tensors.end() ? nullptr : &it->second;
}
const GTensor& GGUF::need(const std::string& name) const {
    const GTensor* t = tensor(name);
    if (!t) throw std::runtime_error("gguf: missing tensor " + name);
    return *t;
}

}  // namespace neo
