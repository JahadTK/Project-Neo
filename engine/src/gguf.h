// Project Neo: a GGUF reader. Each file is memory-mapped read-only; tensors point into the maps.
#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace neo {

struct GGUFValue {
    uint32_t type = 0;              // gguf value type
    uint32_t arr_type = 0;          // element type for arrays
    std::vector<uint8_t> raw;       // scalars and numeric arrays, little-endian as stored
    std::string str;                // strings
    std::vector<std::string> strs;  // string arrays
    uint64_t n = 0;                 // array length

    int64_t as_int() const;
    double as_float() const;
    std::vector<int64_t> as_ints() const;   // numeric array (or a scalar, as one value)
    std::vector<double> as_floats() const;
};

struct GTensor {
    std::string name;
    uint32_t type = 0;
    int64_t ne[4] = {1, 1, 1, 1};
    int nd = 0;
    const uint8_t* data = nullptr;  // into the mmap
    size_t nbytes = 0;
    int file = 0;
    const uint8_t* iq1s = nullptr;  // the file's IQ1_S blocks of a tensor that is loaded as IQ1_M (type, nbytes: those of IQ1_M)
    int64_t nelem() const { return ne[0] * ne[1] * ne[2] * ne[3]; }
};

class GGUF {
public:
    // opens the first split and any further splits named -0000N-of-0000M
    explicit GGUF(const std::string& path);
    ~GGUF();

    const GGUFValue* kv(const std::string& key) const;
    bool has(const std::string& key) const { return kv(key) != nullptr; }
    int64_t get_int(const std::string& key) const;
    int64_t get_int(const std::string& key, int64_t def) const;
    double get_float(const std::string& key) const;
    const GTensor* tensor(const std::string& name) const;  // nullptr if absent
    const GTensor& need(const std::string& name) const;     // throws if absent

    std::map<std::string, GGUFValue> kvs;
    std::map<std::string, GTensor> tensors;

private:
    struct Map {
        int fd = -1;
        void* base = nullptr;
        size_t size = 0;
    };
    std::vector<Map> maps_;
    void open_all(const std::string& path);
    void close_all();
    void open_one(const std::string& path, int idx);
};

}  // namespace neo
