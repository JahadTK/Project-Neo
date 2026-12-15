// Project Neo: small shared helpers.
#pragma once
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>
#include <stdexcept>
#include <chrono>

#include <cuda_runtime.h>
#include <unistd.h>  // environ

#define CK(x)                                                                                        \
    do {                                                                                             \
        cudaError_t err_ = (x);                                                                      \
        if (err_ != cudaSuccess) {                                                                   \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorString(err_), __FILE__,      \
                    __LINE__, #x);                                                                   \
            abort();                                                                                 \
        }                                                                                            \
    } while (0)

namespace solo {

inline double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// The switches were called SOLO_* before 0.8.0. Each SOLO_X that is set becomes NEO_X as well, unless NEO_X is set already
// (the new name wins), and the log says so once per name. The old names work in 0.8 and 0.9; 0.10.0 drops them. Runs when
// the library is loaded (api.cpp) and at the start of neo_cli, before any switch is read. The server does the same for
// itself first and removes the old names, so they are noted once.
inline void env_compat() {
    static bool done = false;
    if (done) return;
    done = true;
    std::vector<std::pair<std::string, std::string>> old;  // copied first: setenv may move environ
    for (char** e = environ; e && *e; ++e) {
        const char* eq = strchr(*e, '=');
        if (!strncmp(*e, "SOLO_", 5) && eq && eq > *e + 5) old.emplace_back(std::string(*e + 5, (size_t)(eq - *e - 5)), std::string(eq + 1));
    }
    for (const auto& o : old) {
        const std::string n = "NEO_" + o.first;
        const char* cur = getenv(n.c_str());
        const bool differs = cur && o.second != cur;
        if (!cur) setenv(n.c_str(), o.second.c_str(), 0);
        fprintf(stderr, "neo: SOLO_%s is now called %s; the old name works until 0.10.0%s\n", o.first.c_str(), n.c_str(),
                differs ? " (both are set, to different values: the new name's is used)" : "");
    }
}

inline int env_int(const char* name, int def) {
    const char* v = getenv(name);
    return v && *v ? atoi(v) : def;
}

inline std::string fmt(const char* f, ...) __attribute__((format(printf, 1, 2)));
inline std::string fmt(const char* f, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, f);
    vsnprintf(buf, sizeof buf, f, ap);
    va_end(ap);
    return buf;
}

}  // namespace solo
