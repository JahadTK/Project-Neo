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

#include <unistd.h>  // environ

#ifndef NEO_CPU_ONLY  // the tests of the files' readers (tests/test_files.cpp) build without CUDA
#include <cuda_runtime.h>

#define CK(x)                                                                                        \
    do {                                                                                             \
        cudaError_t err_ = (x);                                                                      \
        if (err_ != cudaSuccess) {                                                                   \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorString(err_), __FILE__,      \
                    __LINE__, #x);                                                                   \
            abort();                                                                                 \
        }                                                                                            \
    } while (0)
#endif

namespace neo {

inline double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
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

}  // namespace neo
