// Project Neo: GPU memory. Every allocation of the engine goes through gpu_alloc, so that everything is reserved before
// the server reports ready: after gpu_seal() a further allocation is a bug and throws.
//
// Several cards in one process (docs/UNITY-PLAN.md): the seal belongs to the model that is being loaded or served, which
// is the one this thread points at (scratch.h), so card 1 can still allocate while card 0 serves. The lent buffers and the
// live map stay global because loading is serialised (api.cpp) and they only live during a load.
#pragma once
#include <cstddef>
#include <stdexcept>
#include <string>

namespace solo {

struct OutOfVram : std::runtime_error {
    using std::runtime_error::runtime_error;
};

void* gpu_alloc(size_t bytes, const char* what);  // throws OutOfVram
void gpu_free(void* p);
void gpu_seal(bool on = true);  // on: this model is complete; off: it is being destroyed
bool gpu_sealed();              // whether the model this thread serves is sealed
size_t gpu_allocated();       // bytes handed out, in the driver's 2 MB granularity
size_t gpu_round(size_t n);   // bytes an allocation of n takes
void gpu_mem_info(size_t* free_b, size_t* total_b);

// Load-time scratch: taken from memory that is reserved already (lent buffers whose contents do not matter yet), so
// loading needs no more VRAM than running; falls back to gpu_alloc for what does not fit.
constexpr size_t LOAD_SLAB = (size_t)32 << 20;  // matrices are re-arranged in slabs of at most this size
void gpu_lend(void* p, size_t bytes);
void gpu_lend_end();
void* gpu_tmp(size_t bytes);
void gpu_tmp_free(void* p);

}  // namespace solo
