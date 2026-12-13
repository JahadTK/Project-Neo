#include "scratch.h"

#include <stdexcept>

namespace solo {
namespace {
thread_local Scratch* g_cur = nullptr;
}

Scratch* current_scratch() { return g_cur; }
void set_current_scratch(Scratch* s) { g_cur = s; }

Scratch& scratch() {
    if (!g_cur) throw std::runtime_error("no model is active on this thread (set_current_scratch)");
    return *g_cur;
}

}  // namespace solo
