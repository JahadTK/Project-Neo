// Project Neo: how a kernel sends a value of a window's rows to the other card (DuoMail, duo.h). Two ways, told apart by the round's number:
//   value | number << 32, 8 bytes: whoever looks sees which round a word is of
//   MAIL4: the value alone, 4 bytes, into a buffer that is full of MAIL_HOLE, a pattern no result has, and that the receiver fills with it again after use. Half as much crosses the
//   bus, and 8 rows lie on one 64 KB page. Only k_mix (mix.cuh) receives these
#pragma once
#include <cuda_runtime.h>
namespace neo {
constexpr unsigned MAIL4 = 0x40000000u, MAIL_HOLE = 0xffffffffu;
__device__ __forceinline__ void mail_put(unsigned long long* mail, size_t i, float v, unsigned tag) {
    const unsigned b = __float_as_uint(v);
    if (tag & MAIL4) ((unsigned*)mail)[i] = b == MAIL_HOLE ? 0x7fffffffu : b;
    else mail[i] = b | (unsigned long long)tag << 32;
}
// where the rows from row c on lie (2,048 values each)
inline unsigned long long* mail_row(unsigned long long* mail, unsigned tag, int c) {
    return tag & MAIL4 ? (unsigned long long*)((unsigned*)mail + (size_t)c * 2048) : mail + (size_t)c * 2048;
}
}  // namespace neo
