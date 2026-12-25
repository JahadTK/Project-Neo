// Project Neo: the GGUF tensor types this engine reads. Numbering follows ggml's enum ggml_type.
#pragma once
#include <cstdint>
#include <cstddef>

namespace neo {

enum QType : uint32_t {
    T_F32 = 0,
    T_F16 = 1,
    T_Q8_0 = 8,
    T_Q4_K = 12,
    T_Q5_K = 13,
    T_Q6_K = 14,
    T_IQ2_XXS = 16,
    T_IQ2_XS = 17,
    T_IQ3_XXS = 18,
    T_IQ1_S = 19,  // only in files: written as IQ1_M when it is loaded (iq1s_to_m), the same values
    T_IQ4_NL = 20,  // only the token embedding and the n-gram table (rows read on the card, ops.cu)
    T_IQ3_S = 21,
    T_IQ2_S = 22,
    T_IQ4_XS = 23,
    T_IQ1_M = 29,
    T_BF16 = 30,
    // lane-sliced re-arrangements of Q4_K/Q5_K/Q6_K/IQ4_XS made at load (ls.cuh); not file types
    T_Q4L = 112,
    T_Q5L = 113,
    T_Q6L = 114,
    T_I4L = 123,
    // lane-sliced IQ3_S experts (i3l.cuh): K % 2048 == 0 (gate/up) and K = 512 (down)
    T_I3L = 121,
    T_I3L8 = 122,
    // Q8_0 re-arranged per 256 values: 256 int8 quants, then the 8 fp16 scales (same bytes; 8-byte aligned lanes)
    T_Q8L = 108,
    // lane-sliced IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS experts (d2l.cuh)
    T_2XXL = 125,
    T_2XSL = 126,
    T_2SL = 127,
    T_3XXL = 128,
};

struct QInfo {
    int block;     // values per block
    int bytes;     // bytes per block
    const char* name;
};

inline bool qtype_known(uint32_t t) {
    switch (t) {
        case T_F32: case T_F16: case T_BF16: case T_Q8_0: case T_Q4_K: case T_Q5_K: case T_Q6_K:
        case T_IQ2_XXS: case T_IQ2_XS: case T_IQ2_S: case T_IQ3_XXS: case T_IQ3_S: case T_IQ4_XS: case T_IQ1_M: case T_IQ1_S: case T_IQ4_NL:
            return true;
        default:
            return false;
    }
}

inline QInfo qinfo(uint32_t t) {
    switch (t) {
        case T_F32: return {1, 4, "F32"};
        case T_F16: return {1, 2, "F16"};
        case T_BF16: return {1, 2, "BF16"};
        case T_Q8_0: return {32, 34, "Q8_0"};
        case T_Q4_K: return {256, 144, "Q4_K"};
        case T_Q5_K: return {256, 176, "Q5_K"};
        case T_Q6_K: return {256, 210, "Q6_K"};
        case T_IQ2_XXS: return {256, 66, "IQ2_XXS"};
        case T_IQ2_XS: return {256, 74, "IQ2_XS"};
        case T_IQ2_S: return {256, 82, "IQ2_S"};
        case T_IQ3_XXS: return {256, 98, "IQ3_XXS"};
        case T_IQ3_S: return {256, 110, "IQ3_S"};
        case T_IQ4_XS: return {256, 136, "IQ4_XS"};
        case T_IQ1_M: return {256, 56, "IQ1_M"};
        case T_IQ1_S: return {256, 50, "IQ1_S"};
        case T_IQ4_NL: return {32, 18, "IQ4_NL"};
        case T_Q4L: return {256, 144, "Q4L"};
        case T_Q5L: return {256, 176, "Q5L"};
        case T_Q6L: return {256, 210, "Q6L"};
        case T_I4L: return {256, 136, "I4L"};
        case T_I3L: return {256, 110, "I3L"};
        case T_I3L8: return {256, 110, "I3L8"};
        case T_Q8L: return {256, 272, "Q8L"};
        case T_2XXL: return {256, 66, "2XXL"};
        case T_2XSL: return {256, 74, "2XSL"};
        case T_2SL: return {256, 82, "2SL"};
        case T_3XXL: return {256, 98, "3XXL"};
        default: return {0, 0, "?"};
    }
}

// lane-sliced type of a file type (0: none)
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr uint32_t ls_of(uint32_t t) {
    return t == T_Q4_K ? T_Q4L : t == T_Q5_K ? T_Q5L : t == T_Q6_K ? T_Q6L : t == T_IQ4_XS ? T_I4L : 0;
}
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr uint32_t d2l_of(uint32_t t) {
    return t == T_IQ2_XXS ? T_2XXL : t == T_IQ2_XS ? T_2XSL : t == T_IQ2_S ? T_2SL : t == T_IQ3_XXS ? T_3XXL : 0;
}
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr uint32_t q8l_of(uint32_t t) {
    return t == T_Q8_0 ? T_Q8L : 0;
}

// ggml's name of a file type this engine does not read, for its error message
inline const char* qtype_other(uint32_t t) {
    static const char* n[] = {"F32", "F16", "Q4_0", "Q4_1", "?", "?", "Q5_0", "Q5_1", "Q8_0", "Q8_1", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_K",
                              "IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ1_S", "IQ4_NL", "IQ3_S", "IQ2_S", "IQ4_XS", "I8", "I16", "I32", "I64", "F64", "IQ1_M",
                              "BF16", "?", "?", "?", "TQ1_0", "TQ2_0"};
    return t < sizeof n / sizeof *n ? n[t] : "?";
}

// n blocks of 256 values from IQ1_S (50 bytes: fp16 scale, 32 index bytes, 8 u16 of 4 x 3 high index bits, a 3-bit multiplier
// and a shift bit for 32 values) to IQ1_M (56 bytes: 32 index bytes, 16 bytes of a nibble for 8 values, 4 u16 of 4 x 3-bit multipliers
// for 16 values with the fp16 scale in the top bits). Both have the same grid, the same shift and the same formula d (2 m + 1) (g + shift),
// so every value keeps its bits; 12% larger, and no further kernels.
inline void iq1s_to_m(const uint8_t* s, uint8_t* d, size_t n) {
    for (; n; --n, s += 50, d += 56) {
        const uint32_t f = s[0] | s[1] << 8;
        uint32_t sc[4] = {(f & 15) << 12, (f >> 4 & 15) << 12, (f >> 8 & 15) << 12, (f >> 12 & 15) << 12};
        for (int i = 0; i < 32; ++i) d[i] = s[2 + i];
        for (int b = 0; b < 8; ++b) {
            const uint32_t h = s[34 + 2 * b] | s[35 + 2 * b] << 8, sh = h >> 15 << 3, m = h >> 12 & 7;
            d[32 + 2 * b] = (uint8_t)((h & 7) | sh | ((h >> 3 & 7) | sh) << 4);
            d[33 + 2 * b] = (uint8_t)((h >> 6 & 7) | sh | ((h >> 9 & 7) | sh) << 4);
            sc[b / 2] |= (m | m << 3) << (6 * (b % 2));
        }
        for (int i = 0; i < 4; ++i) d[48 + 2 * i] = (uint8_t)sc[i], d[49 + 2 * i] = (uint8_t)(sc[i] >> 8);
    }
}

// bytes of one row of n values
inline size_t row_bytes(uint32_t t, int64_t n) {
    QInfo q = qinfo(t);
    return (size_t)(n / q.block) * q.bytes;
}

}  // namespace neo
