// Project Neo: M-RoPE, the four positions of one token.
//
// Text-only all four are the sequential position, so the rope is exactly what a single position gives. An image makes them
// diverge: its tokens get (t, h, w) from a 2-D grid, and the text after it continues at pos_0 + max(nx, ny). See
// docs/VISION-NOTES.md.
#pragma once

namespace solo {

struct Pos4 {
    int t, h, w, s;
};

// Which position the rope pair `pair` uses. Interleaved M-RoPE, as llama.cpp's GGML_ROPE_TYPE_IMROPE does it: with
// sections [s0, s1, s2, s3] and sector = pair % (s0+s1+s2+s3), sector % 3 picks the dimension (0 = t, 1 = h, 2 = w) and
// the sector must be below 3x its section, else the plain sequential position is used.
__device__ __forceinline__ int mrope_pos(const Pos4& p, int pair, const int* sect) {
    const int dims = sect[0] + sect[1] + sect[2] + sect[3];
    if (dims <= 0) return p.s;
    const int sector = pair % dims;
    const int m = sector % 3;
    if (m == 1 && sector < 3 * sect[1]) return p.h;
    if (m == 2 && sector < 3 * sect[2]) return p.w;
    if (m == 0 && sector < 3 * sect[0]) return p.t;
    return p.s;
}

}  // namespace solo
