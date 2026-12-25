// IQ1_S files are loaded as IQ1_M (qtypes.h, iq1s_to_m): random blocks decoded in both formats, by ggml's formulas, must have the same bits.
// With --lib also as a library for a comparison against ggml's own dequantizer (conv).
#include "../src/qtypes.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

extern "C" void conv(const uint8_t* s, uint8_t* d, long n) { neo::iq1s_to_m(s, d, (size_t)n); }

static float half(uint32_t h) {  // fp16 bits
    const uint32_t e = h >> 10 & 31, m = h & 1023;
    float v = e == 0 ? m * 0x1p-24f : e == 31 ? 0.f : (1.f + m / 1024.f) * std::pow(2.f, (int)e - 15);
    return h & 0x8000 ? -v : v;
}
// stands for iq1s_grid: any table serves, as both formats use the same index
static int grid(uint32_t i, int j) { return (int)((i * 2654435761u >> (3 * j)) % 3) - 1; }

int main() {
    std::mt19937 r(1);
    long bad = 0, n = 0;
    std::vector<uint8_t> s(50), m(56);
    for (int k = 0; k < 200000; ++k) {
        for (auto& x : s) x = (uint8_t)r();
        neo::iq1s_to_m(s.data(), m.data(), 1);
        uint16_t sc[4], qh[8];
        memcpy(sc, &m[48], 8), memcpy(qh, &s[34], 16);
        const uint32_t dm = sc[0] >> 12 | (sc[1] >> 8 & 0xf0) | (sc[2] >> 4 & 0xf00) | (sc[3] & 0xf000);
        for (int i = 0; i < 256; ++i, ++n) {
            const int b = i / 32, l = i % 32 / 8, j = i % 8, b16 = i / 16;
            const float a = half(s[0] | s[1] << 8) * (2 * (qh[b] >> 12 & 7) + 1) *
                            (grid(s[2 + 4 * b + l] | (qh[b] >> 3 * l & 7) << 8, j) + (qh[b] & 0x8000 ? -0.125f : 0.125f));
            const uint32_t h = m[32 + 2 * b + l / 2] >> 4 * (l % 2) & 15;
            const float c = half(dm) * (2 * (sc[b16 / 4] >> 3 * (b16 % 4) & 7) + 1) * (grid(m[4 * b + l] | (h & 7) << 8, j) + (h & 8 ? -0.125f : 0.125f));
            bad += memcmp(&a, &c, 4) != 0;
        }
    }
    printf("%s: %ld values, %ld differ\n", bad ? "FAIL" : "ok", n, bad);
    return bad != 0;
}
