// Project Neo: the draft layer's small matrices as Q8_0, for two linked cards. The kernels of short windows (mix.cuh, k_att_out, k_ex_one's shared expert) take 8-bit matrices, as the
// main model's files have them; the draft layer comes in Q4_K, Q5_K or Q6_K. A draft is a proposal that the model itself checks, so what the conversion rounds (a thousandth of a
// block's largest value at most) can change how often a draft is right, never the text.
#pragma once
#include "gguf.h"
#include "qtypes.h"

#include <cmath>
#include <cstring>
#include <vector>

namespace neo {
struct Draft8 {
    static float half(uint16_t h) {
        const int e = h >> 10 & 31, m = h & 1023;
        const float v = e == 0 ? ldexpf((float)m, -24) : e == 31 ? (m ? NAN : INFINITY) : ldexpf((float)(m + 1024), e - 25);
        return h >> 15 ? -v : v;
    }
    static uint16_t to_half(float f) {  // to nearest, for positive scales
        if (!(f > 0)) return 0;
        int e;
        const float m = frexpf(f, &e);  // [.5, 1)
        if (e < -13) return (uint16_t)lrintf(ldexpf(f, 24));
        if (e > 16) return 0x7bff;
        const int q = (int)lrintf(m * 2048) - 1024;
        return (uint16_t)(((e + 14) << 10) + q);  // q = 1024 carries into the exponent
    }
    static bool takes(uint32_t t) { return t == T_Q4_K || t == T_Q5_K || t == T_Q6_K; }
    // 256 values of a super-block (ggml-quants.c: dequantize_row_q4_K, q5_K, q6_K)
    static void values(uint32_t type, const uint8_t* b, float* y) {
        auto h = [](const uint8_t* p) { uint16_t v; memcpy(&v, p, 2); return half(v); };
        if (type == T_Q6_K) {  // ql[128], qh[64], scales[16], d
            const uint8_t *ql = b, *qh = b + 128;
            const int8_t* sc = (const int8_t*)(b + 192);
            const float d = h(b + 208);
            for (int j = 0; j < 256; j += 128, ql += 64, qh += 32, sc += 8, y += 128)
                for (int l = 0; l < 32; ++l) {
                    y[l] = d * sc[l / 16] * (float)(((ql[l] & 15) | (qh[l] & 3) << 4) - 32);
                    y[l + 32] = d * sc[2 + l / 16] * (float)(((ql[l + 32] & 15) | (qh[l] >> 2 & 3) << 4) - 32);
                    y[l + 64] = d * sc[4 + l / 16] * (float)(((ql[l] >> 4) | (qh[l] >> 4 & 3) << 4) - 32);
                    y[l + 96] = d * sc[6 + l / 16] * (float)(((ql[l + 32] >> 4) | (qh[l] >> 6 & 3) << 4) - 32);
                }
            return;
        }
        // d, dmin, scales[12], (Q5_K: qh[32],) qs[128]
        const float d = h(b), dm = h(b + 2);
        const uint8_t *s = b + 4, *qh = b + 16, *q = b + (type == T_Q5_K ? 48 : 16);
        for (int j = 0; j < 8; ++j) {
            const int sc = j < 4 ? s[j] & 63 : (s[j + 4] & 15) | (s[j - 4] >> 6) << 4, mn = j < 4 ? s[j + 4] & 63 : (s[j + 4] >> 4) | (s[j] >> 6) << 4;
            for (int l = 0; l < 32; ++l) {
                int v = q[j / 2 * 32 + l] >> (j & 1 ? 4 : 0) & 15;
                if (type == T_Q5_K) v |= (qh[l] >> j & 1) << 4;
                y[j * 32 + l] = d * sc * v - dm * mn;
            }
        }
    }
    // t's data as Q8_0 blocks (fp16 scale, 32 quants) into out, and t with it
    static void convert(GTensor& t, std::vector<uint8_t>& out) {
        const size_t sb = row_bytes(t.type, 256), n = (size_t)t.nelem() / 256;
        out.resize(n * 8 * 34);
        float y[256];
        for (size_t k = 0; k < n; ++k) {
            values(t.type, t.data + k * sb, y);
            for (int j = 0; j < 8; ++j) {
                uint8_t* o = out.data() + (k * 8 + j) * 34;
                float mx = 0;
                for (int i = 0; i < 32; ++i) mx = std::max(mx, fabsf(y[j * 32 + i]));
                const uint16_t dh = to_half(mx / 127.f);
                const float d = half(dh), id = d > 0 ? 1 / d : 0;
                memcpy(o, &dh, 2);
                for (int i = 0; i < 32; ++i) o[2 + i] = (uint8_t)(int8_t)std::max(-127.f, std::min(127.f, roundf(y[j * 32 + i] * id)));
            }
        }
        t.type = T_Q8_0, t.data = out.data(), t.nbytes = out.size();
    }
};
}  // namespace neo
