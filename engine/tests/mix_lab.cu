// mix_lab: the mixer's launch (k_mix) alone on one card, by what comes behind it: nothing, the router, 4,608 or 6,176 rows of a matrix. Weights lie apart from launch to launch, so each comes from the
// card's memory; the other card's rows are there from the start. us a launch, and a sum over the results (the same for forms that must agree)
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <algorithm>
#include <vector>
#include "warm.h"
#include <cuda_fp16.h>
#include "../src/dequant.cuh"
#include "../src/dot.cuh"
#include "../src/q8l.cuh"
#ifndef MIXFILE
#define MIXFILE "../src/mix.cuh"
#endif
#include "../src/hctail.cuh"
#include "../src/hctail2.cuh"
#include MIXFILE
using namespace neo;
using namespace neo::hct;
#ifndef EXF
#define EXF false
#endif
#ifndef MXFILL
#define MXFILL mx_fill(NT, NT > 4 || EXF)
#endif
constexpr int SETS = 12, E_ = 2048;
int main(int argc, char** argv) {
    warm_up(2.5);
    const size_t di_b = 260 * 8704, up_b = 8192 * 272, W_b = (size_t)6176 * 2176, wr_b = 257 * 4096, wg_b = 256 * 2176;
    unsigned s = 1; auto rnd = [&] { return s = s * 1664525u + 1013904223u, s >> 8; };
    auto q8 = [&](size_t bytes, int scale) { std::vector<uint8_t> h(bytes); for (size_t b = 0; b + 272 <= bytes; b += 272) { for (int i = 0; i < 256; ++i) h[b + i] = (uint8_t)(int8_t)((int)(rnd() % 61) - 30); for (int i = 0; i < 8; ++i) ((unsigned short*)&h[b + 256])[i] = (unsigned short)(scale + rnd() % 256); } return h; };
    auto up = [&](const std::vector<uint8_t>& h, int n) { uint8_t* d; cudaMalloc(&d, h.size() * n); for (int i = 0; i < n; ++i) cudaMemcpy(d + h.size() * i, h.data(), h.size(), cudaMemcpyHostToDevice); return d; };
    uint8_t *di = up(q8(di_b, 0x1400), SETS), *upw = up(q8(up_b, 0x1400), SETS), *W = up(q8(W_b, 0x1400), SETS), *Wg = up(q8(wg_b, 0x1400), SETS), *Wu = up(q8(wg_b, 0x1400), SETS);
    std::vector<uint8_t> wrh(wr_b); for (size_t i = 0; i < wr_b; i += 2) *(uint16_t*)&wrh[i] = (uint16_t)(0x3c00 | (rnd() & 0x81ff)); uint8_t* wr = up(wrh, SETS);
    std::vector<float> f(8 * 4 * E_); auto fl = [&](size_t n, float a) { for (size_t i = 0; i < n; ++i) f[i] = a * ((int)(rnd() % 2001) - 1000) * 1e-3f; float* d; cudaMalloc(&d, n * 4); cudaMemcpy(d, f.data(), n * 4, cudaMemcpyHostToDevice); return d; };
    float *res0 = fl(8 * 4 * E_, 1.f), *res = fl(8 * 4 * E_, 1.f), *out = fl(8 * E_, .3f), *nw = fl(4 * E_, 1.f), *inj = fl(32, 1.f), *mailv = fl(8 * E_, .3f);
    auto z = [&](size_t bytes, int v) { void* d; cudaMalloc(&d, bytes); cudaMemset(d, v, bytes); return d; };
    float *mixed = (float*)z(8 * E_ * 4, 0), *y = (float*)z(8 * 6176 * 4, 0), *mail = (float*)z(8 * E_ * 4, 0), *old4 = (float*)z(8 * E_ * 4, 0xff), *mx = (float*)z(2 * MXJ_SET * 4, 0xff), *st = (float*)z(3 * 6176 * 4, 0), *cw = fl(4 * 4096, .5f), *h = (float*)z(8 * 256 * 4, 0), *sg = (float*)z(64, 0), *ew = (float*)z(64 * 4, 0), *px = (float*)z(8 * 6176 * 4, 0);
    unsigned long long *words = (unsigned long long*)z(MX_WORDS * 8, 0), *rt = (unsigned long long*)z(8 * 256 * 8, 0); int* ids = (int*)z(64 * 4, 0); unsigned* err = (unsigned*)z(16, 0); unsigned tag = 0; int now = 0, before = 0;
    cudaEvent_t a, b; cudaEventCreate(&a), cudaEventCreate(&b);
    auto go = [&](auto nt, int kind) {
        constexpr int NT = decltype(nt)::value; std::vector<float> v; double sum = 0;
        // a chain of 12 launches, as in a step; the time of one. (One launch between two events on an idle card: the first event is through before the launch arrives, 2 to 4 us too much)
        for (int r = 0; r < 24 * 12; ++r) {
            const int k = r % SETS; const bool first = r % 12 == 0, last = r % 12 == 11; if (first) { cudaMemcpy(res, res0, NT * 4 * E_ * 4, cudaMemcpyDeviceToDevice), cudaMemcpy(mail, mailv, NT * E_ * 4, cudaMemcpyDeviceToDevice); cudaMemset(inj, 0, 128), cudaDeviceSynchronize(); }
            MixJoin jn; jn.old4 = old4;
#ifdef THRU
            static unsigned* thru = (unsigned*)z(4096, 0); jn.thru = thru;
#endif
           
            if (kind >= 2) { jn.W = W + W_b * k, jn.rb = 2176, jn.y = y, jn.ldy = jn.nr = jn.n1 = jn.n2 = kind == 2 ? 4608 : 6176, jn.C = 0; if (kind == 4) jn.C = 4096, jn.commit = false, jn.px = px, jn.state = st, jn.out = y, jn.w = cw; jn.n1 = kind == 4 ? 6176 : jn.n1; }
            if (kind == 1) jn.wr = wr + wr_b * k, jn.Wg = Wg + wg_b * k, jn.Wu = Wu + wg_b * k, jn.rbg = 2176, jn.h = h, jn.sg = sg, jn.ew = ew, jn.ids = ids, jn.words = rt, jn.rtag = r + 1 + 1000 * (++s & 0xffff);
            if (kind) jn.mx = mx + now * MXJ_SET, jn.old = mx + (1 - now) * MXJ_SET, jn.before = before, before = MXFILL, now = 1 - now;
            ++tag; if (first) k_warm<<<56, 640>>>((float*)err), cudaEventRecord(a);
            k_mix<NT, EXF><<<56, NTHR>>>(di + di_b * k, 8704, upw + up_b * k, 272, res, out, inj, nw, words, mixed, inj, 260, 1e-6f, (unsigned long long*)mail, (tag & 0xffffff) | MAIL4, err, jn);
            if (!last) continue;
            cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b); if (r >= 48) v.push_back(ms * 1000 / 12);
        }
        std::vector<float> o(NT * E_ + 6176 * NT); cudaMemcpy(o.data(), mixed, NT * E_ * 4, cudaMemcpyDeviceToHost), cudaMemcpy(o.data() + NT * E_, kind == 1 ? h : y, kind == 1 ? NT * 256 * 4 : NT * 4608 * 4, cudaMemcpyDeviceToHost); for (float x : o) sum += std::fabs(x); if (kind == 1) { int id[64]; float w[64]; cudaMemcpy(id, ids, NT * 32, cudaMemcpyDeviceToHost), cudaMemcpy(w, ew, NT * 32, cudaMemcpyDeviceToHost); for (int i = 0; i < 8 * NT; ++i) sum += (id[i] * (i + 1) % 97) + w[i] * 10 * (i % 5); }
#ifdef WH_STAMPS  // when thread 0 of the blocks came where (WT in mix.cuh): us behind the first block's start, the mean over the last launches of the middle and the last block
        {
            static unsigned long long h[64][56][8]; cudaMemcpyFromSymbol(h, mx_ts, sizeof h); double md[8] = {}, hi[8] = {}; int n = 0;
            for (int l = 0; l < 64; ++l) { unsigned long long z = ~0ull; for (int b = 0; b < 56; ++b) z = std::min(z, h[l][b][0]); ++n; for (int k = 0; k < 8; ++k) { double q[56]; for (int b = 0; b < 56; ++b) q[b] = h[l][b][k] >= z ? (h[l][b][k] - z) * 1e-3 : 0; std::sort(q, q + 56); md[k] += q[28], hi[k] += q[55]; } }
            printf("\n  %d tokens:", NT); for (int k = 0; k < 8 && n; ++k) printf("  [%d] %.1f/%.1f", k, md[k] / n, hi[k] / n);
        }
#endif
        unsigned e; cudaMemcpy(&e, err, 4, cudaMemcpyDeviceToHost); std::sort(v.begin(), v.end()); printf(" %6.2f", v[v.size() / 2]); if (e) printf("(err)"); cudaError_t c = cudaGetLastError(); if (c) printf("(%s)", cudaGetErrorString(c)); return sum;
    };
    const char* nm[] = {"nothing", "router", "4608 rows", "6176 rows", "6176 + conv"};
    for (int kind = 0; kind < 5; ++kind) {
#ifdef LONG  // 4 to 8 tokens
        printf("%-12s", nm[kind]); go(std::integral_constant<int, 4>{}, kind), go(std::integral_constant<int, 5>{}, kind), go(std::integral_constant<int, 6>{}, kind), go(std::integral_constant<int, 8>{}, kind); printf("\n"); continue;
#endif
        printf("%-12s", nm[kind]); double q[4]; q[0] = go(std::integral_constant<int, 1>{}, kind), q[1] = go(std::integral_constant<int, 2>{}, kind), q[2] = go(std::integral_constant<int, 3>{}, kind);
#ifndef FEW
        q[3] = go(std::integral_constant<int, 4>{}, kind);
#else
        q[3] = 0;
#endif
        printf("   sums %.7g %.7g %.7g %.7g\n", q[0], q[1], q[2], q[3]);
    }
}
