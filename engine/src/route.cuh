// Project Neo: what a short window does between the mixer before the experts and the experts, in one launch, two linked cards, included by ops.cu: k_sw_gu (the router's 256 rows and
// the shared expert's scalar gate in fp32, the 256 halves of its gate and up rows in Q8L) and k_router_topk (hct::top8). A block of 20 warps has ten half rows of fp32 and ten rows of 8 bits;
// everything is asked for at once and lies in registers when the values are staged. The scores go to the first blocks, one a token, as words with the launch's number.
// fp32 throughout; sums in another order than k_sw_gu
constexpr int RT_NW = 20, RT_B = 56, RT_E = 256;
template <int NT>
__global__ void __launch_bounds__(RT_NW * 32, 1) k_route(const float* __restrict__ wr, const float* __restrict__ wsg, const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu, size_t rb,
                                                         const float* __restrict__ x, float* __restrict__ h, float* __restrict__ sg, int* __restrict__ ids, float* __restrict__ w,
                                                         unsigned long long* words, unsigned tag, unsigned* err) {
    __shared__ __align__(16) float4 xf[NT][512];
    __shared__ float val[NT][RT_NW];
    const int b = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wi = tid >> 5;
    // the values first (few), then the weights, no idle lane, no branch in between (q8l.cuh)
    constexpr int NL = (NT * 512 + RT_NW * 32 - 1) / (RT_NW * 32);
    float4 v[NL];
#pragma unroll
    for (int k = 0; k < NL; ++k) {
        const int i = tid + k * RT_NW * 32;
        v[k] = ldf4_if((const float4*)(x + (size_t)(i >> 9) * 2048) + (i & 511), i < NT * 512);
    }
    const int q0 = b * 257 / RT_B, nq = (b + 1) * 257 / RT_B - q0, h0 = b * RT_E / RT_B, nh = (b + 1) * RT_E / RT_B - h0;
    uint4 fw[8];  // 8 x 4 weights of fp32, or 16 words of quants and 16 scales
    const bool fp = wi < 10;
    {
        const int r = q0 + (wi >> 1), g = wi - 10;  // row 0: the scalar gate
        const uint8_t* const p = (const uint8_t*)((r ? wr + (size_t)(r - 1) * 2048 : wsg) + 1024 * (wi & 1) + 4 * lane);
        const uint8_t* const sb = (g & 1 ? Wu : Wg) + (size_t)(h0 + (g >> 1)) * rb;
        const bool onf = fp && (wi >> 1) < nq, on8 = !fp && (g >> 1) < nh;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            // without a branch: at each the compiler would wait for all loads on their way (37 instead of 13 us)
            fw[i] = q8l_ld128(p + 512 * i, onf);
            // the quants of columns 256 i + 4 lane .. and 128 more, and their scales: the order in which xf lies in shared memory
            q8l_ld32_to(fw[i].x, sb + 272 * i + 4 * lane, on8), q8l_ld32_to(fw[i].y, sb + 272 * i + 128 + 4 * lane, on8);
            q8l_ld16_to(fw[i].z, sb + 272 * i + 256 + 2 * (lane >> 3), on8), q8l_ld16_to(fw[i].w, sb + 272 * i + 264 + 2 * (lane >> 3), on8);
        }
    }
#pragma unroll
    for (int k = 0; k < NL; ++k) {
        const int i = tid + k * RT_NW * 32;
        if (i < NT * 512) xf[i >> 9][i & 511] = v[k];
    }
    __syncthreads();
#pragma unroll 1
    for (int c = 0; c < NT; ++c) {
        float a = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;  // four chains: a warp has few other things to do while it waits for one
        if (fp) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float4 y = xf[c][256 * (wi & 1) + 32 * i + lane];
                a = fmaf(__uint_as_float(fw[i].x), y.x, a), a1 = fmaf(__uint_as_float(fw[i].y), y.y, a1);
                a2 = fmaf(__uint_as_float(fw[i].z), y.z, a2), a3 = fmaf(__uint_as_float(fw[i].w), y.w, a3);
            }
        } else {
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                const float4 y = xf[c][32 * k + lane];
                uint32_t u;  // in the loop, not before it: 64 decoded quants do not fit in the registers (200 bytes of stack, 20 us)
                asm volatile("xor.b32 %0, %1, 0x80808080;" : "=r"(u) : "r"(k & 1 ? fw[k >> 1].y : fw[k >> 1].x));
                float r = (__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7440)) - 8388736.0f) * y.x;
                r = fmaf(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7441)) - 8388736.0f, y.y, r);
                r = fmaf(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7442)) - 8388736.0f, y.z, r);
                r = fmaf(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7443)) - 8388736.0f, y.w, r);
                float& to = k % 4 == 0 ? a : k % 4 == 1 ? a1 : k % 4 == 2 ? a2 : a3;
                to = fmaf(r, __half2float(__ushort_as_half((unsigned short)(k & 1 ? fw[k >> 1].w : fw[k >> 1].z))), to);
            }
        }
        a = warp_sum((a + a1) + (a2 + a3));
        if (lane == 0) val[c][wi] = a;
    }
    __syncthreads();
    if (tid < NT * 16) {
        const int c = tid >> 4, i = tid & 15;
        if (i < nq) {
            const float s = val[c][2 * i] + val[c][2 * i + 1];
            if (q0 + i) words[c * RT_E + q0 + i - 1] = __float_as_uint(s) | (unsigned long long)tag << 32;
            else sg[c] = s;
        } else if (i >= 8 && i - 8 < nh)
            h[(size_t)c * RT_E + h0 + i - 8] = silu(val[c][10 + 2 * (i - 8)]) * val[c][11 + 2 * (i - 8)];
    }
    if (b < NT && wi == 0) hct::top8(words + b * RT_E, tag, err, ids + b * 8, w + b * 8);
}
