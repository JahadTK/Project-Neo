// Project Neo: the per-layer embedding's two matrices (bf16, 2,048 columns) on a short window's rows, in one launch; included by ops.cu. A warp has a whole row and asks for the next one
// before it multiplies; the window's rows lie in shared memory. W0's rows [0, n0) go to y0, W1's [0, n1) to y1, rows of the window ld0 and ld1 values apart
constexpr int PI_B = 56, PI_W = 16;
template <int NT>
__global__ void __launch_bounds__(PI_W * 32, 1) k_ple_in(const uint8_t* __restrict__ W0, const uint8_t* __restrict__ W1, int n0, int n1, const float* __restrict__ x, float* __restrict__ y0,
                                                         float* __restrict__ y1, int ld0, int ld1) {
    __shared__ __align__(16) float4 xs[NT][512];
    const int tid = threadIdx.x, lane = tid & 31, all = n0 + n1, stride = PI_B * PI_W;
    int r = blockIdx.x + PI_B * (tid >> 5);
    struct Row {
        uint4 q[8];
    };
    auto ask = [&](int r, Row& o) {  // (past the end: a row of its own again)
        r = r < all ? r : r - stride;
        r = r < all ? r : r - stride;
        const uint4* const p = (const uint4*)(r < n0 ? W0 + (size_t)r * 4096 : W1 + (size_t)(r - n0) * 4096) + lane;
#pragma unroll
        for (int k = 0; k < 8; ++k) o.q[k] = q8l_ld128((const uint8_t*)(p + 32 * k));
    };
    Row a, b;
#pragma unroll
    for (int t = 0; t < NT; ++t) xs[t][tid] = __ldcg((const float4*)x + t * 512 + tid);
    ask(r, a);
    __syncthreads();
    auto one = [&](const Row& o, int r) {
        // a token at a time, in a loop: written out, the compiler fetches every token's values at once and the registers run over into the card's memory (300 us)
#pragma unroll 1
        for (int t = 0; t < NT; ++t) {
            float v = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t w[4] = {o.q[k].x, o.q[k].y, o.q[k].z, o.q[k].w};
                const float4 c = xs[t][64 * k + 2 * lane], d = xs[t][64 * k + 2 * lane + 1];
                const float e[8] = {c.x, c.y, c.z, c.w, d.x, d.y, d.z, d.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) v = __fmaf_rn(__uint_as_float(w[i] & 0xffff0000u), e[2 * i + 1], __fmaf_rn(__uint_as_float(w[i] << 16), e[2 * i], v));
            }
#pragma unroll
            for (int s = 16; s; s >>= 1) v += __shfl_xor_sync(0xffffffffu, v, s);
            if (lane == 0 && r < all) *(r < n0 ? y0 + (size_t)t * ld0 + r : y1 + (size_t)t * ld1 + (r - n0)) = v;
        }
    };
#pragma unroll 1
    for (; r < all; r += 2 * stride) {
        ask(r + stride, b);
        one(a, r);
        ask(r + 2 * stride, a);
        one(b, r + stride);
    }
}
