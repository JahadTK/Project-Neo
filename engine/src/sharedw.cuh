// Project Neo: the shared expert and the router for a window of 2 to 16 tokens, included by ops.cu. k_q8l_shared_gu / _down take a token at
// a time and read all their weights again for each (4.3 MB: 16 tokens are 69 MB). Here a block has its own rows for its whole life, keeps
// the activations of one 512-value chunk of all tokens in shared memory, and a weight is read and decoded once. A lane's products, their
// order and the tree of the lanes' sums are those of the kernels for a token, so the results have the same bits.
// The outer loops stay loops: unrolled, the code of the wide versions (45 KB) pushes that of the kernels before and after out of the
// instruction cache, and each of those then starts 10 us later
constexpr int SW_NW = 24;  // warps, a row each
__host__ __device__ constexpr int sw_gu_blocks(int M) { return (2 * M + SW_NW - 1) / SW_NW; }

// units: 2 r the gate's row r, 2 r + 1 the up's (h = silu(gate) up); in blocks of their own the scalar gate and the router's 256 rows, whose
// lanes read other values of a chunk (neighbouring lanes must read neighbouring shared memory, or every read takes four times as long)
template <int NT>
__global__ void __launch_bounds__(SW_NW * 32, 1) k_sw_gu(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu, size_t rb, int M,
                                                         const float* __restrict__ wsg, const float* __restrict__ x, float* __restrict__ h,
                                                         float* __restrict__ sg, const float* __restrict__ wr, float* __restrict__ rlog, int NR) {
    constexpr int NP = sw_np<NT>(), N4 = NT * 128, PER = (N4 + SW_NW * 32 - 1) / (SW_NW * 32);
    __shared__ float4 xs[NT][128];
    __shared__ float val[SW_NW][NP];
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5, gb = sw_gu_blocks(M);
    const bool bf = (int)blockIdx.x >= gb;
    const int u = blockIdx.x * SW_NW + wi, v = u - gb * SW_NW;  // v: 0 the scalar gate, 1 + e the router's row e
    const bool q8 = !bf && u < 2 * M, fp = bf && v <= NR;
    const uint8_t* const row = (u & 1 ? Wu : Wg) + (size_t)(q8 ? u >> 1 : 0) * rb;
    const float* const wf = v == 0 ? wsg : wr + (size_t)(fp ? v - 1 : 0) * 2048;
    Q8Lw w;
    float4 fw[4], xr[PER];
    auto fetch = [&](int c) {
        if (q8) q8l_load(row, c, lane, w);
        if (fp)
#pragma unroll
            for (int i = 0; i < 4; ++i) fw[i] = __ldg((const float4*)(wf + 512 * c + 128 * i + 4 * lane));
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const int i = threadIdx.x + k * SW_NW * 32;
            if (i < N4) xr[k] = __ldg((const float4*)(x + (size_t)(i / 128) * 2048 + 512 * c) + i % 128);
        }
    };
    float acc[NP];
#pragma unroll
    for (int t = 0; t < NP; ++t) acc[t] = 0.f;
    fetch(0);
#pragma unroll 1
    for (int c = 0; c < 4; ++c) {
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const int i = threadIdx.x + k * SW_NW * 32, j = i % 128;  // values 4 j .. of the chunk: lane j / 4 of the quants, its part j % 4
            if (i < N4) xs[i / 128][bf ? j : 32 * (j % 4) + j / 4] = xr[k];
        }
        const Q8Lw cw = w;
        const float4 cf[4] = {fw[0], fw[1], fw[2], fw[3]};
        if (c < 3) fetch(c + 1);
        __syncthreads();
        if (q8) sw_dot<NT, NP>(cw, xs, lane, 32, acc);
        else if (fp)
#pragma unroll
            for (int i = 0; i < 4; ++i) {  // values 4 lane + 128 i of the chunk
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const float4 y = xs[t][32 * i + lane];
                    acc[t] = fmaf(cf[i].w, y.w, fmaf(cf[i].z, y.z, fmaf(cf[i].y, y.y, fmaf(cf[i].x, y.x, acc[t]))));
                }
            }
        __syncthreads();
    }
    const float r = sw_sum<NP>(acc, lane);
    const int t = lane / (32 / NP);
    const bool head = lane % (32 / NP) == 0 && t < NT;
    if (head) {
        if (q8) val[wi][t] = r;
        else if (fp && v == 0) sg[t] = r;
        else if (fp) rlog[(size_t)t * NR + (v - 1)] = r;
    }
    __syncthreads();
    if (q8 && !(wi & 1) && lane < NT) h[(size_t)lane * M + (u >> 1)] = silu(val[wi][lane]) * val[wi + 1][lane];
}

// down, K = 512: moe += (row . h) sigmoid(sg), R rows a warp
template <int NT, int R>
__global__ void __launch_bounds__(SW_NW * 32, 1) k_sw_dn(const uint8_t* __restrict__ Wd, size_t rb, int M, const float* __restrict__ h,
                                                         const float* __restrict__ sg, float* __restrict__ moe) {
    constexpr int NP = sw_np<NT>(), N4 = NT * 128;
    __shared__ float4 xs[NT][128];
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5, i0 = (blockIdx.x * SW_NW + wi) * R;
    Q8Lw w[R];
#pragma unroll
    for (int r = 0; r < R; ++r) q8l_load(Wd + (size_t)min(i0 + r, M - 1) * rb, 0, lane, w[r]);
#pragma unroll 1
    for (int i = threadIdx.x; i < N4; i += SW_NW * 32) {
        const int j = i % 128;
        xs[i / 128][32 * (j % 4) + j / 4] = __ldg((const float4*)(h + (size_t)(i / 128) * 512) + j);
    }
    __syncthreads();
    const int t = lane / (32 / NP);
    const bool head = lane % (32 / NP) == 0 && t < NT;
    const float gate = head ? sigm(sg[t]) : 0.f;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float acc[NP];
#pragma unroll
        for (int k = 0; k < NP; ++k) acc[k] = 0.f;
        sw_dot<NT, NP>(w[r], xs, lane, 32, acc);
        const float s = sw_sum<NP>(acc, lane);
        if (head && i0 + r < M) moe[(size_t)t * M + i0 + r] += s * gate;
    }
}

// the same for a half of two linked cards, K = 256: a warp's halves (16 lanes) have a row each. The rows go to the other card too (mail, as in
// k_q8l_shared_down256), neighbouring words together: one at a time they take several times as long over PCIe
template <int NT>
__global__ void __launch_bounds__(SW_NW * 32, 1) k_sw_dn256(const uint8_t* __restrict__ Wd, size_t rb, int M, const float* __restrict__ h,
                                                            const float* __restrict__ sg, float* __restrict__ moe, unsigned long long* mail, unsigned tag) {
    constexpr int NP = sw_np<NT>(), N4 = NT * 64, NR = SW_NW * 2;
    __shared__ float4 xs[NT][64];
    __shared__ float val[NT][NR];
    const int lane = threadIdx.x & 31, l16 = lane & 15, wi = threadIdx.x >> 5, r = wi * 2 + (lane >> 4), i0 = blockIdx.x * NR;
    Q8Lw w;
    q8l_load256(Wd + (size_t)min(i0 + r, M - 1) * rb, lane, w);
#pragma unroll 1
    for (int i = threadIdx.x; i < N4; i += SW_NW * 32) {
        const int j = i % 64;
        xs[i / 64][16 * (j % 4) + j / 4] = __ldg((const float4*)(h + (size_t)(i / 64) * 256) + j);
    }
    __syncthreads();
    float acc[NP];
#pragma unroll
    for (int k = 0; k < NP; ++k) acc[k] = 0.f;
    sw_dot<NT, NP>(w, xs, l16, 16, acc);
    const float a = sw_sum<NP, 8>(acc, lane);
    const int t = l16 / (16 / NP);
    if (l16 % (16 / NP) == 0 && t < NT) val[t][r] = a;
    __syncthreads();
#pragma unroll 1
    for (int q = threadIdx.x; q < NT * NR; q += SW_NW * 32) {
        const int tq = q / NR, i1 = i0 + q % NR;
        if (i1 >= M) continue;
        const size_t i = (size_t)tq * M + i1;
        const float s = moe[i] + val[tq][q % NR] * sigm(sg[tq]);
        moe[i] = s;
        if (mail) mail[i] = __float_as_uint(s) | (unsigned long long)tag << 32;
    }
}
