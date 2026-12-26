// Project Neo: attention of a window (up to 16 tokens) with the int8 K/V cache, included by ops.cu. k_qsa_attend with the same sums in the
// same order, so the same bits: bytes become floats with a permute and an addition (exact; a conversion takes four times as long), every thread
// reads the number of its own cell, and the next 16 cells are asked for before the current ones are used.
template <bool S>
__global__ void __launch_bounds__(256) k_qsa_attend_w(const float* __restrict__ q, KVView kv, float* __restrict__ part, const int* __restrict__ dpos,
                                                      int n_head, int n_kv, float scale, const int* __restrict__ cells, const int* __restrict__ ncell,
                                                      int lmax, int cell_chunk) {
    const int kvh = blockIdx.x, c = blockIdx.y, t = blockIdx.z, tid = threadIdx.x, w = tid >> 5, lane = tid & 31, h = kvh * 8 + w;
    __shared__ float qs[8][HD + 2];  // laid out as in k_qsa_attend
    __shared__ float Kf[AT][HD + 2];
    __shared__ __align__(8) uint32_t Vi[AT][HD / 4];  // the bytes + 128
    __shared__ float Vd[AT][HD / 32];
    const int nl = cells ? ncell[t] : -1;
    const int* cl = nl >= 0 ? cells + (size_t)t * lmax : nullptr;
    const int pos0 = *dpos, limit = nl >= 0 ? nl : pos0 + t + 1;
    const int chunk = nl >= 0 && cell_chunk > 0 ? cell_chunk : (pos0 + max((int)gridDim.z, 16) + (int)gridDim.y - 1) / (int)gridDim.y;
    const int p0 = c * chunk, p1 = min(limit, p0 + chunk);
    const int r = tid / 16, seg = tid % 16;  // this thread stages values 16 seg .. of key r
    KvRaw rk, rv;
    auto load = [&](int i0) {
        const int i = i0 + r;
        if (i >= p1) return;
        const int p = cl ? cl[i] : i, code = S ? kvs_code(kv, p) : p;
        const size_t row = (size_t)p * n_kv + kvh;
        kv16_load(S ? kvs_row(kv, code, kvh, 0) : (const block_q8_0*)kv.k + row * (HD / 32), seg, rk);
        kv16_load(S ? kvs_row(kv, code, kvh, 1) : (const block_q8_0*)kv.v + row * (HD / 32), seg, rv);
    };
    if (p0 < p1) load(p0);
    for (int i = tid; i < 8 * HD; i += 256) qs[i / HD][i % HD + (i % HD >= 128)] = q[((size_t)t * n_head + kvh * 8) * HD + i];
    float m = -INFINITY, l = 0.f, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i0 = p0; i0 < p1; i0 += AT) {
        const int nk = min(AT, p1 - i0);
        __syncthreads();
        if (r < nk) {
            const float d = __half2float(__ushort_as_half((unsigned short)rk.d));
            float* const kp = &Kf[r][seg * 16 + (seg >= 8)];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t b = rk.w[e] ^ 0x8080u;
                kp[2 * e] = (__uint_as_float(__byte_perm(b, 0x4B000000u, 0x7440)) - 8388736.0f) * d;
                kp[2 * e + 1] = (__uint_as_float(__byte_perm(b, 0x4B000000u, 0x7441)) - 8388736.0f) * d;
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) Vi[r][seg * 4 + e] = (rv.w[2 * e] | rv.w[2 * e + 1] << 16) ^ 0x80808080u;
            if ((seg % 2) == 0) Vd[r][seg / 2] = __half2float(__ushort_as_half((unsigned short)rv.d));
        }
        if (i0 + AT < p1) load(i0 + AT);
        __syncthreads();
        const int kr = lane & 15, half_ = lane >> 4;
        float s = 0.f;
        {
            const float* kp = &Kf[kr][half_ * 129];
            const float* qp = &qs[w][half_ * 129];
#pragma unroll 8
            for (int d = 0; d < 128; ++d) s = fmaf(qp[d], kp[d], s);
        }
        s += __shfl_xor_sync(0xffffffffu, s, 16);
        s = kr < nk ? s * scale : -INFINITY;
        float mx = s;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        const float mn = fmaxf(m, mx);
        const float pl = kr < nk ? expf(s - mn) : 0.f;
        float ps = pl;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o);
        const float corr = expf(m - mn);
        l = l * corr + ps;
        m = mn;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] *= corr;
        for (int j = 0; j < nk; ++j) {
            const float vd = Vd[j][lane / 4] * __shfl_sync(0xffffffffu, pl, j);
            const uint2 vw = *(const uint2*)&Vi[j][lane * 2];
#pragma unroll
            for (int i = 0; i < 8; ++i)
                acc[i] = fmaf(__uint_as_float(__byte_perm(i < 4 ? vw.x : vw.y, 0x4B000000u, 0x7440 + i % 4)) - 8388736.0f, vd, acc[i]);
        }
    }
    float* o = part + (((size_t)t * n_head + h) * gridDim.y + c) * (HD + 2);
    if (lane == 0) o[0] = m, o[1] = l;
#pragma unroll
    for (int i = 0; i < 8; ++i) o[2 + lane * 8 + i] = acc[i];
}
