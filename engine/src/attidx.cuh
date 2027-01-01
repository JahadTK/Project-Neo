// Project Neo: an attention layer's index keys, made by the idle head blocks of k_att_out (windows of up to 3 tokens: 12 of the 16 have a head; more: behind the heads); included by ops.cu. k_att_pre's formulas in
// its order, so the same bits: the matrix (bf16, 128 x 2,048) on the window's rows, a warp a row, into the ring that later windows need; then the key of the block of four cells that the
// window ends, if it ends one. This layer's own attention does not need them
constexpr int AI_B = 4;  // blocks, the last ones of the head blocks
template <int NT, int BITS>
__device__ __forceinline__ void att_index(const AttPre& a, int b) {
    constexpr int ID = idxk::ID, ROWS = ID / AI_B;
    constexpr int NG = NT > 4 ? 3 : NT;  // tokens at a time: what the block's memory holds beside the output matrix's
    __shared__ __align__(16) float4 xs[NG][512];
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5, pos0 = a.dpos[3 * a.max_T];
#pragma unroll 1
    for (int t0 = 0; t0 < NT; t0 += NG) {
    const int ng = min(NG, NT - t0);
    if (NT > NG) __syncthreads();
#pragma unroll
    for (int t = 0; t < NG; ++t) xs[t][tid] = __ldcg((const float4*)a.x + min(t0 + t, NT - 1) * 512 + tid);
#pragma unroll 1
    for (int r = wi; r < ROWS; r += 16) {
        const int row = b * ROWS + r;
        uint2 g[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) g[i] = __ldcg((const uint2*)(a.Wi + (size_t)row * 2048 + 128 * i + 4 * lane));
        if (r < 16) __syncthreads();
#pragma unroll 1
        for (int t = 0; t < ng; ++t) {
            float s = 0.f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float4 y = xs[t][32 * i + lane];
                s = fmaf(__uint_as_float(g[i].x << 16), y.x, s), s = fmaf(__uint_as_float(g[i].x & 0xffff0000u), y.y, s);
                s = fmaf(__uint_as_float(g[i].y << 16), y.z, s), s = fmaf(__uint_as_float(g[i].y & 0xffff0000u), y.w, s);
            }
            s = warp_sum(s);
            if (lane == 0) a.words[(t0 + t) * ID + row] = __float_as_uint(s) | (unsigned long long)a.tag << 32, a.ring[((pos0 + t0 + t) % IDX_RING) * ID + row] = s;
        }
    }
    }
    if (b < AI_B - 1) return;
#pragma unroll 1
    for (int e = 0; e < (NT > 4 ? 2 : 1); ++e) {
    const int k = (pos0 + NT) / 4 - 1 - e, f = 4 * k, d = tid & (ID - 1);  // the last whole block of cells, and the one before
    if (k < 0 || f + 3 < pos0) return;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int p = f + i;
        const unsigned long long* const wp = a.words + (size_t)(p - pos0) * ID + d;
        v[i] = p >= pos0 ? go_get(wp, hct::ld_vol(wp), a.tag, a.err) : a.ring[(p % IDX_RING) * ID + d];
    }
    const float mean = (((v[0] + v[1]) + v[2]) + v[3]) * 0.25f;
    const Pos4 p4{a.dpos_all[f], a.dpos_all[a.max_ctx + f], a.dpos_all[2 * a.max_ctx + f], f};
    idxk::pk_store<BITS>(a.pk, k, a.kst, d, idxk::norm_rope4(mean, a.w, d, p4, a.sect, a.eps, a.base, a.n_rot));
    }
}
