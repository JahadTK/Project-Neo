// Project Neo: the recurrent core and its output matrix in one launch on ONE card, windows of 1 to 4 tokens; included by ops.cu behind rec.cuh. 32 blocks have a head each (gdn_head); the other 24
// clear the buffer of the launch before and ask for their first rows. The gated outputs cross the card in a buffer full of a pattern that no value has; when a block has them all, it multiplies its
// rows of the matrix (lane-sliced, 4,096 columns: two chunks, a warp each; mixls.cuh). A block with a head comes later, so it has fewer rows
// Two linked cards: a card has 16 heads and the matrix's 2,048 columns of them, one chunk (HD = 16), and sends its sums to the other card (mail)
constexpr int R1_B = 56, R1_M = 2048;
template <int HD> constexpr int r1_rh() { return HD == 32 ? 31 : 28; }  // rows of a block with a head
template <int HD> constexpr int r1_rf() { return (R1_M - HD * r1_rh<HD>()) / (R1_B - HD); }  // of the others: 44 and 40
static_assert(32 * r1_rh<32>() + 24 * r1_rf<32>() == R1_M && 16 * r1_rh<16>() + 40 * r1_rf<16>() == R1_M, "rows");
template <int NT, int CH>
struct Rec1Mem {  // one for all formats: shared memory of every copy of a function counts, used or not
    union {
        uint4 xh[CH][NT][hct::LX][32];
        GdnMem<false, NT> head;  // first a head, then the matrix. (48 KB are all a block may have)
    };
    float sx[CH][NT][4][32], xi[CH][NT][32];
    union {
        float mx[CH][NT][4][32], val[NT][160];  // the one until the activations are there, then the other
    };
};
template <int T, int NT, int CH>
__device__ __forceinline__ void rec1_rows(Rec1Mem<NT, CH>& M, const uint8_t* __restrict__ W, size_t rb, int r0, int nr, const float* __restrict__ hid, float* __restrict__ y, unsigned long long* mail, unsigned mtag, unsigned tag, unsigned* err) {
    using namespace hct;
    constexpr int NP = sw_np1<NT>(), NW = 16, RD = (4 * CH * NT + NW - 1) / NW;  // RD: rounds of 16 warps that fetch the outputs, a warp a token, chunk and quarter of the slices
    auto &xh = M.xh;
    auto &sx = M.sx, &mx = M.mx;
    auto &xi = M.xi;
    auto &val = M.val;
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5, n = CH * nr;
    LSRow<T> ra, rc;
    auto ask = [&](int i, LSRow<T>& s) { ls_ask<T>(W + (size_t)(r0 + i / CH) * rb + i % CH * ls_chunk_bytes<T>(), lane, s, i < n); };
    ask(wi, ra);
    float x[RD][16];
    uint4 g[RD][4];
    auto at = [&](int q, int& c, int& k, int& p) {
        const int u = wi + NW * q;
        c = u / (4 * CH), k = (u >> 2) % CH, p = u & 3;
        const bool is = c < NT;
        if (!is) c = 0;
        return is;
    };
#pragma unroll
    for (int q = 0; q < RD; ++q) {
        int c, k, p;
        const bool is = at(q, c, k, p);
#pragma unroll
        for (int i = 0; i < 4; ++i) g[q][i] = mx_vol4_if(hid + (size_t)c * CH * 2048 + 2048 * k + 64 * lane + 16 * p + 4 * i, is);
    }
#pragma unroll
    for (int q = 0; q < RD; ++q) {
        int c, k, p;
        const bool is = at(q, c, k, p);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 v = mx_get(hid + (size_t)c * CH * 2048 + 2048 * k + 64 * lane + 16 * p + 4 * i, g[q][i], tag, err);
            x[q][4 * i] = v.x, x[q][4 * i + 1] = v.y, x[q][4 * i + 2] = v.z, x[q][4 * i + 3] = v.w;
        }
        if (is) mx[k][c][p][lane] = ls_most(x[q], sx[k][c][p][lane]);
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < RD; ++q) {
        int c, k, p;
        if (at(q, c, k, p)) ls_put(x[q], fmaxf(fmaxf(mx[k][c][0][lane], mx[k][c][1][lane]), fmaxf(mx[k][c][2][lane], mx[k][c][3][lane])), p, lane, ls_near(T), xh[k][c], xi[k][c]);
    }
    __syncthreads();
    go_stamp(3);
    I4Tab tb;
    if constexpr (T == T_I4L) tb = i4_tab();
    const int k = wi % CH;
    auto one = [&](const LSRow<T>& s, int i) {
        float v[NP];
#pragma unroll
        for (int c = NT; c < NP; ++c) v[c] = 0.f;
        ls_dotn<T, NT>(s, xh[k], sx[k], xi[k], lane, tb, v);
        const float a = sw_sum<NP>(v, lane);
        const int c = lane / (32 / NP);
        if (lane % (32 / NP) == 0 && c < NT && i < n) val[c][i] = a;
    };
#pragma unroll 1
    for (int i = wi; i < n; i += 2 * NW) {
        ask(i + NW, rc);
        one(ra, i);
        ask(i + 2 * NW, ra);
        if (i + NW < n) one(rc, i + NW);
    }
    __syncthreads();
    go_stamp(4);
#pragma unroll
    for (int c = 0; c < NT; ++c)
        if (tid < nr) {
            const float v = CH == 2 ? val[c][2 * tid] + val[c][2 * tid + 1] : val[c][tid];
            const size_t to = (size_t)c * R1_M + r0 + tid;
            y[to] = v;
            if (mail) mail_put(mail, to, v, mtag);
        }
}
template <int NT, int CH>
__device__ __forceinline__ void rec1_any(Rec1Mem<NT, CH>& mem, int type, const uint8_t* __restrict__ W, size_t rb, int r0, int nr, const float* __restrict__ hid, float* __restrict__ y, unsigned long long* mail,
                                         unsigned mtag, unsigned tag, unsigned* err) {
    if (type == T_Q5L) rec1_rows<T_Q5L, NT, CH>(mem, W, rb, r0, nr, hid, y, mail, mtag, tag, err);
    else if (type == T_Q4L) rec1_rows<T_Q4L, NT, CH>(mem, W, rb, r0, nr, hid, y, mail, mtag, tag, err);
    else if (type == T_Q8L) rec1_rows<T_Q8L, NT, CH>(mem, W, rb, r0, nr, hid, y, mail, mtag, tag, err);
    else if (type == T_I4L) rec1_rows<T_I4L, NT, CH>(mem, W, rb, r0, nr, hid, y, mail, mtag, tag, err);
    else rec1_rows<T_Q6L, NT, CH>(mem, W, rb, r0, nr, hid, y, mail, mtag, tag, err);
}
struct LsOut {  // an output matrix in a lane-sliced format, for k_att_out: the buffers are k_rec1's
    int type = 0, nold = 0;
    float *hid = nullptr, *old = nullptr;
};
template <int NT, int HD, class TW>  // TW: the gates' weights, bf16 or float
__global__ void __launch_bounds__(512, 1) k_rec1(const float* __restrict__ qkv, const float* __restrict__ x, const TW* __restrict__ wba, const float* __restrict__ dt, const float* __restrict__ ssm_a,
                                                 float* __restrict__ state, const float* __restrict__ z, int ldz, const float* __restrict__ nw, int nkh, int K, float eps, int commit,
                                                 float* __restrict__ beta_out, float* __restrict__ g_out, GdnLazy lazy, const uint8_t* __restrict__ W, size_t rb, int type, float* __restrict__ y,
                                                 float* __restrict__ hid, float* __restrict__ old, int nold, unsigned long long* mail, unsigned mtag, unsigned tag, unsigned* err) {
    constexpr int CH = HD / 16, rh = r1_rh<HD>(), rf = r1_rf<HD>();
    const int b = blockIdx.x, tid = threadIdx.x;
    __shared__ __align__(16) Rec1Mem<NT, CH> mem;
    go_stamp(0);
    if (b < HD) gdn_head<TW, false, NT>(mem.head, b, qkv, x, wba, dt, ssm_a, state, z, ldz, nw, [&](size_t i, float v) { hid[i] = v; }, NT, nkh, HD, K, eps, commit, beta_out, g_out, GdnKeep{}, lazy);
    else
#pragma unroll 1
        for (int i = (b - HD) * 512 + tid; i < nold / 4; i += (R1_B - HD) * 512) ((uint4*)old)[i] = make_uint4(hct::MX_HOLE, hct::MX_HOLE, hct::MX_HOLE, hct::MX_HOLE);
    go_stamp(2);
    const int r0 = b < HD ? b * rh : HD * rh + (b - HD) * rf, nr = b < HD ? rh : rf;
    rec1_any<NT, CH>(mem, type, W, rb, r0, nr, hid, y, mail, mtag, tag, err);
}
