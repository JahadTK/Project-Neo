// Project Neo: the vision encoder on the CPU (see vision.h).
//
// The arithmetic follows llama.cpp's Qwen3-VL vision graph (tools/mtmd/models/qwen3vl.cpp, MIT, commit d264076):
//   patches -> patch bias -> learned position embedding -> 27 blocks
//   (LayerNorm, fused QKV, M-RoPE with VISION sections, attention, residual, LayerNorm, GELU FFN, residual)
//   -> post LayerNorm -> 2x2 spatial merge -> mm.0 (GELU) -> mm.2
// Deepstack is off in this file (clip.vision.is_deepstack_layers all false), so there is no extra feature path.
//
// Everything is fp32. The encoder is 447M parameters and runs once per image, so precision matters more than speed here.
#include "vision.h"
#include "vision_kernels.h"
#include "gguf.h"
#include "util.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <utility>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG  // what the server takes: less decoder, less to attack
#define STBI_ONLY_JPEG
#define STBI_NO_HDR
#define STBI_NO_LINEAR
#include "../third_party/stb/stb_image.h"
#include "src/webp/decode.h"  // libwebp's decoder (third_party/libwebp)


namespace neo {

namespace {

// tanh approximation, as clip.use_gelu with the qwen3vl merger uses
inline float gelu_exact(float x) {
    constexpr float k = 0.7978845608028654f;  // sqrt(2/pi)
    return 0.5f * x * (1.0f + tanhf(k * (x + 0.044715f * x * x * x)));
}

// NEO_VIS_REF16=1, for checking against llama.cpp only: it copies llama.cpp's two 16-bit shortcuts on the CPU, so the
// rest can be compared to fp32 rounding. Its GELU is a table indexed by the input rounded to fp16, holding fp16 results
// (ggml-cpu vec.h, GGML_GELU_FP16), and its patch convolution rounds the image to fp16 (ggml_conv_2d's im2col is F16 even
// with F32 weights). Off, ours is fp32 throughout.
const bool g_ref16 = getenv("NEO_VIS_REF16") != nullptr;

inline float gelu(float x) {
    if (!g_ref16) return gelu_exact(x);
    if (x <= -10.0f) return 0.0f;
    if (x >= 10.0f) return x;
    return (float)(_Float16)gelu_exact((float)(_Float16)x);
}

void layernorm(const float* x, const float* w, const float* b, float* out, int n, float eps) {
    double s = 0, s2 = 0;
    for (int i = 0; i < n; ++i) {
        s += x[i];
        s2 += (double)x[i] * x[i];
    }
    const float mean = (float)(s / n);
    const float var = (float)(s2 / n) - mean * mean;
    const float inv = 1.0f / sqrtf(var + eps);
    for (int i = 0; i < n; ++i) out[i] = (x[i] - mean) * inv * w[i] + b[i];
}

// AVX2 when the CPU has it (vision_kernels.cpp is compiled for it), a plain scalar loop otherwise. This file itself is
// built for generic x86-64, so the release library runs on any 64-bit machine.
bool have_avx2() {
#if defined(__x86_64__) || defined(__i386__)
    static const bool ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
                           !(getenv("NEO_VIS_ISA") && !strcmp(getenv("NEO_VIS_ISA"), "scalar"));
    return ok;
#else
    return false;
#endif
}

// AVX-512 when the CPU has it, picked at run time like AVX2. NEO_VIS_ISA=avx2 (or scalar) chooses a lower one, to compare.
bool have_avx512() {
#if defined(__x86_64__)
    static const bool ok = have_avx2() && __builtin_cpu_supports("avx512f") &&
                           !(getenv("NEO_VIS_ISA") && (!strcmp(getenv("NEO_VIS_ISA"), "avx2") || !strcmp(getenv("NEO_VIS_ISA"), "scalar")));
    return ok;
#else
    return false;
#endif
}

float dot(const float* r, const float* x, int K) {
    if (have_avx2()) return vision::dot_avx2(r, x, K);
    float s = 0;
    for (int k = 0; k < K; ++k) s += r[k] * x[k];
    return s;
}

// Y[t][m] = sum_k W[m][k] X[t][k]: the same weights against T vectors.
//
// Blocked over t and m so a block of X stays in L1 while a block of rows of W streams past: the naive loop re-read the
// whole of X for every row of W, which measured at about 1 GFLOP/s. Rows of W are shared by every t, so the block of
// output is written transposed and then flipped, keeping the inner loop a plain dot product.
// Y[t][m] = sum_k W[m][k] X[t][k], Y row stride `ldy` (so a chunk of rows can be written in place)
void matmul_ld(const float* W, const float* X, float* Y, int M, int K, int T, int ldy) {
    if (have_avx512()) {
        vision::gemm_avx512(W, X, Y, M, K, T, ldy);
        return;
    }
    if (have_avx2()) {
        vision::gemm_avx2(W, X, Y, M, K, T, ldy);
        return;
    }
    // One pass per weight row, all T tokens at once: the row is read once and used T times.
    for (int m = 0; m < M; ++m) {
        const float* r = W + (size_t)m * K;
        for (int t = 0; t < T; ++t) Y[(size_t)t * ldy + m] = dot(r, X + (size_t)t * K, K);
    }
}

void matmul(const float* W, const float* X, float* Y, int M, int K, int T) { matmul_ld(W, X, Y, M, K, T, M); }

// The same, split across threads: the encoder is one image at a time, and the machine has cores to spare.
void matmul_mt(const float* W, const float* X, float* Y, int M, int K, int T, int nthreads) {
    if (nthreads <= 1 || M < 256) {
        matmul(W, X, Y, M, K, T);
        return;
    }
    std::vector<std::thread> th;
    const int chunk = (M + nthreads - 1) / nthreads;
    for (int i = 0; i < nthreads; ++i) {
        const int m0 = i * chunk, mn = std::min(chunk, M - m0);
        if (mn <= 0) break;
        th.emplace_back([=] { matmul_ld(W + (size_t)m0 * K, X, Y + m0, mn, K, T, M); });
    }
    for (auto& x : th) x.join();
}

// The largest image accepted, in pixels and per side (NEO_VISION_MAX_PIXELS): it is scaled down to at most max_tokens
// anyway, so this only bounds what decoding it costs (3 bytes a pixel) and refuses decompression bombs.
const int64_t g_max_pixels = (int64_t)env_int("NEO_VISION_MAX_PIXELS", 50000000);
constexpr int kMaxSide = 32768;

bool is_webp(const uint8_t* d, size_t n) { return n >= 12 && !memcmp(d, "RIFF", 4) && !memcmp(d + 8, "WEBP", 4); }

// The format, from the first bytes; PNG, JPEG and WebP, with a clear reason for anything else.
void check_format(const uint8_t* d, size_t n) {
    if (n == 0) throw std::runtime_error("the image is empty");
    if (n >= 8 && !memcmp(d, "\x89PNG\r\n\x1a\n", 8)) return;
    if (n >= 3 && d[0] == 0xFF && d[1] == 0xD8 && d[2] == 0xFF) return;
    if (is_webp(d, n)) return;
    const char* what = nullptr;
    if (n >= 6 && (!memcmp(d, "GIF87a", 6) || !memcmp(d, "GIF89a", 6))) what = "GIF";
    else if (n >= 2 && d[0] == 'B' && d[1] == 'M') what = "BMP";
    else if (n >= 12 && !memcmp(d + 4, "ftyp", 4)) what = "HEIF/AVIF";
    else if (n >= 4 && (!memcmp(d, "II*\0", 4) || !memcmp(d, "MM\0*", 4))) what = "TIFF";
    else if (n >= 5 && (!memcmp(d, "<?xml", 5) || !memcmp(d, "<svg", 4))) what = "SVG";
    if (what) throw std::runtime_error(fmt("%s images are not supported; send PNG, JPEG or WebP", what));
    throw std::runtime_error("not a PNG, JPEG or WebP image");
}

// Whether a JPEG is whole: its segments walked by their lengths (so an EXIF thumbnail, with markers of its own, is skipped
// as data), each scan's entropy-coded data up to the next marker, until the end-of-image marker. stb_image decodes a cut
// file without complaint, filling the rest with grey, which would be a different picture with no error.
bool jpeg_whole(const uint8_t* d, size_t n) {
    size_t i = 2;  // after SOI
    while (i + 1 < n) {
        if (d[i] != 0xFF) return false;
        uint8_t m = d[i + 1];
        if (m == 0xFF) { ++i; continue; }  // fill bytes
        if (m == 0xD9) return true;        // EOI
        if (m == 0x01 || (m >= 0xD0 && m <= 0xD7)) { i += 2; continue; }  // no length
        if (i + 3 >= n) return false;
        const size_t len = (size_t)d[i + 2] << 8 | d[i + 3];
        if (len < 2) return false;
        i += 2 + len;
        if (m != 0xDA) continue;
        // SOS: entropy-coded data, in which FF is stuffed as FF 00 and restart markers can appear
        while (i + 1 < n && !(d[i] == 0xFF && d[i + 1] != 0x00 && !(d[i + 1] >= 0xD0 && d[i + 1] <= 0xD7))) ++i;
    }
    return false;
}

// Header only: its size, checked against the limits.
void header(const uint8_t* data, size_t n, int* w, int* h) {
    check_format(data, n);
    if (data[0] == 0xFF && !jpeg_whole(data, n)) throw std::runtime_error("the JPEG image is cut off (no end-of-image marker)");
    if (n > (size_t)INT32_MAX) throw std::runtime_error("the image is too large");
    int c = 0;
    const bool png = data[0] == 0x89;
    auto be32 = [&](size_t o) { return (int64_t)data[o] << 24 | data[o + 1] << 16 | data[o + 2] << 8 | data[o + 3]; };
    if (png && n >= 24 && !memcmp(data + 12, "IHDR", 4)) {  // the size first, so a huge one is refused as huge
        const int64_t pw = be32(16), ph = be32(20);
        if (pw > kMaxSide || ph > kMaxSide || pw * ph > g_max_pixels)
            throw std::runtime_error(fmt("the image is %lldx%lld; at most %lld pixels and %d per side are accepted", (long long)pw,
                                         (long long)ph, (long long)g_max_pixels, kMaxSide));
    }
    if (is_webp(data, n)) {  // the size from its header, before anything is decoded
        WebPBitstreamFeatures f;
        if (WebPGetFeatures(data, n, &f) != VP8_STATUS_OK) throw std::runtime_error("cannot read the WebP image");
        if (f.has_animation) throw std::runtime_error("animated WebP images are not supported; send a single frame");
        *w = f.width, *h = f.height;
    } else if (!stbi_info_from_memory(data, (int)n, w, h, &c))
        throw std::runtime_error(fmt("cannot read the image (%s)", stbi_failure_reason()));
    if (*w < 1 || *h < 1) throw std::runtime_error("the image has no pixels");
    if (*w > kMaxSide || *h > kMaxSide || (int64_t)*w * *h > g_max_pixels)
        throw std::runtime_error(fmt("the image is %dx%d; at most %lld pixels and %d per side are accepted", *w, *h,
                                     (long long)g_max_pixels, kMaxSide));
    // the model's own processor refuses this too: such a strip has no usable 2-D grid
    if (std::max(*w, *h) > 200 * std::min(*w, *h))
        throw std::runtime_error(fmt("the image is %dx%d; its sides may differ by at most 200 times", *w, *h));
}

// Physical cores (distinct physical id / core id pairs in /proc/cpuinfo); the logical count where that cannot be read.
int physical_cores() {
    const int logical = std::max(1, (int)std::thread::hardware_concurrency());
    FILE* f = fopen("/proc/cpuinfo", "r");
    if (!f) return logical;
    std::vector<std::pair<int, int>> seen;
    char line[512];
    int phys = 0;
    while (fgets(line, sizeof line, f)) {
        int v;
        if (sscanf(line, "physical id : %d", &v) == 1) phys = v;
        else if (sscanf(line, "core id : %d", &v) == 1 && std::find(seen.begin(), seen.end(), std::make_pair(phys, v)) == seen.end())
            seen.emplace_back(phys, v);
    }
    fclose(f);
    return seen.empty() ? logical : std::min(logical, (int)seen.size());
}

// f(lo, hi) over [0, n), split across threads: the per-token work between the matmuls (layer norms, biases, GELU, RoPE)
// is cheap per token but adds up to seconds on one core
template <class F>
void par(int n, int nthreads, F f) {
    if (nthreads <= 1 || n < 64) {
        f(0, n);
        return;
    }
    std::vector<std::thread> th;
    const int chunk = (n + nthreads - 1) / nthreads;
    for (int lo = 0; lo < n; lo += chunk) th.emplace_back(f, lo, std::min(n, lo + chunk));
    for (auto& x : th) x.join();
}

Image decode(const uint8_t* data, size_t n) {
    int w = 0, h = 0, c = 0;
    header(data, n, &w, &h);
    if (is_webp(data, n)) {  // lossy or lossless; alpha is dropped, as stb_image drops a PNG's (and llama.cpp does)
        int ww = 0, hh = 0;
        uint8_t* p = WebPDecodeRGB(data, n, &ww, &hh);
        if (!p) throw std::runtime_error("cannot read the WebP image (damaged or cut off)");
        Image img;
        img.w = ww, img.h = hh;
        img.rgb.assign(p, p + (size_t)ww * hh * 3);
        WebPFree(p);
        return img;
    }
    unsigned char* p = stbi_load_from_memory(data, (int)n, &w, &h, &c, 3);
    if (!p) throw std::runtime_error(fmt("cannot read the image (%s)", stbi_failure_reason()));
    Image img;
    img.w = w;
    img.h = h;
    img.rgb.assign(p, p + (size_t)w * h * 3);
    stbi_image_free(p);
    return img;
}

// Bicubic resampling as Pillow's Image.resize(BICUBIC) does it, which is what the model's own image processor uses (and
// llama.cpp's mtmd matches): separable, horizontal pass then vertical, a = -0.5, the filter widened by the scale when
// shrinking (antialiasing), weights normalised per output pixel and held as 22-bit fixed point, 8-bit between passes.
namespace pil {

constexpr int kBits = 22;

double cubic(double x) {
    constexpr double a = -0.5;
    if (x < 0) x = -x;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
    if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
    return 0.0;
}

inline uint8_t clip8(int v) { return v < 0 ? 0 : v > 255 ? 255 : (uint8_t)v; }

// per output pixel: the first input pixel, how many, and their fixed-point weights (ksize per pixel)
int weights(int in, int out, std::vector<int>& first, std::vector<int>& count, std::vector<int32_t>& w) {
    const double scale = (double)in / out;
    const double fscale = std::max(1.0, scale);
    const double support = 2.0 * fscale;
    const int ksize = (int)std::ceil(support) * 2 + 1;
    first.resize(out);
    count.resize(out);
    w.assign((size_t)out * ksize, 0);
    std::vector<double> k(ksize);
    for (int o = 0; o < out; ++o) {
        const double center = (o + 0.5) * scale;
        int lo = (int)(center - support + 0.5);
        if (lo < 0) lo = 0;
        int hi = (int)(center + support + 0.5);
        if (hi > in) hi = in;
        const int n = hi - lo;
        double sum = 0;
        for (int i = 0; i < n; ++i) {
            k[i] = cubic((i + lo - center + 0.5) / fscale);
            sum += k[i];
        }
        for (int i = 0; i < n; ++i) {
            const double v = sum != 0.0 ? k[i] / sum : k[i];
            w[(size_t)o * ksize + i] = (int32_t)(v * (1 << kBits) + (v < 0 ? -0.5 : 0.5));  // Pillow's rounding
        }
        first[o] = lo;
        count[o] = n;
    }
    return ksize;
}

void resize(const Image& src, Image& dst, int nw, int nh) {
    std::vector<uint8_t> cur = src.rgb;
    int cw = src.w;
    const int ch = src.h;
    std::vector<int> first, count;
    std::vector<int32_t> w;
    if (nw != src.w) {  // horizontal
        const int ks = weights(src.w, nw, first, count, w);
        std::vector<uint8_t> out((size_t)nw * ch * 3);
        for (int y = 0; y < ch; ++y)
            for (int x = 0; x < nw; ++x) {
                int s[3] = {1 << (kBits - 1), 1 << (kBits - 1), 1 << (kBits - 1)};
                const uint8_t* p = &cur[((size_t)y * cw + first[x]) * 3];
                const int32_t* k = &w[(size_t)x * ks];
                for (int i = 0; i < count[x]; ++i, p += 3)
                    for (int c = 0; c < 3; ++c) s[c] += p[c] * k[i];
                for (int c = 0; c < 3; ++c) out[((size_t)y * nw + x) * 3 + c] = clip8(s[c] >> kBits);
            }
        cur.swap(out);
        cw = nw;
    }
    if (nh != ch) {  // vertical
        const int ks = weights(ch, nh, first, count, w);
        const size_t row = (size_t)cw * 3;
        std::vector<uint8_t> out(row * nh);
        std::vector<int32_t> acc(row);
        for (int y = 0; y < nh; ++y) {
            std::fill(acc.begin(), acc.end(), 1 << (kBits - 1));
            const int32_t* k = &w[(size_t)y * ks];
            for (int i = 0; i < count[y]; ++i) {
                const uint8_t* r = &cur[(size_t)(first[y] + i) * row];
                for (size_t j = 0; j < row; ++j) acc[j] += r[j] * k[i];
            }
            for (size_t j = 0; j < row; ++j) out[(size_t)y * row + j] = clip8(acc[j] >> kBits);
        }
        cur.swap(out);
    }
    dst.w = nw;
    dst.h = nh;
    dst.rgb.swap(cur);
}

}  // namespace pil

}  // namespace

// ---- the encoder -----------------------------------------------------------------------------------------------------

struct VisionEncoder::Impl {
    VisionParams p;
    std::unique_ptr<GGUF> g;
    mutable std::mutex mu;

    // weights as fp32 (the file is F16; 447M params is about 0.9 GB as fp32)
    std::vector<float> patch_w, patch_w1, patch_b, pos_embd;  // two patch convs, summed (mtmd-graph.cpp)
    std::vector<float> pre_ln_w, pre_ln_b, post_ln_w, post_ln_b;
    struct Blk {
        std::vector<float> ln1_w, ln1_b, qkv_w, qkv_b, out_w, out_b, ln2_w, ln2_b, up_w, up_b, down_w, down_b;
    };
    std::vector<Blk> blk;
    std::vector<float> mm0_w, mm0_b, mm2_w, mm2_b;
    // the same as they are in the file, for a card
    std::vector<VisBlock> raw;
    VisTensor raw_pw0, raw_pw1, raw_pb, raw_post_w, raw_post_b, raw_mm0_w, raw_mm0_b, raw_mm2_w, raw_mm2_b;
    std::once_flag full;  // the blocks as fp32 (1.8 GB), made when the processor first has to compute them

    explicit Impl(const std::string& path) : g(new GGUF(path)) {
        GGUF& G = *g;
        const GGUFValue* arch = G.kv("general.architecture");
        if (!arch || arch->str != "clip") throw std::runtime_error("vision: not a clip/mmproj file");
        const std::string a = "clip.vision.";
        p.image_size = (int)G.get_int(a + "image_size", 768);
        p.patch = (int)G.get_int(a + "patch_size", 16);
        p.merge = (int)G.get_int(a + "spatial_merge_size", 2);
        p.n_embd = (int)G.get_int(a + "embedding_length", 1152);
        p.n_head = (int)G.get_int(a + "attention.head_count", 16);
        p.n_layer = (int)G.get_int(a + "block_count", 27);
        p.n_ff = (int)G.get_int(a + "feed_forward_length", 4304);
        p.proj_dim = (int)G.get_int(a + "projection_dim", 2048);
        // the encode-time cap: a larger image is scaled down to this many tokens (see vision.h)
        p.max_tokens = env_int("NEO_VISION_MAX_TOKENS", p.max_tokens);
        if (p.max_tokens < p.min_tokens) p.max_tokens = p.min_tokens;
        p.eps = (float)G.get_float(a + "attention.layer_norm_epsilon");
        if (G.has(a + "image_mean")) {
            const auto m = G.kv(a + "image_mean")->as_floats();
            for (int i = 0; i < 3 && i < (int)m.size(); ++i) p.image_mean[i] = (float)m[i];
        }
        if (G.has(a + "image_std")) {
            const auto s = G.kv(a + "image_std")->as_floats();
            for (int i = 0; i < 3 && i < (int)s.size(); ++i) p.image_std[i] = (float)s[i];
        }
        // deepstack would add features to the merger; this file has none, and ignoring it silently would give wrong answers
        if (G.has(a + "is_deepstack_layers")) {
            for (auto v : G.kv(a + "is_deepstack_layers")->as_ints())
                if (v) throw std::runtime_error("vision: this mmproj uses deepstack, which is not implemented");
        }
        // the encoder computes with these numbers and with the tensors' sizes that follow from them (load)
        auto in = [](int v, int lo, int hi) { return v >= lo && v <= hi; };
        if (!in(p.patch, 1, 256) || p.merge != 2 || !in(p.image_size, p.patch, 8192) || !in(p.n_embd, 1, 16384) || !in(p.n_head, 1, 256) ||
            p.n_embd % p.n_head || p.n_embd / p.n_head % 4 || !in(p.n_layer, 1, 256) || !in(p.n_ff, 1, 65536) || !in(p.proj_dim, 1, 65536))
            throw std::runtime_error("vision: this mmproj's shape is not one the encoder can run");
        load();
    }

    // F16 or F32 tensor to fp32
    static void to_f32(const GTensor& t, std::vector<float>& out) {
        out.resize((size_t)t.nelem());
        if (t.type == 0) {  // F32
            memcpy(out.data(), t.data, out.size() * 4);
        } else if (t.type == 1) {  // F16
            // A shift into the top half is NOT a valid conversion: the exponent bias differs (15 vs 127), so 0xBD67
            // (-1.3506) would become -0.0564. Rebase the exponent, and handle zero, denormals, inf and NaN.
            const uint16_t* s = (const uint16_t*)t.data;
            for (size_t i = 0; i < out.size(); ++i) {
                const uint32_t h = s[i];
                const uint32_t sign = (h >> 15) & 1u, exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu;
                float v;
                if (exp == 0) {
                    v = (float)man * (1.0f / 16777216.0f);          // 2^-24: denormal (and zero)
                } else if (exp == 31) {
                    v = man ? NAN : INFINITY;
                } else {
                    const uint32_t u = ((exp - 15 + 127) << 23) | (man << 13);  // magnitude; the sign goes on below
                    memcpy(&v, &u, 4);
                }
                out[i] = sign ? -v : v;
            }
        } else if (t.type == 30) {  // BF16: the top half of an fp32, so widening is exact
            const uint16_t* s = (const uint16_t*)t.data;
            for (size_t i = 0; i < out.size(); ++i) {
                const uint32_t u = (uint32_t)s[i] << 16;
                memcpy(&out[i], &u, 4);
            }
        } else {
            throw std::runtime_error(fmt("vision: tensor %s is type %u, only F32, F16 and BF16 are supported", t.name.c_str(), t.type));
        }
    }

    void load() {
        GGUF& G = *g;
        auto T = [&](const std::string& n, std::vector<float>& v, size_t want) {
            const GTensor& t = G.need(n);
            if ((size_t)t.nelem() != want)
                throw std::runtime_error(fmt("vision: tensor %s has %lld values, not %zu", n.c_str(), (long long)t.nelem(), want));
            to_f32(t, v);
        };
        auto R = [&](const std::string& n, VisTensor& v, size_t want) {
            const GTensor& t = G.need(n);
            if ((size_t)t.nelem() != want)
                throw std::runtime_error(fmt("vision: tensor %s has %lld values, not %zu", n.c_str(), (long long)t.nelem(), want));
            if (t.type != 0 && t.type != 1 && t.type != 30)
                throw std::runtime_error(fmt("vision: tensor %s is type %u, only F32, F16 and BF16 are supported", n.c_str(), t.type));
            v = {t.data, (int)t.type, want};
        };
        const size_t E = p.n_embd, F = p.n_ff, W = 4 * E, K = (size_t)3 * p.patch * p.patch, side = p.image_size / p.patch, out = p.proj_dim;
        R("v.patch_embd.weight", raw_pw0, E * K);
        if (G.tensor("v.patch_embd.weight.1")) R("v.patch_embd.weight.1", raw_pw1, E * K);
        R("v.patch_embd.bias", raw_pb, E);
        T("v.position_embd.weight", pos_embd, side * side * E);
        R("v.post_ln.weight", raw_post_w, E);
        R("v.post_ln.bias", raw_post_b, E);
        R("mm.0.weight", raw_mm0_w, W * W);
        R("mm.0.bias", raw_mm0_b, W);
        R("mm.2.weight", raw_mm2_w, out * W);
        R("mm.2.bias", raw_mm2_b, out);
        raw.resize(p.n_layer);
        for (int i = 0; i < p.n_layer; ++i) {
            const std::string b = "v.blk." + std::to_string(i) + ".";
            VisBlock& B = raw[i];
            R(b + "ln1.weight", B.ln1_w, E);
            R(b + "ln1.bias", B.ln1_b, E);
            R(b + "attn_qkv.weight", B.qkv_w, 3 * E * E);
            R(b + "attn_qkv.bias", B.qkv_b, 3 * E);
            R(b + "attn_out.weight", B.out_w, E * E);
            R(b + "attn_out.bias", B.out_b, E);
            R(b + "ln2.weight", B.ln2_w, E);
            R(b + "ln2.bias", B.ln2_b, E);
            R(b + "ffn_up.weight", B.up_w, F * E);
            R(b + "ffn_up.bias", B.up_b, F);
            R(b + "ffn_down.weight", B.down_w, E * F);
            R(b + "ffn_down.bias", B.down_b, E);
        }
        if (G.tensor("v.pre_ln.weight")) {  // qwen3vl has none; the graph applies it only when present
            T("v.pre_ln.weight", pre_ln_w, E);
            T("v.pre_ln.bias", pre_ln_b, E);
        }
    }

    void widen() {
        std::call_once(full, [&] {
            auto W = [&](const VisTensor& v, std::vector<float>& o) {
                GTensor t;
                t.data = (const uint8_t*)v.data, t.type = (decltype(t.type))v.type;
                t.ne[0] = (int64_t)v.n, t.ne[1] = t.ne[2] = t.ne[3] = 1;
                to_f32(t, o);
            };
            W(raw_pw0, patch_w), W(raw_pb, patch_b), W(raw_post_w, post_ln_w), W(raw_post_b, post_ln_b);
            if (raw_pw1.data) W(raw_pw1, patch_w1);
            W(raw_mm0_w, mm0_w), W(raw_mm0_b, mm0_b), W(raw_mm2_w, mm2_w), W(raw_mm2_b, mm2_b);
            blk.resize(raw.size());
            for (size_t i = 0; i < raw.size(); ++i) {
                const VisBlock& r = raw[i];
                Blk& B = blk[i];
                W(r.ln1_w, B.ln1_w), W(r.ln1_b, B.ln1_b), W(r.qkv_w, B.qkv_w), W(r.qkv_b, B.qkv_b), W(r.out_w, B.out_w), W(r.out_b, B.out_b);
                W(r.ln2_w, B.ln2_w), W(r.ln2_b, B.ln2_b), W(r.up_w, B.up_w), W(r.up_b, B.up_b), W(r.down_w, B.down_w), W(r.down_b, B.down_b);
            }
        });
    }
};

VisionEncoder::VisionEncoder(const std::string& mmproj_path) : im(new Impl(mmproj_path)) {}
VisionEncoder::~VisionEncoder() = default;
const VisionParams& VisionEncoder::params() const { return im->p; }

// smart_resize, as mtmd_image_preprocessor_qwen3vl::smart_resize does it (factor patch*merge, round to the nearest multiple)
void VisionEncoder::target_size(int w, int h, int* out_w, int* out_h) const {
    const VisionParams& p = im->p;
    const int factor = p.patch * p.merge;
    const int64_t min_px = (int64_t)p.min_tokens * factor * factor;
    const int64_t max_px = (int64_t)p.max_tokens * factor * factor;
    const double hh = h, ww = w;
    int hb = (int)(std::nearbyint(hh / factor) * factor);
    int wb = (int)(std::nearbyint(ww / factor) * factor);
    if ((int64_t)hb * wb > max_px) {
        const double beta = sqrt(hh * ww / max_px);
        hb = (int)(floor(hh / beta / factor) * factor);
        wb = (int)(floor(ww / beta / factor) * factor);
    } else if ((int64_t)hb * wb < min_px) {
        const double beta = sqrt((double)min_px / (hh * ww));
        hb = (int)(ceil(hh * beta / factor) * factor);
        wb = (int)(ceil(ww * beta / factor) * factor);
    }
    *out_w = std::max(factor, wb);
    *out_h = std::max(factor, hb);
}

VisionEncoder::Info VisionEncoder::probe(const uint8_t* data, size_t n) const {
    Info r;
    header(data, n, &r.w, &r.h);
    target_size(r.w, r.h, &r.rw, &r.rh);
    r.nx = r.rw / (im->p.patch * im->p.merge);
    r.ny = r.rh / (im->p.patch * im->p.merge);
    return r;
}

VisionResult VisionEncoder::encode_bytes(const uint8_t* data, size_t n, const VisRunner* card) const {
    return encode_image(decode(data, n), card);
}

VisionResult VisionEncoder::encode_image(const struct Image& src, const VisRunner* card) const {
    std::lock_guard<std::mutex> lock(im->mu);
    const VisionParams& p = im->p;
    VisionResult res;

    // ---- preprocess: smart_resize, normalise into patches
    const double t0 = now_s();
    target_size(src.w, src.h, &res.width, &res.height);
    Image img;
    pil::resize(src, img, res.width, res.height);
    const int px = res.width / p.patch, py = res.height / p.patch;  // patches across and down
    res.nx = px / p.merge;
    res.ny = py / p.merge;
    res.n_tokens = res.nx * res.ny;
    const bool raw = getenv("NEO_VIS_RAW") != nullptr;
    // Patch order: 2x2 blocks, as qwen3vl.cpp's "spatial merge" permute leaves them (and as mtmd sets the positions):
    // for each block row, each block, then dy, dx. So the four patches of one output token are consecutive, and the
    // final merge is a plain reshape of four consecutive patches.
    const int N0 = px * py;
    std::vector<int> pat_y(N0), pat_x(N0);
    {
        int t = 0;
        for (int ty = 0; ty < py / p.merge; ++ty)
            for (int tx = 0; tx < px / p.merge; ++tx)
                for (int dy = 0; dy < p.merge; ++dy)
                    for (int dx = 0; dx < p.merge; ++dx, ++t) {
                        pat_y[t] = ty * p.merge + dy;
                        pat_x[t] = tx * p.merge + dx;
                    }
    }
    std::vector<float> patches((size_t)px * py * 3 * p.patch * p.patch);
    for (int t = 0; t < N0; ++t) {
        const int yy = pat_y[t], xx = pat_x[t];
        {
            float* o = &patches[(size_t)t * 3 * p.patch * p.patch];
            for (int c = 0; c < 3; ++c)
                for (int j = 0; j < p.patch; ++j)
                    for (int i = 0; i < p.patch; ++i) {
                        const int sy = yy * p.patch + j, sx = xx * p.patch + i;
                        const float v = img.rgb[((size_t)sy * res.width + sx) * 3 + c] / 255.0f;
                        // NEO_VIS_RAW=1: no normalisation, which is what llama.cpp's debug tool feeds (it takes the
                        // values as given). Only for comparing against it; the server always normalises.
                        const float nv = raw ? v : (v - p.image_mean[c]) / p.image_std[c];
                        o[(c * p.patch + j) * p.patch + i] = g_ref16 ? (float)(_Float16)nv : nv;
                    }
        }
    }
    res.preprocess_ms = (now_s() - t0) * 1e3;

    // ---- encoder
    //
    // The graph (tools/mtmd/models/qwen3vl.cpp): the patch embedding is two convs summed, one token of n_embd per patch,
    // in the 2x2 block order built above; the 27 blocks run at n_embd over all px*py patches; the 2x2 merge to 4*n_embd
    // is a reshape of four consecutive patches just before mm.0.
    //
    // NEO_VIS_DUMP=DIR writes each stage as DIR/<name>.f32 under the name llama.cpp's graph gives the same tensor, in the
    // same layout ([token][channel]), so tools/ref_compare.py can compare them one for one.
    const char* dump_dir = getenv("NEO_VIS_DUMP");
    auto stage = [&](const std::string& name, const std::vector<float>& v, size_t n) {
        if (!dump_dir) return;
        if (FILE* f = fopen((std::string(dump_dir) + "/" + name + ".f32").c_str(), "wb")) {
            fwrite(v.data(), 4, n, f);
            fclose(f);
        }
    };
    const double t1 = now_s();
    const int E = p.n_embd, HD = E / p.n_head;
    const int N = N0;  // patches, which are the tokens through the blocks
    // NEO_VIS_THREADS: how many threads the encoder uses; default one per physical core (measured: the second thread of a
    // core makes the matmuls slower, not faster), which also leaves those for the cards' own threads
    static const int nthreads = std::max(1, env_int("NEO_VIS_THREADS", physical_cores()));
    const int M = res.nx * res.ny;  // output tokens after the final merge

    const int K = 3 * p.patch * p.patch;
    // learned 2-D position embedding, resized on the patch grid (48x48 -> px x py, bilinear, ALIGN_CORNERS)
    std::vector<float> pos((size_t)N * E);
    {
        const int npx = p.image_size / p.patch, npy = npx;
        for (int t = 0; t < N; ++t) {
            const int yy = pat_y[t], xx = pat_x[t];
            const float gy = py > 1 ? (float)yy * (npy - 1) / (py - 1) : 0;
            const int y0 = (int)floorf(gy), y1 = std::min(y0 + 1, npy - 1);
            const float fy = gy - y0;
            const float gx = px > 1 ? (float)xx * (npx - 1) / (px - 1) : 0;
            const int x0 = (int)floorf(gx), x1 = std::min(x0 + 1, npx - 1);
            const float fx = gx - x0;
            for (int e = 0; e < E; ++e) {
                const float v00 = im->pos_embd[((size_t)y0 * npx + x0) * E + e];
                const float v01 = im->pos_embd[((size_t)y0 * npx + x1) * E + e];
                const float v10 = im->pos_embd[((size_t)y1 * npx + x0) * E + e];
                const float v11 = im->pos_embd[((size_t)y1 * npx + x1) * E + e];
                const float top = v00 + (v01 - v00) * fx, bot = v10 + (v11 - v10) * fx;
                pos[(size_t)t * E + e] = top + (bot - top) * fy;
            }
        }
    }
    // Vision M-RoPE (ggml_rope_multi, GGML_ROPE_TYPE_VISION, n_dims = HD/2, sections HD/4 each): pair i rotates dims
    // (i, i + HD/2) for i < HD/2, every dim of the head. Pairs below HD/4 use the patch's y, the rest its x, and the
    // frequency index restarts at HD/4. theta advances by repeated multiplication, as ggml_mrope_cache_init does.
    const int nrot = HD / 2, half = nrot / 2;
    std::vector<float> cosv((size_t)N * nrot), sinv((size_t)N * nrot);
    {
        const float theta_scale = powf(10000.0f, -2.0f / (float)nrot);
        for (int t = 0; t < N; ++t) {
            float th_y = (float)pat_y[t], th_x = (float)pat_x[t];
            for (int i = 0; i < nrot; ++i) {
                if (i == half) th_x = (float)pat_x[t];  // section restart (indep_sects)
                const float theta = i < half ? th_y : th_x;
                cosv[(size_t)t * nrot + i] = cosf(theta);
                sinv[(size_t)t * nrot + i] = sinf(theta);
                th_y *= theta_scale;
                th_x *= theta_scale;
            }
        }
    }

    if (card && *card && im->pre_ln_w.empty() && !dump_dir && !g_ref16) {
        VisJob jb;
        jb.N = N, jb.E = E, jb.n_head = p.n_head, jb.n_ff = p.n_ff, jb.proj = p.proj_dim, jb.eps = p.eps;
        jb.pos = pos.data(), jb.patches = patches.data(), jb.K = K, jb.pw0 = im->raw_pw0, jb.pw1 = im->raw_pw1, jb.pb = im->raw_pb;
        jb.cosv = cosv.data(), jb.sinv = sinv.data();
        jb.blk = &im->raw;
        jb.post_w = im->raw_post_w, jb.post_b = im->raw_post_b, jb.mm0_w = im->raw_mm0_w, jb.mm0_b = im->raw_mm0_b, jb.mm2_w = im->raw_mm2_w, jb.mm2_b = im->raw_mm2_b;
        res.embd.resize((size_t)M * p.proj_dim);
        jb.out = res.embd.data();
        if ((*card)(jb)) {
            res.on_card = true;
            res.encode_ms = (now_s() - t1) * 1e3;
            return res;
        }
    }
    im->widen();
    // Patch embedding: two convs summed (mtmd-graph.cpp build_inp_temporal_merge). ggml_conv_2d's weight reshapes to
    // [OC][IC*KH*KW], a plain [E][K] matrix against the patch vector (k = (c*16 + ky)*16 + kx): checked exactly against
    // llama.cpp's im2col and conv outputs (tools/ref_conv_check.py).
    std::vector<float> x((size_t)N * E);
    matmul_mt(im->patch_w.data(), patches.data(), x.data(), E, K, N, nthreads);
    if (!im->patch_w1.empty()) {
        std::vector<float> x1((size_t)N * E);
        matmul_mt(im->patch_w1.data(), patches.data(), x1.data(), E, K, N, nthreads);
        for (size_t i = 0; i < x.size(); ++i) x[i] += x1[i];
    }
    for (int t = 0; t < N; ++t)
        for (int e = 0; e < E; ++e) x[(size_t)t * E + e] += im->patch_b[e];
    stage("patches", patches, patches.size());
    stage("patch_bias", x, x.size());

    for (size_t i = 0; i < x.size(); ++i) x[i] += pos[i];
    stage("inp_pos_emb", x, x.size());
    if (!im->pre_ln_w.empty()) {  // only when the file has one (this projector does not)
        std::vector<float> y(x.size());
        for (int t = 0; t < N; ++t)
            layernorm(&x[(size_t)t * E], im->pre_ln_w.data(), im->pre_ln_b.data(), &y[(size_t)t * E], E, p.eps);
        x.swap(y);
    }

    std::vector<float> h((size_t)N * E), qkv((size_t)N * 3 * E), attn((size_t)N * E), tmp((size_t)N * E);
    std::vector<float> ff((size_t)N * p.n_ff);
    std::vector<float> qh(have_avx2() ? (size_t)4 * N * E : 0);  // the attention's own layout, per head (AVX2 and AVX-512)
    // NEO_VIS_PROF=1: where the time goes (matmuls, attention, the rest), on stderr
    static const bool g_prof = getenv("NEO_VIS_PROF") != nullptr;
    double prof[2] = {0, 0};
    for (int il = 0; il < p.n_layer; ++il) {
        const Impl::Blk& B = im->blk[il];
        par(N, nthreads, [&](int a, int b) {
            for (int t = a; t < b; ++t) layernorm(&x[(size_t)t * E], B.ln1_w.data(), B.ln1_b.data(), &h[(size_t)t * E], E, p.eps);
        });
        { const double q0 = now_s();
        matmul_mt(B.qkv_w.data(), h.data(), qkv.data(), 3 * E, E, N, nthreads);
        prof[0] += now_s() - q0; }
        // the bias, and rope on q and k: pairs (i, i + nrot)
        par(N, nthreads, [&](int a, int b) {
        for (int t = a; t < b; ++t)
            for (int e = 0; e < 3 * E; ++e) qkv[(size_t)t * 3 * E + e] += B.qkv_b[e];
        for (int t = a; t < b; ++t)
            for (int hh = 0; hh < p.n_head; ++hh)
                for (int part = 0; part < 2; ++part) {
                    float* v = &qkv[(size_t)t * 3 * E + (size_t)part * E + (size_t)hh * HD];
                    for (int i = 0; i < nrot; ++i) {
                        const float c = cosv[(size_t)t * nrot + i], s = sinv[(size_t)t * nrot + i];
                        const float a = v[i], b = v[nrot + i];
                        v[i] = a * c - b * s;
                        v[nrot + i] = a * s + b * c;
                    }
                }
        });
        std::fill(attn.begin(), attn.end(), 0.0f);
        const double qa = now_s();
        if (have_avx2()) {
            // Each head's q, k and v made contiguous (qh: q, k, v, then the output, each [head][N][HD]), then jobs of one head
            // and 144 queries over the threads: 16 heads alone, one thread each, left cores idle.
            const size_t HN = (size_t)N * HD, PL = (size_t)p.n_head * HN;
            par(N, nthreads, [&](int a, int b) {
                for (int t = a; t < b; ++t)
                    for (int hh = 0; hh < p.n_head; ++hh)
                        for (int part = 0; part < 3; ++part)
                            memcpy(&qh[part * PL + hh * HN + (size_t)t * HD], &qkv[(size_t)t * 3 * E + (size_t)part * E + (size_t)hh * HD], (size_t)HD * 4);
            });
            const int QC = 144, nc = (N + QC - 1) / QC, jobs = p.n_head * nc;  // 144: whole query blocks at either width
            std::atomic<int> next{0};
            auto work = [&] {
                for (int j; (j = next++) < jobs;) {
                    const int hh = j / nc, lo = (j % nc) * QC, nq = std::min(QC, N - lo);
                    (have_avx512() ? vision::attention_avx512 : vision::attention_avx2)(&qh[hh * HN + (size_t)lo * HD], &qh[PL + hh * HN],
                                                                                      &qh[2 * PL + hh * HN], &qh[3 * PL + hh * HN + (size_t)lo * HD], N, HD, nq);
                }
            };
            std::vector<std::thread> th;
            for (int i = 1; i < std::min(nthreads, jobs); ++i) th.emplace_back(work);
            work();
            for (auto& x : th) x.join();
            par(N, nthreads, [&](int a, int b) {
                for (int t = a; t < b; ++t)
                    for (int hh = 0; hh < p.n_head; ++hh)
                        memcpy(&attn[(size_t)t * E + (size_t)hh * HD], &qh[3 * PL + hh * HN + (size_t)t * HD], (size_t)HD * 4);
            });
        }
        auto head = [&](int hh) {  // the scalar path, for a CPU without AVX2
            std::vector<float> sc(N);
            const float scale = 1.0f / sqrtf((float)HD);
            for (int t = 0; t < N; ++t) {
                const float* q = &qkv[(size_t)t * 3 * E + (size_t)hh * HD];
                float mx = -INFINITY;
                for (int s = 0; s < N; ++s) {
                    const float* k = &qkv[(size_t)s * 3 * E + (size_t)E + (size_t)hh * HD];
                    const float d = dot(q, k, HD) * scale;
                    sc[s] = d;
                    mx = std::max(mx, d);
                }
                float sum = 0;
                for (int s = 0; s < N; ++s) {
                    sc[s] = expf(sc[s] - mx);
                    sum += sc[s];
                }
                float* o = &attn[(size_t)t * E + (size_t)hh * HD];
                for (int s = 0; s < N; ++s) {
                    const float w = sc[s] / sum;
                    const float* v = &qkv[(size_t)s * 3 * E + 2 * (size_t)E + (size_t)hh * HD];
                    for (int i = 0; i < HD; ++i) o[i] += w * v[i];
                }
            }
        };
        if (have_avx2()) {
        } else if (nthreads > 1) {
            std::vector<std::thread> th;
            for (int hh = 0; hh < p.n_head; ++hh) th.emplace_back(head, hh);
            for (auto& th2 : th) th2.join();
        } else {
            for (int hh = 0; hh < p.n_head; ++hh) head(hh);
        }
        prof[1] += now_s() - qa;
        if (il == 0) stage("kqv_out-0", attn, attn.size());
        { const double q0 = now_s();
        matmul_mt(B.out_w.data(), attn.data(), tmp.data(), E, E, N, nthreads);
        prof[0] += now_s() - q0; }
        par(N, nthreads, [&](int a, int b) {
            for (int t = a; t < b; ++t)
                for (int e = 0; e < E; ++e) x[(size_t)t * E + e] += tmp[(size_t)t * E + e] + B.out_b[e];
        });
        if (il == 0) stage("ffn_inp-0", x, x.size());
        par(N, nthreads, [&](int a, int b) {
            for (int t = a; t < b; ++t) layernorm(&x[(size_t)t * E], B.ln2_w.data(), B.ln2_b.data(), &h[(size_t)t * E], E, p.eps);
        });
        { const double q0 = now_s();
        matmul_mt(B.up_w.data(), h.data(), ff.data(), p.n_ff, E, N, nthreads);
        prof[0] += now_s() - q0; }
        par(N, nthreads, [&](int a, int b) {
            for (int t = a; t < b; ++t)
                for (int e = 0; e < p.n_ff; ++e) ff[(size_t)t * p.n_ff + e] = gelu(ff[(size_t)t * p.n_ff + e] + B.up_b[e]);
        });
        { const double q0 = now_s();
        matmul_mt(B.down_w.data(), ff.data(), tmp.data(), E, p.n_ff, N, nthreads);
        prof[0] += now_s() - q0; }
        par(N, nthreads, [&](int a, int b) {
            for (int t = a; t < b; ++t)
                for (int e = 0; e < E; ++e) x[(size_t)t * E + e] += tmp[(size_t)t * E + e] + B.down_b[e];
        });
        stage("layer_out-" + std::to_string(il), x, x.size());
    }
    for (int t = 0; t < N; ++t) layernorm(&x[(size_t)t * E], im->post_ln_w.data(), im->post_ln_b.data(), &h[(size_t)t * E], E, p.eps);
    stage("norm_b-" + std::to_string(p.n_layer), h, h.size());

    // the 2x2 merge: four consecutive patches (one 2x2 block, by the order above) become one token of 4E
    const int EW = 4 * E;
    std::vector<float> merged((size_t)M * EW);
    memcpy(merged.data(), h.data(), (size_t)M * EW * sizeof(float));

    // merger: mm.0 (4E -> 4E, GELU), mm.2 (4E -> proj_dim)
    std::vector<float> m0((size_t)M * EW);
    { const double q0 = now_s();
    matmul_mt(im->mm0_w.data(), merged.data(), m0.data(), EW, EW, M, nthreads);
    prof[0] += now_s() - q0; }
    par(M, nthreads, [&](int a, int b) {
        for (int t = a; t < b; ++t)
            for (int e = 0; e < EW; ++e) m0[(size_t)t * EW + e] = gelu(m0[(size_t)t * EW + e] + im->mm0_b[e]);
    });
    stage("ffn_gelu", m0, m0.size());
    res.embd.resize((size_t)M * p.proj_dim);
    { const double q0 = now_s();
    matmul_mt(im->mm2_w.data(), m0.data(), res.embd.data(), p.proj_dim, EW, M, nthreads);
    prof[0] += now_s() - q0; }
    for (int t = 0; t < M; ++t)
        for (int e = 0; e < p.proj_dim; ++e) res.embd[(size_t)t * p.proj_dim + e] += im->mm2_b[e];
    stage("embd", res.embd, res.embd.size());
    if (g_prof)
        fprintf(stderr, "vision: %d patches: matmul %.2f s, attention %.2f s, rest %.2f s%c", N, prof[0], prof[1],
                now_s() - t1 - prof[0] - prof[1], 10);
    res.encode_ms = (now_s() - t1) * 1e3;
    return res;
}

VisionResult VisionEncoder::encode_rgb(const Image& img) const {
    if (img.w <= 0 || img.h <= 0 || img.rgb.size() != (size_t)img.w * img.h * 3)
        throw std::runtime_error("vision: bad RGB image");
    return encode_image(img);
}

VisionResult VisionEncoder::encode_solid(int w, int h, int r, int g, int b) const {
    Image img;
    img.w = w;
    img.h = h;
    img.rgb.resize((size_t)w * h * 3);
    for (size_t i = 0; i < (size_t)w * h; ++i) {
        img.rgb[i * 3 + 0] = (uint8_t)r;
        img.rgb[i * 3 + 1] = (uint8_t)g;
        img.rgb[i * 3 + 2] = (uint8_t)b;
    }
    return encode_image(img);
}

VisionResult VisionEncoder::encode_file(const std::string& path) const {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error(fmt("vision: cannot open %s", path.c_str()));
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> buf((size_t)n);
    const size_t got = fread(buf.data(), 1, buf.size(), f);
    fclose(f);
    if (got != buf.size()) throw std::runtime_error(fmt("vision: cannot read %s", path.c_str()));
    return encode_bytes(buf.data(), buf.size());
}

}  // namespace neo
