// Project Neo: the vision encoder, on the CPU.
//
// Qwen4-35B-A3B's image input is a separate 447M-parameter encoder (mmproj-*.gguf, clip.projector_type = qwen3vl_merger):
// 27 blocks of 1152-wide attention over 16x16 patches, then a 2x2 spatial merge and a 4608->2048 projection. It runs here
// on the CPU, in the server process, so the cards keep all their VRAM for the text model and one copy of the encoder serves
// every card (docs/VISION-NOTES.md).
//
// The image is resized dynamically, as Qwen3-VL does: smart_resize to a multiple of patch*merge (32), between 8 and 4096
// output tokens, so a detailed image gets more tokens and a small one fewer.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "vision_gpu.h"

namespace neo {

// A decoded image: 8-bit RGB, row-major. Public so the encoder can be driven without a file.
struct Image {
    int w = 0, h = 0;
    std::vector<uint8_t> rgb;  // [h][w][3]
};

struct VisionParams {
    int image_size = 768;       // the encoder's native square; the learned position embedding is 48x48 of these
    int patch = 16;
    int merge = 2;              // spatial merge, 2x2
    int n_embd = 1152;
    int n_head = 16;
    int n_layer = 27;
    int n_ff = 4304;
    int proj_dim = 2048;        // what the text model expects per token
    int min_tokens = 8;         // smart_resize bounds, in output tokens (llama.cpp: 8 and 4096)
    // The encoder costs about 33 ms per token plus 18 us per token squared (measured, docs/VISION-NOTES.md), so a large
    // image would take minutes. 480 tokens is about 20 s on this class of machine; anything bigger is scaled down to fit,
    // which is the same thing smart_resize does for its own limit.
    int max_tokens = 480;
    float eps = 1e-6f;
    float image_mean[3] = {0.5f, 0.5f, 0.5f};
    float image_std[3] = {0.5f, 0.5f, 0.5f};
};

// One encoded image: the tokens the text model consumes, and the grid they form (for M-RoPE).
struct VisionResult {
    int nx = 0, ny = 0;              // output tokens across and down (after the 2x2 merge)
    int n_tokens = 0;                // nx * ny
    int width = 0, height = 0;       // the resized image the encoder saw
    std::vector<float> embd;         // [n_tokens][proj_dim], row-major
    double encode_ms = 0;            // the encoder alone
    bool on_card = false;
    double preprocess_ms = 0;        // decode, resize, normalise
};

// The encoder, loaded once and shared by every card. Thread-safe: encode() serialises on an internal mutex, because the
// encoder is a single resource and images are rare next to text.
class VisionEncoder {
public:
    // throws std::runtime_error with a readable reason
    explicit VisionEncoder(const std::string& mmproj_path);
    ~VisionEncoder();

    const VisionParams& params() const;

    // What an image would become, from its header alone (nothing is decoded): its size, the size it is resized to and the
    // token grid. Throws, with a reason fit for a client, on anything but a readable PNG, JPEG or WebP of a sane size.
    struct Info {
        int w = 0, h = 0, rw = 0, rh = 0, nx = 0, ny = 0;
    };
    Info probe(const uint8_t* data, size_t n) const;

    // An image file (PNG, JPEG or WebP) or raw bytes, encoded. Throws on a bad image.
    VisionResult encode_file(const std::string& path) const;
    // card: where a graphics card computes the blocks (vision_gpu.h); without it, or when it declines, the processor does
    VisionResult encode_bytes(const uint8_t* data, size_t n, const VisRunner* card = nullptr) const;
    // An already decoded image (8-bit RGB), resized and normalised as usual. Throws on a malformed one.
    VisionResult encode_rgb(const Image& img) const;
    // A uniform image of the given 0..255 value, for comparing against llama.cpp's debug tool without an image decoder.
    VisionResult encode_solid(int w, int h, int r, int g, int b) const;

    // smart_resize: the size an image of w x h is resized to, and the tokens that gives. Exposed for tests.
    void target_size(int w, int h, int* out_w, int* out_h) const;

    struct Impl;

private:
    VisionResult encode_image(const struct Image& img, const VisRunner* card = nullptr) const;
    std::unique_ptr<Impl> im;
};

}  // namespace neo
