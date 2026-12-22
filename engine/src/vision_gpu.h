// Project Neo: the vision encoder's blocks on the card, in memory that the text model lends between two prompt chunks.
//
// Nothing of the encoder stays on the card: each block's weights (31 MB as they are in the file) come over the link while the block before
// is computed, so it takes no VRAM from the text model. The arithmetic is the processor's (vision.cpp), fp32 throughout, with the
// sums in another order.
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace neo {

struct VisTensor {
    const void* data = nullptr;
    int type = 0;  // ggml's: 0 fp32, 1 fp16, 30 bf16
    size_t n = 0;  // values
};
struct VisBlock {
    VisTensor ln1_w, ln1_b, qkv_w, qkv_b, out_w, out_b, ln2_w, ln2_b, up_w, up_b, down_w, down_b;
};
// one image: its patches [N][K], their position embedding [N][E] and the rotation's tables [N][HD / 2]
struct VisJob {
    int N = 0, E = 0, n_head = 0, n_ff = 0, proj = 0;
    float eps = 0;
    int K = 0;
    const float *patches = nullptr, *pos = nullptr, *cosv = nullptr, *sinv = nullptr;
    VisTensor pw0, pw1, pb;  // the patch convolutions (the second may be missing) and their bias
    const std::vector<VisBlock>* blk = nullptr;
    VisTensor post_w, post_b, mm0_w, mm0_b, mm2_w, mm2_b;
    float* out = nullptr;  // [N / 4][proj]
};
struct VisLent {
    void* p = nullptr;
    size_t n = 0;  // bytes
};
// Whether the lent pieces are enough for this image; run: computes it (the card is the caller's alone meanwhile). lent: four pieces.
bool vision_gpu_fits(const VisJob& j, const VisLent* lent);
void vision_gpu_run(const VisJob& j, const VisLent* lent);
// how the encoder calls it: returns false when the card cannot take the image, and the processor does it
using VisRunner = std::function<bool(const VisJob&)>;

}  // namespace neo
