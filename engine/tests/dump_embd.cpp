// dump llama.cpp's vision embeddings for one image, to compare against our encoder
#include "mtmd.h"
#include "mtmd-helper.h"
#include "llama.h"
#include <cstdio>
#include <cstring>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 5) { fprintf(stderr, "usage: dump_embd MODEL MMPROJ IMAGE OUT.bin\n"); return 2; }
    const char* model = argv[1];
    const char* mmproj = argv[2];
    const char* image = argv[3];
    const char* out = argv[4];
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model* lm = llama_model_load_from_file(model, mp);
    if (!lm) { fprintf(stderr, "cannot load model\n"); return 1; }
    mtmd_context_params p = mtmd_context_params_default();
    p.use_gpu = false;
    mtmd_context* ctx = mtmd_init_from_file(mmproj, lm, p);
    if (!ctx) { fprintf(stderr, "cannot load mmproj\n"); return 1; }
    mtmd_helper_init_opt opt = {};
    mtmd_helper_bitmap_wrapper wrap = mtmd_helper_bitmap_init_from_file(ctx, image, false, opt);
    mtmd_bitmap* bmp = wrap.bitmap;
    if (!bmp) { fprintf(stderr, "cannot load image\n"); return 1; }
    const char* marker = "<__media__>";  // one media marker per bitmap, in the text itself
    mtmd_input_text txt = {marker, strlen(marker), false, false};
    mtmd_input_chunks* chunks = mtmd_input_chunks_init();
    const mtmd_bitmap* bmps[1] = {bmp};
    if (mtmd_tokenize(ctx, chunks, &txt, bmps, 1) != 0) { fprintf(stderr, "tokenize failed\n"); return 1; }
    // the image is its own chunk; the text around it is others
    const mtmd_input_chunk* ch = nullptr;
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
        const mtmd_input_chunk* c = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_IMAGE) { ch = c; break; }
    }
    if (!ch) { fprintf(stderr, "no image chunk\n"); return 1; }
    printf("chunk type %d, n_tokens %zu\n", (int)mtmd_input_chunk_get_type(ch), mtmd_input_chunk_get_n_tokens(ch));
    if (mtmd_encode_chunk(ctx, ch) != 0) { fprintf(stderr, "encode failed\n"); return 1; }
    float* e = mtmd_get_output_embd(ctx);
    const int n = (int)mtmd_input_chunk_get_n_tokens(ch);
    const int E = 2048;
    double s = 0, s2 = 0;
    for (int i = 0; i < n * E; ++i) { s += e[i]; s2 += (double)e[i] * e[i]; }
    printf("embeddings: %d values, sum %.6f, sum of squares %.6f\n", n * E, s, s2);
    FILE* f = fopen(out, "wb");
    fwrite(e, 4, (size_t)n * E, f);
    fclose(f);
    return 0;
}
