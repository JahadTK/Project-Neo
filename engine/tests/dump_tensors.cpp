// dump_tensors: run llama.cpp's vision encoder (the reference) and write its intermediate tensors to disk, so our
// encoder can be compared against it value by value. Built against llama.cpp's libmtmd; not part of the engine.
//
//   dump_tensors MODEL MMPROJ OUTDIR (--rgb FILE W H | --synth gray|cb|ramp SIZE) [--max-tokens N] [--names a,b|all]
//
// --rgb takes raw 8-bit RGB (W*H*3 bytes) through llama.cpp's normal path: its own resize and normalisation, then the
// encoder; the final embeddings go to OUTDIR/embd.f32.
// --synth builds a float image and hands it straight to the graph (mtmd_debug_encode_image: no resize, no normalisation).
//
// Every graph node is listed in OUTDIR/graph.txt (index, name, op, shape, source names), and the chosen ones are written
// as OUTDIR/<name>.f32: raw little-endian floats in ggml order (ne[0] fastest).
#include "mtmd.h"
#include "mtmd-helper.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "mtmd-debug.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

namespace {

struct Cb {
    std::string dir;
    bool all = false;
    std::set<std::string> names;
    FILE* graph = nullptr;
    int idx = 0;
};

bool cb_eval(ggml_tensor* t, bool ask, void* ud) {
    auto* cb = (Cb*)ud;
    if (ask) return true;  // see every node, so graph.txt lists them all
    fprintf(cb->graph, "%d %s %s [%ld,%ld,%ld,%ld] type%d", cb->idx++, t->name, ggml_op_desc(t), (long)t->ne[0],
            (long)t->ne[1], (long)t->ne[2], (long)t->ne[3], (int)t->type);
    for (int i = 0; i < GGML_MAX_SRC && t->src[i]; ++i) fprintf(cb->graph, " src%d=%s", i, t->src[i]->name);
    fprintf(cb->graph, "\n");
    if (!cb->all && !cb->names.count(t->name)) return true;
    if (!ggml_is_contiguous(t)) {
        fprintf(cb->graph, "  (not contiguous, not written)\n");
        return true;
    }
    const size_t n = (size_t)ggml_nelements(t);
    std::vector<float> buf(n);
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, buf.data(), 0, n * 4);
    } else if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> h(n);
        ggml_backend_tensor_get(t, h.data(), 0, n * 2);
        for (size_t i = 0; i < n; ++i) buf[i] = ggml_fp16_to_fp32(h[i]);
    } else {
        return true;
    }
    const std::string path = cb->dir + "/" + t->name + ".f32";
    if (FILE* f = fopen(path.c_str(), "wb")) {
        fwrite(buf.data(), 4, n, f);
        fclose(f);
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: dump_tensors MODEL MMPROJ OUTDIR (--rgb FILE W H | --synth KIND SIZE) [--max-tokens N] [--no-fa] [--names a,b|all]\n");
        return 2;
    }
    const char* model = argv[1];
    const char* mmproj = argv[2];
    Cb cb;
    cb.dir = argv[3];
    std::string rgb, synth;
    int W = 0, H = 0, size = 64, max_tokens = 0;
    bool no_fa = false;
    for (int i = 4; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--rgb" && i + 3 < argc) { rgb = argv[++i]; W = atoi(argv[++i]); H = atoi(argv[++i]); }
        else if (a == "--file" && i + 1 < argc) { rgb = argv[++i]; W = 0; }
        else if (a == "--synth" && i + 2 < argc) { synth = argv[++i]; size = atoi(argv[++i]); }
        else if (a == "--max-tokens" && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if (a == "--no-fa") no_fa = true;  // plain fp32 attention (flash attention casts K and V to F16)
        else if (a == "--names" && i + 1 < argc) {
            std::string s = argv[++i];
            if (s == "all") cb.all = true;
            size_t p = 0;
            while (p <= s.size()) {
                size_t q = s.find(',', p);
                if (q == std::string::npos) q = s.size();
                cb.names.insert(s.substr(p, q - p));
                p = q + 1;
            }
        }
    }
    cb.graph = fopen((cb.dir + "/graph.txt").c_str(), "w");
    if (!cb.graph) { fprintf(stderr, "cannot write %s\n", cb.dir.c_str()); return 1; }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.vocab_only = false;
    llama_model* lm = llama_model_load_from_file(model, mp);
    if (!lm) { fprintf(stderr, "cannot load model\n"); return 1; }
    mtmd_context_params p = mtmd_context_params_default();
    p.use_gpu = false;
    p.warmup = false;
    p.n_threads = 16;
    if (max_tokens > 0) p.image_max_tokens = max_tokens;
    if (no_fa) p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    p.cb_eval = cb_eval;
    p.cb_eval_user_data = &cb;
    mtmd_context* ctx = mtmd_init_from_file(mmproj, lm, p);
    if (!ctx) { fprintf(stderr, "cannot load mmproj\n"); return 1; }

    if (!synth.empty()) {
        std::vector<std::vector<float>> img(size, std::vector<float>(size * 3, 0.5f));
        for (int y = 0; y < size; ++y)
            for (int x = 0; x < size; ++x)
                for (int c = 0; c < 3; ++c) {
                    float v = 0.5f;
                    if (synth == "cb") v = ((x / 8 + y / 8) & 1) ? 1.0f : 0.0f;
                    else if (synth == "ramp") v = (float)((x * 7 + y * 13 + c * 29) % 97) / 96.0f;
                    img[y][x * 3 + c] = v;
                }
        mtmd_debug_encode_image(ctx, img);
    } else {
        mtmd_bitmap* bm = nullptr;
        if (W > 0) {
            std::vector<unsigned char> data((size_t)W * H * 3);
            FILE* f = fopen(rgb.c_str(), "rb");
            if (!f || fread(data.data(), 1, data.size(), f) != data.size()) { fprintf(stderr, "cannot read %s\n", rgb.c_str()); return 1; }
            fclose(f);
            bm = mtmd_bitmap_init(W, H, data.data());
        } else {  // --file: an image file, decoded by llama.cpp's helper
            mtmd_helper_bitmap_wrapper bw = mtmd_helper_bitmap_init_from_file(ctx, rgb.c_str(), false, mtmd_helper_init_opt_default());
            bm = bw.bitmap;
            if (!bm) { fprintf(stderr, "cannot decode %s\n", rgb.c_str()); return 1; }
        }
        mtmd_input_chunks* chunks = mtmd_input_chunks_init();
        const char* text = "<__media__>";
        mtmd_input_text it{text, strlen(text), false, true};
        const mtmd_bitmap* bms[1] = {bm};
        if (mtmd_tokenize(ctx, chunks, &it, bms, 1) != 0) { fprintf(stderr, "tokenize failed\n"); return 1; }
        for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
            const mtmd_input_chunk* ch = mtmd_input_chunks_get(chunks, i);
            if (mtmd_input_chunk_get_type(ch) != MTMD_INPUT_CHUNK_TYPE_IMAGE) continue;
            const size_t nt = mtmd_input_chunk_get_n_tokens(ch);
            const mtmd_image_tokens* itk = mtmd_input_chunk_get_tokens_image(ch);
            if (mtmd_encode_chunk(ctx, ch) != 0) { fprintf(stderr, "encode failed\n"); return 1; }
            const float* e = mtmd_get_output_embd(ctx);
            const size_t ne = (size_t)llama_model_n_embd_inp(lm) * nt;
            FILE* o = fopen((cb.dir + "/embd.f32").c_str(), "wb");
            fwrite(e, 4, ne, o);
            fclose(o);
            FILE* m = fopen((cb.dir + "/meta.txt").c_str(), "w");
            fprintf(m, "n_tokens %zu nx %zu ny %zu\n", nt, mtmd_image_tokens_get_nx(itk), mtmd_image_tokens_get_ny(itk));
            fclose(m);
            fprintf(stderr, "encoded %zu tokens (%zu x %zu)\n", nt, mtmd_image_tokens_get_nx(itk), mtmd_image_tokens_get_ny(itk));
        }
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(bm);
    }
    fclose(cb.graph);
    mtmd_free(ctx);
    llama_model_free(lm);
    return 0;
}
