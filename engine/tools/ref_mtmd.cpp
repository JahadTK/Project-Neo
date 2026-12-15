// Project Neo reference tool: llama.cpp (libllama + libmtmd) on a chat prompt with one image, for comparing the
// engine's image path against it. Not part of the engine.
//
//   ref_mtmd MODEL.gguf MMPROJ.gguf IMAGE PROMPT.txt OUT [--gen G] [--max-tokens N] [--think] [--encoder-gpu]
//
// The prompt is the chat template's shape for one user turn: an image, then PROMPT's text; the answer starts after an
// empty reasoning block unless --think. Writes
//   OUT.tokens  the prompt's ids, the image as one image_pad id per image token (what the engine is given)
//   OUT.meta    img_at, nx, ny, n_img, n_prompt, the text position after the image (pos_0 + max(nx, ny))
//   OUT.embd    llama.cpp's image rows, fp32 [n_img][n_embd]
//   OUT.gen     the greedy answer ids, one per line; OUT.txt its text
//   OUT.logits  fp32 [G][n_vocab]: the logits that chose each answer token (row 0 is the prompt's last position)
//
//   ref_mtmd --detok MODEL.gguf IDS.txt   prints the text of a list of ids
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

// REF_DUMP=DIR: each layer's FFN output (ffn_out-N, n_embd per token) of the image's ubatch, to compare with the engine's
// SOLO_DUMP_RES
static int g_dump_n = -1;
static bool dump_cb(ggml_tensor* t, bool ask, void*) {
    const bool want = !strncmp(t->name, "ffn_out-", 8) && g_dump_n > 0 && t->ne[1] == g_dump_n && t->type == GGML_TYPE_F32;
    if (ask) return want;
    if (!want) return true;
    std::vector<float> buf((size_t)ggml_nelements(t));
    ggml_backend_tensor_get(t, buf.data(), 0, buf.size() * 4);
    const std::string path = std::string(getenv("REF_DUMP")) + "/" + t->name + ".f32";
    if (FILE* f = fopen(path.c_str(), "wb")) {
        fwrite(buf.data(), 4, buf.size(), f);
        fclose(f);
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc == 4 && std::string(argv[1]) == "--detok") {  // ref_mtmd --detok MODEL IDS.txt: the text of a list of ids
        llama_backend_init();
        llama_model_params mp = llama_model_default_params();
        mp.vocab_only = true;
        llama_model* lm = llama_model_load_from_file(argv[2], mp);
        if (!lm) return 1;
        const llama_vocab* vocab = llama_model_get_vocab(lm);
        std::ifstream f(argv[3]);
        int v;
        std::string s;
        while (f >> v) {
            char buf[256];
            const int n = llama_token_to_piece(vocab, v, buf, sizeof buf, 0, true);
            if (n > 0) s.append(buf, n);
        }
        fputs(s.c_str(), stdout);
        return 0;
    }
    if (argc < 6) {
        fprintf(stderr, "usage: ref_mtmd MODEL MMPROJ IMAGE PROMPT.txt OUT [--gen G] [--max-tokens N] [--think] [--encoder-gpu]\n");
        return 2;
    }
    const char *model = argv[1], *mmproj = argv[2], *image = argv[3];
    std::string out = argv[5];
    std::string prompt;
    {
        std::ifstream f(argv[4], std::ios::binary);
        std::stringstream s;
        s << f.rdbuf();
        prompt = s.str();
    }
    int gen = 64, max_tokens = 0;
    bool think = false, enc_gpu = false;
    for (int i = 6; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--gen" && i + 1 < argc) gen = atoi(argv[++i]);
        else if (a == "--max-tokens" && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if (a == "--think") think = true;
        else if (a == "--encoder-gpu") enc_gpu = true;
    }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    llama_model* lm = llama_model_load_from_file(model, mp);
    if (!lm) { fprintf(stderr, "cannot load model\n"); return 1; }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 8192;
    cp.n_batch = 2048;
    cp.n_ubatch = 512;
    if (getenv("REF_DUMP")) {
        cp.cb_eval = dump_cb;
        cp.cb_eval_user_data = nullptr;
    }
    llama_context* lctx = llama_init_from_model(lm, cp);
    if (!lctx) { fprintf(stderr, "cannot create context\n"); return 1; }
    const llama_vocab* vocab = llama_model_get_vocab(lm);
    const int V = llama_vocab_n_tokens(vocab);

    mtmd_context_params p = mtmd_context_params_default();
    p.use_gpu = enc_gpu;
    p.n_threads = 16;
    if (max_tokens > 0) p.image_max_tokens = max_tokens;
    mtmd_context* ctx = mtmd_init_from_file(mmproj, lm, p);
    if (!ctx) { fprintf(stderr, "cannot load mmproj\n"); return 1; }

    mtmd_helper_bitmap_wrapper bw = mtmd_helper_bitmap_init_from_file(ctx, image, false, mtmd_helper_init_opt_default());
    if (!bw.bitmap) { fprintf(stderr, "cannot decode %s\n", image); return 1; }
    const std::string text = std::string("<|im_start|>user\n") + mtmd_default_marker() + prompt + "<|im_end|>\n<|im_start|>assistant\n" +
                             (think ? "<think>\n" : "<think>\n\n</think>\n\n");
    mtmd_input_chunks* chunks = mtmd_input_chunks_init();
    mtmd_input_text it{text.c_str(), text.size(), false, true};
    const mtmd_bitmap* bms[1] = {bw.bitmap};
    if (mtmd_tokenize(ctx, chunks, &it, bms, 1) != 0) { fprintf(stderr, "tokenize failed\n"); return 1; }

    std::vector<int> ids;
    int img_at = -1, nx = 0, ny = 0, n_img = 0;
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
        const mtmd_input_chunk* ch = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t n = 0;
            const llama_token* t = mtmd_input_chunk_get_tokens_text(ch, &n);
            ids.insert(ids.end(), t, t + n);
        } else {
            const mtmd_image_tokens* itk = mtmd_input_chunk_get_tokens_image(ch);
            img_at = (int)ids.size();
            n_img = (int)mtmd_input_chunk_get_n_tokens(ch);
            nx = (int)mtmd_image_tokens_get_nx(itk);
            ny = (int)mtmd_image_tokens_get_ny(itk);
            for (int k = 0; k < n_img; ++k) ids.push_back(248056);  // image_pad
        }
    }
    g_dump_n = n_img;
    llama_pos n_past = 0;
    if (mtmd_helper_eval_chunks(ctx, lctx, chunks, 0, 0, 2048, true, &n_past) != 0) { fprintf(stderr, "eval failed\n"); return 1; }
    {
        const int E = llama_model_n_embd_inp(lm);
        FILE* f = fopen((out + ".embd").c_str(), "wb");
        fwrite(mtmd_get_output_embd(ctx), 4, (size_t)n_img * E, f);
        fclose(f);
    }
    {
        FILE* f = fopen((out + ".tokens").c_str(), "w");
        for (int t : ids) fprintf(f, "%d\n", t);
        fclose(f);
        f = fopen((out + ".meta").c_str(), "w");
        fprintf(f, "img_at %d nx %d ny %d n_img %d n_prompt %zu n_past %d\n", img_at, nx, ny, n_img, ids.size(), (int)n_past);
        fclose(f);
    }
    FILE* fl = fopen((out + ".logits").c_str(), "wb");
    FILE* fg = fopen((out + ".gen").c_str(), "w");
    std::string answer;
    for (int g = 0; g < gen; ++g) {
        const float* lg = llama_get_logits_ith(lctx, -1);
        fwrite(lg, 4, V, fl);
        int best = 0;
        for (int k = 1; k < V; ++k)
            if (lg[k] > lg[best]) best = k;
        fprintf(fg, "%d\n", best);
        char buf[256];
        const int n = llama_token_to_piece(vocab, best, buf, sizeof buf, 0, true);
        if (n > 0) answer.append(buf, n);
        if (llama_vocab_is_eog(vocab, best)) break;
        llama_token tok = best;
        if (llama_decode(lctx, llama_batch_get_one(&tok, 1)) != 0) { fprintf(stderr, "decode failed\n"); return 1; }
    }
    fclose(fl);
    fclose(fg);
    FILE* ft = fopen((out + ".txt").c_str(), "w");
    fputs(answer.c_str(), ft);
    fclose(ft);
    printf("prompt %zu tokens (image at %d, %dx%d = %d), answer: %s\n", ids.size(), img_at, nx, ny, n_img, answer.c_str());
    return 0;
}
