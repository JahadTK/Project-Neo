// test_vision_text: an image through the CPU encoder into the text model, end to end.
//
//   test_vision_text MODEL.gguf MMPROJ.gguf IMAGE [--prompt TEXT] [--gen N]
//
// Builds the prompt the way the chat template does for an image (vision_start, image_pad repeated once per encoder token,
// vision_end), encodes the image, and runs the text model with the image's rows at those positions. Prints the answer, so it
// can be compared with llama.cpp's llama-mtmd-cli on the same image and prompt.
#include "../src/vision.h"
#include "../src/util.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

using namespace solo;

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: test_vision_text MODEL.gguf MMPROJ.gguf IMAGE [--prompt TEXT] [--gen N] [--lib PATH]\n");
        return 2;
    }
    const std::string model = argv[1], mmproj = argv[2], image = argv[3];
    std::string prompt = "Describe this image in one sentence.", lib = "./libsolo_api.so";
    int gen = 40;
    for (int i = 4; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (a == "--gen" && i + 1 < argc) gen = atoi(argv[++i]);
        else if (a == "--lib" && i + 1 < argc) lib = argv[++i];
    }
    setenv("SOLO_KV_STREAM", "1", 0);

    // 1. the encoder
    VisionEncoder enc(mmproj);
    const VisionResult vr = enc.encode_file(image);
    printf("image %dx%d -> %dx%d tokens (%d), encode %.0f ms\n", vr.width, vr.height, vr.nx, vr.ny, vr.n_tokens, vr.encode_ms);

    // 2. the text model, through the C API the server uses
    void* L = dlopen(lib.c_str(), RTLD_NOW);
    if (!L) { fprintf(stderr, "cannot load %s: %s\n", lib.c_str(), dlerror()); return 2; }
    auto open_ = (void*(*)(const char*, int, int, int, int))dlsym(L, "solo_open");
    auto set_dev = (void(*)(void*))dlsym(L, "solo_set_device");
    auto request = (void(*)(void*, const int*, int, int, const int*, int))dlsym(L, "solo_request");
    auto prefill = (int(*)(void*, const int*, int, float, int, float, float, unsigned long long, int*))dlsym(L, "solo_prefill");
    auto prefill_embd = (void(*)(void*, const float*, int))dlsym(L, "solo_prefill_embd");
    auto prefill_pos = (void(*)(void*, const int*, int))dlsym(L, "solo_prefill_pos");
    auto n_embd = (int(*)(void*))dlsym(L, "solo_n_embd");
    auto step = (int(*)(void*, int*, int))dlsym(L, "solo_step");
    auto close_ = (void(*)(void*))dlsym(L, "solo_close");
    auto err = (const char*(*)())dlsym(L, "solo_open_error");
    if (!prefill_embd) { fprintf(stderr, "this library has no image input (solo_prefill_embd)\n"); return 2; }
    void* h = open_(model.c_str(), 65536, 0, 1, 1);
    if (!h) { fprintf(stderr, "open failed: %s\n", err()); return 1; }
    if (set_dev) set_dev(h);
    const int E = n_embd(h);
    if (E != 2048) { fprintf(stderr, "unexpected width %d\n", E); return 1; }

    // 3. the prompt: the template's shape for one image, with the placeholder repeated once per encoder token
    //    < |im_start|>user\n< |vision_start|>< |image_pad|> x n< |vision_end|>TEXT< |im_end|>\n< |im_start|>assistant\n
    const int TOK_VS = 248053, TOK_VE = 248054, TOK_PAD = 248056, TOK_IMSTART = 248045, TOK_IMEND = 248044;
    std::vector<int> ids;
    ids.push_back(TOK_IMSTART);
    for (int c : std::string("user\n")) ids.push_back(c);
    ids.push_back(TOK_VS);
    const int img_at = (int)ids.size();
    for (int i = 0; i < vr.n_tokens; ++i) ids.push_back(TOK_PAD);
    ids.push_back(TOK_VE);
    for (char c : prompt) ids.push_back((unsigned char)c);
    ids.push_back(TOK_IMEND);
    for (int c : std::string("\n")) ids.push_back(c);
    ids.push_back(TOK_IMSTART);
    for (int c : std::string("assistant\n")) ids.push_back(c);
    printf("prompt: %zu tokens, image at %d, %d image tokens\n", ids.size(), img_at, vr.n_tokens);

    // 4. the rows: one per prompt token; the image's positions take the encoder's output, the rest are zero (unused)
    std::vector<float> rows((size_t)ids.size() * E, 0.0f);
    memcpy(&rows[(size_t)img_at * E], vr.embd.data(), (size_t)vr.n_tokens * E * 4);
    prefill_embd(h, rows.data(), (int)ids.size());

    // 5. the M-RoPE positions, as llama.cpp's mtmd sets them: the image's tokens take (t = pos_0, y = row, x = column) from
    //    the 2-D grid, and the text after the image continues at pos_0 + max(nx, ny). Text tokens are sequential.
    const int n = (int)ids.size();
    std::vector<int> pt(n), ph(n), pw(n), ps(n);
    const int pos_0 = img_at;
    const int advance = std::max(vr.nx, vr.ny);
    for (int i = 0; i < n; ++i) {
        if (i < img_at) {
            pt[i] = ph[i] = pw[i] = ps[i] = i;
        } else if (i < img_at + vr.n_tokens) {
            const int k = i - img_at;
            pt[i] = pos_0;
            ph[i] = pos_0 + k / vr.nx;   // row
            pw[i] = pos_0 + k % vr.nx;   // column
            ps[i] = pos_0;
        } else {
            pt[i] = ph[i] = pw[i] = ps[i] = pos_0 + advance + (i - img_at - vr.n_tokens);
        }
    }
    std::vector<int> pos4;
    pos4.insert(pos4.end(), pt.begin(), pt.end());
    pos4.insert(pos4.end(), ph.begin(), ph.end());
    pos4.insert(pos4.end(), pw.begin(), pw.end());
    pos4.insert(pos4.end(), ps.begin(), ps.end());
    if (prefill_pos) prefill_pos(h, pos4.data(), n);

    request(h, nullptr, 0, gen, nullptr, 0);
    int comp = 0;
    const int first = prefill(h, ids.data(), (int)ids.size(), 0.f, 0, 1.f, 0.f, 1, &comp);
    if (first < 0) { fprintf(stderr, "prefill failed\n"); return 1; }
    std::vector<int> out{first};
    while ((int)out.size() < gen) {
        int buf[64];
        const int k = step(h, buf, 64);
        if (k <= 0) break;
        for (int i = 0; i < k && (int)out.size() < gen; ++i) out.push_back(buf[i]);
    }
    printf("answer ids:");
    for (int t : out) printf(" %d", t);
    printf("\n");
    close_(h);
    return 0;
}
