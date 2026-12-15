// test_vision: the CPU vision encoder on its own. Loads the mmproj, encodes an image, and prints the token grid, the
// time, and a checksum of the embeddings. Used to measure the encoder before it is wired into the text model, and to
// compare against llama.cpp's mtmd on the same image.
//
//   test_vision MMPROJ.gguf IMAGE [--repeat N] [--dump FILE]
#include "../src/vision.h"
#include "../src/util.h"

#include <cstdio>
#include <cstring>
#include <string>

using namespace solo;

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: test_vision MMPROJ.gguf IMAGE [--repeat N] [--dump FILE]\n");
        return 2;
    }
    const std::string mmproj = argv[1], image = argv[2];
    int repeat = 1, rgb_w = 0, rgb_h = 0;
    std::string dump;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--repeat" && i + 1 < argc) repeat = atoi(argv[++i]);
        else if (a == "--dump" && i + 1 < argc) dump = argv[++i];
        else if (a == "--rgb" && i + 2 < argc) { rgb_w = atoi(argv[++i]); rgb_h = atoi(argv[++i]); }  // IMAGE is raw RGB
    }
    Image raw;
    if (rgb_w > 0) {
        raw.w = rgb_w;
        raw.h = rgb_h;
        raw.rgb.resize((size_t)rgb_w * rgb_h * 3);
        FILE* f = fopen(image.c_str(), "rb");
        if (!f || fread(raw.rgb.data(), 1, raw.rgb.size(), f) != raw.rgb.size()) {
            fprintf(stderr, "cannot read %s as %dx%d RGB\n", image.c_str(), rgb_w, rgb_h);
            return 1;
        }
        fclose(f);
    }

    const double t0 = now_s();
    VisionEncoder enc(mmproj);
    const double load_s = now_s() - t0;
    const VisionParams& p = enc.params();
    printf("encoder: %d blocks, %d wide, %d heads, ff %d, merge %d, %d -> %d\n", p.n_layer, p.n_embd, p.n_head, p.n_ff,
           p.merge, 4 * p.n_embd, p.proj_dim);
    printf("loaded in %.1f s\n", load_s);

    VisionResult r;
    const char* solid = getenv("SOLO_VIS_SOLID");  // "r,g,b" and SOLO_VIS_SIZE: a uniform image, as the reference tool takes
    for (int i = 0; i < repeat; ++i) {
        if (solid) {
            int cr = 128, cg = 128, cb = 128;
            sscanf(solid, "%d,%d,%d", &cr, &cg, &cb);
            const int sz = getenv("SOLO_VIS_SIZE") ? atoi(getenv("SOLO_VIS_SIZE")) : 384;
            r = enc.encode_solid(sz, sz, cr, cg, cb);
        } else if (rgb_w > 0) {
            r = enc.encode_rgb(raw);
        } else {
            r = enc.encode_file(image);
        }
        printf("image %dx%d -> %dx%d patches -> %dx%d tokens (%d), preprocess %.0f ms, encode %.0f ms\n", r.width, r.height,
               r.width / p.patch, r.height / p.patch, r.nx, r.ny, r.n_tokens, r.preprocess_ms, r.encode_ms);
    }
    // a checksum that would change if any value changed: sum and sum of squares, in double
    double s = 0, s2 = 0;
    for (float v : r.embd) {
        s += v;
        s2 += (double)v * v;
    }
    printf("embeddings: %zu values, sum %.6f, sum of squares %.6f\n", r.embd.size(), s, s2);
    // per-token means: if these are all equal the encoder is not distinguishing the patches
    {
        const int E = p.proj_dim;
        printf("per-token mean:");
        for (int t = 0; t < r.n_tokens && t < 8; ++t) {
            double m = 0;
            for (int e = 0; e < E; ++e) m += r.embd[(size_t)t * E + e];
            printf(" %+.4f", m / E);
        }
        printf("\n");
    }
    if (!dump.empty()) {
        FILE* f = fopen(dump.c_str(), "wb");
        if (!f) {
            fprintf(stderr, "cannot write %s\n", dump.c_str());
            return 1;
        }
        fwrite(r.embd.data(), sizeof(float), r.embd.size(), f);
        fclose(f);
        printf("written to %s\n", dump.c_str());
    }
    return 0;
}
