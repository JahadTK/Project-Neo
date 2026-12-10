// Project Neo reference tool: runs llama.cpp (libllama) on a token sequence and writes what the engine is compared
// against. Not part of the engine.
//   ref_llama MODEL.gguf --tokens IDS.txt | --text FILE [--ctk f16|q8_0] [--ub N] [--gen G] [--out PREFIX]
//             [--tokenize-only] [--ctx N]
// Writes PREFIX.tokens (the prompt ids), PREFIX.logits (fp32 [n_pos][n_vocab], every prompt position),
// PREFIX.gen (greedy continuation ids, one per line, from the prompt's last logits).
#include "llama.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

static std::string slurp(const char* p) {
    std::ifstream f(p, std::ios::binary);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: see source\n");
        return 2;
    }
    std::string model = argv[1], tokens_path, text_path, out = "ref", ctk = "f16";
    int ub = 512, gen = 0, ctx = 8192, skip = 0;
    bool tok_only = false;
    std::string detok;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto val = [&]() { return std::string(argv[++i]); };
        if (a == "--tokens") tokens_path = val();
        else if (a == "--text") text_path = val();
        else if (a == "--ctk") ctk = val();
        else if (a == "--ub") ub = atoi(val().c_str());
        else if (a == "--gen") gen = atoi(val().c_str());
        else if (a == "--ctx") ctx = atoi(val().c_str());
        else if (a == "--skip") skip = atoi(val().c_str());
        else if (a == "--out") out = val();
        else if (a == "--tokenize-only") tok_only = true;
        else if (a == "--detok") { detok = val(); tok_only = true; }
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = tok_only ? 0 : 999;
    mp.vocab_only = tok_only;
    llama_model* m = llama_model_load_from_file(model.c_str(), mp);
    if (!m) { fprintf(stderr, "load failed\n"); return 1; }
    const llama_vocab* vocab = llama_model_get_vocab(m);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    if (!detok.empty()) {
        std::ifstream f(detok);
        int v;
        std::string s;
        while (f >> v) {
            char buf[256];
            int n = llama_token_to_piece(vocab, v, buf, sizeof buf, 0, true);
            if (n > 0) s.append(buf, n);
        }
        printf("%s\n", s.c_str());
        return 0;
    }
    std::vector<llama_token> toks;
    if (!text_path.empty()) {
        std::string t = slurp(text_path.c_str());
        toks.resize(t.size() + 16);
        int n = llama_tokenize(vocab, t.data(), (int)t.size(), toks.data(), (int)toks.size(), false, true);
        if (n < 0) { toks.resize(-n); n = llama_tokenize(vocab, t.data(), (int)t.size(), toks.data(), (int)toks.size(), false, true); }
        toks.resize(n);
    } else {
        std::ifstream f(tokens_path);
        int v;
        while (f >> v) toks.push_back(v);
    }
    {
        FILE* f = fopen((out + ".tokens").c_str(), "w");
        for (auto t : toks) fprintf(f, "%d\n", t);
        fclose(f);
    }
    fprintf(stderr, "%zu prompt tokens\n", toks.size());
    if (tok_only) return 0;

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = ctx;
    cp.n_batch = ub;
    cp.n_ubatch = ub;
    cp.n_seq_max = 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = ctk == "q8_0" ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
    cp.type_v = cp.type_k;
    llama_context* c = llama_init_from_model(m, cp);
    if (!c) { fprintf(stderr, "context failed\n"); return 1; }

    FILE* fl = fopen((out + ".logits").c_str(), "wb");
    llama_batch b = llama_batch_init(ub, 0, 1);
    int pos = 0;
    std::vector<float> last(n_vocab);
    for (size_t s = 0; s < toks.size(); s += ub) {
        int n = (int)std::min<size_t>(ub, toks.size() - s);
        b.n_tokens = n;
        for (int i = 0; i < n; ++i) {
            b.token[i] = toks[s + i];
            b.pos[i] = pos + i;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = 1;
        }
        if (llama_decode(c, b)) { fprintf(stderr, "decode failed\n"); return 1; }
        for (int i = 0; i < n; ++i) {
            const float* lg = llama_get_logits_ith(c, i);
            if ((int)(s + i) >= skip) fwrite(lg, sizeof(float), n_vocab, fl);
            if (s + i + 1 == toks.size()) memcpy(last.data(), lg, n_vocab * 4);
        }
        pos += n;
    }
    fclose(fl);

    FILE* fg = fopen((out + ".gen").c_str(), "w");
    for (int g = 0; g < gen; ++g) {
        int best = 0;
        for (int i = 1; i < n_vocab; ++i) if (last[i] > last[best]) best = i;
        fprintf(fg, "%d\n", best);
        b.n_tokens = 1;
        b.token[0] = best;
        b.pos[0] = pos++;
        b.n_seq_id[0] = 1;
        b.seq_id[0][0] = 0;
        b.logits[0] = 1;
        if (llama_decode(c, b)) { fprintf(stderr, "decode failed\n"); return 1; }
        memcpy(last.data(), llama_get_logits_ith(c, 0), n_vocab * 4);
    }
    fclose(fg);
    fprintf(stderr, "done: %zu prompt logits, %d generated\n", toks.size(), gen);
    llama_batch_free(b);
    llama_free(c);
    llama_model_free(m);
    return 0;
}
