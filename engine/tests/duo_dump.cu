// duo_dump: the logits of a fixed text, to compare one card with two working as one (NEO_DUO=<second card>).
//   duo_dump MODEL.gguf TOKENS.txt OUT.f32 [prompt tokens, 6000] [steps, 48]   a prompt, single tokens, then windows of 2 to 8 with a
//                                                                         commit of a part, each followed by the MTP catch-up and a draft
//   duo_dump --cmp A.f32 B.f32     rows, top-1 agreement, mean and largest KL(A || B) and relative difference
#include "../src/model.h"
#include "../src/util.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>
using namespace neo;

static std::vector<float> load(const char* p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error(std::string("cannot read ") + p);
    std::vector<float> v((size_t)f.tellg() / 4);
    f.seekg(0);
    f.read((char*)v.data(), v.size() * 4);
    return v;
}
int main(int argc, char** argv) {
    if (argc == 4 && !strcmp(argv[1], "--cmp")) {
        const auto a = load(argv[2]), b = load(argv[3]);
        const size_t V = 248320, n = a.size() / V;
        if (a.size() != b.size() || !n) return fprintf(stderr, "sizes differ\n"), 1;
        double kls = 0, klm = 0, rs = 0, rm = 0;
        size_t same = 0, at = 0;
        for (size_t r = 0; r < n; ++r) {
            const float *x = &a[r * V], *y = &b[r * V];
            double mx = -1e30, my = -1e30, sx = 0, sy = 0, kl = 0, d = 0, q = 0;
            size_t ix = 0, iy = 0;
            for (size_t i = 0; i < V; ++i) {
                if (x[i] > mx) mx = x[i], ix = i;
                if (y[i] > my) my = y[i], iy = i;
                d += ((double)x[i] - y[i]) * ((double)x[i] - y[i]);
                q += (double)x[i] * x[i];
            }
            for (size_t i = 0; i < V; ++i) sx += exp(x[i] - mx), sy += exp(y[i] - my);
            for (size_t i = 0; i < V; ++i) kl += exp(x[i] - mx) / sx * ((x[i] - mx - log(sx)) - (y[i] - my - log(sy)));
            same += ix == iy;
            kls += kl;
            if (!(kl <= klm)) klm = kl, at = r;
            const double rel = sqrt(d / q);
            rs += rel, rm = std::max(rm, rel);
        }
        printf("rows %zu  same first choice %zu  KL mean %.3e max %.3e (row %zu)  relative difference mean %.3e max %.3e\n", n, same, kls / n, klm, at, rs / n, rm);
        return 0;
    }
    if (argc < 4) return 2;
    std::vector<int> t;
    {
        std::ifstream f(argv[2]);
        int v;
        while (f >> v) t.push_back(v);
    }
    const int P = argc > 4 ? atoi(argv[4]) : 6000, S = argc > 5 ? atoi(argv[5]) : 48;
    ModelOptions mo;
    mo.max_ctx = std::max(16384, (P + 2047) / 1024 * 1024);
    const char* be = getenv("NEO_DUMP_BATCH");  // prompt steps of this size; then only the last one's logits are written
    mo.max_batch = be ? atoi(be) : 1024;
    mo.load_mtp = true;
    mo.logit_rows = 16;
    Model m(argv[1], mo);
    m.warm_up();
    m.reset();
    m.mtp_reset();
    m.set_positions(nullptr, 0, 0);
    FILE* f = fopen(argv[3], "wb");
    std::vector<float> lg((size_t)16 * m.hp.n_vocab);
    auto put = [&](int rows) {
        m.read_logits(rows, lg.data());
        fwrite(lg.data(), 4, (size_t)rows * m.hp.n_vocab, f);
    };
    SampleParams greedy;
    int s[16], p = 0;
    auto draft = [&] {  // the block's own logits, two steps
        for (int k = 0; k < 2; ++k) {
            m.mtp_draft(t[p + k], p + k, k);
            m.sample(1, greedy, 0, s, nullptr);
            printf("%d ", s[0]);
        }
    };
    for (; p < P; p += m.opt.max_batch) {
        const int n = std::min(m.opt.max_batch, P - p);
        m.forward(t.data() + p, n, p, nullptr, false);
        if (!be || p + n == P) put(1);
        m.mtp_catchup(t.data() + p, n, p);
    }
    p = P;
    for (int i = 0; i < S; ++i) {
        m.forward(t.data() + p, 1, p, nullptr, false);
        put(1);
        m.mtp_catchup(t.data() + p, 1, p);
        ++p;
        draft();
    }
    for (int i = 0; i < S; ++i) {
        static const int widest = getenv("NEO_DUMP_WIN") ? atoi(getenv("NEO_DUMP_WIN")) : 8;  // the windows' largest size, up to 16
        const int n = 2 + i % (widest - 1), keep = 1 + (i * 5) % n;
        m.forward(t.data() + p, n, p, nullptr, true, true);
        put(n);
        m.commit(keep);
        m.mtp_catchup(t.data() + p, keep, p);
        p += keep;
        draft();
    }
    printf("\n");
    fclose(f);
    return 0;
}
