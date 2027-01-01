// Project Neo: GPU sampling of logits rows.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace neo {

struct SampleParams {
    float temp = 0.f;   // <= 0: greedy
    int top_k = 0;      // 0: off
    float top_p = 1.f;  // 1: off
    float min_p = 0.f;  // 0: off
};

// The noise of a request's draws is a function of its seed, the place in the text and the token alone: row r of a draw with noise_seed(seed, at) has
// that of place at + r. So an answer with a seed does not depend on its drafts, and the draft layer can draw with the noise its words will be checked with
constexpr uint64_t noise_place() {  // times 0x9E3779B97F4A7C15 it is a row's step, 0x100000001B3 (mod 2^64)
    uint64_t v = 1;
    for (int i = 0; i < 6; ++i) v *= 2 - 0x9E3779B97F4A7C15ull * v;  // the inverse
    return v * 0x100000001B3ull;
}
inline uint64_t noise_seed(uint64_t seed, int at) { return seed + (uint64_t)at * noise_place(); }
// A draft for a sampled answer: the best of logit / temp + noise among the words not less likely than the best one times rel
struct DraftDraw {
    float it = 0.f;    // 1 / temp; 0: the best word
    float cut = 0.f;   // log(rel) temp, below 0
    uint64_t key = 0;  // noise_seed(seed, the draft's place in the text)
};
// one card: the draw from a draft's logits; map: their tokens
void draw_draft(const float* logits, int V, const int* map, const DraftDraw& dd, int* out_tok, float* out_p, cudaStream_t st);

// out_tok[r]: the sampled token of row r; out_p[r] (optional): the top probability of row r at temperature 1
void sample_rows(const float* logits, int rows, int V, const SampleParams& sp, uint64_t seed, int* out_tok,
                 float* out_p, cudaStream_t st);

// Two linked cards: each has the logits of half the vocabulary, and only the first draws. The best of every section of a card's half, with the
// section's sum for the top probability, is all that a draw with a top-k needs of it. best_rows writes them for rows [0, rows) (columns [a, a + m)
// of rows of V logits), sample_best draws from both cards' lists what sample_rows draws from the whole rows (the same noise for the same token; the
// sums of probabilities in another order). A row whose lists cannot tell (more equal logits than a list holds) gives -1.
constexpr int BEST_SEC = 8, BEST_LIST = 64, BEST_K = 40, BEST_W = 2 * BEST_LIST + 4;  // sections of a half, places and least number of a list, words
constexpr int BEST_ROW = BEST_SEC * BEST_W;
// words, tag: instead of best (null then), as value | tag << 32 into the other card's memory, where sample_best looks for them (other null, words its place): no copy to wait for
void best_rows(const float* logits, int rows, int V, int a, int m, float* best, cudaStream_t st, unsigned long long* words = nullptr, unsigned tag = 0,
               bool one = false);  // one: only the best of a section, for greedy draws (drafts)
inline bool best_does(const SampleParams& sp) { return sp.temp <= 0.f || (sp.top_k > 0 && sp.top_k <= BEST_K); }
void sample_best(const float* mine, const float* other, int rows, const SampleParams& sp, uint64_t seed, int* out_tok, float* out_p, cudaStream_t st,
                 const unsigned long long* words = nullptr, unsigned tag = 0);

// Loop guard nudge: subtract val[r] from the logit of token tok[r] in row r (tok[r] < 0: row untouched). Runs only
// when the guard has a penalty to apply, so the plain path launches nothing extra.
struct RowPen {
    int tok[32];
    float val[32];
};
void penalize_rows(float* logits, int rows, int V, const RowPen& p, cudaStream_t st);

// A request's penalties and logit_bias. One entry a token that any of them touches (host memory the card reads in place: nothing of
// it takes VRAM, and nothing runs for a request without them). Row r of a window follows the drafts d[0..r-1], which count as
// written there, so a token is chosen by the same rule with drafts and without. Order: the repetition penalty divides (or, below
// zero, multiplies) the logit, then frequency * count and presence are subtracted and the bias added.
struct AdjEntry {
    int tok;
    float bias;
    int count;  // times in the answer so far
    int flags;  // ADJ_*
};
enum { ADJ_PROMPT = 1, ADJ_CONTROL = 2 };  // in the prompt (for the repetition penalty); a control token (only its bias applies)
struct AdjPar {
    int n = 0;  // entries: every token of d is among them
    float presence = 0, frequency = 0, repetition = 1;
    int d[31];
};
void adjust_rows(float* logits, int rows, int V, const AdjEntry* e, const AdjPar& p, cudaStream_t st);

// Log-probabilities (the API's logprobs): per row, the log-softmax at temperature 1 of the logits as they were sampled
// (loop guard penalty included, no top-k/top-p/min-p), for the row's token and the k most likely tokens (ties: lower id
// first). Runs only for requests that ask for it. chosen: device, one token per row. rows <= LP_ROWS, k <= LP_TOP.
constexpr int LP_TOP = 20;
constexpr int LP_ROWS = 32;
struct TokLogprob {
    int tok;
    float lp;
    int n_top;
    int top[LP_TOP];
    float top_lp[LP_TOP];
};
void logprob_rows(const float* logits, int rows, int V, const int* chosen, int k, TokLogprob* out_host, cudaStream_t st);

// Constrained output (constrain.h): draw row `row` again, among the tokens of `mask` only (host bitset, V bits). The same
// noise as sample_rows with this seed for that row, so when sample_rows' token is allowed it is also this one, and the
// draw is the exact sample of the constrained distribution: top-k, top-p and min-p cut the model's full distribution,
// then the mask applies; if nothing survives both, the cuts are made again over the allowed tokens alone. Writes the
// token to out_tok[row] (device) and returns it. V <= MASK_MAX_V.
constexpr int MASK_MAX_V = 1 << 18;
int sample_row_masked(const float* logits, int row, int V, const SampleParams& sp, uint64_t seed, const uint32_t* mask,
                      int* out_tok, int* host_tok, cudaStream_t st);

}  // namespace neo
