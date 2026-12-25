// Project Neo: expert streaming, for cards whose memory holds only a part of the experts (the 12 GB P100).
//
// All experts lie in pinned system memory, as the card's kernels read them (after the re-arrangements of the load). The card holds
// `slots` of each layer's 256, the ones used last. After the router has chosen a layer's experts, the card itself looks up which are
// missing, gives them the slots used longest ago and copies them in over PCIe; nothing waits for the processor. The expert kernels are
// the ordinary ones, unchanged: they find an expert at base + number * size, and here they are given slot numbers instead of
// expert numbers. So the values, their order and every result are those of a card that holds everything.
// A model whose experts all fit never gets here (Model::ffn_layer).
#pragma once
#include "gemm.h"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace neo {

constexpr int EX_N = 256;          // experts of a layer
constexpr int EX_MIN = 136;        // least slots: a step of 16 tokens needs up to 128 experts at once
constexpr int EX_GOOD = 156;       // slots from which a larger prompt step is worth more than more experts
constexpr int EX_WINDOW[4] = {24576, 16384, 12288, 8192};  // tokens of each conversation's text kept on the card with 1 to 4 at once

// the experts of one model file in pinned system memory, one copy for all cards of the process
struct HostExperts {
    uint8_t* p = nullptr;
    size_t bytes = 0;
    struct Mat {
        size_t off = 0;
        uint32_t type = 0;    // as stored here: the re-arranged type
        size_t eb = 0;        // bytes of an expert
        bool filled = false;
    };
    std::map<std::string, Mat> mats;
    ~HostExperts();
};
bool host_experts_there(const std::string& file);  // another card of this process has them
std::shared_ptr<HostExperts> host_experts(const std::string& file, size_t bytes);  // throws if the memory is not there

struct ExLayer {
    const uint8_t* host[3] = {};  // gate, up, down
    uint8_t* dev[3] = {};
    size_t eb[3] = {};
};

struct ExPlan {
    int c = 0;  // experts to copy in
    int a = 0;  // needed experts whose slots they take
};

struct Experts {
    bool on = false;
    int slots = 0, layers = 0;
    std::shared_ptr<HostExperts> host;
    std::vector<ExLayer> L;
    int *slot_of = nullptr, *exp_of = nullptr;  // [layers][EX_N], the second by slot
    long long* used = nullptr;                  // by slot: the call that last used it * 4096 + its tokens in it, so that after a prompt the
                                                // experts that few of its tokens needed go first
    int *plan = nullptr, *res = nullptr, *fetch = nullptr;       // res [4] (what ExPlan holds), then [EX_N] pairs (expert, slot)
    int* h_plan = nullptr;                                       // pinned copy of a prompt's
    int* cls = nullptr;                                          // [2][EX_N] a prompt's experts: 1 A, 2 B, 3 C (Model::ex_prompt); its slot
    int* ids = nullptr;                                          // [128]: a step's experts as slots
    GTile* tiles[3] = {};                                        // the tiles of A, B and C, with slots for experts
    int* nt[3] = {};
    long long* cnt = nullptr;                                    // device counters: experts asked for, fetched, bytes, layers that fetched, calls
    long long stamp = 0;
    cudaStream_t cs = nullptr;                                   // copies
    cudaEvent_t ready[2] = {}, done[2] = {};
    double hold_gbs = 0, hold_us = 0;                            // test (NEO_EXPERT_GBS, NEO_EXPERT_US): a link that slow
    ~Experts();
};

void ex_open(Experts& X);
// a step of up to 16 tokens: ids: n = tokens * 8 expert numbers. The missing ones get the slots used longest ago and are read in from
// system memory by the card itself; out: the same as slots. Nothing waits for the processor
void ex_load(Experts& X, int layer, const int* ids, int n, int* out, cudaStream_t st);
// a prompt chunk: tiles, n and moff as moe_build_tiles_mixed makes them -> X.tiles, X.nt. Waits for the card
ExPlan ex_plan_prompt(Experts& X, int layer, const int* ids, int n, const GTile* tiles, const int* nt, int moff, cudaStream_t st);
// the experts of C, their matrices [m0, m1) (gate, up, down), copied in once what st has now is done, next to what st does then
void ex_copy(Experts& X, int layer, const ExPlan& p, int m0, int m1, cudaStream_t st);
void ex_wait(Experts& X, int copy, cudaStream_t st);  // st goes on when that copy is there
void ex_reset(Experts& X, cudaStream_t st);  // the first `slots` experts are in the slots

}  // namespace neo
