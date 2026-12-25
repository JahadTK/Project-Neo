// Project Neo: the C API of constrained output that needs no card (constrain.h): the vocabulary, grammars and constraints, and
// the last error of the API. Part of libneo.so; without CUDA it also makes the CPU-only library the tests load
// (NEO_CPU_ONLY in CMakeLists.txt), so they check the very code the server calls.
#include "constrain.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace neo;

namespace neo {
std::string g_open_err;  // why the last call that returns null did (neo_open, neo_vocab_new, the stores)
}

extern "C" {

// why the last neo_open returned null
const char* neo_open_error() { return g_open_err.c_str(); }

// The vocabulary once per process: n tokens' bytes in blob, token i at [offs[i], offs[i + 1]); special[i] != 0 for control
// tokens; n_vocab: the model's (ids from n on are never allowed)
void* neo_vocab_new(const unsigned char* blob, const long* offs, int n, const unsigned char* special, int n_vocab) {
    try {
        std::vector<std::string> t(n);
        std::vector<uint8_t> sp(special, special + n);
        for (int i = 0; i < n; ++i) t[i].assign((const char*)blob + offs[i], offs[i + 1] - offs[i]);
        return new std::shared_ptr<Vocab>(std::make_shared<Vocab>(std::move(t), std::move(sp), n_vocab));
    } catch (const std::exception& e) {
        g_open_err = e.what();
        return nullptr;
    }
}
void neo_vocab_free(void* v) { delete (std::shared_ptr<Vocab>*)v; }
// a compiled grammar (shared, read-only, by every constraint made from it); null with the message in err
void* neo_grammar_new(const char* text, char* err, int cap) {
    try {
        return new std::shared_ptr<const Grammar>(Grammar::compile(text));
    } catch (const std::exception& e) {
        snprintf(err, cap, "%s", e.what());
        return nullptr;
    }
}
// how large it is, in states (about 150 bytes each), for whoever keeps several
long neo_grammar_states(void* g) { return (long)(*(std::shared_ptr<const Grammar>*)g)->st.size(); }
void neo_grammar_free(void* g) { delete (std::shared_ptr<const Grammar>*)g; }
// one answer's constraint: in_think, the reasoning comes first and is free until think_end; eog: the end tokens; tool_open
// >= 0: the answer may instead be tool calls that start with it;
// specials: the control tokens the grammar writes as @0, @1, ...
void* neo_constraint_new(void* vocab, void* grammar, int in_think, int think_end, const int* eog, int n_eog, int tool_open,
                          const int* specials, int n_specials, char* err, int cap) {
    try {
        Constraint::Options o;
        o.in_think = in_think != 0;
        o.think_end = think_end;
        o.eog.assign(eog, eog + n_eog);
        o.tool_open = tool_open;
        o.specials.assign(specials, specials + n_specials);
        return new Constraint(*(std::shared_ptr<Vocab>*)vocab, *(std::shared_ptr<const Grammar>*)grammar, o);
    } catch (const std::exception& e) {
        snprintf(err, cap, "%s", e.what());
        return nullptr;
    }
}
void neo_constraint_free(void* c) { delete (Constraint*)c; }
// for tests and tools without a card: 1 if tok may come next
int neo_constraint_allows(void* c, int tok) {
    try {
        return ((Constraint*)c)->allows(tok) ? 1 : 0;
    } catch (const std::exception&) {
        return -1;
    }
}
int neo_constraint_advance(void* c, int tok) {
    try {
        ((Constraint*)c)->advance(tok);
        return 0;
    } catch (const std::exception&) {
        return -1;
    }
}
int neo_constraint_complete(void* c) { return ((Constraint*)c)->complete() ? 1 : 0; }
// the allowed next tokens as a bitset of (n_vocab + 31) / 32 words; returns the words written
int neo_constraint_mask(void* c, uint32_t* out, int words) {
    try {
        auto* k = (Constraint*)c;
        const int w = std::min(words, (k->n_vocab() + 31) / 32);
        memcpy(out, k->next_allowed(), w * 4);
        return w;
    } catch (const std::exception&) {
        return -1;
    }
}
}  // extern "C"
