// Project Neo: constrained output. A grammar (text in the EBNF of server/constrain.py, which the server also makes from
// JSON schemas, regular expressions and tool schemas) becomes a byte-level pushdown automaton; a Constraint follows one
// answer through it and says which tokens may come next.
//
// - Grammar: parsed and compiled once (immutable; one per distinct text, shared by every request that uses it).
// - Vocab: every token's bytes and a trie over them (one per process).
// - Constraint: one per conversation's answer. Its caches (the configurations met so far, their byte transitions and
//   token masks) belong to it alone, so constraints of different cards never share mutable state.
//
// The generator uses the TokenConstraint interface only: allows / advance for the tokens it decides, save / restore
// around drafts, and next_allowed() for the rare step whose sampled token is not allowed (it then draws that row again
// with the mask, gen.cpp). That interface is independent of the step loop, so a batched step can call it per conversation.
#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace neo {

// What the generator sees of a constraint.
struct TokenConstraint {
    virtual ~TokenConstraint() = default;
    virtual bool allows(int tok) = 0;     // may tok come next?
    virtual void advance(int tok) = 0;    // tok came (allowed or forced)
    virtual uint64_t save() const = 0;    // the state, for restore (drafts are checked ahead, then the state goes back)
    virtual void restore(uint64_t s) = 0;
    // the next allowed tokens: a bitset of n_vocab bits (bit t of word t / 32), valid until the next call. It may hold
    // tokens allows() refuses (a superset, never less); the generator checks the token it draws.
    virtual const uint32_t* next_allowed() = 0;
    virtual int n_vocab() const = 0;
};

class Vocab {
public:
    // tokens: every id's bytes; special[i] != 0: a control token, never text (the constraint decides those itself)
    Vocab(std::vector<std::string> tokens, std::vector<uint8_t> special, int n_vocab);
    int n_vocab() const { return n_vocab_; }
    const std::string& bytes(int t) const { return toks_[t]; }
    bool special(int t) const { return t < 0 || t >= (int)toks_.size() || special_[t]; }

    struct Trie {
        // node i: children [cbeg[i], cbeg[i + 1]) in cbyte / cnode; tokens ending there [tbeg[i], tbeg[i + 1]) in tok
        std::vector<int> cbeg, cnode, tbeg, tok;
        std::vector<uint8_t> cbyte;
    };
    using Class = std::array<uint64_t, 5>;  // a set of bytes; [4] bit 0: also every whole UTF-8 character of 2 to 4 bytes
    // the tokens made only of bytes in cls (and whole UTF-8 characters, if cls says so), as a bitset, and a trie of all the
    // others; made once per class, and the last 32 used are kept
    struct Split {
        std::vector<uint32_t> inside;
        Trie rest;
    };
    const Trie& trie() const { return all_; }
    std::shared_ptr<const Split> split(const Class& cls);

private:
    std::vector<std::string> toks_;
    std::vector<uint8_t> special_;
    int n_vocab_;
    Trie all_;
    std::mutex mu_;
    std::vector<std::pair<Class, std::shared_ptr<const Split>>> splits_;  // the last used at the end
    void build(Trie& t, const std::vector<int>& ids) const;
};

// The compiled grammar: a Thompson NFA over bytes, with calls between rules.
struct Grammar {
    struct Edge {
        uint8_t lo, hi;
        int to;
    };
    struct State {
        std::vector<Edge> e;
        std::vector<int> eps;
        int call = -1, ret = -1;  // a rule reference: enter rule `call`, come back to `ret`
        bool end = false;         // the end of its rule
    };
    std::vector<State> st;
    std::vector<int> rule_start;
    std::vector<std::string> rule_name;
    int root = -1;
    // parse and compile; throws std::runtime_error with a message that names the place
    static std::shared_ptr<const Grammar> compile(const std::string& text);
};

class Constraint : public TokenConstraint {
public:
    struct Options {
        bool in_think = false;    // the answer starts inside the reasoning, which is free; the grammar starts after think_end
        int think_end = -1;
        std::vector<int> eog;     // the end tokens: allowed once the grammar is complete
        int tool_open = -1;       // >= 0: the answer may instead be tool calls, opened by this token before any other text
        // control tokens the grammar itself places: specials[n] is the token the grammar writes as @n (n < 7). Inside the
        // automaton it is the byte 0xF8 + n, which no text has (tokens with bytes that cannot be in UTF-8 are never text)
        std::vector<int> specials;
    };
    Constraint(std::shared_ptr<Vocab> v, std::shared_ptr<const Grammar> g, Options o);
    bool allows(int tok) override;
    void advance(int tok) override;
    uint64_t save() const override;
    void restore(uint64_t s) override;
    const uint32_t* next_allowed() override;
    int n_vocab() const override { return v_->n_vocab(); }
    bool complete() const;  // the grammar's text is whole (an end token may come)
    int configs() const { return (int)cfg_.size(); }
    struct Counters {
        long checks = 0, masks = 0, mask_hits = 0;
        double mask_ms = 0;
    } counters;

private:
    enum Phase : uint8_t { THINK = 0, ACTIVE = 1, FREE = 2, DEAD = 3 };
    struct Cfg {
        std::vector<uint64_t> th;  // (state << 32 | stack + 1), sorted
        bool accept = false;
        std::unique_ptr<int[]> next;  // 256 transitions, -2 not computed, -1 dead
        int loop = -2;                 // -2 not computed, -1 no loop class, else index into loops_
    };
    struct Stack {
        int ret, parent, depth;
    };
    std::shared_ptr<Vocab> v_;
    std::shared_ptr<const Grammar> g_;
    Options o_;
    Phase phase_;
    bool fresh_ = true;  // nothing but whitespace yet (tool calls may still open)
    int cur_;
    std::vector<Cfg> cfg_;
    std::unordered_map<std::string, int> cfg_ids_;
    std::vector<Stack> stk_;
    std::unordered_map<uint64_t, int> stk_ids_;
    std::vector<Vocab::Class> loops_;
    size_t pairs_ = 0;  // in all configurations
    std::vector<uint32_t> mask_;
    std::vector<std::pair<int, std::vector<uint32_t>>> mask_cache_;  // by config, most recent last

    int closure(std::vector<uint64_t>& seeds);
    int step(int c, uint8_t b);
    int bytes_step(int c, const std::string& s);
    int stack_id(int ret, int parent);
    void fill(int c, uint32_t* bits);
};

}  // namespace neo
