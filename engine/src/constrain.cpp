// Project Neo: constrained output (see constrain.h, server/constrain.py and the README's "Constrained output").
//
// The grammar is compiled to a byte-level NFA with rule calls (a pushdown automaton). The answer's position in it is a
// configuration: the set of (NFA state, return stack) pairs it can be in, after the epsilon closure. Configurations are
// interned, and each one's byte transitions are computed once and kept, so following a token costs a table lookup per
// byte once the configurations near it have been met (a DFA built lazily).
//
// The allowed-token mask of a configuration is found by walking the vocabulary's trie with the transitions, pruning a
// subtree at the first byte that has no transition. Inside free text (a JSON string, say) nearly every token is allowed,
// which would mean walking the whole trie; there the configuration has a loop class, the bytes that lead back to the same
// configuration, and every token made only of them is allowed without a walk (one precomputed bitset per class). Only the
// other tokens are walked. Masks are kept per configuration.
#include "constrain.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <unordered_set>

namespace neo {

namespace {
// Grammars come from requests. What follows keeps one that is broken or made to be slow from taking the server with it: it ends
// with a message instead. Real ones stay far below all of it.
constexpr size_t MAX_TEXT = (size_t)32 << 20;  // bytes of a grammar
constexpr int MAX_NEST = 1000;                 // parentheses in parentheses (the parser and the compiler call themselves)
constexpr int MAX_POSTFIX = 8;                 // * + ? {m,n} one after the other
constexpr size_t MAX_EDGES = 10000000;
constexpr size_t MAX_SPLITS = 32;              // a few MB each
constexpr double MAX_SECONDS = 20;             // to compile one, or to find the tokens that may come next

struct Deadline {
    std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now() + std::chrono::milliseconds((long)(MAX_SECONDS * 1e3));
    unsigned n = 0;
    void check() {
        if ((++n & 1023) == 0 && std::chrono::steady_clock::now() > end) throw std::runtime_error("the grammar takes too long to follow; make it simpler");
    }
};
}  // namespace

// ---------------------------------------------------------------------------------------------------------------- Vocab

Vocab::Vocab(std::vector<std::string> tokens, std::vector<uint8_t> special, int n_vocab)
    : toks_(std::move(tokens)), special_(std::move(special)), n_vocab_(n_vocab) {
    special_.resize(toks_.size(), 1);
    // a token with a byte no UTF-8 text has (0xC0, 0xC1, 0xF5 to 0xFF) is never text: grammars take valid UTF-8 only, and the
    // bytes from 0xF8 up stand for control tokens inside the automaton (Options::specials)
    for (size_t i = 0; i < toks_.size(); ++i)
        for (unsigned char b : toks_[i])
            if (b == 0xC0 || b == 0xC1 || b >= 0xF5) special_[i] = 1;
    std::vector<int> ids;
    for (int i = 0; i < (int)toks_.size() && i < n_vocab_; ++i)
        if (!special_[i] && !toks_[i].empty()) ids.push_back(i);
    build(all_, ids);
}

void Vocab::build(Trie& t, const std::vector<int>& ids_in) const {
    std::vector<int> ids(ids_in);
    std::sort(ids.begin(), ids.end(), [&](int a, int b) { return toks_[a] < toks_[b] || (toks_[a] == toks_[b] && a < b); });
    // nodes in DFS order from the sorted list: a node per distinct prefix
    struct N {
        std::vector<std::pair<uint8_t, int>> ch;
        std::vector<int> tok;
    };
    std::vector<N> nodes(1);
    std::vector<int> path = {0};  // node of each prefix length of the previous token
    std::string prev;
    for (int id : ids) {
        const std::string& s = toks_[id];
        size_t common = 0;
        while (common < s.size() && common < prev.size() && s[common] == prev[common]) ++common;
        path.resize(common + 1);
        for (size_t d = common; d < s.size(); ++d) {
            const int parent = path.back();
            int child = -1;
            if (!nodes[parent].ch.empty() && nodes[parent].ch.back().first == (uint8_t)s[d]) child = nodes[parent].ch.back().second;
            if (child < 0) {
                child = (int)nodes.size();
                nodes.push_back({});
                nodes[parent].ch.push_back({(uint8_t)s[d], child});
            }
            path.push_back(child);
        }
        nodes[path.back()].tok.push_back(id);
        prev = s;
    }
    t.cbeg.assign(1, 0);
    t.tbeg.assign(1, 0);
    t.cbyte.clear();
    t.cnode.clear();
    t.tok.clear();
    for (const N& n : nodes) {
        for (auto& c : n.ch) {
            t.cbyte.push_back(c.first);
            t.cnode.push_back(c.second);
        }
        t.cbeg.push_back((int)t.cbyte.size());
        t.tok.insert(t.tok.end(), n.tok.begin(), n.tok.end());
        t.tbeg.push_back((int)t.tok.size());
    }
}

std::shared_ptr<const Vocab::Split> Vocab::split(const Class& cls) {
    std::lock_guard<std::mutex> l(mu_);
    for (size_t i = splits_.size(); i-- > 0;)
        if (splits_[i].first == cls) {
            std::rotate(splits_.begin() + i, splits_.begin() + i + 1, splits_.end());
            return splits_.back().second;
        }
    auto sp = std::make_shared<Split>();
    sp->inside.assign((n_vocab_ + 31) / 32, 0);
    std::vector<int> rest;
    for (int i = 0; i < (int)toks_.size() && i < n_vocab_; ++i) {
        if (special_[i] || toks_[i].empty()) continue;
        const std::string& s = toks_[i];
        bool in = true;
        for (size_t k = 0; k < s.size() && in;) {
            const unsigned char c = s[k];
            if (c < 0x80 || !(cls[4] & 1)) {
                in = (cls[c >> 6] >> (c & 63)) & 1;
                ++k;
                continue;
            }
            // a whole, valid UTF-8 character (no overlong form, no surrogate, at most U+10FFFF)
            const int n = c >= 0xC2 && c <= 0xDF ? 2 : c >= 0xE0 && c <= 0xEF ? 3 : c >= 0xF0 && c <= 0xF4 ? 4 : 0;
            if (!n || k + n > s.size()) {
                in = false;
                break;
            }
            const unsigned char c1 = s[k + 1];
            const unsigned char lo = c == 0xE0 ? 0xA0 : c == 0xF0 ? 0x90 : 0x80, hi = c == 0xED ? 0x9F : c == 0xF4 ? 0x8F : 0xBF;
            in = c1 >= lo && c1 <= hi;
            for (int j = 2; j < n && in; ++j) in = ((unsigned char)s[k + j] & 0xC0) == 0x80;
            k += n;
        }
        if (in) sp->inside[i >> 5] |= 1u << (i & 31);
        else rest.push_back(i);
    }
    build(sp->rest, rest);
    if (splits_.size() >= MAX_SPLITS) splits_.erase(splits_.begin());
    splits_.emplace_back(cls, std::move(sp));
    return splits_.back().second;
}

// -------------------------------------------------------------------------------------------------------------- Grammar

namespace {

// the grammar's syntax tree
struct Node {
    enum Kind { Range, Seq, Alt, Rep, Ref, Empty } kind;
    uint8_t lo = 0, hi = 0;
    int min = 0, max = 0;  // Rep: max < 0 is unbounded
    std::string name;      // Ref
    std::vector<Node> ch;
    int line = 0;
};

Node range(uint8_t lo, uint8_t hi) {
    Node n{Node::Range};
    n.lo = lo;
    n.hi = hi;
    return n;
}

void utf8(uint32_t c, std::string& out) {
    if (c < 0x80) out += (char)c;
    else if (c < 0x800) out += (char)(0xC0 | c >> 6), out += (char)(0x80 | (c & 63));
    else if (c < 0x10000) out += (char)(0xE0 | c >> 12), out += (char)(0x80 | (c >> 6 & 63)), out += (char)(0x80 | (c & 63));
    else
        out += (char)(0xF0 | c >> 18), out += (char)(0x80 | (c >> 12 & 63)), out += (char)(0x80 | (c >> 6 & 63)),
            out += (char)(0x80 | (c & 63));
}

// code points lo..hi as alternatives of byte-range sequences (UTF-8); surrogates left out
void utf8_ranges(uint32_t lo, uint32_t hi, std::vector<Node>& out) {
    if (lo > hi) return;
    if (lo <= 0xDFFF && hi >= 0xD800) {
        if (lo < 0xD800) utf8_ranges(lo, 0xD7FF, out);
        if (hi > 0xDFFF) utf8_ranges(0xE000, hi, out);
        return;
    }
    static const uint32_t lim[] = {0x7F, 0x7FF, 0xFFFF};
    for (uint32_t b : lim)
        if (lo <= b && hi > b) {
            utf8_ranges(lo, b, out);
            utf8_ranges(b + 1, hi, out);
            return;
        }
    if (hi < 0x80) {
        out.push_back(range((uint8_t)lo, (uint8_t)hi));
        return;
    }
    const int n = hi < 0x800 ? 2 : hi < 0x10000 ? 3 : 4;
    for (int i = 1; i < n; ++i) {
        const uint32_t m = (1u << (6 * i)) - 1;
        if ((lo & ~m) != (hi & ~m)) {
            if ((lo & m) != 0) {
                utf8_ranges(lo, lo | m, out);
                utf8_ranges((lo | m) + 1, hi, out);
                return;
            }
            if ((hi & m) != m) {
                utf8_ranges(lo, (hi & ~m) - 1, out);
                utf8_ranges(hi & ~m, hi, out);
                return;
            }
        }
    }
    std::string a, b;
    utf8(lo, a);
    utf8(hi, b);
    Node s{Node::Seq};
    for (size_t i = 0; i < a.size(); ++i) s.ch.push_back(range((uint8_t)a[i], (uint8_t)b[i]));
    out.push_back(std::move(s));
}

class Parser {
public:
    explicit Parser(const std::string& t) : s(t) {}
    std::vector<std::pair<std::string, Node>> rules;

    void parse() {
        std::unordered_set<std::string> names;
        skip();
        while (i < s.size()) {
            const int ln = line;
            std::string name = ident();
            if (name.empty()) fail("a rule name was expected");
            skip();
            if (s.compare(i, 3, "::=")) fail("'::=' was expected after the rule name '" + name + "'");
            i += 3;
            Node e = alt();
            e.line = ln;
            if (!names.insert(name).second) fail("the rule '" + name + "' is defined twice");
            rules.emplace_back(name, std::move(e));
            skip();
        }
    }

private:
    const std::string& s;
    size_t i = 0;
    int line = 1, nest = 0;

    [[noreturn]] void fail(const std::string& m) const { throw std::runtime_error("grammar line " + std::to_string(line) + ": " + m); }

    void skip() {
        while (i < s.size()) {
            if (s[i] == '\n') ++line, ++i;
            else if (s[i] == ' ' || s[i] == '\t' || s[i] == '\r') ++i;
            else if (s[i] == '#') {
                while (i < s.size() && s[i] != '\n') ++i;
            } else break;
        }
    }
    static bool idc(char c, bool first) { return isalpha((unsigned char)c) || c == '_' || (!first && (isdigit((unsigned char)c) || c == '-')); }
    std::string ident() {
        size_t j = i;
        if (j >= s.size() || !idc(s[j], true)) return "";
        while (j < s.size() && idc(s[j], false)) ++j;
        std::string r = s.substr(i, j - i);
        i = j;
        return r;
    }
    // the start of another rule: name '::='
    bool at_rule() {
        size_t j = i;
        if (j >= s.size() || !idc(s[j], true)) return false;
        while (j < s.size() && idc(s[j], false)) ++j;
        while (j < s.size() && (s[j] == ' ' || s[j] == '\t' || s[j] == '\r' || s[j] == '\n')) ++j;
        return !s.compare(j, 3, "::=");
    }
    uint32_t hexn(int n) {
        uint32_t v = 0;
        for (int k = 0; k < n; ++k, ++i) {
            if (i >= s.size() || !isxdigit((unsigned char)s[i])) fail("a hexadecimal digit was expected in an escape");
            v = v * 16 + (isdigit((unsigned char)s[i]) ? s[i] - '0' : (tolower(s[i]) - 'a' + 10));
        }
        return v;
    }
    // one character of a literal or class (a code point); escapes as in JSON plus \xHH
    uint32_t chr() {
        if (i >= s.size()) fail("the text ends inside a literal or class");
        unsigned char c = s[i];
        if (c == '\\') {
            ++i;
            if (i >= s.size()) fail("the text ends inside an escape");
            const char e = s[i++];
            switch (e) {
            case 'n': return '\n';
            case 'r': return '\r';
            case 't': return '\t';
            case '0': return 0;
            case 'x': return hexn(2);
            case 'u': return hexn(4);
            case 'U': {
                const uint32_t v = hexn(8);
                if (v > 0x10FFFF) fail("\\U above 0010FFFF is no character");  // its bytes would be those that stand for control tokens
                return v;
            }
            default: return (unsigned char)e;  // \\ \" \' \] \[ \- \^ and the like: the character itself
            }
        }
        if (c == '\n') ++line;
        // a UTF-8 sequence in the grammar text: its code point
        int n = c < 0x80 ? 1 : c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
        uint32_t v = n == 1 ? c : n == 2 ? c & 0x1F : n == 3 ? c & 0x0F : c & 0x07;
        ++i;
        for (int k = 1; k < n && i < s.size(); ++k, ++i) v = v << 6 | ((unsigned char)s[i] & 63);
        return v;
    }
    Node literal(char q) {
        ++i;
        Node n{Node::Seq};
        while (true) {
            if (i >= s.size()) fail("a literal is not closed");
            if (s[i] == q) {
                ++i;
                break;
            }
            std::string b;
            utf8(chr(), b);
            for (unsigned char c : b) n.ch.push_back(range(c, c));
        }
        return n;
    }
    // [...] and [^...]: code point ranges, as UTF-8 byte sequences; a negated class is every other code point. Valid UTF-8
    // only, so text can never stop or end in the middle of a character.
    Node cls() {
        ++i;
        bool neg = false;
        if (i < s.size() && s[i] == '^') neg = true, ++i;
        std::vector<std::pair<uint32_t, uint32_t>> rs;
        bool first = true;
        while (true) {
            if (i >= s.size()) fail("a character class is not closed");
            if (s[i] == ']' && !first) {
                ++i;
                break;
            }
            first = false;
            uint32_t a = chr(), b = a;
            if (i + 1 < s.size() && s[i] == '-' && s[i + 1] != ']') {
                ++i;
                b = chr();
                if (b < a) fail("a class range goes backwards");
            }
            rs.push_back({a, b});
        }
        return codepoints(rs, neg);
    }
    static Node codepoints(std::vector<std::pair<uint32_t, uint32_t>> rs, bool neg) {
        std::sort(rs.begin(), rs.end());
        std::vector<std::pair<uint32_t, uint32_t>> use;
        if (!neg) use = rs;
        else {
            const uint32_t top = 0x10FFFF;
            uint32_t at = 0;
            for (auto& r : rs) {
                if (r.first > at) use.push_back({at, std::min(r.first - 1, top)});
                at = std::max(at, r.second + 1);
                if (at > top) break;
            }
            if (at <= top) use.push_back({at, top});
        }
        Node alt{Node::Alt};
        for (auto& r : use) {
            if (r.first > r.second) continue;
            const uint32_t alo = r.first, ahi = std::min<uint32_t>(r.second, 0x7F);
            if (alo <= ahi) alt.ch.push_back(range((uint8_t)alo, (uint8_t)ahi));
            if (r.second >= 0x80) utf8_ranges(std::max<uint32_t>(r.first, 0x80), r.second, alt.ch);
        }
        if (alt.ch.empty()) throw std::runtime_error("a character class matches nothing");
        return alt;
    }
    int number() {
        size_t j = i;
        while (j < s.size() && isdigit((unsigned char)s[j])) ++j;
        if (j == i) fail("a number was expected in {m,n}");
        if (j - i > 6) fail("a repetition count is too large");
        const int v = atoi(s.substr(i, j - i).c_str());
        i = j;
        return v;
    }
    Node atom() {
        skip();
        if (i >= s.size()) fail("the text ends where an expression was expected");
        const char c = s[i];
        if (c == '"' || c == '\'') return literal(c);
        if (c == '[') return cls();
        if (c == '.') {  // any character but a newline
            ++i;
            return codepoints({{'\n', '\n'}}, true);
        }
        if (c == '@' && i + 1 < s.size() && s[i + 1] >= '0' && s[i + 1] <= '6') {  // a control token (Options::specials)
            const uint8_t b = (uint8_t)(0xF8 + (s[i + 1] - '0'));
            i += 2;
            return range(b, b);
        }
        if (c == '(') {
            ++i;
            if (++nest > MAX_NEST) fail("parentheses are nested too deeply");
            Node e = alt();
            --nest;
            skip();
            if (i >= s.size() || s[i] != ')') fail("')' was expected");
            ++i;
            return e;
        }
        std::string name = ident();
        if (name.empty()) fail(std::string("unexpected '") + c + "'");
        Node r{Node::Ref};
        r.name = name;
        r.line = line;
        return r;
    }
    Node postfix() {
        Node a = atom();
        for (int many = 0;; ++many) {
            if (i >= s.size()) return a;
            if (many > MAX_POSTFIX) fail("too many repetitions of one expression");
            const char c = s[i];
            int mn, mx;
            if (c == '*') mn = 0, mx = -1, ++i;
            else if (c == '+') mn = 1, mx = -1, ++i;
            else if (c == '?') mn = 0, mx = 1, ++i;
            else if (c == '{') {
                ++i;
                mn = number();
                mx = mn;
                if (i < s.size() && s[i] == ',') {
                    ++i;
                    mx = (i < s.size() && s[i] == '}') ? -1 : number();
                }
                if (i >= s.size() || s[i] != '}') fail("'}' was expected");
                ++i;
                if (mx >= 0 && mx < mn) fail("{m,n} with n < m");
                if (mn > 10000 || mx > 10000) fail("a repetition count is too large (at most 10000)");
            } else return a;
            Node r{Node::Rep};
            r.min = mn;
            r.max = mx;
            r.ch.push_back(std::move(a));
            a = std::move(r);
        }
    }
    Node seq() {
        Node n{Node::Seq};
        while (true) {
            skip();
            if (i >= s.size() || s[i] == '|' || s[i] == ')' || at_rule()) break;
            n.ch.push_back(postfix());
        }
        if (n.ch.empty()) return Node{Node::Empty};
        if (n.ch.size() == 1) {
            Node one = std::move(n.ch[0]);  // ("? :" would copy it, at every level again)
            return one;
        }
        return n;
    }
    Node alt() {
        Node n{Node::Alt};
        n.ch.push_back(seq());
        while (true) {
            skip();
            if (i < s.size() && s[i] == '|') {
                ++i;
                n.ch.push_back(seq());
            } else break;
        }
        if (n.ch.size() == 1) {
            Node one = std::move(n.ch[0]);
            return one;
        }
        return n;
    }
};

struct Compiler {
    Grammar& g;
    std::unordered_map<std::string, int> ids;
    size_t budget = 2000000;  // NFA states at most (bounded repetition expands)
    size_t edges = 0;

    int add() {
        if (g.st.size() >= budget) throw std::runtime_error("the grammar is too large (bounded repetitions expand into too many states)");
        g.st.emplace_back();
        return (int)g.st.size() - 1;
    }
    // a fragment from a to b
    void frag(const Node& n, int& a, int& b) {
        switch (n.kind) {
        case Node::Empty:
            a = b = add();
            return;
        case Node::Range: {
            a = add();
            b = add();
            g.st[a].e.push_back({n.lo, n.hi, b});
            return;
        }
        case Node::Seq: {
            a = add();
            int at = a;
            for (const Node& c : n.ch) {
                int x, y;
                frag(c, x, y);
                g.st[at].eps.push_back(x);
                at = y;
            }
            b = at;
            return;
        }
        case Node::Alt: {
            a = add();
            b = add();
            // ranges of one byte each straight from a to b (classes are long alternatives of ranges)
            for (const Node& c : n.ch) {
                if (c.kind == Node::Range) {
                    if (++edges > MAX_EDGES) throw std::runtime_error("the grammar is too large (long character classes in bounded repetitions)");
                    g.st[a].e.push_back({c.lo, c.hi, b});
                    continue;
                }
                int x, y;
                frag(c, x, y);
                g.st[a].eps.push_back(x);
                g.st[y].eps.push_back(b);
            }
            return;
        }
        case Node::Rep: {
            a = add();
            int at = a;
            for (int k = 0; k < n.min; ++k) {
                int x, y;
                frag(n.ch[0], x, y);
                g.st[at].eps.push_back(x);
                at = y;
            }
            if (n.max < 0) {
                const int loop = add();
                g.st[at].eps.push_back(loop);
                int x, y;
                frag(n.ch[0], x, y);
                g.st[loop].eps.push_back(x);
                g.st[y].eps.push_back(loop);
                b = add();
                g.st[loop].eps.push_back(b);
            } else {
                b = add();
                for (int k = n.min; k < n.max; ++k) {
                    int x, y;
                    frag(n.ch[0], x, y);
                    g.st[at].eps.push_back(x);
                    g.st[at].eps.push_back(b);
                    at = y;
                }
                g.st[at].eps.push_back(b);
            }
            return;
        }
        case Node::Ref: {
            auto it = ids.find(n.name);
            if (it == ids.end())
                throw std::runtime_error("grammar line " + std::to_string(n.line) + ": the rule '" + n.name + "' is not defined");
            a = add();
            b = add();
            g.st[a].call = it->second;
            g.st[a].ret = b;
            return;
        }
        }
    }
};

}  // namespace

std::shared_ptr<const Grammar> Grammar::compile(const std::string& text) {
    if (text.size() > MAX_TEXT) throw std::runtime_error("the grammar is too large (more than 32 MB of text)");
    Parser p(text);
    p.parse();
    Deadline limit;
    auto g = std::make_shared<Grammar>();
    Compiler c{*g};
    for (size_t k = 0; k < p.rules.size(); ++k) {
        c.ids[p.rules[k].first] = (int)k;
        g->rule_name.push_back(p.rules[k].first);
    }
    if (!c.ids.count("root")) throw std::runtime_error("the grammar has no rule 'root'");
    g->rule_start.resize(p.rules.size());
    for (size_t k = 0; k < p.rules.size(); ++k) {
        int a, b;
        c.frag(p.rules[k].second, a, b);
        g->rule_start[k] = a;
        g->st[b].end = true;
    }
    g->root = c.ids["root"];
    // left recursion: a rule that can reach a call of itself without consuming a byte would grow the stack forever.
    // nullable rules first (a fixpoint), then the calls each rule can make before its first byte.
    const int R = (int)p.rules.size();
    std::vector<char> nullable(R, 0);
    auto reach = [&](int r, std::vector<int>* calls) {
        // states reachable from the rule's start without a byte; true if its end is among them
        std::vector<int> work = {g->rule_start[r]};
        std::unordered_set<int> seen(work.begin(), work.end());
        bool end = false;
        while (!work.empty()) {
            limit.check();
            const int s = work.back();
            work.pop_back();
            const Grammar::State& S = g->st[s];
            end |= S.end;
            auto go = [&](int t) {
                if (seen.insert(t).second) work.push_back(t);
            };
            for (int t : S.eps) go(t);
            if (S.call >= 0) {
                if (calls) calls->push_back(S.call);
                if (nullable[S.call]) go(S.ret);
            }
        }
        return end;
    };
    for (bool changed = true; changed;) {
        changed = false;
        for (int r = 0; r < R; ++r)
            if (!nullable[r] && reach(r, nullptr)) nullable[r] = 1, changed = true;
    }
    std::vector<std::vector<int>> first(R);
    for (int r = 0; r < R; ++r) reach(r, &first[r]);
    std::vector<int> color(R, 0);
    std::vector<std::pair<int, size_t>> path;  // depth first: a rule, and which of its calls is next
    for (int r = 0; r < R; ++r) {
        if (color[r]) continue;
        path.push_back({r, 0});
        color[r] = 1;
        while (!path.empty()) {
            const int at = path.back().first;
            if (path.back().second == first[at].size()) {
                color[at] = 2;
                path.pop_back();
                continue;
            }
            const int q = first[at][path.back().second++];
            if (color[q] == 1) throw std::runtime_error("the rule '" + g->rule_name[q] + "' is left-recursive (it can call itself before reading anything)");
            if (color[q] == 0) color[q] = 1, path.push_back({q, 0});
        }
    }
    return g;
}

// ----------------------------------------------------------------------------------------------------------- Constraint

namespace {
constexpr int MAX_CFG = 200000;    // configurations one constraint may meet
constexpr int MAX_THREADS = 4096;  // pairs in one configuration
constexpr int MAX_DEPTH = 4096;    // nesting
constexpr size_t MAX_PAIRS = (size_t)16 << 20;  // pairs in all configurations, and return stacks: a few hundred MB
constexpr size_t MASK_CACHE = 32;
inline bool is_ws(unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }
}  // namespace

Constraint::Constraint(std::shared_ptr<Vocab> v, std::shared_ptr<const Grammar> g, Options o)
    : v_(std::move(v)), g_(std::move(g)), o_(std::move(o)) {
    phase_ = o_.in_think && o_.think_end >= 0 ? THINK : ACTIVE;
    std::vector<uint64_t> seeds = {(uint64_t)g_->rule_start[g_->root] << 32};  // stack 0 (+1 encoded): the root's
    cur_ = closure(seeds);
    if (cur_ < 0) throw std::runtime_error("the grammar's root matches nothing");
    mask_.assign((v_->n_vocab() + 31) / 32, 0);
}

int Constraint::stack_id(int ret, int parent) {
    const uint64_t key = (uint64_t)(uint32_t)ret << 32 | (uint32_t)(parent + 1);
    auto it = stk_ids_.find(key);
    if (it != stk_ids_.end()) return it->second;
    const int depth = parent < 0 ? 1 : stk_[parent].depth + 1;
    stk_.push_back({ret, parent, depth});
    stk_ids_[key] = (int)stk_.size() - 1;
    return (int)stk_.size() - 1;
}

// seeds: (state << 32 | stack + 1); returns the interned configuration, -1 when nothing can follow
int Constraint::closure(std::vector<uint64_t>& seeds) {
    std::unordered_set<uint64_t> seen;
    std::vector<uint64_t> work, out;
    bool accept = false;
    for (uint64_t x : seeds)
        if (seen.insert(x).second) work.push_back(x);
    while (!work.empty()) {
        const uint64_t x = work.back();
        work.pop_back();
        const int s = (int)(x >> 32), k = (int)(uint32_t)x - 1;
        const Grammar::State& S = g_->st[s];
        auto go = [&](int t, int kk) {
            const uint64_t y = (uint64_t)t << 32 | (uint32_t)(kk + 1);
            if (seen.insert(y).second) work.push_back(y);
        };
        if (!S.e.empty()) out.push_back(x);
        for (int t : S.eps) go(t, k);
        if (S.call >= 0) {
            const int nk = stack_id(S.ret, k);
            if (stk_[nk].depth <= MAX_DEPTH) go(g_->rule_start[S.call], nk);
        }
        if (S.end) {
            if (k < 0) accept = true;
            else go(stk_[k].ret, stk_[k].parent);
        }
        if (seen.size() > (size_t)MAX_THREADS * 8) throw std::runtime_error("the constraint is too ambiguous (too many ways to read the text so far)");
    }
    if (out.empty() && !accept) return -1;
    if (out.size() > (size_t)MAX_THREADS) throw std::runtime_error("the constraint is too ambiguous (too many ways to read the text so far)");
    std::sort(out.begin(), out.end());
    std::string key((const char*)out.data(), out.size() * 8);
    key += accept ? '1' : '0';
    auto it = cfg_ids_.find(key);
    if (it != cfg_ids_.end()) return it->second;
    pairs_ += out.size();
    if ((int)cfg_.size() >= MAX_CFG || pairs_ > MAX_PAIRS || stk_.size() > MAX_PAIRS) throw std::runtime_error("the constraint met too many states (the grammar is too large for this answer)");
    Cfg c;
    c.th = std::move(out);
    c.accept = accept;
    cfg_.push_back(std::move(c));
    cfg_ids_.emplace(std::move(key), (int)cfg_.size() - 1);
    return (int)cfg_.size() - 1;
}

int Constraint::step(int c, uint8_t b) {
    Cfg* C = &cfg_[c];
    if (!C->next) {
        C->next.reset(new int[256]);
        std::fill(C->next.get(), C->next.get() + 256, -2);
    }
    int v = C->next[b];
    if (v != -2) return v;
    std::vector<uint64_t> seeds;
    for (uint64_t x : C->th) {
        const Grammar::State& S = g_->st[x >> 32];
        for (const Grammar::Edge& e : S.e)
            if (e.lo <= b && b <= e.hi) seeds.push_back((uint64_t)e.to << 32 | (x & 0xffffffffu));
    }
    v = seeds.empty() ? -1 : closure(seeds);
    cfg_[c].next[b] = v;  // cfg_ may have grown: index again
    return v;
}

int Constraint::bytes_step(int c, const std::string& s) {
    for (unsigned char b : s) {
        if (c < 0) return -1;
        c = step(c, b);
    }
    return c;
}

bool Constraint::complete() const { return phase_ == ACTIVE && cur_ >= 0 && cfg_[cur_].accept; }

bool Constraint::allows(int tok) {
    counters.checks++;
    if (phase_ == THINK || phase_ == FREE) return true;
    if (phase_ == DEAD) return std::find(o_.eog.begin(), o_.eog.end(), tok) != o_.eog.end();
    if (std::find(o_.eog.begin(), o_.eog.end(), tok) != o_.eog.end()) return cfg_[cur_].accept;
    for (size_t n = 0; n < o_.specials.size(); ++n)
        if (tok == o_.specials[n]) return step(cur_, (uint8_t)(0xF8 + n)) >= 0;
    if (tok == o_.tool_open) return fresh_;
    if (v_->special(tok)) return false;
    return bytes_step(cur_, v_->bytes(tok)) >= 0;
}

void Constraint::advance(int tok) {
    if (phase_ == THINK) {
        if (tok == o_.think_end) phase_ = ACTIVE;
        return;
    }
    if (phase_ != ACTIVE) return;
    for (size_t n = 0; n < o_.specials.size(); ++n)
        if (tok == o_.specials[n]) {
            const int nc = step(cur_, (uint8_t)(0xF8 + n));
            if (nc < 0) phase_ = DEAD;
            else cur_ = nc, fresh_ = false;
            return;
        }
    if (tok == o_.tool_open && fresh_) {
        phase_ = FREE;
        return;
    }
    if (v_->special(tok)) return;  // an end token: nothing follows it
    const std::string& b = v_->bytes(tok);
    const int n = bytes_step(cur_, b);
    if (n < 0) {
        phase_ = DEAD;  // a forced token the grammar does not take: only an end token is allowed from here
        return;
    }
    if (fresh_)
        for (unsigned char c : b) fresh_ &= is_ws(c);
    cur_ = n;
}

uint64_t Constraint::save() const { return (uint64_t)phase_ << 40 | (uint64_t)fresh_ << 32 | (uint32_t)cur_; }

void Constraint::restore(uint64_t s) {
    phase_ = (Phase)(s >> 40);
    fresh_ = (s >> 32) & 1;
    cur_ = (int)(uint32_t)s;
}

void Constraint::fill(int c, uint32_t* bits) {
    Cfg& C = cfg_[c];
    if (C.loop == -2) {
        Vocab::Class cls{};
        bool any = false;
        for (int b = 0; b < 256; ++b)
            if (step(c, (uint8_t)b) == c) cls[b >> 6] |= 1ull << (b & 63), any = true;
        // whole characters of 2, 3 and 4 bytes that also come back here: then every whole UTF-8 character is taken to (a
        // class that leaves some of them out makes the mask a superset, which the generator's check of the drawn token
        // corrects: gen.cpp)
        static const char* wide[] = {"\xC3\xA9", "\xD0\xB4", "\xE4\xB8\xAD", "\xE2\x82\xAC", "\xF0\x9F\x98\x80"};
        bool all = true;
        for (const char* w : wide) all &= bytes_step(c, w) == c;
        if (all) cls[4] = 1, any = true;
        if (any) {
            loops_.push_back(cls);
            cfg_[c].loop = (int)loops_.size() - 1;
        } else cfg_[c].loop = -1;
    }
    const int loop = cfg_[c].loop;
    std::shared_ptr<const Vocab::Split> sp;
    const Vocab::Trie* t = &v_->trie();
    if (loop >= 0) {
        sp = v_->split(loops_[loop]);
        memcpy(bits, sp->inside.data(), sp->inside.size() * 4);
        t = &sp->rest;
    }
    // depth-first over the trie with the configuration reached at each node
    std::vector<std::pair<int, int>> work = {{0, c}};
    Deadline limit;
    while (!work.empty()) {
        const auto [node, cc] = work.back();
        work.pop_back();
        for (int k = t->cbeg[node]; k < t->cbeg[node + 1]; ++k) {
            limit.check();
            const int nc = step(cc, t->cbyte[k]);
            if (nc < 0) continue;
            const int ch = t->cnode[k];
            for (int j = t->tbeg[ch]; j < t->tbeg[ch + 1]; ++j) bits[t->tok[j] >> 5] |= 1u << (t->tok[j] & 31);
            if (t->cbeg[ch] < t->cbeg[ch + 1]) work.push_back({ch, nc});
        }
    }
}

const uint32_t* Constraint::next_allowed() {
    counters.masks++;
    const auto t0 = std::chrono::steady_clock::now();
    auto set = [&](int t) {
        if (t >= 0 && t < v_->n_vocab()) mask_[t >> 5] |= 1u << (t & 31);
    };
    if (phase_ == THINK || phase_ == FREE) {
        std::fill(mask_.begin(), mask_.end(), ~0u);
        return mask_.data();
    }
    std::fill(mask_.begin(), mask_.end(), 0u);
    if (phase_ == ACTIVE) {
        auto it = std::find_if(mask_cache_.begin(), mask_cache_.end(), [&](auto& e) { return e.first == cur_; });
        if (it != mask_cache_.end()) {
            counters.mask_hits++;
            mask_ = it->second;
            auto e = std::move(*it);
            mask_cache_.erase(it);
            mask_cache_.push_back(std::move(e));
        } else {
            fill(cur_, mask_.data());
            if (mask_cache_.size() >= MASK_CACHE) mask_cache_.erase(mask_cache_.begin());
            mask_cache_.emplace_back(cur_, mask_);
        }
        if (cfg_[cur_].accept)
            for (int t : o_.eog) set(t);
        if (fresh_) set(o_.tool_open);
        for (size_t n = 0; n < o_.specials.size(); ++n)
            if (step(cur_, (uint8_t)(0xF8 + n)) >= 0) set(o_.specials[n]);
    }
    bool any = false;
    for (uint32_t w : mask_) any |= w != 0;
    if (!any || phase_ == DEAD)
        for (int t : o_.eog) set(t);  // nothing can follow: the answer ends
    counters.mask_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return mask_.data();
}

}  // namespace neo
