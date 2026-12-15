"""logprobs and top_logprobs, OpenAI style.

The engine computes them on the card from the logits it sampled (engine/src/sample.cu, k_logprob): the log-softmax at
temperature 1, before top-k, top-p and min-p, so they are the model's own probabilities whatever the sampling settings.
With drafting, a token's values come from the verify row that decided it. A request that does not ask for them runs
nothing of this.

- Entry: one token's values as the engine hands them over (TokLogprob in engine/src/sample.h).
- Tokens: the bytes of every token id, for "token" and "bytes".
- Collector: one request's entries, split into the reasoning and the answer as the text is, for the response and the stream.
"""
import ctypes

TOP = 20  # LP_TOP in engine/src/sample.h


class Entry(ctypes.Structure):
    _fields_ = [("tok", ctypes.c_int), ("lp", ctypes.c_float), ("n_top", ctypes.c_int),
                ("top", ctypes.c_int * TOP), ("top_lp", ctypes.c_float * TOP)]


def read(e):
    """(token id, logprob, [(id, logprob), ...] most likely first)"""
    return e.tok, float(e.lp), [(e.top[j], float(e.top_lp[j])) for j in range(e.n_top)]


def _byte_decoder():
    """GPT-2's byte-level alphabet: the character that stands for each byte, inverted."""
    keep = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    chars, extra = {}, 0
    for b in range(256):
        if b in keep:
            chars[chr(b)] = b
        else:
            chars[chr(256 + extra)] = b
            extra += 1
    return chars


class Tokens:
    """Every token's bytes: byte-level pieces decoded, control tokens as the text they spell."""

    def __init__(self, vocab, types):
        dec = _byte_decoder()
        self.bytes = []
        self.special = [kind in (3, 4) for kind in types]  # control tokens: never text
        for t, kind in zip(vocab, types):
            if kind in (3, 4) or any(c not in dec for c in t):
                self.bytes.append(t.encode("utf-8"))
            else:
                self.bytes.append(bytes(dec[c] for c in t))

    def of(self, tok):
        return self.bytes[tok] if 0 <= tok < len(self.bytes) else b""


def text(b):
    """A token's text: bytes that are not whole UTF-8 characters are written as \\xNN, as OpenAI does."""
    return b.decode("utf-8", "backslashreplace")


def parse(p, chat):
    """The request's top-k count, or None when it asks for no logprobs. Raises ValueError with a clear message."""
    if chat:
        on, k = p.get("logprobs"), p.get("top_logprobs")
        if on not in (None, True, False):
            raise ValueError("logprobs: must be true or false")
        if k is not None:
            if isinstance(k, bool) or not isinstance(k, int) or not 0 <= k <= TOP:
                raise ValueError(f"top_logprobs: must be a whole number from 0 to {TOP}")
            if not on:
                raise ValueError("top_logprobs: needs logprobs: true")
        return (k or 0) if on else None
    k = p.get("logprobs")
    if k is None or k is False:
        return None
    if k is True:
        return 0
    if not isinstance(k, int) or not 0 <= k <= TOP:
        raise ValueError(f"logprobs: must be a whole number from 0 to {TOP}")
    return k


class Collector:
    """One request's entries in order, as the reasoning and the answer (content and tool calls) split them."""

    def __init__(self, k, tokens, think_end):
        self.k, self.tokens, self.think_end = k, tokens, think_end
        self.think = False
        self.after_think = False  # the newlines right after </think> are not part of the answer's text
        self.parts = {"reasoning": [], "content": []}
        self.sent = {"reasoning": 0, "content": 0}
        self.offset = 0  # text_offset of the next token a stream sends

    def start(self, in_think):
        """A part of the answer begins (generate() is called once per part)."""
        self.think = in_think

    def add(self, tok, entry):
        if entry is None:
            return
        if self.think:
            if tok == self.think_end:
                self.think, self.after_think = False, True
                return
            self.parts["reasoning"].append(entry)
            return
        b = self.tokens.of(tok)
        if self.after_think and b and not b.strip(b"\n"):
            return
        self.after_think = False
        self.parts["content"].append(entry)

    def _chat(self, e):
        tok, lp, top = e
        b = self.tokens.of(tok)
        out = {"token": text(b), "logprob": lp, "bytes": list(b), "top_logprobs": []}
        for t, v in top[:self.k]:
            tb = self.tokens.of(t)
            out["top_logprobs"].append({"token": text(tb), "logprob": v, "bytes": list(tb)})
        return out

    def take(self, kind):
        """The entries of `kind` not yet sent (for a stream chunk)."""
        v = self.parts[kind][self.sent[kind]:]
        self.sent[kind] = len(self.parts[kind])
        return [self._chat(e) for e in v]

    def chat(self, rest=False):
        """The choice's logprobs object; rest: only what a stream has not sent yet."""
        if rest:
            out = {"content": self.take("content")}
            r = self.take("reasoning")
        else:
            out = {"content": [self._chat(e) for e in self.parts["content"]]}
            r = [self._chat(e) for e in self.parts["reasoning"]]
        out["refusal"] = None
        if r:
            out["reasoning_content"] = r
        return out

    def completion(self, rest=False):
        """The legacy completions format: tokens, token_logprobs, top_logprobs (one object per token), text_offset."""
        v = self.parts["reasoning"] + self.parts["content"]
        if rest:
            v = v[self.sent["content"]:]
            self.sent["content"] += len(v)
        out = {"tokens": [], "token_logprobs": [], "top_logprobs": [], "text_offset": []}
        pos = self.offset if rest else 0
        for tok, lp, top in v:
            t = text(self.tokens.of(tok))
            out["tokens"].append(t)
            out["token_logprobs"].append(lp)
            out["top_logprobs"].append({text(self.tokens.of(i)): x for i, x in top[:self.k]} if self.k else None)
            out["text_offset"].append(pos)
            pos += len(t)
        if rest:
            self.offset = pos
        return out
