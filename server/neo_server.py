#!/usr/bin/env python3
"""Project Neo OpenAI-compatible server: /v1/chat/completions (streaming and not), /v1/completions, /v1/models,
/health. One request at a time on one P100.

The tokenizer and the chat template come from the GGUF itself: GPT-2 byte-level BPE built from the file's vocab and
merges with the qwen35 split pattern (what llama.cpp uses for pre-tokenizer 'qwen4'), and the file's Jinja template
rendered with reasoning_effort (off / low / high / xhigh).

usage: neo_server.py MODEL.gguf [--port 8094] [--ctx 65536] [--reasoning-effort xhigh] [--no-mtp] [--no-lookup]
"""
import argparse
import collections
import contextlib
import ctypes
import hashlib
import json
import os
import signal
import socket
import struct
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import jinja2
import jinja2.ext
import jinja2.nodes
import anthropic_api
import constrain
import images
import logprobs
import metrics
import monitor
import pool
import serving
import tool_calls
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers

QWEN35_SPLIT = (r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|"
                r" ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")


def read_gguf_kv(path):
    """The key/value section of a GGUF (tensor infos are not needed here)."""
    sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    fm = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    with open(path, "rb") as f:
        def rstr():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", "replace")

        def rval(t):
            if t in sz:
                return struct.unpack("<" + fm[t], f.read(sz[t]))[0]
            if t == 8:
                return rstr()
            if t == 9:
                et, n = struct.unpack("<IQ", f.read(12))
                if et in sz:
                    return list(struct.unpack("<" + fm[et] * n, f.read(sz[et] * n)))
                return [rval(et) for _ in range(n)]
            raise ValueError(t)

        assert f.read(4) == b"GGUF"
        _, _, nkv = struct.unpack("<IQQ", f.read(20))
        kv = {}
        for _ in range(nkv):
            k = rstr()
            kv[k] = rval(struct.unpack("<I", f.read(4))[0])
        return kv


def build_tokenizer(kv, control=True):
    """control=False: the same tokenizer without its control tokens; text that spells one is then only text."""
    toks = kv["tokenizer.ggml.tokens"]
    types = kv["tokenizer.ggml.token_type"]
    vocab = {t: i for i, t in enumerate(toks)}
    merges = [tuple(m.split(" ", 1)) for m in kv["tokenizer.ggml.merges"]]
    tk = Tokenizer(models.BPE(vocab=vocab, merges=merges, fuse_unk=False, byte_fallback=False))
    tk.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(QWEN35_SPLIT), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tk.decoder = decoders.ByteLevel()
    # control (3) and user-defined (4) tokens are matched whole in text, as llama.cpp does with parse_special
    if control:
        tk.add_special_tokens([AddedToken(toks[i], special=True, normalized=False) for i, t in enumerate(types) if t in (3, 4)])
    eog = set()
    for name in ("<|im_end|>", "<|endoftext|>", "<|end_of_text|>"):
        if name in vocab:
            eog.add(vocab[name])
    eog.add(kv.get("tokenizer.ggml.eos_token_id", -1))
    return tk, toks, eog


def prompt_encoder(kv):
    toks, types = kv["tokenizer.ggml.tokens"], kv["tokenizer.ggml.token_type"]
    return tool_calls.PromptEncoder({toks[i]: i for i, t in enumerate(types) if t in (3, 4)}, build_tokenizer(kv, control=False)[0])


class GenerationTag(jinja2.ext.Extension):
    """HF chat templates mark assistant text with {% generation %}...{% endgeneration %}; render it as is."""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return jinja2.nodes.Scope(body, lineno=lineno)


def make_template(kv):
    env = jinja2.Environment(loader=jinja2.BaseLoader(), extensions=["jinja2.ext.loopcontrols", GenerationTag])

    def raise_exception(msg):
        raise jinja2.TemplateError(msg)
    env.globals["raise_exception"] = raise_exception
    env.filters["tojson"] = lambda v, indent=None, **k: json.dumps(v, ensure_ascii=False, indent=indent)
    return env.from_string(kv["tokenizer.chat_template"])


class EngineError(RuntimeError):
    pass


class Cancelled(Exception):
    """The client closed the connection while its prompt was being read."""


class RequestError(ValueError):
    """The request cannot be served as sent (HTTP 400)."""
    def __init__(self, msg, code="invalid_request"):
        super().__init__(msg)
        self.code = code


CTX_RESERVE = 20  # positions kept free at the end of the context (a draft window is up to 16 tokens)


class Engine:
    def __init__(self, lib, model, ctx, batch, mtp, lookup, device=0, store=None):
        self.L = ctypes.CDLL(lib)
        L = self.L
        L.solo_open.restype = ctypes.c_void_p
        L.solo_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        # several cards: a card of its own, and the store every card shares (docs/UNITY-PLAN.md)
        self.can_share = hasattr(L, "solo_open_dev")
        if self.can_share:
            L.solo_open_dev.restype = ctypes.c_void_p
            L.solo_open_dev.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                        ctypes.c_int, ctypes.c_void_p]
        L.solo_prefill.restype = ctypes.c_int
        L.solo_prefill.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_float,
                                   ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_ulonglong,
                                   ctypes.POINTER(ctypes.c_int)]
        L.solo_step.restype = ctypes.c_int
        L.solo_step.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        L.solo_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_long)]
        L.solo_n_ctx.argtypes = [ctypes.c_void_p]
        L.solo_n_batch.argtypes = [ctypes.c_void_p]
        L.solo_n_vocab.argtypes = [ctypes.c_void_p]
        L.solo_open_error.restype = ctypes.c_char_p
        L.solo_vram.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_long)]
        L.solo_sys_end.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.solo_park_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_long)]
        L.solo_drop_parked.argtypes = [ctypes.c_void_p]
        L.solo_disk_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_long)]
        L.solo_close.argtypes = [ctypes.c_void_p]
        L.solo_kv_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_long)]
        L.solo_cancel.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.solo_draft.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.solo_request.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int,
                                   ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        L.solo_loop_config.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                       ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int]
        L.solo_loop_status.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_long)]
        L.solo_force.restype = ctypes.c_int
        L.solo_force.argtypes = [ctypes.c_void_p, ctypes.c_int]
        # several cards (docs/UNITY-PLAN.md); absent in an engine from before 0.5.0
        self.can_handover = hasattr(L, "solo_conv_export")
        if self.can_handover:
            L.solo_set_device.argtypes = [ctypes.c_void_p]
            L.solo_conv_export.restype = ctypes.c_void_p
            L.solo_conv_export.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
            L.solo_conv_import.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            L.solo_conv_tokens.argtypes = [ctypes.c_void_p]
            L.solo_conv_free.argtypes = [ctypes.c_void_p]
            if hasattr(L, "solo_conv_export_next"):
                L.solo_conv_export_next.restype = ctypes.c_void_p
                L.solo_conv_export_next.argtypes = [ctypes.c_void_p]
        if self.can_share and (device or store):
            self.h = L.solo_open_dev(model.encode(), ctx, batch, 1 if mtp else 0, 1 if lookup else 0, device, store)
        else:
            self.h = L.solo_open(model.encode(), ctx, batch, 1 if mtp else 0, 1 if lookup else 0)
        if not self.h:
            raise EngineError(L.solo_open_error().decode("utf-8", "replace"))
        self.n_ctx = L.solo_n_ctx(self.h)
        self.n_batch = L.solo_n_batch(self.h)
        self.out = (ctypes.c_int * 64)()
        # only in newer libraries: stop a prompt read from another thread, and see how far it is
        self.can_cancel = hasattr(L, "solo_cancel")
        self.can_progress = hasattr(L, "solo_progress")
        if self.can_cancel:
            L.solo_cancel.argtypes = [ctypes.c_void_p, ctypes.c_int]
        if self.can_progress:
            L.solo_progress.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_long)]
        # storage switched on while running, and shared by several cards (0.6.0)
        self.can_store = hasattr(L, "solo_storage_attach")
        if self.can_store:
            L.solo_storage_attach.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_double]
            L.solo_disk_new.restype = ctypes.c_void_p
            L.solo_disk_new.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_double, ctypes.c_char_p]
            L.solo_disk_attach.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            L.solo_store_all.argtypes = [ctypes.c_void_p]
            L.solo_fingerprint.restype = ctypes.c_char_p
            L.solo_fingerprint.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        # image input (0.6.0): positions and image rows for the next prefill
        self.can_images = hasattr(L, "solo_prefill_images")
        if self.can_images:
            L.solo_prefill_pos.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
            L.solo_prefill_images.argtypes = [ctypes.c_void_p, images.PREP_FN, images.ROW_FN, ctypes.c_void_p]
        # logprobs (0.7.0): the engine's log-softmax of the rows it sampled
        self.can_logprobs = hasattr(L, "solo_logprobs") and L.solo_logprobs_size() == ctypes.sizeof(logprobs.Entry)
        if self.can_logprobs:
            L.solo_logprobs_config.argtypes = [ctypes.c_void_p, ctypes.c_int]
            L.solo_logprobs.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
            self.lp_buf = (logprobs.Entry * 64)()
        # constrained output (0.7.0): response_format, strict tools
        self.can_constrain = hasattr(L, "solo_constrain")
        if self.can_constrain:
            L.solo_vocab_new.restype = ctypes.c_void_p
            L.solo_vocab_new.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_long), ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
            L.solo_grammar_new.restype = ctypes.c_void_p
            L.solo_grammar_new.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
            L.solo_grammar_free.argtypes = [ctypes.c_void_p]
            L.solo_constraint_new.restype = ctypes.c_void_p
            L.solo_constraint_new.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
                                              ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_char_p,
                                              ctypes.c_int]
            L.solo_constraint_free.argtypes = [ctypes.c_void_p]
            L.solo_constrain.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            L.solo_constraint_stats.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_long)]

    def request(self, stop, budget, mark):
        """Before prefill: where the answer will stop, and the tokens that start a reply."""
        s = sorted(t for t in stop if t >= 0)
        self.L.solo_request(self.h, (ctypes.c_int * max(1, len(s)))(*s), len(s), budget, (ctypes.c_int * max(1, len(mark)))(*mark),
                            len(mark))

    def prefill(self, ids, temp, top_k, top_p, min_p, seed, imgs=None):
        """imgs: (positions, images.Feed) for a prompt with images; both hold for this prefill only."""
        arr = (ctypes.c_int * len(ids))(*ids)
        comp = ctypes.c_int(0)
        if imgs:
            if not self.can_images:
                raise EngineError("the engine library has no image input (it belongs to an older version)")
            pos, feed = imgs
            parr = (ctypes.c_int * len(pos))(*pos)  # kept alive until the prefill has run (the engine copies it too)
            self.L.solo_prefill_pos(self.h, parr, len(ids))
            self.L.solo_prefill_images(self.h, feed.prep, feed.row, None)
        t = self.L.solo_prefill(self.h, arr, len(ids), temp, top_k, top_p, min_p, seed, ctypes.byref(comp))
        return t, comp.value

    def cancel(self, on):
        if self.can_cancel:
            self.L.solo_cancel(self.h, 1 if on else 0)

    def progress(self):
        """(prompt tokens read so far, prompt tokens) of the running read, or None."""
        if not self.can_progress:
            return None
        v = (ctypes.c_long * 2)()
        self.L.solo_progress(self.h, v)
        return v[0], v[1]

    def step(self):
        """The next tokens, or None when the context is full."""
        n = self.L.solo_step(self.h, self.out, 64)
        if n < -1:
            raise EngineError("decode step failed (see the server log)")
        return list(self.out[:n]) if n > 0 else None

    def logprobs_config(self, k):
        """For the next requests: k < 0 off (the engine runs nothing for it), else the top-k count."""
        if self.can_logprobs:
            self.L.solo_logprobs_config(self.h, k)
        elif k >= 0:
            raise EngineError("the engine library has no logprobs (it belongs to an older version)")

    def constrain(self, c):
        """The constraint of the next prefill and steps (a handle of solo_constraint_new), or None."""
        if self.can_constrain:
            self.L.solo_constrain(self.h, c)

    def constraint_stats(self, c):
        s = (ctypes.c_long * 9)()
        self.L.solo_constraint_stats(self.h, c, s)
        return {"checks": s[0], "masks": s[1], "masks_cached": s[2], "mask_ms": round(s[3] / 1e3, 2), "states": s[4],
                "redrawn": s[5], "redrawn_again": s[6], "drafts_cut": s[7], "ms": round(s[8] / 1e3, 2)}

    def logprobs(self):
        """The entries of the tokens the last prefill, step or force decided."""
        n = self.L.solo_logprobs(self.h, self.lp_buf, 64)
        return [logprobs.read(self.lp_buf[i]) for i in range(n)]

    def kv(self):
        s = (ctypes.c_long * 7)()
        self.L.solo_kv_stats(self.h, s)
        return dict(zip(("window", "newest", "pinned_bytes", "fetched", "unslotted", "hits", "staged"), s)) if s[0] else None

    def parked(self):
        s = (ctypes.c_long * 12)()
        self.L.solo_park_stats(self.h, s)
        return dict(zip(("parked", "tokens", "bytes_used", "bytes_pinned", "bytes_budget", "hits", "partial_hits", "misses", "parkings", "evictions",
                         "last_park_us", "last_resume_us"), s))

    def stored(self):
        s = (ctypes.c_long * 12)()
        self.L.solo_disk_stats(self.h, s)
        return dict(zip(("stored", "bytes", "bytes_limit", "bytes_written", "bytes_read", "writes", "reads", "evictions", "refused", "damaged",
                         "last_write_ms", "last_read_ms"), s)) if s[2] else None

    def close(self):
        self.L.solo_close(self.h)

    def vram(self):
        s = (ctypes.c_long * 2)()
        self.L.solo_vram(self.h, s)
        return list(s)

    def loop_config(self, mode, g):
        self.L.solo_loop_config(self.h, mode, g["span"], g["min_rep"], g["window"], g["mult"], g["base"],
                                g["allowed"], g["decay"])

    def loop_status(self):
        s = (ctypes.c_long * 9)()
        self.L.solo_loop_status(self.h, s)
        return list(s)

    def force(self, tok):
        return self.L.solo_force(self.h, tok)

    def stats(self):
        s = (ctypes.c_long * 4)()
        self.L.solo_stats(self.h, s)
        return list(s)

    # ---- several cards (docs/UNITY-PLAN.md) ---------------------------------------------------

    def set_device(self):
        """Make this context's card and scratch current for the calling thread. Every request starts with it."""
        self.L.solo_set_device(self.h)

    def conv_export(self, prompt_ids):
        """Detach the parked conversation that shares the longest start with this prompt: an opaque handle, or None."""
        ids = [int(t) for t in prompt_ids]  # the engine matches token ids, not the routing key
        arr = (ctypes.c_int * max(1, len(ids)))(*ids)
        return self.L.solo_conv_export(self.h, arr, len(ids)) or None

    def conv_export_next(self):
        """Detach any conversation of this card, the running one included (a card being taken out); None when none is left."""
        return self.L.solo_conv_export_next(self.h) or None

    def conv_tokens(self, handle):
        """How many tokens the exported conversation holds (for the log)."""
        return self.L.solo_conv_tokens(handle)

    def conv_import(self, handle):
        """Take a handle from conv_export over. False: refused, and the handle is still the caller's to free."""
        return self.L.solo_conv_import(self.h, handle) == 0

    def conv_free(self, handle):
        self.L.solo_conv_free(handle)


ARGS = None
MON = None    # monitor.Monitor: the web page's figures
KEEP_CONVERSATIONS = True  # False: a restart from the page drops them
POOL = None   # pool.Pool: the cards, one worker each; one card is a pool of one
WORKER = None  # the only worker, for the paths that do not route (a single card)
ENCODE = None  # rendered template text to ids (tool_calls.PromptEncoder)
MARKS = {}  # the ids of <tool_call> and </tool_call>: how the tool parser sees them
TOK = None
THINK_END = None
VOCAB = None
EOG = set()
TEMPLATE = None
DEFAULTS = {}
VOCAB_N = 0  # the text model's vocabulary: ids from here on are image tokens
VISION = None  # the image encoder (images.Vision), or None: no image input
IMAGE_OPT = images.Options()
IMAGE_PAD = None  # the id of <|image_pad|>
TOKENS = None  # logprobs.Tokens: every token's bytes


def render(messages, effort, tools=None, add_generation_prompt=True):
    kw = dict(messages=messages, add_generation_prompt=add_generation_prompt, bos_token="", eos_token="<|im_end|>")
    if effort is not None:
        kw["reasoning_effort"] = effort
    if tools:
        kw["tools"] = tools
    return TEMPLATE.render(**kw)


# Loop guard (see engine/src/gen.h for the detector). Modes: off (nothing runs; the plain engine), report (flag
# only: loop_detected + loop_stats in the response), nudge (DRY-style penalty on the token that would extend the
# detected loop, decaying after it breaks; with escalate > 0, a loop still going `escalate` tokens after detection,
# or detected again, ends the reasoning block, or the answer with finish_reason "loop" outside reasoning),
# end_reasoning (inside reasoning: emit the end-of-thinking token at detection; outside: stop), stop (finish_reason
# "loop"). Per request: "loop_guard": "mode" or {"mode": ..., "escalate": ..., and any detector field}.
LOOP_MODES = {"off": 0, "report": 1, "nudge": 2, "end_reasoning": 1, "stop": 1}
LOOP_DEFAULTS = {"span": 32, "min_rep": 256, "window": 8192, "mult": 1.0, "base": 1.75, "allowed": 4, "decay": 512}


def loop_settings(p):
    g = dict(LOOP_DEFAULTS, mode=ARGS.loop_guard, escalate=ARGS.loop_escalate)
    v = p.get("loop_guard")
    if isinstance(v, str):
        g["mode"] = v
    elif isinstance(v, dict):
        g.update({k: v[k] for k in v if k in g})
    if g["mode"] not in LOOP_MODES:
        raise RequestError("loop_guard: mode must be one of " + ", ".join(LOOP_MODES))
    return g


def conversation_key(prompt_ids, sys_end, header=None):
    """Which conversation a request belongs to, for routing only (docs/UNITY-PLAN.md section 7).

    A harness reuses one system prompt across all its conversations, so hashing from the start would put every one of them
    on one card. The key is the first 512 tokens after the system prompt, which is the first user turn. It is only a hint:
    the engine still matches conversations by their longest common token prefix, so a wrong key costs one handover, never a
    wrong answer. A client that knows its own id can send X-Conversation-Id and that is used instead.
    """
    if header:
        return "id:" + header[:128]
    start = min(sys_end, len(prompt_ids))
    part = prompt_ids[start:start + 512]
    if not part:
        part = prompt_ids[:512]
    return hashlib.blake2b(b"".join(t.to_bytes(4, "little") for t in part), digest_size=8).hexdigest()


def check_length(prompt_ids, n_ctx):
    room = n_ctx - len(prompt_ids) - CTX_RESERVE
    if room <= 0:
        raise RequestError(f"the prompt has {len(prompt_ids)} tokens; the context of {n_ctx} tokens takes at most "
                           f"{n_ctx - CTX_RESERVE - 1}", "context_length_exceeded")
    if not prompt_ids:
        raise RequestError("the prompt is empty")
    return room


def detok(ids, marks):
    """The text of ids; with marks, the tool-call tokens become the parser's marks instead of text."""
    if not marks or not any(t in marks for t in ids):
        return TOK.decode(ids, skip_special_tokens=False)
    out, run = [], []
    for t in ids:
        if t in marks:
            out += [TOK.decode(run, skip_special_tokens=False) if run else "", marks[t]]
            run = []
        else:
            run.append(t)
    return "".join(out) + (TOK.decode(run, skip_special_tokens=False) if run else "")


def generate(prompt_ids, p, on_text=None, client=None, worker=None):
    """Runs one request on `worker`'s card (the pool's choice; None: the only card). on_text(kind, text) takes the
    'reasoning'/'content' pieces and may return True to stop. client: a serving.Client; when it leaves, the request ends
    with serving.Gone. Returns the result dict."""
    client = client or NOBODY
    ENGINE = (worker.engine if worker is not None else WORKER.engine)
    max_tokens = int(p.get("max_tokens") or p.get("max_completion_tokens") or p.get("n_predict") or 1 << 30)
    temp = float(p["temperature"]) if p.get("temperature") is not None else DEFAULTS["temp"]
    top_p = float(p["top_p"]) if p.get("top_p") is not None else DEFAULTS["top_p"]
    top_k = int(p["top_k"]) if p.get("top_k") is not None else DEFAULTS["top_k"]
    min_p = float(p["min_p"]) if p.get("min_p") is not None else 0.0
    seed = int(p["seed"]) if p.get("seed") is not None else int.from_bytes(os.urandom(8), "little")
    stops = p.get("stop") or []
    if isinstance(stops, str):
        stops = [stops]
    in_think = p.get("_in_think", False)
    eog = set() if p.get("ignore_eos") else EOG
    ends = p.get("_ends") or ()  # ids that end this part of the answer with finish "mark"
    # the reasoning ends at the token </think>, not at text that spells it
    marks = {**(p.get("_marks") or {}), **({THINK_END: tool_calls.THINK} if in_think else {})}
    for t, m in tool_calls.MARKED.items():
        stops = stops + [s.replace(t, m) for s in stops if t in s]
    max_tokens = min(max_tokens, check_length(prompt_ids, ENGINE.n_ctx))
    lg = loop_settings(p)
    # images: where they are and the positions they give (before the queue, so a malformed prompt fails at once)
    found = images.runs(prompt_ids, VOCAB_N, p.get("_images") or {}) if any(t >= VOCAB_N for t in prompt_ids) else []
    pos4 = images.positions(len(prompt_ids), found) if found else None
    lmode = lg["mode"]
    loop_info = {"mode": lmode, "action": None, "action_token": None}
    col = p.get("_lp")  # logprobs.Collector, or None: the request asks for none, and the engine computes none
    if col is not None:
        col.start(in_think)
    with (worker.queue if worker is not None else WORKER.queue).turn(client):
        ENGINE.set_device()
        ENGINE.cancel(False)
        ENGINE.L.solo_draft(ENGINE.h, 0 if p.get("draft") is False else 1)  # "draft": false: one token per step
        ENGINE.L.solo_sys_end(ENGINE.h, int(p.get("_sys_end") or 0))
        ENGINE.request(set(eog) | set(ends), max_tokens, p.get("_mark") or [])
        client.on_gone = lambda: ENGINE.cancel(True)
        ENGINE.loop_config(LOOP_MODES[lmode], lg)
        if col is not None or ENGINE.can_logprobs:
            ENGINE.logprobs_config(col.k if col is not None else -1)
        cons = p.get("_constraint")  # a constraint handle (constrained output), or None
        ENGINE.constrain(cons)
        s0 = ENGINE.stats()
        t0 = time.time()
        mon = p.get("_mon")
        if mon is not None:
            mon.reading(worker if worker is not None else WORKER)
        if p.get("_progress"):
            client.progress = p["_progress"](t0)
        feed, img_in = None, None
        if found:
            feed = images.Feed(VISION, found)
            img_in = (pos4, feed)
        first, computed = ENGINE.prefill(prompt_ids, temp, top_k, top_p, min_p, seed, img_in)
        client.progress = None
        while first == -3:
            client.check()
            ENGINE.cancel(False)  # meant for an earlier request; what was read is kept
            first, computed = ENGINE.prefill(prompt_ids, temp, top_k, top_p, min_p, seed, img_in)
        if first == -4:  # an image could not be read: the request fails, never without the image
            raise images.ImageError((feed.error if feed and feed.error else "an image of the prompt could not be read"))
        if first < 0:
            raise EngineError("reading the prompt failed (see the server log)")
        t1 = time.time()
        if mon is not None:
            mon.writing(computed, feed.encode_ms if feed else 0.0, feed.encoded if feed else 0)
        ids = []
        done = 0
        maxstop = max([len(s) for s in stops] + [0])
        full = ""
        reasoning, content = "", ""
        finish = "length"
        stop_hit = None
        pending = [first]
        lps = ENGINE.logprobs() if col is not None else None  # one entry per pending token
        while True:
            client.check()
            stop_now = False
            for j, t in enumerate(pending):
                if t in eog:
                    finish = "stop"
                    stop_now = True
                    break
                if t in ends:
                    finish = "mark"
                    stop_now = True
                    break
                ids.append(t)
                if lps is not None:
                    col.add(t, lps[j] if j < len(lps) else None)
                if mon is not None:
                    mon.n_gen = len(ids)
                if len(ids) >= max_tokens:
                    stop_now = True
                    break
            # new text: decode only the tokens not yet emitted; the cut advances at whole characters only
            tail = detok(ids[done:], marks) if done < len(ids) else ""
            if tail.endswith("�") and not stop_now:
                new = ""
            else:
                done = len(ids)
                if stops:
                    window = full[-maxstop:] + tail
                    hit = None
                    for s in stops:
                        k = window.find(s)
                        if k >= 0 and (hit is None or k < hit):
                            hit = k
                            stop_hit = tool_calls.plain(s)
                    if hit is not None:
                        cut = hit - len(full[-maxstop:])
                        tail = tail[:max(cut, 0)]
                        finish = "stop"
                        stop_now = True
                full += tail
                new = tail
            if new:
                # split reasoning / content at </think>
                while new:
                    if in_think:
                        k = new.find(tool_calls.THINK)
                        if k < 0:
                            reasoning += new
                            if on_text:
                                on_text("reasoning", new)
                            new = ""
                        else:
                            if k and on_text:
                                on_text("reasoning", new[:k])
                            reasoning += new[:k]
                            in_think = False
                            new = new[k + 1:].lstrip("\n")
                    else:
                        new = new.replace(tool_calls.THINK, tool_calls.T_THINK)
                        content += new
                        if on_text and on_text("content", new) and not stop_now:
                            finish = "stop"
                            stop_now = True
                        new = ""
            if stop_now:
                break
            if lmode != "off":
                ls = ENGINE.loop_status()
                act = None
                if ls[4] > 0 and loop_info["action"] is None:
                    if lmode == "stop":
                        act = "stop"
                    elif lmode == "end_reasoning":
                        act = "end_reasoning" if in_think else "stop"
                    elif lmode == "nudge" and lg["escalate"] > 0 and ls[0] and \
                            (ls[4] >= 2 or len(ids) - 1 - ls[2] >= lg["escalate"]):
                        act = "end_reasoning" if in_think else "stop"
                if act == "stop":
                    loop_info.update(action="stop", action_token=len(ids))
                    finish = "loop"
                    break
                if act == "end_reasoning" and THINK_END is not None and ENGINE.force(THINK_END) == 0:
                    loop_info.update(action="end_reasoning", action_token=len(ids))
                    pending = [THINK_END]
                    lps = ENGINE.logprobs() if col is not None else None
                    continue
            pending = ENGINE.step()
            if pending is None:
                finish = "length"
                break
            if col is not None:
                lps = ENGINE.logprobs()
        client.on_gone = None
        t2 = time.time()
        cstats = None
        if cons is not None:
            cstats = ENGINE.constraint_stats(cons)
            ENGINE.constrain(None)
        s1 = ENGINE.stats()
        if lmode != "off":
            ls = ENGINE.loop_status()
            loop_info.update(detected=ls[4] > 0, first_detect_token=ls[2] if ls[4] > 0 else None,
                             period=ls[3] if ls[4] > 0 else None, detections=ls[4], nudged_tokens=ls[6],
                             positions_checked=ls[7], guard_us=round(ls[8] / 1e3, 1))
    n_gen = len(ids)
    return {
        "loop": loop_info, "stop_hit": stop_hit,  # the stop string that ended the answer, if one did
        "reasoning": reasoning, "content": content, "finish": finish, "n_prompt": len(prompt_ids), "n_gen": n_gen,
        "ids": list(ids),
        "timings": {
            "prompt_n": computed, "prompt_ms": (t1 - t0) * 1e3,
            "prompt_per_second": computed / max(t1 - t0, 1e-9),
            "predicted_n": n_gen, "predicted_ms": (t2 - t1) * 1e3,
            "predicted_per_second": max(n_gen - 1, 0) / max(t2 - t1, 1e-9),
            "draft_n": s1[1] - s0[1], "draft_n_accepted": s1[2] - s0[2], "steps": s1[0] - s0[0],
            **({"constraint": cstats} if cstats else {}),
            **({"images": len(found), "images_encoded": feed.encoded, "images_cached": feed.cached,
                "images_reused": feed.reused(), "image_encode_ms": round(feed.encode_ms, 1)} if found else {}),
        },
    }


def chat_prompt(p):
    """(prompt ids, whether the answer starts inside the reasoning, tools or None, tool choice)"""
    effort = p.get("reasoning_effort")
    ctk = p.get("chat_template_kwargs") or {}
    if effort is None:
        effort = ctk.get("reasoning_effort")
    if effort is None and ctk.get("enable_thinking") is False:
        effort = "off"
    if effort is None:
        effort = ARGS.reasoning_effort
    effort = {"none": "off", "minimal": "low", "medium": "high", "max": "xhigh"}.get(effort, effort)
    if effort not in ("off", "low", "high", "xhigh"):
        raise RequestError(f"reasoning_effort: '{effort}' is not one of off, low, high, xhigh")
    try:
        tools, choice = tool_calls.read_request(p)
        try:
            # constrained output: the model is told the schema (constrain.instruction)
            asked = constrain.with_instruction(p.get("messages"), constrain.instruction(p))
            msgs, imgs = images.extract(asked, VISION, VOCAB_N, IMAGE_OPT)
        except images.ImageError as e:
            raise RequestError(str(e), "invalid_image")
        messages = tool_calls.history(msgs)
        if choice == "none":
            tools = None  # the model does not see the tools, so it cannot call them
        text = render(messages, effort, tool_calls.guard(tools))
    except tool_calls.ToolError as e:
        raise RequestError(str(e))
    except jinja2.TemplateError as e:
        raise RequestError(f"messages: {e}")
    ids = ENCODE(text)
    if imgs:
        try:
            ids = images.expand(ids, imgs, IMAGE_PAD)
        except images.ImageError as e:
            raise RequestError(str(e), "invalid_image")
        p["_images"] = {img.id: img for img in imgs}
    # how this prompt asks for a reply: the same tokens end every earlier prompt of the conversation
    k = text.rfind("<|im_start|>")
    p["_mark"] = ENCODE(text[k:]) if k >= 0 else []
    # the end of the system messages (tools included), for conversations that share them
    u = text.find("<|im_start|>user")
    p["_sys_end"] = len(ENCODE(text[:u])) if u > 8000 else 0
    return ids, text.endswith("<think>"), tools, choice


def check_fields(p):
    """Clear errors for values that cannot work, before anything is queued."""
    for k, lo, hi in (("temperature", 0, 100), ("top_p", 0, 1), ("min_p", 0, 1), ("top_k", -1, 1 << 30), ("seed", -(1 << 63), (1 << 64) - 1),
                      ("max_tokens", -1, 1 << 30), ("max_completion_tokens", -1, 1 << 30), ("n_predict", -1, 1 << 30)):
        v = p.get(k)
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or not lo <= v <= hi:
            raise RequestError(f"{k}: must be a number from {lo} to {hi}")
        if k in ("max_tokens", "max_completion_tokens", "n_predict") and v < 0:
            p[k] = None  # llama.cpp's -1: no limit
        elif k == "seed":
            p[k] = int(v) % (1 << 64)
        elif k == "top_k":
            p[k] = max(0, int(v))
    v = p.get("stop")
    if v is not None and not isinstance(v, str) and not (isinstance(v, list) and all(isinstance(x, str) for x in v)):
        raise RequestError("stop: must be a string or a list of strings")
    if p.get("n") not in (None, 1):
        raise RequestError("n: only one answer per request is supported")


def logprob_k(p, chat):
    """The request's top-k count for logprobs, or None (none asked for)."""
    try:
        k = logprobs.parse(p, chat)
    except ValueError as e:
        raise RequestError(str(e))
    if k is not None and not WORKER.engine.can_logprobs:
        raise RequestError("logprobs: the engine library belongs to an older version (run ./neo setup)")
    return k


CONSTRAIN = {"vocab": None, "grammars": collections.OrderedDict(), "lock": threading.Lock()}


def grammar_handle(L, text):
    """The compiled grammar for text (kept for the next requests with the same one). Raises RequestError."""
    G = CONSTRAIN["grammars"]
    with CONSTRAIN["lock"]:
        if CONSTRAIN["vocab"] is None:  # the vocabulary's bytes and trie, once (about 0.2 s)
            n = len(TOKENS.bytes)
            blob = b"".join(TOKENS.bytes)
            offs, at = [0], 0
            for b in TOKENS.bytes:
                at += len(b)
                offs.append(at)
            CONSTRAIN["vocab"] = L.solo_vocab_new(blob, (ctypes.c_long * (n + 1))(*offs), n, bytes(TOKENS.special), VOCAB_N)
            if not CONSTRAIN["vocab"]:
                raise EngineError("constrained output: " + L.solo_open_error().decode("utf-8", "replace"))
        g = G.get(text)
        if g is None:
            err = ctypes.create_string_buffer(1024)
            g = L.solo_grammar_new(text.encode("utf-8"), err, 1024)
            if not g:
                raise RequestError("response_format: " + err.value.decode("utf-8", "replace"), "invalid_response_format")
            G[text] = g
            while len(G) > 64:  # constraints keep their own reference, so a grammar can go while one still runs
                L.solo_grammar_free(G.popitem(last=False)[1])
        else:
            G.move_to_end(text)
        return g


def constraint_for(p, in_think, tools, choice, forced=None):
    """The constraint of this request's answer (a handle; the caller frees it), or None. Raises RequestError.

    response_format holds the answer to its grammar; strict tools (strict: true) hold their calls' arguments to their
    schemas, and with both the answer is either. forced: the name of the tool whose call the server has opened (tool_choice);
    only that call's arguments are constrained then, and only if the tool is strict."""
    try:
        spec = constrain.from_request(p)
        strict = tools if choice != "none" and constrain.strict_tools(tools) else None
        if forced is not None:
            if not strict or not any(t["function"]["name"] == forced and t["function"].get("strict") for t in strict):
                return None
            text = constrain.tool_grammar(strict, one=p.get("parallel_tool_calls") is False, forced=forced)
        elif choice == "required" or isinstance(choice, dict):
            return None  # the server opens the call itself (forced_call), and constrains it there
        elif strict:
            answer = None
            if spec is not None:  # the grammar of the answer when it is not a call: its root's expression, as a rule
                answer = "answer"
            text = constrain.tool_grammar(strict, one=p.get("parallel_tool_calls") is False, answer=answer)
            if spec is not None:
                text += spec[1].replace("root ::=", "answer ::=", 1)
                text = constrain.dedupe(text)
        elif spec is not None:
            text = spec[1]
        else:
            return None
    except constrain.SchemaError as e:
        raise RequestError(str(e), "invalid_response_format")
    L = WORKER.engine.L
    if not WORKER.engine.can_constrain:
        raise RequestError("response_format: the engine library belongs to an older version (run ./neo setup)")
    g = grammar_handle(L, text)
    eog = sorted(EOG)
    opening = [t for t, m in MARKS.items() if m == tool_calls.OPEN]
    closing = [t for t, m in MARKS.items() if m == tool_calls.CLOSE]
    specials = opening[:1] + closing[:1]  # @0 and @1 in the tool grammar
    tool_open = opening[0] if tools and opening and choice != "none" and not strict else -1
    err = ctypes.create_string_buffer(1024)
    c = L.solo_constraint_new(CONSTRAIN["vocab"], g, 1 if in_think else 0, THINK_END if THINK_END is not None else -1,
                              (ctypes.c_int * len(eog))(*eog), len(eog), tool_open, (ctypes.c_int * max(1, len(specials)))(*specials),
                              len(specials), err, 1024)
    if not c:
        raise RequestError("response_format: " + err.value.decode("utf-8", "replace"), "invalid_response_format")
    return c


def free_constraint(p):
    c = p.pop("_constraint", None)
    if c:
        WORKER.engine.L.solo_constraint_free(c)


def merge(a, b, prompt_n):
    """The result of an answer that was generated in two parts."""
    t, u = a["timings"], b["timings"]
    for k in ("prompt_ms", "predicted_n", "predicted_ms", "draft_n", "draft_n_accepted", "steps"):
        u[k] += t[k]
    if "images" in t:  # the first part read the images; the second continued from it
        for k in ("images", "images_encoded", "images_cached", "image_encode_ms"):
            u[k] = t[k] + (u.get(k, 0) if k != "images" else 0)
        u["images_reused"] = t["images_reused"]
    u["reread_n"] = u["prompt_n"]
    u["prompt_n"], u["prompt_per_second"] = t["prompt_n"], t["prompt_per_second"]
    u["predicted_per_second"] = max(u["predicted_n"] - 1, 0) / max(u["predicted_ms"] / 1e3, 1e-9)
    b.update(ids=a["ids"] + b["ids"], n_gen=a["n_gen"] + b["n_gen"], n_prompt=prompt_n)
    if a["loop"].get("detected"):
        b["loop"] = a["loop"]
    return b


def pick_tool(ids, p, names, client, worker=None):
    """tool_choice 'required' with several tools: the model starts to write a tool's name, and the tool is the one whose name
    shares the longest beginning with it (the model nearly always writes a name that exists)."""
    got = [""]

    def text(kind, t):
        got[0] += t
        return ">" in got[0] or "\n" in got[0] or not any(n.startswith(got[0]) for n in names)
    r = generate(ids, dict(p, _in_think=False, _marks=None, _progress=None, _lp=None, max_tokens=48), text, client, worker)
    wrote = got[0].split(">")[0].strip()
    return (wrote if wrote in names else max(names, key=lambda n: len(os.path.commonprefix([n, wrote])))), r


def forced_call(ids, p, reply, client, names, worker=None):
    """tool_choice 'required' or a named tool: the model thinks as it likes, and its answer then starts with the opening of a
    call to one of the named tools, written by the server. The model fills in the rest."""
    n, parts = len(ids), []
    if p["_in_think"]:
        a = generate(ids, dict(p, _ends={THINK_END}), reply.text, client, worker)
        if a["finish"] != "mark":
            return a
        parts.append(a)
        ids = ids + a["ids"] + [THINK_END]
    opening = [t for t, m in MARKS.items() if m == tool_calls.OPEN]
    name = names[0]
    if len(names) > 1:
        name, r = pick_tool(ids + opening + TOK.encode("\n<function=", add_special_tokens=False).ids, p, names, client, worker)
        parts.append(r)
    start = f"\n<function={name}>\n"
    reply.text("content", tool_calls.OPEN + start)
    q = dict(p, _in_think=False)
    limit = p.get("max_tokens") or p.get("max_completion_tokens") or p.get("n_predict")
    if limit:
        q.update(max_tokens=max(1, int(limit) - (parts[0]["n_gen"] if p["_in_think"] else 0)))
    q["_constraint"] = constraint_for(p, False, p.get("tools"), "auto", forced=name)  # a strict tool: its arguments
    try:
        r = generate(ids + opening + TOK.encode(start, add_special_tokens=False).ids, q, reply.text, client, worker)
    finally:
        free_constraint(q)
    for a in reversed(parts):
        r = merge(a, r, n)
    return dict(r, n_prompt=n)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    timeout = 300  # a client that neither sends nor reads for this long is dropped

    def log_request(self, code="-", size="-"):
        if not self.path.startswith("/health"):  # asked every second while neo start waits
            super().log_request(code, size)

    def log_message(self, fmt, *a):
        sys.stderr.write("%s %s\n" % (time.strftime("%H:%M:%S"), fmt % a))

    def alive(self):
        """False once the client has closed its side of the connection."""
        try:
            r, _, _ = select.select([self.connection], [], [], 0)
            return not r or bool(self.connection.recv(1, socket.MSG_PEEK))
        except OSError:
            return False

    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        if code == 401:
            self.send_header("WWW-Authenticate", "Bearer")
        if code == 503:
            self.send_header("Retry-After", "5")
        self.end_headers()
        self.wfile.write(b)

    _anth = False  # the request speaks Anthropic's API: its errors take Anthropic's shape

    def _fail(self, code, msg, kind="invalid_request_error", what=None):
        self.log_message("%d: %s", code, msg)
        if self._anth:  # 503 (loading, stopping) is Anthropic's 529 overloaded_error
            code = 529 if code == 503 else 413 if what == "too_large" else code
            return self._json(code, anthropic_api.error(code, msg))
        return self._json(code, serving.error(msg, kind, what))

    def _which(self, path):
        self._anth = path.startswith("/v1/messages") or (path.startswith("/v1/models") and "anthropic-version" in self.headers)

    def _allowed(self):
        if serving.allowed(self.headers, ARGS.api_key):
            return True
        self.close_connection = True  # the body, if any, is not read
        self._fail(401, "This server needs an API key: send the header 'Authorization: Bearer KEY' (or 'x-api-key: KEY').",
                   what="invalid_api_key")
        return False

    def do_GET(self):
        path = self.path.split("?")[0].rstrip("/")
        self._which(path)
        if (path == "" or path.startswith("/web/")) and monitor.static(self, path):
            return None
        if path == "/health":
            if not ready():
                return self._json(503, {"status": "loading", "loaded": False})
            return self._json(200, {"status": "ok", "loaded": True, "busy": POOL.busy, "waiting": POOL.waiting(),
                                    "images": VISION is not None})
        if not self._allowed():
            return None
        if self._anth:  # Anthropic's model list (and one model), for a request with anthropic-version
            if path == "/v1/models":
                return self._json(200, anthropic_api.models(ARGS.alias))
            if path == "/v1/models/" + ARGS.alias:
                return self._json(200, anthropic_api.model(ARGS.alias))
            return self._fail(404, f"There is no model {path[len('/v1/models/'):]}; this server has {ARGS.alias}.")
        if path in ("/v1/models", "/models"):
            return self._json(200, {"object": "list", "data": [{"id": ARGS.alias, "object": "model", "created": 0,
                                                                 "owned_by": "project-neo"}]})
        if path.startswith("/neo/") and MON is not None:
            return self._neo_get(path)
        if path == "/metrics" and MON is not None:  # Prometheus
            b = metrics.render(MON).encode()
            self.send_response(200)
            self.send_header("Content-Type", metrics.CONTENT_TYPE)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
            return None
        if path == "/stats":  # cumulative decode steps, drafted, accepted, emitted tokens
            if not ready():
                return self._fail(503, "The model is still loading.", "server_error", "model_loading")
            # the first card's counters, as before, plus every card's own line (docs/UNITY-PLAN.md)
            w = POOL.workers[0]
            e = w.engine
            s = e.stats()
            v = e.vram()
            return self._json(200, {"steps": s[0], "drafted": s[1], "accepted": s[2], "emitted": s[3],
                                    "n_ctx": e.n_ctx, "batch": e.n_batch,
                                    "vram_free": v[0], "vram_free_at_start": v[1], "kv_stream": e.kv(),
                                    "conversations": e.parked(), "storage": e.stored(),
                                    "cards": POOL.stats()})
        return self._fail(404, f"There is nothing at {path or '/'}.", what="not_found")

    def _neo_get(self, path):
        q = dict(x.split("=", 1) for x in (self.path.split("?", 1)[1].split("&") if "?" in self.path else []) if "=" in x)
        try:
            if path == "/neo/stats":
                return self._json(200, MON.stats(q))
            if path == "/neo/settings":
                return self._json(200, MON.settings())
            if path == "/neo/log":
                return self._json(200, MON.log(min(max(int(q.get("n", 200)), 10), 2000)))
            if path == "/neo/restart-plan":
                return self._json(200, MON.restart_plan())
            if path.startswith("/neo/hardware"):
                code, obj = MON.hardware("GET", path[len("/neo/hardware"):] or "/state")
                return self._json(code, obj)
        except ValueError as e:
            return self._fail(400, str(e))
        return self._fail(404, f"There is nothing at {path}.", what="not_found")

    def _neo_post(self, path, p):
        if path == "/neo/settings":
            changes = p.get("changes")
            if not isinstance(changes, dict):
                return self._fail(400, "changes: an object of setting: value")
            return self._json(200, {"results": MON.change(changes)})
        if path == "/neo/cards":
            code, obj = MON.card(p.get("action"), p.get("gpu"))
            return self._json(code, obj)
        if path == "/neo/restart":
            code, obj = MON.restart(p.get("when", "after"), bool(p.get("keep", True)), p.get("attach_gb"))
            return self._json(code, obj)
        if path == "/neo/update-check":  # the Advanced tab's button: asks GitHub now, never by itself
            return self._json(200, MON.update_check())
        if path.startswith("/neo/hardware"):
            code, obj = MON.hardware("POST", path[len("/neo/hardware"):] or "/apply", p)
            return self._json(code, obj)
        return self._fail(404, f"There is nothing at {path}.", what="not_found")

    def do_POST(self):
        self._which(self.path.split("?")[0].rstrip("/"))
        if not self._allowed():
            return None
        try:
            n = int(self.headers["Content-Length"])
            if not 0 <= n <= 1 << 28:
                self.close_connection = True
                return self._fail(413, "The request is larger than 256 MB.", what="too_large")
        except (TypeError, ValueError):
            self.close_connection = True
            return self._fail(411, "The request needs a valid Content-Length header.")
        try:
            body = self.rfile.read(n)
            try:
                p = json.loads(body or b"{}")
            except (ValueError, RecursionError) as e:
                return self._fail(400, f"The request body is not valid JSON: {e}", what="invalid_json")
            if not isinstance(p, dict):
                return self._fail(400, "The request body must be a JSON object.", what="invalid_json")
            p = {k: v for k, v in p.items() if not k.startswith("_")}
            path = self.path.split("?")[0].rstrip("/")
            if path.startswith("/neo/") and MON is not None:
                return self._neo_post(path, p)
            if path in ("/v1/messages", "/v1/messages/count_tokens"):
                return self.messages(p, path.endswith("count_tokens"))
            chat = path in ("/v1/chat/completions", "/chat/completions")
            if not chat and path not in ("/v1/completions", "/completions", "/completion"):
                return self._fail(404, f"There is nothing at {path or '/'}.", what="not_found")
            if not ready():
                return self._fail(503, "The model is still loading; try again in a moment.", "server_error", "model_loading")
            if POOL.closed:
                return self._fail(503, "The server is stopping.", "server_error", "stopping")
            check_fields(p)
            key = None
            if chat:
                ids, p["_in_think"], tools, choice = chat_prompt(p)
                key = conversation_key(ids, p.get("_sys_end") or 0, self.headers.get("X-Conversation-Id"))
                return self.respond(p, ids, True, tools, choice, key)
            if not isinstance(p.get("prompt", ""), str):
                raise RequestError("prompt: must be a string")
            ids = TOK.encode(p.get("prompt", ""), add_special_tokens=False).ids
            key = conversation_key(ids, 0, self.headers.get("X-Conversation-Id"))
            return self.respond(p, ids, False, key=key)
        except RequestError as e:
            return self._fail(400, str(e), what=e.code)
        except images.ImageError as e:
            return self._fail(400, str(e), what="invalid_image")
        except (serving.Gone, BrokenPipeError, ConnectionResetError, TimeoutError):
            self.close_connection = True
            return self.log_message("the client closed the connection")
        except Exception as e:  # noqa
            import traceback
            traceback.print_exc()
            if self._anth:
                return self._json(500, anthropic_api.error(500, str(e)))
            return self._json(500, serving.error(str(e), "server_error"))

    # ---- Anthropic's Messages API (anthropic_api.py) ------------------------------------------------------------------

    def messages(self, body, count=False):
        """POST /v1/messages and /v1/messages/count_tokens: the request becomes a chat request, and its answer a Message."""
        if count and "max_tokens" not in body:
            body = dict(body, max_tokens=1)  # counting needs no limit
        try:
            p, opt = anthropic_api.to_chat(body)
        except anthropic_api.ApiError as e:
            return self._fail(e.status, str(e))
        if not ready():
            return self._fail(503, "The model is still loading; try again in a moment.")
        if POOL.closed and not count:
            return self._fail(503, "The server is stopping.")
        check_fields(p)
        ids, p["_in_think"], tools, choice = chat_prompt(p)
        if count:
            return self._json(200, {"input_tokens": len(ids)})
        key = conversation_key(ids, p.get("_sys_end") or 0, self.headers.get("X-Conversation-Id"))
        check_length(ids, POOL.workers[0].engine.n_ctx)
        loop_settings(p)
        stream = p["stream"]
        mid, model = anthropic_api.new_id(), opt["model"] or ARGS.alias
        client = anthropic_api.Client(self, stream) if stream else serving.Client(self, False)
        ev = anthropic_api.Events(client, opt["show_thinking"]) if stream else None
        one = p.get("parallel_tool_calls") is False
        forced = choice == "required" or isinstance(choice, dict)
        names = [t["function"]["name"] for t in tools] if forced else []
        if isinstance(choice, dict):
            names = [choice["name"]]
            one = one or not choice.get("more")
        reply = tool_calls.Reply(tools, ev.emit if stream else None, one)
        if tools:
            p["_marks"] = MARKS
        p["_lp"] = None
        p["_constraint"] = constraint_for(p, p["_in_think"], tools, choice)
        mon = MON.begin(key, len(ids), len({t for t in ids if t >= VOCAB_N})) if MON is not None else None
        p["_mon"] = mon
        result = {}
        try:
            with client:
                if stream:
                    ev.start(mid, model, len(ids))  # first, before the queue: pings may follow while it waits
                with POOL.turn(key or "", client, ids) as worker:
                    try:
                        r = forced_call(ids, p, reply, client, names, worker) if forced else generate(ids, p, reply.text, client, worker)
                        result["r"] = r
                        finish = reply.finish(r["finish"])
                        if forced and not reply.calls and finish != "length":
                            raise EngineError("tool_choice asked for a tool call, but the model did not write a valid one")
                    except serving.Gone:
                        raise
                    except Exception as e:  # noqa
                        if not stream:
                            raise
                        import traceback
                        traceback.print_exc()  # the stream has begun: the error goes into it
                        ev.fail(400 if isinstance(e, (RequestError, images.ImageError)) else 500, str(e))
                        return client.end()
                    if stream:
                        ev.finish(r, finish)
                        return client.end()
            return self._json(200, anthropic_api.message(mid, model, reply, r, finish, opt["show_thinking"]))
        except BaseException as e:
            result["error"] = e
            raise
        finally:
            free_constraint(p)
            if mon is not None:
                MON.end(mon, result.get("r"), result.get("error"))

    def respond(self, p, ids, chat, tools=None, choice="auto", key=None):
        rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24]
        created = int(time.time())
        check_length(ids, POOL.workers[0].engine.n_ctx)  # before any byte of a stream is sent
        loop_settings(p)
        stream = bool(p.get("stream"))
        base = {"id": rid, "object": ("chat.completion.chunk" if chat else "text_completion") if stream else
                ("chat.completion" if chat else "text_completion"), "created": created, "model": ARGS.alias}
        client = serving.Client(self, stream)
        k = logprob_k(p, chat)
        col = logprobs.Collector(k, TOKENS, THINK_END) if k is not None else None
        p["_lp"] = col

        def chunk(delta, finish=None):
            return dict(base, choices=[{"index": 0, "delta": delta, "finish_reason": finish} if chat else
                                       {"index": 0, "text": delta, "finish_reason": finish}])

        def with_lp(c, kind):
            """A stream chunk with the logprobs of the tokens it is the first to carry."""
            if col is not None:
                if not chat:
                    c["choices"][0]["logprobs"] = col.completion(rest=True)
                elif kind == "reasoning":
                    c["choices"][0]["logprobs"] = {"content": [], "reasoning_content": col.take("reasoning")}
                else:
                    c["choices"][0]["logprobs"] = {"content": col.take("content")}
            return c

        def emit(kind, *v):
            if kind == "call":
                client.send(with_lp(chunk({"tool_calls": [dict(v[1], index=v[0])]}), "content"))
            elif v[0]:
                client.send(with_lp(chunk({"reasoning_content" if kind == "reasoning" else "content": v[0]} if chat else v[0]), kind))

        def progress(t0):
            """return_progress, as llama-server has it: chunks with prompt_progress while the prompt is read."""
            state = {"last": -1, "cache": None, "t": 0.0}

            def get():
                v = (worker.engine if worker is not None else WORKER.engine).progress()
                if v is None or v[1] != len(ids) or v[0] == state["last"] or time.time() - state["t"] < 0.9:
                    return None
                if state["cache"] is None:
                    state["cache"] = v[0] if v[0] < v[1] else 0
                state.update(last=v[0], t=time.time())
                return dict(chunk({} if chat else ""), prompt_progress={"total": v[1], "cache": state["cache"], "processed": v[0],
                                                                       "time_ms": round((time.time() - t0) * 1e3)})
            return get

        one = p.get("parallel_tool_calls") is False
        forced = chat and (choice == "required" or isinstance(choice, dict))
        names = [t["function"]["name"] for t in tools] if forced else []
        if isinstance(choice, dict):
            names = [choice["name"]]
            one = one or not choice.get("more")
        reply = tool_calls.Reply(tools, emit if stream else None, one)
        if tools:
            p["_marks"] = MARKS
        if stream and p.get("return_progress"):
            p["_progress"] = progress
        p["_constraint"] = constraint_for(p, chat and p.get("_in_think"), tools, choice)
        mon = MON.begin(key, len(ids), len({t for t in ids if t >= VOCAB_N})) if MON is not None else None
        p["_mon"] = mon
        result = {}
        try:
            return self._respond(p, ids, chat, stream, client, chunk, reply, forced, names, key, base, result)
        except BaseException as e:
            result["error"] = e
            raise
        finally:
            free_constraint(p)
            if mon is not None:
                MON.end(mon, result.get("r"), result.get("error"))

    def _respond(self, p, ids, chat, stream, client, chunk, reply, forced, names, key, base, result):
        with client, POOL.turn(key or "", client, ids) as worker:
            if stream and chat:
                client.send(chunk({"role": "assistant", "content": ""}))
            try:
                r = forced_call(ids, p, reply, client, names, worker) if forced else generate(ids, p, reply.text, client, worker)
                result["r"] = r
                finish = reply.finish(r["finish"])
                if forced and not reply.calls and finish != "length":
                    raise EngineError("tool_choice asked for a tool call, but the model did not write a valid one")
            except serving.Gone:
                raise
            except Exception as e:  # noqa
                if not stream:
                    raise
                import traceback
                traceback.print_exc()  # the headers are out, so the error goes into the stream
                client.send(serving.error(str(e), "server_error"))
                return client.end()
            usage = {"prompt_tokens": r["n_prompt"], "completion_tokens": r["n_gen"], "total_tokens": r["n_prompt"] + r["n_gen"],
                     "prompt_tokens_details": {"cached_tokens": max(0, r["n_prompt"] - r["timings"]["prompt_n"])}}
            more = {"usage": usage, "timings": r["timings"]}
            if r["loop"]["mode"] != "off":
                more["loop_detected"] = bool(r["loop"].get("detected"))
                more["loop_stats"] = r["loop"]
            if p.get("return_token_ids"):  # generated token ids (draft-vocabulary building)
                more["token_ids"] = r["ids"]
            col = p.get("_lp")
            if stream:
                last = dict(chunk({} if chat else "", finish), **more)
                if col is not None:
                    last["choices"][0]["logprobs"] = col.chat(rest=True) if chat else col.completion(rest=True)
                client.send(last)
                if (p.get("stream_options") or {}).get("include_usage"):
                    client.send(dict(base, choices=[], usage=usage))
                return client.end()
        if chat:
            choice = {"index": 0, "message": reply.message(), "finish_reason": finish}
        else:
            choice = {"index": 0, "text": reply.reasoning + reply.content, "finish_reason": finish}
        if col is not None:
            choice["logprobs"] = col.chat() if chat else col.completion()
        return self._json(200, dict(base, choices=[choice], **more))


class Nobody:
    """The client of a request that comes from no connection."""
    on_gone = progress = None

    def check(self):
        pass

    def gone(self):
        return False


NOBODY = Nobody()


DISK = None  # the DiskStore the cards share, when several cards store conversations (solo_disk_new)


def storage_on(folder, gb):
    """From now on, conversations that do not fit in memory are stored in `folder`, up to `gb` GB, on every card (several
    cards share one store of them, so a stored conversation resumes on any card); what an earlier run with the same model and
    settings stored there is found again. Waits until every card is between requests. Conversations of fewer than 2,048
    tokens are never stored. Raises EngineError."""
    global DISK
    if POOL is None or not POOL.loaded():
        raise EngineError("the model is not loaded yet")
    es = [w.engine for w in POOL.workers]
    if not all(e.can_store for e in es):
        raise EngineError("this engine library cannot switch storage on while it runs (it is older than 0.6.0)")
    os.makedirs(folder, mode=0o700, exist_ok=True)
    with contextlib.ExitStack() as hold:  # every card idle: a card must not read its list while it changes
        for w in POOL.workers:
            hold.enter_context(w.queue.turn(NOBODY))
        if POOL.store is None:
            if es[0].L.solo_storage_attach(es[0].h, folder.encode(), float(gb)) != 0:
                raise EngineError(es[0].L.solo_open_error().decode("utf-8", "replace"))
            return
        L = es[0].L
        fp = L.solo_fingerprint(ARGS.model.encode(), es[0].n_batch, 0 if ARGS.no_mtp else 1)
        d = L.solo_disk_new(POOL.store, folder.encode(), float(gb), fp)
        if not d:
            raise EngineError(L.solo_open_error().decode("utf-8", "replace"))
        for e in es:
            if L.solo_disk_attach(e.h, d) != 0:
                raise EngineError("a card does not park conversations (NEO_PARK_GB=0?), so it cannot store them")
        DISK = d


def stop_and_store(grace=8.0):
    """End the server: new requests are refused, the answers being written get `grace` seconds, then every card's
    conversations (the running one and the parked ones, 2,048 tokens or more) go to storage, if it is on, and the process
    ends. With storage_on() first, what is in RAM and on the cards survives the restart."""
    POOL.drain(grace)
    try:
        for w in POOL.workers if KEEP_CONVERSATIONS else ():  # the web page's restart may drop them instead
            if w.engine is not None and w.engine.stored():  # parked conversations survive a restart when storage is on
                w.engine.close()
    finally:
        os._exit(0)


CARDS = {}  # nvidia-smi number -> {"state": loading | ready | removing | failed, "since", "error"}; see cards_state()
LOAD_S = []  # how long the cards took to load, for the progress of the next one
CARDS_MU = threading.Lock()


def cards_state():
    """Every card the server has or is loading or taking out, by nvidia-smi number: its state (loading, ready, removing,
    failed), seconds in it, the loading progress from 0 to 1 (an estimate from how long the earlier cards took), and for a
    card in the pool what it is doing."""
    out = []
    live = {w.gpu: w for w in POOL.workers} if POOL else {}
    with CARDS_MU:
        items = sorted(CARDS.items())
    for g, c in items:
        e = dict(c, gpu=g, seconds=round(time.time() - c["since"], 1))
        if c["state"] == "loading":
            est = (sum(LOAD_S) / len(LOAD_S)) if LOAD_S else 60.0
            e["progress"] = round(min(0.99, e["seconds"] / max(est, 1.0)), 2)
        elif c["state"] == "ready":
            e["progress"] = 1.0
        w = live.get(g)
        if w is not None:
            e.update(busy=w.busy, served=w.served, conversation=w.key is not None)
        e.pop("since", None)
        out.append(e)
    return out


def _remember_cards():
    """neo.conf's gpus follows the cards the server has, so that a restart keeps them (only in an installation set up by
    ./neo; quietly nothing otherwise)."""
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "setup"))
        from neolib import conf  # noqa: E402
        c = conf.load(quiet=True)
        if c is None:
            return
        c["gpus"] = ",".join(str(w.gpu) for w in sorted(POOL.workers, key=lambda w: w.gpu))
        conf.save(c)
    except Exception as e:  # noqa: BLE001 - the server goes on; the setting is only for the next start
        print(f"neo: neo.conf not updated with the cards: {e}", file=sys.stderr, flush=True)


def add_card(gpu, wait=False):
    """Load the model on card `gpu` (nvidia-smi's number) while the other cards go on serving, and add it to the pool when
    it is ready: it shares their conversation store and storage. Returns at once (wait=False) or when done; the progress is
    in cards_state(). Raises EngineError if the card is already there or the server cannot add cards."""
    global VOCAB_N
    gpu = int(gpu)
    if POOL is None or POOL.store is None:
        raise EngineError("cards can be added only to the several-card server (server/multi_gpu_server.py)")
    with CARDS_MU:
        if CARDS.get(gpu, {}).get("state") in ("loading", "ready", "removing"):
            raise EngineError(f"card {gpu} is already {CARDS[gpu]['state']}")
        CARDS[gpu] = {"state": "loading", "since": time.time()}

    def run():
        t0 = time.time()
        try:
            e = Engine(ARGS.lib, ARGS.model, ARGS.ctx, ARGS.batch, not ARGS.no_mtp, not ARGS.no_lookup, device=gpu, store=POOL.store)
            if e.n_batch != POOL.workers[0].engine.n_batch:  # one fingerprint and one store layout for every card
                e.close()
                raise EngineError(f"card {gpu} chose a prompt batch of {e.n_batch}, the others {POOL.workers[0].engine.n_batch} "
                                  "(less free VRAM?); set --batch to the same for all")
            if DISK is not None and e.L.solo_disk_attach(e.h, DISK) != 0:
                e.close()
                raise EngineError(f"card {gpu} does not park conversations, so it cannot share their storage")
            LOAD_S.append(time.time() - t0)
            POOL.add(pool.Worker(None, gpu, e))
            with CARDS_MU:
                CARDS[gpu] = {"state": "ready", "since": time.time()}
            print(f"neo: card {gpu} added in {time.time() - t0:.0f} s", file=sys.stderr, flush=True)
            _remember_cards()
        except Exception as ex:  # noqa: BLE001
            with CARDS_MU:
                CARDS[gpu] = {"state": "failed", "since": time.time(), "error": str(ex)}
            print(f"neo: card {gpu} could not be added: {ex}", file=sys.stderr, flush=True)
    th = threading.Thread(target=run, daemon=True)
    th.start()
    if wait:
        th.join()
        if CARDS[gpu]["state"] != "ready":
            raise EngineError(CARDS[gpu].get("error", "the card was not added"))


def remove_card(gpu, wait=False, timeout=None):
    """Take the model off card `gpu`: no new requests go to it, its running answer finishes, its conversations move to
    another card (or, if that fails, to storage when it is on), then its VRAM is freed. Never the last card. Returns at
    once (wait=False) or when done; see cards_state(). Raises EngineError for the last card or a card that is not there."""
    global WORKER
    gpu = int(gpu)
    w = next((x for x in POOL.workers if x.gpu == gpu), None) if POOL else None
    if w is None:
        raise EngineError(f"card {gpu} is not serving")
    if len([x for x in POOL.workers if not x.leaving]) < 2:
        raise EngineError("the last card cannot be taken out")
    with CARDS_MU:
        CARDS[gpu] = {"state": "removing", "since": time.time()}

    def run():
        global WORKER
        try:
            moved, tokens = POOL.remove(w, timeout)
            WORKER = POOL.workers[0]
            w.engine.close()
            with CARDS_MU:
                CARDS.pop(gpu, None)
            print(f"neo: card {gpu} taken out; {moved} conversations ({tokens} tokens) moved to another card", file=sys.stderr, flush=True)
            _remember_cards()
        except Exception as ex:  # noqa: BLE001
            with CARDS_MU:
                CARDS[gpu] = {"state": "ready" if w in POOL.workers else "failed", "since": time.time(), "error": str(ex)}
            print(f"neo: card {gpu} could not be taken out: {ex}", file=sys.stderr, flush=True)
    th = threading.Thread(target=run, daemon=True)
    th.start()
    if wait:
        th.join()
        if gpu in CARDS:
            raise EngineError(CARDS[gpu].get("error", "the card was not taken out"))


def stopper(grace):
    """SIGTERM: new requests are refused, the current answer gets `grace` seconds, then the process ends."""
    def run():
        stop_and_store(grace)

    def handle(sig, frame):
        if POOL is None or POOL.closed:
            os._exit(0)
        threading.Thread(target=run, daemon=True).start()
    signal.signal(signal.SIGTERM, handle)
    signal.signal(signal.SIGINT, handle)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 64
    address_family = socket.AF_INET

    def __init__(self, addr, handler):
        if ":" in addr[0]:
            self.address_family = socket.AF_INET6
        super().__init__(addr, handler)


def ready():
    """Whether every card has its model (before that, requests get 503)."""
    return POOL is not None and POOL.loaded()


def conf_gpu():
    """The card this process was given, as the engine numbers it.

    The launcher sets CUDA_VISIBLE_DEVICES to the nvidia-smi number of the card, but CUDA then renumbers the cards it
    was given from 0: with CUDA_VISIBLE_DEVICES=1 the one visible card is device 0 to the engine. Passing the nvidia-smi
    number on asked for a device that does not exist and the server refused to start on any card but the first."""
    return 0


def make_store(cards, args):
    """The one conversation store every card shares (the several-card server makes it also for one card, so that cards can
    be added while it runs), or None for the plain one-card server (which makes its own).

    The slab sizes come from the model file, not from a loaded model: the store has to exist before the first card loads
    (engine/src/model.h, Model::store_sizes). The model checks them again when it attaches, so a disagreement fails at load.
    """
    L = ctypes.CDLL(args.lib)
    if not hasattr(L, "solo_store_sizes"):
        raise EngineError("this engine library cannot share a conversation store between cards (it is older than 0.5.0); "
                          "run ./neo setup, or build it again with engine/build.sh")
    L.solo_store_sizes.restype = ctypes.c_int
    L.solo_store_sizes.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(ctypes.c_long)]
    L.solo_store_new.restype = ctypes.c_void_p
    L.solo_store_new.argtypes = [ctypes.c_long, ctypes.c_long]
    L.solo_store_budget.argtypes = [ctypes.c_void_p, ctypes.c_long]
    L.solo_open_error.restype = ctypes.c_char_p
    s = (ctypes.c_long * 3)()
    if L.solo_store_sizes(args.model.encode(), 0 if args.no_mtp else 1, s) != 0:
        raise EngineError(L.solo_open_error().decode("utf-8", "replace"))
    store = L.solo_store_new(s[0], s[1])
    if not store:
        raise EngineError("cannot make the shared conversation store")
    budget = park_budget()
    L.solo_store_budget(store, budget)
    print(f"neo: one conversation store for {len(cards)} cards: pages of {s[0] / 1048576:.1f} MiB, snapshots of "
          f"{s[1] / 1048576:.1f} MiB, up to {budget / 1e9:.1f} GB", flush=True)
    return store


def park_budget():
    """System memory for parked conversations, one budget for all cards (the same rule as one card, engine/src/api.cpp).
    NEO_PARK_GB overrides it; 0 turns parking off, and with it handover between cards."""
    GB = 1e9
    v = os.environ.get("NEO_PARK_GB")
    if v:
        return max(0, int(float(v) * GB))
    table = 2 if os.environ.get("NEO_NGRAM") == "ssd" else 43
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    free = int(line.split()[1]) * 1024
                    break
            else:
                return 0
    except OSError:
        return 0
    b = max(0.0, (free / GB - table - 8) / 2)
    return int(b * GB) if b >= 2 else 0


def main(gpus=None):
    """Serve. gpus: the cards to use (None: the one this process was given, as 0.4.0 did). Several cards share one
    conversation store and one port (docs/UNITY-PLAN.md); multi_gpu_server.py passes the list."""
    global ARGS, POOL, WORKER, TOK, VOCAB, EOG, TEMPLATE, VISION, IMAGE_PAD, VOCAB_N
    serving.env_compat()  # the old SOLO_* names, before any setting is read and before the engine library loads
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8094)
    ap.add_argument("--ctx", type=int, default=65536, help="context size in tokens (default 65536, up to 1048576, the model's own limit)")
    ap.add_argument("--batch", type=int, default=int(os.environ.get("NEO_BATCH") or 0),
                    help="prompt tokens per forward call (env NEO_BATCH); unset or 0: 2048, or 1024 or 512 if VRAM is short")
    ap.add_argument("--kv-window", type=int, default=0,
                    help="tokens of K/V per layer kept in VRAM, the rest in system memory (env NEO_KV_WINDOW); unset: the whole context if it "
                    "fits, else as many as fit")
    ap.add_argument("--alias", default="qwen4-35b-a3b")
    ap.add_argument("--reasoning-effort", default="xhigh", choices=["off", "low", "high", "xhigh"])
    ap.add_argument("--loop-guard", default=os.environ.get("NEO_LOOP_GUARD", "nudge"), choices=list(LOOP_MODES),
                    help="loop guard default (per request: loop_guard); env NEO_LOOP_GUARD")
    ap.add_argument("--loop-escalate", type=int, default=int(os.environ.get("NEO_LOOP_ESCALATE", 8192)),
                    help="nudge: end reasoning if the loop persists this many tokens after detection (0: never)")
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--no-lookup", action="store_true")
    ap.add_argument("--api-key", default=os.environ.get("NEO_API_KEY", ""),
                    help="clients must send 'Authorization: Bearer KEY' (better: env NEO_API_KEY, which ps does not show)")
    ap.add_argument("--no-key-on-network", action="store_true",
                    help="allow --host with a network address without an API key: anyone who reaches the port can use the server")
    ap.add_argument("--stop-grace", type=float, default=8, help="seconds the current answer gets when the server is stopped")
    ap.add_argument("--mmproj", default=os.environ.get("NEO_MMPROJ", ""),
                    help="the image projector (mmproj-*.gguf, env NEO_MMPROJ): image input; unset: text only")
    ap.add_argument("--image-fetch", action="store_true", default=os.environ.get("NEO_IMAGE_FETCH", "") == "1",
                    help="fetch http(s) image URLs (env NEO_IMAGE_FETCH=1); without it only base64 data URLs are read")
    ap.add_argument("--image-max-mb", type=float, default=float(os.environ.get("NEO_IMAGE_MAX_MB") or 20),
                    help="the largest image file accepted, in MB (default 20)")
    ap.add_argument("--image-cache-mb", type=float, default=float(os.environ.get("NEO_IMAGE_CACHE_MB") or 256),
                    help="system memory for the rows of recently encoded images (default 256 MB)")
    ap.add_argument("--lib", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                  "../engine/build/libneo.so"))
    ARGS = ap.parse_args()
    if not serving.is_local(ARGS.host) and not ARGS.api_key and not ARGS.no_key_on_network:
        sys.exit(f"neo: cannot start: --host {ARGS.host} opens the server to the network, and there is no API key. Set NEO_API_KEY "
                 "(or --api-key), or add --no-key-on-network if that is really what you want.")
    stopper(ARGS.stop_grace)
    try:  # first, so that a taken port shows before the model is loaded; requests get 503 until it is
        srv = Server((ARGS.host, ARGS.port), Handler)
    except OSError as e:
        sys.exit(f"neo: cannot start: cannot listen on {ARGS.host}:{ARGS.port}: {e.strerror}")
    global MON
    MON = monitor.Monitor(sys.modules[__name__])
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    kv = read_gguf_kv(ARGS.model)
    TOK, VOCAB, EOG = build_tokenizer(kv)
    global THINK_END, ENCODE
    THINK_END = TOK.token_to_id("</think>")
    ENCODE = prompt_encoder(kv)
    MARKS.update({TOK.token_to_id(t): m for t, m in ((tool_calls.T_OPEN, tool_calls.OPEN), (tool_calls.T_CLOSE, tool_calls.CLOSE))
                  if TOK.token_to_id(t) is not None})
    TEMPLATE = make_template(kv)
    global TOKENS
    TOKENS = logprobs.Tokens(kv["tokenizer.ggml.tokens"], kv["tokenizer.ggml.token_type"])
    IMAGE_PAD = TOK.token_to_id("<|image_pad|>")
    IMAGE_OPT.fetch = ARGS.image_fetch
    IMAGE_OPT.max_bytes = int(ARGS.image_max_mb * (1 << 20))
    DEFAULTS["temp"] = float(kv.get("general.sampling.temp", 1.0))
    DEFAULTS["top_p"] = float(kv.get("general.sampling.top_p", 1.0))
    DEFAULTS["top_k"] = int(kv.get("general.sampling.top_k", 0))
    cards = list(gpus) if gpus else [conf_gpu()]
    if ARGS.mmproj:  # one encoder for every card, in this process; nothing of it loads without --mmproj
        if IMAGE_PAD is None:
            sys.exit("neo: cannot start: the model has no <|image_pad|> token, so it takes no images (drop --mmproj)")
        try:
            VISION = images.Vision(ARGS.lib, ARGS.mmproj, ARGS.image_cache_mb)
        except (OSError, AttributeError) as e:
            sys.exit(f"neo: cannot start: {e}")
        print(f"neo: image input on ({os.path.basename(ARGS.mmproj)}, at most {VISION.max_tokens} tokens an image"
              f"{', http(s) URLs fetched' if ARGS.image_fetch else ''})", file=sys.stderr, flush=True)
    store = make_store(cards, ARGS) if gpus else None  # one store for every card, so a conversation can move between them
    got = [None] * len(cards)

    def load(i):  # not in the main thread, which has to stay free for signals
        try:
            t0 = time.time()
            got[i] = Engine(ARGS.lib, ARGS.model, ARGS.ctx, ARGS.batch, not ARGS.no_mtp, not ARGS.no_lookup,
                            device=cards[i], store=store)
            LOAD_S.append(time.time() - t0)
        except AttributeError as e:  # a function is missing
            got[i] = f"the engine library belongs to another version ({str(e).split(':')[-1].strip()} is missing). Run ./neo setup, or build "                      "it again with engine/build.sh"
        except (EngineError, OSError) as e:
            got[i] = e
    # one card after another: the engine loads one model at a time (api.cpp), and the log stays readable
    for i in range(len(cards)):
        loader = threading.Thread(target=load, args=(i,), daemon=True)
        loader.start()
        while loader.is_alive():
            loader.join(0.5)
        if not isinstance(got[i], Engine):
            # a half-working pool would silently halve the throughput: name the card and stop
            print(f"neo: cannot start: card {cards[i]}: {got[i]}", file=sys.stderr, flush=True)
            os._exit(1)
    workers = [pool.Worker(i, cards[i], got[i]) for i in range(len(cards))]
    CARDS.update({g: {"state": "ready", "since": time.time()} for g in cards})
    VOCAB_N = got[0].L.solo_n_vocab(got[0].h)  # ids from here on are image tokens (images.py)
    POOL = pool.Pool(workers, store)
    WORKER = workers[0]  # the paths that do not route (one card)
    # several cards store parked conversations in one place, made here (one card does it itself at load)
    pd, pg = os.environ.get("NEO_PARK_DIR"), float(os.environ.get("NEO_PARK_DISK_GB") or 0)
    if store is not None and pd and pg > 0:
        try:
            storage_on(pd, pg)
        except EngineError as e:
            print(f"neo: cannot start: storage in {pd}: {e}", file=sys.stderr, flush=True)
            os._exit(1)
    print(f"Project Neo server on {ARGS.host}:{ARGS.port} (ctx {WORKER.engine.n_ctx}, batch {WORKER.engine.n_batch}, "
          f"effort {ARGS.reasoning_effort})", flush=True)
    while True:
        th.join(3600)


if __name__ == "__main__":
    main()
