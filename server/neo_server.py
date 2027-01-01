#!/usr/bin/env python3
"""Project Neo OpenAI-compatible server: /v1/chat/completions (streaming and not), /v1/completions, /v1/models,
/health. One request at a time on a P100, or several side by side (--slots).

The tokenizer and the chat template come from the GGUF itself: GPT-2 byte-level BPE built from the file's vocab and
merges with the qwen35 split pattern (what llama.cpp uses for pre-tokenizer 'qwen4'), and the file's Jinja template
rendered with reasoning_effort (off / low / high / xhigh).

usage: neo_server.py MODEL.gguf [--port 8094] [--ctx 65536] [--reasoning-effort xhigh] [--no-mtp] [--no-lookup]
"""
import argparse
import collections
import contextlib
import copy
import ctypes
import hashlib
import json
import os
import re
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
import jinja2.sandbox
import anthropic_api
import worker as process
import constrain
import images
import logprobs
import metrics
import monitor
import pool
import responses_api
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
    # the template is a program that comes with the model file: in the sandbox it can only make text
    env = jinja2.sandbox.ImmutableSandboxedEnvironment(loader=jinja2.BaseLoader(), extensions=["jinja2.ext.loopcontrols", GenerationTag])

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
    slot = 0  # which of the card's conversation slots this context is

    def __init__(self, lib, model, ctx, batch, mtp, lookup, device=0, store=None, slots=1, second=None):
        """model None: only the library, for what needs no card (grammars) while no card has the model."""
        self.L = ctypes.CDLL(lib)
        L = self.L
        L.neo_open.restype = ctypes.c_void_p
        L.neo_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        # several cards: a card of its own, and the store every card shares (docs/UNITY-PLAN.md)
        self.can_share = hasattr(L, "neo_open_dev")
        if self.can_share:
            L.neo_open_dev.restype = ctypes.c_void_p
            L.neo_open_dev.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                        ctypes.c_int, ctypes.c_void_p]
        L.neo_prefill.restype = ctypes.c_int
        L.neo_prefill.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_float,
                                   ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_ulonglong,
                                   ctypes.POINTER(ctypes.c_int)]
        L.neo_end.argtypes = [ctypes.c_void_p]
        L.neo_step.restype = ctypes.c_int
        L.neo_step.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        L.neo_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_long)]
        L.neo_n_ctx.argtypes = [ctypes.c_void_p]
        L.neo_n_batch.argtypes = [ctypes.c_void_p]
        L.neo_n_vocab.argtypes = [ctypes.c_void_p]
        L.neo_open_error.restype = ctypes.c_char_p
        L.neo_vram.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_long)]
        L.neo_sys_end.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.neo_park_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_long)]
        L.neo_drop_parked.argtypes = [ctypes.c_void_p]
        L.neo_disk_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_long)]
        L.neo_close.argtypes = [ctypes.c_void_p]
        L.neo_kv_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_long)]
        L.neo_cancel.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.neo_draft.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.neo_request.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int,
                                   ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        L.neo_loop_config.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                       ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int]
        L.neo_loop_status.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_long)]
        L.neo_force.restype = ctypes.c_int
        L.neo_force.argtypes = [ctypes.c_void_p, ctypes.c_int]
        # several cards (docs/UNITY-PLAN.md); absent in an engine from before 0.5.0
        self.can_handover = hasattr(L, "neo_conv_export")
        if self.can_handover:
            L.neo_set_device.argtypes = [ctypes.c_void_p]
            L.neo_conv_export.restype = ctypes.c_void_p
            L.neo_conv_export.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
            L.neo_conv_import.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            L.neo_conv_tokens.argtypes = [ctypes.c_void_p]
            L.neo_conv_free.argtypes = [ctypes.c_void_p]
            if hasattr(L, "neo_holds"):
                L.neo_holds.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
            if hasattr(L, "neo_conv_export_next"):
                L.neo_conv_export_next.restype = ctypes.c_void_p
                L.neo_conv_export_next.argtypes = [ctypes.c_void_p]
        self.second = second  # the other card, when two work as one (gpus = 0+1)
        if model is None:
            self.h = None
        elif second is not None:
            if not hasattr(L, "neo_open_pair"):
                raise EngineError("this engine library cannot run a model on two cards as one (it is older than 1.0.0); run ./neo setup")
            L.neo_open_pair.restype = ctypes.c_void_p
            L.neo_open_pair.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                        ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
            if slots > 1:
                self.slot_functions(L)
            self.h = L.neo_open_pair(model.encode(), ctx, batch, 1 if mtp else 0, 1 if lookup else 0, device, second, store, slots)
        elif slots > 1:
            if not hasattr(L, "neo_open_slots"):
                raise EngineError("this engine library serves one conversation at a time per card (it is older than 0.10.0); run ./neo setup")
            L.neo_open_slots.restype = ctypes.c_void_p
            L.neo_open_slots.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                         ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
            self.slot_functions(L)
            self.h = L.neo_open_slots(model.encode(), ctx, batch, 1 if mtp else 0, 1 if lookup else 0, device, store, slots)
        elif self.can_share and (device or store):
            self.h = L.neo_open_dev(model.encode(), ctx, batch, 1 if mtp else 0, 1 if lookup else 0, device, store)
        else:
            self.h = L.neo_open(model.encode(), ctx, batch, 1 if mtp else 0, 1 if lookup else 0)
        if model is not None:
            if not self.h:
                raise EngineError(L.neo_open_error().decode("utf-8", "replace"))
            self.n_ctx = L.neo_n_ctx(self.h)
            self.n_batch = L.neo_n_batch(self.h)
            self.on_card = (self.experts() or {}).get("on_card")  # of 256 experts a layer, on a card that streams the others; else None
        self.out = (ctypes.c_int * 64)()
        # only in newer libraries: stop a prompt read from another thread, and see how far it is
        self.can_cancel = hasattr(L, "neo_cancel")
        self.can_progress = hasattr(L, "neo_progress")
        if self.can_cancel:
            L.neo_cancel.argtypes = [ctypes.c_void_p, ctypes.c_int]
        if self.can_progress:
            L.neo_progress.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_long)]
        # storage switched on while running, and shared by several cards (0.6.0)
        self.can_store = hasattr(L, "neo_storage_attach")
        if self.can_store:
            L.neo_storage_attach.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_double]
            L.neo_disk_new.restype = ctypes.c_void_p
            L.neo_disk_new.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_double, ctypes.c_char_p]
            L.neo_disk_attach.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            L.neo_store_all.argtypes = [ctypes.c_void_p]
            L.neo_fingerprint.restype = ctypes.c_char_p
            L.neo_fingerprint.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        # image input (0.6.0): positions and image rows for the next prefill
        self.can_images = hasattr(L, "neo_prefill_images")
        if self.can_images:
            L.neo_prefill_pos.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
            L.neo_prefill_images.argtypes = [ctypes.c_void_p, images.PREP_FN, images.ROW_FN, ctypes.c_void_p]
        # logprobs (0.7.0): the engine's log-softmax of the rows it sampled
        self.can_adjust = hasattr(L, "neo_adjust")
        if self.can_adjust:
            L.neo_adjust.restype = None
            L.neo_adjust.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                     ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        self.can_logprobs = hasattr(L, "neo_logprobs") and L.neo_logprobs_size() == ctypes.sizeof(logprobs.Entry)
        if self.can_logprobs:
            L.neo_logprobs_config.argtypes = [ctypes.c_void_p, ctypes.c_int]
            L.neo_logprobs.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
            self.lp_buf = (logprobs.Entry * 64)()
        self.can_forget = hasattr(L, "neo_forget")
        if self.can_forget:
            L.neo_forget.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_long)]
            L.neo_forget_stored.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_long)]
        self.can_list = hasattr(L, "neo_conv_list")
        if self.can_list:
            L.neo_conv_list.restype = ctypes.c_long
            L.neo_conv_list.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_long]
            L.neo_conv_start.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
            L.neo_conv_forget.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p, ctypes.POINTER(ctypes.c_long)]
        # constrained output (0.7.0): response_format, strict tools
        self.can_constrain = hasattr(L, "neo_constrain")
        if self.can_constrain:
            L.neo_vocab_new.restype = ctypes.c_void_p
            L.neo_vocab_new.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_long), ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
            L.neo_grammar_new.restype = ctypes.c_void_p
            L.neo_grammar_new.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
            L.neo_grammar_free.argtypes = [ctypes.c_void_p]
            L.neo_grammar_states.restype = ctypes.c_long
            L.neo_grammar_states.argtypes = [ctypes.c_void_p]
            L.neo_constraint_new.restype = ctypes.c_void_p
            L.neo_constraint_new.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
                                              ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_char_p,
                                              ctypes.c_int]
            L.neo_constraint_free.argtypes = [ctypes.c_void_p]
            L.neo_constrain.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            L.neo_constraint_stats.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_long)]

    @staticmethod
    def slot_functions(L):
        """The types of the functions for several conversations on a card."""
        L.neo_slot.restype = ctypes.c_void_p
        L.neo_slot.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.neo_slot_share.argtypes = [ctypes.c_void_p, ctypes.c_double]
        L.neo_slot_order.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.neo_slot_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_long)]
        L.neo_slot_storage.argtypes = [ctypes.c_void_p, ctypes.c_void_p]

    def at_slot(self, i):
        """Another conversation slot of this card: the same model, a conversation of its own."""
        e = copy.copy(self)
        e.slot = i
        e.h = self.L.neo_slot(self.h, i)
        if not e.h:
            raise EngineError(self.L.neo_open_error().decode("utf-8", "replace"))
        e.out = (ctypes.c_int * 64)()
        if self.can_logprobs:
            e.lp_buf = (logprobs.Entry * 64)()
        return e

    def holds(self, ids, idle):
        """(tokens, here): how many tokens these ids share with the conversation they go on with, if this card has it (0: it does not);
        here: it is the one this context holds, not a parked one. idle: the context serves nothing now."""
        here = ctypes.c_int(0)
        return self.L.neo_holds(self.h, ids, len(ids), 1 if idle else 0, ctypes.byref(here)), bool(here.value)

    def slot_stats(self):
        s = (ctypes.c_long * 4)()
        self.L.neo_slot_stats(self.h, s)
        return dict(zip(("steps", "shared_steps", "in_shared_steps", "between_layers"), s))

    def request(self, stop, budget, mark):
        """Before prefill: where the answer will stop, and the tokens that start a reply."""
        s = sorted(t for t in stop if t >= 0)
        self.L.neo_request(self.h, (ctypes.c_int * max(1, len(s)))(*s), len(s), budget, (ctypes.c_int * max(1, len(mark)))(*mark),
                            len(mark))

    @contextlib.contextmanager
    def serving(self):
        """Around one request, whatever ends it: from its prefill on, its conversation is nobody else's to park or move."""
        try:
            yield
        finally:
            self.L.neo_end(self.h)

    def prefill(self, ids, temp, top_k, top_p, min_p, seed, imgs=None):
        """imgs: (positions, images.Feed) for a prompt with images; both hold for this prefill only."""
        arr = (ctypes.c_int * len(ids))(*ids)
        comp = ctypes.c_int(0)
        if imgs:
            if not self.can_images:
                raise EngineError("the engine library has no image input (it belongs to an older version)")
            pos, feed = imgs
            parr = (ctypes.c_int * len(pos))(*pos)  # kept alive until the prefill has run (the engine copies it too)
            self.L.neo_prefill_pos(self.h, parr, len(ids))
            self.L.neo_prefill_images(self.h, feed.prep, feed.row, None)
        t = self.L.neo_prefill(self.h, arr, len(ids), temp, top_k, top_p, min_p, seed, ctypes.byref(comp))
        return t, comp.value

    def cancel(self, on):
        if self.can_cancel:
            self.L.neo_cancel(self.h, 1 if on else 0)

    def progress(self):
        """(prompt tokens read so far, prompt tokens) of the running read, or None."""
        if not self.can_progress:
            return None
        v = (ctypes.c_long * 2)()
        self.L.neo_progress(self.h, v)
        return v[0], v[1]

    def step(self):
        """The next tokens, or None when the context is full."""
        n = self.L.neo_step(self.h, self.out, 64)
        if n < -1:
            raise EngineError("decode step failed (see the server log)")
        return list(self.out[:n]) if n > 0 else None

    def logprobs_config(self, k):
        """For the next requests: k < 0 off (the engine runs nothing for it), else the top-k count."""
        if self.can_logprobs:
            self.L.neo_logprobs_config(self.h, k)
        elif k >= 0:
            raise EngineError("the engine library has no logprobs (it belongs to an older version)")

    def constrain(self, c):
        """The constraint of the next prefill and steps (a handle of neo_constraint_new), or None."""
        if self.can_constrain:
            self.L.neo_constrain(self.h, c)

    def constraint_stats(self, c):
        s = (ctypes.c_long * 9)()
        self.L.neo_constraint_stats(self.h, c, s)
        return {"checks": s[0], "masks": s[1], "masks_cached": s[2], "mask_ms": round(s[3] / 1e3, 2), "states": s[4],
                "redrawn": s[5], "redrawn_again": s[6], "drafts_cut": s[7], "ms": round(s[8] / 1e3, 2)}

    def logprobs(self):
        """The entries of the tokens the last prefill, step or force decided."""
        n = self.L.neo_logprobs(self.h, self.lp_buf, 64)
        return [logprobs.read(self.lp_buf[i]) for i in range(n)]

    def kv(self):
        s = (ctypes.c_long * 7)()
        self.L.neo_kv_stats(self.h, s)
        return dict(zip(("window", "newest", "pinned_bytes", "fetched", "unslotted", "hits", "staged"), s)) if s[0] else None

    def experts(self):
        """Expert streaming: experts of each layer on the card, and what steps and prompts have asked for and fetched; None: all are there."""
        if not hasattr(self.L, "neo_expert_stats"):
            return None
        s = (ctypes.c_longlong * 17)()
        self.L.neo_expert_stats(ctypes.c_void_p(self.h), s)
        names = ("asked", "fetched", "bytes", "layers_fetching", "layers")
        return {"on_card": s[0], "of": 256, "steps": dict(zip(names, s[1:6])), "prompts": dict(zip(names, s[9:14]))} if s[0] else None

    def parked(self):
        s = (ctypes.c_long * 12)()
        self.L.neo_park_stats(self.h, s)
        return dict(zip(("parked", "tokens", "bytes_used", "bytes_pinned", "bytes_budget", "hits", "partial_hits", "misses", "parkings", "evictions",
                         "last_park_us", "last_resume_us"), s))

    def stored(self):
        s = (ctypes.c_long * 12)()
        self.L.neo_disk_stats(self.h, s)
        return dict(zip(("stored", "bytes", "bytes_limit", "bytes_written", "bytes_read", "writes", "reads", "evictions", "refused", "damaged",
                         "last_write_ms", "last_read_ms"), s)) if s[2] else None

    def close(self):
        self.L.neo_close(self.h)

    def store_all(self):
        """This context's conversation and the card's parked ones to storage; waits until they are written."""
        self.set_device()
        self.L.neo_store_all(self.h)

    def vram(self):
        s = (ctypes.c_long * 2)()
        self.L.neo_vram(self.h, s)
        return list(s)

    def loop_config(self, mode, g):
        self.L.neo_loop_config(self.h, mode, g["span"], g["min_rep"], g["window"], g["mult"], g["base"],
                                g["allowed"], g["decay"])

    def adjust(self, a, out_from):
        """The next request's penalties and logit_bias (None: none, and nothing of them runs), and where in its prompt the answer began."""
        if not self.can_adjust:
            if a:
                raise RequestError("penalties and logit_bias: the engine library belongs to an older version (run ./neo setup)")
            return
        a = a or {"presence": 0, "frequency": 0, "repetition": 1, "bias": {}}
        ids, control = list(a["bias"]), [i for i, x in enumerate(TOKENS.special) if x] if TOKENS is not None else []
        self.L.neo_adjust(self.h, a["presence"], a["frequency"], a["repetition"], (ctypes.c_int * max(1, len(ids)))(*ids),
                          (ctypes.c_float * max(1, len(ids)))(*a["bias"].values()), len(ids), (ctypes.c_int * max(1, len(control)))(*control),
                          len(control), out_from)

    def loop_status(self):
        s = (ctypes.c_long * 9)()
        self.L.neo_loop_status(self.h, s)
        return list(s)

    def force(self, tok):
        return self.L.neo_force(self.h, tok)

    def stats(self):
        s = (ctypes.c_long * 4)()
        self.L.neo_stats(self.h, s)
        return list(s)

    # ---- several cards (docs/UNITY-PLAN.md) ---------------------------------------------------

    def set_device(self):
        """Make this context's card and scratch current for the calling thread. Every request starts with it."""
        self.L.neo_set_device(self.h)

    def conv_export(self, prompt_ids):
        """Detach the parked conversation that shares the longest start with this prompt: an opaque handle, or None."""
        ids = [int(t) for t in prompt_ids]  # the engine matches token ids, not the routing key
        arr = (ctypes.c_int * max(1, len(ids)))(*ids)
        return self.L.neo_conv_export(self.h, arr, len(ids)) or None

    def conv_export_next(self):
        """Detach any conversation of this card, the running one included (a card being taken out); None when none is left."""
        return self.L.neo_conv_export_next(self.h) or None

    def conv_tokens(self, handle):
        """How many tokens the exported conversation holds (for the log)."""
        return self.L.neo_conv_tokens(handle)

    def conv_import(self, handle):
        """Take a handle from conv_export over. False: refused, and the handle is still the caller's to free."""
        return self.L.neo_conv_import(self.h, handle) == 0

    def conv_free(self, handle):
        self.L.neo_conv_free(handle)


ARGS = None
MON = None    # monitor.Monitor: the web page's figures
KEEP_CONVERSATIONS = True  # False: a restart from the page drops them
POOL = None   # pool.Pool: the cards, one worker each; one card is a pool of one
WORKER = None  # the only worker, for the paths that do not route (a single card)
LIBRARY = None  # the engine library without a card (library())
PART = os.environ.get("NEO_PART", "")  # the model this process runs for the front server (front.py), "" when it is a server of its own
STARTED = threading.Event()  # cleared by --no-load until requests can be taken
STARTED.set()
PAUSED = False   # the user took the model off by hand: no request loads it (load_on_request) until it is loaded by hand again
EMPTY_OK = False  # started with no card (--no-load), or unloaded for being idle: the pool may be empty, and the last card can be taken out
IDLE_OFF = None   # {"at": time, "minutes": the limit}: the model was taken off for being idle, and no card has it since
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
LOOP_RANGES = {"span": (int, 1, 1 << 20), "min_rep": (int, 1, 1 << 20), "window": (int, 1, 1 << 21), "mult": ((int, float), 0, 1000),
               "base": ((int, float), 0, 10), "allowed": (int, 0, 1 << 20), "decay": (int, 0, 1 << 30), "escalate": (int, 0, 1 << 30)}


def loop_settings(p):
    g = dict(LOOP_DEFAULTS, mode=ARGS.loop_guard, escalate=ARGS.loop_escalate)
    v = p.get("loop_guard")
    if isinstance(v, str):
        g["mode"] = v
    elif isinstance(v, dict):
        g.update({k: v[k] for k in v if k in g})
    if not isinstance(g["mode"], str) or g["mode"] not in LOOP_MODES:
        raise RequestError("loop_guard: mode must be one of " + ", ".join(LOOP_MODES))
    for k, (kind, lo, hi) in LOOP_RANGES.items():
        if isinstance(g[k], bool) or not isinstance(g[k], kind) or not lo <= g[k] <= hi:
            raise RequestError(f"loop_guard: {k} must be a {'whole ' if kind is int else ''}number from {lo} to {hi}")
    return g


KEYS = collections.OrderedDict()  # what the last requests' keys were made of: key -> (sys_end, tokens hashed, the name the client gave), for conversations()


def conversation_key(prompt_ids, sys_end, header=None, note=True):
    """Which conversation a request belongs to, for routing only (docs/UNITY-PLAN.md section 7).

    A harness reuses one system prompt across all its conversations, so hashing from the start would put every one of them
    on one card. The key is the first 512 tokens after the system prompt, which is the first user turn. It is only a hint:
    the engine still matches conversations by their longest common token prefix, so a wrong key costs one handover, never a
    wrong answer. A client that knows its own id can send X-Conversation-Id and that is used instead.
    """
    start = min(sys_end, len(prompt_ids))
    part = prompt_ids[start:start + 512]
    if not part:
        start, part = 0, prompt_ids[:512]
    k = hash_ids(part)
    if note:
        with KEYS_MU:
            KEYS.pop(k, None)
            KEYS[k] = (start, len(part), "id:" + header[:128] if header else None)
            while len(KEYS) > 500:
                KEYS.popitem(last=False)
    return "id:" + header[:128] if header else k


KEYS_MU = threading.Lock()


def hash_ids(ids):
    return hashlib.blake2b(b"".join(int(t).to_bytes(4, "little") for t in ids), digest_size=8).hexdigest()


def key_of(ids):
    """The key of the conversation that begins with these tokens: as its last request had it, or as a request without a long system prompt has."""
    with KEYS_MU:
        seen = list(reversed(KEYS.items()))
    made = {}
    for k, (a, n, name) in seen:
        if len(ids) >= a + n:
            if (a, n) not in made:
                made[a, n] = hash_ids(ids[a:a + n])
            if made[a, n] == k:
                return name or k
    return conversation_key(ids, 0, note=False)


def check_length(prompt_ids, n_ctx):
    room = n_ctx - len(prompt_ids) - CTX_RESERVE
    if room <= 0:
        raise RequestError(f"This model's maximum context length is {n_ctx - CTX_RESERVE - 1} tokens here, and the prompt has {len(prompt_ids)} "
                           f"tokens (the server's context: {n_ctx})", "context_length_exceeded")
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


STOPPING = threading.Event()  # the answers being written are to end now (end_answers)


def go_on():
    """Between two steps of a request: raises serving.Stopping when the server is ending."""
    if STOPPING.is_set():
        raise serving.Stopping()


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
    stops = [s for s in stops if s]  # an empty one would end every answer before its first letter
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
    think_max = think_limit(p) if in_think else None
    col = p.get("_lp")  # logprobs.Collector, or None: the request asks for none, and the engine computes none
    if col is not None:
        col.start(in_think)
    with (worker.queue if worker is not None else WORKER.queue).turn(client), ENGINE.serving():
        ENGINE.set_device()
        ENGINE.cancel(False)
        go_on()  # after cancel(False): end_answers sets the flag first and cancels then
        ENGINE.L.neo_draft(ENGINE.h, 0 if p.get("draft") is False else 1)  # "draft": false: one token per step
        ENGINE.L.neo_sys_end(ENGINE.h, int(p.get("_sys_end") or 0))
        ENGINE.request(set(eog) | set(ends), max_tokens, p.get("_mark") or [])
        client.on_gone = lambda: ENGINE.cancel(True)
        ENGINE.loop_config(LOOP_MODES[lmode], lg)
        ENGINE.adjust(p.get("_adjust"), p.get("_out_from", len(prompt_ids)))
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
            client.progress = p["_progress"](t0, ENGINE)
        feed, img_in = None, None
        if found:
            feed = images.Feed(VISION, found, ENGINE.h)
            feed.stop = STOPPING.is_set
            img_in = (pos4, feed)
        first, computed = ENGINE.prefill(prompt_ids, temp, top_k, top_p, min_p, seed, img_in)
        client.progress = None
        while first == -3:
            client.check()
            ENGINE.cancel(False)  # meant for an earlier request; what was read is kept
            go_on()
            first, computed = ENGINE.prefill(prompt_ids, temp, top_k, top_p, min_p, seed, img_in)
        if first < 0:
            go_on()
        if first == -4:  # an image could not be read: the request fails, never without the image
            raise images.ImageError((feed.error if feed and feed.error else "an image of the prompt could not be read"))
        if first < 0:
            raise EngineError("reading the prompt failed (see the server log)")
        t1 = time.time()
        if mon is not None:
            mon.writing(computed, feed.encode_ms if feed else 0.0, feed.encoded if feed else 0)
        ids = []
        done = 0
        held = ""  # the end of the text so far, while a stop string may begin with it: not given yet
        reasoning, content = "", ""
        finish = "length"
        stop_hit = None
        pending = [first]
        lps = ENGINE.logprobs() if col is not None else None  # one entry per pending token
        while True:
            client.check()
            go_on()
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
                    tail, held = held + tail, ""
                    at = [(k, n) for n, x in enumerate(stops) for k in [tail.find(x)] if k >= 0]
                    if at:
                        k, n = min(at)
                        tail, stop_hit = tail[:k], tool_calls.plain(stops[n])
                        finish = "stop"
                        stop_now = True
                    elif not stop_now:
                        k = next((k for k in range(max(0, len(tail) - max(map(len, stops)) + 1), len(tail)) if any(x.startswith(tail[k:]) for x in stops)), None)
                        if k is not None:
                            tail, held = tail[:k], tail[k:]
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
            if think_max is not None and in_think and len(ids) >= think_max and done == len(ids) and THINK_END is not None:
                think_max = None
                pending, lps = [], None if col is None else []
                for t in [*THINK_CUT, THINK_END]:
                    if ENGINE.force(t) != 0:
                        break
                    pending.append(t)
                    if col is not None:
                        lps += ENGINE.logprobs()
                if pending:
                    continue
            pending = ENGINE.step()
            if pending is None:
                finish = "length"
                break
            if col is not None:
                lps = ENGINE.logprobs()
        if held:  # the answer ended otherwise (the context is full, the loop guard): it was no stop string
            if in_think:
                reasoning += held
            else:
                content += held
            if on_text:
                on_text("reasoning" if in_think else "content", held)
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
    if ENCODE is not None:
        ENCODE.wrote(prompt_ids, ids)  # the card is free again: this only spares the next turn some reading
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


THINK_CUT = []  # the tokens of THINK_CUT_TEXT
THINK_CUT_TEXT = "\n\nI have used the thinking I was given, so I answer now with what I have.\n"


def think_limit(p):
    """The most tokens of reasoning the request wants, or None: thinking_budget (Qwen's name; thinking_budget_tokens is llama.cpp's), by
    itself or in chat_template_kwargs, or OpenRouter's reasoning.max_tokens. At the limit the server closes the reasoning, with a sentence
    that says so, and the model answers. A step writes several tokens, so it can be a few more."""
    for d, k in ((p, "thinking_budget"), (p, "thinking_budget_tokens"), (p.get("chat_template_kwargs"), "thinking_budget"), (p.get("reasoning"), "max_tokens")):
        v = d.get(k) if isinstance(d, dict) else None
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, int) or v < -1:
            raise RequestError(f"{k}: must be a whole number of 0 or more (-1: no limit)")
        return None if v < 0 else v
    return None


def chat_prompt(p):
    """(prompt ids, whether the answer starts inside the reasoning, tools or None, tool choice)"""
    effort = p.get("reasoning_effort")
    ctk = p.get("chat_template_kwargs") or {}
    if effort is None:
        effort = ctk.get("reasoning_effort")
    if effort is None and ctk.get("enable_thinking") is False:
        effort = "off"
    rz = p.get("reasoning") if isinstance(p.get("reasoning"), dict) else {}  # OpenRouter's: {"effort": ...}, {"enabled": false}
    if effort is None and (rz.get("enabled") is False or rz.get("effort") == "none"):
        effort = "off"
    if effort is None and rz.get("effort") is not None:
        effort = rz["effort"]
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
        if loop_settings(p)["mode"] in ("nudge", "end_reasoning", "stop"):  # the same step again and again (a loop inside one answer is the engine's)
            msgs = tool_calls.note_repeats(msgs)
        messages = tool_calls.history(msgs)
        if choice == "none":
            tools = None  # the model does not see the tools, so it cannot call them
        later = p.get("_later") or ()  # tools that the messages bring in (anthropic_api.Tools)
        text = render(messages, effort, tool_calls.guard([t for t in tools or () if t["function"]["name"] not in later]))
    except tool_calls.ToolError as e:
        raise RequestError(str(e))
    except jinja2.TemplateError as e:
        raise RequestError(f"messages: {e}")
    if p.get("_no_think") and text.endswith("<think>"):  # an effort, but no reasoning for this reply (anthropic_api)
        text += "</think>"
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
        if k in ("max_tokens", "max_completion_tokens", "n_predict") and v < 1:
            if v == 0:  # it was taken for "not given", so the answer had no limit at all
                raise RequestError(f"{k}: must be 1 or more (-1, or leaving it out: no limit)")
            p[k] = None  # llama.cpp's -1: no limit
        elif k == "seed":
            p[k] = int(v) % (1 << 64)
        elif k == "top_k":
            p[k] = max(0, int(v))
    v = p.get("stop")
    if v is not None and not isinstance(v, str) and not (isinstance(v, list) and all(isinstance(x, str) for x in v)):
        raise RequestError("stop: must be a string or a list of strings")
    if isinstance(v, list) and (len(v) > 256 or sum(map(len, v)) > 1 << 16) or isinstance(v, str) and len(v) > 1 << 16:
        raise RequestError("stop: at most 256 strings of 65,536 characters in all")  # each is looked for at every token
    for k, kind, what in (("stream_options", dict, "an object"), ("chat_template_kwargs", dict, "an object"), ("reasoning_effort", str, "a string"),
                          ("stream", (bool, int), "true or false"), ("reasoning", dict, "an object"), ("include_reasoning", bool, "true or false")):
        if p.get(k) is not None and not isinstance(p[k], kind):
            raise RequestError(f"{k}: must be {what}")
    think_limit(p)
    if p.get("n") not in (None, 1):
        raise RequestError("n: only one answer per request is supported")
    check_not_done(p)
    p["_adjust"] = adjustments(p)


def adjustments(p):
    """presence_penalty, frequency_penalty, repetition_penalty and logit_bias as the engine takes them, or None when they change nothing."""
    out = {}
    for name, keys, neutral, lo, hi in (("presence", ("presence_penalty",), 0, -2, 2), ("frequency", ("frequency_penalty",), 0, -2, 2),
                                        ("repetition", ("repetition_penalty", "repeat_penalty"), 1, 0.01, 10)):
        out[name] = float(neutral)
        for k in keys:
            v = p.get(k)
            if v is None:
                continue
            if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or not lo <= v <= hi:
                raise RequestError(f"{k}: must be a number from {lo} to {hi}")
            out[name] = float(v)
    last = p.get("repeat_last_n")
    if out["repetition"] != 1 and last not in (None, -1):  # llama.cpp's window
        raise RequestError("repeat_last_n: the repetition penalty counts the whole conversation here; leave repeat_last_n out, or send -1")
    bias, got = {}, p.get("logit_bias")
    if got is not None:
        if not isinstance(got, dict) or len(got) > 1024:
            raise RequestError("logit_bias: must be an object of at most 1,024 token ids, each with a number from -100 to 100")
        for t, v in got.items():
            if not re.fullmatch(r"\d{1,9}", str(t)) or int(t) >= VOCAB_N:
                raise RequestError(f"logit_bias: '{str(t)[:40]}' is not a token id of this model (0 to {VOCAB_N - 1})")
            if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or not -100 <= v <= 100:
                raise RequestError(f"logit_bias: the value of token {t} must be a number from -100 to 100")
            if v:
                bias[int(t)] = float(v)
    out["bias"] = bias
    return out if bias or out["presence"] or out["frequency"] or out["repetition"] != 1 else None


# Settings that would change the answer and are not done here, with the values that ask for nothing: anything else is an error, not
# silence. Hints and labels (user, metadata, store, service_tier, prediction, verbosity, prompt_cache_key, ...) are accepted as they are.
NOT_DONE = {"typical_p": (0, 1), "typical": (0, 1), "tfs_z": (0, 1), "top_a": (0,), "mirostat": (0,), "mirostat_mode": (0,), "xtc_probability": (0,),
            "dry_multiplier": (0,), "min_tokens": (0,), "min_length": (0,), "best_of": (0, 1), "echo": (False,), "suffix": ("",), "stop_token_ids": ([],),
            "bad_words": ([],), "banned_tokens": ([],), "allowed_token_ids": ([],), "use_beam_search": (False,), "functions": ([],),
            "function_call": ("", "none", "auto"), "audio": ({},), "web_search_options": (), "guided_json": (), "guided_regex": ("",),
            "guided_choice": ([],), "guided_grammar": ("",)}
INSTEAD = {"functions": "send them as tools", "function_call": "use tool_choice", "guided_json": "use response_format with a json_schema",
           "suffix": "text between a prompt and a suffix cannot be written", "bad_words": "use logit_bias with -100", "banned_tokens": "use logit_bias with -100"}


def check_not_done(p):
    for k, neutral in NOT_DONE.items():
        v = p.get(k)
        if v is not None and not any(v == x and isinstance(v, bool) == isinstance(x, bool) for x in neutral):
            raise RequestError(f"{k}: not supported" + (f" ({INSTEAD[k]})" if k in INSTEAD else "; leave it out"), "unsupported_parameter")
    m = p.get("modalities")
    if m is not None and m != ["text"]:
        raise RequestError("modalities: only [\"text\"] is supported", "unsupported_parameter")


def library():
    """An engine whose library answers for all of them: a card's, or the library alone while no card has the model."""
    global LIBRARY
    w = WORKER
    if w is not None:
        return w.engine
    if LIBRARY is None:
        LIBRARY = Engine(ARGS.lib, None, 0, 0, False, False)
    return LIBRARY


def logprob_k(p, chat):
    """The request's top-k count for logprobs, or None (none asked for)."""
    try:
        k = logprobs.parse(p, chat)
    except ValueError as e:
        raise RequestError(str(e))
    if k is not None and not library().can_logprobs:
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
            CONSTRAIN["vocab"] = L.neo_vocab_new(blob, (ctypes.c_long * (n + 1))(*offs), n, bytes(TOKENS.special), VOCAB_N)
            if not CONSTRAIN["vocab"]:
                raise EngineError("constrained output: " + L.neo_open_error().decode("utf-8", "replace"))
        g = G.get(text)
        if g is None:
            err = ctypes.create_string_buffer(1024)
            g = L.neo_grammar_new(text.encode("utf-8"), err, 1024)
            if not g:
                raise RequestError("response_format: " + err.value.decode("utf-8", "replace"), "invalid_response_format")
            G[text] = g
            # constraints keep their own reference, so a grammar can go while one still runs. 4 million states: about 600 MB
            while len(G) > 64 or len(G) > 1 and sum(L.neo_grammar_states(x) for x in G.values()) > 4_000_000:
                L.neo_grammar_free(G.popitem(last=False)[1])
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
    e = library()
    L = e.L
    if not e.can_constrain:
        raise RequestError("response_format: the engine library belongs to an older version (run ./neo setup)")
    g = grammar_handle(L, text)
    eog = sorted(EOG)
    opening = [t for t, m in MARKS.items() if m == tool_calls.OPEN]
    closing = [t for t, m in MARKS.items() if m == tool_calls.CLOSE]
    specials = opening[:1] + closing[:1]  # @0 and @1 in the tool grammar
    tool_open = opening[0] if tools and opening and choice != "none" and not strict else -1
    err = ctypes.create_string_buffer(1024)
    c = L.neo_constraint_new(CONSTRAIN["vocab"], g, 1 if in_think else 0, THINK_END if THINK_END is not None else -1,
                              (ctypes.c_int * len(eog))(*eog), len(eog), tool_open, (ctypes.c_int * max(1, len(specials)))(*specials),
                              len(specials), err, 1024)
    if not c:
        raise RequestError("response_format: " + err.value.decode("utf-8", "replace"), "invalid_response_format")
    return c


def free_constraint(p):
    c = p.pop("_constraint", None)
    if c:
        library().L.neo_constraint_free(c)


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
    r = generate(ids, dict(p, _in_think=False, _marks=None, _progress=None, _lp=None, _adjust=None, max_tokens=48), text, client, worker)
    wrote = got[0].split(">")[0].strip()
    return (wrote if wrote in names else max(names, key=lambda n: len(os.path.commonprefix([n, wrote])))), r


def forced_call(ids, p, reply, client, names, worker=None):
    """tool_choice 'required' or a named tool: the model thinks as it likes, and its answer then starts with the opening of a
    call to one of the named tools, written by the server. The model fills in the rest."""
    n, parts = len(ids), []
    p = dict(p, _out_from=n)  # the penalties count the answer from its start, whatever part of it is written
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

    timeout = 60  # a new connection has this long to send a request's first line and headers
    WAIT = 300  # after that, a client that neither sends nor reads for this long is dropped

    def parse_request(self):
        if not super().parse_request():
            return False
        self.connection.settimeout(self.WAIT)
        # a body that is not read would be taken for the next request, so the connection ends with the answer
        if self.command != "POST" and (self.headers.get("Content-Length", "0").strip() != "0" or "Transfer-Encoding" in self.headers):
            self.close_connection = True
        return True

    # asked again and again without anything happening: /health while neo start waits, the web page's figures, log and
    # hardware state (several times a second while a page is open), and /metrics for a monitoring tool. Logged when they fail,
    # except /health, whose 503 only says the model is loading or not loaded.
    QUIET = ("/health", "/neo/part", "/neo/stats", "/neo/log", "/neo/hardware/state", "/neo/update", "/metrics")

    def log_request(self, code="-", size="-"):
        path = self.path.split("?", 1)[0]
        ok = isinstance(code, int) and code < 400 or str(code).isdigit() and int(code) < 400
        if not (self.command == "GET" and (path == "/health" or ok and path in self.QUIET)):  # /health: 503 while loading or empty
            super().log_request(code, size)

    CONTROL = {c: f"\\x{c:02x}" for c in (*range(0x20), *range(0x7F, 0xA0))}

    def log_message(self, fmt, *a):
        """One line, whatever a client sent: no line breaks and no control characters for the terminal, and never a long piece of a request."""
        s = fmt % a
        sys.stderr.write("%s %s\n" % (time.strftime("%H:%M:%S"), (s if len(s) <= 1000 else s[:1000] + " ...").translate(self.CONTROL)))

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
        if code in (503, 529):
            self.send_header("Retry-After", "5")
        if self._anth:
            self.send_header("request-id", obj.get("request_id") or anthropic_api.new_id("req_"))
        self.end_headers()
        self.wfile.write(b)

    def _origin(self):
        return serving.page_origin(self.headers, self.path, getattr(ARGS, "web_origin", None), bool(ARGS.api_key))

    def end_headers(self):
        o = self._origin() if getattr(self, "headers", None) else ""
        if o:
            self.send_header("Access-Control-Allow-Origin", o)
            self.send_header("Vary", "Origin")
        super().end_headers()

    def do_OPTIONS(self):
        """A browser asks whether a page of another site may send its request (the setting web_origins)."""
        ok = bool(self._origin())
        self.send_response(204 if ok else 501)  # 501: as for any method this server does not have
        if ok:
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
            asked = self.headers.get("Access-Control-Request-Headers") or ""
            if re.fullmatch(r"[A-Za-z0-9_, -]{1,2000}", asked):
                self.send_header("Access-Control-Allow-Headers", asked)
            if self.headers.get("Access-Control-Request-Private-Network") == "true":  # a public page asks for this computer
                self.send_header("Access-Control-Allow-Private-Network", "true")
            self.send_header("Access-Control-Max-Age", "600")
        self.send_header("Content-Length", "0")
        self.end_headers()

    _anth = False  # the request speaks Anthropic's API: its errors take Anthropic's shape

    def _fail(self, code, msg, kind="invalid_request_error", what=None, details=None):
        self.log_message("%d: %s", code, msg)
        if self._anth:  # 503 (loading, stopping) is Anthropic's 529 overloaded_error; no model loaded stays 503, an api_error
            code = 529 if code == 503 and what != "model_not_loaded" else 413 if what == "too_large" else code
            return self._json(code, anthropic_api.error(code, msg, details))
        return self._json(code, serving.error(msg, kind, what))

    def _which(self, path):
        self._anth = path.startswith("/v1/messages") or (path.startswith("/v1/models") and "anthropic-version" in self.headers)

    def _unread(self, most=32 << 20, seconds=10):
        """After an answer that does not need the request's body: reads what the client is still sending, and closes. Without it a
        client with a long conversation got a broken pipe while it sent, and never saw the answer."""
        self.close_connection = True
        end = time.time() + seconds
        try:
            left = min(int(self.headers.get("Content-Length") or 0), most)
            while left > 0 and time.time() < end:
                self.connection.settimeout(max(0.1, end - time.time()))
                d = self.rfile.read1(min(left, 1 << 16))
                if not d:
                    return
                left -= len(d)
        except (OSError, ValueError):
            pass

    def _allowed(self):
        if not ARGS.api_key:
            more = getattr(ARGS, "allowed_host", None)
            why = serving.page_refused(self.headers, self.command, self.path.split("?")[0].rstrip("/"),
                                       [*(more if isinstance(more, list) else []), getattr(ARGS, "host", "")])
            if not why:
                return True
            self._fail(403, why, what="another_site")
            self._unread()
            return False
        if serving.allowed(self.headers, ARGS.api_key):
            return True
        self.close_connection = True
        self._fail(401, "This server needs an API key: send the header 'Authorization: Bearer KEY' (or 'x-api-key: KEY').",
                   what="invalid_api_key")
        self._unread()
        return False

    def do_GET(self):
        path = self.path.split("?")[0].rstrip("/")
        self._which(path)
        if (path == "" or path.startswith("/web/")) and monitor.static(self, path):
            return None
        if path == "/health":
            if not ready():  # empty: started with no card (--no-load), or every card taken out; nothing loads until asked
                return self._json(503, dict({"status": "empty" if empty() else "loading", "loaded": False},
                                            **({"idle_unloaded": True} if IDLE_OFF and empty() else {}),
                                            **({"load_on_request": "paused" if PAUSED else ARGS.load_on_request}
                                               if empty() and POOL.wake is not None else {})))
            return self._json(200, {"status": "ok", "loaded": True, "busy": POOL.busy, "waiting": POOL.waiting(),
                                    "images": VISION is not None})
        if not self._allowed():
            return None
        if self._anth:  # Anthropic's model list (and one model), for a request with anthropic-version
            if path == "/v1/models":
                return self._json(200, anthropic_api.models(ARGS.alias, context_room(), VISION is not None))
            if path == "/v1/models/" + ARGS.alias:
                return self._json(200, anthropic_api.model(ARGS.alias, context_room(), VISION is not None))
            return self._fail(404, f"There is no model {path[len('/v1/models/'):]}; this server has {ARGS.alias}.")
        if path in ("/v1/models", "/models", "/v1/models/" + ARGS.alias):
            m = model_card()
            return self._json(200, {"object": "list", "data": [m]} if path.endswith("/models") else m)
        if path.startswith(("/v1/responses", "/responses")):
            return responses_api.serve(sys.modules[__name__], self, path)
        if path.startswith("/neo/") and MON is not None:
            return self._neo_get(path)
        if path == "/metrics" and MON is not None:  # Prometheus
            with FIGURES:
                b = metrics.render(MON).encode()
            self.send_response(200)
            self.send_header("Content-Type", metrics.CONTENT_TYPE)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
            return None
        if path == "/stats":  # cumulative decode steps, drafted, accepted, emitted tokens
            if not ready():
                if empty():
                    return self._fail(503, not_loaded(), "server_error", "model_not_loaded")
                return self._fail(503, "The model is still loading.", "server_error", "model_loading")
            # the first card's counters, as before, plus every card's own line (docs/UNITY-PLAN.md)
            with FIGURES:
                w = POOL.workers[0]
                e = w.engine
                s = e.stats()
                v = e.vram()
                d = {"model": ARGS.alias, "steps": s[0], "drafted": s[1], "accepted": s[2], "emitted": s[3],
                                        "n_ctx": e.n_ctx, "batch": e.n_batch, "index_bits": monitor.index_bits(),
                                        "vram_free": v[0], "vram_free_at_start": v[1], "kv_stream": e.kv(), "experts": e.experts(),
                                        "conversations": e.parked(), "storage": e.stored(),
                                        "cards": POOL.stats()}
            return self._json(200, d)
        return self._fail(404, f"There is nothing at {path or '/'}.", what="not_found")

    def do_DELETE(self):
        path = self.path.split("?")[0].rstrip("/")
        self._which(path)
        if not self._allowed():
            return None
        if path.startswith(("/v1/responses/", "/responses/")):
            return responses_api.serve(sys.modules[__name__], self, path)
        return self._fail(404, f"There is nothing to delete at {path or '/'}.", what="not_found")

    def _neo_get(self, path):
        q = dict(x.split("=", 1) for x in (self.path.split("?", 1)[1].split("&") if "?" in self.path else []) if "=" in x)
        try:
            if path == "/neo/stats":
                with FIGURES:
                    d = MON.stats(q)
                return self._json(200, d)
            if path == "/neo/part" and PART:  # front.py asks
                return self._json(200, {"cards": cards_state(), "speeds": MON.speeds() if MON is not None else None})
            if path == "/neo/settings":
                return self._json(200, MON.settings())
            if path == "/neo/update":
                return self._json(200, MON.update_state())
            if path == "/neo/log":
                return self._json(200, MON.log(min(max(int(q.get("n", 200)), 10), 2000)))
            if path == "/neo/restart-plan":
                with FIGURES:
                    d = MON.restart_plan()
                return self._json(200, d)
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
            code, obj = MON.card(p.get("action"), p.get("gpu"), p.get("second"))
            return self._json(code, obj)
        if path == "/neo/conversations":
            return self._json(200, {"conversations": conversations()})
        if path == "/neo/forget" and "ids" in p:  # just these, of /neo/conversations
            if not isinstance(p["ids"], list) or not all(isinstance(x, str) for x in p["ids"]):
                return self._fail(400, "ids: a list of ids from /neo/conversations")
            return self._json(200, forget_these(p["ids"]))
        if path == "/neo/forget":  # {"dry": true}: only what it would delete
            older = p.get("older", 0)  # seconds without use
            if isinstance(older, bool) or not isinstance(older, (int, float)) or not 0 <= older < 1e9:
                return self._fail(400, "older: seconds, 0 or more")
            return self._json(200, forget(float(older), bool(p.get("dry"))))
        if path == "/neo/live" and PART:  # settings that apply while it runs, from front.py
            return self._json(200, {"results": MON.set_live(p)})
        if path == "/neo/restart":
            code, obj = MON.restart(p.get("when", "after"), bool(p.get("keep", True)), p.get("attach_gb"))
            return self._json(code, obj)
        if path == "/neo/update":  # the page's "Update now" and "Go back"
            code, obj = MON.update(bool(p.get("back")))
            return self._json(code, obj)
        if path == "/neo/update-check":  # the Advanced tab's button: asks GitHub now, never by itself
            return self._json(200, MON.update_check())
        if path.startswith("/neo/hardware"):
            code, obj = MON.hardware("POST", path[len("/neo/hardware"):] or "/apply", p)
            return self._json(code, obj)
        return self._fail(404, f"There is nothing at {path}.", what="not_found")

    route = None  # front.py: passes a request on to the model's process
    streaming = False  # a stream has begun on this connection's current request

    def do_POST(self):
        self.streaming = False
        self._which(self.path.split("?")[0].rstrip("/"))
        if not self._allowed():
            return None
        try:
            n = self.headers["Content-Length"].strip()
            if not (n.isascii() and n.isdigit()) or "Transfer-Encoding" in self.headers:  # nothing two readers could understand differently
                raise ValueError
            n = int(n)
            if n > 1 << 28:
                self._fail(413, "The request is larger than 256 MB.", what="too_large")
                return self._unread()
        except (AttributeError, ValueError):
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
            if self.route is not None:
                return self.route(path, p, body)
            if path in ("/v1/messages", "/v1/messages/count_tokens"):
                return self.messages(p, path.endswith("count_tokens"))
            if path.startswith(("/v1/responses", "/responses")):  # OpenAI's Responses API
                return responses_api.serve(sys.modules[__name__], self, path, p)
            chat = path in ("/v1/chat/completions", "/chat/completions")
            if not chat and path not in ("/v1/completions", "/completions", "/completion"):
                return self._fail(404, f"There is nothing at {path or '/'}.", what="not_found")
            if not for_request():
                msg, code = not_ready()
                return self._fail(503, msg, "server_error", code)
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
        except serving.Stopping as e:
            if self.streaming:  # the stream has said it (serving.Client)
                return self.log_message("an answer was cut off: the server is stopping")
            return self._fail(503, str(e), "server_error", e.code)
        except (serving.Gone, BrokenPipeError, ConnectionResetError, TimeoutError):
            self.close_connection = True
            return self.log_message("the client closed the connection")
        except RecursionError:  # lists in lists in lists: a schema, a tool's arguments
            return self._fail(400, "The request is nested too deeply.", what="invalid_json")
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
            return self._fail(e.status, str(e), details=e.details)
        if not (can_count() if count else for_request()):
            msg, code = not_ready()
            return self._fail(503, msg, what=code)
        if POOL.closed and not count:
            return self._fail(503, "The server is stopping.")
        check_fields(p)
        ids, p["_in_think"], tools, choice = chat_prompt(p)
        if count:
            return self._json(200, {"input_tokens": len(ids)})
        key = conversation_key(ids, p.get("_sys_end") or 0, self.headers.get("X-Conversation-Id"))
        room = context_length() - CTX_RESERVE - 1
        if len(ids) > room:
            return self._fail(400, anthropic_api.too_long(len(ids), room))
        loop_settings(p)
        stream = p["stream"]
        if opt["only_read"] and stream:
            return self._fail(400, "max_tokens: 0 (only read the prompt) needs stream: false")
        mid, model = anthropic_api.new_id(), opt["model"] or ARGS.alias
        client = anthropic_api.Client(self, stream) if stream else serving.Client(self, False)
        ev = anthropic_api.Events(client, opt["show_thinking"], "thinking-token-count" in (self.headers.get("anthropic-beta") or "")) if stream else None
        one = p.get("parallel_tool_calls") is False
        forced = choice == "required" or isinstance(choice, dict)
        names = [t["function"]["name"] for t in tools if t["function"]["name"] not in p.get("_withheld", ())] if forced else []
        if isinstance(choice, dict):
            names = [choice["name"]]
            one = one or not choice.get("more")
        reply = tool_calls.Reply(tools, ev.emit if stream else None, one)
        reply.drop_cut = True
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
                        r["limit"] = p["max_tokens"]
                        r["n_think"] = (r["ids"].index(THINK_END) if THINK_END in r["ids"] else r["n_gen"]) if p["_in_think"] else 0
                        if forced and not reply.calls and finish != "length":
                            raise EngineError("tool_choice asked for a tool call, but the model did not write a valid one")
                    except (serving.Gone, serving.Stopping):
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
            return self._json(200, anthropic_api.message(mid, model, reply, r, finish, opt))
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
        check_length(ids, context_length())  # before any byte of a stream is sent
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
            if kind == "reasoning" and hide_reasoning(p):
                return
            if kind == "call":
                client.send(with_lp(chunk({"tool_calls": [dict(v[1], index=v[0])]}), "content"))
            elif v[0]:
                client.send(with_lp(chunk({"reasoning_content" if kind == "reasoning" else "content": v[0]} if chat else v[0]), kind))

        def progress(t0, engine):
            """return_progress, as llama-server has it: chunks with prompt_progress while the prompt is read."""
            state = {"last": -1, "cache": None, "t": 0.0}

            def get():
                v = engine.progress()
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
            except (serving.Gone, serving.Stopping):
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
            if hide_reasoning(p):
                choice["message"].pop("reasoning_content", None)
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


DISK = None  # the DiskStore the cards share, when several cards store conversations (neo_disk_new)
DISK_BATCH = None  # the prompt batch DISK was made for: part of its fingerprint


def storage_on(folder, gb, new=None):
    """From now on, conversations that do not fit in memory are stored in `folder`, up to `gb` GB, on every card (several
    cards share one store of them, so a stored conversation resumes on any card); what an earlier run with the same model and
    settings stored there is found again. Waits until every card is between requests. Conversations of fewer than 2,048
    tokens are never stored. new: the workers of a server's first card, which are not in the pool yet. Raises EngineError."""
    global DISK, DISK_BATCH
    if not new and (POOL is None or not POOL.workers or not POOL.loaded()):
        raise EngineError("the model is not loaded yet")
    es = [w.engine for w in new or POOL.workers]
    if not all(e.can_store for e in es):
        raise EngineError("this engine library cannot switch storage on while it runs (it is older than 0.6.0)")
    os.makedirs(folder, mode=0o700, exist_ok=True)
    with FORGET, contextlib.ExitStack() as hold:  # every card idle: a card must not read its list while it changes
        for w in () if new else POOL.workers:
            hold.enter_context(w.queue.turn(NOBODY))
        if POOL.store is None:
            if es[0].L.neo_storage_attach(es[0].h, folder.encode(), float(gb)) != 0:
                raise EngineError(es[0].L.neo_open_error().decode("utf-8", "replace"))
            for e in es[1:]:  # the card's other slots
                e.L.neo_slot_storage(es[0].h, e.h)
            return
        L = es[0].L
        fp = L.neo_fingerprint(ARGS.model.encode(), es[0].n_batch, (0 if ARGS.no_mtp else 1) | (2 if PAIRED else 0))
        d = L.neo_disk_new(POOL.store, folder.encode(), float(gb), fp)
        if not d:
            raise EngineError(L.neo_open_error().decode("utf-8", "replace"))
        for e in es:
            if L.neo_disk_attach(e.h, d) != 0:
                raise EngineError("a card does not park conversations (NEO_PARK_GB=0?), so it cannot store them")
        DISK, DISK_BATCH = d, es[0].n_batch


FORGET = threading.Lock()  # one at a time, and not while storage is switched on


def store_folder():
    """Where conversations are or would be stored, or None (setup/neolib/forget.py)."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "setup"))
    from neolib import conf, forget as files  # noqa: E402
    d = os.environ.get("NEO_PARK_DIR")
    c = None if d else conf.load(quiet=True)
    return (d or (files.folder(c) if c else None)), files


def forget(older=0.0, dry=False):
    """Deletes the conversations that nobody uses now and that were last used `older` seconds ago or earlier (0: all of them, and the responses
    kept for previous_response_id): in memory, on the cards and on the drive. One that a request runs with, waits for or is being set
    aside with stays. dry: only counts. {"memory": n, "memory_bytes", "stored", "stored_bytes", "kept": requests running}."""
    ram, disk = (ctypes.c_long * 2)(), (ctypes.c_long * 2)()
    with FORGET:
        with FIGURES:  # no card is closed meanwhile
            ws = [w for w in (POOL.workers if POOL else []) if w.engine is not None]
            es = [w.engine for w in ws]
            can = [e for e in es if getattr(e, "can_forget", False)]
            for e in can:
                e.L.neo_forget(e.h, float(older), 1 if dry else 0, ram)
            busy = sum(w.busy for w in ws)
            if can and DISK is None:  # a server with one card's own store
                can[0].L.neo_forget_stored(None, can[0].h, float(older), 1 if dry else 0, disk)
        if DISK is not None:
            library().L.neo_forget_stored(DISK, None, float(older), 1 if dry else 0, disk)
        elif not can:  # no store is open: the files alone
            d, files = store_folder()
            if d:
                disk[0], disk[1] = files.stored(d, older, dry)
        kept = 0
        if older <= 0:
            kept = len(responses_api.STORE.by_id) if dry else responses_api.STORE.clear()
            if not dry:
                tool_calls.HISTORY.clear()  # the text of recent tool calls
                if ENCODE is not None:
                    ENCODE.forget()  # and pieces of answers
    r = {"memory": ram[0], "memory_bytes": ram[1], "stored": disk[0], "stored_bytes": disk[1], "responses": kept, "running": busy}
    if not dry and (r["memory"] or r["stored"]):
        print(f"neo: deleted {r['memory']} conversations in memory ({r['memory_bytes'] / 1e9:.1f} GB) and {r['stored']} on the drive "
              f"({r['stored_bytes'] / 1e9:.1f} GB)" + (f", unused for {older / 86400:.3g} days" if older >= 86400 else f", unused for {older / 60:.3g} minutes" if older > 0 else ""), file=sys.stderr, flush=True)
    return r


NAMES = {}  # id or file of a conversation -> its key: found once


def conversations():
    """The conversations that no request uses now, wherever they are, for the page's list: {"name", "where" (card, memory, drive), "gpu", "tokens",
    "bytes" (of system memory), "drive_bytes", "age" (seconds since its last use), "ids": what forget_these() takes}. No text of them."""
    rows, held = [], []
    with FORGET, FIGURES:
        es = [(w.gpu, w.engine) for w in (POOL.workers if POOL else []) if w.engine is not None and getattr(w.engine, "can_list", False)]
        if not es and DISK is None:
            return rows
        L = library().L if not es else es[0][1].L

        def lines(h, stored):
            n = 1 << 16
            while True:
                buf = ctypes.create_string_buffer(n)
                got = L.neo_conv_list(DISK, h, stored, buf, n)
                if got < n:
                    return [x.split() for x in buf.value.decode().splitlines()] if got > 0 else []
                n = got + 4096

        def name(h, stored, i):
            if i not in NAMES:
                buf = (ctypes.c_int * 65536)()
                n = min(L.neo_conv_start(DISK, h, stored, i.encode(), buf, 65536), 65536)
                if n <= 0:
                    return None
                if len(NAMES) > 5000:
                    NAMES.clear()
                NAMES[i] = key_of(buf[:n])
            return NAMES[i]
        for gpu, e in es:
            for where, i, tokens, size, age, file in lines(e.h, 0):
                rows.append({"key": name(e.h, 0, i), "where": ["card" if where == "c" else "memory"], "gpu": monitor.phys(gpu), "tokens": int(tokens), "bytes": int(size),
                             "drive_bytes": 0, "age": float(age), "ids": ["c:" + i], "file": None if file == "-" else file})
        h = es[0][1].h if es else None
        for file, tokens, size, age, busy in lines(h, 1):
            r = next((r for r in rows if r["file"] == file), None)
            if r is not None:
                r["where"].append("drive")
                r["drive_bytes"] = int(size)
                r["ids"].append("f:" + file)
            elif busy == "0":  # else a request's: it is being read back, or its answer is being written
                rows.append({"key": name(h, 1, file) if tokens != "0" else None, "where": ["drive"], "gpu": None, "tokens": int(tokens) or None, "bytes": 0,
                             "drive_bytes": int(size), "age": max(0.0, float(age)), "ids": ["f:" + file], "file": file})
    for r in rows:
        k = r.pop("key")
        r.pop("file")
        r["name"] = monitor.short(k) if k else None
    return sorted(rows, key=lambda r: r["age"])


def forget_these(ids):
    """Deletes the conversations with these ids of conversations(), except those that a request has taken up since: they have other ids, or are held."""
    mine = " ".join(x[2:] for x in ids if re.fullmatch(r"c:[0-9a-f]{16}", x)).encode()
    files = " ".join(x[2:] for x in ids if re.fullmatch(r"f:neo-[0-9a-f]{16}", x)).encode()
    ram, disk = (ctypes.c_long * 2)(), (ctypes.c_long * 2)()
    with FORGET, FIGURES:
        es = [w.engine for w in (POOL.workers if POOL else []) if w.engine is not None and getattr(w.engine, "can_list", False)]
        for e in es if mine else ():  # memory first: what it holds of a file keeps the file
            e.L.neo_conv_forget(None, e.h, 0, mine, ram)
        if files and (es or DISK is not None):
            (es[0].L if es else library().L).neo_conv_forget(DISK, es[0].h if es else None, 1, files, disk)
    if ram[0] or disk[0]:
        print(f"neo: deleted {ram[0]} chosen conversations in memory ({ram[1] / 1e9:.1f} GB) and {disk[0]} on the drive ({disk[1] / 1e9:.1f} GB)", file=sys.stderr, flush=True)
    return {"memory": ram[0], "memory_bytes": ram[1], "stored": disk[0], "stored_bytes": disk[1]}


def set_forget_days(days):
    """The conversations_days setting, from now on."""
    ARGS.forget_days = float(days)
    FORGET_SOON.set()


FORGET_SOON = threading.Event()


def forget_watch():
    """conversations_days: looks a minute after the start and then every hour, or more often for a time of less than ten hours."""
    FORGET_SOON.wait(60)
    while True:
        FORGET_SOON.clear()
        days = getattr(ARGS, "forget_days", 0)
        if days > 0:
            try:
                forget(days * 86400)
            except Exception as e:  # noqa: BLE001 - the server goes on
                print(f"neo: conversations_days: {e}", file=sys.stderr, flush=True)
        FORGET_SOON.wait(min(3600, max(30, days * 8640)) if days > 0 else 3600)


def end_answers(limit=20.0):
    """Cut off the requests that are running (the pool is closed already): each ends after its current step or prompt chunk, and
    its client is told. Returns the cards, if any, that are still at work after `limit` seconds: nothing may touch them."""
    STOPPING.set()
    for w in POOL.workers:
        if w.engine is not None:
            w.engine.cancel(True)  # a prompt being read ends after its chunk
    end = time.time() + limit
    while True:
        late = {w.gpu for w in POOL.workers if w.busy or w.queue.busy}
        if not late or time.time() >= end:
            return late
        time.sleep(0.02)


def stop_and_store(grace=8.0):
    """End the server: new requests are refused, the answers being written get `grace` seconds and are then cut off, every
    card's conversations (the running one and the parked ones, 2,048 tokens or more) go to storage, if it is on, and the
    process ends. With storage_on() first, what is in RAM and on the cards survives the restart. Nothing is freed: the page
    may still ask for figures, and the process is gone in a moment."""
    try:
        POOL.drain(grace)
        late = end_answers()
        if late:
            print(f"neo: card {', '.join(map(str, sorted(late)))} did not finish its step; its conversations are not stored",
                  file=sys.stderr, flush=True)
        for w in reversed(POOL.workers) if KEEP_CONVERSATIONS else ():  # the web page's restart may drop them instead
            if w.engine is not None and w.gpu not in late and w.engine.stored():  # storage is on
                w.engine.store_all()
        serving.flushed(2.0)  # the last words of the streams that were cut off
    finally:
        os._exit(0)


CARDS = {}  # nvidia-smi number -> {"state": loading | ready | removing | failed, "since", "error"}; see cards_state()
LOAD_S = []  # how long the cards took to load, for the progress of the next one
CARDS_MU = threading.Lock()
FIGURES = threading.Lock()  # held while /stats, /metrics or the page reads figures from the engines: a card taken out is closed after that


PAIRS = {}  # two cards that work as one: the first one's number -> the second one's (gpus = 0+1); the pool and CARDS go by the first
PAIRED = False  # whether this server's cards work in pairs: all of them or none, since they share one conversation store


def card_name(gpu):
    """The card as the settings write it: 0, or 0+1 for two that work as one."""
    return f"{gpu}+{PAIRS[gpu]}" if gpu in PAIRS else str(gpu)


def cards_state():
    """Every card the server has or is loading or taking out, by nvidia-smi number: its state (loading, ready, removing,
    failed), seconds in it, the loading progress from 0 to 1 (an estimate from how long the earlier cards took), and for a
    card in the pool what it is doing."""
    out = []
    live = {}
    for w in POOL.workers if POOL else []:
        live.setdefault(w.gpu, []).append(w)
    with CARDS_MU:
        items = sorted(CARDS.items())
    for g, c in items:
        e = dict(c, gpu=g, second=PAIRS.get(g), seconds=round(time.time() - c["since"], 1))
        if c["state"] == "loading":
            est = (sum(LOAD_S) / len(LOAD_S)) if LOAD_S else 60.0
            e["progress"] = round(min(0.99, e["seconds"] / max(est, 1.0)), 2)
        elif c["state"] == "ready":
            e["progress"] = 1.0
        w = live.get(g)
        if w is not None:
            e.update(busy=sum(x.busy for x in w), served=sum(x.served for x in w), conversation=any(x.key is not None for x in w))
        e.pop("since", None)
        out.append(e)
    return out


def _remember_cards():
    """neo.conf's gpus follows the cards the server has, so that a restart keeps them (only in an installation set up by
    ./neo; quietly nothing otherwise)."""
    if PART:  # front.py does it, for every model
        return
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "setup"))
        from neolib import conf  # noqa: E402
        c = conf.load(quiet=True)
        left = {w.gpu for w in POOL.workers if not w.leaving}
        if c is None or not left:  # no card stays (a server left with none): the setting stays for ./neo load
            return
        c["loaded"] = f"{conf.main(c)}:" + ",".join(card_name(g) for g in sorted(left))
        conf.save(c)
    except Exception as e:  # noqa: BLE001 - the server goes on; the setting is only for the next start
        print(f"neo: neo.conf not updated with the cards: {e}", file=sys.stderr, flush=True)


# how a card shares its time between writing and reading prompts when its slots want both: ms of writing for each ms of reading
BALANCE = {"writing": 1.5, "balanced": 0.6, "reading": 0.2}
# when several slots have a prompt to read, whose part is next (gate.h); it changes who waits, never an answer
PROMPT_ORDER = {"turns": 0, "shortest": 1, "order": 2}


def slot_workers(gpu, e):
    """The pool's workers for a card: one for each of its conversation slots."""
    if ARGS.slots <= 1:
        return [pool.Worker(None, gpu, e)]
    e.L.neo_slot_share(e.h, BALANCE[ARGS.balance])
    e.L.neo_slot_order(e.h, PROMPT_ORDER[ARGS.prompt_order])
    return [pool.Worker(None, gpu, e if i == 0 else e.at_slot(i), slot=i) for i in range(ARGS.slots)]


def set_balance(name):
    """The balance setting, from now on."""
    ARGS.balance = name
    for w in POOL.workers if POOL else []:
        if ARGS.slots > 1 and w.engine is not None and w.slot == 0:
            w.engine.L.neo_slot_share(w.engine.h, BALANCE[name])


def set_prompt_order(name):
    """The prompt order setting, from now on."""
    ARGS.prompt_order = name
    for w in POOL.workers if POOL else []:
        if ARGS.slots > 1 and w.engine is not None and w.slot == 0:
            w.engine.L.neo_slot_order(w.engine.h, PROMPT_ORDER[name])


def small_cards():
    """The 12 GB P100s of this computer, by number."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "setup"))
    from neolib import system as S  # noqa: E402
    return S.small_cards()


def card_batch(cards, first):
    """The prompt step for a card: every card has the same, and a 12 GB card may choose a smaller one than a 16 GB card would. So where both
    are used, the next card is given the first one's. first: an engine that runs, or None."""
    return ARGS.batch or (first.n_batch if first is not None and small_cards() & set(cards) else 0)


def pair_cards(on):
    """From now on cards work in pairs, or no more: possible while no card has the model, since the conversation store's pages are made for one
    or the other. Conversations in memory are gone with the old store (the last card stored them, if storage is on)."""
    global PAIRED, DISK, DISK_BATCH
    was, PAIRED = PAIRED, on
    try:
        store = make_store([], ARGS)
    except EngineError:
        PAIRED = was
        raise
    L = library().L
    old, disk = POOL.store, DISK
    DISK = DISK_BATCH = None  # add_card switches storage on again
    POOL.store = store
    if disk is not None and hasattr(L, "neo_disk_free"):
        L.neo_disk_free.argtypes = [ctypes.c_void_p]
        L.neo_disk_free(disk)
    if hasattr(L, "neo_store_free"):
        L.neo_store_free.argtypes = [ctypes.c_void_p]
        L.neo_store_free(old)


def add_card(gpu, wait=False, remember=True, second=None):
    """Load the model on card `gpu` (nvidia-smi's number) while the other cards go on serving, and add it to the pool when
    it is ready: it shares their conversation store and storage. Returns at once (wait=False) or when done; the progress is
    in cards_state(). Raises EngineError if the card is already there or the server cannot add cards. remember: neo.conf's
    gpus follows (not for a load a request started). second: the other card, when two work as one."""
    global PAUSED
    gpu, second = int(gpu), None if second is None else int(second)
    if POOL is not None and POOL.store is not None and (second is not None) != PAIRED:
        with CARDS_MU:
            free = not POOL.workers and not any(c["state"] in ("loading", "ready", "removing") for c in CARDS.values())
        if free:
            pair_cards(second is not None)
    if POOL is not None and (second is not None) != PAIRED:
        raise EngineError(f"this server's cards {'work in pairs, as 0+1' if PAIRED else 'work one by one'}; to change that, unload the "
                          "model first")
    if second == gpu:
        raise EngineError(f"two cards as one need two cards, not card {gpu} twice")
    if remember:  # by hand: from here on requests may load it again (load_on_request)
        PAUSED = False
    if POOL is None or POOL.store is None:
        raise EngineError("cards can be added only to the several-card server (server/multi_gpu_server.py)")
    with CARDS_MU:
        used = {x: c["state"] for g, c in CARDS.items() if c["state"] in ("loading", "ready", "removing") for x in (g, PAIRS.get(g))}
        for x in (gpu, second):
            if x is not None and x in used:
                raise EngineError(f"card {x} is already {used[x]}")
        PAIRS.pop(gpu, None)
        if second is not None:
            PAIRS[gpu] = second
        CARDS[gpu] = {"state": "loading", "since": time.time()}

    def run():
        global WORKER, VOCAB_N, IDLE_OFF
        t0 = time.time()
        try:
            e = Engine(ARGS.lib, ARGS.model, ARGS.ctx, card_batch([gpu, *(w.gpu for w in POOL.workers)], POOL.workers[0].engine if POOL.workers else None),
                       not ARGS.no_mtp, not ARGS.no_lookup, device=gpu, store=POOL.store, slots=ARGS.slots, second=second)
            # the others' batch; with no card in the pool (a server started with none), the one the shared storage was made for
            want = POOL.workers[0].engine.n_batch if POOL.workers else DISK_BATCH if DISK is not None else e.n_batch
            if e.n_batch != want:  # one fingerprint and one store layout for every card
                e.close()
                raise EngineError(f"card {gpu} chose a prompt batch of {e.n_batch}, the others {want} "
                                  "(less free VRAM?); set --batch to the same for all")
            if DISK is not None and e.L.neo_disk_attach(e.h, DISK) != 0:
                e.close()
                raise EngineError(f"card {gpu} does not park conversations, so it cannot share their storage")
            LOAD_S.append(time.time() - t0)
            ws = slot_workers(gpu, e)
            if WORKER is None or WORKER not in POOL.workers:  # the first card of a server started with none (every card has the same)
                VOCAB_N = e.L.neo_n_vocab(e.h)
                WORKER = ws[0]
            IDLE_OFF = None
            pd, pg = os.environ.get("NEO_PARK_DIR"), float(os.environ.get("NEO_PARK_DISK_GB") or 0)
            if EMPTY_OK and not POOL.workers and DISK is None and pd and pg > 0:  # what main does at start, before a request that waits can have the card: its conversation may be stored
                try:
                    storage_on(pd, pg, ws)
                except EngineError as ex:
                    print(f"neo: storage in {pd}: {ex}; conversations stay in memory", file=sys.stderr, flush=True)
            POOL.add(*ws)
            with CARDS_MU:
                CARDS[gpu] = {"state": "ready", "since": time.time()}
            print(f"neo: card {card_name(gpu)} added in {time.time() - t0:.0f} s", file=sys.stderr, flush=True)
            if remember:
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


def remove_card(gpu, wait=False, timeout=None, by_hand=False):
    """Take the model off card `gpu`: no new requests go to it, its running answer finishes, its conversations move to
    another card (or, if that fails, to storage when it is on), then its VRAM is freed. Never the last card, except in a
    server that may be left with none (may_empty), which then has none until one is loaded again. Returns at once (wait=False) or
    when done; see cards_state(). Raises EngineError for the last card or a card that is not there."""
    global WORKER, PAUSED
    gpu = int(gpu)
    w = next((x for x in POOL.workers if x.gpu == gpu), None) if POOL else None
    if w is None:
        raise EngineError(f"card {gpu} is not serving")
    if not may_empty() and not [x for x in POOL.workers if x.gpu != gpu and not x.leaving]:
        raise EngineError("the last card cannot be taken out (only a server started with load_at_start = off, or with idle_unload on, "
                          "can be left with none)")
    mine = [x for x in POOL.workers if x.gpu == gpu]
    if by_hand and not [x for x in POOL.workers if x.gpu != gpu and not x.leaving]:
        PAUSED = getattr(ARGS, "after_unload", "wait") == "wait"  # the user wants the cards free: the next request must not undo that, unless set so
    with CARDS_MU:
        CARDS[gpu] = {"state": "removing", "since": time.time()}

    def run():
        global WORKER, EMPTY_OK
        try:
            moved, tokens = POOL.remove(w, timeout, last=may_empty())
            if not POOL.workers:
                EMPTY_OK = True  # from here on it is a server with none, also if idle_unload is turned off meanwhile
            WORKER = POOL.workers[0] if POOL.workers else None
            with FIGURES:  # nobody finds the card in the pool any more, and who had found it is done
                pass
            for x in reversed(mine):  # its slots; the card is freed with the last
                x.engine.close()
            with CARDS_MU:
                CARDS.pop(gpu, None)
            print(f"neo: card {gpu} taken out; " + (f"{moved} conversations ({tokens} tokens) moved to another card" if POOL.workers else
                  "no card has the model now (./neo load or the web page loads it again)"), file=sys.stderr, flush=True)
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


def may_empty():
    """Whether the last card may be taken out: started with none (load_at_start = off), or the model goes off when idle anyway."""
    return EMPTY_OK or idle_limit() > 0


def idle_limit():
    """Minutes without requests after which the model is taken off every card; 0: never. Only the server that can load a card again
    (server/multi_gpu_server.py, which ./neo starts) does it."""
    return getattr(ARGS, "idle_unload", 0) if POOL is not None and POOL.store is not None else 0


def set_idle_unload(minutes):
    """The idle_unload setting, from now on: the time without requests starts now."""
    ARGS.idle_unload = float(minutes)
    if POOL is not None:
        POOL.touch()


def for_request():
    """Whether a request that has come in can be taken: a card has the model, or it is being loaded for requests (load_on_request); the
    request then waits in the pool's line, and its stream says so from time to time. It counts for idle_unload: from here the request
    has the whole limit to get to a card."""
    if PART:  # with --no-load it was started for this very request: its first second is no reason to turn it away
        STARTED.wait(120)
    if POOL is None:
        return False
    POOL.touch()
    return ready() or not unwakeable() and POOL.rouse()


def unwakeable():
    """Why a request cannot have the model loaded now, "" if it can be tried: known at once, so the request gets it as a plain error."""
    if POOL.wake is None or POOL.waking:
        return ""
    if PAUSED:
        return not_loaded()
    if time.time() - WAKE_FAILED[0] < WAKE_REST:
        return WAKE_FAILED[1]
    with CARDS_MU:
        moving = bool(CARDS)  # being taken off or loaded: wake() waits for that
    if ARGS.load_on_request == "first" and not moving and free_cards() is None:
        return NONE_FREE_PAIR if PAIRED else NONE_FREE
    return ""


def can_count():
    """Whether tokens can be counted: that needs no card, and loads none."""
    return ready() or POOL is not None and POOL.wake is not None


# a load for requests that failed is not tried again at once for the next one: whoever asks every second must not keep a card busy with it
NONE_FREE = "No model is loaded, and no P100 is free to load it for this request (load_on_request = first): other programs use the cards"
NONE_FREE_PAIR = NONE_FREE.replace("no P100 is free", "no two P100s are free")
WAKE_REST = 30.0
WAKE_FAILED = [0.0, ""]


AFTER_HOW = "To let requests load it again: ./neo config after_unload load, or \"After unloading by hand\" on the web page."


def set_after_unload(how):
    """The after_unload setting, from now on: wait (requests load nothing after an unload by hand) or load (they do, as after idle_unload)."""
    global PAUSED
    ARGS.after_unload = str(how)
    if ARGS.after_unload == "load":
        PAUSED = False


def set_load_on_request(where):
    """The load_on_request setting, from now on: off, first (the first free P100) or cards by number. It also ends a pause."""
    global PAUSED
    ARGS.load_on_request = str(where)
    PAUSED = False
    WAKE_FAILED[:] = [0.0, ""]
    if POOL is not None:
        POOL.wake = None if ARGS.load_on_request == "off" or POOL.store is None else wake


def free_p100(but=()):
    """The first P100 on which nothing else runs, or None. but: cards to leave out."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "setup"))
    from neolib import system as S  # noqa: E402
    for x in sorted(S.smi()[0], key=lambda x: x["index"]):
        if not x["p100"] or x["index"] in but:
            continue
        for _ in range(20):  # the driver takes the memory back a moment after this server's own model is closed
            used = S.users(x)
            if x["free"] >= S.vram_min(x) or [1 for pid, _, _ in used if pid != os.getpid()] or not [1 for pid, _, m in used if m > 1000]:
                break
            time.sleep(0.5)
            x = next((y for y in S.smi()[0] if y["index"] == x["index"]), x)
        if x["free"] >= S.vram_min(x) and not [1 for pid, _, _ in used if pid != os.getpid()]:
            return x["index"]
    return None


def free_cards():
    """What a request may load the model on (load_on_request = first): [(card, the second one or None)], or None."""
    g = free_p100()
    if g is None or not PAIRED:
        return None if g is None else [(g, None)]
    h = free_p100((g,))
    return None if h is None else [(g, h)]


def wake_on(where):
    """Loads the model where load_on_request says: (why it cannot be tried or "", what failed)."""
    if where == "first":
        cards = free_cards()
        if cards is None:  # not remembered as a failure: looking costs nothing
            return (NONE_FREE_PAIR if PAIRED else NONE_FREE), []
    else:
        cards = [(int(a), int(b) if b else None) for a, _, b in (x.partition("+") for x in where.split(","))]
    print(f"neo: a request came: loading the model on card{'s' if len(cards) > 1 else ''} "
          f"{', '.join(str(a) if b is None else f'{a}+{b}' for a, b in cards)} (load_on_request)",
          file=sys.stderr, flush=True)
    bad = []
    for g, second in cards:
        try:
            add_card(g, wait=True, remember=False, **({} if second is None else {"second": second}))  # the first that is ready serves already
        except EngineError as e:
            bad.append(f"card {g}: {e}")
    return "", bad


def wake():
    """Loads the model because a request came (Pool.rouse; one at a time). None: a card has it now; else why not."""
    if PAUSED:
        return not_loaded()
    if time.time() - WAKE_FAILED[0] < WAKE_REST:
        return WAKE_FAILED[1]
    while True:  # the cards that are just being taken off first (idle_unload), or loaded by hand
        with CARDS_MU:
            states = {c["state"] for c in CARDS.values()}
        if "loading" not in states and "removing" not in states and not POOL.asleep or POOL.closed:
            break
        if "loading" not in states and "removing" not in states and not POOL.workers:
            break
        time.sleep(0.05)
    if POOL.closed:
        return "The server is stopping."
    if POOL.workers and not POOL.asleep:
        return None
    why, bad = wake_on(ARGS.load_on_request)
    if why:
        return why
    if POOL.workers:
        return None
    WAKE_FAILED[:] = [time.time(), "The model could not be loaded for this request (load_on_request); " + "; ".join(bad)]
    return WAKE_FAILED[1]


def idle_check():
    """Takes the model off every card if there was no request for idle_unload minutes. Nothing is loaded again by itself."""
    global EMPTY_OK, IDLE_OFF
    limit = idle_limit()
    if limit <= 0:
        return False
    with CARDS_MU:
        if any(c["state"] in ("loading", "removing") for c in CARDS.values()):
            return False
    gone = POOL.retire_if_idle(limit * 60)
    if not gone:
        return False
    EMPTY_OK = True
    IDLE_OFF = {"at": time.time(), "minutes": limit}
    print(f"neo: no request for {limit:g} minutes (idle_unload): the model is taken off card{'s' if len(gone) > 1 else ''} "
          f"{', '.join(map(str, gone))}", file=sys.stderr, flush=True)
    for g in gone:
        try:
            remove_card(g, wait=True)  # each card stores its own conversations if storing on the drive is on
        except EngineError as e:
            print(f"neo: card {g}: {e}", file=sys.stderr, flush=True)
    if POOL.workers:  # one could not be taken out: it serves again
        IDLE_OFF = None
        with POOL.cv:
            POOL.asleep = False
            for w in POOL.workers:
                w.leaving = False
            POOL.touch()
            POOL.cv.notify_all()
    return True


def idle_watch():
    while True:
        limit = idle_limit()
        time.sleep(min(5.0, max(0.5, limit * 6)) if limit > 0 else 5.0)
        try:
            idle_check()
        except Exception as e:  # noqa: BLE001 - the server goes on
            print(f"neo: idle_unload: {e}", file=sys.stderr, flush=True)


def stopper(grace):
    """SIGTERM: new requests are refused, the current answer gets `grace` seconds, then the process ends."""
    stopping = []  # not POOL.closed: a restart from the web page closes the pool first, and its conversations are stored here

    def run():
        stop_and_store(grace)

    def handle(sig, frame):
        if POOL is None or stopping:  # nothing to store yet, or a second signal: end now
            os._exit(0)
        stopping.append(sig)
        threading.Thread(target=run, daemon=True).start()
    signal.signal(signal.SIGTERM, handle)
    signal.signal(signal.SIGINT, handle)
    if PART:
        def end(sig):
            global KEEP_CONVERSATIONS
            if sig is None:
                KEEP_CONVERSATIONS = False
            elif not stopping:
                handle(sig, None)
        process.follow_parent(end)


class Server(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        """A connection that ended on its own is a line in the log, not a traceback."""
        e = sys.exc_info()[1]
        if isinstance(e, (ConnectionError, TimeoutError)):
            return sys.stderr.write(f"{time.strftime('%H:%M:%S')} a client closed its connection ({type(e).__name__})\n")
        return super().handle_error(request, client_address)

    daemon_threads = True
    request_queue_size = 64
    MOST, MOST_EACH = 512, 128  # connections at once: in all, and from one other computer (each has a thread here)

    def process_request(self, request, client_address):
        who = client_address[0]
        with self.mu:
            here = serving.is_local(who.replace("::ffff:", ""))  # a proxy on this computer brings everybody's
            full = sum(self.open.values()) >= self.MOST or not here and self.open[who] >= self.MOST_EACH
            if not full:
                self.open[who] += 1
        if full:
            with contextlib.suppress(OSError):
                request.settimeout(1)
                request.sendall(b"HTTP/1.1 503 Service Unavailable\r\nRetry-After: 5\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            return self.shutdown_request(request)
        try:
            super().process_request(request, client_address)
        except BaseException:  # no thread
            self.gone(who)
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.gone(client_address[0])

    def gone(self, who):
        with self.mu:
            self.open[who] -= 1
            if self.open[who] <= 0:
                del self.open[who]
    address_family = socket.AF_INET

    def __init__(self, addr, handler, fd=None):
        """fd: a socket that listens already (the second model's process gets it from the server that starts it)."""
        if ":" in addr[0]:
            self.address_family = socket.AF_INET6
        self.mu, self.open = threading.Lock(), collections.Counter()  # connections by address
        super().__init__(addr, handler, bind_and_activate=fd is None)
        if fd is not None:
            self.socket.close()
            self.socket = socket.socket(fileno=fd)
            self.server_address = self.socket.getsockname()
            self.server_name, self.server_port = self.server_address[:2]


def ready():
    """Whether every card has its model (before that, requests get 503)."""
    return POOL is not None and bool(POOL.workers) and not POOL.asleep and POOL.loaded()


NOT_LOADED = "No model is loaded: load it on the web page or with ./neo load"


def not_loaded():
    """NOT_LOADED, and why, when it was taken off for being idle."""
    off = IDLE_OFF
    if PAUSED:
        return NOT_LOADED + (". It was unloaded by hand, so requests do not load it until it is loaded by hand again (after_unload = wait). "
                             + AFTER_HOW)
    return NOT_LOADED + (f". It was taken off the cards after {off['minutes']:g} minutes without requests (idle_unload)" if off else "")


def empty():
    """Started with no card (--no-load), or all of them taken out (or on their way out for being idle), and none is loading: requests get 503
    until one is loaded by hand."""
    with CARDS_MU:
        loading = any(c["state"] == "loading" for c in CARDS.values())
    return EMPTY_OK and POOL is not None and (POOL.asleep or not POOL.workers) and not loading and not POOL.waking


def not_ready():
    """(message, code) for a request that comes while no card serves."""
    why = unwakeable() if POOL is not None and not ready() else ""
    if why:
        return why, "model_not_loaded"
    if empty():
        return not_loaded(), "model_not_loaded"
    return "The model is still loading; try again in a moment.", "model_loading"


def context_length():
    """The context's length in tokens; from the setting while no card has the model (the engine takes it as it is)."""
    ws = POOL.workers[:1] if POOL is not None else []
    return ws[0].engine.n_ctx if ws and ws[0].engine is not None else ARGS.ctx


def context_room():
    """The longest prompt that is taken, in tokens; from the setting while no card has the model."""
    n = POOL.workers[0].engine.n_ctx if ready() else getattr(ARGS, "ctx", None)
    return n - CTX_RESERVE - 1 if n else None


def hide_reasoning(p):
    """OpenRouter's switches that leave the reasoning out of the answer (the model still reasons): include_reasoning: false,
    reasoning: {"exclude": true}."""
    rz = p.get("reasoning") if isinstance(p.get("reasoning"), dict) else {}
    return p.get("include_reasoning") is False or rz.get("exclude") is True


# what /v1/models says the model can do: OpenRouter's fields, which OpenRouter-style clients read for reasoning, pictures
# and tools. Only what the server really honours is listed.
SUPPORTED = ["max_tokens", "temperature", "top_p", "top_k", "min_p", "seed", "stop", "tools", "tool_choice", "parallel_tool_calls",
             "response_format", "structured_outputs", "logprobs", "top_logprobs", "presence_penalty", "frequency_penalty", "repetition_penalty", "logit_bias", "reasoning", "include_reasoning", "reasoning_effort"]
EFFORT_LEVELS = ["none", "low", "high", "xhigh"]  # off, low, high, xhigh; minimal is taken as low, medium as high, max as xhigh


def model_card(name=None, n=None, vision=None, title=None, quant=None):
    """One model of /v1/models: its name, context, what it takes and can do, and how it reasons. Without arguments, the one of this process."""
    if name is None:
        name, n, vision = ARGS.alias, POOL.workers[0].engine.n_ctx if ready() else getattr(ARGS, "ctx", None), VISION is not None
    default = {"off": "none"}.get(ARGS.reasoning_effort, ARGS.reasoning_effort)
    return {"id": name, "object": "model", "created": 0, "owned_by": "project-neo", "name": title or name, **({"quantization": quant} if quant else {}),
            # the two names under which clients look for the context's length (Qwen Code and others), and OpenRouter's
            "context_length": n, "max_model_len": n,
            "architecture": {"modality": "text+image->text" if vision else "text->text",
                             "input_modalities": ["text", "image"] if vision else ["text"], "output_modalities": ["text"],
                             "tokenizer": "Qwen", "instruct_type": None},
            "top_provider": {"context_length": n, "max_completion_tokens": n, "is_moderated": False},
            "pricing": {"prompt": "0", "completion": "0", "request": "0", "image": "0"},
            "supported_parameters": SUPPORTED,
            "reasoning": {"supported": True, "efforts": EFFORT_LEVELS, "default_effort": default, "can_disable": True},
            "capabilities": {"vision": vision, "tool_calling": True, "reasoning": True, "structured_outputs": True}}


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
    if not hasattr(L, "neo_store_sizes"):
        raise EngineError("this engine library cannot share a conversation store between cards (it is older than 0.5.0); "
                          "run ./neo setup, or build it again with engine/build.sh")
    L.neo_store_sizes.restype = ctypes.c_int
    L.neo_store_sizes.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(ctypes.c_long)]
    L.neo_store_new.restype = ctypes.c_void_p
    L.neo_store_new.argtypes = [ctypes.c_long, ctypes.c_long]
    L.neo_store_budget.argtypes = [ctypes.c_void_p, ctypes.c_long]
    L.neo_open_error.restype = ctypes.c_char_p
    s = (ctypes.c_long * 3)()
    if L.neo_store_sizes(args.model.encode(), (0 if args.no_mtp else 1) | (2 if PAIRED else 0), s) != 0:
        raise EngineError(L.neo_open_error().decode("utf-8", "replace"))
    store = L.neo_store_new(s[0], s[1])
    if not store:
        raise EngineError("cannot make the shared conversation store")
    budget = park_budget(cards)
    L.neo_store_budget(store, budget)
    print(f"neo: one conversation store for {len(cards) or 'the'} cards: pages of {s[0] / 1048576:.1f} MiB, snapshots of "
          f"{s[1] / 1048576:.1f} MiB, up to {budget / 1e9:.1f} GB", flush=True)
    return store


def table_size():
    """Bytes of the n-gram table's file: split 2, beside the model."""
    try:
        return os.path.getsize(ARGS.model.replace("-00001-of-", "-00002-of-"))
    except (OSError, AttributeError):
        return 41e9


def park_budget(cards=None):
    """System memory for parked conversations, one budget for all cards (the same rule as one card, engine/src/api.cpp).
    NEO_PARK_GB overrides it; 0 turns parking off, and with it handover between cards."""
    GB = 1e9
    v = os.environ.get("NEO_PARK_GB")
    if v:
        return max(0, int(float(v) * GB))
    table = 2 if os.environ.get("NEO_NGRAM") == "ssd" else 2 + table_size() / GB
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
    if small_cards() & set(cards or []):  # the experts, which are reserved when the card loads
        free -= 12.6 * GB
    elif cards and not PAIRED and os.path.getsize(ARGS.model) > 17e9:  # a model larger than a card: all its experts
        free -= 23 * GB
    b = max(0.0, (free / GB - table - 8) / 2)
    return int(b * GB) if b >= 2 else 0


def main(gpus=None, load=True, pairs=None):
    """Serve. gpus: the cards to use (None: the one this process was given, as 0.4.0 did). Several cards share one
    conversation store and one port (docs/UNITY-PLAN.md); multi_gpu_server.py passes the list. load=False (--no-load): no
    card at all; the server listens and answers 503 until a card is loaded by hand (add_card: ./neo load, the web page)."""
    if not load:
        STARTED.clear()
    global ARGS, POOL, WORKER, TOK, VOCAB, EOG, TEMPLATE, VISION, IMAGE_PAD, VOCAB_N, EMPTY_OK, PAIRED
    if pairs is not None:  # gpus = 0+1: gpus has the first card of each pair, pairs the second ones by them ({}: none loaded yet)
        PAIRED = True
        PAIRS.update(pairs)
    serving.old_names()  # a note for each SOLO_* setting that is still set: they are not read any more
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8094)
    ap.add_argument("--listen-fd", type=int, default=None, help=argparse.SUPPRESS)  # worker.py
    ap.add_argument("--ctx", type=int, default=65536, help="context size in tokens (default 65536, up to 1048576, the model's own limit)")
    ap.add_argument("--batch", type=int, default=int(os.environ.get("NEO_BATCH") or 0),
                    help="prompt tokens per forward call (env NEO_BATCH); unset or 0: 2048, or 1024 or 512 if VRAM is short")
    ap.add_argument("--kv-window", type=int, default=0,
                    help="tokens of K/V per layer kept in VRAM, the rest in system memory (env NEO_KV_WINDOW); unset: the whole context if it "
                    "fits, else as many as fit")
    ap.add_argument("--slots", type=int, default=int(os.environ.get("NEO_SLOTS") or 1), choices=range(1, 5), metavar="1-4",
                    help="conversations at once on each card (env NEO_SLOTS); 1 (default): one at a time, the others wait. Each slot "
                    "has a context of --ctx tokens, and they share the card's speed")
    ap.add_argument("--balance", default=os.environ.get("NEO_BALANCE") or "balanced", choices=list(BALANCE),
                    help="with several slots, while one reads a prompt and others write: who goes first (env NEO_BALANCE)")
    ap.add_argument("--prompt-order", default=os.environ.get("NEO_PROMPT_ORDER") or "shortest", choices=list(PROMPT_ORDER),
                    help="with several slots, when several prompts wait to be read (env NEO_PROMPT_ORDER): shortest, the one "
                    "with the least left first (default); turns, a part of each in turn; order, one after the other as they came")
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
    ap.add_argument("--web-origin", action="append", metavar="ORIGIN",
                    help="a web app at this address (https://app.example.com) may use the model from the browser; '*': any, with an API key only")
    ap.add_argument("--allowed-host", action="append", metavar="NAME",
                    help="without an API key: a name under which the web page may be opened, besides addresses and names of the local "
                    "network (for a server behind a proxy with a name of its own); may be given several times")
    ap.add_argument("--idle-unload", type=float, default=0, metavar="MINUTES",
                    help="take the model off every card after so many minutes without requests; 0 (default): never. The server goes on "
                    "and loads nothing by itself (only with server/multi_gpu_server.py)")
    ap.add_argument("--forget-days", type=float, default=0, metavar="DAYS",
                    help="delete conversations, stored or set aside in memory, that were not used for so many days; 0 (default): never")
    ap.add_argument("--after-unload", default="wait", choices=["wait", "load"],
                    help="with --load-on-request, after the model is unloaded by hand: wait (default), requests load nothing until it is loaded "
                    "by hand; load, the next request loads it as after --idle-unload")
    ap.add_argument("--load-on-request", default="off", metavar="off|first|N,N",
                    help="when no card has the model, a request loads it and waits: on the first free P100, or on these cards; off (default): "
                    "requests get an error (only with server/multi_gpu_server.py)")
    ap.add_argument("--stop-grace", type=float, default=8, help="seconds the current answer gets when the server is stopped")
    ap.add_argument("--mmproj", default=os.environ.get("NEO_MMPROJ", ""),
                    help="the image projector (mmproj-*.gguf, env NEO_MMPROJ): image input; unset: text only")
    ap.add_argument("--image-fetch", action="store_true", default=os.environ.get("NEO_IMAGE_FETCH", "") == "1",
                    help="fetch http(s) image URLs (env NEO_IMAGE_FETCH=1); without it only base64 data URLs are read")
    ap.add_argument("--image-max-mb", type=float, default=float(os.environ.get("NEO_IMAGE_MAX_MB") or 20),
                    help="the largest image file accepted, in MB (default 20)")
    ap.add_argument("--image-encoder", choices=["card", "processor"], default="card",
                    help="where images are encoded: on the card that reads the prompt (about 0.6 s a photo, in memory it has anyway), or on the "
                    "processor (5 to 7 s with AVX2, minutes without)")
    ap.add_argument("--image-cache-mb", type=float, default=float(os.environ.get("NEO_IMAGE_CACHE_MB") or 256),
                    help="system memory for the rows of recently encoded images (default 256 MB)")
    ap.add_argument("--responses-mb", type=float, default=responses_api.STORE_MB,
                    help="memory for responses kept for previous_response_id (/v1/responses), in MB; 0: none are kept (default 64)")
    ap.add_argument("--lib", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                  "../engine/build/libneo.so"))
    ARGS = ap.parse_args()
    responses_api.STORE.resize(ARGS.responses_mb)
    if not serving.is_local(ARGS.host) and not ARGS.api_key and not ARGS.no_key_on_network:
        sys.exit(f"neo: cannot start: --host {ARGS.host} opens the server to the network, and there is no API key. Set NEO_API_KEY "
                 "(or --api-key), or add --no-key-on-network if that is really what you want.")
    stopper(ARGS.stop_grace)
    try:  # first, so that a taken port shows before the model is loaded; requests get 503 until it is
        srv = Server((ARGS.host, ARGS.port), Handler, ARGS.listen_fd)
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
    THINK_CUT[:] = TOK.encode(THINK_CUT_TEXT, add_special_tokens=False).ids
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
    threading.Thread(target=idle_watch, daemon=True).start()
    threading.Thread(target=forget_watch, daemon=True).start()
    if ARGS.mmproj:  # one encoder for every card, in this process; nothing of it loads without --mmproj
        if IMAGE_PAD is None:
            sys.exit("neo: cannot start: the model has no <|image_pad|> token, so it takes no images (drop --mmproj)")
        try:
            VISION = images.Vision(ARGS.lib, ARGS.mmproj, ARGS.image_cache_mb, ARGS.image_encoder == "card")
        except (OSError, AttributeError) as e:
            sys.exit(f"neo: cannot start: {e}")
        print(f"neo: image input on ({os.path.basename(ARGS.mmproj)}, at most {VISION.max_tokens} tokens an image, encoded on the {'card' if VISION.on_card and VISION.can_card else 'processor'}"
              f"{', http(s) URLs fetched' if ARGS.image_fetch else ''})", file=sys.stderr, flush=True)
    if not load:  # nothing on any card: the store is memory only (pages.cpp), and cards come with add_card
        store = make_store([], ARGS)
        EMPTY_OK = True
        POOL = pool.Pool([], store)
        VOCAB_N = len(kv["tokenizer.ggml.tokens"])  # as the engine's (add_card asks it)
        set_load_on_request(ARGS.load_on_request)
        STARTED.set()
        print(f"Project Neo server on {ARGS.host}:{ARGS.port} with no model loaded (load_at_start = off): ./neo load or the web page "
              "loads it", flush=True)
        while True:
            th.join(3600)
    store = make_store(cards, ARGS) if gpus else None  # one store for every card, so a conversation can move between them
    got = [None] * len(cards)

    def load(i):  # not in the main thread, which has to stay free for signals
        try:
            t0 = time.time()
            first = next((e for e in got if isinstance(e, Engine)), None)
            got[i] = Engine(ARGS.lib, ARGS.model, ARGS.ctx, card_batch(cards, first) if len(cards) > 1 else ARGS.batch, not ARGS.no_mtp, not ARGS.no_lookup,
                            device=cards[i], store=store, slots=ARGS.slots, second=PAIRS.get(cards[i]))
            LOAD_S.append(time.time() - t0)
        except AttributeError as e:  # a function is missing
            got[i] = f"the engine library belongs to another version ({str(e).split(':')[-1].strip()} is missing). Run ./neo setup, or build "                      "it again with engine/build.sh"
        except (EngineError, OSError) as e:
            got[i] = e
    # one card after another: the engine loads one model at a time (api.cpp), and the log stays readable
    if gpus:  # the web page shows them as loading, not as free cards to load the model on
        CARDS.update({g: {"state": "loading", "since": time.time()} for g in cards})
    # a 12 GB card first: its prompt step is the one all can have
    order = sorted(range(len(cards)), key=lambda i: cards[i] not in small_cards()) if gpus and len(cards) > 1 else range(len(cards))
    for i in order:
        if gpus:
            CARDS[cards[i]]["since"] = time.time()  # its turn now
        loader = threading.Thread(target=load, args=(i,), daemon=True)
        loader.start()
        while loader.is_alive():
            loader.join(0.5)
        if not isinstance(got[i], Engine):
            # a half-working pool would silently halve the throughput: name the card and stop
            print(f"neo: cannot start: card {card_name(cards[i])}: {got[i]}", file=sys.stderr, flush=True)
            os._exit(1)
    workers = [w for i in range(len(cards)) for w in slot_workers(cards[i], got[i])]
    for i, w in enumerate(workers):
        w.index = i
    CARDS.update({g: {"state": "ready", "since": time.time()} for g in cards})
    VOCAB_N = got[0].L.neo_n_vocab(got[0].h)  # ids from here on are image tokens (images.py)
    POOL = pool.Pool(workers, store)
    WORKER = workers[0]  # the paths that do not route (one card)
    set_load_on_request(ARGS.load_on_request)
    # several cards store parked conversations in one place, made here (one card does it itself at load)
    pd, pg = os.environ.get("NEO_PARK_DIR"), float(os.environ.get("NEO_PARK_DISK_GB") or 0)
    if store is not None and pd and pg > 0:
        try:
            storage_on(pd, pg)
        except EngineError as e:
            print(f"neo: cannot start: storage in {pd}: {e}", file=sys.stderr, flush=True)
            os._exit(1)
    print(f"Project Neo server on {ARGS.host}:{ARGS.port} (ctx {WORKER.engine.n_ctx}, batch {WORKER.engine.n_batch}, "
          f"index {monitor.index_bits()} bits, effort {ARGS.reasoning_effort})", flush=True)
    while True:
        th.join(3600)


if __name__ == "__main__":
    main()
