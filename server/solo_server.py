#!/usr/bin/env python3
"""Project Neo OpenAI-compatible server: /v1/chat/completions (streaming and not), /v1/completions, /v1/models,
/health. One request at a time on one P100.

The tokenizer and the chat template come from the GGUF itself: GPT-2 byte-level BPE built from the file's vocab and
merges with the qwen35 split pattern (what llama.cpp uses for pre-tokenizer 'qwen4'), and the file's Jinja template
rendered with reasoning_effort (off / low / high / xhigh).

usage: solo_server.py MODEL.gguf [--port 8094] [--ctx 65536] [--reasoning-effort xhigh] [--no-mtp] [--no-lookup]
"""
import argparse
import ctypes
import json
import os
import struct
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import jinja2
import jinja2.ext
import jinja2.nodes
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


def build_tokenizer(kv):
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
    special = [AddedToken(toks[i], special=True, normalized=False) for i, t in enumerate(types) if t in (3, 4)]
    tk.add_special_tokens(special)
    eog = set()
    for name in ("<|im_end|>", "<|endoftext|>", "<|end_of_text|>"):
        if name in vocab:
            eog.add(vocab[name])
    eog.add(kv.get("tokenizer.ggml.eos_token_id", -1))
    return tk, toks, eog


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


class RequestError(ValueError):
    """The request cannot be served as sent (HTTP 400)."""
    def __init__(self, msg, code="invalid_request"):
        super().__init__(msg)
        self.code = code


CTX_RESERVE = 20  # positions kept free at the end of the context (a draft window is up to 16 tokens)


class Engine:
    def __init__(self, lib, model, ctx, batch, mtp, lookup):
        self.L = ctypes.CDLL(lib)
        L = self.L
        L.solo_open.restype = ctypes.c_void_p
        L.solo_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        L.solo_prefill.restype = ctypes.c_int
        L.solo_prefill.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_float,
                                   ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_ulonglong,
                                   ctypes.POINTER(ctypes.c_int)]
        L.solo_step.restype = ctypes.c_int
        L.solo_step.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        L.solo_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_long)]
        L.solo_n_ctx.argtypes = [ctypes.c_void_p]
        L.solo_n_batch.argtypes = [ctypes.c_void_p]
        L.solo_open_error.restype = ctypes.c_char_p
        L.solo_vram.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_long)]
        L.solo_loop_config.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                       ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int]
        L.solo_loop_status.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_long)]
        L.solo_force.restype = ctypes.c_int
        L.solo_force.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.h = L.solo_open(model.encode(), ctx, batch, 1 if mtp else 0, 1 if lookup else 0)
        if not self.h:
            raise EngineError(L.solo_open_error().decode("utf-8", "replace"))
        self.n_ctx = L.solo_n_ctx(self.h)
        self.n_batch = L.solo_n_batch(self.h)
        self.out = (ctypes.c_int * 64)()
        self.lock = threading.Lock()

    def prefill(self, ids, temp, top_k, top_p, min_p, seed):
        arr = (ctypes.c_int * len(ids))(*ids)
        comp = ctypes.c_int(0)
        t = self.L.solo_prefill(self.h, arr, len(ids), temp, top_k, top_p, min_p, seed, ctypes.byref(comp))
        return t, comp.value

    def step(self):
        """The next tokens, or None when the context is full."""
        n = self.L.solo_step(self.h, self.out, 64)
        if n < -1:
            raise EngineError("decode step failed (see the server log)")
        return list(self.out[:n]) if n > 0 else None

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


ARGS = None
ENGINE = None
TOK = None
THINK_END = None
VOCAB = None
EOG = set()
TEMPLATE = None
DEFAULTS = {}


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


def check_length(prompt_ids):
    room = ENGINE.n_ctx - len(prompt_ids) - CTX_RESERVE
    if room <= 0:
        raise RequestError(f"the prompt has {len(prompt_ids)} tokens; the context of {ENGINE.n_ctx} tokens takes at most "
                           f"{ENGINE.n_ctx - CTX_RESERVE - 1}", "context_length_exceeded")
    if not prompt_ids:
        raise RequestError("the prompt is empty")
    return room


def generate(prompt_ids, p, on_text=None):
    """Runs one request. on_text(kind, text) streams 'reasoning'/'content' pieces. Returns the result dict."""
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
    max_tokens = min(max_tokens, check_length(prompt_ids))
    lg = loop_settings(p)
    lmode = lg["mode"]
    loop_info = {"mode": lmode, "action": None, "action_token": None}
    with ENGINE.lock:
        ENGINE.loop_config(LOOP_MODES[lmode], lg)
        s0 = ENGINE.stats()
        t0 = time.time()
        first, computed = ENGINE.prefill(prompt_ids, temp, top_k, top_p, min_p, seed)
        if first < 0:
            raise EngineError("reading the prompt failed (see the server log)")
        t1 = time.time()
        ids = []
        done = 0
        maxstop = max([len(s) for s in stops] + [0])
        full = ""
        reasoning, content = "", ""
        finish = "length"
        pending = [first]
        while True:
            stop_now = False
            for t in pending:
                if t in eog:
                    finish = "stop"
                    stop_now = True
                    break
                ids.append(t)
                if len(ids) >= max_tokens:
                    stop_now = True
                    break
            if not stop_now:
                pass
            # new text: decode only the tokens not yet emitted; the cut advances at whole characters only
            tail = TOK.decode(ids[done:], skip_special_tokens=False) if done < len(ids) else ""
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
                        k = new.find("</think>")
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
                            new = new[k + len("</think>"):].lstrip("\n") if not content else new[k + 8:]
                    else:
                        content += new
                        if on_text:
                            on_text("content", new)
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
                    continue
            pending = ENGINE.step()
            if pending is None:
                finish = "length"
                break
        t2 = time.time()
        s1 = ENGINE.stats()
        if lmode != "off":
            ls = ENGINE.loop_status()
            loop_info.update(detected=ls[4] > 0, first_detect_token=ls[2] if ls[4] > 0 else None,
                             period=ls[3] if ls[4] > 0 else None, detections=ls[4], nudged_tokens=ls[6],
                             positions_checked=ls[7], guard_us=round(ls[8] / 1e3, 1))
    n_gen = len(ids)
    return {
        "loop": loop_info,
        "reasoning": reasoning, "content": content, "finish": finish, "n_prompt": len(prompt_ids), "n_gen": n_gen,
        "ids": list(ids),
        "timings": {
            "prompt_n": computed, "prompt_ms": (t1 - t0) * 1e3,
            "prompt_per_second": computed / max(t1 - t0, 1e-9),
            "predicted_n": n_gen, "predicted_ms": (t2 - t1) * 1e3,
            "predicted_per_second": max(n_gen - 1, 0) / max(t2 - t1, 1e-9),
            "draft_n": s1[1] - s0[1], "draft_n_accepted": s1[2] - s0[2], "steps": s1[0] - s0[0],
        },
    }


def chat_prompt(p):
    effort = p.get("reasoning_effort")
    ctk = p.get("chat_template_kwargs") or {}
    if effort is None:
        effort = ctk.get("reasoning_effort")
    if effort is None and ctk.get("enable_thinking") is False:
        effort = "off"
    if effort is None:
        effort = ARGS.reasoning_effort
    effort = {"none": "off", "minimal": "low", "medium": "high", "max": "xhigh"}.get(effort, effort)
    text = render(p["messages"], effort, p.get("tools"))
    ids = TOK.encode(text, add_special_tokens=False).ids
    return ids, text.endswith("<think>")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *a):
        sys.stderr.write("%s %s\n" % (time.strftime("%H:%M:%S"), fmt % a))

    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path.startswith("/stats"):  # cumulative decode steps, drafted, accepted, emitted tokens
            s = ENGINE.stats()
            v = ENGINE.vram()
            return self._json(200, {"steps": s[0], "drafted": s[1], "accepted": s[2], "emitted": s[3],
                                    "n_ctx": ENGINE.n_ctx, "batch": ENGINE.n_batch,
                                    "vram_free": v[0], "vram_free_at_start": v[1]})
        if self.path.startswith("/health"):
            return self._json(200, {"status": "ok", "loaded": True})
        if self.path.startswith("/v1/models") or self.path.startswith("/models"):
            return self._json(200, {"object": "list", "data": [{"id": ARGS.alias, "object": "model",
                                                                 "owned_by": "solo-p100"}]})
        return self._json(404, {"error": "not found"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        try:
            p = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            return self._json(400, {"error": "bad json"})
        try:
            if self.path.startswith("/v1/chat/completions") or self.path.startswith("/chat/completions"):
                ids, in_think = chat_prompt(p)
                p["_in_think"] = in_think
                return self.respond(p, ids, chat=True)
            if self.path.startswith("/v1/completions") or self.path.startswith("/completion"):
                prompt = p.get("prompt", "")
                ids = TOK.encode(prompt, add_special_tokens=False).ids
                return self.respond(p, ids, chat=False)
        except RequestError as e:
            self.log_message("400: %s", e)
            return self._json(400, {"error": {"message": str(e), "type": "invalid_request_error", "code": e.code}})
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
            return self.log_message("the client closed the connection")
        except Exception as e:  # noqa
            import traceback
            traceback.print_exc()
            return self._json(500, {"error": {"message": str(e), "type": "server_error"}})
        return self._json(404, {"error": "not found"})

    def respond(self, p, ids, chat):
        rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24]
        created = int(time.time())
        check_length(ids)  # before any byte of a stream is sent
        loop_settings(p)
        if p.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

            def send(obj):
                data = ("data: " + json.dumps(obj) + "\n\n").encode()
                self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                self.wfile.flush()

            def on_text(kind, txt):
                if chat:
                    delta = {"reasoning_content": txt} if kind == "reasoning" else {"content": txt}
                    send({"id": rid, "object": "chat.completion.chunk", "created": created, "model": ARGS.alias,
                          "choices": [{"index": 0, "delta": delta, "finish_reason": None}]})
                else:
                    send({"id": rid, "object": "text_completion", "created": created, "model": ARGS.alias,
                          "choices": [{"index": 0, "text": txt, "finish_reason": None}]})

            if chat:
                send({"id": rid, "object": "chat.completion.chunk", "created": created, "model": ARGS.alias,
                      "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]})
            try:
                r = generate(ids, p, on_text)
            except (BrokenPipeError, ConnectionResetError):
                raise
            except Exception as e:  # noqa: the headers are out, so the error goes into the stream
                import traceback
                traceback.print_exc()
                send({"error": {"message": str(e), "type": "server_error"}})
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
                return
            last = {"id": rid, "object": "chat.completion.chunk" if chat else "text_completion", "created": created,
                    "model": ARGS.alias, "choices": [{"index": 0, "delta": {}, "finish_reason": r["finish"]}]
                    if chat else [{"index": 0, "text": "", "finish_reason": r["finish"]}],
                    "usage": {"prompt_tokens": r["n_prompt"], "completion_tokens": r["n_gen"],
                              "total_tokens": r["n_prompt"] + r["n_gen"]},
                    "timings": r["timings"]}
            if r["loop"]["mode"] != "off":
                last["loop_detected"] = bool(r["loop"].get("detected"))
                last["loop_stats"] = r["loop"]
            send(last)
            data = b"data: [DONE]\n\n"
            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
            return
        r = generate(ids, p)
        usage = {"prompt_tokens": r["n_prompt"], "completion_tokens": r["n_gen"],
                 "total_tokens": r["n_prompt"] + r["n_gen"]}
        if chat:
            msg = {"role": "assistant", "content": r["content"]}
            if r["reasoning"]:
                msg["reasoning_content"] = r["reasoning"]
            body = {"id": rid, "object": "chat.completion", "created": created, "model": ARGS.alias,
                    "choices": [{"index": 0, "message": msg, "finish_reason": r["finish"]}], "usage": usage,
                    "timings": r["timings"]}
        else:
            body = {"id": rid, "object": "text_completion", "created": created, "model": ARGS.alias,
                    "choices": [{"index": 0, "text": r["reasoning"] + r["content"], "finish_reason": r["finish"]}],
                    "usage": usage, "timings": r["timings"]}
        if r["loop"]["mode"] != "off":
            body["loop_detected"] = bool(r["loop"].get("detected"))
            body["loop_stats"] = r["loop"]
        if p.get("return_token_ids"):  # generated token ids (draft-vocabulary building)
            body["token_ids"] = r["ids"]
        return self._json(200, body)


def main():
    global ARGS, ENGINE, TOK, VOCAB, EOG, TEMPLATE
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=8094)
    ap.add_argument("--ctx", type=int, default=65536, help="context size in tokens (default 65536; 98304 fits too)")
    ap.add_argument("--batch", type=int, default=int(os.environ.get("SOLO_BATCH") or 0),
                    help="prompt tokens per forward call (env SOLO_BATCH); unset or 0: 2048, or 1024 or 512 if VRAM is short")
    ap.add_argument("--alias", default="qwen4-35b-a3b")
    ap.add_argument("--reasoning-effort", default="xhigh", choices=["off", "low", "high", "xhigh"])
    ap.add_argument("--loop-guard", default=os.environ.get("SOLO_LOOP_GUARD", "nudge"), choices=list(LOOP_MODES),
                    help="loop guard default (per request: loop_guard); env SOLO_LOOP_GUARD")
    ap.add_argument("--loop-escalate", type=int, default=int(os.environ.get("SOLO_LOOP_ESCALATE", 8192)),
                    help="nudge: end reasoning if the loop persists this many tokens after detection (0: never)")
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--no-lookup", action="store_true")
    ap.add_argument("--lib", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                  "../engine/build/libsolo_api.so"))
    ARGS = ap.parse_args()
    kv = read_gguf_kv(ARGS.model)
    TOK, VOCAB, EOG = build_tokenizer(kv)
    global THINK_END
    THINK_END = TOK.token_to_id("</think>")
    TEMPLATE = make_template(kv)
    DEFAULTS["temp"] = float(kv.get("general.sampling.temp", 1.0))
    DEFAULTS["top_p"] = float(kv.get("general.sampling.top_p", 1.0))
    DEFAULTS["top_k"] = int(kv.get("general.sampling.top_k", 0))
    try:
        ENGINE = Engine(ARGS.lib, ARGS.model, ARGS.ctx, ARGS.batch, not ARGS.no_mtp, not ARGS.no_lookup)
    except EngineError as e:
        sys.exit(f"solo: cannot start: {e}")
    srv = ThreadingHTTPServer((ARGS.host, ARGS.port), Handler)
    print(f"Project Neo server on {ARGS.host}:{ARGS.port} (ctx {ENGINE.n_ctx}, batch {ENGINE.n_batch}, "
          f"effort {ARGS.reasoning_effort})",
          flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
