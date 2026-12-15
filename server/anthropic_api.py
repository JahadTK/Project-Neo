"""Anthropic's Messages API on top of the chat path: POST /v1/messages (streamed and not), /v1/messages/count_tokens, and
the model list in Anthropic's shape.

A request is turned into the chat request the rest of the server already serves (to_chat), and the answer the chat path
produces (tool_calls.Reply and generate()'s result) is turned back into a Message (message) or into the documented event
stream (Events). Nothing here touches the engine.

Mapped: system (text or text blocks); user and assistant messages with text, image (base64; a url only with image_fetch
on), tool_use, tool_result (text or blocks; is_error) and thinking blocks; tools with input_schema; tool_choice auto, any,
tool and none, with disable_parallel_tool_use; thinking (adaptive, enabled with budget_tokens, disabled) and
output_config.effort to Neo's reasoning effort; stop_sequences, temperature, top_p, top_k, max_tokens. Accepted and
ignored: metadata, cache_control on any block (prefix reuse is automatic), service_tier, and the like. Refused with a
clear 400: documents (PDF), server tools, redacted thinking that would have to be read.
"""
import base64
import hashlib
import json
import time
import uuid

import serving

# Anthropic's error types by HTTP status
TYPES = {400: "invalid_request_error", 401: "authentication_error", 403: "permission_error", 404: "not_found_error",
         411: "invalid_request_error", 413: "request_too_large", 429: "rate_limit_error", 500: "api_error", 529: "overloaded_error"}
EFFORTS = {"low": "low", "medium": "high", "high": "high", "xhigh": "xhigh", "max": "xhigh"}
IMAGE_TYPES = ("image/png", "image/jpeg", "image/webp")


class ApiError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def error(status, message):
    return {"type": "error", "error": {"type": TYPES.get(status, "api_error"), "message": message}}


def bad(msg):
    return ApiError(400, msg)


# ---- ids -------------------------------------------------------------------------------------------------------------
# The chat path names calls call_<hex> and remembers the model's own text for them (tool_calls.HISTORY); here they are
# toolu_<hex>, the same hex, so a tool_use sent back is found again.

def tool_id(call_id):
    return "toolu_" + call_id[5:] if call_id.startswith("call_") else call_id


def call_id(tid):
    return "call_" + tid[6:] if isinstance(tid, str) and tid.startswith("toolu_") else tid


def signature(thinking):
    """The thinking block's signature: made by Neo from the text, and never checked (there is nothing to verify locally)."""
    return "neo1" + base64.b64encode(hashlib.sha256(thinking.encode("utf-8", "replace")).digest()).decode()


# ---- the request -----------------------------------------------------------------------------------------------------

def _text_blocks(v, where):
    """A string, or a list of text blocks, as one string."""
    if isinstance(v, str):
        return v
    if not isinstance(v, list):
        raise bad(f"{where}: must be a string or a list of text blocks")
    out = []
    for i, b in enumerate(v):
        if not isinstance(b, dict) or b.get("type") != "text" or not isinstance(b.get("text"), str):
            raise bad(f"{where}[{i}]: must be a text block ({{\"type\": \"text\", \"text\": ...}})")
        out.append(b["text"])
    return "\n\n".join(out) if where == "system" else "".join(out)


def _image(b, where):
    src = b.get("source")
    if not isinstance(src, dict):
        raise bad(f"{where}.source: must be an object")
    if src.get("type") == "base64":
        mt = src.get("media_type")
        if mt not in IMAGE_TYPES:
            raise bad(f"{where}.source.media_type: '{mt}' is not supported (image/png, image/jpeg, image/webp)")
        if not isinstance(src.get("data"), str):
            raise bad(f"{where}.source.data: must be a base64 string")
        return {"type": "image_url", "image_url": {"url": f"data:{mt};base64,{src['data']}"}}
    if src.get("type") == "url":
        if not isinstance(src.get("url"), str):
            raise bad(f"{where}.source.url: must be a string")
        return {"type": "image_url", "image_url": {"url": src["url"]}}  # fetched only with image_fetch on (images.py)
    raise bad(f"{where}.source.type: '{src.get('type')}' is not supported (base64 or url)")


def _unsupported(t, where):
    if t == "document":
        return bad(f"{where}: document blocks (PDF and text documents) are not supported; send the text as a text block")
    if t in ("search_result", "container_upload", "server_tool_use") or (isinstance(t, str) and t.endswith("_tool_result")):
        return bad(f"{where}: '{t}' blocks are not supported (Neo runs no server tools)")
    return bad(f"{where}: unknown block type '{t}'")


def _user(m, i, out):
    """One user message: its tool results become tool messages (in their order), the rest one user message after them."""
    c = m.get("content")
    if isinstance(c, str):
        out.append({"role": "user", "content": c})
        return
    if not isinstance(c, list):
        raise bad(f"messages[{i}].content: must be a string or a list of content blocks")
    parts, results, later = [], [], []
    for j, b in enumerate(c):
        where = f"messages[{i}].content[{j}]"
        if not isinstance(b, dict):
            raise bad(f"{where}: must be a content block")
        t = b.get("type")
        if t == "text":
            if not isinstance(b.get("text"), str):
                raise bad(f"{where}.text: must be a string")
            parts.append({"type": "text", "text": b["text"]})
        elif t == "image":
            parts.append(_image(b, where))
        elif t == "tool_result":
            tid = b.get("tool_use_id")
            if not isinstance(tid, str):
                raise bad(f"{where}.tool_use_id: must be a string")
            rc = b.get("content")
            text, imgs = "", []
            if rc is None:
                text = ""
            elif isinstance(rc, str):
                text = rc
            elif isinstance(rc, list):
                for k, x in enumerate(rc):
                    if isinstance(x, dict) and x.get("type") == "text" and isinstance(x.get("text"), str):
                        text += x["text"]
                    elif isinstance(x, dict) and x.get("type") == "image":
                        imgs.append(_image(x, f"{where}.content[{k}]"))
                    elif isinstance(x, dict):
                        raise _unsupported(x.get("type"), f"{where}.content[{k}]")
                    else:
                        raise bad(f"{where}.content[{k}]: must be a content block")
            else:
                raise bad(f"{where}.content: must be a string or a list of blocks")
            if b.get("is_error") is True or b.get("status") == "failed":
                text = "Error: " + text
            if imgs:  # the model reads images in user messages only: they follow the results, named
                later.append({"type": "text", "text": f"(the image{'s' if len(imgs) > 1 else ''} returned by tool call {tid}:)"})
                later += imgs
            results.append({"role": "tool", "tool_call_id": call_id(tid), "content": text})
        elif t in ("thinking", "redacted_thinking"):
            continue
        else:
            raise _unsupported(t, where)
    out += results
    parts = later + parts
    if parts:
        out.append({"role": "user", "content": parts if any(p["type"] != "text" for p in parts) else
                    "".join(p["text"] for p in parts)})


def _assistant(m, i, out):
    c = m.get("content")
    if isinstance(c, str):
        out.append({"role": "assistant", "content": c})
        return
    if not isinstance(c, list):
        raise bad(f"messages[{i}].content: must be a string or a list of content blocks")
    text, reasoning, calls = "", "", []
    for j, b in enumerate(c):
        where = f"messages[{i}].content[{j}]"
        if not isinstance(b, dict):
            raise bad(f"{where}: must be a content block")
        t = b.get("type")
        if t == "text":
            text += b.get("text") or ""
        elif t == "thinking":
            reasoning += b.get("thinking") or ""
        elif t == "redacted_thinking":
            continue  # nothing Neo can read; the model goes on without it
        elif t == "tool_use":
            if not isinstance(b.get("id"), str) or not isinstance(b.get("name"), str):
                raise bad(f"{where}: tool_use needs an id and a name")
            inp = b.get("input")
            if inp is None:
                inp = {}
            if not isinstance(inp, dict):
                raise bad(f"{where}.input: must be an object")
            calls.append({"id": call_id(b["id"]), "type": "function", "function": {"name": b["name"], "arguments": inp}})
        else:
            raise _unsupported(t, where)
    msg = {"role": "assistant", "content": text}
    if reasoning:
        msg["reasoning_content"] = reasoning
    if calls:
        msg["tool_calls"] = calls
    out.append(msg)


def effort_of(body):
    """(reasoning_effort for the chat path, whether the answer shows a thinking block)."""
    th = body.get("thinking")
    oc = body.get("output_config") or {}
    if not isinstance(oc, dict):
        raise bad("output_config: must be an object")
    eff = oc.get("effort")
    if eff is not None and eff not in EFFORTS:
        raise bad(f"output_config.effort: '{eff}' is not one of low, medium, high, xhigh, max")
    eff = EFFORTS.get(eff) if eff else None
    if th is None:
        return eff, False  # the server's default effort; the reasoning is not shown, as without thinking on
    if not isinstance(th, dict) or th.get("type") not in ("enabled", "disabled", "adaptive"):
        raise bad("thinking: must be {\"type\": \"enabled\", \"budget_tokens\": N}, {\"type\": \"adaptive\"} or {\"type\": \"disabled\"}")
    show = th.get("display") != "omitted"
    if th["type"] == "disabled":
        return "off", False
    if th["type"] == "enabled":
        b = th.get("budget_tokens")
        if b is not None:
            if isinstance(b, bool) or not isinstance(b, int) or b < 1:
                raise bad("thinking.budget_tokens: must be a whole number of 1 or more")
            if eff is None:  # the nearest effort: up to 4K tokens of thinking low, up to 16K high, more xhigh
                eff = "low" if b <= 4096 else "high" if b <= 16384 else "xhigh"
        return eff or "high", show
    return eff, show  # adaptive: the server's default unless output_config says


def to_chat(body):
    """The Anthropic request as a chat request for the rest of the server, and what the answer must look like.
    Raises ApiError."""
    if not isinstance(body, dict):
        raise bad("the request body must be a JSON object")
    mt = body.get("max_tokens")
    if mt is None:
        raise bad("max_tokens: required")
    if isinstance(mt, bool) or not isinstance(mt, int) or mt < 1:
        raise bad("max_tokens: must be a whole number of 1 or more")
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise bad("messages: required, a list with at least one message")
    out = []
    if body.get("system") is not None:
        s = _text_blocks(body["system"], "system")
        if s:
            out.append({"role": "system", "content": s})
    for i, m in enumerate(msgs):
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant"):
            raise bad(f"messages[{i}].role: must be user or assistant")
        if m.get("content") is None:
            raise bad(f"messages[{i}].content: required")
        (_user if m["role"] == "user" else _assistant)(m, i, out)
    p = {"messages": out, "max_tokens": mt, "stream": bool(body.get("stream"))}
    for k in ("temperature", "top_p", "top_k"):
        if body.get(k) is not None:
            p[k] = body[k]
    ss = body.get("stop_sequences")
    if ss is not None:
        if not isinstance(ss, list) or any(not isinstance(x, str) for x in ss):
            raise bad("stop_sequences: must be a list of strings")
        if ss:
            p["stop"] = ss
    tools = body.get("tools")
    if tools:
        if not isinstance(tools, list):
            raise bad("tools: must be a list")
        conv = []
        for i, t in enumerate(tools):
            if not isinstance(t, dict):
                raise bad(f"tools[{i}]: must be an object")
            if t.get("type") not in (None, "custom"):
                raise bad(f"tools[{i}]: '{t.get('type')}' is a server tool, which Neo does not run; give tools with name, "
                          "description and input_schema")
            if not isinstance(t.get("name"), str) or not t["name"]:
                raise bad(f"tools[{i}].name: required")
            sch = t.get("input_schema")
            if not isinstance(sch, dict):
                raise bad(f"tools[{i}].input_schema: required, a JSON schema object")
            f = {"name": t["name"], "parameters": sch}
            if t.get("description"):
                f["description"] = t["description"]
            if t.get("strict") is True:
                f["strict"] = True
            conv.append({"type": "function", "function": f})
        p["tools"] = conv
    tc = body.get("tool_choice")
    if tc is not None:
        if not isinstance(tc, dict) or tc.get("type") not in ("auto", "any", "tool", "none"):
            raise bad("tool_choice: must be {\"type\": \"auto\"}, {\"type\": \"any\"}, {\"type\": \"tool\", \"name\": ...} or {\"type\": \"none\"}")
        if tc["type"] in ("any", "tool") and not tools:
            raise bad(f"tool_choice: '{tc['type']}' needs tools")
        p["tool_choice"] = {"auto": "auto", "any": "required", "none": "none"}.get(tc["type"]) or \
            {"type": "function", "function": {"name": tc.get("name")}}
        if tc.get("disable_parallel_tool_use") is True:
            p["parallel_tool_calls"] = False
    eff, show = effort_of(body)
    if eff is not None:
        p["reasoning_effort"] = eff
    fmt = (body.get("output_config") or {}).get("format")
    if fmt is not None:
        if not isinstance(fmt, dict) or fmt.get("type") != "json_schema" or not isinstance(fmt.get("schema"), dict):
            raise bad("output_config.format: must be {\"type\": \"json_schema\", \"schema\": {...}}")
        p["response_format"] = {"type": "json_schema", "json_schema": {"name": "output", "schema": fmt["schema"]}}
    return p, {"show_thinking": show, "model": body.get("model") if isinstance(body.get("model"), str) else None}


# ---- the answer ------------------------------------------------------------------------------------------------------

def stop_reason(r, finish):
    """(stop_reason, stop_sequence) from the chat path's finish reason."""
    if finish == "tool_calls":
        return "tool_use", None
    if finish == "length":
        return "max_tokens", None
    if r.get("stop_hit") is not None:
        return "stop_sequence", r["stop_hit"]
    return "end_turn", None


def usage(r):
    read = r["timings"]["prompt_n"]
    return {"input_tokens": read, "cache_creation_input_tokens": 0, "cache_read_input_tokens": max(0, r["n_prompt"] - read),
            "output_tokens": r["n_gen"]}


def block_of_call(c):
    f = c["function"]
    return {"type": "tool_use", "id": tool_id(c["id"]), "name": f["name"], "input": json.loads(f["arguments"])}


def message(mid, model, reply, r, finish, show):
    content = []
    if show and reply.reasoning:
        content.append({"type": "thinking", "thinking": reply.reasoning, "signature": signature(reply.reasoning)})
    if reply.content:
        content.append({"type": "text", "text": reply.content})
    content += [block_of_call(c) for c in reply.calls]
    sr, seq = stop_reason(r, finish)
    return {"id": mid, "type": "message", "role": "assistant", "model": model, "content": content, "stop_reason": sr,
            "stop_sequence": seq, "usage": usage(r)}


class Client(serving.Client):
    """A stream of Anthropic's events: `event:` lines, a ping event to keep it alive, no [DONE]."""
    HELLO, PING, DONE = b"", b'event: ping\ndata: {"type": "ping"}\n\n', b""

    def send(self, obj):
        self.write(b"event: " + obj["type"].encode() + b"\ndata: " + json.dumps(obj).encode() + b"\n\n")


class Events:
    """The chat path's pieces (Reply's emit) as content blocks: thinking, text and tool_use, each started, filled and
    stopped in order."""

    def __init__(self, client, show):
        self.c, self.show = client, show
        self.index = -1
        self.open = None  # the type of the block being written
        self.thinking = ""

    def start(self, mid, model, n_prompt):
        self.c.send({"type": "message_start", "message": {
            "id": mid, "type": "message", "role": "assistant", "model": model, "content": [], "stop_reason": None,
            "stop_sequence": None, "usage": {"input_tokens": n_prompt, "cache_creation_input_tokens": 0,
                                             "cache_read_input_tokens": 0, "output_tokens": 0}}})

    def _close(self):
        if self.open == "thinking":
            self.c.send({"type": "content_block_delta", "index": self.index,
                         "delta": {"type": "signature_delta", "signature": signature(self.thinking)}})
        if self.open:
            self.c.send({"type": "content_block_stop", "index": self.index})
        self.open = None

    def _begin(self, kind, block):
        self._close()
        self.index += 1
        self.open = kind
        self.c.send({"type": "content_block_start", "index": self.index, "content_block": block})

    def emit(self, kind, *v):
        if kind == "reasoning":
            if not self.show or not v[0]:
                return
            if self.open != "thinking":
                self._begin("thinking", {"type": "thinking", "thinking": "", "signature": ""})
            self.thinking += v[0]
            self.c.send({"type": "content_block_delta", "index": self.index, "delta": {"type": "thinking_delta", "thinking": v[0]}})
        elif kind == "content":
            if not v[0]:
                return
            if self.open != "text":
                self._begin("text", {"type": "text", "text": ""})
            self.c.send({"type": "content_block_delta", "index": self.index, "delta": {"type": "text_delta", "text": v[0]}})
        elif kind == "call":
            b = block_of_call(v[1])
            self._begin("tool_use", dict(b, input={}))
            self.c.send({"type": "content_block_delta", "index": self.index,
                         "delta": {"type": "input_json_delta", "partial_json": json.dumps(b["input"], ensure_ascii=False)}})
            self._close()

    def finish(self, r, finish):
        self._close()
        sr, seq = stop_reason(r, finish)
        self.c.send({"type": "message_delta", "delta": {"stop_reason": sr, "stop_sequence": seq}, "usage": usage(r)})
        self.c.send({"type": "message_stop"})

    def fail(self, status, msg):
        self.c.send(error(status, msg))


def new_id():
    return "msg_" + uuid.uuid4().hex[:24]


def models(alias):
    """GET /v1/models in Anthropic's shape."""
    m = {"type": "model", "id": alias, "display_name": alias, "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(0))}
    return {"data": [m], "has_more": False, "first_id": alias, "last_id": alias}


def model(alias):
    return models(alias)["data"][0]
