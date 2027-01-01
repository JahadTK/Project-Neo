"""Anthropic's Messages API on top of the chat path: POST /v1/messages (streamed and not), /v1/messages/count_tokens, and
the model list in Anthropic's shape.

A request is turned into the chat request the rest of the server already serves (to_chat), and the answer the chat path
produces (tool_calls.Reply and generate()'s result) is turned back into a Message (message) or into the documented event
stream (Events). Nothing here touches the engine.

Mapped: system (text or text blocks), and system messages between the turns (text; clear_at; output_config.effort); user and
assistant messages with text, image (base64; a url only with image_fetch on), tool_use, tool_result (text or blocks;
is_error) and thinking blocks; tools with input_schema, also with defer_loading (tool_reference, tool_addition and
tool_removal bring them in and out); tool_choice auto, any, tool and none, with disable_parallel_tool_use; thinking
(adaptive, enabled with budget_tokens, which is kept to, disabled; without the field the model does not reason) and output_config.effort to
Neo's reasoning effort; stop_sequences,
temperature, top_p, top_k, max_tokens. Accepted and ignored: metadata, cache_control on any block (prefix reuse is
automatic), service_tier, and the like. Refused with a clear 400: PDF documents, Anthropic's own tools, MCP servers,
threads, and a last message of the assistant's (prefill).
"""
import base64
import hashlib
import json
import time
import uuid
import zlib

import serving

# Anthropic's error types by HTTP status
TYPES = {400: "invalid_request_error", 401: "authentication_error", 403: "permission_error", 404: "not_found_error",
         411: "invalid_request_error", 413: "request_too_large", 429: "rate_limit_error", 500: "api_error", 529: "overloaded_error"}
EFFORTS = {"low": "low", "medium": "high", "high": "high", "xhigh": "xhigh", "max": "xhigh"}
IMAGE_TYPES = ("image/png", "image/jpeg", "image/webp")


class ApiError(Exception):
    def __init__(self, status, message, details=None):
        super().__init__(message)
        self.status, self.details = status, details


def error(status, message, details=None):
    """details: what a program reads to go on by itself ({"error_code": ...}, as Anthropic's API reference lists them)."""
    return {"type": "error", "error": {"type": TYPES.get(status, "api_error"), "message": message, **({"details": details} if details else {})},
            "request_id": new_id("req_")}


def bad(msg, code=None, **more):
    return ApiError(400, msg, dict(more, error_code=code) if code else None)


# ---- ids -------------------------------------------------------------------------------------------------------------
# The chat path names calls call_<hex> and remembers the model's own text for them (tool_calls.HISTORY); here they are
# toolu_<hex>, the same hex, so a tool_use sent back is found again.

def tool_id(call_id):
    return "toolu_" + call_id[5:] if call_id.startswith("call_") else call_id


def call_id(tid):
    return "call_" + tid[6:] if isinstance(tid, str) and tid.startswith("toolu_") else tid


def signature(thinking, carry=False):
    """The thinking block's signature: made by Neo from the text, and never checked (there is nothing to verify locally).
    carry: the text itself, packed, for a block that is sent without it (display: omitted): the client sends the block back, and the
    model has its reasoning again, as with Anthropic. Nothing is kept here for that."""
    b = thinking.encode("utf-8", "replace")
    if carry:
        return "neo2" + base64.b64encode(zlib.compress(b, 6)).decode()
    return "neo1" + base64.b64encode(hashlib.sha256(b).digest()).decode()


def carried(sig):
    """The text in a signature made with carry, or ''."""
    if not isinstance(sig, str) or not sig.startswith("neo2"):
        return ""
    try:
        return zlib.decompressobj().decompress(base64.b64decode(sig[4:], validate=True), 1 << 23).decode("utf-8", "replace")
    except (ValueError, zlib.error):
        return ""


# ---- the request -----------------------------------------------------------------------------------------------------

def _text_blocks(v, kind, where=None):
    """A string, or a list of text blocks, as one string (the blocks of a system prompt apart). where: for the messages."""
    where = where or kind
    if isinstance(v, str):
        return v
    if not isinstance(v, list):
        raise bad(f"{where}: must be a string or a list of text blocks")
    out = []
    for i, b in enumerate(v):
        if not isinstance(b, dict) or b.get("type") != "text" or not isinstance(b.get("text"), str):
            raise bad(f"{where}[{i}]: must be a text block ({{\"type\": \"text\", \"text\": ...}})")
        out.append(b["text"])
    if kind == "system":  # Claude Code's first block is a line for Anthropic's billing, with a number that differs in every session
        return "\n\n".join(t for t in out if not t.startswith("x-anthropic-billing-header:"))
    return "".join(out)


def _join(a, b):
    """Two text blocks of one message: on lines of their own, unless one brings the line break (the blocks are apart for the client:
    a file's name and the question after it are not one word)."""
    return a + ("\n" if a and b and not a[-1].isspace() and not b[0].isspace() else "") + b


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


def _plain(b):
    """The text of a document or search_result block that holds text, or None (a PDF, a file id)."""
    if b.get("type") == "document":
        s = b.get("source") if isinstance(b.get("source"), dict) else {}
        c = s.get("data") if s.get("type") == "text" else s.get("content") if s.get("type") == "content" else None
        head = [b.get("title"), b.get("context")]
    elif b.get("type") == "search_result":
        c, head = b.get("content"), [b.get("title"), b.get("source")]
    else:
        return None
    if isinstance(c, list) and c and all(isinstance(x, dict) and x.get("type") == "text" and isinstance(x.get("text"), str) for x in c):
        c = "\n".join(x["text"] for x in c)
    return "\n".join([x for x in head if isinstance(x, str) and x] + [c]) if isinstance(c, str) else None


def _unsupported(t, where):
    if t == "document":
        return bad(f"{where}: PDF documents are not supported; send their text as a text block, or their pages as images")
    if t in ("search_result", "container_upload", "server_tool_use") or (isinstance(t, str) and t.endswith("_tool_result")):
        return bad(f"{where}: '{t}' blocks are not supported (Neo runs no server tools)")
    return bad(f"{where}: unknown block type '{t}'")


def _user(m, i, out, tools):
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
        if _plain(b) is not None:
            b = {"type": "text", "text": _plain(b)}
        t = b.get("type")
        if t == "text":
            if not isinstance(b.get("text"), str):
                raise bad(f"{where}.text: must be a string")
            if parts and parts[-1]["type"] == "text":
                parts[-1]["text"] = _join(parts[-1]["text"], b["text"])
            else:
                parts.append({"type": "text", "text": b["text"]})
        elif t == "image":
            parts.append(_image(b, where))
        elif t == "tool_result":
            tid = b.get("tool_use_id")
            if not isinstance(tid, str):
                raise bad(f"{where}.tool_use_id: must be a string")
            rc = b.get("content")
            text, imgs, found = "", [], []
            if rc is None:
                text = ""
            elif isinstance(rc, str):
                text = rc
            elif isinstance(rc, list):
                for k, x in enumerate(rc):
                    if isinstance(x, dict) and _plain(x) is not None:
                        x = {"type": "text", "text": _plain(x)}
                    if isinstance(x, dict) and x.get("type") == "text" and isinstance(x.get("text"), str):
                        text = _join(text, x["text"])
                    elif isinstance(x, dict) and x.get("type") == "image":
                        imgs.append(_image(x, f"{where}.content[{k}]"))
                    elif isinstance(x, dict) and x.get("type") == "tool_reference":
                        found.append(tools.offer(x.get("tool_name"), f"{where}.content[{k}]"))
                    elif isinstance(x, dict):
                        raise _unsupported(x.get("type"), f"{where}.content[{k}]")
                    else:
                        raise bad(f"{where}.content[{k}]: must be a content block")
            else:
                raise bad(f"{where}.content: must be a string or a list of blocks")
            if found:
                text = _join(text, f"Found and loaded: {', '.join(found)}. Call {'it' if len(found) == 1 else 'them'} directly now; no further "
                             "search is needed.")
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
                    "\n".join(p["text"] for p in parts)})
    if tools.new:  # after the message that found them
        out.append({"role": "system", "content": tools.shown()})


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
            reasoning += b.get("thinking") or carried(b.get("signature"))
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


class Tools:
    """The request's tools. Those with defer_loading are not in the tool list at the start of the prompt: each is shown where a
    tool_reference (the result of a tool search) or a tool_addition brings it in, so that the prompt before it stays as it was.
    Claude Code adds such a tool to its list only when it is found, which would otherwise make the whole conversation be read again."""

    def __init__(self, tools):
        self.all, self.by, self.hidden, self.off, self.told, self.new = [], {}, set(), set(), set(), []
        if tools and not isinstance(tools, list):
            raise bad("tools: must be a list")
        for i, t in enumerate(tools or []):
            f = self.function(t, f"tools[{i}]")
            if t.get("defer_loading") is True:
                self.hidden.add(f["name"])
            self.add(f)
        if len(self.hidden) == len(self.by):  # nothing would be left at the start: show them all there
            self.hidden = set()
        self.off = set(self.hidden)
        self.later = self.hidden  # not at the start of the prompt

    @staticmethod
    def function(t, where):
        if not isinstance(t, dict):
            raise bad(f"{where}: must be an object")
        if t.get("type") not in (None, "custom"):
            raise bad(f"{where}: Neo does not have Anthropic's tool '{t.get('type')}'; give a tool with name, description and input_schema")
        if not isinstance(t.get("name"), str) or not t["name"]:
            raise bad(f"{where}.name: required")
        sch = t.get("input_schema")
        if not isinstance(sch, dict):
            raise bad(f"{where}.input_schema: required, a JSON schema object")
        f = {"name": t["name"], "parameters": sch}
        if t.get("description"):
            f["description"] = t["description"]
        if t.get("strict") is True:
            f["strict"] = True
        return f

    def add(self, f):
        self.all = [t for t in self.all if t["function"]["name"] != f["name"]] + [{"type": "function", "function": f}]
        self.by[f["name"]] = f

    def offer(self, name, where):
        """The tool may be called from here on; shown() tells the model. Returns its name."""
        if not isinstance(name, str) or name not in self.by:
            raise bad(f"{where}: there is no tool called '{name}' in tools", "tool_reference_unresolved")
        if name in self.hidden and name not in self.told:
            self.told.add(name)
            self.new.append(name)
        self.off.discard(name)
        return name

    def shown(self):
        """The system message that brings the new tools in. Its wording is the one the model acts on most often of those tried (the
        chat template's own words for tools, in a message of its own after the search's result): it calls a found tool as often as one
        that is listed at the start (96 and 95 times in 120), and the prompt before it need not be read again."""
        defs = "\n".join(json.dumps({"type": "function", "function": self.by[n]}, ensure_ascii=False) for n in self.new)
        self.new = []
        return ("# Tools\n\nThese functions were loaded and are part of your tools from now on. When one of them fits the request, call it directly, as you "
                "call the others; do not search for it again.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
                + defs + "\n</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n"
                "<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>")

    def change(self, b, where):
        """Follows a tool_addition or tool_removal block; returns its text, if it has one besides shown()."""
        t = b.get("tool")
        if not isinstance(t, dict) or t.get("type") not in ("tool_reference", "tool_definition"):
            raise bad(f"{where}.tool: must be a tool_reference" + (" or a tool_definition" if b["type"] == "tool_addition" else ""))
        if b["type"] == "tool_removal":
            name = t.get("name")
            if not isinstance(name, str) or name not in self.by:
                raise bad(f"{where}: there is no tool called '{name}' in tools", "tool_reference_unresolved")
            self.off.add(name)
            return f"The function {name} is not available any more. Do not call it."
        if t["type"] == "tool_reference":
            back = t.get("name") in self.off and (t.get("name") not in self.hidden or t.get("name") in self.told)
            name = self.offer(t.get("name"), where)
            return f"The function {name} is available again." if back else ""
        f = self.function(t.get("definition"), f"{where}.tool.definition")
        first = not self.by
        self.add(f)
        self.told.discard(f["name"])
        if first:  # no tool at the start: this one goes there, with the explanation of how tools are called
            self.told.add(f["name"])
        else:
            self.hidden.add(f["name"])
        self.offer(f["name"], where)
        return ""

    def withheld(self):
        """The tools that cannot be called now."""
        return self.off


def _system(m, i, msgs, out, tools):
    """A system message between the turns (mid-conversation system messages): it stays where it is, as a system message of the
    chat template, so that the prompt before it does not change. Returns the effort it sets, or None."""
    where = f"messages[{i}]"
    oc = m.get("output_config") or {}
    if not isinstance(oc, dict):
        raise bad(f"{where}.output_config: must be an object")
    if oc.get("effort") is not None and oc["effort"] not in tuple(EFFORTS):
        raise bad(f"{where}.output_config.effort: '{oc['effort']}' is not one of low, medium, high, xhigh, max")
    clear = m.get("clear_at")
    if clear not in (None, "never", "next_user_message"):
        raise bad(f"{where}.clear_at: must be next_user_message or never")
    c = m.get("content") or ""
    if isinstance(c, list):  # tools given or taken away from here on
        c = [{"type": "text", "text": tools.change(b, f"{where}.content[{j}]")} if isinstance(b, dict) and
             b.get("type") in ("tool_addition", "tool_removal") else b for j, b in enumerate(c)]
        c = [b for b in c if not (isinstance(b, dict) and b.get("type") == "text" and b.get("text") == "")]
    text = _text_blocks(c, "system", where + ".content")
    if tools.new:
        text = "\n\n".join(x for x in (text, tools.shown()) if x)
    if text:
        if not out or all(x["role"] == "system" for x in out):
            raise bad(f"{where}: a system message cannot come first in messages; use the top-level system field")
        if i + 1 < len(msgs) and _has(msgs[i - 1], "tool_use") and _has(msgs[i + 1], "tool_result"):
            raise bad(f"{where}: a system message cannot stand between a tool_use block and its tool_result")
        # for one turn only: it is not shown once a later user message (tool results too) is there
        if clear != "next_user_message" or not any(isinstance(x, dict) and x.get("role") == "user" for x in msgs[i + 1:]):
            out.append({"role": "system", "content": text})
    return EFFORTS.get(oc.get("effort"))


def _has(m, kind):
    c = m.get("content") if isinstance(m, dict) else None
    return isinstance(c, list) and any(isinstance(b, dict) and b.get("type") == kind for b in c)


def effort_of(body):
    """(reasoning_effort for the chat path, whether the answer shows a thinking block: True, False, or "omitted": a block
    without its text)."""
    th = body.get("thinking")
    oc = body.get("output_config") or {}
    if not isinstance(oc, dict):
        raise bad("output_config: must be an object")
    eff = oc.get("effort")
    if eff is not None and eff not in tuple(EFFORTS):
        raise bad(f"output_config.effort: '{eff}' is not one of low, medium, high, xhigh, max")
    eff = EFFORTS.get(eff) if eff else None
    if th is None:  # no thinking unless it is asked for, whatever the effort: that also says how much the model writes
        return "off", False
    if not isinstance(th, dict) or th.get("type") not in ("enabled", "disabled", "adaptive", "between_tools"):
        raise bad("thinking: must be {\"type\": \"enabled\", \"budget_tokens\": N}, {\"type\": \"adaptive\"} or {\"type\": \"disabled\"}")
    show = "omitted" if th.get("display") in ("omitted", "updates") else True
    if th["type"] in ("disabled", "between_tools"):  # between_tools: no thinking before the answer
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
    if isinstance(mt, bool) or not isinstance(mt, int) or mt < 0:
        raise bad("max_tokens: must be a whole number of 0 or more")
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise bad("messages: required, a list with at least one message")
    if body.get("mcp_servers"):
        raise bad("mcp_servers: not supported (Neo does not connect to MCP servers; connect them in the client and give their tools in tools)")
    if body.get("thread"):  # the SDKs' tool runners ask for one first, and go on without it when they get this code
        raise bad("thread: not supported (Neo keeps no conversations for clients; send all messages)", "thread_unsupported_request", unsupported=["thread"])
    if isinstance(body.get("container"), dict) and body["container"].get("skills"):
        raise bad("container.skills: not supported (Neo runs no code)")
    tools = Tools(body.get("tools"))
    out = []
    if body.get("system") is not None:
        s = _text_blocks(body["system"], "system")
        if s:
            out.append({"role": "system", "content": s})
    later = None  # the effort that the last system message with one sets
    for i, m in enumerate(msgs):
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant", "system"):
            raise bad(f"messages[{i}].role: must be user, assistant or system")
        if m["role"] == "system":
            later = _system(m, i, msgs, out, tools) or later
            continue
        if m.get("content") is None:
            raise bad(f"messages[{i}].content: required")
        if m["role"] == "user":
            _user(m, i, out, tools)
        else:
            _assistant(m, i, out)
    if not any(m["role"] != "system" for m in out):
        raise bad("messages: at least one user message with content is needed")
    if out[-1]["role"] == "assistant":
        raise bad("This model does not support assistant message prefill. The conversation must end with a user message.")
    p = {"messages": out, "max_tokens": max(mt, 1), "stream": bool(body.get("stream"))}
    for k in ("temperature", "top_p", "top_k"):
        if body.get(k) is not None:
            p[k] = body[k]
    ss = body.get("stop_sequences")
    if ss is not None:
        if not isinstance(ss, list) or any(not isinstance(x, str) for x in ss):
            raise bad("stop_sequences: must be a list of strings")
        if ss:
            p["stop"] = ss
    if tools.all:
        p["tools"] = tools.all
        p["_later"], p["_withheld"] = tools.later, tools.withheld()
    tc = body.get("tool_choice")
    if tc is not None:
        if not isinstance(tc, dict) or tc.get("type") not in ("auto", "any", "tool", "none"):
            raise bad("tool_choice: must be {\"type\": \"auto\"}, {\"type\": \"any\"}, {\"type\": \"tool\", \"name\": ...} or {\"type\": \"none\"}")
        if tc["type"] in ("any", "tool") and not tools.all:
            raise bad(f"tool_choice: '{tc['type']}' needs tools")
        if tc["type"] == "any" and len(tools.withheld()) == len(tools.by):
            raise bad("tool_choice: 'any' needs a tool, and none is available at the end of messages")
        p["tool_choice"] = {"auto": "auto", "any": "required", "none": "none"}.get(tc["type"]) or \
            {"type": "function", "function": {"name": tc.get("name")}}
        if tc.get("disable_parallel_tool_use") is True:
            p["parallel_tool_calls"] = False
    eff, show = effort_of(body)
    if eff != "off":
        eff = later or eff
    else:  # the prompt's first line says the effort. A conversation may ask with and without thinking in turn (a title, a summary):
        # with the effort of the others in that line, the prompt stays the same up to the reply, which then begins after the thinking
        eff = later or EFFORTS.get((body.get("output_config") or {}).get("effort"), "off")
        p["_no_think"] = True
    if eff is not None:
        p["reasoning_effort"] = eff
    th = body.get("thinking")
    if isinstance(th, dict) and th.get("type") == "enabled" and th.get("budget_tokens") is not None:
        p["thinking_budget"] = th["budget_tokens"]  # the server ends the thinking there (neo_server.think_limit)
    fmt = (body.get("output_config") or {}).get("format") or body.get("output_format")  # its name while it was in beta
    if fmt is not None:
        if not isinstance(fmt, dict) or fmt.get("type") != "json_schema" or not isinstance(fmt.get("schema"), dict):
            raise bad("output_config.format: must be {\"type\": \"json_schema\", \"schema\": {...}}")
        p["response_format"] = {"type": "json_schema", "json_schema": {"name": "output", "schema": fmt["schema"]}}
    if not mt:  # only read the prompt, for a later request that begins alike: nothing of the one token written is given
        show = False
    return p, {"show_thinking": show, "only_read": not mt, "model": body.get("model") if isinstance(body.get("model"), str) else None}


# ---- the answer ------------------------------------------------------------------------------------------------------

def stop_reason(r, finish):
    """(stop_reason, stop_sequence) from the chat path's finish reason."""
    if finish == "tool_calls":
        return "tool_use", None
    if finish == "length":  # before its max_tokens: the context is full
        return "max_tokens" if r["n_gen"] >= r.get("limit", 0) else "model_context_window_exceeded", None
    if r.get("stop_hit") is not None:
        return "stop_sequence", r["stop_hit"]
    return "end_turn", None


def usage(r):
    # at least 1 read: clients take a 0 for "not given" and keep message_start's count, the whole prompt, next to the cache's
    read = max(r["timings"]["prompt_n"], 1)
    u = {"input_tokens": read, "cache_creation_input_tokens": 0, "cache_read_input_tokens": max(0, r["n_prompt"] - read),
         "output_tokens": r["n_gen"]}
    if r.get("n_think") is not None:
        u["output_tokens_details"] = {"thinking_tokens": r["n_think"]}
    return u


def block_of_call(c):
    f = c["function"]
    return {"type": "tool_use", "id": tool_id(c["id"]), "name": f["name"], "input": json.loads(f["arguments"])}


def too_long(n, room):
    """The message of a prompt that does not fit, as Anthropic words it: clients look for these words, and compact the conversation
    (Claude Code, OpenCode and others)."""
    return f"prompt is too long: {n} tokens > {room} maximum"


def message(mid, model, reply, r, finish, opt):
    content = []
    if opt["show_thinking"] and reply.reasoning:
        omit = opt["show_thinking"] == "omitted"
        content.append({"type": "thinking", "thinking": "" if omit else reply.reasoning, "signature": signature(reply.reasoning, omit)})
    if reply.content:
        content.append({"type": "text", "text": reply.content})
    content += [block_of_call(c) for c in reply.calls]
    sr, seq = stop_reason(r, finish)
    if opt.get("only_read"):
        content, sr, seq, r = [], "max_tokens", None, dict(r, n_gen=0, n_think=0)
    return {"id": mid, "type": "message", "role": "assistant", "model": model, "content": content, "stop_reason": sr,
            "stop_sequence": seq, "usage": usage(r)}


class Client(serving.Client):
    """A stream of Anthropic's events: `event:` lines, a ping event to keep it alive, no [DONE]."""
    HELLO, PING, DONE = b"", b'event: ping\ndata: {"type": "ping"}\n\n', b""

    def send(self, obj):
        self.write(b"event: " + obj["type"].encode() + b"\ndata: " + json.dumps(obj).encode() + b"\n\n")

    def cut(self, msg, code="stopping"):
        self.send(error(529, msg))
        self.end()


class Events:
    """The chat path's pieces (Reply's emit) as content blocks: thinking, text and tool_use, each started, filled and
    stopped in order."""

    def __init__(self, client, show, count=False):
        """count: the client asked for a running estimate of the thinking tokens while their text is omitted."""
        self.c, self.show, self.count = client, show, count
        self.told = 0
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
                         "delta": {"type": "signature_delta", "signature": signature(self.thinking, self.show == "omitted")}})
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
                if self.show == "omitted":
                    self.c.send({"type": "content_block_delta", "index": self.index, "delta": {"type": "thinking_delta", "thinking": ""}})
            self.thinking += v[0]
            if self.show == "omitted":
                n = len(self.thinking) // 200 * 50  # about 4 characters a token, in steps of 50
                if self.count and n > self.told:
                    self.c.send({"type": "content_block_delta", "index": self.index,
                                 "delta": {"type": "thinking_delta", "thinking": "", "estimated_tokens": n - self.told}})
                    self.told = n
                return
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


def new_id(kind="msg_"):
    return kind + uuid.uuid4().hex[:24]


def capabilities(vision):
    """What the Messages API here can do, in the Models API's shape: supported true or false at every leaf."""
    yes, no = {"supported": True}, {"supported": False}
    return {"image_input": {"supported": bool(vision)}, "pdf_input": no, "citations": no, "code_execution": no, "batch": no,
            "structured_outputs": yes, "tool_use": yes,
            "thinking": {"supported": True, "types": {"enabled": yes, "adaptive": yes}},
            "effort": {"supported": True, **{e: yes for e in EFFORTS}}}


def models(alias, room=None, vision=False, title=None):
    """GET /v1/models in Anthropic's shape. room: the longest prompt, in tokens."""
    m = {"type": "model", "id": alias, "display_name": title or alias, "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(0)),
         "lifecycle": "active", "max_input_tokens": room, "max_tokens": room, "capabilities": capabilities(vision)}
    return {"data": [m], "has_more": False, "first_id": alias, "last_id": alias}


def model(alias, room=None, vision=False):
    return models(alias, room, vision)["data"][0]
