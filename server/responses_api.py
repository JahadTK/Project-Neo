"""OpenAI's Responses API on top of the chat path: POST /v1/responses (streamed and not), POST /v1/responses/input_tokens,
and GET, DELETE and input_items of a stored response.

A request is turned into the chat request the rest of the server already serves (to_chat), and what the chat path writes
(tool_calls.Reply's emit) into output items and the documented event stream (Events; an answer that is not streamed is
collected by the same code). Nothing here touches the engine.

Reasoning: the model's own reasoning is in the reasoning item's content (reasoning_text), not in a summary, since Neo makes
none. With include ["reasoning.encrypted_content"] the item also carries it as "neo1:" + base64: not encrypted, only in the
form clients return unchanged, so that the next prompt begins with the tokens the card already has.

Custom tools become tools with one text parameter, input; a grammar (lark or regex) is enforced while the input is written
(lark.py, constrain.py). Tools in a namespace are called NAMESPACE.NAME in the prompt.

State: responses with store (on unless the request says false, as documented) are kept in memory only, 64 MB in all
(--responses-mb, 0: none), the oldest given up first; never on the drive. With store: false nothing is kept here. previous_response_id and item_reference read from there.

A tool search that the client runs is a tool like the others, and what it finds joins the tools at the start of the prompt. The
prompt is then read again once; shown only where they were found, the model does not call them (0 to 2 times in 5).

Left out with a line in the log: web search, image generation and OpenAI's own tool search, offered next to tools the client
runs (Codex offers web search by default). The model is not told of them, and the response does not list them. Refused: the other tools that OpenAI runs or defines, background mode, conversations, prompt
templates, moderation, context management, files and audio.
"""
import base64
import collections
import json
import re
import secrets
import threading
import time

import constrain
import lark
import serving
import tool_calls

STORE_MB, STORE_N = 64, 1000
SAFE = (1 << 53) - 1
CARRY = "neo1:"
HOSTED = ("web_search", "image_generation", "tool_search")  # left out when the request has other tools
# fields that would silently do something else than asked: refused when set
REFUSED = {
    "background": "background mode is not supported; send the request with stream: true instead",
    "conversation": "conversations are not stored; send the history as input, or use previous_response_id",
    "prompt": "prompt templates are stored at OpenAI; send their text as instructions or input",
    "moderation": "this server has no moderation model",
    "context_management": "the server does not compact a conversation; summarize it in the client, or use truncation: \"auto\"",
}
PASSED = ("temperature", "top_p", "top_k", "min_p", "seed", "stop", "loop_guard", "draft", "presence_penalty", "frequency_penalty",
          "repetition_penalty", "logit_bias")  # the same in the chat request
OWN = "messages|response_format|reasoning_effort|tool_choice|tools"


class ApiError(Exception):
    def __init__(self, message, param=None, code=None, status=400):
        super().__init__(message)
        self.param, self.code, self.status = param, code, status


def bad(param, msg, code=None):
    return ApiError(f"{param}: {msg}", param, code)


def new_id(kind):
    return f"{kind}_{secrets.token_hex(24)}"  # nobody can guess another's response


# ---- reasoning that clients return -------------------------------------------------------------------------------------

def carry(text):
    return CARRY + base64.b64encode(text.encode("utf-8", "replace")).decode()


def carried(s):
    """The reasoning in an encrypted_content made here, or '' (another server's cannot be read)."""
    if not isinstance(s, str) or not s.startswith(CARRY):
        return ""
    try:
        return base64.b64decode(s[len(CARRY):], validate=True).decode("utf-8")
    except ValueError:
        return ""


# ---- stored responses --------------------------------------------------------------------------------------------------

class Store:
    """Recent responses and the items of their conversations, in memory. Responses of one conversation share their items, so
    each turn adds only what is new."""

    def __init__(self, limit=STORE_MB << 20, count=STORE_N):
        self.limit, self.count = limit, count
        self.lock = threading.Lock()
        self.by_id = collections.OrderedDict()  # id -> (response, items of its input, size of the response)
        self.items = {}  # id(item) -> [item, size, responses that hold it]
        self.named = {}  # an item's id -> item
        self.bytes = 0

    def clear(self):
        """Everything it keeps is given up (./neo forget). Returns how many responses."""
        with self.lock:
            n = len(self.by_id)
            self.by_id.clear()
            self.items.clear()
            self.named.clear()
            self.bytes = 0
            return n

    def has(self, i):
        with self.lock:
            return i in self.by_id

    def resize(self, mb):
        with self.lock:
            self.limit = int(mb * (1 << 20))
            self._trim()

    def _trim(self):
        while self.by_id and (self.bytes > self.limit or len(self.by_id) > self.count):
            self._drop(next(iter(self.by_id)))

    def put(self, response, inputs):
        """False: too large to keep."""
        size = len(json.dumps(response))
        with self.lock:
            if size + sum(len(json.dumps(x)) for x in inputs if id(x) not in self.items) > self.limit // 2:
                return False
            for x in inputs + response["output"]:
                e = self.items.get(id(x))
                if e is None:
                    e = self.items[id(x)] = [x, len(json.dumps(x)), 0]
                    self.bytes += e[1]
                    if x.get("id"):
                        self.named[x["id"]] = x
                e[2] += 1
            self.by_id[response["id"]] = (response, inputs, size)
            self.bytes += size
            self._trim()
            return True

    def _drop(self, rid):
        response, inputs, size = self.by_id.pop(rid)
        self.bytes -= size
        for x in inputs + response["output"]:
            e = self.items[id(x)]
            e[2] -= 1
            if not e[2]:
                del self.items[id(x)]
                self.bytes -= e[1]
                if self.named.get(x.get("id")) is x:
                    del self.named[x["id"]]

    def about(self):
        return ("This server keeps stored responses in memory only: not those with store: false, not over a restart, and the oldest "
                "go first.") if self.limit else "This server keeps no responses (responses_mb = 0)."

    def get(self, rid):
        """(response, items of its input) or None."""
        with self.lock:
            e = self.by_id.get(rid)
            if e:
                self.by_id.move_to_end(rid)
            return e and e[:2]

    def item(self, iid):
        with self.lock:
            return self.named.get(iid)

    def delete(self, rid):
        with self.lock:
            if rid not in self.by_id:
                return False
            self._drop(rid)
            return True


STORE = Store()


# ---- the request: input items to messages ------------------------------------------------------------------------------

def flat(namespace, name):
    """A tool's name in the prompt."""
    return f"{namespace}.{name}" if namespace else name


def _parts(c, where, role):
    """A message's or tool output's content as chat content parts (text and image_url)."""
    if isinstance(c, str):
        return [{"type": "text", "text": c}]
    if not isinstance(c, list):
        raise bad(where, "must be a string or a list of content parts")
    out = []
    for i, b in enumerate(c):
        at = f"{where}[{i}]"
        t = b.get("type") if isinstance(b, dict) else None
        if t in ("input_text", "output_text", "text", "summary_text", "reasoning_text", "refusal"):
            v = b.get("refusal" if t == "refusal" else "text")
            if not isinstance(v, str):
                raise bad(at + ".text", "must be a string")
            out.append({"type": "text", "text": v})
        elif t == "input_image":
            u = b.get("image_url")
            if not isinstance(u, str):
                raise bad(at, "input_image needs an image_url (a base64 data URL); uploaded files (file_id) are not supported")
            if role == "assistant":
                raise bad(at, "images are read in user messages and tool outputs only")
            out.append({"type": "image_url", "image_url": {"url": u}})
        else:
            raise bad(at, f"content of type '{t}' is not supported (input_text, output_text and input_image are)")
    return out


def _joined(parts):
    """Chat content: one string when there is only text."""
    return parts if any(p["type"] != "text" for p in parts) else "".join(p["text"] for p in parts)


class Messages:
    """Input items, one after the other, to chat messages. An answer comes as several items (reasoning, message, calls) and
    is one assistant message again."""

    def __init__(self, tools):
        self.tools = tools
        self.out = []
        self.cur = None     # the assistant message that the next items may belong to
        self.last = None    # what was added to it last: reasoning, text or call
        self.images = []    # of tool outputs: the model reads images in user messages only, so they follow the outputs

    def close(self, outputs=False):
        self.cur = self.last = None
        if self.images and not outputs:
            self.out.append({"role": "user", "content": self.images})
            self.images = []

    def assistant(self, kind):
        # reasoning opens an answer, and two messages without a call between them are two answers
        if self.cur is None or (kind == "reasoning" and self.last != "reasoning") or (kind == "text" == self.last):
            self.close()
            self.cur = {"role": "assistant", "content": ""}
            self.out.append(self.cur)
        self.last = kind
        return self.cur

    def add(self, x, where):
        if not isinstance(x, dict):
            raise bad(where, "must be an object")
        t = x.get("type", "message" if "role" in x else None)
        if t == "message":
            role = x.get("role")
            if role not in ("user", "assistant", "system", "developer"):
                raise bad(where + ".role", f"'{role}' is not one of user, assistant, system, developer")
            c = _joined(_parts(x.get("content"), where + ".content", role))
            if role == "assistant":
                self.assistant("text")["content"] += c
            else:
                self.close()
                self.out.append({"role": role, "content": c})
        elif t == "reasoning":
            text = "".join(p["text"] for p in _parts(x.get("content") or [], where + ".content", "assistant"))
            text = text or carried(x.get("encrypted_content"))
            if text:
                m = self.assistant("reasoning")
                m["reasoning_content"] = m.get("reasoning_content", "") + text
        elif t in ("function_call", "custom_tool_call"):
            if not isinstance(x.get("call_id"), str) or not isinstance(x.get("name"), str):
                raise bad(where, f"a {t} needs a call_id and a name")
            if t == "custom_tool_call":
                args = {"input": x.get("input") if isinstance(x.get("input"), str) else ""}
            else:
                try:
                    args = json.loads(x.get("arguments") or "{}")
                except (TypeError, ValueError, RecursionError):
                    args = None
                if not isinstance(args, dict):  # written by another model: shown as it is
                    args = {"arguments": x.get("arguments")}
            self.assistant("call").setdefault("tool_calls", []).append(
                {"id": x["call_id"], "type": "function", "function": {"name": flat(x.get("namespace"), x["name"]), "arguments": args}})
        elif t in ("function_call_output", "custom_tool_call_output"):
            parts = _parts(x.get("output"), where + ".output", "tool")
            imgs = [p for p in parts if p["type"] != "text"]
            self.close(outputs=True)
            if imgs:
                self.images += [{"type": "text", "text": f"(the image{'s' if len(imgs) > 1 else ''} returned by tool call "
                                                         f"{x.get('call_id')}:)"}] + imgs
            self.out.append({"role": "tool", "tool_call_id": x.get("call_id"), "content": "".join(
                p["text"] for p in parts if p["type"] == "text")})
        elif t == "tool_search_call" and isinstance(x.get("call_id"), str):
            a = x.get("arguments")
            self.assistant("call").setdefault("tool_calls", []).append({"id": x["call_id"], "type": "function", "function": {
                "name": "tool_search", "arguments": a if isinstance(a, dict) else {"arguments": a}}})
        elif t == "tool_search_output" and isinstance(x.get("call_id"), str):
            self.close(outputs=True)
            self.out.append({"role": "tool", "tool_call_id": x["call_id"], "content": self.tools.found(x.get("tools"), where + ".tools")})
        elif t in ("web_search_call", "tool_search_call", "tool_search_output", "configuration_update"):
            pass  # made by another server: no text in them that the model could read
        elif t == "additional_tools":
            pass  # read with the request's tools
        else:
            raise bad(where, f"items of type '{t}' are not supported")


def read_input(body, store):
    """(the items of the conversation, how many of them an earlier response brought)"""
    inp = body.get("input")
    if isinstance(inp, str):
        inp = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": inp}]}]
    elif inp is None:
        inp = []
    elif not isinstance(inp, list):
        raise bad("input", "must be a string or a list of items")
    items = []
    prev = body.get("previous_response_id")
    if prev is not None:
        e = store.get(prev) if isinstance(prev, str) else None
        if e is None:
            raise ApiError(f"Previous response with id '{prev}' not found. {store.about()} Send the whole conversation as input instead.", "previous_response_id", "previous_response_not_found")
        items = e[1] + e[0]["output"]
    n = len(items)
    for i, x in enumerate(inp):
        if isinstance(x, dict) and (x.get("type") == "item_reference" or set(x) == {"id"}):
            y = store.item(x.get("id")) if isinstance(x.get("id"), str) else None
            if y is None:
                raise ApiError(f"Item with id '{x.get('id')}' not found. Items are kept in memory only, and not with store: "
                               "false; send the item itself.", f"input[{i}]", "item_not_found")
            x = y
        items.append(x)
    if not items:
        raise bad("input", "required: text or a list with at least one item")
    return items, n


def tidy(s):
    """A schema without the bounds that only say "a safe integer" (zod writes them for every int())."""
    if isinstance(s, list):
        return [tidy(x) for x in s]
    if not isinstance(s, dict):
        return s
    return {k: tidy(v) for k, v in s.items() if not (k in ("minimum", "maximum") and v in (-SAFE, SAFE))}


# ---- the request: tools ------------------------------------------------------------------------------------------------

class Tools:
    """The request's tools. chat: as the prompt shows them at its start; table: name in the prompt -> (kind, namespace, name);
    run: as the chat path checks and constrains calls; echo: as the response lists them."""

    def __init__(self, tools, where="tools", at=0):
        self.chat, self.run, self.echo, self.table, self.left_out, self.hidden = [], [], [], {}, [], {}
        self.at = at  # tools before these, so that two grammars' rules never share a name
        if tools is None:
            tools = []
        if not isinstance(tools, list):
            raise bad(where, "must be a list")
        self.search = any(isinstance(t, dict) and t.get("type") == "tool_search" and t.get("execution") == "client" for t in tools)
        for i, t in enumerate(tools):
            self.add(t, f"tools[{i}]")
        if self.left_out and not self.chat:
            raise bad("tools", f"'{self.left_out[0]}' runs on OpenAI's servers, and this server has nothing like it; give "
                               "function or custom tools that the client runs", "unsupported_tool")

    def add(self, t, at):
        kind = t.get("type") if isinstance(t, dict) else None
        if kind in ("function", "custom"):
            self.echo.append(self._tool(t, at, None, None))
        elif kind == "namespace":
            ns = t.get("name")
            if not isinstance(ns, str) or not ns or not isinstance(t.get("tools"), list):
                raise bad(at, "a namespace needs a name and tools")
            about, subs = t.get("description"), []
            for j, s in enumerate(t["tools"]):
                if not isinstance(s, dict) or s.get("type") not in ("function", "custom"):
                    raise bad(f"{at}.tools[{j}]", "must be a function or custom tool")
                subs.append(self._tool(s, f"{at}.tools[{j}]", ns, about if j == 0 else None))
            self.echo.append(dict(t, tools=subs))
        elif kind == "tool_search" and t.get("execution") == "client":
            self._tool(dict(t, type="function", name="tool_search", strict=False), at, None, None)
            self.table["tool_search"] = (kind, None, kind)
            self.echo.append(t)
        elif isinstance(kind, str) and kind.startswith(HOSTED):
            self.left_out.append(kind)
        else:
            raise bad(at, f"tools of type '{kind}' are not supported; the client can offer the same as a function or custom tool",
                      "unsupported_tool")

    def _tool(self, t, at, ns, about):
        name = t.get("name")
        if not isinstance(name, str) or not name or re.search(r"[<>\s]", flat(ns, name)):
            raise bad(at + ".name", "required, without spaces or angle brackets")
        full = flat(ns, name)
        if full in self.table:
            raise bad(at + ".name", f"there are two tools called '{full}'")
        text = t.get("description") or ""
        if not isinstance(text, str):
            raise bad(at + ".description", "must be a string")
        if about:
            text = f"{text}\n\n(About all {ns} tools: {about})".lstrip()
        self.table[full] = (t["type"], ns, name)
        f = {"name": full}
        if t["type"] == "function":
            sch = t.get("parameters")
            if sch is None:
                sch = {"type": "object", "properties": {}}
            if not isinstance(sch, dict):
                raise bad(at + ".parameters", "must be a JSON schema object")
            f.update({"description": text} if text else {}, parameters=sch)
            strict = t.get("strict")
            run = dict(f, strict=True, parameters=tidy(sch))
            if strict is None:  # as documented: strict if the schema is made for it, otherwise not
                props = sch.get("properties")
                strict = isinstance(props, dict) and sch.get("additionalProperties") is False and set(props) == set(sch.get("required") or [])
                if strict:
                    try:
                        constrain.tool_grammar([{"function": run}])
                    except constrain.SchemaError:
                        strict = False
            run = run if strict else f
            echo = dict(t, strict=bool(strict))
        else:
            fmt = t.get("format") or {"type": "text"}
            if not isinstance(fmt, dict) or fmt.get("type") not in ("text", "grammar"):
                raise bad(at + ".format", "must be {\"type\": \"text\"} or {\"type\": \"grammar\", \"syntax\", \"definition\"}")
            text += "\n\nIts input is free text, not JSON: write it as it is in the parameter input."
            grammar = None
            if fmt["type"] == "grammar":
                try:
                    grammar = lark.grammar(fmt, at + ".format", f"u{self.at + len(self.table)}x")
                except constrain.SchemaError as e:
                    raise ApiError(str(e), at + ".format", "invalid_grammar")
                kind = "Lark grammar" if fmt["syntax"] == "lark" else "regular expression"
                text += f" The input must match this {kind}:\n{fmt['definition'].strip()}"
            f.update(description=text.lstrip(), parameters={"type": "object", "properties": {"input": {"type": "string"}},
                                                            "required": ["input"]})
            run = dict(f, strict=True, **({"grammar": {"input": grammar}} if grammar else {}))
            echo = dict(t, format=fmt)
        if self.search and t.get("defer_loading"):  # shown when a search finds it
            self.hidden[full] = {"type": "function", "function": f}
        else:
            self.chat.append({"type": "function", "function": f})
        self.run.append({"type": "function", "function": run})
        return echo

    def found(self, tools, where):
        """Adds the tools a search brought; returns the text of its result."""
        if not isinstance(tools, list):
            raise bad(where, "must be a list")
        new = Tools([], at=len(self.table))
        for i, t in enumerate(tools):
            new.add(t, f"{where}[{i}]")
        for c, r in zip(new.chat, new.run):
            name = c["function"]["name"]
            if name in self.hidden:
                self.chat.append(self.hidden.pop(name))
            elif name not in self.table:
                self.table[name] = new.table[name]
                self.chat.append(c)
                self.run.append(r)
        names = ", ".join(c["function"]["name"] for c in new.chat)
        return f"Found, and now among your tools: {names}" if names else "No tools found."

    def find(self, t, where):
        """The prompt's name of the tool a tool_choice names."""
        if isinstance(t, dict):
            for full, (kind, ns, name) in self.table.items():
                if kind == t.get("type") and name == t.get("name") and t.get("namespace") in (None, ns):
                    return full
        raise bad(where, f"there is no such tool in tools: {json.dumps(t)[:200]}")

    def choice(self, c):
        """(tool_choice of the chat request, the only tools that may be called or None)"""
        if c is None or c in ("auto", "none", "required"):
            if c == "required" and not self.chat:
                raise bad("tool_choice", "'required' needs tools")
            return c or "auto", None
        t = c.get("type") if isinstance(c, dict) else None
        if t in ("function", "custom"):
            return {"type": "function", "function": {"name": self.find(c, "tool_choice")}}, None
        if t == "allowed_tools":
            if c.get("mode") not in ("auto", "required") or not isinstance(c.get("tools"), list):
                raise bad("tool_choice", "allowed_tools needs mode (auto or required) and tools")
            names = [self.find(x, f"tool_choice.tools[{i}]") for i, x in enumerate(c["tools"])
                     if not (isinstance(x, dict) and x.get("type") in self.left_out)]
            if not names:
                raise bad("tool_choice", "allowed_tools names no tool that this server can offer")
            return c["mode"], names
        raise bad("tool_choice", "must be auto, none, required, or name a function, custom or allowed_tools choice; "
                                 f"{json.dumps(c)[:100]} is not supported")


# ---- the request -------------------------------------------------------------------------------------------------------

def to_chat(body, store=STORE):
    """(the chat request, what the answer needs to know). Raises ApiError."""
    for k, why in REFUSED.items():
        if body.get(k):
            raise ApiError(f"{k}: {why}", k, "unsupported_parameter")
    if isinstance(body.get("prompt_cache_options"), dict) and body["prompt_cache_options"].get("prewarm"):
        raise bad("prompt_cache_options.prewarm", "not supported", "unsupported_parameter")
    items, n_old = read_input(body, store)
    more = [y for x in items if isinstance(x, dict) and x.get("type") == "additional_tools" for y in x.get("tools") or []]
    tools = Tools(list(body.get("tools") or []) + more if more and isinstance(body.get("tools") or [], list) else body.get("tools"))
    m = Messages(tools)
    ins = body.get("instructions")
    if ins is not None and not isinstance(ins, str):
        raise bad("instructions", "must be a string")
    if ins:
        m.out.append({"role": "system", "content": ins})
    for i, x in enumerate(items):
        m.add(x, f"input[{i - n_old}]" if i >= n_old else "previous_response_id")
    m.close()
    choice, only = tools.choice(body.get("tool_choice"))
    p = {"messages": m.out, "stream": bool(body.get("stream"))}
    p.update({k: body[k] for k in PASSED if body.get(k) is not None})
    n = body.get("max_output_tokens")
    if n is not None:
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise bad("max_output_tokens", "must be a whole number of 1 or more")
        p["max_tokens"] = n
    if tools.chat:
        p["tools"] = tools.chat
        p["tool_choice"] = choice
        if body.get("parallel_tool_calls") is False:
            p["parallel_tool_calls"] = False
    r = body.get("reasoning")
    if r is not None:
        if not isinstance(r, dict):
            raise bad("reasoning", "must be an object")
        if r.get("effort") is not None:
            p["reasoning_effort"] = "xhigh" if r["effort"] == "ultra" else r["effort"]
            if not isinstance(r["effort"], str):
                raise bad("reasoning.effort", "must be one of none, minimal, low, medium, high, xhigh, max")
    text = body.get("text")
    if text is not None and not isinstance(text, dict):
        raise bad("text", "must be an object")
    fmt = (text or {}).get("format") or {"type": "text"}
    if not isinstance(fmt, dict) or fmt.get("type") not in ("text", "json_object", "json_schema"):
        raise bad("text.format", "type must be text, json_object or json_schema")
    if fmt["type"] == "json_schema":
        if not isinstance(fmt.get("schema"), dict):
            raise bad("text.format.schema", "required, a JSON schema object")
        p["response_format"] = {"type": "json_schema", "json_schema": {"name": fmt.get("name") or "output", "schema": tidy(fmt["schema"])}}
    elif fmt["type"] == "json_object":
        p["response_format"] = {"type": "json_object"}
    inc = body.get("include") or []
    if not isinstance(inc, list):
        raise bad("include", "must be a list")
    if "message.output_text.logprobs" in inc or body.get("top_logprobs"):
        p.update(logprobs=True, top_logprobs=body.get("top_logprobs") or 0)
    if body.get("truncation") not in (None, "auto", "disabled"):
        raise bad("truncation", "must be auto or disabled")
    meta = body.get("metadata")
    if meta is not None and not isinstance(meta, dict):
        raise bad("metadata", "must be an object")
    return p, {"items": items, "tools": tools, "only": only, "carry": "reasoning.encrypted_content" in inc,
               "store": body.get("store") is not False, "format": fmt}


def ours(msg):
    """The chat path's message with this API's field names."""
    msg = re.sub(r"^messages(\[\d+\])?(\.content\[\d+\])?", "input", msg)
    msg = msg.replace("reasoning_effort:", "reasoning.effort:", 1)
    return re.sub(r"^response_format\b", "text.format", msg)


# ---- the answer --------------------------------------------------------------------------------------------------------

def skeleton(body, o, model, effort, defaults):
    """The response object while it is in progress."""
    return {
        "id": new_id("resp"), "object": "response", "created_at": int(time.time()), "status": "in_progress", "background": False,
        "completed_at": None, "error": None, "incomplete_details": None, "instructions": body.get("instructions"),
        "max_output_tokens": body.get("max_output_tokens"), "max_tool_calls": body.get("max_tool_calls"), "model": model, "output": [],
        "parallel_tool_calls": body.get("parallel_tool_calls") is not False, "previous_response_id": body.get("previous_response_id"),
        "prompt_cache_key": body.get("prompt_cache_key"),
        "reasoning": {"effort": effort, "summary": None},  # no summary is made, so none is claimed
        "safety_identifier": body.get("safety_identifier"), "service_tier": "default", "store": o["store"] and STORE.limit > 0,
        "temperature": defaults["temp"] if body.get("temperature") is None else body["temperature"], "text": {"format": o["format"]},
        "tool_choice": body.get("tool_choice") or "auto", "tools": o["tools"].echo, "top_logprobs": body.get("top_logprobs") or 0,
        "top_p": defaults["top_p"] if body.get("top_p") is None else body["top_p"], "truncation": body.get("truncation") or "disabled",
        "usage": None, "user": body.get("user"), "metadata": body.get("metadata") or {}}


class Client(serving.Client):
    """A stream of the API's events. Its sign of life is an event too (Events.alive): clients that count events, Codex among
    them, do not see comments."""
    HELLO, PING, DONE = b"", b": waiting\n\n", b""
    alive = None
    failed = None  # Events.fail

    def cut(self, msg, code="stopping"):
        if self.failed:
            self.failed("server_error", msg)
        self.end()

    def __enter__(self):
        # the prompt tokens reported include earlier reasoning; Codex would add its own estimate of it otherwise
        h, end = self.h, self.h.end_headers

        def headers():
            h.send_header("X-Reasoning-Included", "true")
            end()
        h.end_headers = headers
        try:
            return super().__enter__()
        finally:
            del h.end_headers

    def write(self, data):
        if data is self.PING:
            return self.alive() if self.alive else None
        return super().write(data)

    def send(self, obj):
        self.write(b"event: " + obj["type"].encode() + b"\ndata: " + json.dumps(obj).encode() + b"\n\n")


class Events:
    """The chat path's pieces (Reply's emit) as output items, and with a client as events."""

    def __init__(self, response, table, keep, client=None, lp=None):
        self.r, self.table, self.keep, self.c, self.lp = response, table, keep, client, lp
        self.lock = threading.RLock()  # a sign of life comes from another thread
        self.seq = 0
        self.item = self.text = None  # the item being written
        self.over = False
        if client is not None:
            client.alive, client.failed = self.alive, self.fail

    def send(self, kind, **kw):
        if self.c is None:
            return
        with self.lock:
            self.c.send({"type": "response." + kind, **kw, "sequence_number": self.seq})
            self.seq += 1

    def start(self):
        self.send("created", response=self.r)
        self.send("in_progress", response=self.r)

    def alive(self):
        with self.lock:
            if self.seq and not self.over:
                self.send("in_progress", response=dict(self.r, output=[]))

    def where(self, **kw):
        return dict(item_id=self.item["id"], output_index=len(self.r["output"]), **kw)

    def open(self, kind):
        if self.item is not None and self.item["type"] == kind:
            return
        self.close()
        self.text = []
        if kind == "reasoning":
            self.item = {"id": new_id("rs"), "type": "reasoning", "summary": [], "content": [], "status": "in_progress"}
        else:
            self.item = {"id": new_id("msg"), "type": "message", "role": "assistant", "content": [], "status": "in_progress"}
            self.probs = []
        self.send("output_item.added", output_index=len(self.r["output"]), item=self.item)
        self.send("content_part.added", **self.where(content_index=0, part=self.part("")))

    def part(self, text, probs=()):
        if self.item["type"] == "reasoning":
            return {"type": "reasoning_text", "text": text}
        return {"type": "output_text", "text": text, "annotations": [], "logprobs": list(probs)}

    def close(self, status="completed"):
        if self.item is None:
            return
        text = "".join(self.text)
        if self.item["type"] == "reasoning":
            self.send("reasoning_text.done", **self.where(content_index=0, text=text))
            part = self.part(text)
        else:
            self.probs += self.take()
            self.send("output_text.done", **self.where(content_index=0, text=text, logprobs=self.probs))
            part = self.part(text, self.probs)
        self.send("content_part.done", **self.where(content_index=0, part=part))
        item = dict(self.item, content=[part], status=status)
        if part["type"] == "reasoning_text" and self.keep:
            item["encrypted_content"] = carry(text)
        self.done(item)

    def done(self, item):
        self.send("output_item.done", output_index=len(self.r["output"]), item=item)
        self.r["output"].append(item)
        self.item = None

    def take(self):
        return self.lp.take("content") if self.lp is not None else []

    def emit(self, kind, *v):
        if kind == "call":
            return self.call(v[1])
        if not v[0]:
            return
        self.open("reasoning" if kind == "reasoning" else "message")
        self.text.append(v[0])
        if kind == "reasoning":
            self.send("reasoning_text.delta", **self.where(content_index=0, delta=v[0]))
        else:
            probs = self.take()
            self.probs += probs
            self.send("output_text.delta", **self.where(content_index=0, delta=v[0], logprobs=probs))

    def call(self, c):
        """A tool call, which the chat path gives as a whole."""
        self.close()
        self.take()  # the log-probabilities of a call's tokens belong to no text
        f = c["function"]
        kind, ns, name = self.table[f["name"]]
        if kind == "tool_search":
            self.item = {"id": new_id("tsc"), "type": "tool_search_call", "call_id": c["id"], "execution": "client",
                         "arguments": json.loads(f["arguments"]), "status": "completed"}
            self.send("output_item.added", output_index=len(self.r["output"]), item=dict(self.item, status="in_progress"))
            return self.done(self.item)
        custom = kind == "custom"
        field = "input" if custom else "arguments"
        text = json.loads(f["arguments"]).get("input", "") if custom else f["arguments"]
        if not isinstance(text, str):
            text = json.dumps(text, ensure_ascii=False)
        done = {"id": new_id("ctc" if custom else "fc"), "type": "custom_tool_call" if custom else "function_call", "call_id": c["id"],
                "name": name, field: text, "status": "completed"}
        if ns:
            done["namespace"] = ns
        self.item = done
        self.send("output_item.added", output_index=len(self.r["output"]), item=dict(done, status="in_progress", **{field: ""}))
        ev = "custom_tool_call_input" if custom else "function_call_arguments"
        self.send(ev + ".delta", **self.where(delta=text))
        self.send(ev + ".done", **self.where(**{field: text}, **({} if custom else {"name": name})))
        self.done(done)

    def finish(self, finish, usage, items=None):
        """The end: completed, or incomplete when the answer was cut off. items: the input, if the response is to be stored."""
        cut = {"length": "max_output_tokens", "loop": "loop"}.get(finish)
        self.close("incomplete" if cut else "completed")
        self.r.update(status="incomplete" if cut else "completed", usage=usage, completed_at=None if cut else int(time.time()),
                      incomplete_details={"reason": cut} if cut else None)
        if items is not None:  # before the client hears of the end, so that its next request finds it
            self.r["store"] = STORE.put(self.r, items)
        self.end(self.r["status"])

    def fail(self, code, msg):
        self.r.update(status="failed", error={"code": code, "message": msg})
        self.end("failed")

    def end(self, how):
        with self.lock:
            self.send(how, response=self.r)
            self.over = True


def usage(r, n_think):
    n, read = r["n_prompt"], r["timings"]["prompt_n"]
    return {"input_tokens": n, "input_tokens_details": {"cached_tokens": max(0, n - read), "cache_write_tokens": 0},
            "output_tokens": r["n_gen"], "output_tokens_details": {"reasoning_tokens": min(n_think, r["n_gen"])},
            "total_tokens": n + r["n_gen"]}


# ---- the endpoints -----------------------------------------------------------------------------------------------------

def serve(S, h, path, body=None):
    """One request for /v1/responses...; S: the server module, h: its request handler, body: a POST's JSON object."""
    parts = path.split("responses", 1)[1].strip("/").split("/")
    rid, sub = parts[0], "/".join(parts[1:])
    how = h.command
    try:
        if how == "POST" and not rid:
            return create(S, h, body)
        if how == "POST" and rid == "input_tokens" and not sub:
            p, _ = to_chat(body)
            loaded(S, count=True)
            return h._json(200, {"object": "response.input_tokens", "input_tokens": len(S.chat_prompt(p)[0])})
        if how == "POST" and rid == "compact" and not sub:
            raise ApiError("This server does not compact conversations: ask for a summary with a normal request, and go on from it.",
                           code="not_supported", status=404)
        if how == "POST" and sub == "cancel":
            raise ApiError("Only background responses can be cancelled, and this server has none: close the connection to stop "
                           "an answer.", code="not_supported")
        if how == "GET" and not rid:
            if "websocket" in (h.headers.get("Upgrade") or "").lower():
                raise ApiError("This server has no WebSocket transport; use HTTP (POST /v1/responses).", code="not_supported", status=426)
            raise ApiError("Use POST /v1/responses.", code="not_found", status=404)
        if how in ("GET", "DELETE") and sub in ("", "input_items"):
            e = STORE.get(rid)
            if e is None:
                raise ApiError(f"Response with id '{rid}' not found. {STORE.about()}", code="not_found", status=404)
            if how == "DELETE" and not sub:
                STORE.delete(rid)
                return h._json(200, {"id": rid, "object": "response", "deleted": True})
            q = dict(x.split("=", 1) for x in h.path.partition("?")[2].split("&") if "=" in x)
            if how == "GET" and not sub:
                if q.get("stream") == "true":
                    raise ApiError("A stored response cannot be streamed again; read it without stream.", "stream", "not_supported")
                return h._json(200, e[0])
            if how == "GET":
                return h._json(200, input_items(e[1], q))
        raise ApiError(f"There is nothing at {how} {path}.", code="not_found", status=404)
    except ApiError as e:
        return fail(h, e.status, str(e), e.code, e.param)
    except S.RequestError as e:
        msg = str(e)
        if e.code == "context_length_exceeded":  # the words clients look for
            msg = "Your input exceeds the context window of this model: " + msg
        msg = ours(msg)
        return fail(h, 400, msg, e.code, "input" if e.code == "context_length_exceeded" else (re.match(r"[a-z_.]+(?=:)", msg) or [None])[0])


def fail(h, status, msg, code=None, param=None):
    h.log_message("%d: %s", status, msg)
    return h._json(status, serving.error(msg, "server_error" if status >= 500 else "invalid_request_error", code, param))


def loaded(S, count=False):
    """count: only tokens are counted, which needs no card and loads none."""
    if not (S.can_count() if count and hasattr(S, "can_count") else S.for_request() if hasattr(S, "for_request") else S.ready()):
        msg, code = S.not_ready() if hasattr(S, "not_ready") else ("The model is still loading; try again in a moment.", "model_loading")
        raise ApiError(msg, code=code, status=503)
    if S.POOL.closed:
        raise ApiError("The server is stopping.", code="stopping", status=503)


def input_items(items, q):
    """The list of a stored response's input items, newest first unless order=asc."""
    data = [dict(x, type=x.get("type", "message"), id=x.get("id") or f"item_{i}") for i, x in enumerate(items)]
    if q.get("order", "desc") != "asc":
        data.reverse()
    at = next((i + 1 for i, x in enumerate(data) if x["id"] == q.get("after")), 0)
    n = min(max(int(q["limit"]), 1), 100) if q.get("limit", "").isdigit() else 20
    page = data[at:at + n]
    return {"object": "list", "data": page, "first_id": page[0]["id"] if page else None, "last_id": page[-1]["id"] if page else None,
            "has_more": at + n < len(data)}


def prompt(S, p, auto):
    """chat_prompt's result. auto (truncation): the oldest turns are left out until the prompt fits, with room for an answer."""
    got = S.chat_prompt(p)
    n_ctx = S.context_length()
    if not auto or len(got[0]) <= n_ctx - S.CTX_RESERVE - 1:
        return got
    room = n_ctx - S.CTX_RESERVE - min(p.get("max_tokens") or 4096, n_ctx // 4)
    msgs = p["messages"]
    head = next((i for i, m in enumerate(msgs) if m["role"] not in ("system", "developer")), len(msgs))
    cuts = [i for i, m in enumerate(msgs) if i > head and m["role"] == "user"]  # a turn goes as a whole
    lo, hi = 0, len(cuts)  # the fewest turns whose loss is enough, by halves
    while lo < hi:
        mid = (lo + hi) // 2
        got = S.chat_prompt(dict(p, messages=msgs[:head] + msgs[cuts[mid]:]))
        lo, hi = (lo, mid) if len(got[0]) <= room else (mid + 1, hi)
    if cuts:
        p["messages"] = msgs[:head] + msgs[cuts[min(lo, len(cuts) - 1)]:]
    return S.chat_prompt(p)


def create(S, h, body):
    p, o = to_chat(body)
    loaded(S)
    S.check_fields(p)
    ids, p["_in_think"], tools, choice = prompt(S, p, body.get("truncation") == "auto")
    key = S.conversation_key(ids, p.get("_sys_end") or 0, h.headers.get("X-Conversation-Id"))
    S.check_length(ids, S.context_length())
    S.loop_settings(p)
    if o["tools"].left_out:
        h.log_message("left out tools this server does not have: %s", ", ".join(o["tools"].left_out))
    if tools:  # from here on: how calls are checked and constrained, which the prompt does not show
        tools = o["tools"].run
        if o["only"]:
            tools = [{"type": "function", "function": dict(t["function"], only=True)} for t in tools if t["function"]["name"] in o["only"]]
        p["tools"], p["_marks"] = tools, S.MARKS
    one = p.get("parallel_tool_calls") is False
    forced = choice == "required" or isinstance(choice, dict)
    names = [t["function"]["name"] for t in tools] if forced else []
    if isinstance(choice, dict):
        names = [choice["name"]]
        one = one or not choice.get("more")
    k = S.logprob_k(p, True)
    p["_lp"] = S.logprobs.Collector(k, S.TOKENS, S.THINK_END) if k is not None else None
    effort = (body.get("reasoning") or {}).get("effort") or {"off": "none"}.get(S.ARGS.reasoning_effort, S.ARGS.reasoning_effort)
    model = body["model"] if isinstance(body.get("model"), str) else S.ARGS.alias
    stream = p["stream"]
    client = Client(h, True) if stream else serving.Client(h, False)
    ev = Events(skeleton(body, o, model, effort, S.DEFAULTS), o["tools"].table, o["carry"], client if stream else None, p["_lp"])
    reply = tool_calls.Reply(tools, ev.emit, one)
    p["_constraint"] = S.constraint_for(p, p["_in_think"], tools, choice)
    mon = S.MON.begin(key, len(ids), len({t for t in ids if t >= S.VOCAB_N})) if S.MON is not None else None
    p["_mon"] = mon
    result = {}
    try:
        with client:
            ev.start()  # before the queue: signs of life may follow while it waits
            with S.POOL.turn(key or "", client, ids) as worker:
                try:
                    r = S.forced_call(ids, p, reply, client, names, worker) if forced else S.generate(ids, p, reply.text, client, worker)
                    result["r"] = r
                    if r["finish"] == "length" and reply.parser and reply.parser.buf.startswith(tool_calls.OPEN):
                        finish = "length"  # a call was cut off: it is left out, not given as text
                        if reply.calls:
                            tool_calls.HISTORY.add(reply)
                    else:
                        finish = reply.finish(r["finish"])
                    if forced and not reply.calls and finish != "length":
                        raise S.EngineError("tool_choice asked for a tool call, but the model did not write a valid one")
                except (serving.Gone, serving.Stopping):
                    raise
                except Exception as e:  # noqa
                    if not stream:
                        raise
                    import traceback
                    traceback.print_exc()  # the stream has begun: the error goes into it
                    ev.fail(e.code if isinstance(e, S.RequestError) else "invalid_image" if isinstance(e, S.images.ImageError)
                            else "server_error", ours(str(e)))
                    return client.end()
                think = 0
                if p["_in_think"]:  # a forced call's reasoning is a part of its own, whose end is not among the ids
                    think = r["ids"].index(S.THINK_END) if S.THINK_END in r["ids"] else \
                        len(S.TOK.encode(reply.reasoning, add_special_tokens=False).ids) if forced else r["n_gen"]
                ev.finish(finish, usage(r, think), o["items"] if o["store"] else None)
                if stream:
                    return client.end()
        return h._json(200, ev.r)
    except BaseException as e:
        result["error"] = e
        raise
    finally:
        S.free_constraint(p)
        if mon is not None:
            S.MON.end(mon, result.get("r"), result.get("error"))
