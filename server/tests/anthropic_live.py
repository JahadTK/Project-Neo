"""The Anthropic Messages API against a running server, with Anthropic's own Python SDK (pip install anthropic; for this
test only, the server does not use it).

    python3 server/tests/anthropic_live.py http://127.0.0.1:8094 [API_KEY]

Start the server with images on (--mmproj) for the image test, and with an API key for the key tests. Plain text,
streaming (get_final_message() must equal the same request unstreamed), a tool loop, parallel calls, tool_choice,
an image, thinking on and off, stop sequences, max_tokens, count_tokens, the model list, a bad key, malformed requests."""
import base64
import json
import struct
import sys
import urllib.error
import urllib.request
import zlib

import anthropic

URL = sys.argv[1]
KEY = sys.argv[2] if len(sys.argv) > 2 else "none"
C = anthropic.Anthropic(base_url=URL, api_key=KEY, max_retries=0, timeout=900)
M = "neo"
GREEDY = {"temperature": 0}  # the SDK no longer has the field; Neo still reads it
bad = 0
TOOLS = [{"name": "get_weather", "description": "The current weather in a city.",
          "input_schema": {"type": "object", "properties": {"city": {"type": "string", "description": "The city"}}, "required": ["city"]}}]


def ok(cond, name, detail=""):
    global bad
    bad += not cond
    print(("ok    " if cond else "FAIL  ") + name + (f"   {detail}" if detail != "" else ""), flush=True)


def dump(m):
    """The parts of a Message two runs of the same request must share."""
    d = m.model_dump()
    for b in d["content"]:
        if b["type"] == "tool_use":
            b.pop("id")
        b.pop("citations", None)
        b.pop("caller", None)
    return {"content": d["content"], "stop_reason": d["stop_reason"], "stop_sequence": d["stop_sequence"],
            "output_tokens": d["usage"]["output_tokens"]}


def png(w, h, rgb):
    """A plain PNG of one colour, made here."""
    raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))

    def chunk(t, data):
        return struct.pack(">I", len(data)) + t + data + struct.pack(">I", zlib.crc32(t + data) & 0xffffffff)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def raw(path, body, head=None):
    h = {"Content-Type": "application/json", "x-api-key": KEY, "anthropic-version": "2023-06-01"}
    h.update(head or {})
    req = urllib.request.Request(URL + path, json.dumps(body).encode() if body is not None else None, h)
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def main():
    plain = dict(model=M, max_tokens=200, extra_body=GREEDY, thinking={"type": "disabled"},
                 messages=[{"role": "user", "content": "Name three colours of the rainbow, comma-separated."}])
    m = C.messages.create(**plain)
    ok(m.type == "message" and m.role == "assistant" and m.id.startswith("msg_"), "a Message", m.id)
    ok([b.type for b in m.content] == ["text"] and m.content[0].text.strip(), "one text block", m.content[0].text[:60])
    ok(m.stop_reason == "end_turn" and m.usage.output_tokens > 0 and m.usage.input_tokens + m.usage.cache_read_input_tokens > 0,
       "end_turn and usage", m.usage)
    with C.messages.stream(**plain) as s:
        texts = "".join(s.text_stream)
        f = s.get_final_message()
    ok(texts == m.content[0].text, "the streamed text equals the text")
    ok(dump(f) == dump(m), "get_final_message() equals the unstreamed message")
    ok(f.usage.input_tokens + f.usage.cache_read_input_tokens == m.usage.input_tokens + m.usage.cache_read_input_tokens,
       "the same prompt in both (read + reused)", (f.usage.input_tokens, f.usage.cache_read_input_tokens))
    # thinking on: a thinking block with a signature, streamed and not alike
    think = dict(plain, max_tokens=1500, thinking={"type": "adaptive"}, output_config={"effort": "low"},
                 messages=[{"role": "user", "content": "What is 17 * 23? Answer with the number."}])
    m = C.messages.create(**think)
    kinds = [b.type for b in m.content]
    ok(kinds[0] == "thinking" and m.content[0].thinking and m.content[0].signature and "text" in kinds, "thinking on: a thinking block first", kinds)
    ok("391" in m.content[-1].text, "and the answer", m.content[-1].text[:40])
    with C.messages.stream(**think) as s:
        f = s.get_final_message()
    ok(dump(f) == dump(m), "thinking on: get_final_message() equals the unstreamed message")
    # thinking off and without the field
    m = C.messages.create(**dict(think, thinking={"type": "disabled"}))
    ok("thinking" not in [b.type for b in m.content], "thinking disabled: no thinking block")
    # the thinking block sent back in the history
    m2 = C.messages.create(**dict(think, messages=think["messages"] + [{"role": "assistant", "content": m.content},
                                                                     {"role": "user", "content": "And 17 * 24?"}]))
    ok("408" in "".join(b.text for b in m2.content if b.type == "text"), "a second turn with the first turn's blocks")
    # tools: a loop of tool_use and tool_result
    q = [{"role": "user", "content": "What is the weather in Paris? Use the tool."}]
    m = C.messages.create(model=M, max_tokens=800, extra_body=GREEDY, thinking={"type": "disabled"}, tools=TOOLS, messages=q)
    uses = [b for b in m.content if b.type == "tool_use"]
    ok(m.stop_reason == "tool_use" and len(uses) == 1 and uses[0].name == "get_weather" and uses[0].id.startswith("toolu_")
       and isinstance(uses[0].input, dict) and "paris" in json.dumps(uses[0].input).lower(), "tool_use", uses[0].input if uses else m.content)
    q2 = q + [{"role": "assistant", "content": m.content},
              {"role": "user", "content": [{"type": "tool_result", "tool_use_id": uses[0].id, "content": "Sunny, 21 degrees Celsius."}]}]
    m2 = C.messages.create(model=M, max_tokens=800, extra_body=GREEDY, thinking={"type": "disabled"}, tools=TOOLS, messages=q2)
    txt = "".join(b.text for b in m2.content if b.type == "text")
    ok(m2.stop_reason == "end_turn" and "21" in txt, "tool_result: the answer uses it", txt[:80])
    ok(m2.usage.cache_read_input_tokens > 0, "the second turn reuses the first", m2.usage)
    with C.messages.stream(model=M, max_tokens=800, extra_body=GREEDY, thinking={"type": "disabled"}, tools=TOOLS, messages=q) as s:
        f = s.get_final_message()
    ok(dump(f) == dump(m), "tool_use streamed: get_final_message() equals the unstreamed message")
    # an error result
    q3 = q + [{"role": "assistant", "content": m.content},
              {"role": "user", "content": [{"type": "tool_result", "tool_use_id": uses[0].id, "is_error": True,
                                            "content": [{"type": "text", "text": "The weather service is down."}]}]}]
    m3 = C.messages.create(model=M, max_tokens=800, extra_body=GREEDY, thinking={"type": "disabled"}, tools=TOOLS, messages=q3)
    ok(m3.stop_reason in ("end_turn", "tool_use"), "an is_error result is read", "".join(b.text for b in m3.content if b.type == "text")[:80])
    # parallel calls, and one at a time
    qp = [{"role": "user", "content": "What is the weather in Paris and in Rome? Call the tool for both cities at once."}]
    m = C.messages.create(model=M, max_tokens=800, extra_body=GREEDY, thinking={"type": "disabled"}, tools=TOOLS, messages=qp)
    uses = [b for b in m.content if b.type == "tool_use"]
    ok(len(uses) >= 2 and len({u.id for u in uses}) == len(uses), "parallel tool_use blocks", [u.input for u in uses])
    if len(uses) >= 2:
        qr = qp + [{"role": "assistant", "content": m.content},
                   {"role": "user", "content": [{"type": "tool_result", "tool_use_id": u.id, "content": f"{18 + i} degrees"} for i, u in enumerate(uses)]}]
        m2 = C.messages.create(model=M, max_tokens=800, extra_body=GREEDY, thinking={"type": "disabled"}, tools=TOOLS, messages=qr)
        ok(m2.stop_reason == "end_turn", "both results answered", "".join(b.text for b in m2.content if b.type == "text")[:80])
    m = C.messages.create(model=M, max_tokens=800, extra_body=GREEDY, thinking={"type": "disabled"}, tools=TOOLS, messages=qp,
                          tool_choice={"type": "auto", "disable_parallel_tool_use": True})
    ok(len([b for b in m.content if b.type == "tool_use"]) == 1, "disable_parallel_tool_use: one call")
    m = C.messages.create(model=M, max_tokens=800, extra_body=GREEDY, thinking={"type": "disabled"}, tools=TOOLS,
                          messages=[{"role": "user", "content": "Hello there!"}], tool_choice={"type": "any"})
    ok(m.stop_reason == "tool_use" and any(b.type == "tool_use" for b in m.content), "tool_choice any forces a call")
    m = C.messages.create(model=M, max_tokens=800, extra_body=GREEDY, thinking={"type": "disabled"}, tools=TOOLS,
                          messages=[{"role": "user", "content": "What is the weather in Oslo?"}], tool_choice={"type": "none"})
    ok(m.stop_reason == "end_turn" and not any(b.type == "tool_use" for b in m.content), "tool_choice none: no call")
    # an image
    img = base64.b64encode(png(64, 64, (220, 20, 20))).decode()
    try:
        m = C.messages.create(model=M, max_tokens=300, extra_body=GREEDY, thinking={"type": "disabled"}, messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img}},
            {"type": "text", "text": "What colour is this image? One word."}]}])
        ok("red" in m.content[0].text.lower(), "an image", m.content[0].text[:40])
    except anthropic.BadRequestError as e:
        ok(False, "an image (is the server's image input on?)", str(e)[:120])
    # stop sequences and max_tokens
    m = C.messages.create(model=M, max_tokens=200, extra_body=GREEDY, thinking={"type": "disabled"}, stop_sequences=["3"],
                          messages=[{"role": "user", "content": "Count from 1 to 5, separated by spaces."}])
    ok(m.stop_reason == "stop_sequence" and m.stop_sequence == "3" and "3" not in m.content[0].text, "stop_sequence", m.content[0].text)
    m = C.messages.create(model=M, max_tokens=5, extra_body=GREEDY, thinking={"type": "disabled"},
                          messages=[{"role": "user", "content": "Write a long story about a dragon."}])
    ok(m.stop_reason == "max_tokens" and m.usage.output_tokens == 5, "max_tokens", m.usage.output_tokens)
    # count_tokens: the prompt as a create reads it
    ct = C.messages.count_tokens(model=M, thinking={"type": "disabled"}, tools=TOOLS, messages=q)
    m = C.messages.create(model=M, max_tokens=50, extra_body=GREEDY, thinking={"type": "disabled"}, tools=TOOLS, messages=q)
    ok(ct.input_tokens == m.usage.input_tokens + m.usage.cache_read_input_tokens, "count_tokens equals the prompt read",
       (ct.input_tokens, m.usage.input_tokens, m.usage.cache_read_input_tokens))
    # the model list, Anthropic's shape
    ml = C.models.list()
    ok(len(ml.data) in (1, 2) and all(x.type == "model" and C.models.retrieve(x.id).id == x.id for x in ml.data), "models.list", [x.id for x in ml.data])  # 2: with a second model
    s, b = raw("/v1/models", None, {"anthropic-version": "2023-06-01"})
    ok(s == 200 and b["has_more"] is False and "first_id" in b, "GET /v1/models with anthropic-version")
    # errors
    try:
        anthropic.Anthropic(base_url=URL, api_key="wrong-key", max_retries=0).messages.create(**plain)
        ok(KEY == "none", "a bad key: the server has no key, so nothing to refuse")
    except anthropic.AuthenticationError as e:
        ok(e.status_code == 401 and e.body["error"]["type"] == "authentication_error", "a bad key: 401 authentication_error")
    s, b = raw("/v1/messages", {"model": M, "messages": [{"role": "user", "content": "hi"}]})
    ok(s == 400 and b.get("type") == "error" and b["error"]["type"] == "invalid_request_error" and "max_tokens" in b["error"]["message"],
       "no max_tokens: 400 invalid_request_error", b.get("error"))
    try:
        C.messages.create(model=M, max_tokens=10, messages=[{"role": "user", "content": [{"type": "document", "source": {
            "type": "base64", "media_type": "application/pdf", "data": "JVBERi0="}}]}])
        ok(False, "a PDF: refused")
    except anthropic.BadRequestError as e:
        ok("not supported" in e.body["error"]["message"], "a PDF: 400 with a clear message", e.body["error"]["message"][:80])
    s, b = raw("/v1/messages", {"model": M, "max_tokens": 10, "messages": [{"role": "robot", "content": "hi"}]})
    ok(s == 400 and b["error"]["type"] == "invalid_request_error", "a bad role: 400")
    req = urllib.request.Request(URL + "/v1/messages", b"{not json", {"Content-Type": "application/json", "x-api-key": KEY})
    try:
        urllib.request.urlopen(req)
        ok(False, "bad JSON: refused")
    except urllib.error.HTTPError as e:
        b = json.loads(e.read())
        ok(e.code == 400 and b["type"] == "error" and b["error"]["type"] == "invalid_request_error", "bad JSON: 400 in Anthropic's shape")
    s, b = raw("/v1/messages/nothing", {})
    ok(s == 404 and b["error"]["type"] == "not_found_error", "an unknown path: 404 not_found_error")
    print("PASS" if not bad else f"FAIL ({bad})")
    sys.exit(1 if bad else 0)


main()
