"""The Responses API against a running server, with OpenAI's own Python SDK (pip install openai pydantic; for this test only,
the server does not use it).

    python3 server/tests/responses_live.py http://127.0.0.1:8094 [API_KEY]

Start the server with images on (--mmproj) for the image tests, and with an API key for the key test. Plain text, streaming
(the typed helper's final response must equal the same request unstreamed), structured output, function and custom tools
with grammars, tool_choice in its forms, parallel calls, reasoning sent back, stored responses, limits, errors."""
import base64
import json
import re
import struct
import sys
import urllib.error
import urllib.request
import zlib

import openai
from pydantic import BaseModel

URL = sys.argv[1]
KEY = sys.argv[2] if len(sys.argv) > 2 else "none"
C = openai.OpenAI(base_url=URL + "/v1", api_key=KEY, max_retries=0, timeout=900)
FAST = {"model": "neo", "temperature": 0, "reasoning": {"effort": "none"}, "max_output_tokens": 800}
bad = 0
WEATHER = {"type": "function", "name": "get_weather", "description": "The current weather in a city.", "strict": True, "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
    "required": ["city", "unit"], "additionalProperties": False}}
CLOCK = {"type": "function", "name": "get_time", "description": "The local time in a city.", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}
SUM = {"type": "custom", "name": "calculate", "description": "Evaluates an arithmetic expression and returns its value.", "format": {
    "type": "grammar", "syntax": "lark", "definition": 'start: sum\nsum: product (("+" | "-") product)*\nproduct: NUMBER (("*" | "/") NUMBER)*\n'
                                                   '%import common.NUMBER\n%import common.WS_INLINE\n%ignore WS_INLINE\n'}}


def ok(cond, name, detail=""):
    global bad
    bad += not cond
    print(("ok    " if cond else "FAIL  ") + name + (f"   {detail}" if detail != "" else ""), flush=True)


def same(a, b):
    """The parts of two responses to the same request that must be alike."""
    def part(r):
        d = r.model_dump(mode="json")
        for x in d["output"]:
            for k in ("id", "call_id", "parsed_arguments"):
                x.pop(k, None)
            for c in x.get("content") or []:
                c.pop("parsed", None)
        return d["output"], d["status"], d["incomplete_details"], d["usage"]["output_tokens"], d["usage"]["input_tokens"]
    return part(a) == part(b)


def png(w, h, rgb):
    raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))

    def chunk(t, data):
        return struct.pack(">I", len(data)) + t + data + struct.pack(">I", zlib.crc32(t + data) & 0xffffffff)
    return "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                                                       + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")).decode()


def raw(path, body=None, method=None, head=None):
    req = urllib.request.Request(URL + path, json.dumps(body).encode() if body is not None else None, dict(
        {"Content-Type": "application/json", "Authorization": "Bearer " + KEY}, **(head or {})), method=method)
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def refused(name, words, code=None, status=400, **kw):
    try:
        C.responses.create(**dict(FAST, input="hi", **kw))
        ok(False, name, "not refused")
    except openai.APIStatusError as e:
        ok(e.status_code == status and all(w in e.message for w in words) and (code is None or e.code == code), name, e.message[:140])


def calls(r, kind="function_call"):
    return [x for x in r.output if x.type == kind]


def text_and_stream():
    ask = dict(FAST, input="Name three colours of the rainbow, comma-separated.")
    r = C.responses.create(**ask)
    ok(r.object == "response" and r.id.startswith("resp_") and r.status == "completed" and r.error is None, "a response", r.id)
    ok([x.type for x in r.output] == ["message"] and r.output_text.strip(), "one message", r.output_text[:60])
    u = r.usage
    ok(u.input_tokens > 0 and u.output_tokens > 0 and u.total_tokens == u.input_tokens + u.output_tokens
       and u.output_tokens_details.reasoning_tokens == 0, "usage", (u.input_tokens, u.output_tokens))
    ev = list(C.responses.create(**ask, stream=True))
    ok([e.sequence_number for e in ev] == list(range(len(ev))), "sequence numbers from 0 without a gap", len(ev))
    kinds = [e.type for e in ev]
    ok(kinds[:4] == ["response.created", "response.in_progress", "response.output_item.added", "response.content_part.added"]
       and kinds[-4:] == ["response.output_text.done", "response.content_part.done", "response.output_item.done", "response.completed"]
       and set(kinds[4:-4]) == {"response.output_text.delta"}, "the event sequence")
    with C.responses.stream(**ask) as s:
        texts = "".join(e.delta for e in s if e.type == "response.output_text.delta")
        f = s.get_final_response()
    ok(texts == r.output_text and same(f, r), "the streaming helper's final response equals the unstreamed one")
    ok(f.usage.input_tokens_details.cached_tokens > 0, "the repeated prompt is reused", f.usage.input_tokens_details.cached_tokens)


def reasoning():
    ask = dict(FAST, reasoning={"effort": "low"}, max_output_tokens=2000, input="What is 17 * 23? Answer with the number.")
    r = C.responses.create(**ask, include=["reasoning.encrypted_content"], store=False)
    th = r.output[0]
    ok(th.type == "reasoning" and th.content[0].text.strip() and th.summary == [] and "391" in r.output_text, "a reasoning item, then the answer")
    ok(base64.b64decode(th.encrypted_content[5:]).decode() == th.content[0].text, "encrypted_content is the same text in base64")
    ok(0 < r.usage.output_tokens_details.reasoning_tokens < r.usage.output_tokens, "reasoning tokens counted", r.usage.output_tokens_details)
    with C.responses.stream(**ask, include=["reasoning.encrypted_content"], store=False) as s:
        ok(same(s.get_final_response(), r), "reasoning streamed: the same response")
    ok(C.responses.create(**ask).output[0].encrypted_content is None, "no encrypted_content when it is not asked for")
    follow = {"role": "user", "content": "And 17 * 24?"}
    first = [{"role": "user", "content": ask["input"]}]
    total = r.usage.input_tokens + r.usage.output_tokens
    got = {}
    for how in ("whole", "encrypted only", "dropped"):
        items = [x.model_dump(exclude_none=True) for x in r.output]
        if how == "encrypted only":
            items[0].pop("content")
        if how == "dropped":
            items = items[1:]
        C.responses.create(**ask)  # the conversation's first turn again: what the card holds
        got[how] = C.responses.create(**dict(ask, store=False, input=first + items + [follow]))
    for how in ("whole", "encrypted only"):
        u = got[how].usage
        ok("408" in got[how].output_text and u.input_tokens_details.cached_tokens >= total - 8, f"reasoning sent back {how}: nothing is read again",
           (u.input_tokens_details.cached_tokens, total))
    ok("408" in got["dropped"].output_text, "reasoning dropped by the client: works, and the answer is read again",
       got["dropped"].usage.input_tokens_details.cached_tokens)


class Person(BaseModel):
    name: str
    age: int
    hobbies: list[str]


def structured():
    ask = dict(FAST, input="Mara Lindqvist is 34. She likes chess and rowing. Extract the person.")
    r = C.responses.parse(**ask, text_format=Person)
    ok(r.output_parsed == Person(name="Mara Lindqvist", age=34, hobbies=r.output_parsed.hobbies) and len(r.output_parsed.hobbies) == 2,
       "responses.parse with a pydantic model", r.output_parsed)
    with C.responses.stream(**ask, text_format=Person) as s:
        ok(s.get_final_response().output_parsed == r.output_parsed, "and streamed")
    r = C.responses.create(**ask, text={"format": {"type": "json_object"}})
    ok(isinstance(json.loads(r.output_text), dict), "a JSON object", r.output_text[:60])
    refused("a schema Neo cannot enforce", ["text.format", "multipleOf"], text={"format": {"type": "json_schema", "name": "x", "schema": {
        "type": "object", "properties": {"n": {"type": "integer", "multipleOf": 3}}}}})


def tools():
    q = [{"role": "user", "content": "What is the weather in Paris, in celsius? Use the tool."}]
    ask = dict(FAST, tools=[WEATHER, CLOCK], input=q)
    r = C.responses.create(**ask)
    c = calls(r)
    ok(len(c) == 1 and c[0].name == "get_weather" and json.loads(c[0].arguments) == {"city": "Paris", "unit": "celsius"}
       and c[0].call_id.startswith("call_") and c[0].id.startswith("fc_"), "a function call", c and c[0].arguments)
    ev = list(C.responses.create(**ask, stream=True))
    kinds = [e.type for e in ev if "output_text" not in e.type and "content_part" not in e.type]
    ok("response.function_call_arguments.delta" in kinds and kinds.index("response.function_call_arguments.done") > kinds.index(
        "response.function_call_arguments.delta"), "its events", [k for k in kinds if "function" in k])
    with C.responses.stream(**ask) as s:
        ok(same(s.get_final_response(), r), "a call streamed: the same response")
    r2 = C.responses.create(**dict(ask, input=q + r.output + [{"type": "function_call_output", "call_id": c[0].call_id, "output": "Sunny, 21 degrees."}]))
    ok("21" in r2.output_text and r2.usage.input_tokens_details.cached_tokens >= r.usage.input_tokens + r.usage.output_tokens - 8,
       "its output answered, the first turn reused", (r2.output_text[:60], r2.usage.input_tokens_details.cached_tokens))
    r2 = C.responses.create(**dict(ask, previous_response_id=r.id, input=[{"type": "function_call_output", "call_id": c[0].call_id, "output": [
        {"type": "input_text", "text": "Sunny, 21 degrees."}]}]))
    ok("21" in r2.output_text, "the same with previous_response_id", r2.output_text[:60])
    both = "What is the weather in Paris and in Rome, in celsius? Call the tool for both cities at once."
    r = C.responses.create(**dict(ask, input=both))
    ok(len(calls(r)) == 2 and len({x.call_id for x in calls(r)}) == 2, "parallel calls", [x.arguments for x in calls(r)])
    outs = [{"type": "function_call_output", "call_id": x.call_id, "output": f"{18 + i} degrees"} for i, x in enumerate(calls(r))]
    r2 = C.responses.create(**dict(ask, input=[{"role": "user", "content": both}] + r.output + outs))
    ok("18" in r2.output_text and "19" in r2.output_text, "both outputs answered", r2.output_text[:80])
    ok(len(calls(C.responses.create(**dict(ask, input=both, parallel_tool_calls=False)))) == 1, "parallel_tool_calls false: one call")
    hello = dict(ask, input="Hello there!")
    ok(len(calls(C.responses.create(**hello, tool_choice="required"))) >= 1, "tool_choice required")
    c = calls(C.responses.create(**hello, tool_choice={"type": "function", "name": "get_time"}))
    ok(c and c[0].name == "get_time", "tool_choice names a function")
    ok(not calls(C.responses.create(**ask, tool_choice="none")), "tool_choice none")
    only = {"type": "allowed_tools", "tools": [{"type": "function", "name": "get_time"}]}
    r = C.responses.create(**ask, tool_choice=dict(only, mode="auto"))
    ok(all(x.name == "get_time" for x in calls(r)), "allowed_tools auto: the other tool is not called", [x.name for x in calls(r)])
    c = calls(C.responses.create(**ask, tool_choice=dict(only, mode="required")))
    ok(c and c[0].name == "get_time", "allowed_tools required")
    r = C.responses.create(**dict(FAST, tools=[{"type": "namespace", "name": "places", "description": "Facts about places.", "tools": [WEATHER]}], input=q))
    c = calls(r)
    ok(c and c[0].name == "get_weather" and c[0].namespace == "places", "a tool in a namespace", c and (c[0].namespace, c[0].name))
    find = {"type": "tool_search", "execution": "client", "description": "Finds more tools by what they do.", "parameters": {
        "type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}
    late = dict(ask, tools=[CLOCK, find], input="What is the weather in Paris, in celsius? Search for a tool for it first.")
    r = C.responses.create(**late)
    s = calls(r, "tool_search_call")
    ok(s and s[0].execution == "client" and "query" in s[0].arguments, "a tool search that the client runs", s and s[0].arguments)
    r = C.responses.create(**dict(late, previous_response_id=r.id, input=[{"type": "tool_search_output", "call_id": s[0].call_id, "execution": "client",
                                                                          "status": "completed", "tools": [WEATHER]}]))
    c = calls(r)
    ok(c and c[0].name == "get_weather", "and the tool it found is called", c and c[0].arguments)
    refused("a hosted tool alone", ["web_search"], "unsupported_tool", tools=[{"type": "web_search"}])
    refused("a tool OpenAI runs", ["code_interpreter"], "unsupported_tool", tools=[CLOCK, {"type": "code_interpreter", "container": {"type": "auto"}}])
    r = C.responses.create(**dict(ask, tools=[WEATHER, CLOCK, {"type": "web_search"}]))
    ok(calls(r) and [t.type for t in r.tools] == ["function", "function"], "web search next to functions: left out, and not listed")


def custom():
    q = "What is 12.5 times 4, plus 7? Use the tool."
    ask = dict(FAST, tools=[SUM], input=q)
    r = C.responses.create(**ask)
    c = calls(r, "custom_tool_call")
    ok(len(c) == 1 and c[0].name == "calculate" and re.fullmatch(r"[0-9.+\-*/ ]+", c[0].input), "a custom tool's input follows its grammar",
       c and c[0].input)
    with C.responses.stream(**ask) as s:
        kinds = [e.type for e in s]
        f = s.get_final_response()
    ok("response.custom_tool_call_input.delta" in kinds and "response.custom_tool_call_input.done" in kinds and same(f, r), "and streamed")
    r2 = C.responses.create(**dict(ask, input=[{"role": "user", "content": q}] + r.output + [
        {"type": "custom_tool_call_output", "call_id": c[0].call_id, "output": "57"}]))
    ok("57" in r2.output_text and r2.usage.input_tokens_details.cached_tokens >= r.usage.input_tokens + r.usage.output_tokens - 8,
       "its output answered, the first turn reused", (r2.output_text[:60], r2.usage.input_tokens_details.cached_tokens))
    rx = {"type": "custom", "name": "set_alarm", "description": "Sets an alarm.", "format": {"type": "grammar", "syntax": "regex", "definition": r"([01][0-9]|2[0-3]):[0-5][0-9]"}}
    c = calls(C.responses.create(**dict(FAST, tools=[rx], tool_choice={"type": "custom", "name": "set_alarm"}, input="Wake me at half past six.")), "custom_tool_call")
    ok(c and re.fullmatch(r"([01][0-9]|2[0-3]):[0-5][0-9]", c[0].input), "a regular expression, with tool_choice", c and c[0].input)
    free = {"type": "custom", "name": "run_python", "description": "Runs Python code and returns what it prints."}
    c = calls(C.responses.create(**dict(FAST, tools=[free], input="Print the squares of 1 to 5, one per line. Use the tool.")), "custom_tool_call")
    ok(c and "print" in c[0].input and "\n" in c[0].input, "free text of several lines", c and c[0].input[:60])
    refused("a grammar Neo cannot follow", ["format", "lookaround"], "invalid_grammar", tools=[dict(SUM, format={"type": "grammar", "syntax": "regex", "definition": "(?=a)a"})])


def state():
    r = C.responses.create(**FAST, input="My cat is called Pixel. Say OK.", metadata={"topic": "cats"})
    r2 = C.responses.create(**FAST, input="What is my cat called?", previous_response_id=r.id)
    ok("Pixel" in r2.output_text and r2.previous_response_id == r.id, "previous_response_id", r2.output_text[:60])
    g = C.responses.retrieve(r.id)
    ok(g.output_text == r.output_text and g.metadata == {"topic": "cats"}, "a stored response read back")
    ok([x.type for x in C.responses.input_items.list(r2.id, order="asc").data] == ["message"] * 3, "its input items")
    ref = C.responses.create(**FAST, input=[{"role": "user", "content": "My cat is called Pixel. Say OK."}, {"type": "item_reference", "id": r.output[0].id},
                                            {"role": "user", "content": "What is my cat called?"}])
    ok(ref.output_text == r2.output_text, "an item_reference")
    C.responses.delete(r.id)
    try:
        C.responses.retrieve(r.id)
        ok(False, "deleted")
    except openai.NotFoundError:
        ok("Pixel" in C.responses.create(**FAST, input="What is my cat called?", previous_response_id=r2.id).output_text,
           "deleted; a later response of the conversation still has it")
    refused("an unknown previous response", ["resp_nothing", "not found"], "previous_response_not_found", previous_response_id="resp_nothing")
    r = C.responses.create(**FAST, input="Say OK.", store=False)
    refused("store false: not kept", ["not found"], "previous_response_not_found", previous_response_id=r.id)
    refused("background mode", ["background"], "unsupported_parameter", background=True)
    refused("a conversation", ["conversation"], "unsupported_parameter", conversation="conv_1")


def limits_and_errors():
    r = C.responses.create(**dict(FAST, max_output_tokens=5), input="Write a long story about a dragon.")
    ok(r.status == "incomplete" and r.incomplete_details.reason == "max_output_tokens" and r.usage.output_tokens == 5
       and r.output[0].status == "incomplete", "max_output_tokens: incomplete")
    kinds = [e.type for e in C.responses.create(**dict(FAST, max_output_tokens=5), input="Write a long story about a dragon.", stream=True)]
    ok(kinds[-1] == "response.incomplete", "and its last event")
    n = C.responses.input_tokens.count(model="neo", input="Hello there!", reasoning={"effort": "none"}).input_tokens
    ok(n == C.responses.create(**dict(FAST, max_output_tokens=1), input="Hello there!").usage.input_tokens, "input_tokens.count", n)
    r = C.responses.create(**FAST, input="Say hello.", include=["message.output_text.logprobs"], top_logprobs=2)
    lp = r.output[0].content[0].logprobs
    ok(b"".join(bytes(x.bytes) for x in lp).decode() == r.output_text and len(lp[0].top_logprobs) == 2, "logprobs", len(lp))
    r = C.responses.create(**FAST, instructions="Answer in French.", input=[{"role": "developer", "content": "Use one word."}, {"role": "user", "content": "Say thank you."}])
    ok("merci" in r.output_text.lower() and r.instructions == "Answer in French.", "instructions and a developer message", r.output_text[:40])
    r = C.responses.create(**FAST, input="Count from 1 to 5, separated by spaces.", extra_body={"stop": ["3"]})
    ok("2" in r.output_text and "3" not in r.output_text, "stop (an extension)", r.output_text)
    _, h = raw("/stats")
    long = "The quick brown fox jumps over the lazy dog. " * (h["n_ctx"] // 9)
    refused("a full context", ["exceeds the context window"], "context_length_exceeded", instructions=long)
    turns = [{"role": r, "content": t} for _ in range(4) for r, t in (("user", long[:len(long) // 3]), ("assistant", "Noted."))]
    r = C.responses.create(**FAST, truncation="auto", input=turns + [{"role": "user", "content": "Say OK."}])
    ok(r.status == "completed" and r.usage.input_tokens < h["n_ctx"], "truncation auto: the oldest turns are left out", r.usage.input_tokens)
    s, b = raw("/v1/responses", {"input": [{"role": "robot", "content": "hi"}]})
    ok(s == 400 and b["error"]["param"] == "input[0].role", "a bad role", b["error"]["message"])
    s, b = raw("/v1/responses", {"input": "hi", "reasoning": {"effort": "extreme"}})
    ok(s == 400 and b["error"]["param"] == "reasoning.effort", "a bad effort", b["error"]["message"])
    s, b = raw("/v1/responses", {"input": [{"role": "user", "content": [{"type": "input_file", "file_id": "file_1"}]}]})
    ok(s == 400 and "input_file" in b["error"]["message"], "a file", b["error"]["message"])
    s, b = raw("/v1/responses/compact", {"input": "hi"})
    ok(s == 404 and "compact" in b["error"]["message"], "compact: refused clearly")
    s, b = raw("/v1/responses/resp_1/cancel", {})
    ok(s == 400 and "background" in b["error"]["message"], "cancel: refused clearly")
    s, b = raw("/v1/responses", head={"Upgrade": "websocket", "Connection": "Upgrade"})
    ok(s == 426, "a WebSocket: 426")
    try:
        openai.OpenAI(base_url=URL + "/v1", api_key="wrong-key", max_retries=0).responses.create(**FAST, input="hi")
        ok(KEY == "none", "a bad key: the server has no key, so nothing to refuse")
    except openai.AuthenticationError as e:
        ok(e.code == "invalid_api_key", "a bad key: 401")


def images():
    red = {"type": "input_image", "detail": "auto", "image_url": png(64, 64, (220, 20, 20))}
    try:
        r = C.responses.create(**FAST, input=[{"role": "user", "content": [red, {"type": "input_text", "text": "What colour is this image? One word."}]}])
        ok("red" in r.output_text.lower(), "an image", r.output_text[:40])
        look = {"type": "function", "name": "view_image", "description": "Shows an image file.", "parameters": {
            "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}
        q = [{"role": "user", "content": "What colour is the picture a.png? Use the tool, then answer with one word."}]
        r = C.responses.create(**FAST, tools=[look], input=q)
        r = C.responses.create(**FAST, tools=[look], input=q + r.output + [{"type": "function_call_output", "call_id": calls(r)[0].call_id, "output": [red]}])
        ok("red" in r.output_text.lower(), "an image returned by a tool", r.output_text[:40])
    except openai.BadRequestError as e:
        ok(False, "an image (is the server's image input on?)", str(e)[:120])


for part in (text_and_stream, reasoning, structured, tools, custom, state, limits_and_errors, images):
    print(f"-- {part.__name__}", flush=True)
    try:
        part()
    except Exception as e:  # noqa: BLE001 - the other parts still run
        ok(False, part.__name__, f"{type(e).__name__}: {str(e)[:300]}")
print("PASS" if not bad else f"FAIL ({bad})")
sys.exit(1 if bad else 0)
