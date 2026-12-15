"""The Anthropic Messages API's conversions, both ways, without a server or a model. Standard library only.

    python3 server/tests/test_anthropic.py

Requests to the chat path's request (anthropic_api.to_chat), and the chat path's answer to a Message and to the event
stream (anthropic_api.message, Events). The live side, with Anthropic's own SDK against a running server, is
server/tests/anthropic_live.py."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import anthropic_api as A  # noqa: E402

bad = 0


def ok(cond, name, detail=""):
    global bad
    bad += not cond
    print(("ok    " if cond else "FAIL  ") + name + (f"   {detail}" if detail != "" else ""), flush=True)


def refused(body, words, name):
    try:
        A.to_chat(body)
    except A.ApiError as e:
        ok(e.status == 400 and all(w in str(e) for w in words), name, str(e))
        return
    ok(False, name, "not refused")


def base(**kw):
    return dict({"model": "m", "max_tokens": 100, "messages": [{"role": "user", "content": "hi"}]}, **kw)


class Reply:
    def __init__(self, reasoning="", content="", calls=()):
        self.reasoning, self.content, self.calls = reasoning, content, list(calls)


class Sink:
    def __init__(self):
        self.events = []

    def send(self, obj):
        self.events.append(obj)


R = {"timings": {"prompt_n": 30}, "n_prompt": 100, "n_gen": 12, "stop_hit": None}
CALL = {"id": "call_abc123", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}


def rebuild(events):
    """A Message from the events, as a client accumulates them."""
    m = None
    for e in events:
        t = e["type"]
        if t == "message_start":
            m = json.loads(json.dumps(e["message"]))
        elif t == "content_block_start":
            assert e["index"] == len(m["content"]), "block indices in order"
            m["content"].append(dict(e["content_block"]))
        elif t == "content_block_delta":
            b, d = m["content"][e["index"]], e["delta"]
            if d["type"] == "text_delta":
                b["text"] += d["text"]
            elif d["type"] == "thinking_delta":
                b["thinking"] += d["thinking"]
            elif d["type"] == "signature_delta":
                b["signature"] = d["signature"]
            elif d["type"] == "input_json_delta":
                b["_json"] = b.get("_json", "") + d["partial_json"]
        elif t == "content_block_stop":
            b = m["content"][e["index"]]
            if "_json" in b:
                b["input"] = json.loads(b.pop("_json") or "{}")
        elif t == "message_delta":
            m.update(e["delta"])
            m["usage"].update(e["usage"])
    return m


def main():
    # ---- requests -----------------------------------------------------------------------------------------------
    p, o = A.to_chat(base(system=[{"type": "text", "text": "Be brief."}, {"type": "text", "text": "Use French.", "cache_control": {"type": "ephemeral"}}],
                          temperature=0.2, top_p=0.9, top_k=40, stop_sequences=["END"], metadata={"user_id": "x"}, stream=True))
    ok(p["messages"][0] == {"role": "system", "content": "Be brief.\n\nUse French."}, "system as text blocks, cache_control ignored")
    ok((p["temperature"], p["top_p"], p["top_k"], p["stop"], p["stream"]) == (0.2, 0.9, 40, ["END"], True), "sampling fields and stop_sequences")
    ok("metadata" not in p and o["model"] == "m" and not o["show_thinking"], "metadata ignored; model echoed; no thinking without the field")
    p, _ = A.to_chat(base(messages=[
        {"role": "user", "content": [{"type": "text", "text": "Look:"},
                                     {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}]},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "They want weather.", "signature": "x"},
                                          {"type": "text", "text": "Let me check."},
                                          {"type": "tool_use", "id": "toolu_abc123", "name": "get_weather", "input": {"city": "Paris"}},
                                          {"type": "tool_use", "id": "toolu_def456", "name": "get_weather", "input": {"city": "Rome"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_abc123", "content": "18 C"},
                                     {"type": "tool_result", "tool_use_id": "toolu_def456", "is_error": True,
                                      "content": [{"type": "text", "text": "timeout"}]},
                                     {"type": "text", "text": "And tomorrow?"}]}]))
    m = p["messages"]
    ok(m[0]["content"][1] == {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}, "base64 image to an image_url part")
    ok(m[1]["reasoning_content"] == "They want weather." and m[1]["content"] == "Let me check.", "thinking block to reasoning_content")
    ok([c["id"] for c in m[1]["tool_calls"]] == ["call_abc123", "call_def456"] and m[1]["tool_calls"][0]["function"]["arguments"] == {"city": "Paris"},
       "tool_use blocks to tool_calls (ids mapped back to the chat path's)")
    ok(m[2] == {"role": "tool", "tool_call_id": "call_abc123", "content": "18 C"} and m[3]["content"] == "Error: timeout",
       "tool_result blocks to tool messages, is_error marked")
    ok(m[4] == {"role": "user", "content": "And tomorrow?"}, "the user's text after the results")
    p, _ = A.to_chat(base(messages=[{"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "toolu_1", "content": [{"type": "image", "source": {"type": "url", "url": "https://x/y.png"}}]}]}]))
    ok(p["messages"][0]["role"] == "tool" and p["messages"][1]["content"][1]["image_url"]["url"] == "https://x/y.png",
       "an image in a tool result follows it in a user message")
    tools = [{"name": "get_weather", "description": "Weather", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}}]
    for tc, want in (({"type": "auto"}, "auto"), ({"type": "any"}, "required"), ({"type": "none"}, "none"),
                     ({"type": "tool", "name": "get_weather"}, {"type": "function", "function": {"name": "get_weather"}})):
        p, _ = A.to_chat(base(tools=tools, tool_choice=tc))
        ok(p["tool_choice"] == want and p["tools"][0]["function"]["parameters"] == tools[0]["input_schema"], f"tool_choice {tc['type']}")
    p, _ = A.to_chat(base(tools=tools, tool_choice={"type": "auto", "disable_parallel_tool_use": True}))
    ok(p.get("parallel_tool_calls") is False, "disable_parallel_tool_use: one call at a time")
    for th, oc, want in (({"type": "disabled"}, None, ("off", False)), ({"type": "adaptive"}, None, (None, True)),
                         ({"type": "adaptive"}, {"effort": "max"}, ("xhigh", True)), ({"type": "adaptive"}, {"effort": "medium"}, ("high", True)),
                         ({"type": "enabled", "budget_tokens": 2048}, None, ("low", True)),
                         ({"type": "enabled", "budget_tokens": 10000}, None, ("high", True)),
                         ({"type": "enabled", "budget_tokens": 32000}, None, ("xhigh", True)),
                         ({"type": "adaptive", "display": "omitted"}, {"effort": "low"}, ("low", False)), (None, {"effort": "low"}, ("low", False))):
        b = base(**({"thinking": th} if th else {}), **({"output_config": oc} if oc else {}))
        p, o = A.to_chat(b)
        ok((p.get("reasoning_effort"), o["show_thinking"]) == want, f"thinking {th} effort {oc}", (p.get("reasoning_effort"), o["show_thinking"]))
    p, _ = A.to_chat(base(output_config={"format": {"type": "json_schema", "schema": {"type": "object"}}}))
    ok(p["response_format"] == {"type": "json_schema", "json_schema": {"name": "output", "schema": {"type": "object"}}}, "output_config.format to response_format")
    # refused
    refused({"model": "m", "messages": [{"role": "user", "content": "hi"}]}, ["max_tokens"], "no max_tokens")
    refused(base(messages=[]), ["messages"], "no messages")
    refused(base(messages=[{"role": "system", "content": "x"}]), ["role"], "a system role in messages")
    refused(base(messages=[{"role": "user", "content": [{"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": ""}}]}]),
            ["document", "not supported"], "a PDF document")
    refused(base(messages=[{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/gif", "data": ""}}]}]),
            ["image/gif"], "a GIF image")
    refused(base(tools=[{"type": "web_search_20250305", "name": "web_search"}]), ["server tool"], "a server tool")
    refused(base(tool_choice={"type": "any"}), ["needs tools"], "tool_choice any without tools")
    refused(base(thinking={"type": "sometimes"}), ["thinking"], "an unknown thinking type")
    refused(base(output_config={"effort": "huge"}), ["effort"], "an unknown effort")
    # ---- answers ------------------------------------------------------------------------------------------------
    rep = Reply("Weather, so a tool.", "Checking.", [CALL])
    msg = A.message("msg_1", "m", rep, R, "tool_calls", True)
    ok([b["type"] for b in msg["content"]] == ["thinking", "text", "tool_use"], "blocks: thinking, text, tool_use")
    ok(msg["content"][2] == {"type": "tool_use", "id": "toolu_abc123", "name": "get_weather", "input": {"city": "Paris"}}, "tool_use block")
    ok(msg["content"][0]["signature"] == A.signature("Weather, so a tool."), "thinking signature made by Neo")
    ok((msg["stop_reason"], msg["stop_sequence"]) == ("tool_use", None), "stop_reason tool_use")
    ok(msg["usage"] == {"input_tokens": 30, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 70, "output_tokens": 12},
       "usage: tokens read, reused as cache reads, written")
    ok(A.message("x", "m", Reply("r", "t"), R, "stop", False)["content"] == [{"type": "text", "text": "t"}], "thinking hidden when not asked")
    ok(A.message("x", "m", Reply("", "t"), dict(R, stop_hit="END"), "stop", False)["stop_reason"] == "stop_sequence" and
       A.message("x", "m", Reply("", "t"), dict(R, stop_hit="END"), "stop", False)["stop_sequence"] == "END", "stop_sequence and which")
    ok(A.message("x", "m", Reply("", "t"), R, "length", False)["stop_reason"] == "max_tokens", "length to max_tokens")
    ok(A.message("x", "m", Reply("", "t"), R, "stop", False)["stop_reason"] == "end_turn", "stop to end_turn")
    # the stream: the same message, event by event, in the documented order
    s = Sink()
    ev = A.Events(s, True)
    ev.start("msg_1", "m", 100)
    for piece in ("Weather, ", "so a tool."):
        ev.emit("reasoning", piece)
    ev.emit("content", "Check")
    ev.emit("content", "ing.")
    ev.emit("call", 0, CALL)
    ev.finish(R, "tool_calls")
    types = [e["type"] for e in s.events]
    ok(types[0] == "message_start" and types[-2:] == ["message_delta", "message_stop"], "message_start first, message_delta and message_stop last")
    sig = [i for i, e in enumerate(s.events) if e.get("delta", {}).get("type") == "signature_delta"]
    ok(len(sig) == 1 and s.events[sig[0] + 1] == {"type": "content_block_stop", "index": 0}, "signature_delta right before the thinking block stops")
    starts = [e for e in s.events if e["type"] == "content_block_start"]
    ok([e["content_block"]["type"] for e in starts] == ["thinking", "text", "tool_use"] and starts[2]["content_block"]["input"] == {},
       "blocks start in order; tool_use starts with an empty input")
    rebuilt = rebuild(s.events)
    ok(rebuilt["content"] == msg["content"] and rebuilt["stop_reason"] == msg["stop_reason"] and rebuilt["usage"] == msg["usage"],
       "the stream rebuilds the same message")
    s2 = Sink()
    A.Events(s2, False).emit("reasoning", "hidden")
    ok(s2.events == [], "no thinking events when thinking is not shown")
    e = A.error(529, "The model is still loading")
    ok(e == {"type": "error", "error": {"type": "overloaded_error", "message": "The model is still loading"}}, "error shape, 529 overloaded")
    ok(A.error(401, "x")["error"]["type"] == "authentication_error" and A.error(404, "x")["error"]["type"] == "not_found_error"
       and A.error(413, "x")["error"]["type"] == "request_too_large" and A.error(500, "x")["error"]["type"] == "api_error", "error types by status")
    ml = A.models("neo")
    ok(ml["data"][0]["type"] == "model" and ml["first_id"] == ml["last_id"] == "neo" and ml["has_more"] is False, "the model list's shape")
    print("PASS" if not bad else f"FAIL ({bad})")
    sys.exit(1 if bad else 0)


main()
