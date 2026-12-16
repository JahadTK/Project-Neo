"""The Anthropic Messages API's conversions, both ways, without a server or a model. Standard library only.

    python3 server/tests/test_anthropic.py

Requests to the chat path's request (anthropic_api.to_chat), and the chat path's answer to a Message and to the event
stream (anthropic_api.message, Events). The live side, with Anthropic's own SDK against a running server, is
server/tests/anthropic_live.py."""
import json
import os
import re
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


def system_messages():
    """System messages between the turns. The shape is what Claude Code 2.1.310 sends (its texts are made up here): the first
    request has its environment in a system message after the user's, as a list with cache_control; later ones as a string."""
    use = [{"type": "tool_use", "id": "toolu_1", "name": "Read", "input": {"file_path": "/w/a.py"}, "caller": {"type": "direct"}}]
    res = [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "1\tprint(1)"}]
    user = {"role": "user", "content": [{"type": "text", "text": "<system-reminder>\nContext.\n</system-reminder>\n"}, {"type": "text", "text": "Fix a.py."}]}
    first = base(system=[{"type": "text", "text": "You are an agent."}], stream=True, thinking={"type": "adaptive"}, output_config={"effort": "high"},
                 context_management={"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]},
                 messages=[user, {"role": "system", "content": [{"type": "text", "text": "# Environment\n - folder: /w", "cache_control": {"type": "ephemeral"}}]}])
    second = dict(first, messages=[user, {"role": "system", "content": "# Environment\n - folder: /w"}, {"role": "assistant", "content": use},
                                   {"role": "user", "content": res}])
    p, _ = A.to_chat(first)
    q, _ = A.to_chat(second)
    ok([m["role"] for m in p["messages"]] == ["system", "user", "system"] and p["messages"][2]["content"] == "# Environment\n - folder: /w",
       "a system message after the user's stays in its place")
    ok(q["messages"][:3] == p["messages"] and [m["role"] for m in q["messages"][3:]] == ["assistant", "tool"],
       "the next turn begins with the same messages, whether the text is a string or a block")
    two = dict(second, messages=second["messages"] + [{"role": "system", "content": "The date changed."}, {"role": "system", "content": "Two left."}])
    ok([m["role"] for m in A.to_chat(two)[0]["messages"][-3:]] == ["tool", "system", "system"], "system messages after a tool result")
    two = A.to_chat(dict(first, system=[{"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1.310.a5b; cc_entrypoint=cli;"}] + first["system"]))[0]
    ok(two["messages"] == p["messages"], "Claude Code's billing line, different in every session, is left out of the prompt")
    j = A.to_chat(base(messages=[{"role": "user", "content": [{"type": "text", "text": "notes.txt"}, {"type": "text", "text": "What is in it?\n"}, {"type": "text", "text": "Be brief."}]}]))[0]
    ok(j["messages"][0]["content"] == "notes.txt\nWhat is in it?\nBe brief.", "text blocks of one message are on lines of their own")
    # for one turn only
    note = {"role": "system", "clear_at": "next_user_message", "content": "Read files together."}
    ok(A.to_chat(dict(first, messages=[user, note]))[0]["messages"][-1]["content"] == "Read files together.", "clear_at: shown in its own turn")
    gone = A.to_chat(dict(first, messages=[user, note, {"role": "assistant", "content": use}, {"role": "user", "content": res}]))[0]["messages"]
    ok([m["role"] for m in gone] == ["system", "user", "assistant", "tool"], "clear_at: gone after the next user message")
    # an effort from a message on; nothing is shown for it
    e = A.to_chat(dict(first, messages=[{"role": "system", "output_config": {"effort": "high"}}, user, {"role": "system", "content": [], "output_config": {"effort": "low"}}]))[0]
    ok(e["reasoning_effort"] == "low" and [m["role"] for m in e["messages"]] == ["system", "user"], "output_config.effort of a system message")
    refused(dict(first, messages=[user, {"role": "assistant", "content": use}, {"role": "system", "content": "x"}, {"role": "user", "content": res}]),
            ["between", "tool_result"], "a system message between a tool_use and its result")
    refused(dict(first, messages=[user, {"role": "system", "content": [{"type": "image"}]}]), ["messages[1].content[0]", "text block"], "an image in a system message")


def deferred_tools():
    """Tools that come in later. The shape is Claude Code's tool search: its ToolSearch tool answers with tool_reference blocks, and the
    found tool joins the list with defer_loading."""
    tool = lambda n, **k: dict({"name": n, "description": n + " does it", "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}}}, **k)
    start = [tool("Read"), tool("ToolSearch"), {"name": "Placeholder", "description": "-", "input_schema": {"type": "object", "properties": {}}, "defer_loading": True}]
    u = {"role": "user", "content": "Look it up."}
    use = {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1", "name": "ToolSearch", "input": {"q": "web"}}]}
    got = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": [{"type": "tool_reference", "tool_name": "WebFetch"}]}]}
    a = A.to_chat(base(tools=start, messages=[u]))[0]
    b = A.to_chat(base(tools=start + [tool("WebFetch", defer_loading=True)], messages=[u, use, got]))[0]
    front = lambda p: [t["function"]["name"] for t in p["tools"] if t["function"]["name"] not in p["_later"]]
    ok(front(a) == front(b) == ["Read", "ToolSearch"], "a found tool does not change the tool list at the start")
    r, d = b["messages"][-2:]
    ok(r["role"] == "tool" and "Found and loaded: WebFetch." in r["content"] and d["role"] == "system" and '"name": "WebFetch"' in d["content"]
       and '"parameters"' in d["content"] and "<function={function-name}>" in d["content"], "its definition stands in a system message after the search's result")
    twice = A.to_chat(base(tools=start + [tool("WebFetch", defer_loading=True)], messages=[u, use, got, use, got]))[0]["messages"]
    ok(sum('"parameters"' in (m["content"] or "") for m in twice) == 1, "found again: its definition is not repeated")
    ok("WebFetch" in [t["function"]["name"] for t in b["tools"]] and b["_withheld"] == {"Placeholder"}, "it can be called; one never found cannot")
    refused(base(tools=start, messages=[u, use, got]), ["WebFetch", "tools"], "a reference to a tool that is not there")
    # in and out by system messages
    ref = lambda kind, n: {"role": "system", "content": [{"type": kind, "tool": {"type": "tool_reference", "name": n}}]}
    p = A.to_chat(base(tools=start, messages=[u, ref("tool_removal", "Read")]))[0]
    ok("Read" in p["_withheld"] and "not available" in p["messages"][-1]["content"] and front(p) == ["Read", "ToolSearch"], "tool_removal")
    p = A.to_chat(base(tools=start, messages=[u, ref("tool_removal", "Read"), {"role": "assistant", "content": "ok"}, u, ref("tool_addition", "Read")]))[0]
    ok("Read" not in p["_withheld"], "tool_addition brings it back")
    d = {"role": "system", "content": [{"type": "tool_addition", "tool": {"type": "tool_definition", "definition": tool("db")}}, {"type": "text", "text": "For the figures."}]}
    p = A.to_chat(base(tools=start, messages=[u, d]))[0]
    ok("db" in [t["function"]["name"] for t in p["tools"]] and "db" in p["_later"] and '"name": "db"' in p["messages"][-1]["content"], "a tool defined in a message")
    p = A.to_chat(base(messages=[u, d]))[0]
    ok(front(p) == ["db"], "with no other tool it goes to the start, where the model learns how to call")
    refused(base(tools=[tool("x")], tool_choice={"type": "any"}, messages=[u, ref("tool_removal", "x")]), ["none is available"], "tool_choice any with every tool taken away")
    p = A.to_chat(base(tools=[tool("x", defer_loading=True)]))[0]
    ok(front(p) == ["x"] and not p["_withheld"], "only deferred tools: shown at the start")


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
    for th, oc, want in ((None, None, ("off", False)), ({"type": "disabled"}, None, ("off", False)), ({"type": "adaptive"}, None, (None, True)),
                         ({"type": "adaptive"}, {"effort": "max"}, ("xhigh", True)), ({"type": "adaptive"}, {"effort": "medium"}, ("high", True)),
                         ({"type": "enabled", "budget_tokens": 2048}, None, ("low", True)),
                         ({"type": "enabled", "budget_tokens": 10000}, None, ("high", True)),
                         ({"type": "enabled", "budget_tokens": 32000}, None, ("xhigh", True)),
                         ({"type": "adaptive", "display": "omitted"}, {"effort": "low"}, ("low", "omitted")), ({"type": "between_tools"}, None, ("off", False)), (None, {"effort": "low"}, ("low", False))):
        b = base(**({"thinking": th} if th else {}), **({"output_config": oc} if oc else {}))
        p, o = A.to_chat(b)
        ok((p.get("reasoning_effort"), o["show_thinking"]) == want and bool(p.get("_no_think")) == (th is None or th["type"] in ("disabled", "between_tools")),
           f"thinking {th} effort {oc}", (p.get("reasoning_effort"), o["show_thinking"], p.get("_no_think")))
    on, off = (A.to_chat(base(output_config={"effort": "high"}, **k))[0] for k in ({"thinking": {"type": "adaptive"}}, {}))
    ok(on["reasoning_effort"] == off["reasoning_effort"] == "high" and off["_no_think"], "with and without thinking: the same effort in the prompt, so the same prefix")
    p, _ = A.to_chat(base(output_config={"format": {"type": "json_schema", "schema": {"type": "object"}}}))
    ok(p["response_format"] == {"type": "json_schema", "json_schema": {"name": "output", "schema": {"type": "object"}}}, "output_config.format to response_format")
    system_messages()
    deferred_tools()
    # refused
    refused({"model": "m", "messages": [{"role": "user", "content": "hi"}]}, ["max_tokens"], "no max_tokens")
    refused(base(messages=[]), ["messages"], "no messages")
    refused(base(messages=[{"role": "robot", "content": "x"}]), ["role"], "an unknown role in messages")
    refused(base(messages=[{"role": "system", "content": "x"}, {"role": "user", "content": "hi"}]), ["first"], "a system message that comes first")
    refused(base(messages=[{"role": "user", "content": [{"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": ""}}]}]),
            ["document", "not supported"], "a PDF document")
    refused(base(messages=[{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/gif", "data": ""}}]}]),
            ["image/gif"], "a GIF image")
    refused(base(tools=[{"type": "web_search_20250305", "name": "web_search"}]), ["web_search_20250305", "does not have"], "a server tool")
    refused(base(tool_choice={"type": "any"}), ["needs tools"], "tool_choice any without tools")
    refused(base(thinking={"type": "sometimes"}), ["thinking"], "an unknown thinking type")
    refused(base(output_config={"effort": "huge"}), ["effort"], "an unknown effort")
    refused(base(output_config={"effort": ["low"]}), ["effort"], "an effort that is no text")
    refused(base(messages=[{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": [{"type": "tool_reference", "tool_name": ["x"]}]}]}]),
            ["no tool called"], "a tool_reference whose name is no text")
    q = {"role": "user", "content": "One sentence about cats."}
    refused(base(messages=[q, {"role": "assistant", "content": "Dogs, unlike cats,"}]), ["prefill", "end with a user message"], "prefill: it would not be continued")
    refused(base(messages=[{"role": "user", "content": []}]), ["at least one user message"], "only an empty message")
    refused(base(mcp_servers=[{"type": "url", "url": "http://x", "name": "x"}]), ["mcp_servers"], "MCP servers")
    refused(base(thread={"type": "create"}), ["thread"], "a conversation kept by the server")
    try:
        A.to_chat(base(thread={"type": "create"}))
    except A.ApiError as e:
        ok(A.error(400, str(e), e.details)["error"]["details"] == {"error_code": "thread_unsupported_request", "unsupported": ["thread"]},
           "with the code at which the SDKs' tool runners go on without it")
    refused(base(container={"skills": [{"type": "anthropic", "skill_id": "xlsx"}]}), ["skills"], "skills")
    ok(A.to_chat(base(mcp_servers=[], container="c1", service_tier="auto", speed="fast", inference_geo=None, diagnostics={"previous_message_id": None}, betas=["x"],
                      context_management={"edits": []}))[0]["messages"], "fields that change nothing here are accepted")
    ok(A.to_chat(base(output_format={"type": "json_schema", "schema": {"type": "object"}}))[0]["response_format"]["type"] == "json_schema", "output_format, the earlier name")
    d = A.to_chat(base(messages=[{"role": "user", "content": [
        {"type": "document", "title": "Notes", "source": {"type": "text", "media_type": "text/plain", "data": "Buy milk."}}, {"type": "text", "text": "What to buy?"}]}]))[0]
    ok(d["messages"][0]["content"] == "Notes\nBuy milk.\nWhat to buy?", "a document of plain text is read")
    d = A.to_chat(base(messages=[{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": [
        {"type": "search_result", "source": "a.md", "title": "A", "content": [{"type": "text", "text": "It is 7."}]}]}]}]))[0]
    ok(d["messages"][0]["content"] == "A\na.md\nIt is 7.", "a search result in a tool result")
    # ---- answers ------------------------------------------------------------------------------------------------
    rep = Reply("Weather, so a tool.", "Checking.", [CALL])
    shown, hidden = {"show_thinking": True}, {"show_thinking": False}
    msg = A.message("msg_1", "m", rep, R, "tool_calls", shown)
    ok([b["type"] for b in msg["content"]] == ["thinking", "text", "tool_use"], "blocks: thinking, text, tool_use")
    ok(msg["content"][2] == {"type": "tool_use", "id": "toolu_abc123", "name": "get_weather", "input": {"city": "Paris"}}, "tool_use block")
    ok(msg["content"][0]["signature"] == A.signature("Weather, so a tool."), "thinking signature made by Neo")
    ok((msg["stop_reason"], msg["stop_sequence"]) == ("tool_use", None), "stop_reason tool_use")
    ok(msg["usage"] == {"input_tokens": 30, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 70, "output_tokens": 12},
       "usage: tokens read, reused as cache reads, written")
    ok(A.message("x", "m", Reply("r", "t"), R, "stop", hidden)["content"] == [{"type": "text", "text": "t"}], "thinking hidden when not asked")
    ok(A.message("x", "m", Reply("", "t"), dict(R, stop_hit="END"), "stop", hidden)["stop_reason"] == "stop_sequence" and
       A.message("x", "m", Reply("", "t"), dict(R, stop_hit="END"), "stop", hidden)["stop_sequence"] == "END", "stop_sequence and which")
    ok(A.message("x", "m", Reply("", "t"), R, "length", hidden)["stop_reason"] == "max_tokens", "length to max_tokens")
    ok(A.message("x", "m", Reply("", "t"), dict(R, limit=12), "length", hidden)["stop_reason"] == "max_tokens" and
       A.message("x", "m", Reply("", "t"), dict(R, limit=50), "length", hidden)["stop_reason"] == "model_context_window_exceeded",
       "an answer cut off before its max_tokens: the context is full")
    ok(A.message("x", "m", Reply("", "t"), R, "stop", hidden)["stop_reason"] == "end_turn", "stop to end_turn")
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
    # a call that max_tokens cut off: its raw text is not given as the answer
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    import tool_calls
    td = [{"type": "function", "function": {"name": "Write", "parameters": {"type": "object", "properties": {"text": {"type": "string"}}}}}]
    for drop, want in ((True, "I will write it."), (False, "I will write it.\n<tool_call>\n<function=Write>\n<parameter=text>\nline 1")):
        r = tool_calls.Reply(td)
        r.drop_cut = drop
        r.text("content", "I will write it.\n" + tool_calls.OPEN + "\n<function=Write>\n<parameter=text>\nline 1")
        ok(r.finish("length") == "length" and r.content == want and not r.calls, f"a cut call {'is left out' if drop else 'in the OpenAI API: as before'}", repr(r.content))
    # display: omitted (Claude Code's default): an empty block whose signature brings the reasoning back with the next turn
    for count in (False, True):
        s3, ev = Sink(), None
        ev = A.Events(s3, "omitted", count)
        ev.start("msg_1", "m", 100)
        think = "Weather, so a tool. " * 40 + "\u00e9\u4e2d"
        for i in range(0, len(think), 30):
            ev.emit("reasoning", think[i:i + 30])
        ev.emit("content", "Checking.")
        ev.finish(R, "stop")
        b = rebuild(s3.events)["content"]
        est = sum(e.get("delta", {}).get("estimated_tokens", 0) for e in s3.events)
        ok(b[0]["thinking"] == "" and b[1]["text"] == "Checking." and "Weather" not in json.dumps(s3.events), "thinking omitted: no text of it is sent")
        ok((est == 200) == count, "a running estimate only for a client that asks", est)
        back = A.to_chat(base(messages=[{"role": "user", "content": "x"}, {"role": "assistant", "content": b}, {"role": "user", "content": "y"}]))[0]
        ok(back["messages"][1]["reasoning_content"] == think, "the block sent back has the reasoning")
    ok(A.message("x", "m", Reply("why", "t"), R, "stop", {"show_thinking": "omitted"})["content"][0]["thinking"] == "", "omitted, not streamed")
    ok(A.carried("neo2***") == "" and A.carried("EqQBCg") == "" and A.carried(None) == "", "a signature that is not Neo's is ignored")
    ok(A.usage(dict(R, timings={"prompt_n": 0}))["input_tokens"] == 1 and A.usage(dict(R, n_think=5))["output_tokens_details"] == {"thinking_tokens": 5}, "usage: never 0 read; thinking tokens")
    e = A.error(529, "The model is still loading")
    ok(e.pop("request_id").startswith("req_") and e == {"type": "error", "error": {"type": "overloaded_error", "message": "The model is still loading"}},
       "error shape, 529 overloaded")
    p, o = A.to_chat(base(max_tokens=0))
    m0 = A.message("x", "m", Reply("", "t"), dict(R, limit=1), "length", o)
    ok(p["max_tokens"] == 1 and m0["content"] == [] and m0["stop_reason"] == "max_tokens" and m0["usage"]["output_tokens"] == 0, "max_tokens 0: the prompt is read, nothing written")
    ok(A.error(401, "x")["error"]["type"] == "authentication_error" and A.error(404, "x")["error"]["type"] == "not_found_error"
       and A.error(413, "x")["error"]["type"] == "request_too_large" and A.error(500, "x")["error"]["type"] == "api_error", "error types by status")
    ok(re.search(r"prompt is too long: (\d+) tokens > (\d+) maximum", A.too_long(70000, 65515)).groups() == ("70000", "65515"),
       "a prompt that does not fit: the words clients look for")
    ok(A.model("neo", 65515)["max_input_tokens"] == 65515, "the model's longest prompt")
    ml = A.models("neo")
    ok(ml["data"][0]["type"] == "model" and ml["first_id"] == ml["last_id"] == "neo" and ml["has_more"] is False, "the model list's shape")
    print("PASS" if not bad else f"FAIL ({bad})")
    sys.exit(1 if bad else 0)


main()
