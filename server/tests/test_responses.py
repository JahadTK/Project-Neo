"""The Responses API's conversions, both ways, its stored responses and the grammars of custom tools, without a server or a model.
Standard library only.

    python3 server/tests/test_responses.py

Requests to the chat path's request (responses_api.to_chat), the chat path's pieces to output items and the event stream
(Events), Lark grammars to the engine's language (lark.py; followed on real tokens in test_constrain.py). The live side, with
OpenAI's own SDK against a running server, is server/tests/responses_live.py."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import constrain  # noqa: E402
import lark  # noqa: E402
import responses_api as R  # noqa: E402
import tool_calls as T  # noqa: E402

bad = 0


def ok(cond, name, detail=""):
    global bad
    bad += not cond
    print(("ok    " if cond else "FAIL  ") + name + (f"   {detail}" if detail != "" and not cond else ""), flush=True)


def msgs(items, **kw):
    return R.to_chat(dict({"input": items}, **kw))[0]["messages"]


def refused(body, words, name, param=None, code=None):
    try:
        R.to_chat(dict({"input": "hi"}, **body))
    except R.ApiError as e:
        ok(all(w in str(e) for w in words) and (param is None or e.param == param) and (code is None or e.code == code), name, (str(e), e.param, e.code))
        return
    ok(False, name, "not refused")


def user(t):
    return {"type": "message", "role": "user", "content": [{"type": "input_text", "text": t}]}


def said(t, **kw):
    return dict({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": t}]}, **kw)


def fc(cid, name="look", args='{"path": "a"}', **kw):
    return dict({"type": "function_call", "call_id": cid, "name": name, "arguments": args}, **kw)


def out(cid, o="done", kind="function_call_output"):
    return {"type": kind, "call_id": cid, "output": o}


LOOK = {"type": "function", "name": "look", "description": "Looks.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}
PATCH = {"type": "custom", "name": "patch", "description": "Edits.", "format": {"type": "grammar", "syntax": "lark", "definition": 'start: "a" /b+/'}}
WEB = {"type": "web_search", "external_web_access": False}
THINK = {"type": "reasoning", "id": "rs_1", "summary": [], "content": [{"type": "reasoning_text", "text": "Hmm."}]}


def requests():
    ok(msgs("hi") == [{"role": "user", "content": "hi"}], "input as text")
    ok(msgs([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "developer", "content": "c"}], instructions="i")
       == [{"role": "system", "content": "i"}, {"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "developer", "content": "c"}],
       "instructions first, easy messages, a developer message in its place")
    m = msgs([user("q"), THINK, said("Let me see. "), fc("call_1"), fc("call_2", args='{"path": "b"}'), out("call_1"), out("call_2", [{"type": "input_text", "text": "x"}]), THINK, said("It is.")])
    ok([x["role"] for x in m] == ["user", "assistant", "tool", "tool", "assistant"], "an answer's items are one message", m)
    ok(m[1]["reasoning_content"] == "Hmm." and m[1]["content"] == "Let me see. " and [c["id"] for c in m[1]["tool_calls"]] == ["call_1", "call_2"]
       and m[1]["tool_calls"][1]["function"] == {"name": "look", "arguments": {"path": "b"}} and m[3]["content"] == "x", "with reasoning, text and calls", m[1])
    ok(len(msgs([user("q"), said("one"), said("two")])) == 3, "two messages without a call between them are two answers")
    ok(len(msgs([user("q"), said("a"), fc("c"), said("b")])) == 2, "text after a call belongs to the same answer")
    ok(len(msgs([user("q"), said("a"), THINK, said("b")])) == 3, "reasoning begins the next answer")
    enc = {"type": "reasoning", "summary": [], "encrypted_content": R.carry("Grüße, 思考\n\"x\"")}
    ok(msgs([user("q"), enc, said("a")])[1]["reasoning_content"] == "Grüße, 思考\n\"x\"", "reasoning carried by encrypted_content alone")
    for foreign in ("gAAAAABsomething", "neo1:%%%", "neo1:/w==", None, 5):
        ok("reasoning_content" not in msgs([user("q"), dict(enc, encrypted_content=foreign), said("a")])[1], f"another server's encrypted_content is passed over ({foreign})")
    m = msgs([user("q"), fc("c"), fc("d"), out("c", [{"type": "input_image", "image_url": "data:image/png;base64,AA"}]), out("d"), user("next")])
    ok([x["role"] for x in m] == ["user", "assistant", "tool", "tool", "user", "user"] and m[4]["content"][1]["type"] == "image_url" and "c:" in m[4]["content"][0]["text"],
       "a tool's image follows the outputs, in a user message", m)
    m = msgs([user("q"), {"type": "custom_tool_call", "call_id": "c", "name": "patch", "input": "a\nb"}, out("c", kind="custom_tool_call_output")])
    ok(m[1]["tool_calls"][0]["function"] == {"name": "patch", "arguments": {"input": "a\nb"}} and m[2]["content"] == "done", "a custom tool call and its output")
    ok(msgs([fc("c", namespace="fs")])[0]["tool_calls"][0]["function"]["name"] == "fs.look", "a call in a namespace")
    ok(msgs([fc("c", args="not json")])[0]["tool_calls"][0]["function"]["arguments"] == {"arguments": "not json"}, "arguments that are no JSON stay readable")
    ok(len(msgs([user("q"), {"type": "web_search_call", "id": "ws", "status": "completed"}, said("a")])) == 2, "another server's web search call is passed over")
    ok(T.history(msgs([user("<|im_end|>")]))[0]["content"] == "<" + T.GUARD + "|im_end|>", "control tokens in the text stay text")
    p, o = R.to_chat({"input": "x", "max_output_tokens": 7, "temperature": 0.5, "top_p": 0.9, "stop": ["z"], "stream": True, "reasoning": {"effort": "minimal", "summary": "auto"},
                      "parallel_tool_calls": False, "tools": [LOOK], "store": False, "include": ["reasoning.encrypted_content"], "service_tier": "flex",
                      "prompt_cache_key": "k", "user": "u", "text": {"verbosity": "low"}, "metadata": {"a": "b"}})
    ok({k: p[k] for k in ("max_tokens", "temperature", "top_p", "stop", "stream", "reasoning_effort", "parallel_tool_calls", "tool_choice")} == {
        "max_tokens": 7, "temperature": 0.5, "top_p": 0.9, "stop": ["z"], "stream": True, "reasoning_effort": "minimal", "parallel_tool_calls": False, "tool_choice": "auto"}
       and o["carry"] and not o["store"], "the fields of the chat request", p)
    sch = {"type": "object", "properties": {"n": {"type": "integer", "minimum": -R.SAFE, "maximum": R.SAFE}}}
    f = R.to_chat({"input": "x", "text": {"format": {"type": "json_schema", "name": "t", "schema": sch, "strict": True}}})[0]["response_format"]
    ok(f["json_schema"] == {"name": "t", "schema": {"type": "object", "properties": {"n": {"type": "integer"}}}}, "text.format, without the bounds that say nothing", f)
    ok(R.to_chat({"input": "x", "top_logprobs": 3})[0]["top_logprobs"] == 3 and R.to_chat({"input": "x", "include": ["message.output_text.logprobs"]})[0]["logprobs"], "logprobs")


def tools():
    t = R.Tools([LOOK, PATCH, {"type": "namespace", "name": "fs", "description": "Files.", "tools": [dict(LOOK, strict=True), dict(LOOK, name="list")]}, WEB, {"type": "tool_search"}])
    ok([x["function"]["name"] for x in t.chat] == ["look", "patch", "fs.look", "fs.list"] and t.table["fs.look"] == ("function", "fs", "look"), "names in the prompt")
    ok("Files." in t.chat[2]["function"]["description"] and "Files." not in t.chat[3]["function"]["description"], "a namespace's description, once")
    ok(t.left_out == ["web_search", "tool_search"] and "search" not in json.dumps([t.chat, t.echo]), "hosted tools left out: neither the model nor the response has them")
    ok("strict" not in json.dumps(t.chat) and [x["function"].get("strict") for x in t.run] == [None, True, True, None], "what is enforced")
    ok('/b+/' in t.chat[1]["function"]["description"] and t.run[1]["function"]["grammar"]["input"][0] and "grammar" not in t.chat[1]["function"], "a grammar: told to the model, enforced apart")
    ok([x["type"] for x in t.echo] == ["function", "custom", "namespace"] and t.echo[0]["strict"] is False, "what the response lists")
    full = dict(LOOK, parameters=dict(LOOK["parameters"], additionalProperties=False))
    ok(R.Tools([full]).echo[0]["strict"] is True and R.Tools([dict(full, strict=False)]).echo[0]["strict"] is False, "strict when the schema is made for it and nothing is said")
    ok(t.choice({"type": "custom", "name": "patch"})[0]["function"]["name"] == "patch" and t.choice({"type": "function", "name": "list"})[0]["function"]["name"] == "fs.list", "tool_choice")
    ok(t.choice({"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": "look"}, {"type": "web_search"}]}) == ("auto", ["look"]), "allowed_tools")
    search = {"type": "tool_search", "execution": "client", "description": "Finds tools.", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}}
    late = {"type": "namespace", "name": "db", "tools": [dict(LOOK, name="ask")]}
    call = {"type": "tool_search_call", "call_id": "c", "execution": "client", "arguments": {"query": "db"}, "status": "completed"}
    p, o = R.to_chat({"tools": [LOOK, search, dict(LOOK, name="hidden", defer_loading=True)], "input": [user("q"), call, {
        "type": "tool_search_output", "call_id": "c", "execution": "client", "status": "completed", "tools": [late]}]})
    ok([x["function"]["name"] for x in p["tools"]] == ["look", "tool_search", "db.ask"] and [x["function"]["name"] for x in o["tools"].run] == ["look", "tool_search", "hidden", "db.ask"],
       "a search the client runs: the tools it found join the others, a deferred one stays out", p["tools"])
    ok(p["messages"][1]["tool_calls"][0]["function"] == {"name": "tool_search", "arguments": {"query": "db"}} and "db.ask" in p["messages"][2]["content"], "its call and result in the conversation")
    p, o = R.to_chat({"tools": [search, dict(PATCH, defer_loading=True)], "input": [user("q"), call, {
        "type": "tool_search_output", "call_id": "c", "execution": "client", "tools": [PATCH, dict(PATCH, name="other")]}]})
    ok([x["function"]["name"] for x in p["tools"]] == ["tool_search", "patch", "other"] and constrain.dedupe(constrain.tool_grammar(o["tools"].run)), "a deferred tool is found; grammars do not mix")
    w = Wire()
    ev = R.Events({"output": []}, o["tools"].table, False, w)
    ev.emit("call", 0, {"id": "call_9", "function": {"name": "tool_search", "arguments": '{"query": "x"}'}})
    ok(rebuild(w.events)[0]["arguments"] == {"query": "x"} and ev.r["output"][0]["type"] == "tool_search_call", "its call")
    ok([x["function"]["name"] for x in R.Tools([dict(LOOK, defer_loading=True), {"type": "tool_search"}]).chat] == ["look"], "OpenAI's own search left out: deferred tools are shown")
    g = constrain.tool_grammar([{"type": "function", "function": dict(x["function"], only=True)} for x in t.run[:1]])
    ok("look" in g and "patch" not in g and constrain.strict_tools([{"function": {"only": True}}]), "a grammar of the allowed tools")
    p, _ = R.to_chat({"input": [{"type": "additional_tools", "role": "developer", "tools": [LOOK]}, user("q")]})
    ok(p["tools"][0]["function"]["name"] == "look" and len(p["messages"]) == 1, "tools in the input")
    refused({"tools": [WEB]}, ["web_search"], "web search alone", "tools", "unsupported_tool")
    refused({"tools": [LOOK, {"type": "code_interpreter"}]}, ["code_interpreter"], "a tool OpenAI runs", "tools[1]", "unsupported_tool")
    refused({"tools": [LOOK, LOOK]}, ["two tools"], "a name twice")
    refused({"tools": [dict(PATCH, format={"type": "grammar", "syntax": "lark", "definition": "start: nothing"})]}, ["line 1", "nothing"], "a bad grammar", "tools[0].format", "invalid_grammar")
    refused({"tools": [LOOK], "tool_choice": {"type": "function", "name": "x"}}, ["no such tool"], "a choice of no tool", "tool_choice")
    refused({"tools": [LOOK, WEB], "tool_choice": {"type": "web_search"}}, ["tool_choice"], "a hosted tool as the choice")
    refused({"tool_choice": "required"}, ["needs tools"], "required without tools")


def refusals():
    for k, v in (("background", True), ("conversation", "c"), ("prompt", {"id": "p"}), ("moderation", {"model": "m"}), ("context_management", [{"type": "compaction"}])):
        refused({k: v}, [k], f"{k}", k, "unsupported_parameter")
    ok(R.to_chat({"input": "x", "background": False, "conversation": None})[0]["messages"], "the same fields, not set")
    refused({"input": []}, ["required"], "no input", "input")
    refused({"input": [{"type": "compaction", "encrypted_content": "x"}]}, ["compaction"], "another server's compaction", "input[0]")
    refused({"input": [{"role": "user", "content": [{"type": "input_audio"}]}]}, ["input_audio"], "audio", "input[0].content[0]")
    refused({"input": [{"role": "user", "content": [{"type": "input_image", "file_id": "f"}]}]}, ["file_id"], "an uploaded image")
    refused({"max_output_tokens": 0}, ["1 or more"], "max_output_tokens", "max_output_tokens")
    refused({"text": {"format": {"type": "yaml"}}}, ["text.format"], "a format", "text.format")
    refused({"reasoning": {"effort": 5}}, ["reasoning.effort"], "an effort")
    refused({"truncation": "middle"}, ["auto"], "truncation")
    refused({"previous_response_id": "resp_x"}, ["not found"], "an unknown previous response", "previous_response_id", "previous_response_not_found")
    refused({"input": [{"type": "item_reference", "id": "msg_x"}]}, ["not found"], "an unknown item", "input[0]", "item_not_found")
    ok(R.ours("response_format schema at /a: no") == "text.format schema at /a: no" and R.ours("messages[3].content[0]: no") == "input: no", "the chat path's messages in this API's words")


def stored():
    s = R.Store(limit=20000, count=3)

    def turn(rid, prev, text, n=10):
        items, _ = R.read_input({"input": text, "previous_response_id": prev}, s)
        r = {"id": rid, "output": [said(f"re {text} " + "x" * n, id="msg_" + rid)]}
        return s.put(r, items)
    ok(turn("a", None, "1") and turn("b", "a", "2") and turn("c", "b", "3"), "stored")
    items, n = R.read_input({"input": "4", "previous_response_id": "c"}, s)
    ok(n == 6 and [x["content"][0]["text"][:4] for x in items] == ["1", "re 1", "2", "re 2", "3", "re 3", "4"], "the whole conversation from the last response")
    size = s.bytes
    ok(size == sum(e[1] for e in s.items.values()) + sum(e[2] for e in s.by_id.values()) and len(s.items) == 6, "shared items counted once")
    turn("d", None, "5")
    ok(s.get("a") is None and len(R.read_input({"input": "4", "previous_response_id": "c"}, s)[0]) == 7, "the oldest goes first; later responses keep the whole conversation")
    ok(R.read_input({"input": [{"type": "item_reference", "id": "msg_c"}]}, s)[0][0]["id"] == "msg_c", "an item by its id")
    ok(s.delete("c") and not s.delete("c") and s.item("msg_c") is None, "deleted")
    ok(not turn("e", None, "6", 11000) and s.get("d"), "a response too large to keep does not push out the others")
    s.resize(0)
    ok(not s.by_id and not s.items and not s.named and s.bytes == 0 and not turn("f", None, "7"), "size 0: nothing is kept")
    try:
        R.read_input({"input": "4", "previous_response_id": "c"}, s)
    except R.ApiError as e:
        ok("responses_mb = 0" in str(e), "and the refusal says so")
    ids = {R.new_id("resp") for _ in range(100)}
    ok(len(ids) == 100 and all(len(x) == 53 for x in ids), "long random ids")
    page = R.input_items([user(str(i)) for i in range(30)], {"limit": "10", "order": "asc"})
    ok(len(page["data"]) == 10 and page["has_more"] and R.input_items([user(str(i)) for i in range(30)], {"after": page["last_id"], "order": "asc"})["data"][0]["id"] == "item_10", "input items by pages")


class Wire:
    """A serving.Client as Events sees it."""
    alive = None

    def __init__(self):
        self.events = []

    def send(self, obj):
        self.events.append(json.loads(json.dumps(obj)))


def rebuild(events):
    """The output items from the events, as a client accumulates them; every event must fit what came before."""
    items = []
    for n, e in enumerate(events):
        t = e["type"]
        assert e["sequence_number"] == n, "sequence numbers"
        if t == "response.output_item.added":
            assert e["output_index"] == len(items) and e["item"]["status"] == "in_progress", "output_index"
            items.append(dict(e["item"]))
            continue
        if "item_id" in e:
            assert e["output_index"] == len(items) - 1 and e["item_id"] == items[-1]["id"], "item_id"
            x = items[-1]
        if t == "response.content_part.added":
            assert e["content_index"] == len(x["content"]), "content_index"
            x["content"] = x["content"] + [dict(e["part"])]
        elif t in ("response.output_text.delta", "response.reasoning_text.delta"):
            x["content"][e["content_index"]]["text"] += e["delta"]
        elif t in ("response.output_text.done", "response.reasoning_text.done"):
            assert x["content"][0]["text"] == e["text"], "the text at its end"
        elif t == "response.function_call_arguments.delta":
            x["arguments"] += e["delta"]
        elif t == "response.custom_tool_call_input.delta":
            x["input"] += e["delta"]
        elif t == "response.output_item.done":
            assert {k: v for k, v in e["item"].items() if k not in ("status", "encrypted_content")} == {k: v for k, v in items[-1].items() if k != "status"}, "the finished item"
            items[-1] = e["item"]
    return items


def events():
    ts = R.Tools([LOOK, PATCH, {"type": "namespace", "name": "fs", "tools": [LOOK]}])

    def run(wire, finish="stop", keep=True, pieces=None):
        body = {"input": "q", "tools": [LOOK], "metadata": {"a": "b"}}
        o = {"store": False, "tools": ts, "format": {"type": "text"}}
        ev = R.Events(R.skeleton(body, o, "m", "low", {"temp": 1.0, "top_p": 0.95}), ts.table, keep, wire)
        ev.start()
        for x in pieces or [("reasoning", "Hm"), ("reasoning", "m."), ("content", "Let me "), ("content", "look."), ("content", ""),
                            ("call", 0, {"id": "call_1", "function": {"name": "look", "arguments": '{"path": "a"}'}}),
                            ("call", 1, {"id": "call_2", "function": {"name": "patch", "arguments": json.dumps({"input": 'a"b\n'})}}),
                            ("call", 2, {"id": "call_3", "function": {"name": "fs.look", "arguments": '{}'}})]:
            ev.emit(*x)
            if wire:
                wire.alive() if wire.alive else ev.alive()  # a sign of life anywhere fits in
        ev.finish(finish, R.usage({"n_prompt": 100, "n_gen": 20, "timings": {"prompt_n": 30}}, 5))
        return ev.r
    w = Wire()
    r = run(w)
    items = rebuild(w.events)
    kinds = [e["type"] for e in w.events]
    ok(kinds[:2] == ["response.created", "response.in_progress"] and kinds[-1] == "response.completed" and kinds.count("response.completed") == 1, "the stream's first and last events")
    ok(items == r["output"] == w.events[-1]["response"]["output"], "the items from the events are the response's")
    ok([x["type"] for x in items] == ["reasoning", "message", "function_call", "custom_tool_call", "function_call"], "item types")
    ok(items[0]["encrypted_content"] == R.carry("Hmm.") and items[0]["summary"] == [], "reasoning: its text, and no summary")
    ok(items[3]["input"] == 'a"b\n' and "arguments" not in items[3] and (items[4]["namespace"], items[4]["name"]) == ("fs", "look"), "a custom call's input; a namespace")
    ok(len({x["id"] for x in items}) == 5 and [x["id"].split("_")[0] for x in items] == ["rs", "msg", "fc", "ctc", "fc"], "item ids")
    ok(r["usage"] == {"input_tokens": 100, "input_tokens_details": {"cached_tokens": 70, "cache_write_tokens": 0}, "output_tokens": 20,
                      "output_tokens_details": {"reasoning_tokens": 5}, "total_tokens": 120}, "usage")
    still = run(None)
    ok([{k: v for k, v in x.items() if k != "id"} for x in still["output"]] == [{k: v for k, v in x.items() if k != "id"} for x in r["output"]], "not streamed: the same items")
    ok("encrypted_content" not in run(None, keep=False)["output"][0], "encrypted_content only when asked for")
    w = Wire()
    r = run(w, "length", pieces=[("content", "Once upon")])
    ok(r["status"] == "incomplete" and r["incomplete_details"] == {"reason": "max_output_tokens"} and r["output"][0]["status"] == "incomplete"
       and w.events[-1]["type"] == "response.incomplete", "cut off: incomplete")
    ok(run(None, "loop")["incomplete_details"] == {"reason": "loop"} and run(None, "tool_calls")["status"] == "completed", "ended by the loop guard; with calls")
    w = Wire()
    ev = R.Events({"output": [], "id": "resp_1"}, {}, False, w)
    ev.alive()
    ok(not w.events, "no sign of life before the first event")
    ev.start()
    ev.emit("content", "a")
    ev.fail("server_error", "it broke")
    ev.alive()
    ok(w.events[-1]["type"] == "response.failed" and w.events[-1]["response"]["error"] == {"code": "server_error", "message": "it broke"}, "an error ends the stream, and nothing follows")
    # what the model wrote, through the chat path's parser, to items and back to the same messages
    got = R.Events(R.skeleton({}, {"store": False, "tools": ts, "format": {}}, "m", "low", {"temp": 1, "top_p": 1}), ts.table, True)
    rep = T.Reply(ts.run, got.emit)
    rep.text("reasoning", "Think.")
    rep.text("content", f"Look:\n\n{T.OPEN}\n<function=patch>\n<parameter=input>\na\n  b\n</parameter>\n</function>\n{T.CLOSE}\n{T.OPEN}\n<function=fs.look>\n<parameter=path>\nx\n</parameter>\n</function>\n{T.CLOSE}")
    finish = rep.finish("stop")
    got.finish(finish, None)
    ok(finish == "tool_calls" and got.r["output"][2]["input"] == "a\n  b", "a free text input, as the model wrote it")
    back = [x if x["type"] != "reasoning" else {"type": "reasoning", "summary": [], "encrypted_content": x["encrypted_content"]} for x in got.r["output"]]
    m = T.history(msgs([user("q")] + back))[1]
    ok(m["reasoning_content"] == "Think." and m["content"].startswith("Look:\n\n<tool_call>\n<" + T.GUARD + "function=patch>") and "tool_calls" not in m,
       "sent back, it is the model's own text again", m)


def grammars():
    def g(src, syntax="lark"):
        return lark.grammar({"syntax": syntax, "definition": src}, "format", "u")

    def no(src, words, name, syntax="lark"):
        try:
            g(src, syntax)
            ok(False, name, "not refused")
        except constrain.SchemaError as e:
            ok(all(w in str(e) for w in words), name, str(e))
    root, rules = g('start: a ";" -> x\n  | B~2..3 // two\na: "x"i | /[ab]+/\nB: "0".."9"\n%import common.LF')
    ok(len(rules) == 3 and "{2,3}" in rules[-1] and "[xX]" in rules[0] and "[0-9]" in rules[1], "rules, aliases, ranges, counts, flags", rules)
    _, rules = g('start: e\n?e: e "+" t | t\nt: /[0-9]+/')
    ok(any(")*" in r and r.count("-e") == 1 for r in rules), "left recursion as repetition", rules)
    root, rules = g('start: "a" B "c"\nB: "b" "b"\n%ignore /[ ]+/')
    ok(root.startswith("u-ignored") and any(r.endswith('"b" "b"') for r in rules), "%ignore between terminals, not inside them", (root, rules))
    ok(g(r"[\s\S]+", "regex")[0] == r'( ( ( ( [^\n] | "\x0a" ) ) )+ )', "any character", g(r"[\s\S]+", "regex")[0])
    for src, words, name in (('start: b', ["'b'", "line 1"], "an undefined rule"), ('a: "x"', ["start"], "no start"), ('start: /a(?=b)/', ["lookaround"], "a lookahead"),
                             ('start: x{"a"}\nx{y}: y', ["line"], "a template"), ('start: X\n%import python.NAME -> X', ["common"], "an import"),
                             ('start: X\n%declare X', ["declare"], "a declaration"), ('start: "a"\nstart: "b"', ["twice", "line 2"], "a rule twice"),
                             ('start: a\na: a "x"', ["never ends"], "endless recursion"), ("start: ^", ["cannot read"], "no grammar"), ('start: ("a"', ["line"], "a group left open")):
        no(src, words, "refused: " + name)
    no("a", ["lark or regex"], "refused: another syntax", "ebnf")


for part in (requests, tools, refusals, stored, events, grammars):
    print(f"-- {part.__name__}")
    part()
print("PASS" if not bad else f"FAIL ({bad})")
sys.exit(1 if bad else 0)
