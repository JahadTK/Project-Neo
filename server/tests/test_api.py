"""The HTTP side against a running server: errors, queue, clients that leave, tool_choice, long reads. Standard library only.

    python3 server/tests/test_api.py http://127.0.0.1:8094 [API_KEY]"""
import http.client
import json
import socket
import sys
import threading
import time
from urllib.parse import urlparse

U = urlparse(sys.argv[1])
KEY = sys.argv[2] if len(sys.argv) > 2 else ""
HEAD = {"Content-Type": "application/json", **({"Authorization": "Bearer " + KEY} if KEY else {})}
bad = 0


def ok(cond, name, detail=""):
    global bad
    bad += not cond
    print(("ok    " if cond else "FAIL  ") + name + (f"   {detail}" if detail != "" else ""), flush=True)


def raw(method, path, body=None, head=None, timeout=600):
    c = http.client.HTTPConnection(U.hostname, U.port, timeout=timeout)
    c.request(method, path, body, HEAD if head is None else head)
    r = c.getresponse()
    b = r.read()
    c.close()
    return r.status, json.loads(b) if b else {}


def chat(**kw):
    kw.setdefault("messages", [{"role": "user", "content": "Say hello."}])
    kw.setdefault("reasoning_effort", "off")
    kw.setdefault("temperature", 0)
    return raw("POST", "/v1/chat/completions", json.dumps(kw))


def stream(on_line=None, **kw):
    """(chunks, comments, time of the headers, time of the first chunk with data from the model)"""
    kw.setdefault("reasoning_effort", "off")
    c = http.client.HTTPConnection(U.hostname, U.port, timeout=600)
    t = time.time()
    c.request("POST", "/v1/chat/completions", json.dumps(dict(kw, stream=True)), HEAD)
    r = c.getresponse()
    t_head, t_first, out, com = time.time() - t, None, [], 0
    for ln in r:
        if ln.startswith(b":"):
            com += 1
        if ln.startswith(b"data: {"):
            d = json.loads(ln[6:])
            if "error" in d:
                print("      error in the stream:", d["error"]["message"])
                d["choices"] = [{"delta": {}, "finish_reason": "error"}]
            out.append(d)
            if t_first is None and d.get("choices") and any(d["choices"][0]["delta"].get(k) for k in ("content", "reasoning_content", "tool_calls")):
                t_first = time.time() - t
    return out, com, t_head, t_first


def health():
    return raw("GET", "/health")[1]


def fn(name, **props):
    return {"type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": props, "required": list(props)}}}


TOOLS = [fn("get_weather", city={"type": "string"}), fn("get_time", zone={"type": "string"}), fn("add", a={"type": "integer"}, b={"type": "integer"})]
named = {"type": "function", "function": {"name": "get_time"}}


def err(r, code, what=None):
    e = r[1].get("error")
    return r[0] == code and isinstance(e, dict) and e.get("message") and e.get("type") and (what is None or e.get("code") == what)


# ---- errors
ok(err(raw("POST", "/v1/chat/completions", "{nope"), 400, "invalid_json"), "broken JSON")
ok(err(raw("POST", "/v1/chat/completions", "[1]"), 400), "JSON that is no object")
ok(err(raw("GET", "/nothing"), 404), "unknown address")
ok(err(raw("POST", "/v1/embeddings", "{}"), 404), "unknown endpoint")
for name, kw in {"no messages": {"messages": []}, "messages of the wrong type": {"messages": "hi"}, "unknown role": {"messages": [{"role": "x", "content": "y"}]},
                 "an image": {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]},
                 "temperature as text": {"temperature": "hot"}, "top_p of 7": {"top_p": 7}, "n = 2": {"n": 2}, "bad effort": {"reasoning_effort": "huge"},
                 "stop of the wrong type": {"stop": 5}, "tools of the wrong type": {"tools": "x"}, "tool_choice without that tool": {"tools": TOOLS, "tool_choice": {
                     "type": "function", "function": {"name": "nope"}}}, "required without tools": {"tool_choice": "required"}}.items():
    ok(err(chat(**kw), 400), "400: " + name)
ok(err(chat(messages=[{"role": "user", "content": "word " * 120000}]), 400, "context_length_exceeded"), "400: too long")
ok(err(chat(messages=[{"role": "user", "content": "word " * 120000}], stream=True), 400, "context_length_exceeded"), "400: too long, as a stream")
if KEY:
    for h in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": KEY}):
        ok(err(raw("POST", "/v1/chat/completions", "{}", h), 401, "invalid_api_key") and err(raw("GET", "/v1/models", None, h), 401), "401: " + (str(h)[:24] or "no key"))
    ok(raw("GET", "/health", None, {})[0] == 200, "health needs no key")
ok(chat(max_tokens=5)[0] == 200, "a normal request afterwards")
ok(chat(max_tokens=-1, max_completion_tokens=None, seed=-1, top_k=-1, stop=None, tools=[], n=1)[0] == 200, "harmless odd values work")

# ---- tool_choice
ask = [{"role": "user", "content": "What is the weather in Bern, and what is 2 + 3?"}]
for eff in ("off", "low"):
    for st in (False, True):
        def calls(**kw):
            kw = dict(dict(messages=ask, tools=TOOLS, reasoning_effort=eff, temperature=0.0, max_tokens=1500), **kw)
            if not st:
                r = chat(**kw)
                if r[0] != 200:
                    return r, None, None
                c = r[1]["choices"][0]
                return [(x["function"]["name"], json.loads(x["function"]["arguments"])) for x in c["message"].get("tool_calls") or []], c["finish_reason"], c["message"].get("reasoning_content")
            o, _, _, _ = stream(**kw)
            x = [t for d in o for ch in d["choices"] for t in ch["delta"].get("tool_calls") or []]
            return [(t["function"]["name"], json.loads(t["function"]["arguments"])) for t in x], o[-1]["choices"][0]["finish_reason"], "".join(
                ch["delta"].get("reasoning_content") or "" for d in o for ch in d["choices"])
        w = f" (effort {eff}, {'stream' if st else 'plain'})"
        a = calls()
        ok(a[1] == "tool_calls" and ("add", {"a": 2, "b": 3}) in a[0], "auto" + w, a[0])
        a = calls(parallel_tool_calls=False)
        ok(len(a[0]) == 1 and a[1] == "tool_calls", "parallel_tool_calls false" + w, a[0])
        a = calls(tool_choice="none")
        ok(a[0] == [] and a[1] == "stop", "none" + w)
        a = calls(tool_choice=named)
        ok([x[0] for x in a[0]] == ["get_time"] and a[1] == "tool_calls" and bool(a[2]) == (eff != "off"), "a named tool, against the question" + w, a[0])
        a = calls(tool_choice="required", messages=[{"role": "user", "content": "Hello!"}])
        ok(len(a[0]) >= 1 and a[1] == "tool_calls", "required, against the question" + w, a[0])

# ---- long reads
long = " ".join(f"{i} is followed by {i + 1};" for i in range(3500))
o, com, t_head, t_first = stream(messages=[{"role": "user", "content": f"{time.time()} {long} How does this list go on? One line."}], max_tokens=20, return_progress=True)
prog = [d["prompt_progress"] for d in o if "prompt_progress" in d]
ok(t_head < 1 and t_first > 5, "headers come at once", f"{t_head:.2f} s, first text after {t_first:.1f} s, {com} comments, {len(prog)} progress chunks" + (f", {prog[0]} ... {prog[-1]}" if prog else ""))
ok(o[-1]["usage"]["prompt_tokens"] > 20000, "a long prompt", o[-1]["usage"])
o, com, _, _ = stream(messages=[{"role": "user", "content": "Hi"}], max_tokens=5, stream_options={"include_usage": True})
ok(o[-1]["choices"] == [] and o[-1]["usage"]["completion_tokens"] > 0, "include_usage")


# ---- the queue, and clients that leave
def open_request(text, n=2000, **kw):
    s = socket.create_connection((U.hostname, U.port))
    b = json.dumps(dict({"messages": [{"role": "user", "content": text}], "max_tokens": n, "reasoning_effort": "off"}, **kw)).encode()
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n" + (b"Authorization: Bearer " + KEY.encode() + b"\r\n" if KEY else b"")
              + b"Content-Type: application/json\r\nContent-Length: " + str(len(b)).encode() + b"\r\n\r\n" + b)
    return s


def until(f, seconds=30):
    t = time.time()
    while not f(health()) and time.time() - t < seconds:
        time.sleep(0.05)
    return time.time() - t


story = "Write a very long story about a lighthouse, at least 3000 words."
for st in (False, True):
    a = open_request(story, stream=st)
    until(lambda h: h["busy"])
    time.sleep(1.5)
    a.close()
    t = until(lambda h: not h["busy"])
    ok(t < 2, f"a client that leaves while the answer is written ({'stream' if st else 'plain'})", f"free after {t:.2f} s")
a = open_request(story, stream=True)
until(lambda h: h["busy"])
b, c = open_request(story), open_request(story, stream=True)
until(lambda h: h["waiting"] == 2)
ok(health()["waiting"] == 2, "two requests wait")
b.close()
t = until(lambda h: h["waiting"] == 1)
ok(t < 2, "a waiting client that leaves gives up its place", f"{t:.2f} s")
a.close()
c.close()
t = until(lambda h: not h["busy"] and not h["waiting"])
ok(t < 4, "everything is free again", f"{t:.2f} s")
a = open_request(f"{time.time()} {long}", stream=True)
until(lambda h: h["busy"])
time.sleep(2)
a.close()
t = until(lambda h: not h["busy"], 90)
ok(t < 4, "a client that leaves during a long read", f"free after {t:.2f} s" + ("" if t < 4 else " (needs the engine's solo_cancel)"))
res = []
ts = [threading.Thread(target=lambda i=i: res.append((i, chat(messages=[{"role": "user", "content": f"What is {i} + 1? Only the number."}], max_tokens=8)[1]["choices"][0]["message"]["content"].strip()))) for i in range(6)]
for x in ts:
    x.start()
    time.sleep(0.05)
for x in ts:
    x.join()
ok([r for r in res if r[1] != str(r[0] + 1)] == [] and [r[0] for r in res] == sorted(r[0] for r in res), "six at once are answered in order", res)
print("all good" if not bad else f"{bad} FAILED")
sys.exit(bool(bad))
