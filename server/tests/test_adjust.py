#!/usr/bin/env python3
"""presence_penalty, frequency_penalty, repetition_penalty and logit_bias, and settings that are refused, against a running server:

  test_adjust.py URL [API_KEY]

The scores are checked against the rule itself: the logprobs of an answer with penalties must be those of the same tokens without them,
adjusted by hand. Start the server with NEO_CALIBRATE=0."""
import json
import math
import sys
import threading
import urllib.error
import urllib.request

URL, KEY = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else ""
BAD = 0


def ok(cond, name, detail=""):
    global BAD
    BAD += not cond
    print(("ok    " if cond else "FAIL  ") + name + (f"  ({detail})" if detail else ""), flush=True)


def post(path, body):
    r = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json", **({"Authorization": "Bearer " + KEY} if KEY else {})})
    try:
        with urllib.request.urlopen(r, timeout=600) as f:
            return f.status, json.load(f)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def ask(text, n=200, **kw):
    b = {"messages": [{"role": "user", "content": text}], "max_tokens": n, "temperature": 0, "reasoning_effort": "off", "loop_guard": "off", "return_token_ids": True}
    st, r = post("/v1/chat/completions", {**b, **kw})
    if st != 200:
        raise SystemExit(f"{st}: {r}")
    return r["token_ids"], r["choices"][0], r


LIST = "Write the word 'apple' forty times, separated by commas. Nothing else."
STORY = "Write about 150 words on a small harbour town."
PLAIN, _, _ = ask(STORY)

ok(ask(STORY, presence_penalty=0, frequency_penalty=0, repetition_penalty=1, logit_bias={})[0] == PLAIN, "neutral values change nothing")
for name, kw in (("presence", {"presence_penalty": 1.5}), ("frequency", {"frequency_penalty": 1.0}), ("repetition", {"repetition_penalty": 1.3}),
                 ("all three", {"presence_penalty": .7, "frequency_penalty": .4, "repetition_penalty": 1.1})):
    a = ask(STORY, **kw)[0]
    ok(a != PLAIN, f"{name}: the answer changes", f"{len(set(a)) / len(a):.2f} of its tokens are different ones, {len(set(PLAIN)) / len(PLAIN):.2f} without")
    ok(ask(STORY, **kw)[0] == a, f"{name}: the same request again gives the same answer")
ok(ask(STORY)[0] == PLAIN, "a plain request afterwards is as before: nothing of the others is left")

ids, c, _ = ask(LIST, 160)
ids2, c2, _ = ask(LIST, 160, frequency_penalty=2)
count = lambda x: x["message"]["content"].lower().count("apple")
ok(count(c) >= 30 and count(c2) < count(c), "a high frequency penalty stops a list of the same word", f"{count(c)} times without, {count(c2)} with")

# by hand: penalties too small to change the text, so that its scores without them are known at every token. Most tokens come from drafts, whose
# rows must count the drafts before them; a high frequency penalty would hide a wrong count, a small one shows it at once
K = 20
word = lambda e: bytes(e["bytes"]) if e.get("bytes") is not None else e["token"]
for draft in (True, False):
    for pres, freq in ((.004, .002), (0, .004), (.006, 0)):
        base, cb, _ = ask(LIST + " Then describe an apple in 60 words.", 260, logprobs=True, top_logprobs=K, draft=draft)
        pen, cp, rp = ask(LIST + " Then describe an apple in 60 words.", 260, logprobs=True, top_logprobs=K, presence_penalty=pres, frequency_penalty=freq, draft=draft)
        cb, cp, seen, worst, n, most = cb["logprobs"]["content"], cp["logprobs"]["content"], {}, 0, 0, 0
        for x, y in zip(cb, cp):
            raw, got = ({word(e): e["logprob"] for e in z["top_logprobs"]} for z in (x, y))
            both = [w for w in raw if w in got and raw[w] > -12]
            if len(both) > 1:
                want = {w: raw[w] - (freq * seen[w] + pres if w in seen else 0) for w in both}
                shift = got[both[0]] - want[both[0]]  # the softmax's sum
                worst, n = max([worst] + [abs(got[w] - want[w] - shift) for w in both]), n + len(both)
            if word(x) != word(y):
                break
            seen[word(x)] = seen.get(word(x), 0) + 1
            most = max(most, seen[word(x)])
        t = rp.get("timings") or {}
        ok(n > 200 and most > 30 and worst < 5e-4, f"scores = plain - {freq} * count - {pres}, {'with' if draft else 'without'} drafts",
           f"{n} scores, counts up to {most}, {t.get('draft_n_accepted', 0)} drafted tokens kept, largest difference {worst:.1e}")

first = PLAIN[0]
a, ca, _ = ask(STORY, 30, logit_bias={str(first): -100})
ok(a[0] != first, "logit_bias -100 keeps a token away", f"{ca['message']['content'][:40]!r}")
a = ask(STORY, 12, logit_bias={str(PLAIN[3]): 100})[0]
ok(a == [PLAIN[3]] * 12, "logit_bias 100 makes it the only one")
st, r = post("/v1/completions", {"prompt": "One, two, three,", "max_tokens": 8, "temperature": 0, "logit_bias": {str(PLAIN[3]): 100}, "return_token_ids": True})
ok(st == 200 and r.get("token_ids", [PLAIN[3]])[0] == PLAIN[3], "/v1/completions takes them too")

tools = [{"type": "function", "function": {"name": n, "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                                                                   "required": ["city", "days"]}, "strict": True}} for n in ("get_weather", "get_tides")]
for choice in ("auto", "required", {"type": "function", "function": {"name": "get_tides"}}):
    _, c, _ = ask("What will the weather and the tides be in Oslo over the next 3 days?", 400, tools=tools, tool_choice=choice, presence_penalty=1.5, frequency_penalty=.5)
    calls = c["message"].get("tool_calls") or []
    try:
        good = calls and all(json.loads(x["function"]["arguments"])["city"] for x in calls)
    except (ValueError, KeyError):
        good = False
    ok(good, f"tool calls stay whole under penalties, tool_choice {choice if isinstance(choice, str) else 'named'}", f"{len(calls)} calls")
schema = {"type": "json_schema", "json_schema": {"name": "x", "strict": True, "schema": {"type": "object", "properties": {"names": {"type": "array", "items": {"type": "string"},
          "minItems": 4, "maxItems": 4}}, "required": ["names"], "additionalProperties": False}}}
_, c, _ = ask("Four names of harbours.", 200, response_format=schema, frequency_penalty=1, presence_penalty=1)
ok(len(json.loads(c["message"]["content"])["names"]) == 4, "constrained JSON stays valid under penalties")
_, c, _ = ask("What is 17 * 23? Think first.", 3000, reasoning_effort="low", presence_penalty=1.5)
ok("391" in (c["message"]["content"] or "") and c["finish_reason"] == "stop", "reasoning ends and the answer is right under a presence penalty")

got = {}
kws = [{}, {"presence_penalty": 1.5}, {"logit_bias": {str(first): -100}}, {"repetition_penalty": 1.3}]
alone = [ask(STORY, 150, **kw)[0] for kw in kws]
ts = [threading.Thread(target=lambda i=i, kw=kw: got.__setitem__(i, ask(STORY, 150, **kw)[0])) for i, kw in enumerate(kws)]
[t.start() for t in ts], [t.join() for t in ts]
ok(all(got.get(i) == alone[i] for i in range(4)), "four at once with different settings: each answers as alone")

for k, v in (("presence_penalty", 3), ("frequency_penalty", "x"), ("repetition_penalty", 0), ("logit_bias", [1]), ("logit_bias", {"abc": 1}), ("logit_bias", {"99999999": 1}),
             ("logit_bias", {"5": 101}), ("typical_p", .9), ("mirostat", 2), ("min_tokens", 5), ("best_of", 3), ("echo", True), ("suffix", "x"),
             ("functions", [{"name": "f"}]), ("modalities", ["text", "audio"]), ("guided_json", {}), ("stop_token_ids", [5]), ("top_a", .2)):
    st, r = post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 4, k: v})
    ok(st == 400 and k in r["error"]["message"], f"{k} = {json.dumps(v)}: refused, and named", r["error"]["message"][:90] if st != 200 else "accepted")
st, r = post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 4, "repetition_penalty": 1.1, "repeat_last_n": 64})
ok(st == 400 and "repeat_last_n" in r["error"]["message"], "repeat_last_n with a penalty: refused")
st, _ = post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 4, "typical_p": 1, "typical": 1, "tfs_z": 1, "top_a": 0, "mirostat": 0,
             "min_tokens": 0, "best_of": 1, "echo": False, "suffix": None, "functions": [], "repeat_last_n": 64, "repeat_penalty": 1, "modalities": ["text"], "user": "u",
             "metadata": {"a": "b"}, "store": False, "service_tier": "auto", "verbosity": "low", "prediction": None, "some_new_field": 1})
ok(st == 200, "their neutral values, hints and unknown fields are accepted")
print("all passed" if not BAD else f"{BAD} FAILED")
sys.exit(BAD > 0)
