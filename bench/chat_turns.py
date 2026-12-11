#!/usr/bin/env python3
"""chat_turns.py URL TEXT HISTORY MODE [TURNS [EFFORT]]: a chat with reasoning on, the first message holding ~HISTORY tokens of TEXT, then short
questions. What a turn costs: prompt tokens, tokens read again, time to the first token. MODE:
  drop   the client sends back only the answers (what most OpenAI clients do)
  keep   it also sends reasoning_content back
  tool   a tool loop: every reply is followed by a tool result instead of a user message, reasoning sent back
  tooldrop  the same without the reasoning
  toolvar   the same with the reasoning, the call's text re-rendered slightly differently (a space before each value)
Then, for drop and keep: the last request again (regenerate), with its last message edited, and with the message two back edited.
Greedy; writes the generated ids to OUT if the environment variable OUT is set."""
import json, os, sys, time, urllib.request
url, path, hist, mode = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
turns = int(sys.argv[5]) if len(sys.argv) > 5 else 5
effort = sys.argv[6] if len(sys.argv) > 6 else "low"
text = open(path, encoding="utf-8", errors="replace").read()[:int(hist * 4.0)]
Q = ["What is this document about? Two sentences.", "Which option mentioned in it is the most dangerous, and why?", "Give a short example that uses one of its features.",
     "Is there anything in it about error handling?", "Summarize our conversation in three bullet points.", "Name one thing you would change."]
TOOLS = [{"type": "function", "function": {"name": "search", "description": "Search the document for a string", "parameters": {
    "type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}}]
msgs = [{"role": "system", "content": "You are a careful assistant."}, {"role": "user", "content": text + "\n\n" + Q[0]}]
tool = mode.startswith("tool")
if tool:
    msgs[-1]["content"] = text + "\n\nUse the search tool, one call per reply, to find three different command line options, then list them."
ids = []


def turn(name, msgs):
    b = {"messages": msgs, "temperature": 0, "max_tokens": 1500, "reasoning_effort": effort, "stream": True, "return_token_ids": True}
    if tool:
        b["tools"] = TOOLS
    r = urllib.request.Request(url + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
    t0, ttft, re_, co, last = time.time(), None, "", "", None
    with urllib.request.urlopen(r, timeout=3600) as f:
        for l in f:
            if not l.startswith(b"data: {"):
                continue
            j = json.loads(l[6:])
            if "timings" in j:
                last = j
            d = j["choices"][0].get("delta", {})
            if (d.get("content") or d.get("reasoning_content")) and ttft is None:
                ttft = time.time() - t0
            re_ += d.get("reasoning_content") or ""
            co += d.get("content") or ""
    u, t = last["usage"], last["timings"]
    ids.append(last.get("token_ids"))
    print(f"{mode} {name}: prompt {u['prompt_tokens']:6d}, read {t['prompt_n']:6d}, first token {ttft:6.2f} s, wrote {u['completion_tokens']:4d} "
          f"({len(re_)} chars of reasoning) at {t['predicted_per_second']:.0f} tok/s", flush=True)
    return re_, co


for k in range(turns):
    sent = [dict(m) for m in msgs]
    re_, co = turn(f"turn {k + 1}", msgs)
    if mode == "toolvar":
        co = co.replace(">" + chr(10), ">" + chr(10) + " ", 2)
    a = {"role": "assistant", "content": co}
    if mode in ("keep", "tool", "toolvar"):
        a["reasoning_content"] = re_
    msgs.append(a)
    msgs.append({"role": "tool", "content": f"3 matches, the first in line {100 + k}: --option{k}"} if tool else {"role": "user", "content": Q[(k + 1) % len(Q)]})
if not tool:
    turn("regenerate", sent)
    e = [dict(m) for m in sent]
    e[-1]["content"] += " Keep it short."
    turn("last message edited", e)
    e = [dict(m) for m in sent]
    e[-3]["content"] = "Please: " + e[-3]["content"]
    turn("message two back edited", e)
if os.environ.get("OUT"):
    json.dump(ids, open(os.environ["OUT"], "w"))
