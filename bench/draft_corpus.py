#!/usr/bin/env python3
"""draft_corpus.py URL SRC OUT SHARD NSHARD [N]: generations of the served model (reasoning included) for building
the MTP draft vocabulary. Prompts are tasks on files of a source tree SRC (llama.cpp's docs, src, common, tools,
gguf-py; ggml-cuda is left out because it is the perplexity text). None of them are bench.py or GPQA prompts.
Writes OUT as JSON lines: the prompt's file and task, reasoning, content and the generated token ids, so the
counts can be rebuilt. Prompt k goes to shard k % NSHARD."""
import json
import os
import sys
import time
import urllib.request

url, src, out, shard, nshard = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
N = int(sys.argv[6]) if len(sys.argv) > 6 else 160

TASKS = [
    "Explain what this file does, its main data structures and control flow, and anything surprising.",
    "Review this code: list concrete bugs, edge cases and performance problems, each with a suggested fix in code.",
    "Write unit tests for the most important functions in this file. Use a common test framework for the language.",
    "Refactor the most complicated function in this file for clarity. Show the new code and explain the changes.",
    "Summarize this document for a new contributor, then give three worked examples of using what it describes.",
    "Answer as a teacher: what concepts does someone need to understand this file? Explain each with a small example.",
]
EXT = (".cpp", ".c", ".h", ".hpp", ".py", ".md", ".sh", ".txt")
files = []
for sub in ("docs", "src", "common", "tools", "gguf-py", "examples", "ggml/src/ggml-cpu", "ggml/include"):
    for root, _, names in os.walk(os.path.join(src, sub)):
        if "ggml-cuda" in root:
            continue
        for n in sorted(names):
            p = os.path.join(root, n)
            if n.endswith(EXT) and 1500 < os.path.getsize(p) < 400000:
                files.append(p)
files.sort()
# spread N prompts evenly over the files, rotating the tasks
step = max(1, len(files) // N)
jobs = [(files[(i * step) % len(files)], TASKS[i % len(TASKS)]) for i in range(N)]

done = set()
if os.path.exists(out):
    for line in open(out):
        done.add(json.loads(line)["k"])
with open(out, "a") as f:
    for k, (path, task) in enumerate(jobs):
        if k % nshard != shard or k in done:
            continue
        text = open(path, errors="replace").read()[:7000]
        rel = os.path.relpath(path, src)
        prompt = f"{task}\n\nFile `{rel}`:\n\n```\n{text}\n```"
        body = {"model": "solo", "messages": [{"role": "user", "content": prompt}], "max_tokens": 3000,
                "return_token_ids": True}
        req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        t = time.time()
        with urllib.request.urlopen(req, timeout=3600) as r:
            res = json.load(r)
        m = res["choices"][0]["message"]
        rec = {"k": k, "file": rel, "task": task, "reasoning": m.get("reasoning_content", ""),
               "content": m["content"], "token_ids": res["token_ids"], "finish": res["choices"][0]["finish_reason"]}
        f.write(json.dumps(rec) + "\n")
        f.flush()
        print(f"{k} {rel}: {len(res['token_ids'])} tokens, {time.time() - t:.0f} s", flush=True)
