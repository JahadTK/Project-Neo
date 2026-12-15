#!/usr/bin/env python3
"""store_restore.py URL STEP FILE [--tokens N] [--source DIR] [--evict DIR]: one long conversation, for timing stored
conversations and checking that a restored one answers as one never stored.

  STEP first  the first turn: a document of about N tokens (default 120000) from the text files in DIR, and a question;
              saves the messages and the answer to FILE
  STEP next   the second turn of FILE's conversation: prints how much was read again, the prompt time and the answer, and
              adds the answer to FILE (as "next", or "next2" if there is one)
  --evict DIR first drops DIR's files from the page cache (posix_fadvise DONTNEED; no root needed for one's own files), so a
              restore reads the drive and not memory

Greedy, reasoning off. Prints one JSON line per step."""
import argparse
import json
import os
import time
import urllib.request


def post(url, body, cid):
    r = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                               {"Content-Type": "application/json", "X-Conversation-Id": cid})
    with urllib.request.urlopen(r, timeout=4 * 3600) as f:
        return json.load(f)


def text(src, chars):
    out, n = [], 0
    for d, _, fs in sorted(os.walk(src)):
        for f in sorted(fs):
            if f.endswith(".py"):
                try:
                    t = open(os.path.join(d, f), encoding="utf-8").read()
                except (OSError, UnicodeDecodeError):
                    continue
                out.append(f"\n# ---- {f}\n{t}")
                n += len(out[-1])
                if n >= chars:
                    return "".join(out)[:chars]
    return "".join(out)


def evict(d):
    n = 0
    for root, _, fs in os.walk(d):
        for f in fs:
            p = os.path.join(root, f)
            try:
                fd = os.open(p, os.O_RDONLY)
                os.fsync(fd)  # written pages first go to the drive, or they could not be dropped
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                os.close(fd)
                n += os.path.getsize(p)
            except OSError:
                pass
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("step", choices=["first", "next"])
    ap.add_argument("file")
    ap.add_argument("--tokens", type=int, default=120000)
    ap.add_argument("--source", default="/usr/lib/python3")
    ap.add_argument("--evict")
    a = ap.parse_args()
    url = a.url.rstrip("/")
    if a.evict:
        print(json.dumps({"evicted_bytes": evict(a.evict)}), flush=True)
    if a.step == "first":
        doc = text(a.source, int(a.tokens * 3.4))
        msgs = [{"role": "user", "content": "Here is some source code:\n\n" + doc + "\n\nWhich three modules does it start with? One line each."}]
        cid = f"store-{a.tokens}"
    else:
        st = json.load(open(a.file))
        msgs, cid = st["messages"], st["cid"]
        msgs = msgs + [{"role": "user", "content": "Now name the last module in it, and say in two sentences what it is for."}]
    t = time.time()
    r = post(url, {"messages": msgs, "temperature": 0, "max_tokens": 160, "reasoning_effort": "off"}, cid)
    wall = time.time() - t
    ans = r["choices"][0]["message"]["content"]
    tm, u = r.get("timings") or {}, r["usage"]
    row = {"step": a.step, "prompt_tokens": u["prompt_tokens"], "read": tm.get("prompt_n"),
           "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens"), "prompt_s": round(tm.get("prompt_ms", 0) / 1e3, 2),
           "write_tok_s": round(tm.get("predicted_per_second") or 0, 1), "wall_s": round(wall, 2), "answer": ans}
    print(json.dumps(row), flush=True)
    if a.step == "first":
        json.dump({"cid": cid, "messages": msgs + [{"role": "assistant", "content": ans}], "first": row}, open(a.file, "w"))
    else:
        st = json.load(open(a.file))
        st["next2" if "next" in st else "next"] = row
        json.dump(st, open(a.file, "w"))


if __name__ == "__main__":
    main()
