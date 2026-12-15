#!/usr/bin/env python3
"""needle_multi.py URL TOKENS SOURCE... [--depths 0.02,0.33,0.66,0.97] [--one] [--out FILE]: several codes hidden at several
depths of ONE document of about TOKENS tokens, then one question per code (--one: a single question for all of them). The document is read once: every question after the first
shares it as a prefix, so only the question is read again. Reasoning off, greedy.

SOURCE: text files, or folders whose *.py, *.c, *.h, *.md and *.txt files are taken in sorted order (real text, for
example a Python standard library). Prints one line per question (found or not, tokens read, read time, write speed)
and the server's /stats at the end; --out also writes them as JSON."""
import argparse
import json
import os
import time
import urllib.request

CODES = ["AMBER-FALCON-7316", "COPPER-HERON-2958", "INDIGO-LYNX-4407", "SILVER-OTTER-8125", "CRIMSON-IBEX-6093", "JADE-MARTEN-5531"]
VAULTS = ["north", "east", "south", "west", "upper", "lower"]


def post(url, path, body):
    r = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=4 * 3600) as f:
        return json.load(f)


def count(url, text):
    """Tokens of a one-message prompt holding text, counted by the server without reading it (Anthropic's count_tokens)."""
    return post(url, "/v1/messages/count_tokens", {"model": "neo", "messages": [{"role": "user", "content": text}]})["input_tokens"]


def text_of(sources, want_chars):
    out, n = [], 0
    for s in sources:
        files = [s] if os.path.isfile(s) else sorted(
            os.path.join(d, f) for d, _, fs in os.walk(s) for f in fs if f.endswith((".py", ".c", ".h", ".md", ".txt")))
        for p in files:
            try:
                t = open(p, encoding="utf-8").read()
            except (OSError, UnicodeDecodeError):
                continue
            out.append(f"\n# ---- file {os.path.basename(p)}\n{t}")
            n += len(out[-1])
            if n >= want_chars:
                return "".join(out)
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("tokens", type=int)
    ap.add_argument("sources", nargs="+")
    ap.add_argument("--depths", default="0.02,0.33,0.66,0.97")
    ap.add_argument("--out")
    ap.add_argument("--one", action="store_true", help="one question for all the codes (the document is read once, nothing else)")
    a = ap.parse_args()
    url = a.url.rstrip("/")
    depths = [float(x) for x in a.depths.split(",")]
    sample = text_of(a.sources, 60000)[:60000]
    cpt = len(sample) / post(url, "/v1/completions", {"prompt": sample, "max_tokens": 1, "temperature": 0})["usage"]["prompt_tokens"]
    head = "Below is a long document. Hidden in it are notes, each giving the access code of one vault.\n\n<document>\n"
    full = text_of(a.sources, int(a.tokens * cpt * 1.5))
    size = min(len(full), int(a.tokens * cpt))
    for _ in range(6):  # the density changes along the text: the server's count of a refused prompt corrects the cut
        hay = full[:size]
        for i, d in reversed(list(enumerate(depths))):
            cut = hay.rfind("\n", 0, int(len(hay) * d)) + 1
            hay = hay[:cut] + f"\nNote for the reader: the access code of the {VAULTS[i]} vault is {CODES[i]}. Remember it.\n" + hay[cut:]
        doc = head + hay + "\n</document>\n\n"
        n = count(url, doc)
        print(f"document: {len(doc)} characters, {n} tokens", flush=True)
        if a.tokens * 0.99 <= n <= a.tokens or (n < a.tokens and size >= len(full)):
            break
        size = min(len(full), int(size * a.tokens / n * 0.995))
    rows = []
    if a.one:
        names = ", ".join(f"the {VAULTS[i]} vault" for i in range(len(depths)))
        q = doc + (f"List the access codes of {names}, according to the document: one line each, as 'vault: code'. "
                   "Nothing else.")
        t = time.time()
        r = post(url, "/v1/chat/completions", {"messages": [{"role": "user", "content": q}], "temperature": 0, "max_tokens": 120,
                                              "reasoning_effort": "off"})
        ans = (r["choices"][0]["message"].get("content") or "").strip()
        tm = r.get("timings") or {}
        for i, d in enumerate(depths):
            line = next((x for x in ans.splitlines() if VAULTS[i] in x.lower()), "")
            rows.append({"depth": d, "code": CODES[i], "answer": line, "found": CODES[i] in line})
        print(json.dumps({"answer": ans, "prompt_tokens": r["usage"]["prompt_tokens"], "read": tm.get("prompt_n"),
                          "read_s": round(tm.get("prompt_ms", 0) / 1000, 1), "read_tok_s": round(tm.get("prompt_per_second", 0) or 0, 1),
                          "write_tok_s": round(tm.get("predicted_per_second", 0) or 0, 1), "wall_s": round(time.time() - t, 1)}), flush=True)
        for row in rows:
            print(json.dumps(row), flush=True)
        depths = []
    for i, d in enumerate(depths):
        q = doc + f"What is the access code of the {VAULTS[i]} vault, according to the document? Reply with the code only."
        t = time.time()
        r = post(url, "/v1/chat/completions", {"messages": [{"role": "user", "content": q}], "temperature": 0, "max_tokens": 24,
                                              "reasoning_effort": "off"})
        wall = time.time() - t
        ans = (r["choices"][0]["message"].get("content") or "").strip()
        tm = r.get("timings") or {}
        row = {"depth": d, "code": CODES[i], "answer": ans, "found": CODES[i] in ans, "prompt_tokens": r["usage"]["prompt_tokens"],
               "read": tm.get("prompt_n"), "read_s": round(tm.get("prompt_ms", 0) / 1000, 1),
               "read_tok_s": round(tm.get("prompt_per_second", 0) or 0, 1), "write_tok_s": round(tm.get("predicted_per_second", 0) or 0, 1),
               "wall_s": round(wall, 1)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    with urllib.request.urlopen(url + "/stats") as f:
        st = json.load(f)
    print(f"found {sum(r['found'] for r in rows)} of {len(rows)}; kv_stream {st.get('kv_stream')}", flush=True)
    if a.out:
        json.dump({"rows": rows, "stats": st}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
