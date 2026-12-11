"""Tool-call test against a running server with the official OpenAI client: multi-step loops in a small virtual project, long
arguments with code, unicode, nested JSON, several calls at once, streamed and not.

    python3 server/tests/agent_loops.py http://127.0.0.1:8094/v1 OUT.json [--rounds N] [--stream both|yes|no] [--effort low]

Every call is checked: known tool, arguments that are valid JSON and fit the schema, and the effect on the virtual project.
Also per turn: prompt tokens, and how many of them the server had to read again. Needs: openai, jsonschema."""
import argparse
import hashlib
import json
import time

import jsonschema
from openai import OpenAI

PY = '''#!/usr/bin/env python3
"""Größenrechner — 日本語テスト \\u2603"""
import re, sys
PAT = re.compile(r"^\\s*(?P<k>[^=#\\n]+?)\\s*=\\s*(?P<v>\\"(?:\\\\.|[^\\"])*\\"|'[^']*'|\\S+)\\s*$", re.M)
TEMPLATE = """<ul class="x">
\t<li data-a='{a}'>{b} &amp; </li>
</ul>"""

def parse(text, *, strict=False):
    out = {}
    for m in PAT.finditer(text):
        k, v = m["k"], m["v"]
        if v[:1] in "\\"'":
            v = v[1:-1].replace('\\\\n', "\\n").replace('\\\\"', '"')
        out[k] = v
    if strict and not out:
        raise ValueError(f"nothing in {text!r}")
    return out


class Größe:
    def __init__(self, w, h): self.w, self.h = w, h
    def __repr__(self): return f"<{self.w}×{self.h}>"   # trailing spaces next line
    @property
    def fläche(self) -> float:
        return self.w * self.h

if __name__ == "__main__":
    print(parse(sys.stdin.read()))
'''
FILES = {
    "README.md": "# Demo\n\nA tiny config parser. Start with `src/parse.py`.\n",
    "src/parse.py": PY,
    "src/util.py": "def clamp(x, lo, hi):\n    return max(lo, min(x, hi))\n\n\ndef mean(v):\n    return sum(v) / len(v)\n",
    "src/report.py": "from util import mean\n\n\ndef report(rows):\n    return {'n': len(rows), 'mean': mean([r['value'] for r in rows])}\n",
    "data/cities.json": json.dumps([{"name": "Zürich", "pop": 443037}, {"name": "São Paulo", "pop": 11451245}, {"name": "東京", "pop": 14094034},
                                    {"name": "Kraków", "pop": 804237}], ensure_ascii=False, indent=2),
    "tests/test_util.py": "from util import clamp, mean\n\n\ndef test_clamp():\n    assert clamp(5, 0, 3) == 3\n\n\ndef test_mean_empty():\n    assert mean([]) == 0\n",
    "config/app.ini": "name = demo\nretries = 3\nhost = localhost\n",
}


def T(name, desc, req, **props):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": req, "additionalProperties": False}}}


S, I = {"type": "string"}, {"type": "integer"}
TOOLS = [
    T("list_files", "List the project's files", []),
    T("read_file", "Read a file", ["path"], path=S, first_line=I, last_line=I),
    T("write_file", "Create or overwrite a file with exactly this content", ["path", "content"], path=S, content=S),
    T("replace_in_file", "Replace one exact occurrence of old by new", ["path", "old", "new"], path=S, old=S, new=S),
    T("delete_file", "Delete a file", ["path"], path=S),
    T("search", "Search all files for text", ["text"], text=S, ignore_case={"type": "boolean"}, limit=I),
    T("store_records", "Store records in the database", ["table", "records"], table=S, dry_run={"type": "boolean"}, records={
        "type": "array", "items": {"type": "object", "required": ["id", "label", "attrs"], "properties": {
            "id": I, "label": S, "attrs": {"type": "object", "properties": {"pop": I, "tags": {"type": "array", "items": S}, "ratio": {"type": ["number", "null"]}}}}}}),
    T("count_records", "How many records a table has", ["table"], table=S),
    T("sha256", "SHA-256 of a file", ["path"], path=S),
]
SCHEMA = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS}


class World:
    def __init__(self):
        self.f, self.db, self.first = dict(FILES), {}, {}

    def list_files(self):
        return "\n".join(f"{k} ({len(v.encode())} bytes)" for k, v in sorted(self.f.items()))

    def read_file(self, path, first_line=None, last_line=None):
        if path not in self.f:
            return f"error: no such file: {path}"
        t = self.f[path]
        return "".join(t.splitlines(True)[(first_line or 1) - 1:last_line]) if first_line or last_line else t

    def write_file(self, path, content):
        self.f[path] = content
        self.first.setdefault(path, content)
        return f"wrote {len(content.encode())} bytes"

    def replace_in_file(self, path, old, new):
        n = self.f.get(path, "").count(old)
        if n != 1:
            return f"error: old occurs {n} times, must be once"
        self.f[path] = self.f[path].replace(old, new)
        return "replaced"

    def delete_file(self, path):
        return "deleted" if self.f.pop(path, None) is not None else f"error: no such file: {path}"

    def search(self, text, ignore_case=False, limit=50):
        a = (lambda s: s.lower()) if ignore_case else (lambda s: s)
        r = [f"{p}:{i}: {ln}" for p, t in sorted(self.f.items()) for i, ln in enumerate(t.splitlines(), 1) if a(text) in a(ln)]
        return "\n".join(r[:limit]) or "no match"

    def store_records(self, table, records, dry_run=False):
        if not dry_run:
            self.db.setdefault(table, []).extend(records)
        return json.dumps({"stored": 0 if dry_run else len(records), "table": table})

    def count_records(self, table):
        return str(len(self.db.get(table, [])))

    def sha256(self, path):
        return hashlib.sha256(self.f.get(path, "").encode()).hexdigest()


def same(w, a, b):
    """The copy as it was first written is exact. A final line break does not count: models leave it out, because the call format
    itself puts one after every value (and a model that then tries to repair the copy may spoil it)."""
    return w.f.get(a, "").rstrip("\n") == w.first.get(b, "-").rstrip("\n")


TASKS = {
    "one file at a time": (
        "Read every file of the project, one read_file call per file and one call per turn (do not call several tools at once). Then write "
        "docs/overview.md with one line per file: its path, a dash, and what it is. Then read docs/overview.md back and finally delete README.md.",
        lambda w: "docs/overview.md" in w.f and "README.md" not in w.f and all(p in w.f["docs/overview.md"] for p in FILES)),
    "copy code exactly": (
        "Copy src/parse.py to lib/parse_copy.py, byte for byte, with read_file and write_file. Compare both with sha256. If they differ, try to fix "
        "the copy once; then leave it, whatever the result. Then copy data/cities.json to lib/cities.json the same way.",
        lambda w: same(w, "src/parse.py", "lib/parse_copy.py") and same(w, "data/cities.json", "lib/cities.json")),
    "nested records": (
        "Read data/cities.json. First call store_records as a dry run, then for real, into the table 'cities': one record per city with id 1, 2, 3, ..., "
        "label = the city's name exactly as in the file, attrs.pop = the population, attrs.tags = a list with the country's name and its continent, "
        "attrs.ratio = null. Then check with count_records, and write the same records to data/records.json as JSON.",
        lambda w: [r["label"] for r in w.db.get("cities", [])] == ["Zürich", "São Paulo", "東京", "Kraków"]
        and all(isinstance(r["attrs"]["pop"], int) and len(r["attrs"]["tags"]) == 2 for r in w.db["cities"])
        and len(json.loads(w.f["data/records.json"])) == 4),
    "fix and extend": (
        "tests/test_util.py expects mean([]) == 0, but src/util.py fails there. Look at the files you need, fix src/util.py with replace_in_file, add a "
        "function median(v) to it (0 for an empty list), add a test for median in tests/test_util.py, use median in src/report.py as an extra "
        "key 'median', add 'timeout = 30' to config/app.ini, then read all four changed files again to check them.",
        lambda w: "def median" in w.f["src/util.py"] and "median" in w.f["tests/test_util.py"] and "median" in w.f["src/report.py"]
        and "timeout = 30" in w.f["config/app.ini"] and compiles(w)),
    "several at once": (
        "Read src/util.py, src/report.py and tests/test_util.py at the same time, with three tool calls in one reply. Then write, again with "
        "several calls in one reply: notes/util.txt, notes/report.txt and notes/tests.txt, each with a two-line summary of the file. "
        "Then search for 'def ' and for 'MEAN' ignoring case, both in one reply, and tell me how many functions there are.",
        lambda w: all(f"notes/{x}.txt" in w.f for x in ("util", "report", "tests"))),
    "long new file": (
        "Write src/server.py: a complete HTTP key-value store with Python's standard library only (GET, PUT, DELETE, a JSON index at /, optional "
        "saving to disk, logging, argparse, type hints, docstrings), about 150 lines. Write it with a single write_file call. Then read lines 1 to 20 "
        "back, then make one small improvement with replace_in_file.",
        lambda w: len(w.f.get("src/server.py", "").splitlines()) > 80 and compiles(w)),
}


def compiles(w):
    try:
        for p, t in w.f.items():
            if p.endswith(".py"):
                compile(t, p, "exec")
        return True
    except SyntaxError:
        return False


def ask(cl, model, msgs, stream, extra, seed):
    """One turn: (message dict for the history, finish reason, usage, seconds)"""
    t = time.time()
    kw = dict(model=model, messages=msgs, tools=TOOLS, temperature=0.6, seed=seed, max_tokens=12000, extra_body=extra)
    if not stream:
        r = cl.chat.completions.create(**kw)
        m = r.choices[0].message
        d = {"role": "assistant", "content": m.content}
        if getattr(m, "reasoning_content", None):
            d["reasoning_content"] = m.reasoning_content
        if m.tool_calls:
            d["tool_calls"] = [c.model_dump() for c in m.tool_calls]
        return d, r.choices[0].finish_reason, r.usage, time.time() - t
    text, think, calls, fin, usage = "", "", {}, None, None
    for c in cl.chat.completions.create(stream=True, stream_options={"include_usage": True}, **kw):
        usage = c.usage or usage
        for ch in c.choices:
            fin = ch.finish_reason or fin
            text += ch.delta.content or ""
            think += getattr(ch.delta, "reasoning_content", None) or ""
            for x in ch.delta.tool_calls or []:
                e = calls.setdefault(x.index, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                e["id"] += x.id or ""
                e["function"]["name"] += x.function.name or ""
                e["function"]["arguments"] += x.function.arguments or ""
    d = {"role": "assistant", "content": text or None}
    if think:
        d["reasoning_content"] = think
    if calls:
        d["tool_calls"] = [calls[i] for i in sorted(calls)]
    return d, fin, usage, time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--stream", default="both", choices=["both", "yes", "no"])
    ap.add_argument("--effort", default="low")
    ap.add_argument("--key", default="none")
    ap.add_argument("--no-reasoning-back", action="store_true", help="drop reasoning_content from the history, as many clients do")
    a = ap.parse_args()
    cl = OpenAI(base_url=a.url, api_key=a.key, timeout=1800, max_retries=0)
    model = cl.models.list().data[0].id
    extra = {"reasoning_effort": a.effort, "chat_template_kwargs": {"reasoning_effort": a.effort}}
    tot = {"calls": 0, "good": 0, "tasks": 0, "done": 0, "leaks": 0}
    runs = []
    for rnd in range(a.rounds):
        for name, (task, check) in TASKS.items():
            stream = {"both": (rnd + list(TASKS).index(name)) % 2 == 0, "yes": True, "no": False}[a.stream]
            w, bad, turns, n = World(), [], [], 0
            msgs = [{"role": "system", "content": "You are a careful programming assistant. Work with the tools; do not ask questions."},
                    {"role": "user", "content": task}]
            for step in range(40):
                m, fin, u, dt = ask(cl, model, msgs, stream, extra, 1000 * rnd + step)
                cached = (u.prompt_tokens_details.cached_tokens or 0) if u.prompt_tokens_details else 0
                turns.append({"prompt": u.prompt_tokens, "reread": u.prompt_tokens - cached, "out": u.completion_tokens, "s": round(dt, 1), "finish": fin})
                if a.no_reasoning_back:
                    m.pop("reasoning_content", None)
                msgs.append(m)
                blob = (m["content"] or "") + (m.get("reasoning_content") or "")
                if "<function=" in blob or "<tool_call>" in blob:
                    tot["leaks"] += 1
                    bad.append("call as text: " + blob[-300:])
                if bool(m.get("tool_calls")) != (fin == "tool_calls"):
                    bad.append(f"finish_reason {fin} with {len(m.get('tool_calls') or [])} calls")
                if not m.get("tool_calls"):
                    break
                for c in m["tool_calls"]:
                    n += 1
                    f = c["function"]
                    try:
                        args = json.loads(f["arguments"])
                        jsonschema.validate(args, SCHEMA[f["name"]])
                        res = getattr(w, f["name"])(**args)
                        tot["good"] += 1
                    except Exception as e:  # noqa
                        bad.append(f"{f['name']}: {type(e).__name__}: {str(e)[:200]} in {f['arguments'][:200]}")
                        res = f"error: {str(e)[:300]}"
                    msgs.append({"role": "tool", "tool_call_id": c["id"], "content": res})
            try:
                done = bool(check(w))
            except Exception as e:  # noqa
                done = False
                bad.append(f"check: {e!r}")
            tot["calls"] += n
            tot["tasks"] += 1
            tot["done"] += done
            print(f"{'ok  ' if done and not bad else 'DONE' if done else 'MISS'} {name}, {'stream' if stream else 'plain'}: {n} calls in {len(turns)} turns, "
                  f"{sum(t['s'] for t in turns):.0f} s; prompt {turns[-1]['prompt']} at the end; read per turn: {[t['reread'] for t in turns]}"
                  + "".join("\n       " + b for b in bad), flush=True)
            runs.append({"task": name, "round": rnd, "stream": stream, "done": done, "calls": n, "bad": bad, "turns": turns, "messages": msgs})
            json.dump({"total": tot, "runs": runs}, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(json.dumps(tot))


if __name__ == "__main__":
    main()
