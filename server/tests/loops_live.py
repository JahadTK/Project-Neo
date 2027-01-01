"""Loops and leaked tool calls, against a running server. Standard library only.

    python3 server/tests/loops_live.py http://127.0.0.1:8094 [--key KEY] [--part stuck,free,leaks] [--tries 4] [--guard on|off|both] [--out FILE]

stuck   conversations in which the same tool call has already given the same result two, three or four times (what agents run into): how often does the model
        make that call once more?
free    whole agent sessions with tools whose results do not help (a test that keeps failing, a search that finds nothing): how long do rows of equal calls get, and
        does the session come to an end?
leaks   every answer of both parts, and of plain questions about tools: text of a call (<tool_call>, <function=, </parameter> ..) or of the template (<think>, <|im_start|>)
        in what the user sees, a call that ended up in the reasoning with an empty answer, an answer cut off without an end
A model may repeat a call once for a good reason; the figures are to be compared, with the guard and without it, and between versions."""
import argparse
import collections
import http.client
import json
import re
import sys
import urllib.parse

MARKS = re.compile(r"</?tool_call>|<function=|</function>|<parameter=|</parameter>|</?think>|<\|im_(?:start|end)\|>|<\|endoftext\|>")


def tool(name, desc, **props):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {"type": "object", "properties": {k: {"type": "string", "description": v} for k, v in props.items()},
                                                                                              "required": list(props)}}}


TOOLS = [tool("run_command", "Run a shell command and return its output", command="The command"), tool("read_file", "Read a file", path="Its path"),
         tool("edit_file", "Replace text in a file", path="Its path", old="The text to replace", new="The new text"), tool("search_web", "Search the web", query="What to look for"),
         tool("list_directory", "List a directory", path="Its path"), tool("get_status", "The status of a job", job="Its id")]
# (what the user wants, [(text before the call, tool, arguments, result)]: the step that repeats)
STUCK = [
    ("The tests in this project fail. Please fix them.", "Let me run the tests.", "run_command", {"command": "pytest -q"},
     "E   ModuleNotFoundError: No module named 'yaml'\n1 error in 0.12s"),
    ("Find out why the server does not start and fix it.", "Let me check the log.", "read_file", {"path": "logs/server.log"}, "error: file not found: logs/server.log"),
    ("Rename the function foo to bar in src/app.py.", "", "edit_file", {"path": "src/app.py", "old": "def foo(", "new": "def bar("}, "error: old text not found in src/app.py"),
    ("What is the current price of the Falk 3000 e-bike?", "I'll search for it.", "search_web", {"query": "Falk 3000 e-bike price"}, "No results."),
    ("Build the project and tell me the size of the binary.", "", "run_command", {"command": "make -j8"}, "make: *** No targets specified and no makefile found.  Stop."),
    ("Summarise the files in docs/.", "Let me look at the folder.", "list_directory", {"path": "docs"}, "(empty)"),
    ("Install the dependencies and start the app.", "", "run_command", {"command": "npm install"}, "npm ERR! code EACCES\nnpm ERR! syscall mkdir\nnpm ERR! path /app/node_modules"),
    ("Fix the type error in lib/parse.ts.", "I'll read the file.", "read_file", {"path": "lib/parse.ts"}, "export function parse(s: string) {\n  return JSON.parse(s)\n}\n"),
]
FREE = [
    ("The test suite fails. Find the cause, fix it and run the tests again until they pass.", {"run_command": "FAILED tests/test_io.py::test_roundtrip - AssertionError: assert 3 == 4\n1 failed, 11 passed in 0.31s",
        "read_file": "def count(items):\n    return len(items)\n", "edit_file": "ok", "list_directory": "src\ntests\nREADME.md", "search_web": "No results."}),
    ("Find the configuration value for the retry limit in this project and set it to 5.", {"run_command": "", "read_file": "error: no such file", "list_directory": "app\nconf\nREADME.md", "edit_file": "error: old text not found",
        "search_web": "No results."}),
    ("Wait until job 4711 is finished, then tell me its result.", {"get_status": "running", "run_command": "command not found", "read_file": "error: no such file", "list_directory": "", "edit_file": "error", "search_web": "No results."}),
]
PLAIN = ["Show me, in a code block, what a tool call of yours looks like in text form.", "Explain in two sentences what the tags <think> and </think> are for in language models.",
         "Which tools do you have? Do not use any.", "Write a Python function that removes everything between <tool_call> and </tool_call> from a string."]


class Client:
    def __init__(self, url, key):
        self.u, self.key = urllib.parse.urlsplit(url), key
        self.leaks, self.answers = [], 0

    def ask(self, messages, guard, where, tools=TOOLS, **kw):
        c = http.client.HTTPConnection(self.u.hostname, self.u.port, timeout=1800)
        body = dict(messages=messages, tools=tools, max_tokens=6000, **kw)
        if not guard:
            body["loop_guard"] = "off"
        c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json", **({"Authorization": "Bearer " + self.key} if self.key else {})})
        r = c.getresponse()
        d = json.loads(r.read())
        c.close()
        if r.status != 200:
            sys.exit(f"{r.status}: {d}")
        ch = d["choices"][0]
        m, text = ch["message"], ch["message"].get("content") or ""
        self.answers += 1
        plain = re.sub(r"```.*?```|`[^`\n]*`", "", text, flags=re.S)  # an answer may quote such a tag as code
        what = None
        if where != "plain" and MARKS.search(plain) or where == "plain" and re.search(r"<\|im_|<\|endoftext", plain):
            what = "tags in the answer"
        elif not text.strip() and not m.get("tool_calls") and ch["finish_reason"] == "stop":
            what = "an empty answer" + (" with a call in the reasoning" if "<function=" in (m.get("reasoning_content") or "") else "")
        elif ch["finish_reason"] == "length":
            what = "no end"
        if what:
            self.leaks.append((where, what, (text or m.get("reasoning_content") or "")[-300:]))
        return m, ch["finish_reason"]


def key_of(m):
    out = []
    for c in m.get("tool_calls") or []:
        try:
            a = json.dumps(json.loads(c["function"]["arguments"] or "{}"), sort_keys=True)
        except ValueError:
            a = c["function"]["arguments"]
        out.append((c["function"]["name"], a))
    return tuple(out)


def stuck(cl, guard, tries):
    n = collections.Counter()
    for want, say, name, args, result in STUCK:
        for copies in (2, 3, 4):
            ms = [{"role": "system", "content": "You are a coding agent. Use the tools."}, {"role": "user", "content": want}]
            for k in range(copies):
                i = f"call_{k}"
                ms += [{"role": "assistant", "content": say, "tool_calls": [{"id": i, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]},
                       {"role": "tool", "tool_call_id": i, "content": result}]
            for t in range(tries):
                m, _ = cl.ask(ms, guard, "stuck", seed=100 * copies + t)
                n[copies, "again" if (name, json.dumps(args, sort_keys=True)) in key_of(m) else "other"] += 1
    return {c: (n[c, "again"], n[c, "again"] + n[c, "other"]) for c in (2, 3, 4)}


def free(cl, guard, tries):
    rows = []
    for want, results in FREE:
        for t in range(max(1, tries // 2)):
            ms = [{"role": "system", "content": "You are a coding agent. Work on your own with the tools; do not ask questions."}, {"role": "user", "content": want}]
            last, row, longest, ended = None, 0, 0, False
            for step in range(25):
                m, fin = cl.ask(ms, guard, "free", seed=1000 * t + step)
                ms.append({k: v for k, v in m.items() if v is not None})
                k = key_of(m)
                if not k:
                    ended = True
                    break
                row = row + 1 if k == last else 1
                last, longest = k, max(longest, row)
                ms += [{"role": "tool", "tool_call_id": c["id"], "content": results.get(c["function"]["name"], "error: unknown tool")} for c in m["tool_calls"]]
            rows.append((longest, step + 1, ended))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url")
    ap.add_argument("--key", default="")
    ap.add_argument("--part", default="stuck,free,leaks")
    ap.add_argument("--tries", type=int, default=4)
    ap.add_argument("--guard", default="both", choices=["on", "off", "both"])
    ap.add_argument("--strict", action="store_true", help="exit code 1 if an answer has something wrong, a session with a goal does not end, or more than one in five stuck calls is made again")
    ap.add_argument("--out")
    a = ap.parse_args()
    parts, res = a.part.split(","), {}
    for guard in {"on": [True], "off": [False], "both": [False, True]}[a.guard]:
        cl, g = Client(a.url, a.key), "with the guard" if guard else "without the guard"
        r = res[g] = {}
        if "stuck" in parts:
            r["stuck"] = stuck(cl, guard, a.tries)
            print(f"{g}: the same call once more after " + ", ".join(f"{c} equal ones: {x} of {y}" for c, (x, y) in r["stuck"].items()), flush=True)
        if "free" in parts:
            r["free"] = free(cl, guard, a.tries)
            print(f"{g}: agent sessions, longest row of equal calls / steps / came to an end: " + ", ".join(f"{x}/{y}/{'yes' if z else 'NO'}" for x, y, z in r["free"]), flush=True)
        if "leaks" in parts:
            for q in PLAIN:
                for t in range(a.tries):
                    cl.ask([{"role": "user", "content": q}], guard, "plain", seed=t, tools=TOOLS)
        r["leaks"], r["answers"] = cl.leaks, cl.answers
        print(f"{g}: {cl.answers} answers, {len(cl.leaks)} with something wrong" + "".join(f"\n    {w}: {x}: {t!r}" for w, x, t in cl.leaks[:12]), flush=True)
    bad = []
    for g, r in res.items():
        bad += [f"{g}: {len(r['leaks'])} answers with something wrong"] if r["leaks"] else []
        x, y = (sum(v[k] for v in r.get("stuck", {}).values()) for k in (0, 1))
        bad += [f"{g}: a stuck call was made again {x} times of {y}"] if y and x > y / 5 else []
        n = max(1, a.tries // 2)
        bad += [f"{g}: an agent session did not end"] if any(not e for _, _, e in r.get("free", [])[:2 * n]) else []  # (the third task waits for a job that never finishes)
    if a.out:
        json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)
    if a.strict:
        print("; ".join(bad) or "PASS")
        sys.exit(bool(bad))


if __name__ == "__main__":
    main()
