#!/usr/bin/env python3
"""Writing speed and drafting per kind of text. Standard library only.

    python3 bench/draft_kinds.py URL SET [TEMPS [MAX_TOKENS [OUT.json [JOBS [REPEATS]]]]]

SET: dev (used to tune the drafting), edits (for the lookup), test (not used for it), think (nor this; reasoning at the server's own
effort). TEMPS: e.g. 0,1 (default), or with top_p and top_k: 0.7/0.8/20 (else the server's own). JOBS: so many requests at a time (slots).
DRAFT_KINDS_SEED: added to the seeds, for other draws of the same prompts.
Kinds: prose, code, chat, edit (a file repeated with a change), json (constrained and tool calls), reason (reasoning on), lang."""
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))


def src(name, a=0, b=None):
    return "".join(open(os.path.join(HERE, name), encoding="utf-8").readlines()[a:b])


def edit(name, ask, b=90):
    return f"Here is a file:\n\n```\n{src(name, 0, b)}\n```\n\n{ask} Output only the whole file."


TOOLS = [{"type": "function", "function": {"name": n, "description": d, "parameters": {"type": "object", "properties": p, "required": list(p)}}} for n, d, p in (
    ("write_file", "Write a text file", {"path": {"type": "string"}, "content": {"type": "string"}}),
    ("search", "Search the project", {"pattern": {"type": "string"}, "folder": {"type": "string"}}))]
SCHEMA = {"type": "json_schema", "json_schema": {"name": "s", "strict": True, "schema": {"type": "object", "additionalProperties": False, "required": ["title", "items"], "properties": {
    "title": {"type": "string"}, "items": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["name", "year", "note"], "properties": {
        "name": {"type": "string"}, "year": {"type": "integer"}, "note": {"type": "string"}}}}}}}}

SETS = {
    "dev": {
        "prose": ["Write a short story about a clockmaker who repairs a clock that runs backwards.",
                  "Write an essay on how canals changed trade in the eighteenth century.",
                  "Describe a market square early on a winter morning, in about 300 words.",
                  "Write a newspaper article about a town that rebuilt its library after a flood."],
        "code": ["Write a C++ LRU cache class template with get, put and a test main.",
                 "Write a Python module that tails a log file, counts errors per minute and prints a table.",
                 "Write a TypeScript function that diffs two nested objects, with types and three examples.",
                 "Write a Rust command line tool that counts words per file, in parallel with threads."],
        "chat": ["My bread is always dense. What am I doing wrong?",
                 "What should I look at before buying a used car?",
                 "Can you compare SQLite and PostgreSQL for a small web shop?",
                 "Give me a four day plan for a first visit to Lisbon."],
        "edit": [edit("draft_corpus.py", "Rename the variable `files` to `paths` everywhere."),
                 edit("chat_turns.py", "Add a one-line comment above every function."),
                 edit("needle.py", "Translate every comment and docstring into Spanish; leave the code alone."),
                 edit("ctx_speed.py", "Replace `urllib.request` with the `requests` package.")],
        "json": ["List six important bridges with the year they opened and a note.",
                 "Create a Python script hello_args.py that prints its arguments, one per line, with its number. Use the tool.",
                 "List eight programming languages with their first year and a note about each.",
                 "Write a README.md for a tool that renames photos by date. Use the tool."],
        "reason": ["Three friends share 47 marbles. Ann has twice as many as Ben, and Cal has five fewer than Ann. How many has each?",
                   "Is 1,027 prime? Work it out.",
                   "How many ways are there to place two rooks on a chessboard so that they do not attack each other?",
                   "A function f satisfies f(x + y) = f(x) + f(y) + 2xy and f(1) = 3. Find f(10)."],
        "lang": ["Erkläre in etwa 250 Wörtern, wie ein Kühlschrank funktioniert.",
                 "Escribe una carta a un vecino para invitarle a una fiesta en el jardín.",
                 "Explique comment fonctionne une éclipse de Lune, en 250 mots.",
                 "Napiši kratek opis Bleda za turiste, približno 200 besed."],
    },
    "edits": {  # more edits, for the lookup (tuning)
        "edit": [edit(f, ask) for f, ask in (
            ("../engine/src/mem.cpp", "Rename the namespace `neo` to `engine`."),
            ("../engine/src/gate.h", "Shorten every comment to at most ten words."),
            ("../engine/src/disk.h", "Add `[[nodiscard]]` to every function that returns a value."),
            ("../engine/src/pages.cpp", "Replace every `std::lock_guard<std::mutex>` with `std::scoped_lock`."),
            ("../server/logprobs.py", "Add type hints to every function."),
            ("../server/metrics.py", "Use single quotes for all strings."),
            ("../server/stop.py" if os.path.exists(os.path.join(HERE, "../server/stop.py")) else "gguf_tensors.py", "Rename every function to camelCase, and its calls."),
            ("samp_check.py", "Turn the script into a module with a `main(argv)` function."),
            ("needle_multi.py", "Change the port in the examples to 9000 and the word `needle` to `secret` everywhere."),
            ("step_report.py", "Remove every comment."),
            ("evict_cards.py", "Replace f-strings with str.format."),
            ("../docs/notes-responses.md", "Fix the grammar and write all headings in capitals."))]},
    "think": {
        "prose": ["Write the opening page of a novel set on a research ship in the Arctic.",
                  "Write a speech for a retiring school principal, about three minutes long."],
        "code": ["Write a Python function that merges overlapping time intervals, and tests for the edge cases.",
                 "My Go program deadlocks when two goroutines send on an unbuffered channel and nobody reads. Show the problem and two fixes."],
        "chat": ["Should I rent or buy a home if I may move again in four years?",
                 "Why does my laptop get slower when it runs on battery, and what can I change?"],
        "edit": [edit("trace_cls.py", "Add docstrings to every function and rename one-letter arguments to words."),
                 edit("tail_mass.py", "Wrap the script in a main function and add argument parsing with argparse.")],
        "json": ["List five famous observatories with the year they opened and a note.",
                 "Create a Makefile for a C project with a src folder and tests. Use the tool."],
        "reason": ["Two trains 300 km apart drive towards each other at 70 and 80 km/h. A bird flies between them at 100 km/h until they meet. How far does it fly?",
                   "How many three-digit numbers have digits that add up to 10?"],
        "lang": ["Erkläre den Unterschied zwischen Wetter und Klima mit zwei Beispielen.",
                 "Escribe un correo formal para pedir una reunión con el ayuntamiento."],
    },
    "test": {
        "prose": ["Write a scene in which two old rivals meet on a delayed train.",
                  "Write an essay on what makes a good public park.",
                  "Describe the work of a lighthouse keeper over one year."],
        "code": ["Write a Go HTTP server with two routes, middleware for logging, and graceful shutdown.",
                 "Write a Python class for a matrix with addition, multiplication and transpose, plus unit tests.",
                 "Write a SQL schema for a hotel booking system and four useful queries."],
        "chat": ["How do I remove a red wine stain from a wool carpet?",
                 "I have an interview for a team lead job tomorrow. Any tips?",
                 "Explain the difference between a virus and a bacterium to a ten-year-old, then to a student."],
        "edit": [edit("mixes.py", "Rename the function `main` to `run_all` and add type hints to every function."),
                 edit("hesitation.py", "Change every print to use the logging module."),
                 edit("trace_avg.py", "Fix any typos in comments and wrap lines longer than 100 characters.")],
        "json": ["List seven famous ships with the year they were launched and a note.",
                 "Create a shell script backup.sh that copies a folder to a dated archive and keeps the last five. Use the tool.",
                 "List six scientific instruments with the year of invention and a note."],
        "reason": ["A tank fills in 6 hours by pipe A and 4 hours by pipe B; a drain empties it in 12. How long with all three open?",
                   "What is the last digit of 7 to the power 2026?",
                   "Five people sit in a row. In how many orders are Ana and Bo not next to each other?"],
        "lang": ["Schreibe eine kurze Anleitung zum Wechseln eines Fahrradschlauchs.",
                 "Scrivi un breve racconto su un gatto che vive in una biblioteca.",
                 "Explica qué es la fotosíntesis a un estudiante de secundaria."],
    },
}


def body(name, kind, i, prompt, samp, max_tokens):
    temp, *cuts = (float(x) for x in samp.split("/"))
    b = {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "temperature": temp}
    if cuts:
        b.update(top_p=cuts[0], top_k=int(cuts[1]), min_p=0)
    if name != "think":
        b["reasoning_effort"] = "low" if kind == "reason" else "off"
    if temp:
        b["seed"] = 100 + i + int(os.environ.get("DRAFT_KINDS_SEED", 0))
    if kind == "json":
        b.update({"tools": TOOLS} if "the tool" in prompt else {"response_format": SCHEMA})
    return b


def main():
    url, name = sys.argv[1].rstrip("/"), sys.argv[2]
    temps = (sys.argv[3] if len(sys.argv) > 3 else "0,1").split(",")
    max_tokens = int(sys.argv[4]) if len(sys.argv) > 4 else 400
    out = sys.argv[5] if len(sys.argv) > 5 else ""
    jobs = int(sys.argv[6]) if len(sys.argv) > 6 else 1
    repeats = int(sys.argv[7]) if len(sys.argv) > 7 else 1
    todo = [(t, k, i, p) for _ in range(repeats) for t in temps for k, ps in SETS[name].items() for i, p in enumerate(ps)]

    def one(x):
        t, k, i, p = x
        r = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body(name, k, i, p, t, max_tokens)).encode(), {"Content-Type": "application/json"})
        d = json.load(urllib.request.urlopen(r, timeout=1800))
        m = d["choices"][0]["message"]
        return {"temp": float(t.split("/")[0]), "samp": t, "kind": k, "i": i, "timings": d["timings"], "text": [m.get("reasoning_content"), m.get("content"), m.get("tool_calls")]}

    t0 = time.time()
    with ThreadPoolExecutor(jobs) as ex:
        res = list(ex.map(one, todo))
    wall = time.time() - t0
    for t in temps:
        for k in [*SETS[name], "all"]:
            rs = [r["timings"] for r in res if r["samp"] == t and k in (r["kind"], "all")]
            n, ms, st, dr, ac = (sum(r[f] for r in rs) for f in ("predicted_n", "predicted_ms", "steps", "draft_n", "draft_n_accepted"))
            print(f"temp {t} {k:<7} {n:6d} tokens {1e3 * n / ms:7.1f} tok/s  {n / st:5.2f} tokens/step  {dr / st:5.2f} drafted/step  {ac / st:5.2f} accepted/step  {ac / max(1, dr):.3f} accepted/drafted  {ms / st:6.2f} ms/step")
    print(f"total {sum(r['timings']['predicted_n'] for r in res) / wall:.1f} tok/s over {wall:.0f} s, {jobs} at a time")
    if out:
        json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
