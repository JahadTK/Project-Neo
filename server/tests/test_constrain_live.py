"""Constrained output against a running server: response_format (json_object, json_schema, regex), strict tools, and the
Anthropic endpoint's output_config.format and strict tools. Standard library only.

    python3 server/tests/test_constrain_live.py http://127.0.0.1:8094 [API_KEY]

Every constrained answer must parse and follow its schema (checked here by a small validator of the keywords the server
enforces); invalid schemas must be refused with a 400; and the figures of each answer (rows drawn again, time in the
constraint, writing speed) are printed for the overhead."""
import http.client
import json
import re
import sys
from urllib.parse import urlparse

U = urlparse(sys.argv[1])
KEY = sys.argv[2] if len(sys.argv) > 2 else ""
HEAD = {"Content-Type": "application/json", **({"Authorization": "Bearer " + KEY} if KEY else {})}
bad = 0
FIG = []


def ok(cond, name, detail=""):
    global bad
    bad += not cond
    print(("ok    " if cond else "FAIL  ") + name + (f"   {detail}" if detail != "" else ""), flush=True)


def post(path, body, head=None):
    c = http.client.HTTPConnection(U.hostname, U.port, timeout=900)
    c.request("POST", path, json.dumps(body), head or HEAD)
    r = c.getresponse()
    if body.get("stream") and r.status == 200:
        out = [json.loads(ln[6:]) for ln in r if ln.startswith(b"data: {")]
        c.close()
        return r.status, out
    b = r.read()
    c.close()
    return r.status, json.loads(b)


def valid(v, s, root=None, path="$"):
    """None if v follows schema s (the keywords the server enforces), else where it does not."""
    root = root or s
    if s is True or s == {}:
        return None
    if "$ref" in s:
        node = root
        for part in s["$ref"][2:].split("/"):
            node = node[part] if s["$ref"] != "#" else root
        return valid(v, node if s["$ref"] != "#" else root, root, path)
    if "const" in s:
        return None if v == s["const"] else f"{path}: not the const"
    if "enum" in s:
        return None if v in s["enum"] else f"{path}: {v!r} not in the enum"
    for k in ("anyOf", "oneOf"):
        if k in s:
            return None if any(valid(v, x, root, path) is None for x in s[k]) else f"{path}: no {k} branch"
    t = s.get("type")
    types = t if isinstance(t, list) else [t] if t else []
    names = {bool: "boolean", int: "integer", float: "number", str: "string", list: "array", dict: "object", type(None): "null"}
    got = names[type(v)]
    if types and got not in types and not (got == "integer" and "number" in types):
        return f"{path}: {got} where the schema says {types}"
    if isinstance(v, str):
        if "minLength" in s and len(v) < s["minLength"] or "maxLength" in s and len(v) > s["maxLength"]:
            return f"{path}: length {len(v)}"
        if "pattern" in s and not re.search(s["pattern"], v):
            return f"{path}: pattern"
    if isinstance(v, list):
        if len(v) < s.get("minItems", 0) or ("maxItems" in s and len(v) > s["maxItems"]):
            return f"{path}: {len(v)} items"
        for i, x in enumerate(v):
            e = valid(x, s.get("items", True), root, f"{path}[{i}]")
            if e:
                return e
    if isinstance(v, dict):
        props = s.get("properties") or {}
        for k in s.get("required") or []:
            if k not in v:
                return f"{path}: {k} missing"
        for k, x in v.items():
            if props and k not in props:
                return f"{path}: {k} is not in properties"
            e = valid(x, props.get(k, s.get("additionalProperties", True)), root, f"{path}.{k}")
            if e:
                return e
    return None


def chat(schema=None, rf=None, prompt="", effort="off", max_tokens=1200, **kw):
    if rf is None:
        rf = {"type": "json_schema", "json_schema": {"name": "x", "schema": schema}}
    body = dict(messages=[{"role": "user", "content": prompt}], max_tokens=max_tokens, temperature=0, reasoning_effort=effort,
                response_format=rf, **kw)
    return post("/v1/chat/completions", body)


def figures(name, r):
    t = r.get("timings") or {}
    c = t.get("constraint") or {}
    FIG.append((name, t.get("predicted_n"), t.get("predicted_per_second"), c.get("redrawn"), c.get("redrawn_again"), c.get("drafts_cut"),
                c.get("ms"), c.get("masks"), c.get("mask_ms")))


SCHEMAS = [
    ("a nested person", "Make up a person: name, age, address and three hobbies.", {
        "type": "object", "properties": {
            "name": {"type": "string"}, "age": {"type": "integer"},
            "address": {"type": "object", "properties": {"street": {"type": "string"}, "city": {"type": "string"}, "zip": {"type": "string", "pattern": "^[0-9]{5}$"}},
                        "required": ["street", "city", "zip"]},
            "hobbies": {"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 3}},
        "required": ["name", "age", "address", "hobbies"]}),
    ("enums and numbers", "Rate the film Casablanca.", {
        "type": "object", "properties": {"verdict": {"enum": ["masterpiece", "good", "average", "bad"]},
                                         "score": {"type": "number"}, "votes": {"type": "integer"}, "recommended": {"type": "boolean"},
                                         "genres": {"type": "array", "items": {"enum": ["drama", "romance", "war", "comedy"]}, "maxItems": 4}},
        "required": ["verdict", "score", "votes", "recommended", "genres"]}),
    ("strings with escapes", "Give a JSON object whose 'quote' is a famous quotation including its quotation marks, whose 'code' "
     "is a two-line Python function with a backslash in a string, and whose 'path' is a Windows path.", {
        "type": "object", "properties": {"quote": {"type": "string"}, "code": {"type": "string"}, "path": {"type": "string"}},
        "required": ["quote", "code", "path"]}),
    ("non-ASCII text", "Give the word for 'thank you' in Japanese, Greek, French and as an emoji.", {
        "type": "object", "properties": {"ja": {"type": "string"}, "el": {"type": "string"}, "fr": {"type": "string"}, "emoji": {"type": "string"}},
        "required": ["ja", "el", "fr", "emoji"]}),
    ("an array of objects", "List the three largest planets with their diameters in km.", {
        "type": "array", "items": {"type": "object", "properties": {"planet": {"type": "string"}, "diameter_km": {"type": "integer"}},
                                   "required": ["planet", "diameter_km"]}, "minItems": 3, "maxItems": 3}),
    ("recursion", "Describe a small file tree with a root folder holding two files and a subfolder with one file.", {
        "$defs": {"node": {"type": "object", "properties": {"name": {"type": "string"}, "children": {"type": "array", "items": {"$ref": "#/$defs/node"}}},
                           "required": ["name", "children"]}}, "$ref": "#/$defs/node"}),
    ("optional and nullable", "Describe the book Dune; leave out what you do not know.", {
        "type": "object", "properties": {"title": {"type": "string"}, "author": {"type": "string"}, "year": {"type": "integer"},
                                         "isbn": {"type": ["string", "null"]}, "sequel": {"type": "string"}, "pages": {"type": "integer"}},
        "required": ["title", "author"]}),
]


def main():
    for name, prompt, schema in SCHEMAS:
        s, r = chat(schema, prompt=prompt)
        if s != 200:
            ok(False, name, r)
            continue
        c = r["choices"][0]
        try:
            v = json.loads(c["message"]["content"])
            e = valid(v, schema)
        except ValueError as ex:
            v, e = None, f"not JSON: {ex}"
        ok(e is None and c["finish_reason"] == "stop", f"json_schema, {name}", e or json.dumps(v, ensure_ascii=False)[:100])
        figures(name, r)
    # with reasoning: free reasoning, then the JSON
    s, r = chat(SCHEMAS[1][2], prompt=SCHEMAS[1][1], effort="low", max_tokens=3000)
    m = r["choices"][0]["message"]
    ok(bool(m.get("reasoning_content")) and valid(json.loads(m["content"]), SCHEMAS[1][2]) is None, "with reasoning: the answer follows the schema",
       (len(m.get("reasoning_content") or ""), m["content"][:60]))
    figures("with reasoning", r)
    # json_object, streamed
    s, chunks = chat(rf={"type": "json_object"}, prompt="Describe a cat as JSON.", stream=True)
    text = "".join(x["choices"][0]["delta"].get("content") or "" for x in chunks if x.get("choices"))
    try:
        ok(isinstance(json.loads(text), dict), "json_object streamed", text[:80])
    except ValueError:
        ok(False, "json_object streamed", text[:200])
    # a model asked for something else than JSON still writes JSON
    s, r = chat(rf={"type": "json_object"}, prompt="Write a haiku about autumn. Do not use JSON.")
    try:
        ok(isinstance(json.loads(r["choices"][0]["message"]["content"]), dict), "json_object against the prompt", r["choices"][0]["message"]["content"][:80])
    except ValueError:
        ok(False, "json_object against the prompt", r["choices"][0]["message"]["content"][:200])
    figures("against the prompt", r)
    # drawn to blank space: the bounded whitespace cannot stall
    s, r = chat(rf={"type": "json_object"}, max_tokens=400,
                prompt="Output a JSON object with keys a, b and c. Put two hundred blank lines and many spaces before every key and value.")
    c = r["choices"][0]
    ok(c["finish_reason"] == "stop" and isinstance(json.loads(c["message"]["content"]), dict), "whitespace cannot stall",
       (c["finish_reason"], r["usage"]["completion_tokens"]))
    # max_tokens in the middle: finish length, the partial text as it is
    s, r = chat(SCHEMAS[0][2], prompt=SCHEMAS[0][1], max_tokens=12)
    c = r["choices"][0]
    ok(c["finish_reason"] == "length" and c["message"]["content"].startswith("{"), "max_tokens mid-JSON: finish length, partial text",
       repr(c["message"]["content"]))
    # regex
    s, r = chat(rf={"type": "regex", "regex": r"(yes|no), because [a-z ,]{10,80}\."}, prompt="Is the sea salty? Answer yes or no, then why.")
    ok(re.fullmatch(r"(yes|no), because [a-z ,]{10,80}\.", r["choices"][0]["message"]["content"]) is not None, "regex",
       r["choices"][0]["message"]["content"])
    # completions too
    s, r = post("/v1/completions", {"prompt": "A JSON object describing the colour red:", "max_tokens": 200, "temperature": 0,
                                    "response_format": {"type": "json_object"}})
    try:
        ok(isinstance(json.loads(r["choices"][0]["text"]), dict), "completions with json_object", r["choices"][0]["text"][:60])
    except ValueError:
        ok(False, "completions with json_object", r["choices"][0]["text"][:200])
    # strict tools: the arguments follow the schema
    tools = [{"type": "function", "function": {"name": "book_table", "description": "Book a restaurant table", "strict": True, "parameters": {
        "type": "object", "properties": {"restaurant": {"type": "string"}, "people": {"type": "integer"}, "time": {"type": "string", "pattern": "^[0-2][0-9]:[0-5][0-9]$"},
                                         "terrace": {"type": "boolean"}, "diet": {"type": "array", "items": {"enum": ["vegan", "vegetarian", "gluten-free", "none"]}}},
        "required": ["restaurant", "people", "time", "terrace", "diet"]}}}]
    q = [{"role": "user", "content": "Book a table at Chez Panisse for four at half past seven in the evening, outside, one of us is vegan."}]
    for tc in ("auto", "required"):
        s, r = post("/v1/chat/completions", {"messages": q, "tools": tools, "tool_choice": tc, "max_tokens": 600, "temperature": 0, "reasoning_effort": "off"})
        calls = r["choices"][0]["message"].get("tool_calls") or []
        args = json.loads(calls[0]["function"]["arguments"]) if calls else None
        e = valid(args, tools[0]["function"]["parameters"]) if args is not None else "no call"
        ok(e is None, f"strict tool, tool_choice {tc}: the arguments follow the schema", e or args)
        figures(f"strict tool {tc}", r)
    # response_format and strict tools together: either a call or the JSON
    s, r = post("/v1/chat/completions", {"messages": [{"role": "user", "content": "What is 2 + 2? Answer as JSON {\"answer\": n}."}], "tools": tools,
                                         "max_tokens": 300, "temperature": 0, "reasoning_effort": "off",
                                         "response_format": {"type": "json_schema", "json_schema": {"name": "a", "schema": {
                                             "type": "object", "properties": {"answer": {"type": "integer"}}, "required": ["answer"]}}}})
    m = r["choices"][0]["message"]
    ok(bool(m.get("tool_calls")) or json.loads(m["content"]).get("answer") == 4, "response_format with strict tools", m.get("content"))
    # refused clearly
    for sch, words in (({"type": "integer", "minimum": 1}, "minimum"), ({"type": "object", "properties": {"a": {"type": "chars"}}}, "chars"),
                       ({"$ref": "#/nowhere"}, "nowhere")):
        s, r = chat(sch, prompt="x")
        ok(s == 400 and words in r["error"]["message"], f"refused: {words}", r.get("error", {}).get("message"))
    s, r = chat(rf={"type": "grammar", "grammar": "root ::= root \"x\""}, prompt="x")
    ok(s == 400 and "left-recursive" in r["error"]["message"], "refused: a bad grammar", r.get("error", {}).get("message"))
    s, r = chat(rf={"type": "xml"}, prompt="x")
    ok(s == 400 and "xml" in r["error"]["message"], "refused: an unknown response_format type")
    # Anthropic: output_config.format and a strict tool
    ah = {"Content-Type": "application/json", "x-api-key": KEY or "x", "anthropic-version": "2023-06-01"}
    s, r = post("/v1/messages", {"model": "neo", "max_tokens": 800, "temperature": 0, "thinking": {"type": "disabled"},
                                 "messages": [{"role": "user", "content": SCHEMAS[1][1]}],
                                 "output_config": {"format": {"type": "json_schema", "schema": SCHEMAS[1][2]}}}, ah)
    txt = "".join(b.get("text", "") for b in r.get("content", []) if b["type"] == "text")
    try:
        ok(valid(json.loads(txt), SCHEMAS[1][2]) is None, "Anthropic output_config.format", txt[:80])
    except ValueError:
        ok(False, "Anthropic output_config.format", txt[:200])
    atools = [{"name": "book_table", "description": "Book a restaurant table", "strict": True, "input_schema": tools[0]["function"]["parameters"]}]
    s, r = post("/v1/messages", {"model": "neo", "max_tokens": 800, "temperature": 0, "thinking": {"type": "disabled"}, "tools": atools,
                                 "tool_choice": {"type": "any"}, "messages": q}, ah)
    uses = [b for b in r.get("content", []) if b["type"] == "tool_use"]
    ok(uses and valid(uses[0]["input"], atools[0]["input_schema"]) is None, "Anthropic strict tool", uses[0]["input"] if uses else r)
    print("\nfigures: name, tokens, tok/s, rows drawn again, again after a superset mask, drafts cut, constraint ms, masks, mask ms")
    for f in FIG:
        print("  ", f)
    print("PASS" if not bad else f"FAIL ({bad})")
    sys.exit(1 if bad else 0)


main()
