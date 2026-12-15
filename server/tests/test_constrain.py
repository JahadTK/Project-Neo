"""Constrained output without a card: schemas, regular expressions and tool schemas to grammars (server/constrain.py), and
the engine's constraint (engine/src/constrain.cpp) following real tokenizations through them.

    python3 server/tests/test_constrain.py MODEL.gguf [engine/build/libsolo_api.so]

For each case, texts that fit must be taken token by token to the end (and the end token then allowed), texts that do not
fit must be refused at some token, and at every position the mask must hold every token allows() takes. Schemas the server
cannot enforce must be refused with a message that names the keyword."""
import ctypes
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import constrain as C  # noqa: E402
import logprobs  # noqa: E402
import solo_server as S  # noqa: E402

MODEL = sys.argv[1]
LIB = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "../../engine/build/libsolo_api.so")
bad = 0


def ok(cond, name, detail=""):
    global bad
    bad += not cond
    print(("ok    " if cond else "FAIL  ") + name + (f"   {detail}" if detail != "" else ""), flush=True)


kv = S.read_gguf_kv(MODEL)
TOK, VOCAB, EOG = S.build_tokenizer(kv)
TYPES = kv["tokenizer.ggml.token_type"]
T = logprobs.Tokens(VOCAB, TYPES)
NV = len(VOCAB)
END = TOK.token_to_id("<|im_end|>")
OPEN, CLOSE, THINK_END = TOK.token_to_id("<tool_call>"), TOK.token_to_id("</tool_call>"), TOK.token_to_id("</think>")
L = ctypes.CDLL(LIB)
L.solo_vocab_new.restype = ctypes.c_void_p
L.solo_vocab_new.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_long), ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
L.solo_grammar_new.restype = ctypes.c_void_p
L.solo_grammar_new.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
L.solo_constraint_new.restype = ctypes.c_void_p
L.solo_constraint_new.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
                                  ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
for f in ("solo_constraint_free", "solo_grammar_free"):
    getattr(L, f).argtypes = [ctypes.c_void_p]
L.solo_constraint_allows.argtypes = [ctypes.c_void_p, ctypes.c_int]
L.solo_constraint_advance.argtypes = [ctypes.c_void_p, ctypes.c_int]
L.solo_constraint_complete.argtypes = [ctypes.c_void_p]
L.solo_constraint_mask.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_int]
offs, at = [0], 0
for b in T.bytes:
    at += len(b)
    offs.append(at)
VOC = L.solo_vocab_new(b"".join(T.bytes), (ctypes.c_long * len(offs))(*offs), NV, bytes(T.special), NV)
WORDS = (NV + 31) // 32
MASK = (ctypes.c_uint32 * WORDS)()
RNG = random.Random(7)


def grammar(text):
    err = ctypes.create_string_buffer(512)
    g = L.solo_grammar_new(text.encode(), err, 512)
    return g, err.value.decode()


def make(text, in_think=False, specials=(OPEN, CLOSE)):
    g, err = grammar(text)
    if not g:
        raise RuntimeError(err + "\n" + text)
    e = (ctypes.c_int * 1)(END)
    sp = (ctypes.c_int * len(specials))(*specials)
    err = ctypes.create_string_buffer(512)
    c = L.solo_constraint_new(VOC, g, 1 if in_think else 0, THINK_END, e, 1, -1, sp, len(specials), err, 512)
    L.solo_grammar_free(g)  # the constraint keeps its own reference
    return c


def ids_of(text):
    return TOK.encode(text, add_special_tokens=False).ids


def follow(c, ids, check_mask=True):
    """(index of the first token refused or None, mask mismatches)"""
    mism = 0
    for i, t in enumerate(ids):
        if check_mask and i % 3 == 0:
            L.solo_constraint_mask(c, MASK, WORDS)
            for q in [t] + [RNG.randrange(NV) for _ in range(40)]:
                inmask = (MASK[q >> 5] >> (q & 31)) & 1
                if L.solo_constraint_allows(c, q) == 1 and not inmask:
                    mism += 1  # a superset mask is fine; a token allows() takes must be in it
        if L.solo_constraint_allows(c, t) != 1:
            return i, mism
        L.solo_constraint_advance(c, t)
    return None, mism


def accepts(text_or_ids, gtext, name, in_think=False):
    ids = text_or_ids if isinstance(text_or_ids, list) else ids_of(text_or_ids)
    c = make(gtext, in_think)
    at, mism = follow(c, ids)
    end = L.solo_constraint_allows(c, END) == 1
    L.solo_constraint_free(c)
    ok(at is None and end and mism == 0, name, f"refused at token {at}: {TOK.decode(ids[max(0, (at or 0) - 3):(at or 0) + 1])!r}"
       if at is not None else ("" if end else "the end token is not allowed") + (f" {mism} mask misses" if mism else ""))


def refuses(text, gtext, name):
    ids = ids_of(text) if isinstance(text, str) else text
    c = make(gtext)
    at, _ = follow(c, ids, False)
    whole = at is None and L.solo_constraint_allows(c, END) == 1
    L.solo_constraint_free(c)
    ok(not whole, name, "taken whole" if whole else f"refused at token {at}")


def schema_refused(schema, words, name):
    try:
        C.schema_grammar(schema)
    except C.SchemaError as e:
        ok(all(w in str(e) for w in words), name, str(e))
        return
    ok(False, name, "not refused")


def main():
    # ---- json_object
    jo = C.from_request({"response_format": {"type": "json_object"}})[1]
    for o in ({"a": 1, "b": [True, None, -2.5e3], "c": {"d": "x"}}, {}, {"k": "Zürich — 中文 😀 \"quoted\" back\\slash\nnew line"}):
        accepts(json.dumps(o, ensure_ascii=False), jo, f"json_object compact: {json.dumps(o, ensure_ascii=False)[:30]}")
        accepts(json.dumps(o, ensure_ascii=False, indent=2), jo, "json_object indented")
    accepts(json.dumps({"k": "é中"}), jo, "json_object with \\u escapes")
    refuses("[1, 2]", jo, "json_object: an array is refused")
    refuses('{"a": 1,}', jo, "json_object: a trailing comma is refused")
    refuses("```json\n{}\n```", jo, "json_object: a code fence is refused")
    refuses('{"a": NaN}', jo, "json_object: NaN is refused")
    # whitespace: at most 20 between tokens, 4 before the value
    accepts("{" + " " * 20 + '"a": 1}', jo, "20 spaces between tokens")
    refuses("{" + " " * 21 + '"a": 1}', jo, "21 spaces are refused")
    refuses("\n" * 5 + "{}", jo, "5 newlines before the value are refused")
    # UTF-8: whole characters only. A token that is half a character can come, but the string cannot close after it
    half = next(i for i, b in enumerate(T.bytes) if not T.special[i] and len(b) == 1 and 0xE0 <= b[0] <= 0xEF)
    c = make(jo)
    pre = ids_of('{"a": "')
    for t in pre:
        L.solo_constraint_advance(c, t)
    took_half = L.solo_constraint_allows(c, half) == 1
    L.solo_constraint_advance(c, half)
    quote = ids_of('"')[0]
    ok(took_half and L.solo_constraint_allows(c, quote) != 1 and L.solo_constraint_allows(c, END) != 1,
       "a string cannot close in the middle of a character", f"lead byte token {half}")
    L.solo_constraint_free(c)
    # ---- schemas
    person = {"type": "object", "properties": {
        "name": {"type": "string", "minLength": 1, "maxLength": 40}, "age": {"type": "integer"},
        "email": {"type": "string", "format": "email"}, "role": {"enum": ["admin", "user", "guest"]},
        "zip": {"type": "string", "pattern": "^[0-9]{5}$"}, "scores": {"type": "array", "items": {"type": "number"}, "minItems": 1, "maxItems": 3},
        "tags": {"type": "array", "items": {"type": "string"}}, "active": {"type": "boolean"}, "nick": {"type": ["string", "null"]},
        "born": {"type": "string", "format": "date"}, "id": {"type": "string", "format": "uuid"},
        "home": {"type": "object", "properties": {"city": {"type": "string"}, "geo": {"type": "array", "prefixItems": [{"type": "number"}, {"type": "number"}]}},
                 "required": ["city"]}},
        "required": ["name", "age", "role", "scores", "active", "home"]}
    g = C.schema_grammar(person)
    good = {"name": "Ada \"Countess\" Lovelace", "age": 36, "email": "ada@example.org", "role": "admin", "zip": "01234",
            "scores": [9.5, -3, 1e-2], "tags": ["math", "ποίηση", "数学", "🧮"], "active": True, "nick": None, "born": "1815-12-10",
            "id": "123e4567-e89b-12d3-a456-426614174000", "home": {"city": "London", "geo": [51.5, -0.12]}}
    accepts(json.dumps(good, ensure_ascii=False), g, "person: every property")
    accepts(json.dumps(good, ensure_ascii=False, indent=2), g, "person: indented")
    least = {"name": "B", "age": 0, "role": "guest", "scores": [1], "active": False, "home": {"city": "Ås"}}
    accepts(json.dumps(least), g, "person: the required properties only")
    for k, v, why in (("age", 3.5, "a float for an integer"), ("role", "root", "a value outside the enum"), ("zip", "1234", "a pattern miss"),
                      ("scores", [], "fewer items than minItems"), ("scores", [1, 2, 3, 4], "more than maxItems"), ("name", "", "minLength"),
                      ("email", "not-an-email", "the email format"), ("born", "1815-13-10", "the date format"), ("active", "yes", "a string for a boolean")):
        refuses(json.dumps(dict(least, **{k: v})), g, f"person: refused, {why}")
    refuses(json.dumps({k: v for k, v in least.items() if k != "age"}), g, "person: refused, a required property missing")
    refuses(json.dumps(dict(least, extra=1)), g, "person: refused, a property the schema does not name")
    order = dict(least)
    refuses(json.dumps({"age": 0, **{k: v for k, v in order.items() if k != "age"}}), g, "person: refused, properties out of the schema's order")
    tree = {"$defs": {"n": {"type": "object", "properties": {"v": {"type": "integer"}, "kids": {"type": "array", "items": {"$ref": "#/$defs/n"}}},
                           "required": ["v", "kids"]}}, "$ref": "#/$defs/n"}
    accepts(json.dumps({"v": 1, "kids": [{"v": 2, "kids": []}, {"v": 3, "kids": [{"v": 4, "kids": [{"v": 5, "kids": []}]}]}]}),
            C.schema_grammar(tree), "recursion through $ref")
    any_of = {"type": "object", "properties": {"x": {"anyOf": [{"type": "integer"}, {"type": "string", "enum": ["auto"]}]},
                                               "c": {"const": {"k": [1, 2]}}}, "required": ["x", "c"]}
    accepts('{"x": "auto", "c": {"k":[1,2]}}', C.schema_grammar(any_of), "anyOf and const")
    accepts('{"x": 12, "c": {"k":[1,2]}}', C.schema_grammar(any_of), "anyOf, the other branch")
    accepts('["a", 1, true]', C.schema_grammar({"type": "array", "prefixItems": [{"type": "string"}, {"type": "integer"}], "items": {"type": "boolean"}}),
            "prefixItems then items")
    accepts('{"k1": 1, "k2": 2}', C.schema_grammar({"type": "object", "additionalProperties": {"type": "integer"}}), "a map (additionalProperties schema)")
    accepts('"just a string"', C.schema_grammar({"type": "string"}), "a top-level string")
    # schemas refused, clearly
    schema_refused({"type": "integer", "minimum": 0}, ["minimum", "not supported"], "refused: minimum")
    schema_refused({"type": "object", "properties": {"a": {"type": "number", "multipleOf": 2}}}, ["multipleOf", "/properties/a"], "refused: multipleOf, with its place")
    schema_refused({"type": "strnig"}, ["strnig"], "refused: an unknown type")
    schema_refused({"$ref": "#/$defs/missing"}, ["missing"], "refused: a $ref to nowhere")
    schema_refused({"$ref": "http://example.com/s.json"}, ["$ref"], "refused: an outside $ref")
    schema_refused({"type": "string", "pattern": "(a)\\1"}, ["back-references"], "refused: a back-reference in a pattern")
    schema_refused({"type": "object", "properties": {"a": {}}, "required": ["b"], "additionalProperties": False}, ["required", "b"],
                   "refused: required names a missing property")
    schema_refused({"type": "array", "minItems": 3, "maxItems": 2}, ["maxItems"], "refused: maxItems below minItems")
    g2, err = grammar("root ::= root \"a\" | \"b\"\n")
    ok(not g2 and "left-recursive" in err, "refused: a left-recursive grammar", err)
    g2, err = grammar("root ::= undefined\n")
    ok(not g2 and "not defined" in err, "refused: an undefined rule", err)
    # ---- regex
    rg = C.regex_grammar(r"(yes|no)( \(\d{1,3}%\))?")
    accepts("yes (95%)", rg, "regex: yes (95%)")
    accepts("no", rg, "regex: no")
    refuses("maybe", rg, "regex: refused")
    accepts("2026-12-14", C.regex_grammar(r"\d{4}-\d{2}-\d{2}"), "regex: a date")
    accepts("Ça va, 東京!", C.regex_grammar(r"[^\n]{1,40}"), "regex: a negated class takes non-ASCII")
    # ---- strict tools: the model's call format, arguments to the schema
    tools = [{"type": "function", "function": {"name": "get_weather", "strict": True, "parameters": {"type": "object", "properties": {
        "city": {"type": "string"}, "days": {"type": "integer"}, "unit": {"type": "string", "enum": ["c", "f"]},
        "opts": {"type": "object", "properties": {"hourly": {"type": "boolean"}}, "required": ["hourly"]}},
        "required": ["city", "days"]}}},
        {"type": "function", "function": {"name": "free_tool", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}}]
    tg = C.tool_grammar(tools)
    call = ("<tool_call>\n<function=get_weather>\n<parameter=city>\nSão Paulo\n</parameter>\n<parameter=days>\n3\n</parameter>\n"
            "<parameter=unit>\nc\n</parameter>\n<parameter=opts>\n{\"hourly\": true}\n</parameter>\n</function>\n</tool_call>")
    accepts(call, tg, "strict tool: a call that fits")
    accepts("Let me check.\n\n" + call, tg, "strict tool: text, then the call")
    accepts(call + "\n" + call.replace("São Paulo", "Lima"), tg, "strict tool: two calls")
    accepts("No tool needed: it is sunny.", tg, "strict tool: an answer without a call")
    accepts("<tool_call>\n<function=free_tool>\n<parameter=q>\nanything <at> all\n</parameter>\n</function>\n</tool_call>", tg,
            "a tool that is not strict: its call as the model writes it")
    accepts(call.replace("São Paulo", "line one\nline two\n<b>bold</b>\n</param"), tg, "strict tool: a string with lines, tags, a near miss")
    refuses(call.replace("\n3\n", "\nthree\n"), tg, "strict tool: refused, text for an integer")
    refuses(call.replace("\nc\n</parameter>", "\nkelvin\n</parameter>"), tg, "strict tool: refused, outside the enum")
    refuses(call.replace("<parameter=days>\n3\n</parameter>\n", ""), tg, "strict tool: refused, a required parameter missing")
    refuses(call.replace("get_weather", "get_wether"), tg, "strict tool: refused, an unknown tool")
    refuses(call.replace("<parameter=city>", "<parameter=town>"), tg, "strict tool: refused, an unknown parameter")
    one = C.tool_grammar(tools, one=True)
    refuses(call + "\n" + call, one, "strict tool, one call at a time: a second call refused")
    forced = C.tool_grammar(tools, one=True, forced="get_weather")
    accepts(call.split("<function=get_weather>\n", 1)[1], forced, "strict tool, forced: the parameters after the server's opening")
    js = C.tool_grammar(tools, answer=C.schema_grammar({"type": "object"}) and "object")
    accepts('{"a": 1}', js, "strict tool with response_format: the JSON answer")
    accepts(call, js, "strict tool with response_format: or a call")
    refuses("plain text", js, "strict tool with response_format: free text refused")
    # ---- reasoning first: free until </think>
    think = ids_of("Let me think: maybe [1, 2]? No, an object.") + [THINK_END] + ids_of('\n\n{"ok": true}')
    accepts(think, jo, "reasoning is free, the answer after </think> is constrained", in_think=True)
    print("PASS" if not bad else f"FAIL ({bad})")
    sys.exit(1 if bad else 0)


main()
