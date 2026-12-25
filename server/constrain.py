"""Constrained output: response_format and strict tools to a grammar for the engine (engine/src/constrain.cpp).

- json_object: any JSON object.
- json_schema: the schema's JSON, as the grammar below spells it (see SUPPORTED); a schema the server cannot enforce is
  refused with a 400 that names the keyword and where it is, never quietly ignored.
- regex (an extension): the whole answer matches the regular expression.
- grammar (an extension): the engine's own EBNF, as is.

The grammar language: rules `name ::= expression`, with "literals" (JSON escapes and \\xHH), [classes] and [^classes],
`.`, ( ), |, and the postfixes * + ? {m} {m,} {m,n}; `root` is where the answer starts. Classes are of code points and
take only whole, valid UTF-8 characters, so no string can close, and no answer end, in the middle of one.
"""
import json
import math
import sys

# whitespace between JSON tokens: enough for indentation, never endless (a model drawn to blank space cannot stall on it);
# before and after the value, a short run only
WS = 'ws ::= [ \\t\\n\\r]{0,20}'
LEAD = 'lead ::= [ \\t\\n\\r]{0,4}'
CHAR = 'char ::= [^"\\\\\\x00-\\x1f] | "\\\\" ( ["\\\\/bfnrt] | "u" [0-9a-fA-F]{4} )'
BASE = [
    WS,
    LEAD,
    CHAR,
    'string ::= "\\"" char* "\\""',
    'integer ::= "-"? ( "0" | [1-9] [0-9]{0,18} )',
    'number ::= "-"? ( "0" | [1-9] [0-9]{0,18} ) ( "." [0-9]{1,18} )? ( [eE] [+-]? [0-9]{1,3} )?',
    'boolean ::= "true" | "false"',
    'null ::= "null"',
    'value ::= object | array | string | number | boolean | null',
    'object ::= "{" ws ( string ws ":" ws value ws ( "," ws string ws ":" ws value ws )* )? "}"',
    'array ::= "[" ws ( value ws ( "," ws value ws )* )? "]"',
]

# keywords that only describe; they change nothing in what is allowed
ANNOTATIONS = {"title", "description", "default", "examples", "$schema", "$id", "$comment", "deprecated", "readOnly",
               "writeOnly", "strict", "name", "additionalItems", "contentMediaType", "contentEncoding"}
SUPPORTED = {"type", "enum", "const", "properties", "required", "additionalProperties", "items", "prefixItems", "minItems",
             "maxItems", "minLength", "maxLength", "pattern", "format", "anyOf", "oneOf", "allOf", "$ref", "$defs",
             "definitions", "nullable", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"}
RANGE = ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum")  # enforced for whole numbers, refused for others
INT_MAX = 10 ** 19 - 1  # the largest whole number the grammar writes (BASE's integer)
FORMATS = {
    "date": r"[0-9]{4}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])",
    "time": r"([01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9](\.[0-9]{1,9})?(Z|[+-]([01][0-9]|2[0-3]):[0-5][0-9])?",
    "date-time": r"[0-9]{4}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])T([01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9](\.[0-9]{1,9})?"
                 r"(Z|[+-]([01][0-9]|2[0-3]):[0-5][0-9])",
    "uuid": r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",
    "email": r"[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9-]{1,63}(\.[A-Za-z0-9-]{1,63}){0,8}\.[A-Za-z]{2,24}",
    "ipv4": r"((25[0-5]|2[0-4][0-9]|1[0-9][0-9]|[1-9]?[0-9])\.){3}(25[0-5]|2[0-4][0-9]|1[0-9][0-9]|[1-9]?[0-9])",
}
MAX_LEN = 10000  # the largest minLength, maxLength, minItems, maxItems taken
MAX_REGEX = 20000  # characters of a regular expression
MAX_OBJECT = 8 << 20  # characters of an object's grammar: it grows with the square of the properties that may be left out


class SchemaError(ValueError):
    pass


def lit(s):
    """A grammar literal for the text s (UTF-8 passes as is)."""
    out = []
    for ch in s:
        if ch in '"\\':
            out.append("\\" + ch)
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append("\\x%02x" % ord(ch))
        else:
            out.append(ch)
    return '"' + "".join(out) + '"'


def rep(x, lo, hi):
    """x repeated lo to hi times (hi None: no limit)."""
    if hi is None:
        return f"{x}{{{lo},}}" if lo else f"{x}*"
    if lo == hi:
        return f"{x}{{{lo}}}"
    return f"{x}{{{lo},{hi}}}"


# ---------------------------------------------------------------------------------------------------------- regex

class Regex:
    """A regular expression (the common subset) to a grammar expression. inside=True: for the inside of a JSON string, so
    characters that JSON escapes are written escaped, and `.` and negated classes leave them out."""
    SHORT = {"d": [("0", "9")], "w": [("a", "z"), ("A", "Z"), ("0", "9"), ("_", "_")],
             "s": [(" ", " "), ("\t", "\t"), ("\n", "\n"), ("\r", "\r"), ("\f", "\f"), ("\v", "\v")]}

    def __init__(self, src, inside=False, where="regex"):
        self.s, self.i, self.inside, self.where = src, 0, inside, where
        if len(src) > MAX_REGEX:
            raise SchemaError(f"{where}: a regular expression of {len(src)} characters is too long (at most {MAX_REGEX})")

    def fail(self, msg):
        raise SchemaError(f"{self.where}: {msg} (at character {self.i + 1} of {self.s[:300]!r})")

    def compile(self):
        if self.s.startswith("^"):
            self.i = 1
        e = self.alt()
        if self.i < len(self.s) and self.s[self.i] == "$" and self.i == len(self.s) - 1:
            self.i += 1
        if self.i != len(self.s):
            self.fail("unexpected " + repr(self.s[self.i]))
        return e

    def peek(self):
        return self.s[self.i] if self.i < len(self.s) else None

    def alt(self):
        parts = [self.seq()]
        while self.peek() == "|":
            self.i += 1
            parts.append(self.seq())
        return parts[0] if len(parts) == 1 else "( " + " | ".join(p or '""' for p in parts) + " )"

    def seq(self):
        out = []
        while self.peek() not in (None, "|", ")") and not (self.peek() == "$" and self.i == len(self.s) - 1):
            out.append(self.quant())
        return " ".join(out)

    def quant(self):
        a = self.atom()
        while True:
            c = self.peek()
            if c in ("*", "+", "?"):
                self.i += 1
                a = f"( {a} ){c}"
            elif c == "{" and self._counted():
                lo, hi = self._counted(take=True)
                a = f"( {a} ){self._braces(lo, hi)}"
            else:
                return a
            if self.peek() in ("?", "+"):  # lazy and possessive: the same set of texts
                self.i += 1

    @staticmethod
    def _braces(lo, hi):
        if hi is None:
            return f"{{{lo},}}"
        return f"{{{lo}}}" if lo == hi else f"{{{lo},{hi}}}"

    def _counted(self, take=False):
        j = self.i + 1
        k = j
        while k < len(self.s) and self.s[k] in "0123456789":
            k += 1
        if k == j:
            return None

        def num(t):
            return int(t) if len(t) < 10 else 10 ** 9
        lo, hi = num(self.s[j:k]), None
        if k < len(self.s) and self.s[k] == ",":
            m = k + 1
            while m < len(self.s) and self.s[m] in "0123456789":
                m += 1
            hi = num(self.s[k + 1:m]) if m > k + 1 else None
            k = m
        else:
            hi = lo
        if k >= len(self.s) or self.s[k] != "}":
            return None
        if take:
            if hi is not None and hi < lo:
                self.fail("{m,n} with n < m")
            if lo > MAX_LEN or (hi or 0) > MAX_LEN:
                self.fail(f"a repetition count above {MAX_LEN}")
            self.i = k + 1
        return lo, hi

    def char_out(self, ch):
        """One character as a grammar expression."""
        if self.inside:
            esc = {'"': '\\"', "\\": "\\\\", "\n": "\\n", "\r": "\\r", "\t": "\\t", "\b": "\\b", "\f": "\\f"}
            if ch in esc:
                return lit(esc[ch])
            if ord(ch) < 0x20:
                return lit("\\u%04x" % ord(ch))
        return lit(ch)

    def escape(self):
        """After a backslash: (kind, value): ('set', ranges) or ('char', c)."""
        if self.i >= len(self.s):
            self.fail("the expression ends with a backslash")
        c = self.s[self.i]
        self.i += 1
        if c in "dws":
            return "set", self.SHORT[c], False
        if c in "DWS":
            return "set", self.SHORT[c.lower()], True
        simple = {"n": "\n", "r": "\r", "t": "\t", "f": "\f", "v": "\v", "0": "\0"}
        if c in simple:
            return "char", simple[c], False
        if c == "x" or c == "u":
            n = 2 if c == "x" else 4
            h = self.s[self.i:self.i + n]
            if len(h) != n or any(x not in "0123456789abcdefABCDEF" for x in h):
                self.fail("a bad \\" + c + " escape")
            self.i += n
            return "char", chr(int(h, 16)), False
        if c.isdigit() or c in "bBkpP":
            self.fail("back-references, word boundaries and \\p classes are not supported")
        return "char", c, False

    def cls_expr(self, ranges, neg):
        """A class (list of (lo, hi) characters) as a grammar expression."""
        if not self.inside:
            body = "".join(self._cr(a, b) for a, b in ranges)
            return f"[{'^' if neg else ''}{body}]"
        # inside a JSON string: characters JSON escapes go as their escapes, and a negated class leaves them out
        special = {'"', "\\"} | {chr(i) for i in range(0x20)}
        if neg:
            body = "".join(self._cr(a, b) for a, b in ranges)
            return f'[^{body}"\\\\\\x00-\\x1f]'
        plain, esc = [], []
        for a, b in ranges:
            for lo, hi in self._minus(a, b, special):
                plain.append((lo, hi))
            for ch in special:
                if a <= ch <= b:
                    esc.append(self.char_out(ch))
        alts = ([f"[{''.join(self._cr(a, b) for a, b in plain)}]"] if plain else []) + esc
        if not alts:
            self.fail("a class that matches nothing")
        return alts[0] if len(alts) == 1 else "( " + " | ".join(alts) + " )"

    @staticmethod
    def _minus(a, b, special):
        out, lo = [], ord(a)
        for x in sorted(map(ord, special)):
            if lo <= x <= ord(b):
                if lo < x:
                    out.append((chr(lo), chr(x - 1)))
                lo = x + 1
        return out + ([(chr(lo), b)] if lo <= ord(b) else [])

    @staticmethod
    def _cc(c):
        if c in "]\\^-" or ord(c) < 0x20 or ord(c) == 0x7F:
            return "\\x%02x" % ord(c) if ord(c) < 0x100 else "\\u%04x" % ord(c)
        return c

    def _cr(self, a, b):
        return self._cc(a) if a == b else self._cc(a) + "-" + self._cc(b)

    def atom(self):
        c = self.peek()
        if c is None:
            self.fail("an expression was expected")
        self.i += 1
        if c == "(":
            if self.s.startswith("?:", self.i):
                self.i += 2
            elif self.peek() == "?":
                self.fail("lookarounds and named groups are not supported")
            e = self.alt()
            if self.peek() != ")":
                self.fail("')' was expected")
            self.i += 1
            return f"( {e} )" if e else '""'
        if c == "[":
            return self.cls()
        if c == ".":
            return '[^"\\\\\\x00-\\x1f]' if self.inside else "[^\\n]"
        if c == "\\":
            kind, v, neg = self.escape()
            return self.cls_expr(v, neg) if kind == "set" else self.char_out(v)
        if c in "*+?{":
            if c == "{" and not self._counted_from(self.i - 1):
                return self.char_out(c)
            self.fail(f"nothing to repeat before {c!r}")
        if c == "^" or c == "$":
            self.fail("anchors are supported only at the start and the end")
        return self.char_out(c)

    def _counted_from(self, j):
        save = self.i
        self.i = j
        r = self._counted()
        self.i = save
        return r

    def cls(self):
        neg = self.peek() == "^"
        if neg:
            self.i += 1
        ranges, first = [], True
        while True:
            c = self.peek()
            if c is None:
                self.fail("a class is not closed")
            if c == "]" and not first:
                self.i += 1
                break
            first = False
            self.i += 1
            if c == "\\":
                kind, v, sneg = self.escape()
                if kind == "set":
                    if sneg:
                        self.fail("\\D, \\W and \\S inside a class are not supported")
                    ranges += v
                    continue
                c = v
            if self.peek() == "-" and self.i + 1 < len(self.s) and self.s[self.i + 1] != "]":
                self.i += 1
                d = self.s[self.i]
                self.i += 1
                if d == "\\":
                    kind, d, _ = self.escape()
                    if kind == "set":
                        self.fail("a range cannot end in a class shorthand")
                if d < c:
                    self.fail("a class range goes backwards")
                ranges.append((c, d))
            else:
                ranges.append((c, c))
        return self.cls_expr(ranges, neg)


def regex_grammar(src):
    """The whole answer matches the regular expression src."""
    if not isinstance(src, str) or not src:
        raise SchemaError("regex: a non-empty string is needed")
    return "root ::= " + Regex(src).compile() + "\n"


# --------------------------------------------------------------------------------------------------------- schema

def _digits(a, b):
    """The numbers from a to b, digit strings of the same length, as a grammar expression."""
    n = len(a)
    if a == b:
        return f'"{a}"'
    if a == "0" * n and b == "9" * n:
        return "[0-9]" + (f"{{{n},{n}}}" if n > 1 else "")
    if n == 1:
        return f"[{a}-{b}]"
    if a[0] == b[0]:
        return f'"{a[0]}" {_digits(a[1:], b[1:])}'
    lo, hi, alts, rest = int(a[0]), int(b[0]), [], n - 1
    if a[1:] != "0" * rest:
        alts.append(f'"{lo}" {_digits(a[1:], "9" * rest)}')
        lo += 1
    last = None
    if b[1:] != "9" * rest:
        last = f'"{hi}" {_digits("0" * rest, b[1:])}'
        hi -= 1
    if lo <= hi:
        alts.append(f"[{lo}-{hi}] " + _digits("0" * rest, "9" * rest))
    if last:
        alts.append(last)
    return alts[0] if len(alts) == 1 else "( " + " | ".join(alts) + " )"


def int_range(lo, hi):
    """The whole numbers from lo to hi (lo <= hi), written without leading zeros, as a grammar expression."""
    alts = []
    if lo < 0:
        alts += [f'"-" {x}' for x in _lengths(max(1, -hi), -lo)]
    if hi >= 0:
        alts += _lengths(max(0, lo), hi)
    return "( " + " | ".join(alts) + " )"


def _lengths(a, b):
    """int_range for 0 <= a <= b: one expression for each number of digits."""
    out = []
    for n in range(len(str(a)), len(str(b)) + 1):
        out.append(_digits(str(max(a, 10 ** (n - 1) if n > 1 else 0)), str(min(b, 10 ** n - 1))))
    return out


class Schema:
    def __init__(self, root, prefix="s"):
        self.root = root
        self.prefix = prefix  # of its rule names, so that two schemas' rules can share one grammar
        self.rules = {}      # name -> expression
        self.by_id = {}      # id(schema node) -> rule name (shared and recursive subschemas)
        self.refs = {}       # "#/..." -> rule name
        self.n = 0

    def fail(self, path, msg):
        raise SchemaError(f"response_format schema at {path or '/'}: {msg}")

    def name(self, hint):
        self.n += 1
        base = "".join(c if c.isalnum() else "-" for c in hint)[:24].strip("-") or "s"
        return f"{self.prefix}{self.n}-{base}"

    def resolve(self, ref, path):
        if ref == "#":
            return self.root, "#"
        if not ref.startswith("#/"):
            self.fail(path, f"$ref '{ref}': only references inside the schema (#/...) are supported")
        node = self.root
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if isinstance(node, dict) and part in node:
                node = node[part]
            elif isinstance(node, list) and part.isdigit() and int(part) < len(node):
                node = node[int(part)]
            else:
                self.fail(path, f"$ref '{ref}' does not point anywhere in the schema")
        return node, ref

    def rule_for_ref(self, ref, path):
        if ref in self.refs:
            return self.refs[ref]
        node, _ = self.resolve(ref, path)
        r = self.name(ref.split("/")[-1] or "root")
        self.refs[ref] = r
        self.rules[r] = None  # placeholder: recursion refers to it before it is made
        self.rules[r] = self.expr(node, ref)
        return r

    def length(self, s, key, path):
        v = s.get(key)
        if v is None:
            return None
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            self.fail(path, f"{key} must be a whole number of 0 or more")
        if v > MAX_LEN:
            self.fail(path, f"{key} above {MAX_LEN} is not supported")
        return v

    def integer(self, s, path):
        """A whole number with limits. Limits further out than the grammar's own largest number change nothing."""
        lo, hi = -INT_MAX, INT_MAX
        for k in RANGE:
            v = s.get(k)
            if v is None:
                continue
            if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v:
                self.fail(path, f"{k} must be a number")
            if v in (float("inf"), float("-inf")):
                v = INT_MAX + 1 if v > 0 else -INT_MAX - 1
            if k == "minimum":
                lo = max(lo, math.ceil(v))
            elif k == "maximum":
                hi = min(hi, math.floor(v))
            elif k == "exclusiveMinimum":
                lo = max(lo, math.floor(v) + 1)
            else:
                hi = min(hi, math.ceil(v) - 1)
        if lo > hi:
            self.fail(path, "no whole number is within " + " and ".join(f"{k} {s[k]}" for k in RANGE if s.get(k) is not None))
        return "integer" if (lo, hi) == (-INT_MAX, INT_MAX) else int_range(lo, hi)

    def expr(self, s, path):
        """The grammar expression for schema s."""
        if s is True or s == {}:
            return "value"
        if s is False:
            self.fail(path, "the schema false allows nothing")
        if not isinstance(s, dict):
            self.fail(path, "a schema must be an object (or true)")
        unknown = [k for k in s if k not in SUPPORTED and k not in ANNOTATIONS]
        if unknown:
            self.fail(path, "not supported: " + ", ".join(sorted(unknown)) + " (the server enforces every keyword it accepts; "
                      "remove these or check them yourself)")
        ranged = [k for k in RANGE if s.get(k) is not None]
        if ranged and (("enum" in s or "const" in s) or "integer" not in (s["type"] if isinstance(s.get("type"), list) else [s.get("type")])
                       or "number" in (s["type"] if isinstance(s.get("type"), list) else [])):
            self.fail(path, "not supported: " + ", ".join(ranged) + " (the server enforces them for type integer only; remove "
                      "these or check them yourself)")
        if "$ref" in s:
            if len([k for k in s if k not in ANNOTATIONS and k not in ("$ref", "$defs", "definitions")]):
                self.fail(path, "$ref next to other keywords is not supported")
            return self.rule_for_ref(s["$ref"], path)
        if "const" in s:
            return lit(json.dumps(s["const"], ensure_ascii=False, separators=(",", ":")))
        if "enum" in s:
            e = s["enum"]
            if not isinstance(e, list) or not e:
                self.fail(path, "enum must be a non-empty list")
            alts = [lit(json.dumps(v, ensure_ascii=False, separators=(",", ":"))) for v in e]
            return "( " + " | ".join(alts) + " )"
        for key in ("anyOf", "oneOf"):
            if key in s:
                v = s[key]
                if not isinstance(v, list) or not v:
                    self.fail(path, f"{key} must be a non-empty list of schemas")
                rest = {k: x for k, x in s.items() if k != key and k not in ANNOTATIONS and k not in ("$defs", "definitions")}
                if rest:
                    self.fail(path, f"{key} next to other keywords ({', '.join(sorted(rest))}) is not supported")
                return "( " + " | ".join(self.expr(x, f"{path}/{key}/{i}") for i, x in enumerate(v)) + " )"
        if "allOf" in s:
            v = s["allOf"]
            if not isinstance(v, list) or len(v) != 1:
                self.fail(path, "allOf is supported with one schema only")
            rest = {k: x for k, x in s.items() if k != "allOf" and k not in ANNOTATIONS and k not in ("$defs", "definitions")}
            if rest:
                self.fail(path, "allOf next to other keywords is not supported")
            return self.expr(v[0], path + "/allOf/0")
        t = s.get("type")
        if t is None:
            # the type follows from the keywords, as JSON Schema reads them; nothing at all: any value
            if "properties" in s or "additionalProperties" in s or "required" in s:
                t = "object"
            elif "items" in s or "prefixItems" in s:
                t = "array"
            elif any(k in s for k in ("minLength", "maxLength", "pattern", "format")):
                t = "string"
            else:
                return "value"
        types = t if isinstance(t, list) else [t]
        if not types or any(x not in ("object", "array", "string", "number", "integer", "boolean", "null") for x in types):
            self.fail(path, f"type {t!r} is not a JSON Schema type")
        if s.get("nullable") is True and "null" not in types:
            types = types + ["null"]
        alts = [self.typed(x, s, path) for x in types]
        return alts[0] if len(alts) == 1 else "( " + " | ".join(alts) + " )"

    def typed(self, t, s, path):
        if t == "integer" and any(s.get(k) is not None for k in RANGE):
            return self.integer(s, path)
        if t in ("boolean", "null", "integer", "number"):
            return t
        if t == "string":
            lo, hi = self.length(s, "minLength", path), self.length(s, "maxLength", path)
            if "pattern" in s or "format" in s:
                if lo is not None or hi is not None:
                    self.fail(path, "minLength or maxLength together with pattern or format is not supported")
                if "pattern" in s:
                    if not isinstance(s["pattern"], str):
                        self.fail(path, "pattern must be a string")
                    src = s["pattern"]
                    # a JSON Schema pattern may match anywhere; one without anchors gets the text around it
                    body = Regex(src.strip("^$") if src.startswith("^") or src.endswith("$") else src, inside=True,
                                 where=f"schema at {path or '/'}: pattern").compile()
                    if not (src.startswith("^") and src.endswith("$")):
                        pre = "char* " if not src.startswith("^") else ""
                        post = " char*" if not src.endswith("$") else ""
                        body = f"{pre}( {body} ){post}"
                    return f'"\\"" {body} "\\""'
                fmt = s["format"]
                if fmt not in FORMATS:
                    return "string"  # other formats are annotations (JSON Schema's default)
                return '"\\"" ' + Regex(FORMATS[fmt], inside=True, where=f"format {fmt}").compile() + ' "\\""'
            if lo is not None and hi is not None and hi < lo:
                self.fail(path, "maxLength below minLength")
            if lo is None and hi is None:
                return "string"
            return '"\\"" ' + rep("char", lo or 0, hi) + ' "\\""'
        if t == "array":
            return self.array(s, path)
        return self.object(s, path)

    def array(self, s, path):
        lo, hi = self.length(s, "minItems", path), self.length(s, "maxItems", path)
        lo = lo or 0
        if hi is not None and hi < lo:
            self.fail(path, "maxItems below minItems")
        pre = s.get("prefixItems")
        items = s.get("items", True)
        if isinstance(items, list):  # the old tuple form
            pre, items = items, s.get("additionalItems", True)
        if pre:
            if not isinstance(pre, list):
                self.fail(path, "prefixItems must be a list of schemas")
            first = [self.expr(x, f"{path}/prefixItems/{i}") for i, x in enumerate(pre)]
            n = len(first)
            if hi is not None and hi < n:
                self.fail(path, "maxItems below the number of prefixItems is not supported")
            if lo > n and items is False:
                self.fail(path, "minItems above the number of prefixItems, with no more items allowed")
            # a tuple: every prefix item in order, then more of `items` (if allowed) within the counts
            body = '"[" ws ' + ' "," ws '.join(f"{e} ws" for e in first)
            if items is not False and (hi is None or hi > n):
                more = self.expr(items, path + "/items")
                body += " " + rep(f'( "," ws {more} ws )', max(0, lo - n), None if hi is None else hi - n)
            return body + ' "]"'
        if items is False:
            if lo:
                self.fail(path, "items: false with minItems above 0 allows nothing")
            return '"[" ws "]"'
        it = self.expr(items, path + "/items")
        if hi == 0:
            return '"[" ws "]"'
        more = rep(f'( "," ws {it} ws )', max(0, lo - 1), None if hi is None else hi - 1)
        body = f"{it} ws {more}" if more else f"{it} ws"
        return f'"[" ws ( {body} ){"?" if lo == 0 else ""} "]"'

    def object(self, s, path):
        props = s.get("properties") or {}
        if not isinstance(props, dict):
            self.fail(path, "properties must be an object")
        req = s.get("required") or []
        if not isinstance(req, list) or any(not isinstance(x, str) for x in req):
            self.fail(path, "required must be a list of names")
        missing = [x for x in req if x not in props]
        add = s.get("additionalProperties", None)
        if missing and add is False:
            self.fail(path, "required names a property that is not in properties: " + ", ".join(missing))
        if not props:
            if add is None or add is True or add == {}:
                return "object"
            # a map: any keys, the values of one schema
            v = self.expr(add, path + "/additionalProperties")
            pair = f'string ws ":" ws {v} ws'
            return f'"{{" ws ( {pair} ( "," ws {pair} )* )? "}}"'
        # properties in the schema's order; the required ones always there, the others may be left out. Other keys
        # (additionalProperties) are not written: what the schema names is what the answer has.
        names = list(props)
        exprs = [f'{lit(json.dumps(k, ensure_ascii=False))} ws ":" ws {self.expr(props[k], path + "/properties/" + k)} ws'
                 for k in names]
        must = set(req)
        needed = [k in must for k in names]
        # tail: the properties after i, when one has been written already (each comes with its comma)
        # first: from i on, none written yet; the first one written takes no comma. None: it may also be empty (nothing from i on
        # is required)
        tail, first = "", None
        for i in range(len(names) - 1, -1, -1):
            this = f"{exprs[i]} {tail}".strip()
            one = f'"," ws {exprs[i]}'
            tail = f"{one} {tail}".strip() if needed[i] else f"( {one} )? {tail}".strip()
            if needed[i]:
                first = this
            else:
                first = f"( {this} )?" if first is None else f"( {this} | {first} )"
            if len(first) > MAX_OBJECT:
                self.fail(path, f"too many properties that may be left out ({needed.count(False)}); make them required")
        r = self.name(path.split("/")[-1] or "object")
        self.rules[r] = f'"{{" ws {first} "}}"'
        return r


def schema_grammar(schema):
    """A JSON schema to the grammar of the JSON it allows (plus surrounding whitespace)."""
    sc = Schema(schema)
    top = sc.expr(schema, "")
    lines = ["root ::= lead " + top + " lead"] + [f"{k} ::= {v}" for k, v in sc.rules.items()] + BASE
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------------- strict tool arguments

P_END = "\n</parameter>"


def avoid(word, name):
    """Rules for text that never holds `word` (whose first character occurs nowhere else in it), named name: a loop over
    the other characters, and after each run of the first character anything that does not go on to the whole word. The
    text may end inside the word. Rule name-k: the first character and word[1:k] have just been read."""
    first, rest = word[0], word[1:]
    cc = Regex._cc
    out = [f"{name} ::= ( [^{cc(first)}] | {lit(first)}+ {name}-1 )* ( {lit(first)}+ {name}-end )?"]
    for k in range(1, len(word)):
        c = word[k]
        nxt = f" | {lit(c)} {name}-{k + 1}" if k + 1 < len(word) else ""
        out.append(f"{name}-{k} ::= [^{cc(c)}{cc(first)}]{nxt} | {lit(first)}+ {name}-1")
    out.append(f"{name}-end ::= " + " | ".join(['""'] + [lit(rest[:k]) for k in range(1, len(rest))]))
    return out


def _kinds(s, root):
    import tool_calls  # the parser's reading of a parameter's types
    return tool_calls.kinds(s, root)


TEXT_LEN = 1000  # the largest minLength or maxLength held for a parameter that is written as plain text
NOTED = set()  # the notes already in the log


def _note(tool, param, keys):
    """One line in the log for what a strict tool asks for and the server does not hold the model to."""
    line = f"neo: strict tool {tool}, parameter {param}: not enforced: {', '.join(sorted(keys))}"
    line = "".join(c if c.isprintable() else "?" for c in line)[:500]
    if keys and line not in NOTED and len(NOTED) < 1000:
        NOTED.add(line)
        print(line, file=sys.stderr, flush=True)


def _text_param(s, path):
    """(the grammar of a parameter that is text, the keywords it does not hold). The value stands in the call as it is, not as JSON,
    and ends at P_END. With a limit on its length it must not hold P_END's beginning, or the count could go on past the end: it
    is one line of any characters, or lines without "<"."""
    left = {k for k in s if k not in ANNOTATIONS and k not in ("type", "enum", "pattern", "format", "minLength", "maxLength", "$defs", "definitions")}
    size = {k for k in ("minLength", "maxLength") if k in s}
    if "enum" in s:
        return "( " + " | ".join(lit(str(x)) for x in s["enum"]) + " )", left
    src = s.get("pattern") or FORMATS.get(s.get("format"))
    if src:
        return Regex(src.strip("^$"), where=path).compile(), left | size
    n = {k: s[k] for k in size if isinstance(s[k], int) and not isinstance(s[k], bool) and 0 <= s[k] <= TEXT_LEN}
    left |= size - set(n)
    lo, hi = n.get("minLength", 0), n.get("maxLength")
    if hi is not None and hi < lo:  # nothing can satisfy both
        hi, left = None, left | {"maxLength"}
    if hi is not None or lo:
        one = " | ".join(rep(c, lo, hi if hi is not None else lo) for c in ("[^\\n]", "[^<]"))
        return f"( {one} )" + ("" if hi is not None else " param-text"), left
    return "param-text", left


def tool_grammar(tools, one=False, answer=None, forced=None):
    """The answer as tool calls in the model's format, the arguments of strict tools held to their schemas.

    tools: the request's tools (OpenAI form). one: a single call. answer: the grammar expression of an answer that is not a
    call (None: free text, which may also lead into calls), or False: calls only. forced: the name of the tool whose call the
    server has opened ("\\n<function=NAME>\\n" written): the answer starts with that call's parameters.
    Control tokens: @0 is <tool_call>, @1 </tool_call>."""
    sc = Schema({}, prefix="t")
    fns, by, extra = [], {}, []
    for t in tools:
        f = t["function"]
        name, params = f["name"], f.get("parameters") or {}
        sc.root = params
        sc.refs = {}
        r = sc.name("tool-" + name)
        if f.get("strict"):
            own = f.get("grammar") or {}  # parameters with a grammar of their own (lark.py): (expression, rules)
            extra += [x for _, rules in own.values() for x in rules]
            props = params.get("properties") or {}
            if not isinstance(props, dict):
                raise SchemaError(f"tools: {name}: parameters.properties must be an object")
            req = set(params.get("required") or [])
            parts = []
            for k, v in props.items():
                if not isinstance(k, str) or any(ch in k for ch in "<>\n"):
                    raise SchemaError(f"tools: {name}: a parameter name cannot hold <, > or a newline")
                ks = _kinds(v, params)
                path = f"tools/{name}/parameters/properties/{k}"
                w = v
                for _ in range(8):  # an enum of its own is often a reference (pydantic)
                    w = sc.resolve(w["$ref"], path)[0] if isinstance(w, dict) and isinstance(w.get("$ref"), str) else w
                if k in own:
                    val = own[k][0]
                elif ks == {"string"} and isinstance(w, dict) and not any(x in w for x in ("anyOf", "oneOf", "allOf")):
                    val, left = _text_param(w, path)
                    _note(name, k, left)
                elif not ks or "string" in ks:
                    val = "param-text"  # text as it is (the parser keeps it a string)
                    _note(name, k, {x for x in (w if isinstance(w, dict) else {}) if x not in ANNOTATIONS and x not in (
                        "type", "nullable", "anyOf", "oneOf", "$defs", "definitions", "properties", "items")})
                else:
                    val = sc.expr(v, "/" + path)  # JSON of the schema
                one_p = f'{lit("<parameter=" + k + ">")} "\\n" {val} {lit(P_END)} "\\n"'
                parts.append(one_p if k in req else f"( {one_p} )?")
            sc.rules[r] = (" ".join(parts) or '""') + ' "</function>\\n" @1'
        else:
            sc.rules[r] = "call-text @1"  # its arguments as the model writes them, checked by the parser as always
        by[name] = r
        fns.append(f'{lit(name + ">")} "\\n" {r}' if f.get("strict") else f'{lit(name + ">")} {r}')
    sc.rules["call"] = '"\\n<function=" ( ' + " | ".join(fns) + " )"
    sc.rules["calls"] = "@0 call" + ("" if one else " ( [ \\n]{0,4} @0 call )*")
    if forced is not None:
        root = f"{by[forced]}" + ("" if one else " ( [ \\n]{0,4} @0 call )*") + " lead"
    elif answer is False:
        root = "lead calls lead"
    elif answer is None:
        root = "free-text ( calls lead )?"
    else:
        root = f"( lead {answer} lead ) | ( lead calls lead )"
    lines = [f"root ::= {root}"] + [f"{k} ::= {v}" for k, v in sc.rules.items()] + extra + BASE + [
    ] + avoid(P_END, "param-text") + [
        'call-text ::= [^\\x00]*',  # any text (control tokens are never text)
        'free-text ::= [^\\x00]*']
    return "\n".join(lines) + "\n"


def dedupe(text):
    """Two grammars in one: the rules they share (the JSON basics) once."""
    seen, out = {}, []
    for line in text.splitlines():
        name = line.split("::=", 1)[0].strip()
        if name in seen:
            if seen[name] != line:
                raise SchemaError(f"two rules named {name}")
            continue
        seen[name] = line
        out.append(line)
    return "\n".join(out) + "\n"


def strict_tools(tools):
    """Whether calls are constrained: a strict tool, or only some of the tools allowed (responses_api.py)."""
    return bool(tools) and any((t.get("function") or {}).get(k) is True for t in tools for k in ("strict", "only"))


def instruction(p):
    """What the model is told about the constraint (a line for the system prompt), or None. The constraint alone keeps the
    text to the schema, but a model that does not know the schema writes what it would have written and is pushed back token
    by token; told, it writes the right keys and values from the start."""
    rf = p.get("response_format")
    if not isinstance(rf, dict) or rf.get("instruct") is False:
        return None
    if rf.get("type") == "json_object":
        return "Answer with a JSON object only."
    if rf.get("type") == "json_schema" and isinstance(rf.get("json_schema"), dict) and "schema" in rf["json_schema"]:
        return "Answer with JSON only, following this JSON schema:\n" + json.dumps(rf["json_schema"]["schema"], ensure_ascii=False)
    return None


def with_instruction(messages, line):
    """The messages with line at the end of the system message (one is added at the start if there is none)."""
    if not line or not isinstance(messages, list):
        return messages
    out = list(messages)
    if out and isinstance(out[0], dict) and out[0].get("role") in ("system", "developer"):
        m = dict(out[0])
        c = m.get("content")
        if isinstance(c, list):
            m["content"] = c + [{"type": "text", "text": "\n\n" + line}]
        else:
            m["content"] = ((c or "") + "\n\n" + line).lstrip("\n")
        out[0] = m
    else:
        out.insert(0, {"role": "system", "content": line})
    return out


def from_request(p):
    """(kind, grammar text) for the request's response_format, or None: no constraint. Raises SchemaError (a 400)."""
    rf = p.get("response_format")
    if rf is None:
        return None
    if not isinstance(rf, dict) or not isinstance(rf.get("type"), str):
        raise SchemaError("response_format: an object with a type (text, json_object, json_schema, regex or grammar)")
    t = rf["type"]
    if t == "text":
        return None
    if t == "json_object":
        return t, "root ::= lead object lead\n" + "\n".join(BASE) + "\n"
    if t == "json_schema":
        js = rf.get("json_schema")
        if not isinstance(js, dict) or "schema" not in js:
            raise SchemaError("response_format: json_schema needs an object with a schema")
        return t, schema_grammar(js["schema"])
    if t == "regex":
        return t, regex_grammar(rf.get("regex") if "regex" in rf else rf.get("pattern"))
    if t == "grammar":
        g = rf.get("grammar")
        if not isinstance(g, str) or not g.strip():
            raise SchemaError("response_format: grammar needs the grammar text")
        return t, g
    raise SchemaError(f"response_format: type '{t}' is not one of text, json_object, json_schema, regex, grammar")
