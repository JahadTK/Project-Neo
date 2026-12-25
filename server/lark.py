"""Grammars of custom tools (OpenAI's "custom" tools with a format of syntax lark or regex) to the engine's grammar language
(constrain.py), so that a call's input is held to them while it is written.

Lark, the parts such grammars use: rules and terminals with alternatives, groups ( ), options [ ], the postfixes ? * + ~n
~n..m, "literals" (also "..."i), "a".."z" ranges, /regular expressions/ (flags i, s), aliases (-> name), the prefixes ? ! _
and priorities (which say nothing about what is allowed), %import common.NAME [-> NAME] and %ignore. Direct left recursion
is rewritten as repetition. What cannot be translated is refused with its line, never left out.

Lark cuts the text into terminals first; here the whole text is followed character by character. The two allow the same
texts except where Lark would prefer one terminal over another that also fits (a keyword that is also a name): here both are
allowed.
"""
import re

import constrain

SchemaError = constrain.SchemaError

# terminals of Lark's "common" grammar, as Lark source
COMMON = {
    "DIGIT": "/[0-9]/", "HEXDIGIT": "/[0-9a-fA-F]/", "INT": "/[0-9]+/", "SIGNED_INT": "/[+-]?[0-9]+/",
    "DECIMAL": r"/([0-9]+\.[0-9]*|\.[0-9]+)/",
    "FLOAT": r"/([0-9]+[eE][+-]?[0-9]+|([0-9]+\.[0-9]*|\.[0-9]+)([eE][+-]?[0-9]+)?)/",
    "SIGNED_FLOAT": r"/[+-]?([0-9]+[eE][+-]?[0-9]+|([0-9]+\.[0-9]*|\.[0-9]+)([eE][+-]?[0-9]+)?)/",
    "NUMBER": r"/([0-9]+(\.[0-9]*)?|\.[0-9]+)([eE][+-]?[0-9]+)?/",
    "SIGNED_NUMBER": r"/[+-]?([0-9]+(\.[0-9]*)?|\.[0-9]+)([eE][+-]?[0-9]+)?/",
    "ESCAPED_STRING": r'/"([^"\\\n]|\\[^\n])*"/',
    "LCASE_LETTER": "/[a-z]/", "UCASE_LETTER": "/[A-Z]/", "LETTER": "/[a-zA-Z]/", "WORD": "/[a-zA-Z]+/",
    "CNAME": "/[a-zA-Z_][a-zA-Z0-9_]*/", "WS_INLINE": r"/[ \t]+/", "WS": r"/[ \t\f\r\n]+/", "CR": r"/\r/", "LF": r"/\n/",
    "NEWLINE": r"/(\r?\n)+/", "SH_COMMENT": r"/#[^\n]*/", "CPP_COMMENT": r"/\/\/[^\n]*/", "SQL_COMMENT": r"/--[^\n]*/",
}
TOKEN = re.compile(r"""
    (?P<space>[ \t\r\f]+) | (?P<comment>//[^\n]*|\#[^\n]*) | (?P<nl>\n) |
    (?P<string>"(?:\\.|[^"\\\n])*"i?) | (?P<regex>/(?!/)(?:\\.|\[(?:\\.|[^\]\\\n])*\]|[^/\\\n\[])+/[imslux]*) |
    (?P<arrow>->) | (?P<dots>\.\.) | (?P<name>[!?]{0,2}_?[A-Za-z][A-Za-z0-9_]*) | (?P<num>[0-9]+) | (?P<op>[%:|()\[\]?*+~.,{}-])
    """, re.X)
MAX_TEXT = 200_000  # characters of a definition
GOES_ON = re.compile(r"\s*(?://[^\n]*\n\s*)*(\||)")
ANY = re.compile(r"\[\\([sdw])\\([SDW])\]|\[\\([SDW])\\([sdw])\]")


class Rx(constrain.Regex):
    """constrain.Regex with the flags i and s, and [\\s\\S] (any character)."""

    def __init__(self, src, where, flags=""):
        def any_char(m):
            a, b = (m.group(1) or m.group(3)), (m.group(2) or m.group(4))
            return r"(?:.|\n)" if a.lower() == b.lower() else m.group(0)
        super().__init__(ANY.sub(any_char, src), where=where)
        self.icase, self.dotall = "i" in flags, "s" in flags

    def char_out(self, ch):
        if self.icase and ch.lower() != ch.upper() and len(ch.lower()) == len(ch.upper()) == 1:
            return f"[{ch.lower()}{ch.upper()}]"
        return super().char_out(ch)

    def cls_expr(self, ranges, neg):
        if self.icase:
            both = list(ranges)
            for a, b in ranges:
                lo, hi = max(a, "a"), min(b, "z")
                if lo <= hi:
                    both.append((lo.upper(), hi.upper()))
                lo, hi = max(a, "A"), min(b, "Z")
                if lo <= hi:
                    both.append((lo.lower(), hi.lower()))
            ranges = both
        return super().cls_expr(ranges, neg)

    def atom(self):
        if self.dotall and self.peek() == ".":
            self.i += 1
            return "[^\\x00]"
        return super().atom()


def unescape(s):
    """The text of a Lark string literal's inside."""
    def one(m):
        c = m.group(1)
        if c[0] in "xu":
            return chr(int(c[1:], 16))
        return {"n": "\n", "t": "\t", "r": "\r", "f": "\f", "v": "\v", "0": "\0"}.get(c, c)
    return re.sub(r"\\(x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4}|.)", one, s)


class Lark:
    def __init__(self, src, where, prefix):
        self.where, self.prefix = where, prefix
        self.toks = self.scan(src)
        self.i = 0
        self.defs = {}      # name -> list of alternatives (each a list of items)
        self.ids = {}       # name -> rule name in the engine's grammar
        self.ignored = []
        self.out = []

    def fail(self, msg, line=None):
        raise SchemaError(f"{self.where}: line {line or self.line()}: {msg}")

    def line(self):
        return self.toks[min(self.i, len(self.toks) - 1)][2]

    def scan(self, src):
        out, pos, line, depth = [], 0, 1, 0
        end, more = 0, False  # up to where there are only empty lines and comments, and whether a | follows
        while pos < len(src):
            m = TOKEN.match(src, pos)
            if not m:
                raise SchemaError(f"{self.where}: line {line}: cannot read {src[pos:pos + 20]!r}")
            k = m.lastgroup
            if k == "nl":
                # an alternative may go on in the next line, and a group over several
                if m.end() > end:  # else inside the lines looked at before
                    g = GOES_ON.match(src, m.end())
                    end, more = g.start(1), bool(g.group(1))
                if depth == 0 and not more:
                    out.append(("nl", "\n", line))
                line += 1
            elif k not in ("space", "comment"):
                depth += (m.group() in "([") - (m.group() in ")]") if k == "op" else 0
                out.append((k, m.group(), line))
            pos = m.end()
        return out + [("nl", "\n", line), ("end", "", line)]

    def peek(self, text=None):
        k, v, _ = self.toks[self.i]
        return (k, v) if text is None else (v == text and k in ("op", "arrow", "dots"))

    def take(self, kind=None, text=None):
        k, v, _ = self.toks[self.i]
        if (kind and k != kind) or (text and v != text):
            self.fail(f"{text or kind} was expected, not {v!r}")
        self.i += 1
        return v

    # ---- reading --------------------------------------------------------------------------------------------------

    def read(self):
        while self.peek()[0] != "end":
            if self.peek()[0] == "nl":
                self.i += 1
            elif self.peek("%"):
                self.directive()
            else:
                name = self.take("name").lstrip("!?")
                if self.peek("."):
                    self.i += 1
                    if self.peek("-"):
                        self.i += 1
                    self.take("num")
                if self.peek("{"):
                    self.fail("rule templates are not supported")
                self.take("op", ":")
                if name in self.defs:
                    self.fail(f"'{name}' is defined twice")
                self.defs[name] = None
                self.defs[name] = self.alternatives()
                self.take("nl")

    def directive(self):
        self.take("op", "%")
        what = self.take("name")
        if what == "ignore":
            self.ignored += self.alternatives()
        elif what == "import":
            if self.peek("."):
                self.fail("only %import common.NAME is supported")
            if self.take("name") != "common":
                self.fail("only Lark's 'common' terminals can be imported")
            if self.peek("."):
                self.i += 1
                name = new = self.take("name")
                if self.peek("->"):
                    self.i += 1
                    new = self.take("name")
                names = [(name, new)]
            else:
                self.take("op", "(")
                names = []
                while not self.peek(")"):
                    n = self.take("name")
                    names.append((n, n))
                    if self.peek(","):
                        self.i += 1
                self.take("op", ")")
            for name, new in names:
                if name not in COMMON:
                    self.fail(f"common.{name} is not supported")
                body = COMMON[name]
                self.defs[new] = [[("regex", body[1:-1], "")]]
        else:
            self.fail(f"%{what} is not supported")
        self.take("nl")

    def alternatives(self):
        alts = [self.sequence()]
        while self.peek("|"):
            self.i += 1
            alts.append(self.sequence())
        return alts

    def sequence(self):
        items = []
        while True:
            k, v = self.peek()
            if k in ("nl", "end", "arrow") or v in ("|", ")", "]") and k == "op":
                break
            items.append(self.repeated(self.item()))
        if self.peek("->"):
            self.i += 1
            self.take("name")
        return items

    def item(self):
        k, v = self.peek()
        self.i += 1
        if k == "string":
            icase = v.endswith("i")
            text = unescape(v[1:-2] if icase else v[1:-1])
            if self.peek("..") and not icase:
                self.i += 1
                hi = unescape(self.take("string")[1:-1])
                if len(text) != 1 or len(hi) != 1 or hi < text:
                    self.fail("a range needs two single characters in order")
                return ("range", text, hi)
            return ("string", text, icase)
        if k == "regex":
            end = v.rindex("/")
            flags = v[end + 1:]
            if set(flags) - set("is"):
                self.fail(f"the regular expression flags {flags!r} are not supported (i and s are)")
            return ("regex", v[1:end], flags)
        if k == "name":
            return ("name", v.lstrip("!?"), self.toks[self.i - 1][2])
        if v == "(":
            alts = self.alternatives()
            self.take("op", ")")
            return ("group", alts)
        if v == "[":
            alts = self.alternatives()
            self.take("op", "]")
            return ("rep", ("group", alts), 0, 1)
        self.i -= 1
        self.fail(f"unexpected {v!r}")

    def repeated(self, x):
        while True:
            if self.peek("?"):
                x = ("rep", x, 0, 1)
            elif self.peek("*"):
                x = ("rep", x, 0, None)
            elif self.peek("+"):
                x = ("rep", x, 1, None)
            elif self.peek("~"):
                self.i += 1
                lo = hi = int(self.take("num"))
                if self.peek(".."):
                    self.i += 1
                    hi = int(self.take("num"))
                if hi < lo or hi > constrain.MAX_LEN:
                    self.fail(f"a repetition ~{lo}..{hi} is not supported")
                x = ("rep", x, lo, hi)
                continue
            else:
                return x
            self.i += 1

    # ---- writing --------------------------------------------------------------------------------------------------

    def ref(self, name, line=None):
        """The engine's rule for a name of the grammar, written when it is first asked for."""
        if name in self.ids:
            return self.ids[name]
        if name not in self.defs:
            self.fail(f"'{name}' is not defined", line)
        r = self.ids[name] = f"{self.prefix}{len(self.ids)}-{re.sub('[^A-Za-z0-9]', '-', name).strip('-')}"
        term = name.lstrip("_").isupper()  # inside a terminal nothing is ignored
        alts = self.defs[name]
        own = [a[1:] for a in alts if a and a[0][:2] == ("name", name)]
        if own:  # direct left recursion: what it starts from, then any number of what follows
            rest = [a for a in alts if not (a and a[0][:2] == ("name", name))]
            if not rest:
                self.fail(f"'{name}' never ends")
            text = f"( {self.alts(rest, term)} ) ( {self.alts([a for a in own if a], term)} )*"
        else:
            text = self.alts(alts, term)
        self.out.append(f"{r} ::= {text}")
        return r

    def alts(self, alts, term):
        return " | ".join(" ".join(self.expr(x, term) for x in a) or '""' for a in alts)

    def expr(self, x, term):
        k = x[0]
        if k == "name":
            r = self.ref(x[1], x[2])
            return r if term or not self.ignored or not x[1].lstrip("_").isupper() else f"{r} {self.skip()}"
        if k == "group":
            return f"( {self.alts(x[1], term)} )"
        if k == "rep":
            e, lo, hi = self.expr(x[1], term), x[2], x[3]
            if x[1][0] != "group":
                e = f"( {e} )"
            return e + {(0, 1): "?", (0, None): "*", (1, None): "+"}.get((lo, hi), f"{{{lo}}}" if lo == hi else f"{{{lo},{hi}}}")
        if k == "string":
            e = " ".join(Rx("", self.where, "i").char_out(c) for c in x[1]) or '""' if x[2] else constrain.lit(x[1])
        elif k == "range":
            e = Rx("", self.where).cls_expr([(x[1], x[2])], False)
        else:
            e = f"( {Rx(x[1], self.where + ': /' + x[1] + '/', x[2]).compile()} )"
        return e if term or not self.ignored else f"{e} {self.skip()}"

    def skip(self):
        """What %ignore lets stand between terminals."""
        r = f"{self.prefix}-ignored"
        if r not in self.ids.values():
            self.ids["%ignore"] = r
            self.out.append(f"{r} ::= ( {self.alts(self.ignored, True)} )*")
        return r


def grammar(fmt, where, prefix):
    """(root expression, rule lines) for a custom tool's format {"type": "grammar", "syntax", "definition"}. The rules' names
    start with prefix, so that several tools' grammars can stand in one. Raises SchemaError."""
    src = fmt.get("definition")
    if not isinstance(src, str) or not src.strip():
        raise SchemaError(f"{where}: definition must be the grammar's text")
    if len(src) > MAX_TEXT:
        raise SchemaError(f"{where}: a definition of {len(src)} characters is too long (at most {MAX_TEXT})")
    if fmt.get("syntax") == "regex":
        return f"( {Rx(src, where).compile()} )", []
    if fmt.get("syntax") != "lark":
        raise SchemaError(f"{where}: syntax must be lark or regex")
    g = Lark(src, where, prefix)
    g.read()
    if "start" not in g.defs:
        raise SchemaError(f"{where}: the grammar has no rule 'start'")
    root = g.ref("start")
    if g.ignored:
        root = f"{g.skip()} {root}"
    return root, g.out
