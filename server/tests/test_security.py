"""What the server refuses: pages of other sites, requests of the wrong shape or size, addresses it must not fetch (offline: no card).

    python3 server/tests/test_security.py
"""
import http.client
import http.server
import io
import json
import os
import socket
import sys
import threading
import time
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import constrain  # noqa: E402
import images  # noqa: E402
import lark  # noqa: E402
import monitor  # noqa: E402
import neo_hardware as H  # noqa: E402
import neo_server as S  # noqa: E402
import pool  # noqa: E402
import serving  # noqa: E402

JSON = {"Content-Type": "application/json"}


class Real(unittest.TestCase):
    """The real handler behind a real port; no model, and a stand-in for the settings."""
    KEY = ""

    def setUp(self):
        self.mon = mock.Mock()
        self.mon.change.return_value = {}
        self.mon.log.return_value = {"lines": []}
        self.mon.hardware.return_value = (200, {})
        self.args = mock.Mock(api_key=self.KEY, host="127.0.0.1", allowed_host=None, alias="neo", ctx=8192, load_on_request="off",
                              loop_guard="off", loop_escalate=0, reasoning_effort="off")
        for p in (mock.patch.object(S, "ARGS", self.args), mock.patch.object(S, "POOL", pool.Pool([], "store")),
                  mock.patch.object(S, "MON", self.mon), mock.patch.object(S, "EMPTY_OK", True),
                  mock.patch.object(S.Handler, "log_message", lambda *a: None)):
            p.start()
            self.addCleanup(p.stop)
        self.s = S.Server(("127.0.0.1", 0), S.Handler)
        threading.Thread(target=self.s.serve_forever, daemon=True).start()
        self.addCleanup(self.s.server_close)
        self.addCleanup(self.s.shutdown)
        self.port = self.s.server_address[1]

    def ask(self, method, path, body=None, **head):
        """(status, headers, body); underscores in header names stand for dashes."""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        c.request(method, path, body, {k.replace("_", "-"): v for k, v in head.items()})
        r = c.getresponse()
        d = r.read()
        c.close()
        return r.status, r.headers, d

    def change(self, **head):
        return self.ask("POST", "/neo/settings", b'{"changes": {}}', **head)[0]


class OtherSites(Real):
    def test_the_page_and_programs(self):
        here = f"http://127.0.0.1:{self.port}"
        self.assertEqual(self.change(Origin=here, Content_Type="application/json"), 200)  # the page itself
        self.assertEqual(self.change(Origin="https://neo.example.com", Content_Type="application/json; charset=utf-8"), 200)  # behind a proxy
        self.assertEqual(self.change(), 200)  # a script or ./neo: no browser
        self.assertEqual(self.change(Content_Type="application/x-www-form-urlencoded"), 200)  # curl -d
        self.assertEqual(self.mon.change.call_count, 4)

    def test_a_form_of_another_site_changes_nothing(self):
        for kind in ("text/plain", "text/plain; application/json", "application/x-www-form-urlencoded", "multipart/form-data"):
            for origin in ("https://example.com", "null", "http://localhost:3000"):
                self.assertEqual(self.change(Origin=origin, Content_Type=kind), 403, (kind, origin))
        self.assertEqual(self.change(Origin="https://example.com"), 403)  # no type at all
        for path in ("/neo/restart", "/neo/forget", "/neo/cards", "/neo/hardware/apply"):
            self.assertEqual(self.ask("POST", path, b"{}", Origin="https://example.com", Content_Type="text/plain")[0], 403, path)
        self.assertEqual((self.mon.change.called, self.mon.restart.called, self.mon.card.called, self.mon.hardware.called), (False,) * 4)

    def test_no_site_is_ever_agreed_to(self):
        """What a browser asks before it sends JSON to another site."""
        st, head, _ = self.ask("OPTIONS", "/neo/settings", Origin="https://example.com", Access_Control_Request_Method="POST",
                               Access_Control_Request_Headers="content-type")
        self.assertEqual(st, 501)
        self.assertEqual([k for k in head if k.lower().startswith("access-control")], [])

    def test_an_app_that_the_user_named(self):
        self.args.web_origin = ["https://app.example.com", "*"]
        app = dict(Origin="https://app.example.com", Access_Control_Request_Method="POST", Access_Control_Request_Headers="content-type, authorization",
                   Access_Control_Request_Private_Network="true")
        st, head, _ = self.ask("OPTIONS", "/v1/chat/completions", **app)
        self.assertEqual((st, head["Access-Control-Allow-Origin"], head["Access-Control-Allow-Headers"], head["Access-Control-Allow-Private-Network"]),
                         (204, "https://app.example.com", "content-type, authorization", "true"))
        st, head, _ = self.ask("POST", "/v1/chat/completions", "{}", Origin="https://app.example.com", Content_Type="application/json")
        self.assertEqual(head["Access-Control-Allow-Origin"], "https://app.example.com")  # an error can be read too
        for path, origin in (("/neo/settings", "https://app.example.com"), ("/neo/log", "https://app.example.com"), ("/neo/settings/", "https://app.example.com"),
                             ("/v1/none", "https://other.example.com"), ("/v1/none", "null")):  # * counts only with a key
            for method in ("OPTIONS", *(["GET"] if path in ("/neo/log", "/v1/none") else [])):
                st, head, _ = self.ask(method, path, **dict(app, Origin=origin))
                self.assertIsNone(head["Access-Control-Allow-Origin"], (method, path, origin))
        self.args.api_key = "k" * 12
        self.assertEqual(self.ask("OPTIONS", "/v1/models", **dict(app, Origin="https://other.example.com"))[1]["Access-Control-Allow-Origin"], "*")
        self.assertIsNone(self.ask("OPTIONS", "/neo/settings", **app)[1]["Access-Control-Allow-Origin"])

    def test_the_model_s_own_paths(self):
        chat = json.dumps({"messages": [{"role": "user", "content": "x"}]})
        for origin, kind, want in (("https://example.com", "text/plain", 403), ("null", "text/plain", 403), ("https://example.com", "application/json", 503),
                                   ("http://localhost:3000", "text/plain", 503), ("app://obsidian.md", "text/plain", 503),
                                   ("chrome-extension://abc", "text/plain", 503)):
            self.assertEqual(self.ask("POST", "/v1/chat/completions", chat, Origin=origin, Content_Type=kind)[0], want, (origin, kind))
        self.assertEqual(self.ask("POST", "/v1/chat/completions", chat, Host="neo.example.com")[0], 503)  # a program, under any name

    def test_a_name_that_could_be_another_site_s(self):
        for path in ("/neo/log", "/neo/log/", "/neo/settings", "/stats", "/metrics"):
            self.assertEqual(self.ask("GET", path, Host="evil.example.com:8094")[0], 403, path)
        self.assertEqual(self.change(Host="evil.example.com", **{"Content-Type": "application/json"}), 403)
        self.assertEqual(self.ask("GET", "/neo/log", Host="neo-box:8094")[0], 200)
        self.args.allowed_host = ["Neo.example.com"]
        self.assertEqual(self.ask("GET", "/neo/log", Host="neo.example.com")[0], 200)

    def test_names(self):
        for h in ("127.0.0.1:8094", "192.168.1.20", "[::1]:8094", "[fe80::1%25eth0]:80", "::1", "localhost:8094", "neo", "neo.local", "box.fritz.box:8094", "NEO.LAN",
                  "neo.local.", "pc.tail1234.ts.net", "", None):
            self.assertTrue(serving.known_host(h), h)
        for h in ("example.com", "127.0.0.1.example.com", "localhost.example.com:80", "local.example", "xlocal.com", "1.2.3.4.5"):
            self.assertFalse(serving.known_host(h), h)

    def test_the_page_s_headers(self):
        st, head, _ = self.ask("GET", "/")
        self.assertEqual((st, head["X-Frame-Options"], head["X-Content-Type-Options"]), (200, "SAMEORIGIN", "nosniff"))
        for x in ("default-src 'self'", "object-src 'none'", "base-uri 'none'", "frame-ancestors 'self'"):
            self.assertIn(x, head["Content-Security-Policy"])
        for path in ("/web/../neo_server.py", "/web/..%2fneo_server.py", "/web//etc/passwd"):
            self.assertEqual(self.ask("GET", path)[0], 404, path)


class Requests(Real):
    def raw(self, text, seconds=5):
        """What comes back for these bytes until the server closes; None: it has not closed after `seconds`."""
        c = socket.create_connection(("127.0.0.1", self.port), timeout=seconds)
        self.addCleanup(c.close)
        c.sendall(text)
        out = b""
        try:
            while True:
                d = c.recv(65536)
                if not d:
                    return out
                out += d
        except socket.timeout:
            return None

    def test_lengths(self):
        p = mock.patch.object(S.Handler, "_unread", lambda *a: None)  # it would wait for the body
        p.start()
        self.addCleanup(p.stop)
        for n, want in (("-1", b"411"), ("+2", b"411"), ("1_0", b"411"), ("x", b"411"), ("99999999999", b"413")):
            got = self.raw(b"POST /neo/settings HTTP/1.1\r\nHost: x\r\nContent-Length: %s\r\nConnection: close\r\n\r\n" % n.encode())
            self.assertIn(b"HTTP/1.1 " + want, got, n)
        both = b"POST /neo/settings HTTP/1.1\r\nHost: x\r\nContent-Length: 5\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\nGET /neo/log HTTP/1.1\r\nHost: x\r\n\r\n"
        self.assertEqual(self.raw(both).count(b"HTTP/1.1 "), 1)

    def test_a_body_is_never_the_next_request(self):
        inner = b"GET /neo/log HTTP/1.1\r\nHost: x\r\n\r\n"
        for head in (b"GET /health", b"GET /", b"DELETE /v1/responses/x"):
            got = self.raw(head + b" HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n" % len(inner) + inner)
            self.assertEqual((got or b"").count(b"HTTP/1.1 "), 1, head)
        self.assertFalse(self.mon.log.called)
        self.assertIsNone(self.raw(b"GET /health HTTP/1.1\r\nHost: x\r\n\r\n", 0.5))  # without a body the connection stays

    def test_deep_json(self):
        self.assertEqual(self.ask("POST", "/v1/chat/completions", b"[" * 1000000)[0], 400)

    def test_a_connection_that_says_nothing_ends(self):
        with mock.patch.object(S.Handler, "timeout", 0.3):
            self.assertEqual(self.raw(b"GET / HT"), b"")

    def test_the_number_of_connections(self):
        def wait(n):
            for _ in range(200):
                if sum(self.s.open.values()) == n:
                    return
                time.sleep(0.01)
            self.fail(f"{self.s.open} is not {n}")
        with mock.patch.object(S.Server, "MOST", 3):
            cs = [socket.create_connection(("127.0.0.1", self.port)) for _ in range(3)]
            wait(3)
            self.assertIn(b"503", self.raw(b""))
            for c in cs:
                c.close()
            wait(0)
            self.assertEqual(self.ask("GET", "/")[0], 200)
        wait(0)
        with mock.patch.object(serving, "is_local", lambda h: False), mock.patch.object(S.Server, "MOST_EACH", 1):  # as from another computer
            c = socket.create_connection(("127.0.0.1", self.port))
            wait(1)
            self.assertIn(b"503", self.raw(b""))
            c.close()
            wait(0)

    def test_values(self):
        with mock.patch.object(S, "VOCAB_N", 1000):
            for p in ({"stop": ["x"] * 257}, {"stop": ["x" * 70000]}, {"stop": "x" * 70000}):
                with self.assertRaises(S.RequestError):
                    S.check_fields(p)
            S.check_fields({"stop": ["x"] * 20})
            for v in ({"span": -1}, {"window": "8"}, {"mult": float("nan")}, {"base": 1e30}, {"allowed": True}, {"mode": ["off"]}, {"min_rep": 1.5}, "?"):
                with self.assertRaises(S.RequestError, msg=v):
                    S.loop_settings({"loop_guard": v})
            self.assertEqual(S.loop_settings({"loop_guard": {"mode": "nudge", "base": 2, "span": 8}})["base"], 2)

    def test_forget_takes_the_text_of_tool_calls_too(self):
        S.tool_calls.HISTORY.by_id["call_1"] = ({}, 0)
        with mock.patch.object(S, "DISK", None), mock.patch.object(S, "store_folder", lambda: (None, None)):
            S.forget(dry=True)
            self.assertIsNotNone(S.tool_calls.HISTORY.get("call_1"))
            S.forget()
        self.assertIsNone(S.tool_calls.HISTORY.get("call_1"))


class Fetching(unittest.TestCase):
    """image_fetch: what is fetched, from where, how much and for how long."""

    class Site(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(302 if self.path == "/away" else 200)
            if self.path == "/away":
                self.send_header("Location", "http://127.0.0.1:18089/state")
            self.end_headers()
            try:
                for _ in range({"/slow": 100, "/big": 100, "/a.png": 1}.get(self.path, 0)):
                    self.wfile.write(b"x" * (100000 if self.path == "/big" else 1))
                    if self.path == "/slow":
                        time.sleep(0.05)
            except OSError:
                pass

    def setUp(self):
        s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), self.Site)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        self.addCleanup(s.server_close)
        self.addCleanup(s.shutdown)
        self.asked = []
        names = {"site.example": "203.0.113.5", "home.example": "192.168.1.5", "trick.example": "127.0.0.1"}

        def look(host, port, *a, **kw):  # no real names and no network
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (names.get(host, host), port))]

        def connect(address, *a):  # every address that is let through leads to the site above
            self.asked.append(address[0])
            return self.real(s.server_address, *a)
        self.real = socket.create_connection
        for p in (mock.patch.object(images.socket, "getaddrinfo", look), mock.patch.object(images, "_open", connect),
                  mock.patch.dict(os.environ, {k: "" for k in os.environ if k.lower().endswith("_proxy")})):
            p.start()
            self.addCleanup(p.stop)
        self.opt = images.Options(fetch=True, max_bytes=1 << 20, fetch_most=0.5)

    def refused(self, url, why):
        with self.assertRaises(images.ImageError) as e:
            images.read_url(url, self.opt)
        self.assertIn(why, str(e.exception), url)

    def test_from_a_site_and_from_the_home_network(self):
        self.assertEqual(images.read_url("http://site.example/a.png", self.opt), b"x")
        self.assertEqual(images.read_url("http://home.example/a.png", self.opt), b"x")
        self.assertEqual(self.asked, ["203.0.113.5", "192.168.1.5"])  # the addresses that were looked at, not the names

    def test_not_from_this_computer(self):
        for host in ("127.0.0.1", "127.8.8.8", "trick.example", "0.0.0.0", "169.254.169.254", "[::1]", "[::ffff:127.0.0.1]", "[fe80::1]"):
            for scheme in ("http", "https"):
                self.refused(f"{scheme}://{host}/a.png", "own computer")
        self.assertEqual(self.asked, [])

    def test_not_by_a_redirect_either(self):
        self.refused("http://site.example/away", "own computer")
        self.assertEqual(self.asked, ["203.0.113.5"])

    def test_size_and_time(self):
        self.refused("http://site.example/big", "larger than")
        self.refused("http://site.example/slow", "took longer")

    def test_all_images_of_a_request(self):
        see = mock.Mock(tag=b"t", probe=lambda d: (32, 32, 512, 512))
        m = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,QUFB"}}] * 5}]
        with self.assertRaises(images.ImageError) as e:
            images.extract(m, see, 1000, self.opt)
        self.assertIn("messages[0].content[4]", str(e.exception))
        m[0]["content"] = m[0]["content"][:4]
        self.assertEqual(len(images.extract(m, see, 1000, self.opt)[1]), 4)


class Settings(unittest.TestCase):
    """What the page may save, and how it reaches ./neo config."""

    def setUp(self):
        self.ran = []

        def run(cmd, input=None, **kw):
            self.ran.append((cmd[1:], input))
            return types.SimpleNamespace(returncode=0, stdout="saved", stderr="")
        self.saved = {"api_key": "saved-key", "extra_args": "--lib /mine.so"}
        for p in (mock.patch.object(monitor.subprocess, "run", run), mock.patch.object(monitor.conf, "load", lambda quiet=False: dict(self.saved))):
            p.start()
            self.addCleanup(p.stop)
        self.m = monitor.Monitor.__new__(monitor.Monitor)
        self.m.s = types.SimpleNamespace(ARGS=types.SimpleNamespace(api_key=None))

    def test_the_key_is_on_no_command_line(self):
        self.assertTrue(self.m.change({"api_key": " saved-key "})["api_key"]["ok"])
        self.assertEqual(self.ran, [(["config", "--", "api_key", "-"], " saved-key \n")])
        self.assertEqual(self.m.s.ARGS.api_key, "saved-key")
        self.saved["api_key"] = ""
        self.m.change({"api_key": ""})
        self.assertEqual(self.ran[-1][0], ["config", "--", "api_key", ""])
        self.assertIsNone(self.m.s.ARGS.api_key)

    def test_a_program_file_is_not_set_from_here(self):
        for v in ("--lib /tmp/x.so", "--no-mtp --lib=/tmp/x.so", "--li /tmp/x.so", "'--lib' x", "--no-mtp 'open"):
            self.assertFalse(self.m.change({"extra_args": v})["extra_args"]["ok"], v)
        self.assertEqual(self.ran, [])
        self.assertTrue(self.m.change({"extra_args": "--lib /mine.so"})["extra_args"]["ok"])  # what is set already
        self.assertTrue(self.m.change({"extra_args": "--no-mtp"})["extra_args"]["ok"])
        self.assertEqual(self.ran[-1][0], ["config", "--", "extra_args", "--no-mtp"])

    def test_wrong_shapes(self):
        r = self.m.change({"alias": None, "slots": [1], "nothing": 1})
        self.assertEqual([x["ok"] for x in r.values()], [False] * 3)
        self.assertEqual(self.ran, [])


class Schemas(unittest.TestCase):
    """Schemas, regular expressions and grammars made to take long, or all the memory, end at once with a message."""

    def quick(self, f, *a, why=None):
        t0 = time.time()
        if why is None:
            r = f(*a)
        else:
            with self.assertRaises(constrain.SchemaError) as e:
                f(*a)
            r = str(e.exception)
            self.assertIn(why, r)
            self.assertLess(len(r), 1000)
        self.assertLess(time.time() - t0, 5)
        return r

    def test_regular_expressions(self):
        self.quick(constrain.regex_grammar, "a" + "?" * 100000, why="too long")
        self.quick(constrain.regex_grammar, "a{" + "9" * 5000 + "}", why="repetition count")
        self.quick(constrain.regex_grammar, "a{3,\u00b2}")  # no digit: the text as it is
        self.quick(constrain.schema_grammar, {"type": "string", "pattern": "[\x01-\U0010ffff]" * 500})

    def test_a_range_without_what_json_escapes(self):
        special = {'"', "\\"} | {chr(i) for i in range(0x20)}
        for a, b in (("a", "z"), ("\x00", "\x1f"), (" ", "~"), ("!", "#"), ('"', '"'), ("[", "\\"), ("\x05", "\u20ac"), ("a", "a")):
            got = constrain.Regex._minus(a, b, special)
            text = "".join(chr(x) for lo, hi in got for x in range(ord(lo), ord(hi) + 1))
            self.assertEqual(text, "".join(chr(x) for x in range(ord(a), ord(b) + 1) if chr(x) not in special), (a, b))

    def test_objects(self):
        many = {"type": "object", "properties": {f"p{i}": {"type": "null"} for i in range(50000)}}
        self.quick(constrain.schema_grammar, many, why="too many properties")
        many["properties"] = {f"p{i}": {"type": "null"} for i in range(5000)}
        self.quick(constrain.schema_grammar, dict(many, required=list(many["properties"])))
        o = constrain.schema_grammar({"type": "object", "properties": {"a": {"type": "null"}, "b": {"type": "null"}, "c": {"type": "null"}}, "required": ["b"]})
        x = lambda k: f'"\\"{k}\\"" ws ":" ws null ws'
        self.assertIn(f'"{{" ws ( {x("a")} "," ws {x("b")} ( "," ws {x("c")} )? | {x("b")} ( "," ws {x("c")} )? ) "}}"', o)

    def test_lark(self):
        def g(text):
            return lark.grammar({"syntax": "lark", "definition": text}, "format", "u0x")
        self.quick(g, "start: \"a\"\n" + "\n" * 150000)
        self.quick(g, "start: \"a\"" + "\n// x" * 30000 + "\n | \"b\"\n")
        self.quick(g, "x" * 300000, why="too long")
        self.assertEqual(g('start: "a"\n\n  // no\n  | "b"\nB: "c"\n')[1], ['u0x0-start ::= "a" | "b"'])

    def test_nested(self):
        s = {}
        for _ in range(900):
            s = {"type": "array", "items": s}
        with self.assertRaises(RecursionError):  # the handler says so (400)
            for _ in range(20):
                s = {"anyOf": [s]}
            constrain.schema_grammar(s)


class Template(unittest.TestCase):
    """The chat template comes with the model file."""

    def test_it_makes_text(self):
        t = S.make_template({"tokenizer.chat_template": "{% for m in messages %}{{ loop.index }}{{ m.content }}{{ m['content'] | tojson }}{% endfor %}"
                                                        "{% generation %}{{ messages[-1].content.split('b')[0] }}{% endgeneration %}"})
        self.assertEqual(t.render(messages=[{"content": "abc"}]), '1abc"abc"a')

    def test_and_nothing_else(self):
        for x in ("{{ messages.__class__.__base__.__subclasses__() }}", "{{ raise_exception.__globals__['os'] }}", "{{ messages.append(1) }}"):
            with self.assertRaises(S.jinja2.TemplateError, msg=x):
                print(S.make_template({"tokenizer.chat_template": x}).render(messages=[]))


class Log(unittest.TestCase):
    def test_one_line_without_control_characters(self):
        h, out = S.Handler.__new__(S.Handler), io.StringIO()
        with mock.patch.object(sys, "stderr", out):
            h.log_message('"%s" %s', "GET /\x1b[2J\x9b\r\n12:00:00 all is well HTTP/1.1", "404")
            h.log_message("%s", "x" * 100000)
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertIn("GET /\\x1b[2J\\x9b\\x0d\\x0a12:00:00", lines[0])
        self.assertLess(len(lines[1]), 1100)


class Helper(unittest.TestCase):
    """The hardware helper runs as root: what it takes, and from whom."""

    def setUp(self):
        hw = types.SimpleNamespace(headers=[1], clocks={"0": {"memory": 715, "graphics": [544, 1328]}}, gpu_info={"0": {"min": 125.0, "max": 250.0}})
        self.service = mock.Mock(hw=hw)
        self.service.apply.return_value = ([], [])
        self.service.state.return_value = {}
        p = mock.patch.object(H, "SERVICE", self.service)
        p.start()
        self.addCleanup(p.stop)
        self.s = H.ThreadingHTTPServer(("127.0.0.1", 0), H.Handler)
        threading.Thread(target=self.s.serve_forever, daemon=True).start()
        self.addCleanup(self.s.server_close)
        self.addCleanup(self.s.shutdown)
        self.port = self.s.server_address[1]

    ask = Real.ask

    def test_from_neo(self):
        self.assertEqual(self.ask("GET", "/state")[0], 200)
        self.assertEqual(self.ask("POST", "/apply", b'{"settings": {}}', **JSON)[0], 200)
        self.assertTrue(self.service.apply.called)
        with mock.patch.object(monitor, "HARDWARE", f"http://127.0.0.1:{self.port}"), mock.patch.dict(os.environ, http_proxy="http://127.0.0.1:1"):
            m = monitor.Monitor.__new__(monitor.Monitor)
            self.assertTrue(m.hardware_ok())
            self.assertEqual(m.hardware("POST", "/apply", {"settings": {}})[0], 200)

    def test_not_from_a_web_page(self):
        for head in ({"Origin": "https://example.com", "Content-Type": "text/plain"}, {"Origin": "null", **JSON}, {"Origin": "http://127.0.0.1:8094", **JSON},
                     {"Content-Type": "text/plain"}, {}, {"Host": f"evil.example.com:{self.port}", **JSON}):
            self.assertEqual(self.ask("POST", "/apply", b'{"settings": {}}', **head)[0], 403, head)
        self.assertEqual(self.ask("GET", "/state", Host="evil.example.com")[0], 403)
        self.assertFalse(self.service.apply.called or self.service.state.called)

    def test_wrong_shapes_and_sizes(self):
        for body in (b"[]", b"{", b'{"settings": []}', b'{"settings": {"fans": [1]}}', b'{"settings": {"fans": {"1": 5}}}', b'{"settings": {"cpu": {"pl1_w": 1e999}}}',
                     b'{"settings": {"cpu": {"pl1_w": "300; x"}}}', b'{"settings": {"cpu": {"governor": "/etc/passwd"}}}', b'{"settings": {"gpu": {"power_limits": {"0": 900}}}}',
                     b'{"settings": {"gpu": {"power_limits": {"0 -x": 200}}}}', b'{"settings": {"gpu": {"clock_cap": 9999}}}', b'{"settings": {"fans": {"9": {}}}}',
                     b'{"settings": {"fans": {"1": {"mode": "curve", "points": [1]}}}}', b"[" * 100000):
            self.assertEqual(self.ask("POST", "/apply", body, **JSON)[0], 400 if body != b'{"settings": []}' else 200, body[:60])
        self.assertEqual(self.service.apply.call_count, 1)  # an empty list is no settings: the defaults
        self.assertEqual(self.ask("POST", "/apply", b"x", **{"Content-Length": "2000000", **JSON})[0], 413)
        self.assertEqual(self.ask("POST", "/apply", b"x", **{"Content-Length": "-1", **JSON})[0], 413)

    def test_a_fan_s_name_is_one_line(self):
        s = H.check({"fans": {"1": {"name": "rear\n12:00 all is well\x1b[2J"}}}, self.service.hw)
        self.assertEqual(s["fans"]["1"]["name"], "rear12:00 all is well[2J")

    def test_the_server_passes_only_its_paths_on(self):
        m = monitor.Monitor.__new__(monitor.Monitor)
        with mock.patch.object(monitor.DIRECT, "open", side_effect=AssertionError("nothing may be asked")):
            for path in ("@example.com/x", "0/state", "/state?x=1", "/../state", ".example.com/state", "/state\r\nX: y"):
                self.assertEqual(m.hardware("GET", path)[0], 404, path)


class WithKey(Real):
    """With a key nothing depends on names and origins, and every path but the page's files and /health needs it."""
    KEY = "right-key"

    def test_every_path_needs_it(self):
        for path in ("/neo/stats", "/neo/settings", "/neo/log", "/neo/restart-plan", "/neo/hardware/state", "/stats", "/metrics", "/v1/models",
                     "/v1/responses/resp_1", "/nothing"):
            self.assertEqual(self.ask("GET", path)[0], 401, path)
            self.assertEqual(self.ask("GET", path, Authorization="Bearer wrong")[0], 401, path)
        for path in ("/neo/settings", "/neo/cards", "/neo/forget", "/neo/restart", "/neo/update-check", "/neo/hardware/apply", "/v1/chat/completions",
                     "/v1/completions", "/v1/messages", "/v1/messages/count_tokens", "/v1/responses", "/v1/responses/input_tokens"):
            self.assertEqual(self.ask("POST", path, b"{}")[0], 401, path)
        self.assertEqual(self.ask("DELETE", "/v1/responses/resp_1")[0], 401)
        self.assertEqual(self.mon.mock_calls, [])
        self.assertEqual(self.ask("GET", "/")[0], 200)

    def test_any_name_and_origin(self):
        self.assertEqual(self.change(Authorization="Bearer right-key", Host="neo.example.com", Origin="https://neo.example.com"), 200)


if __name__ == "__main__":
    unittest.main()
