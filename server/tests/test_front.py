"""worker.py without a card: a small stand-in for a model's process behind a real HTTP server.

    python3 server/tests/test_front.py
"""
import http.client
import http.server
import json
import os
import sys
import threading
import time
import types
import unittest
import unittest.mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import worker  # noqa: E402


class Second(http.server.BaseHTTPRequestHandler):
    """The other process: answers with what it got; /slow writes until its client is gone."""
    protocol_version = "HTTP/1.1"
    left = threading.Event()

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        if self.path == "/slow":
            self.send_response(200)
            self.end_headers()
            try:
                for _ in range(500):
                    self.wfile.write(b"data: x\n\n")
                    time.sleep(0.01)
            except OSError:
                Second.left.set()
            self.close_connection = True
            return
        b = json.dumps({"path": self.path, "body": body.decode(), "auth": self.headers.get("Authorization"), "host": self.headers.get("Host")}).encode()
        self.send_response(404 if self.path == "/none" else 200)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)


class Forward(unittest.TestCase):
    def setUp(self):
        self.second = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Second)
        c = self.c = worker.Worker.__new__(worker.Worker)
        c.name, c.port, c.mu, c.working, c.error = "two", self.second.server_address[1], threading.Lock(), 0, ""

        class First(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _fail(self, code, msg, *a):
                b = msg.encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def _origin(self):
                return self.headers.get("X-Test-Origin") or ""

            def do_POST(self):
                c.forward(self, self.rfile.read(int(self.headers["Content-Length"])))
        self.first = http.server.ThreadingHTTPServer(("127.0.0.1", 0), First)
        for s in (self.first, self.second):
            s.daemon_threads = True
            threading.Thread(target=s.serve_forever, daemon=True).start()
            self.addCleanup(s.server_close)
            self.addCleanup(s.shutdown)
        self.port = self.first.server_address[1]

    def test_answers(self):
        """Many requests on one client connection: each is answered, since the client is told that the connection ends."""
        h = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        for i, path in enumerate(["/a", "/none", "/b?x=1", "/a"] * 5):
            h.request("POST", path, f"body {i}", {"Authorization": "Bearer k"})
            r = h.getresponse()
            self.assertEqual((r.status, r.getheader("Connection")), (404 if path == "/none" else 200, "close"))
            d = json.loads(r.read())
            self.assertEqual((d["path"], d["body"], d["auth"], d["host"]), (path, f"body {i}", "Bearer k", f"127.0.0.1:{self.c.port}"))

    def test_client_leaves(self):
        h = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        h.request("POST", "/slow", "x")
        r = h.getresponse()
        r.read(20)
        r.close()
        h.close()
        self.assertTrue(Second.left.wait(5))  # the other process hears of it

    def test_not_there(self):
        self.second.shutdown()
        self.second.server_close()
        h = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        h.request("POST", "/a", "x")
        self.assertEqual(h.getresponse().status, 503)

    def test_closing(self):
        self.assertEqual(worker.closing(b"HTTP/1.1 200 OK\r\nA: b\r\nconnection: keep-alive\r\n\r\nrest\r\n\r\n"),
                         b"HTTP/1.1 200 OK\r\nA: b\r\nConnection: close\r\n\r\nrest\r\n\r\n")


class Figures(unittest.TestCase):
    def test_watts_of_the_models_cards(self):
        """The front has no cards of its own: what Neo's cards draw comes from the models' processes, and asking twice does not count it twice."""
        import front
        kept = {"cards": 240, "neo": 0, "cpu": 50, "each": {0: 33, 1: 177, 2: 30}}
        part = lambda *gpus: {"cards": [{"gpu": g} for g in gpus], "queue": [], "requests": [], "requests_kept": 0, "timeline": [], "energy": None,
                          "totals": {"drafted": 0, "draft": None, "writing": 0, "read_spans": [], "parked_ram": {}, "stored": None},
                          "series": [{"t": 100.0, "write": 5, "cards": {}, "slots": {}}], "warnings": [], "card_changes": [], "live_cards": False}
        for _ in range(2):
            d = dict(part(), series=[{"t": 100.2, "write": 0, "cards": {}, "slots": {}, "power": kept}])
            for key, g in (("a", 1), ("b", 0)):
                front.add(d, part(g), types.SimpleNamespace(key=key, name=key), key)
            self.assertEqual((d["series"][0]["power"]["neo"], d["series"][0]["write"], kept["neo"]), (210, 10, 0))

    def test_chosen_conversations(self):
        """Each model's process gets its own ids; the files of a model that is not loaded are deleted here."""
        import front
        asked = []

        class W:
            key = "ista"

            def call(self, path, body=None, timeout=0):
                asked.append((path, body))
                return 200, {"conversations": [{"name": "ab12", "age": 5, "ids": ["c:1"], "where": ["memory"]}]} if path.endswith("conversations") else {"memory": 1, "memory_bytes": 10, "stored": 0, "stored_bytes": 0}
        fleet = types.SimpleNamespace(up={"ista": W()}, conf=lambda: {"conversations_folder": "/f"})
        with unittest.mock.patch.object(front, "FLEET", fleet, create=True), \
                unittest.mock.patch.object(front.forget, "listed", lambda d: [{"file": "neo-1", "tokens": None, "start": None, "bytes": 7, "age": 2}] if d.endswith("q4") else []), \
                unittest.mock.patch.object(front.forget, "delete", lambda d, names: (len(names), 7 * len(names))):
            H = next(x for x in vars(front).values() if isinstance(x, type) and "forget_these" in vars(x))
            self.assertEqual([(c["model"], c["ids"]) for c in H.conversations()], [("q4", ["f:neo-1"]), ("ista", ["c:1"])])
            r = H.forget_these([{"model": "ista", "ids": ["c:1", "f:neo-2"]}, {"model": "q4", "ids": ["f:neo-1"]}])
        self.assertEqual(r, {"memory": 1, "memory_bytes": 10, "stored": 1, "stored_bytes": 7})
        self.assertEqual(asked[-1], ("/neo/forget", {"ids": ["c:1", "f:neo-2"]}))

    def test_unused_for_so_long(self):
        """The buttons' time goes to the models' processes and to the folders of the others; the timer sees to those folders too, and leaves a loaded one's."""
        import front
        asked, looked = [], []

        class W:
            key = "ista"

            def call(self, path, body=None, timeout=0):
                asked.append(body)
                return 200, {"memory": 2}
        c = {"conversations_folder": "/f", "conversations_unused": "12 hours", "conversations_days": "0"}
        fleet = types.SimpleNamespace(up={"ista": W()}, conf=lambda: c, one=threading.Lock())
        stored = lambda d, older=0.0, dry=False: looked.append((os.path.basename(d), older, dry)) or (1, 5)
        with unittest.mock.patch.object(front, "FLEET", fleet, create=True), unittest.mock.patch.object(front.forget, "stored", stored):
            H = front.Handler
            self.assertEqual(H.unused(), {"unused": "12 hours", "unused_s": 43200})
            self.assertEqual(H.forget(True, 43200)["memory"], 2)
            self.assertEqual(asked, [{"dry": True, "older": 43200}])
            self.assertEqual(looked, [(m, 43200, True) for m in ("f", "swift", "iq2s", "q4")])
            looked.clear()
            self.assertEqual((front.forget_resting(), looked), (0, []))
            c["conversations_days"] = "2 weeks"
            self.assertEqual(front.forget_resting(), 4)
            self.assertEqual({(m, o) for m, o, _ in looked}, {(m, 14 * 86400) for m in ("f", "swift", "iq2s", "q4")})
            c["conversations_unused"] = "1"
            self.assertEqual(H.unused()["unused"], "1 day")


if __name__ == "__main__":
    unittest.main()
