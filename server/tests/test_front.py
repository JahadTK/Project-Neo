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
import unittest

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


if __name__ == "__main__":
    unittest.main()
