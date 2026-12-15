"""The web page's "Check for updates" (server/updates.py) against a stand-in for GitHub's API. No card, no network.

    python3 server/tests/test_updates.py
"""
import http.server
import json
import os
import re
import sys
import threading
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import updates  # noqa: E402

RELEASE = {"tag_name": "v0.8.0", "name": "Project Neo 0.8.0", "published_at": "2026-12-20T10:00:00Z",
           "html_url": "https://github.com/JahadTK/Project-Neo/releases/tag/v0.8.0", "body": "## 0.8.0\n\n- <b>new</b> things"}


class GitHub(http.server.BaseHTTPRequestHandler):
    """/latest: RELEASE; /limit: the rate limit used up; /retry: 429; /none: 404; /bad: not JSON; /odd: JSON without a tag."""
    asked = []

    def log_message(self, *a):
        pass

    def do_GET(self):
        GitHub.asked.append((self.path, self.headers.get("User-Agent"), self.headers.get("Accept")))
        if self.path == "/latest":
            return self.send(200, json.dumps(RELEASE).encode())
        if self.path == "/limit":
            return self.send(403, b'{"message": "API rate limit exceeded"}', {"X-RateLimit-Remaining": "0",
                                                                             "X-RateLimit-Reset": str(int(time.time()) + 900)})
        if self.path == "/retry":
            return self.send(429, b"{}", {"Retry-After": "30"})
        if self.path == "/bad":
            return self.send(200, b"<html>not json</html>")
        if self.path == "/odd":
            return self.send(200, b'{"message": "hello"}')
        if self.path == "/forbidden":
            return self.send(403, b'{"message": "forbidden"}')
        return self.send(404, b'{"message": "Not Found"}')

    def send(self, code, body, headers=None):
        self.send_response(code)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


class Updates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), GitHub)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.srv.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def setUp(self):
        updates._last.clear()
        GitHub.asked.clear()

    def test_versions(self):
        self.assertTrue(updates.newer("0.8.0", "0.7.0"))
        self.assertTrue(updates.newer("v0.10.0", "0.9.1"))
        self.assertFalse(updates.newer("0.7.0", "0.7.0"))
        self.assertFalse(updates.newer("0.6.2", "0.7.0"))
        self.assertTrue(updates.newer("0.8.0", "0.8.0-rc1"))
        self.assertFalse(updates.newer("0.8.0-rc1", "0.8.0"))
        self.assertIsNone(updates.newer("main", "0.7.0"))
        self.assertIsNone(updates.newer("0.8.0", "?"))

    def test_newer_release(self):
        d = updates.check("0.7.0", self.base + "/latest")
        self.assertTrue(d["ok"])
        self.assertEqual((d["installed"], d["latest"], d["newer"], d["command"]), ("0.7.0", "0.8.0", True, "./neo update"))
        self.assertEqual(d["notes"], RELEASE["body"])  # as text: the page puts it in with textContent
        self.assertEqual(d["url"], RELEASE["html_url"])
        path, agent, accept = GitHub.asked[0]
        self.assertEqual((path, agent, accept), ("/latest", updates.AGENT, "application/vnd.github+json"))

    def test_same_version(self):
        d = updates.check("0.8.0", self.base + "/latest")
        self.assertTrue(d["ok"])
        self.assertFalse(d["newer"])

    def test_clicks_within_a_minute_ask_once(self):
        t = time.time()
        updates.check("0.7.0", self.base + "/latest", now=t)
        d = updates.check("0.8.0", self.base + "/latest", now=t + 5)
        self.assertEqual(len(GitHub.asked), 1)
        self.assertTrue(d["remembered"])
        self.assertFalse(d["newer"])  # worked out again for this installed version
        updates.check("0.7.0", self.base + "/latest", now=t + updates.REMEMBER_S + 1)
        self.assertEqual(len(GitHub.asked), 2)

    def test_rate_limited(self):
        d = updates.check("0.7.0", self.base + "/limit")
        self.assertEqual((d["ok"], d["reason"]), (False, "rate_limited"))
        self.assertIn("resets at", d["message"])
        d = updates.check("0.7.0", self.base + "/retry")
        self.assertEqual(d["reason"], "rate_limited")
        self.assertIn("30 s", d["message"])
        self.assertEqual(updates.check("0.7.0", self.base + "/forbidden")["reason"], "error")
        self.assertEqual(len(GitHub.asked), 3)  # failures are not remembered: the next click asks again

    def test_offline(self):
        import socket
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()  # nothing listens there now
        d = updates.check("0.7.0", f"http://127.0.0.1:{port}/latest")
        self.assertEqual((d["ok"], d["reason"], d["installed"]), (False, "offline", "0.7.0"))
        d = updates.check("0.7.0", "http://neo-update-test.invalid/latest")  # no name service either
        self.assertEqual(d["reason"], "offline")

    def test_odd_answers(self):
        self.assertEqual(updates.check("0.7.0", self.base + "/none")["reason"], "not_found")
        self.assertEqual(updates.check("0.7.0", self.base + "/bad")["reason"], "error")
        self.assertEqual(updates.check("0.7.0", self.base + "/odd")["reason"], "error")

    def test_never_by_itself(self):
        """Nothing calls updates.check but the button's endpoint, and the server never runs ./neo update."""
        root = os.path.join(HERE, "..")
        calls = {}
        for name in os.listdir(root):
            if name.endswith(".py") and name != "updates.py":
                text = read(os.path.join(root, name))
                calls[name] = len(re.findall(r"updates\.check\(", text))
                self.assertNotRegex(text, r"['\"]update['\"]\s*\]", f"{name} runs ./neo update")
        self.assertEqual({k: v for k, v in calls.items() if v}, {"monitor.py": 1})
        mon = read(os.path.join(root, "monitor.py"))
        srv = read(os.path.join(root, "neo_server.py"))
        self.assertEqual(len(re.findall(r"update_check\(", mon)), 1)  # its definition
        self.assertEqual(len(re.findall(r"MON\.update_check\(", srv)), 1)  # in _neo_post only
        post = srv[srv.index("def _neo_post"):srv.index("def do_POST")]
        self.assertIn("MON.update_check()", post)


if __name__ == "__main__":
    unittest.main()
