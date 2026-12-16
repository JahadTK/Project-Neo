"""The HTTP side without a card or a model: a stand-in engine writes given words, the real server code does the rest.

    python3 server/tests/test_http.py
"""
import contextlib
import http.client
import json
import os
import socket
import sys
import threading
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import neo_server as S  # noqa: E402
import pool  # noqa: E402
import serving  # noqa: E402


class Engine:
    """Writes the pieces it is given, one token each; 0 ends the answer."""
    n_ctx, can_logprobs, n_batch = 4096, False, 2048

    def __init__(self, pieces):
        self.L, self.h, self.left = mock.Mock(), 0, list(range(1, len(pieces) + 1)) + [0]

    @contextlib.contextmanager
    def serving(self):
        yield

    def prefill(self, *a):
        return self.left.pop(0), 5

    def step(self):
        return [self.left.pop(0)] if self.left else None

    def stats(self):
        return [0, 0, 0, 0]

    def __getattr__(self, name):
        return lambda *a: None


def answer(pieces, **p):
    """(the pieces on_text got, the result) of generate() for an answer of these pieces."""
    got = []
    w = pool.Worker(0, 0, Engine(pieces))
    tok = mock.Mock(decode=lambda ids, **k: "".join(pieces[i - 1] for i in ids))
    with mock.patch.object(S, "ARGS", mock.Mock(loop_guard="off", loop_escalate=0)), mock.patch.object(S, "TOK", tok), mock.patch.object(S, "EOG", {0}), \
            mock.patch.object(S, "VOCAB_N", 1000), mock.patch.dict(S.DEFAULTS, {"temp": 0.0, "top_p": 1.0, "top_k": 0}):
        r = S.generate([7] * 5, p, lambda kind, t: got.append(t) and None, None, w)
    return got, r


class StopStrings(unittest.TestCase):
    def test_not_a_letter_of_a_stop_string_is_given(self):
        got, r = answer(["Action: look", "up\n", "Obs", "erv", "ation", ": sunny", " day"], stop=["\nObservation:"])
        self.assertEqual(("".join(got), r["content"], r["finish"], r["stop_hit"]), ("Action: lookup", "Action: lookup", "stop", "\nObservation:"))

    def test_what_only_looked_like_one_is_given(self):
        got, r = answer(["a\n", "Obs", "idian", " rock", "\nOb"], stop=["\nObservation:", "zz"])
        self.assertEqual((r["content"], "".join(got), r["stop_hit"]), ("a\nObsidian rock\nOb",) * 2 + (None,))
        self.assertEqual(got[0], "a")  # the line break waits

    def test_the_first_of_several(self):
        self.assertEqual(answer(["one two", " three"], stop=["three", "two"])[1]["content"], "one ")

    def test_cut_off_by_max_tokens(self):
        self.assertEqual(answer(["x", " sto", "p"], stop=[" stop!"], max_tokens=2)[1]["content"], "x sto")

    def test_an_empty_one_stops_nothing(self):
        self.assertEqual(answer(["all ", "of it"], stop=[""])[1]["content"], "all of it")


class Conn:
    """A request's handler around a real connection whose other end reads only when it is told to."""
    request_version = "HTTP/1.1"
    close_connection = False

    def __init__(self, version="HTTP/1.1"):
        self.request_version, self.headers = version, []
        self.connection, self.other = socket.socketpair()
        self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
        self.connection.settimeout(5)
        self.wfile = self.connection.makefile("wb", buffering=0)
        self.wfile = mock.Mock(write=self.connection.sendall)

    def send_response(self, code):
        pass

    def send_header(self, k, v):
        self.headers.append((k, v))

    def end_headers(self):
        pass

    def read(self):
        out = b""
        self.other.settimeout(5)
        while not out.endswith(b"0\r\n\r\n"):
            d = self.other.recv(65536)
            if not d:
                break
            out += d
        return out


class SlowReaders(unittest.TestCase):
    def test_a_client_that_does_not_read_holds_nobody_up(self):
        h = Conn()
        c = serving.Client(h, True)
        t0, freed = time.time(), []

        def serve():
            with c:
                for i in range(3000):
                    c.send({"n": i, "text": "x" * 100})
                c.end()
                freed.append(time.time() - t0)
        t = threading.Thread(target=serve)
        t.start()
        time.sleep(0.8)
        self.assertTrue(freed and freed[0] < 0.7, freed)  # the answer is written, the card free, with 400 KB unread
        self.assertTrue(t.is_alive())
        got = h.read()
        t.join(5)
        self.assertFalse(t.is_alive())
        self.assertEqual(got.count(b'"text"'), 3000)
        self.assertIn(b"data: [DONE]", got[-40:])

    def test_a_client_that_goes_away(self):
        h = Conn()
        c, gone = serving.Client(h, True), threading.Event()
        c.on_gone = gone.set
        with self.assertRaises(serving.Gone):
            with c:
                h.other.close()
                for i in range(100000):
                    c.send({"n": i, "text": "x" * 100})
                    c.check()
        self.assertTrue(gone.wait(2))
        self.assertFalse(c.sender.is_alive())

    def test_http_1_0_gets_no_chunks(self):
        h = Conn("HTTP/1.0")
        with serving.Client(h, True) as c:
            c.send({"a": 1})
            c.end()
        h.connection.close()
        self.assertEqual(h.read(), b': connected\n\ndata: {"a": 1}\n\ndata: [DONE]\n\n')
        self.assertNotIn("Transfer-Encoding", dict(h.headers))
        self.assertTrue(h.close_connection)


class Http(unittest.TestCase):
    """The real handler behind a real port."""

    @classmethod
    def setUpClass(cls):
        e = Engine(["Hel", "lo"])
        cls.p = [mock.patch.object(S, "ARGS", mock.Mock(loop_guard="off", loop_escalate=0, api_key="right-key", alias="neo", reasoning_effort="off")),
                 mock.patch.object(S, "POOL", pool.Pool([pool.Worker(0, 0, e)])), mock.patch.object(S, "MON", None)]
        for p in cls.p:
            p.start()
        cls.s = S.Server(("127.0.0.1", 0), S.Handler)
        threading.Thread(target=cls.s.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.s.shutdown()
        cls.s.server_close()
        for p in cls.p:
            p.stop()

    def ask(self, path, body=None, key="right-key", **head):
        c = http.client.HTTPConnection("127.0.0.1", self.s.server_address[1], timeout=20)
        c.request("POST" if body is not None else "GET", path, body, {"Authorization": "Bearer " + key, **head})
        r = c.getresponse()
        d = json.loads(r.read())
        c.close()
        return r.status, d

    def test_a_wrong_key_with_a_long_conversation(self):
        st, d = self.ask("/v1/chat/completions", b"x" * 5_000_000, "wrong")
        self.assertEqual((st, d["error"]["code"]), (401, "invalid_api_key"))

    def test_models(self):
        st, d = self.ask("/v1/models")
        m = d["data"][0]
        self.assertEqual((st, m["id"], m["context_length"], m["max_model_len"]), (200, "neo", 4096, 4096))
        self.assertEqual(self.ask("/v1/models/neo"), (200, m))
        self.assertEqual(self.ask("/v1/models/other")[0], 404)

    def test_values_that_cannot_work(self):
        for k, v in (("max_tokens", 0), ("max_completion_tokens", 0), ("reasoning_effort", ["low"]), ("chat_template_kwargs", "x"), ("stream_options", "x"),
                     ("stream", "false")):
            st, d = self.ask("/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": "x"}], k: v}))
            self.assertEqual((st, d["error"]["type"]), (400, "invalid_request_error"), k)
            self.assertIn(k, d["error"]["message"])

    def test_a_prompt_that_does_not_fit(self):
        with self.assertRaises(S.RequestError) as e:
            S.check_length([1] * 5000, 4096)
        self.assertEqual(e.exception.code, "context_length_exceeded")
        self.assertIn("maximum context length is 4075 tokens", str(e.exception))


if __name__ == "__main__":
    unittest.main()
