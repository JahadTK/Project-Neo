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


class QuietLog(unittest.TestCase):
    """The web page's polls and /health are not logged when they succeed; everything else, and any failure, is."""

    def logged(self, command, path, code):
        h = S.Handler.__new__(S.Handler)
        h.command, h.path, h.requestline, lines = command, path, f"{command} {path} HTTP/1.1", []
        h.log_message = lambda fmt, *a: lines.append(fmt % a)
        h.log_request(code)
        return bool(lines)

    def test_quiet(self):
        self.assertFalse(self.logged("GET", "/health", 503))
        for path in ("/health", "/neo/stats?window=10&requests=8&graph=120", "/neo/log?n=300", "/neo/hardware/state", "/metrics"):
            self.assertFalse(self.logged("GET", path, 200), path)
            self.assertEqual(self.logged("GET", path, 500), path != "/health", path)
        for command, path in (("POST", "/v1/chat/completions"), ("GET", "/v1/models"), ("GET", "/"), ("POST", "/neo/settings"),
                              ("GET", "/neo/statsx"), ("POST", "/neo/stats")):
            self.assertTrue(self.logged(command, path, 200), path)


class Http(unittest.TestCase):
    """The real handler behind a real port."""

    @classmethod
    def setUpClass(cls):
        e = Engine(["Hel", "lo"])
        cls.p = [mock.patch.object(S, "ARGS", mock.Mock(loop_guard="off", loop_escalate=0, api_key="right-key", alias="neo", reasoning_effort="off",
                                                         ctx=4096)),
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
        # OpenRouter's fields: reasoning, tools, pictures (off here: no projector), structured output
        for k in ("reasoning", "include_reasoning", "reasoning_effort", "tools", "tool_choice", "response_format", "logprobs"):
            self.assertIn(k, m["supported_parameters"])
        self.assertEqual((m["reasoning"]["efforts"], m["reasoning"]["default_effort"]), (["none", "low", "high", "xhigh"], "none"))
        self.assertEqual((m["architecture"]["input_modalities"], m["architecture"]["modality"]), (["text"], "text->text"))
        self.assertEqual(m["top_provider"]["context_length"], 4096)
        self.assertEqual(m["capabilities"], {"vision": False, "tool_calling": True, "reasoning": True, "structured_outputs": True})
        with mock.patch.object(S, "VISION", object()):
            m = self.ask("/v1/models")[1]["data"][0]
            self.assertEqual((m["architecture"]["input_modalities"], m["capabilities"]["vision"]), (["text", "image"], True))
            a = self.ask("/v1/models", **{"anthropic-version": "2023-06-01"})[1]["data"][0]
            self.assertTrue(a["capabilities"]["image_input"]["supported"])
        a = self.ask("/v1/models/neo", **{"anthropic-version": "2023-06-01"})[1]
        c = a["capabilities"]
        self.assertEqual((c["image_input"]["supported"], c["thinking"]["types"]["adaptive"]["supported"], c["tool_use"]["supported"]),
                         (False, True, True))
        self.assertTrue(all(c["effort"][e]["supported"] for e in ("low", "medium", "high", "xhigh", "max")))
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


class OpenRouterReasoning(unittest.TestCase):
    """reasoning: {effort | enabled | exclude} and include_reasoning, as OpenRouter's clients send them."""

    def test_hide(self):
        self.assertTrue(S.hide_reasoning({"include_reasoning": False}))
        self.assertTrue(S.hide_reasoning({"reasoning": {"exclude": True}}))
        self.assertFalse(S.hide_reasoning({"reasoning": {"effort": "high"}}))
        self.assertFalse(S.hide_reasoning({}))

    def test_checked(self):
        for p in ({"reasoning": "high"}, {"include_reasoning": "no"}):
            with self.assertRaises(S.RequestError):
                S.check_fields(p)


def no_load(*a, **k):
    raise AssertionError("nothing may load a card by itself")


class NoModel(unittest.TestCase):
    """load_at_start = off: the server listens with no card; every API answers 503 in its own shape, and nothing loads."""

    @classmethod
    def setUpClass(cls):
        cls.pool = pool.Pool([], "store")
        cls.p = [mock.patch.object(S, "ARGS", mock.Mock(loop_guard="off", loop_escalate=0, api_key="", alias="neo", reasoning_effort="off",
                                                         ctx=8192, idle_unload=0, load_on_request="off", after_unload="wait")),
                 mock.patch.object(S, "POOL", cls.pool), mock.patch.object(S, "MON", None), mock.patch.object(S, "EMPTY_OK", True),
                 mock.patch.object(S, "add_card", no_load),
                 mock.patch.dict(S.CARDS, {}, clear=True)]
        for p in cls.p:
            p.start()
        cls.s = S.Server(("127.0.0.1", 0), S.Handler)
        threading.Thread(target=cls.s.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.s.shutdown()
        cls.s.server_close()
        for p in reversed(cls.p):
            p.stop()

    def ask(self, path, body=None, **head):
        c = http.client.HTTPConnection("127.0.0.1", self.s.server_address[1], timeout=20)
        c.request("POST" if body is not None else "GET", path, None if body is None else json.dumps(body), head)
        r = c.getresponse()
        d = json.loads(r.read())
        c.close()
        return r.status, d

    def test_health(self):
        self.assertEqual(self.ask("/health"), (503, {"status": "empty", "loaded": False}))
        with mock.patch.dict(S.CARDS, {0: {"state": "loading", "since": time.time()}}):  # ./neo load or the page's Load button
            self.assertEqual(self.ask("/health"), (503, {"status": "loading", "loaded": False}))

    def test_openai(self):
        chat = {"messages": [{"role": "user", "content": "hi"}]}
        for path, body in (("/v1/chat/completions", chat), ("/v1/chat/completions", dict(chat, stream=True)), ("/v1/completions", {"prompt": "hi"}),
                           ("/v1/responses", {"input": "hi"}), ("/v1/responses", {"input": "hi", "stream": True}),
                           ("/v1/responses/input_tokens", {"input": "hi"}), ("/stats", None)):
            st, d = self.ask(path, body)
            self.assertEqual((st, d["error"]["type"], d["error"]["code"]), (503, "server_error", "model_not_loaded"), path)
            self.assertIn("No model is loaded", d["error"]["message"])
            self.assertIn("./neo load", d["error"]["message"])

    def test_anthropic(self):
        m = {"model": "neo", "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}]}
        for path, body in (("/v1/messages", m), ("/v1/messages", dict(m, stream=True)), ("/v1/messages/count_tokens", m)):
            st, d = self.ask(path, body, **{"anthropic-version": "2023-06-01"})
            self.assertEqual((st, d["type"], d["error"]["type"]), (503, "error", "api_error"), path)
            self.assertIn("No model is loaded", d["error"]["message"])

    def test_models_are_listed(self):
        """The name and the context's length come from the settings, not from a card."""
        st, d = self.ask("/v1/models")
        self.assertEqual((st, d["data"][0]["id"], d["data"][0]["context_length"]), (200, "neo", 8192))
        self.assertEqual(self.ask("/v1/models", **{"anthropic-version": "2023-06-01"})[0], 200)

    def test_loaded_and_taken_off_again(self):
        w = pool.Worker(0, 0, Engine(["Hel", "lo"]))
        self.pool.add(w)
        try:
            self.assertEqual(self.ask("/health")[1]["status"], "ok")
            self.assertFalse(S.empty())
        finally:
            with self.assertRaises(ValueError):  # a server that started with a card keeps one
                pool.Pool([w]).remove(w)
            self.assertEqual(self.pool.remove(w, last=True), (0, 0))
        self.assertEqual(self.ask("/health")[1]["status"], "empty")

    def test_unloaded_for_being_idle(self):
        """The timer takes the card off, says so to every request, and forgets it with the next load."""
        w = pool.Worker(0, 0, Engine(["Hel", "lo"]))
        chat = {"messages": [{"role": "user", "content": "hi"}]}
        with mock.patch.object(S, "IDLE_OFF", None), mock.patch.object(S, "EMPTY_OK", False), mock.patch.object(S, "_remember_cards", lambda: None):
            self.assertFalse(S.idle_check())  # off
            self.assertFalse(S.may_empty())
            S.set_idle_unload(0.001)  # 0.06 s
            self.assertTrue(S.may_empty())
            self.assertFalse(S.idle_check())  # no card
            self.pool.add(w)
            self.assertFalse(S.idle_check())  # just loaded
            with mock.patch.dict(S.CARDS, {1: {"state": "loading", "since": time.time()}}):
                time.sleep(0.1)
                self.assertFalse(S.idle_check())
            for _ in range(3):  # not requests
                self.ask("/health")
            self.assertTrue(S.idle_check())
            self.assertEqual(self.pool.workers, [])
            S.set_idle_unload(0)
            self.assertEqual(self.ask("/health"), (503, {"status": "empty", "loaded": False, "idle_unloaded": True}))
            st, d = self.ask("/v1/chat/completions", chat)
            self.assertEqual((st, d["error"]["code"]), (503, "model_not_loaded"))
            self.assertIn("without requests (idle_unload)", d["error"]["message"])

    def test_load_on_request(self):
        """A request loads the model once; looking does not; unloading by hand pauses it; a failure is told at once and not repeated."""
        chat = {"messages": [{"role": "user", "content": "hi"}]}
        asked = []

        def add(gpu, wait=False, remember=True, locked=False):
            asked.append(gpu)
            raise S.EngineError("out of VRAM")
        with mock.patch.object(S, "add_card", add), mock.patch.object(S, "PAUSED", False), mock.patch.object(S, "free_p100", lambda: 1), \
                mock.patch.object(S, "WAKE_FAILED", [0.0, ""]), mock.patch.object(S, "TOK", mock.Mock()):
            S.TOK.encode.return_value = mock.Mock(ids=[1, 2, 3])
            try:
                S.set_load_on_request("first")
                self.assertEqual(self.ask("/health"), (503, {"status": "empty", "loaded": False, "load_on_request": "first"}))
                for path in ("/health", "/v1/models", "/stats"):
                    self.ask(path)
                self.assertEqual(asked, [])
                st, d = self.ask("/v1/completions", {"prompt": "hi"})
                self.assertEqual((st, d["error"]["code"], asked), (503, "model_not_loaded", [1]))
                self.assertIn("out of VRAM", d["error"]["message"])
                self.assertIn("out of VRAM", self.ask("/v1/chat/completions", chat)[1]["error"]["message"])
                self.assertEqual(asked, [1])  # not again at once
                S.set_load_on_request("2")
                with mock.patch.object(S, "PAUSED", True):
                    self.assertEqual(self.ask("/health")[1]["load_on_request"], "paused")
                    msg = self.ask("/v1/chat/completions", chat)[1]["error"]["message"]
                    self.assertIn("unloaded by hand", msg)
                    self.assertIn("after_unload load", msg)
                self.assertEqual(asked, [1])
                S.set_load_on_request("first")
                with mock.patch.object(S, "free_p100", lambda: None):
                    self.assertIn("no P100 is free", self.ask("/v1/chat/completions", chat)[1]["error"]["message"])
                self.assertEqual(asked, [1])
            finally:
                S.set_load_on_request("off")
                S.ARGS.load_on_request = "off"

    def test_after_unload(self):
        """wait: an unload by hand pauses loading on request; load: it does not; switching to load ends a pause."""
        new = lambda: pool.Worker(0, 0, Engine(["x"]))  # a worker that was taken out stays marked busy
        with mock.patch.object(S, "PAUSED", False), mock.patch.object(S, "_remember_cards", lambda: None), mock.patch.object(S, "EMPTY_OK", True):
            for how, paused in (("wait", True), ("load", False)):
                S.set_after_unload(how)
                self.pool.add(new())
                S.remove_card(0, wait=True, by_hand=True)
                self.assertEqual(S.PAUSED, paused, how)
            S.set_after_unload("wait")
            self.pool.add(new())
            S.remove_card(0, wait=True, by_hand=True)
            self.assertTrue(S.PAUSED)
            S.set_after_unload("load")
            self.assertFalse(S.PAUSED)
            S.set_after_unload("wait")

    def test_a_request_waiting_when_the_last_card_goes(self):
        w = pool.Worker(0, 0, Engine(["x"]))
        p = pool.Pool([w], "store")
        got = []
        with p.turn("a", None):
            t = threading.Thread(target=lambda: got.append(self.assertRaises(serving.Stopping, lambda: p.turn("b", None).__enter__())))
            t.start()
            time.sleep(0.3)
            threading.Thread(target=p.remove, args=(w,), kwargs={"last": True}, daemon=True).start()
            time.sleep(0.3)
        t.join(5)
        self.assertFalse(t.is_alive())
        self.assertEqual(p.workers, [])


if __name__ == "__main__":
    unittest.main()
