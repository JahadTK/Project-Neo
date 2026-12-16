"""How the server ends (offline: no card, no model): the first SIGTERM stores the conversations, also after a restart from the
web page has closed the pool; a second one ends the process at once.

    python3 server/tests/test_stop.py
"""
import contextlib
import io
import os
import signal
import socket
import sys
import threading
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import anthropic_api  # noqa: E402
import neo_server as S  # noqa: E402
import pool  # noqa: E402
import responses_api  # noqa: E402
import serving  # noqa: E402


class Pool:
    def __init__(self, closed):
        self.closed = closed


class Stop(unittest.TestCase):
    def signals(self, pool, n):
        """n times SIGTERM with this pool: (times stored, exit codes)."""
        handlers, stored, ended, done = {}, [], [], threading.Event()

        def store(grace):
            stored.append(grace)
            done.set()
        with mock.patch.object(S.signal, "signal", handlers.__setitem__), mock.patch.object(S, "stop_and_store", store), \
                mock.patch.object(S.os, "_exit", ended.append), mock.patch.object(S, "POOL", pool):
            S.stopper(8.0)
            for _ in range(n):
                handlers[signal.SIGTERM](signal.SIGTERM, None)
                if pool is not None:
                    self.assertTrue(done.wait(5))
        return len(stored), ended

    def test_first_signal_stores(self):
        self.assertEqual(self.signals(Pool(False), 1), (1, []))

    def test_after_a_restart_from_the_page(self):
        self.assertEqual(self.signals(Pool(True), 1), (1, []))

    def test_second_signal_ends_at_once(self):
        stored, ended = self.signals(Pool(False), 2)
        self.assertEqual(ended[:1], [0])

    def test_before_the_model_is_loaded(self):
        stored, ended = self.signals(None, 1)
        self.assertEqual(ended[:1], [0])


class Engine:
    """A card's engine: prefill and step take as long as they are told; store_all while one runs would be the crash."""
    n_ctx, can_logprobs = 4096, False

    def __init__(self, step=0.01, read=0.0, stuck=None):
        self.t, self.read, self.stuck, self.off = step, read, stuck, False
        self.running, self.stored_at, self.crash = False, None, False
        self.L, self.h = mock.Mock(), 0

    def cancel(self, on):
        self.off = on

    def _work(self, sec):
        self.running = True
        end = time.time() + sec
        while time.time() < end and not (self.off and sec == self.read):
            time.sleep(0.002)
        if self.stuck:
            self.stuck.wait(30)
        self.running = False

    def prefill(self, *a):
        self._work(self.read)
        return (-3, 0) if self.off else (1, 5)

    def step(self):
        self._work(self.t)
        return [1]

    def store_all(self):
        self.crash |= self.running
        self.stored_at = time.time()

    def stored(self):
        return {"stored": 0}

    def stats(self):
        return [0, 0, 0, 0]

    @contextlib.contextmanager
    def serving(self):
        yield

    def __getattr__(self, name):  # set_device, request, loop_config, constrain, ...
        return lambda *a: None


class Conn:
    """The handler of a request, as serving.Client uses it."""

    def __init__(self):
        self.out = self.wfile = io.BytesIO()
        self.connection, self.other = socket.socketpair()
        for n in ("send_response", "send_header", "end_headers"):
            setattr(self, n, lambda *a: None)


class EndAnswers(unittest.TestCase):
    """Answers that run when the grace is over are cut off before anything is stored."""

    def serve(self, engines, kind=serving.Client, stream=True, slots=1, grace=0.1, limit=0.5, n=None):
        """Runs one request on each engine, stops, and returns (what each client saw, seconds, what was raised)."""
        ws = [pool.Worker(i, i // slots, e, slot=i % slots) for i, e in enumerate(engines)]
        p, conns, raised, ended = pool.Pool(ws, store=object()), [], [], []
        for w in ws:
            w.engine.holds = lambda ids, idle: (0, False)
        S.STOPPING.clear()
        args = mock.Mock(loop_guard="off", loop_escalate=0)
        real = S.end_answers
        with mock.patch.object(S, "POOL", p), mock.patch.object(S, "VOCAB_N", 1000), mock.patch.object(S, "ARGS", args), mock.patch.object(S, "TOK", mock.Mock(decode=lambda ids, **k: "x" * len(ids))), \
                mock.patch.dict(S.DEFAULTS, {"temp": 0.0, "top_p": 1.0, "top_k": 0}), mock.patch.object(S.os, "_exit", ended.append), \
                mock.patch.object(S, "end_answers", lambda: real(limit)):
            def one(i):
                c = Conn()
                conns.append(c)
                client = kind(c, stream)
                if kind is responses_api.Client:
                    responses_api.Events({"id": "resp_1", "status": "in_progress", "output": []}, {}, False, client)
                try:
                    with client, p.turn(f"k{i}", client, [i] * 20) as w:
                        S.generate([i] * 20, {}, lambda k, t: None, client, w)
                except BaseException as e:  # noqa
                    raised.append(e)
            ts = [threading.Thread(target=one, args=(i,), daemon=True) for i in range(n or len(engines))]
            for t in ts:
                t.start()
            time.sleep(0.15)
            t0 = time.time()
            S.stop_and_store(grace)
            took = time.time() - t0
            for t in ts:
                t.join(1)
        S.STOPPING.clear()
        self.assertEqual(ended, [0])
        return [c.out.getvalue() for c in conns], took, raised

    def test_every_slot_of_every_card(self):
        es = [Engine() for _ in range(4)]
        out, took, raised = self.serve(es, slots=2)
        self.assertTrue(all(e.stored_at and not e.crash for e in es))
        self.assertLess(took, 0.5)
        self.assertEqual([type(e) for e in raised], [serving.Stopping] * 4)

    def test_a_prompt_being_read(self):
        e = Engine(read=20)
        _, took, raised = self.serve([e])
        self.assertTrue(e.stored_at and not e.crash)
        self.assertLess(took, 1)

    def test_a_step_that_does_not_return(self):
        hang = threading.Event()
        es = [Engine(), Engine(stuck=hang)]
        _, took, _ = self.serve(es)
        hang.set()
        self.assertTrue(es[0].stored_at and not es[0].crash)
        self.assertIsNone(es[1].stored_at)
        self.assertLess(took, 4)

    def test_the_stream_says_so(self):
        out, _, _ = self.serve([Engine()])
        self.assertIn(b'"code": "stopping"', out[0])
        self.assertTrue(out[0].endswith(b"data: [DONE]\n\n\r\n0\r\n\r\n"))
        out, _, _ = self.serve([Engine()], anthropic_api.Client)
        self.assertIn(b"event: error\n", out[0])
        self.assertIn(b'"overloaded_error"', out[0])
        self.assertTrue(out[0].endswith(b"\r\n0\r\n\r\n"))

        out, _, _ = self.serve([Engine()], responses_api.Client)
        self.assertIn(b"event: response.failed\n", out[0])
        self.assertIn(b'"status": "failed"', out[0])
        self.assertTrue(out[0].endswith(b"\r\n0\r\n\r\n"))

    def test_a_request_that_waits(self):
        out, _, raised = self.serve([Engine()], n=2)
        self.assertEqual([type(e) for e in raised], [serving.Stopping] * 2)
        self.assertTrue(all(b"stopping" in x for x in out))

    def test_not_streamed_writes_nothing_itself(self):
        out, _, raised = self.serve([Engine()], stream=False)
        self.assertEqual((out, type(raised[0])), ([b""], serving.Stopping))  # do_POST answers 503


if __name__ == "__main__":
    unittest.main()
