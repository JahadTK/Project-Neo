"""The web page's figures for each conversation slot (offline: no card, no model).

    python3 server/tests/test_monitor.py
"""
import os
import sys
import time
import types
import unittest
from unittest import mock

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), x) for x in ("..", os.path.join("..", "..", "setup"))]
import monitor  # noqa: E402


class Worker:
    index, gpu, slot = 0, 0, 1


class Records(unittest.TestCase):
    def req(self, n, seconds, read=0, read_s=1.0):
        r = monitor.Req(1, "c", read, 0)
        r.t_end = time.time()
        r.t_read = r.t_end - seconds
        r.t_start, r.n_gen, r.computed = r.t_read - read_s, n, read
        return r

    def test_a_short_burst_is_no_record(self):
        self.assertEqual((self.req(10, 0.02).steady(), self.req(100, 0.5).steady()), (0, 0))
        self.assertAlmostEqual(self.req(201, 2).steady(), 100, delta=1)

    def test_the_last_requests_progress(self):
        """A prompt as long as the one before: that one's progress, still there at the first look, is not this one's."""
        r = monitor.Req(1, "c", 19764, 0)
        r.phase, r.t_start = "reading", time.time() - 0.01
        r.progress((19764, 19764))
        self.assertIsNone(r.read_rate())
        r.t_start = time.time() - 2
        r.progress((0, 19764))
        r.progress((4096, 19764))
        self.assertAlmostEqual(r.read_rate(), 2048, delta=30)

    def test_read_together(self):
        """Prompts read at the same time add up; the time between two does not count."""
        self.assertEqual(monitor.read_total([(0, 2, 2000), (0, 2, 2000)]), 2000)
        self.assertEqual(monitor.read_total([(0, 2, 2000), (50, 51, 1000)]), 1000)
        self.assertEqual(monitor.read_total([(0, 4, 2000), (1, 2, 2000)]), 1000)
        self.assertIsNone(monitor.read_total([]))

    def test_the_last_total(self):
        """While something runs the total of now; then the last there was; one that came and went between two looks by its own speed."""
        m = monitor.Monitor.__new__(monitor.Monitor)
        m.known = {}
        t = time.time()
        look = lambda w=0, r=0, wo=None, ro=None: m.know([{"write": [w, wo], "read": [r, ro]}])
        look()
        self.assertEqual(m.known, {})
        m.know([{"write": [100, None], "read": [0, None]}, {"write": [60, None], "read": [900, None]}])  # two models
        self.assertEqual((m.known["write"]["rate"], m.known["read"]["rate"]), (160, 900))
        look(wo=(55, t - 30), ro=(700, t - 30))  # over, and it was seen while it ran
        self.assertEqual((m.known["write"]["rate"], m.known["read"]["rate"]), (160, 900))
        look(wo=(80, time.time() + 1))
        self.assertEqual((m.known["write"]["rate"], m.known["read"]["rate"]), (80, 900))

    def test_kept(self):
        """Over all models together; lower speeds change nothing; a restart does not either."""
        import front
        kept = {}
        with mock.patch.object(front.conf, "state", lambda n: dict(kept)), mock.patch.object(front.conf, "save_state", lambda n, v: kept.update(v)):
            m = types.SimpleNamespace(records=None, dirty=False, kept=0.0)
            front.Monitor.record(m, [{"write": 150, "read_spans": [(0, 1, 2100)]}, {"write": 80, "read_spans": [(0, 1, 900)]}])
            self.assertEqual({k: v["rate"] for k, v in kept.items()}, {"write": 230, "read": 3000})
            m = types.SimpleNamespace(records=None, dirty=False, kept=0.0)
            front.Monitor.record(m, [{"write": 100, "read_spans": [(0, 0.01, 100)]}])
            self.assertEqual((kept["write"]["rate"], kept["read"]["rate"]), (230, 3000))


class Memory(unittest.TestCase):
    def test_more_than_32_bits(self):
        """The memory for conversations reaches the engine whole: 21.6 GB is more than a plain int argument holds."""
        got = []
        lib = types.SimpleNamespace(L=types.SimpleNamespace(neo_store_budget=lambda *a: got.extend(a)))
        s = types.SimpleNamespace(POOL=types.SimpleNamespace(workers=[], store=0x7F0012345678), library=lambda: lib)
        monitor.Monitor.set_live(types.SimpleNamespace(s=s), {"park_gb": 21.6})
        self.assertEqual([x.value for x in got], [0x7F0012345678, 21600000000])


class Slots(unittest.TestCase):
    def setUp(self):
        with mock.patch.object(monitor.threading, "Thread"):  # no sampling
            self.m = monitor.Monitor(types.SimpleNamespace(POOL=None))
        self.gpu = monitor.phys(0)

    def req(self, n_prompt):
        r = self.m.begin("key", n_prompt)
        r.reading(Worker)
        return r

    def finish(self, r, computed, read_s, n_gen, write_s):
        r.writing(computed, 0.0, 0)
        r.t_read = r.t_start + read_s
        r.n_gen = n_gen
        now = r.t_read + write_s
        with mock.patch.object(monitor.time, "time", lambda: now):
            self.m.end(r, {"n_gen": n_gen, "finish": "stop", "timings": {}})

    def test_reading_speed_while_it_reads(self):
        r = self.req(10000)
        self.assertIsNone(r.read_rate())
        r.progress((3000, 10000))  # 3,000 tokens were reused
        self.assertIsNone(r.read_rate())
        r.progress((999, 5000))  # another prompt's progress: not this one's
        r.t_start -= 2.0
        r.progress((5048, 10000))
        self.assertAlmostEqual(r.read_rate(), 1024, delta=30)

    def test_speeds_known_last(self):
        self.finish(self.req(8000), 8000, 8.0, 101, 1.0)
        k = (self.gpu, 1)
        self.assertAlmostEqual(self.m.slot_last[k]["read"], 1000, delta=1)
        self.assertAlmostEqual(self.m.slot_last[k]["write"], 100, delta=1)
        self.finish(self.req(8050), 30, 0.5, 1, 0.1)  # a short read and a single token say nothing: the earlier speeds stay
        self.assertAlmostEqual(self.m.slot_last[k]["read"], 1000, delta=1)
        self.assertAlmostEqual(self.m.slot_last[k]["write"], 100, delta=1)
        self.assertEqual(self.m.slot_last[k]["context"], 8051)


class NoModel(unittest.TestCase):
    """A server started with load_at_start = off: no card has the model, every card is offered for loading."""

    def server(self, empty):
        import pool  # noqa: E402
        return types.SimpleNamespace(POOL=pool.Pool([], "store"), ready=lambda: False, empty=lambda: empty, EMPTY_OK=True,
                                     cards_state=lambda: [], add_card=lambda *a, **k: None, VISION=None,
                                     ARGS=types.SimpleNamespace(host="127.0.0.1", api_key="", model="m.gguf", slots=1, port=8094))

    def test_the_page_sees_it(self):
        with mock.patch.object(monitor.threading, "Thread"):
            m = monitor.Monitor(self.server(True))
        m.last = {"gpus": [{"index": 0, "name": "Tesla P100-PCIE-16GB", "mem_total": 16 << 30, "mem_used": 0, "util": 0}]}
        with mock.patch.object(m, "hardware_ok", lambda: False):
            d = m.stats({})
        self.assertEqual((d["ready"], d["empty"], d["can_empty"], d["cards"], d["live_cards"]), (False, True, True, [], True))
        self.assertEqual([(c["gpu"], c["loadable"]) for c in d["other_cards"]], [(0, True)])  # its Load button
        self.assertIsNone(d["server"]["context"])

    def test_loading_is_not_empty(self):
        with mock.patch.object(monitor.threading, "Thread"):
            m = monitor.Monitor(self.server(False))
        with mock.patch.object(m, "hardware_ok", lambda: False):
            self.assertFalse(m.stats({})["empty"])

    def test_the_setting_is_offered_and_needs_no_restart(self):
        self.assertIn("load_at_start", monitor.OFFERED)
        self.assertIn("load_at_start", monitor.LIVE)
        self.assertIn("idle_unload", monitor.OFFERED)
        self.assertIn("idle_unload", monitor.LIVE)
        self.assertIn("load_on_request", monitor.OFFERED)
        self.assertIn("load_on_request", monitor.LIVE)
        self.assertIn("after_unload", monitor.OFFERED)
        self.assertIn("after_unload", monitor.LIVE)
        self.assertIn("conversations_days", monitor.OFFERED)
        self.assertIn("conversations_days", monitor.LIVE)


if __name__ == "__main__":
    unittest.main()
