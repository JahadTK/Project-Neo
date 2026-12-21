"""The web page's figures for each conversation slot (offline: no card, no model).

    python3 server/tests/test_monitor.py
"""
import os
import sys
import time
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import monitor  # noqa: E402


class Worker:
    index, gpu, slot = 0, 0, 1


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


if __name__ == "__main__":
    unittest.main()
