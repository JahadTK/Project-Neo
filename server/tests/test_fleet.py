"""fleet.py without a card: what goes where, what makes room, who answers. Models "load" at once, in stand-ins for their processes.

    python3 server/tests/test_fleet.py
"""
import os
import sys
import threading
import time
import types
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "..", "setup")]
import fleet  # noqa: E402
from neolib import conf, models, proc, system  # noqa: E402
from neolib.ui import Stop  # noqa: E402


class Fake:
    """A model's process that is ready at once (hold: not before it is let go)."""
    hold = None
    fails = {}

    def __init__(self, key, view, cmd, env, api_key=None, waits=False):
        self.key, self.view, self.name, self.cards, self.env, self.waits = key, view, view["alias"], view["gpus"], env, waits
        self.t0, self.ready_at, self.error, self.ending, self.working, self.used, self.calls, self.gone = time.time(), None, "", False, 0, time.time(), [], False

    def start(self):
        self.error = self.fails.get(self.key, "")

    def state(self):
        if self.ending:
            return "unloading"
        if self.error:
            return "failed"
        if self.hold is not None and not self.hold.is_set():
            return "loading"
        self.ready_at = self.ready_at or time.time()
        return "ready"

    def alive(self):
        return not self.gone

    def stop(self, keep=True):
        self.ending = True

    def finished(self, seconds=0):
        self.gone = True

    def call(self, path, body=None, timeout=0):
        self.calls.append((path, body))
        if path == "/neo/cards":
            g = str(body["gpu"])
            self.now = [u for u in getattr(self, "now", self.cards.split(",")) if u.split("+")[0] != g] + ([g if body.get("second") is None else f"{g}+{body['second']}"] if body["action"] == "load" else [])
        return 200, {"cards": [{"gpu": int(u.split("+")[0]), "state": "ready"} for u in getattr(self, "now", self.cards.split(","))]}


class Loads(unittest.TestCase):
    def fleet(self, cards=3, small=(), foreign=(), there=conf.MODELS, **settings):
        c = {k: v[0] for k, v in {**conf.KEYS, **conf.OF_MODELS}.items()}
        c.update({f"{m}.model": f"/m/{m}.gguf" for m in there}, **settings)
        self.c = c
        smi = [{"index": g, "name": "Tesla P100-PCIE-16GB", "total": 12288 if g in small else 16384, "free": 300 if g in foreign else 12190 if g in small else 16270,
                "small": g in small, "p100": True} for g in range(cards)]
        Fake.hold, Fake.fails = None, {}
        for p in (mock.patch.object(conf, "load", lambda quiet=False: dict(self.c)), mock.patch.object(conf, "save", self.save), mock.patch.object(system, "smi", lambda: (smi, "")),
                  mock.patch.object(system, "_SMALL", frozenset(small)), mock.patch.object(system, "_KNOWN", smi), mock.patch.object(proc, "need", lambda c, d=None: {"path": "x"}),
                  mock.patch.object(proc, "card", lambda ds: []), mock.patch.object(proc, "worker", lambda d, lib, others=(), wait=False: (["x"], {"NEO_INDEX_BITS": "16"})),
                  mock.patch.object(models, "status", lambda d: {"missing": []}), mock.patch.object(system, "ram", lambda: (90 * 10 ** 9, 80 * 10 ** 9)),
                  mock.patch.object(fleet.worker, "Worker", Fake), mock.patch.object(fleet, "say", lambda t: None), mock.patch.object(fleet.S, "MON", None),
                  mock.patch.object(fleet.S, "ARGS", types.SimpleNamespace(api_key="", idle_unload="0", load_on_request=c["load_on_request"], after_unload=c["after_unload"]))):
            p.start()
            self.addCleanup(p.stop)
        self.f = fleet.Fleet("lib.so")
        return self.f

    def save(self, c):
        self.c = {k: c[k] for k in self.c}

    def settle(self):
        end = time.time() + 10
        while time.time() < end and (self.f.going or any(self.f.leaving.values()) or self.f.one.locked() or any(w.ending or w.state() == "loading" for w in self.f.up.values())):
            time.sleep(0.02)
        self.assertLess(time.time(), end, "it does not settle")
        return {m: w.cards for m, w in self.f.up.items()}

    def put(self, *a, **k):
        r = self.f.load(*a, **k)
        self.settle()
        return r

    def test_beside_each_other(self):
        self.fleet()
        self.assertEqual(self.put("ista", "0")["cards"], "0")
        self.put("q4", "1+2", {"context": "262144", "slots": "2"})
        self.assertEqual(self.settle(), {"ista": "0", "q4": "1+2"})
        self.assertEqual((self.c["loaded"], self.c["q4.context"], self.c["q4.slots"], self.c["ista.context"]), ("ista:0 q4:1+2", "262144", "2", ""))
        self.assertTrue(self.f.load("q4", "1+2")["already"])
        self.assertEqual({x["key"]: (x["state"], x["cards"], x["context"]) for x in self.f.library()}["q4"], ("ready", "1+2", 262144))
        self.assertEqual([x["model"] for x in self.f.cards()], ["ista", "q4", "q4"])

    def test_what_is_in_the_way(self):
        """Nothing is unloaded without a word; with switch only what overlaps goes."""
        self.fleet()
        self.put("ista", "0,1")
        with self.assertRaises(fleet.No) as e:
            self.f.load("q4", "1+2")
        self.assertEqual((e.exception.more["switch"], e.exception.more["off"]), (True, {"ista": "1"}))
        self.assertEqual(self.settle(), {"ista": "0,1"})
        self.put("q4", "1+2", switch=True)
        self.assertEqual(self.settle(), {"ista": "0", "q4": "1+2"})  # its copy on card 0 goes on
        self.put("iq2s", "0", switch=True)
        self.assertEqual(self.settle(), {"q4": "1+2", "iq2s": "0"})
        self.assertEqual(self.c["loaded"], "q4:1+2 iq2s:0")

    def test_the_same_model_otherwise(self):
        """More cards join; other cards for a pair, or another context, mean a new start, after a question."""
        self.fleet()
        self.put("ista", "0")
        self.assertEqual(self.put("ista", "2")["cards"], "0,2")
        self.assertEqual(self.settle(), {"ista": "0,2"})
        for cards, opt in (("0+1", None), ("0,2", {"context": "131072"})):
            with self.assertRaises(fleet.No) as e:
                self.f.load("ista", cards, opt)
            self.assertTrue(e.exception.more["again"], cards)
        self.put("ista", "0+1", switch=True)
        self.assertEqual((self.settle(), self.c["loaded"]), ({"ista": "0+1"}, "ista:0+1"))

    def test_proposed_cards(self):
        for kw, m, want in (({}, "ista", "0"), ({}, "q4", "0+1"), ({"cards": 1}, "q4", "0"), ({"cards": 2, "small": (0,)}, "q4", "1"), ({"small": (0,)}, "q4", "1+2"), ({"foreign": (0,)}, "ista", "1"),
                            ({"foreign": (0,)}, "q4", "1+2"), ({"q4.cards": "0+2"}, "q4", "0+2"), ({"q4.cards": "0+2", "foreign": (2,)}, "q4", "0+1"), ({"cards": 4}, "q4", "0+1")):
            f = self.fleet(**kw)
            self.assertEqual(f.propose(m), want, (kw, m))
        for kw, m in (({"cards": 0}, "ista"), ({"foreign": (0, 1, 2)}, "ista"), ({"small": (0, 1, 2)}, "q4")):
            self.assertRaises(fleet.No, self.fleet(**kw).propose, m)
        self.fleet()
        self.put("ista")
        self.assertEqual(self.f.propose("q4"), "1+2")  # beside what is there

    def test_refused(self):
        f = self.fleet(foreign=(1,), small=(2,), there=("ista", "q4"))
        for m, cards in (("x", "0"), ("ista", "7"), ("ista", "1"), ("swift", "0")):
            self.assertRaises(fleet.No, f.load, m, cards)
        for m, cards in (("q4", "0+2"), ("q4", "2")):
            self.assertRaises(Stop, f.load, m, cards)
        self.assertRaises(ValueError, f.load, "ista", "0+0")
        self.assertRaises(fleet.No, f.load, "ista", "0", {"context": "3M"})
        self.assertEqual((f.up, self.c["loaded"]), ({}, ""))

    def test_a_load_that_fails(self):
        f = self.fleet()
        self.put("ista", "0")
        Fake.fails = {"q4": "not enough VRAM"}
        self.put("q4", "1+2")
        self.assertEqual(({x["key"]: (x["state"], x["error"]) for x in f.library()}["q4"], self.settle(), self.c["loaded"]), (("failed", "not enough VRAM"), {"ista": "0"}, "ista:0"))
        Fake.fails = {}
        self.put("q4", "1+2")
        self.assertEqual(self.settle(), {"ista": "0", "q4": "1+2"})

    def test_unload(self):
        f = self.fleet()
        self.put("ista", "0")
        self.put("q4", "1+2")
        f.up["ista"].working = 1  # an answer is being written
        w = f.up["ista"]
        f.unload("ista")
        time.sleep(0.3)
        self.assertEqual((w.state(), w.gone, "ista" in f.up), ("unloading", False, True))
        w.working = 0
        self.assertEqual((self.settle(), self.c["loaded"]), ({"q4": "1+2"}, "q4:1+2"))
        f.unload("q4")
        self.assertEqual((self.settle(), self.c["loaded"]), ({}, "q4:1+2"))  # the last one: ./neo load brings it back
        self.assertRaises(fleet.No, f.unload, "q4")

    def test_one_copy_off(self):
        """A copy goes, the others stay; the last one is the whole model."""
        f = self.fleet()
        self.put("q4", "0,1,2")
        w = f.up["q4"]
        f.unload("q4", cards="2")
        self.assertEqual((self.settle(), self.c["loaded"], w.ending, f.up["q4"] is w), ({"q4": "0,1"}, "q4:0,1", False, True))
        self.assertRaises(fleet.No, f.unload, "q4", cards="2")
        self.assertIn("0,1", self.f.library()[-1]["cards"])
        f.unload("q4", cards="0,1")
        self.assertEqual(self.settle(), {})
        self.put("ista", "0")
        f.unload("ista", cards="0")
        self.assertEqual(self.settle(), {})

    def test_memory_is_shared(self):
        self.fleet(conversations_ram="20")
        self.put("ista", "0")
        self.assertEqual(self.f.up["ista"].env["NEO_PARK_GB"], "20.0")
        self.put("iq2s", "1")
        time.sleep(0.1)
        self.assertEqual((self.f.up["iq2s"].env["NEO_PARK_GB"], [b for p, b in self.f.up["ista"].calls if p == "/neo/live"]), ("10.0", [{"park_gb": 10.0}]))
        self.f.unload("iq2s")
        self.settle()
        time.sleep(0.1)
        self.assertEqual(self.f.up["ista"].calls[-1], ("/neo/live", {"park_gb": 20.0}))


class Requests(Loads):
    """Which model a request goes to, and what it may load. (The tests of Loads run once: see load_tests.)"""

    def code(self, name):
        with self.assertRaises(fleet.No) as e:
            self.f.route(name)
        return e.exception.code, str(e.exception)

    def test_names(self):
        f = self.fleet(there=("ista", "q4", "iq2s"), **{"iq2s.alias": "tiny"})
        self.assertEqual(self.code("gpt-4")[0], 503)
        self.put("q4", "1+2")
        self.put("ista", "0")
        for name, want in ((conf.NAMES["ista"], "ista"), (conf.NAMES["q4"].upper(), "q4"), ("q4", "q4"), ("gpt-4", "q4"), (None, "q4"), ("", "q4"), (7, "q4")):
            self.assertEqual(f.route(name).key, want, name)
        code, says = self.code("tiny")  # known, but not loaded: never answered by another model
        self.assertEqual((code, "tiny is not loaded" in says, conf.NAMES["q4"] in says), (503, True, True), says)
        self.assertEqual(self.code(conf.NAMES["swift"])[0], 404)
        self.assertEqual([d["variant"] for d in f.listed()], ["q4", "ista", "iq2s"])  # the loaded ones first, then what else is on this computer

    def test_load_on_request(self):
        f = self.fleet(load_on_request="last", **{"q4.cards": "1+2", "ista.cards": "0"})
        self.assertEqual({d["variant"] for d in f.listed()}, set(conf.MODELS))
        w = f.route(conf.NAMES["q4"])
        self.assertEqual((w.cards, w.waits, f.route("q4") is w), ("1+2", True, True))
        self.assertEqual(f.route("ista").cards, "0")
        self.c["iq2s.cards"] = "2"
        self.assertIn("in use", self.code("iq2s")[1])  # a request never takes a card from another model
        self.assertEqual(self.c["loaded"], "")  # and is not what the next start loads

    def test_load_on_free_cards(self):
        f = self.fleet(load_on_request="first", foreign=(0,), cards=4)
        self.assertEqual((f.route("q4").cards, f.route("ista").cards), ("1+2", "3"))
        self.assertIn("no P100 is free", self.code("iq2s")[1])

    def test_after_unload(self):
        for how, comes in (("wait", False), ("load", True)):
            f = self.fleet(load_on_request="last", after_unload=how)
            self.put("ista", "0")
            f.unload("ista")
            self.settle()
            if comes:
                self.assertEqual(f.route("ista").cards, "0")
            else:
                self.assertIn("unloaded by hand", self.code("ista")[1])

    def test_idle(self):
        """Only the model that nobody uses goes, and a request may bring it back."""
        f = self.fleet(load_on_request="last")
        self.put("ista", "0")
        self.put("q4", "1+2")
        fleet.S.ARGS.idle_unload = "10"
        for w, ago, busy in ((f.up["ista"], 700, 0), (f.up["q4"], 700, 1)):
            w.used, w.ready_at, w.working = time.time() - ago, time.time() - ago, busy
            f.look(w)
        self.assertEqual((self.settle(), self.c["loaded"]), ({"q4": "1+2"}, "ista:0 q4:1+2"))
        self.assertEqual(f.route("ista").cards, "0")

    def test_many_at_once(self):
        f = self.fleet(load_on_request="last", **{"q4.cards": "0+1"})
        got = []
        ts = [threading.Thread(target=lambda: got.append(f.route("q4"))) for _ in range(16)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self.assertEqual((len(got), len({id(w) for w in got})), (16, 1))

    def test_while_it_comes_and_goes(self):
        f = self.fleet()
        Fake.hold = threading.Event()
        f.load("ista", "0")
        time.sleep(0.1)
        self.assertEqual(f.route("ista").key, "ista")  # its process holds the request until it can answer, or says that it is loading
        self.assertFalse(f.load("ista", "0")["already"])
        self.assertRaises(fleet.No, f.load, "q4", "0+1", None, True)  # not while the other one is just being loaded there
        Fake.hold.set()
        self.settle()
        f.up["ista"].ending = True
        self.assertIn("being unloaded", self.code("ista")[1])


def load_tests(loader, tests, pattern):
    both = unittest.TestSuite(loader.loadTestsFromTestCase(Loads))
    both.addTests(Requests(n) for n in loader.getTestCaseNames(Requests) if n not in Loads.__dict__)
    return both


if __name__ == "__main__":
    unittest.main()
