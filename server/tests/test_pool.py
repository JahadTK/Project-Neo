# Project Neo Unity: the routing and handover logic of server/pool.py, without cards or HTTP.
#
#   python3 server/tests/test_pool.py
#
# The engine is a stub that records what was asked of it, so this runs anywhere and in a second.
import os
import sys
import threading
import time
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import pool  # noqa: E402
import serving  # noqa: E402


class StubEngine:
    """What pool.py asks of an engine: hand a parked conversation over, and nothing else."""

    def __init__(self, name, parked=()):
        self.name = name
        self.parked = set(parked)   # conversation keys it holds
        self.exported = []
        self.imported = []
        self.freed = 0
        self.refuse_import = False

    def conv_export(self, prompt_ids):
        """The engine matches the prompt's tokens; the stub keys on the first token, which is enough to tell them apart."""
        key = prompt_ids[0] if prompt_ids else None
        if key not in self.parked:
            return None
        self.parked.discard(key)
        self.exported.append(key)
        return ("handle", key)

    def conv_import(self, handle):
        if self.refuse_import:
            return False
        self.parked.add(handle[1])
        self.imported.append(handle[1])
        return True

    def conv_free(self, handle):
        self.freed += 1

    def conv_export_next(self):
        """Any conversation it holds (Pool.remove moves them all)."""
        if not self.parked:
            return None
        key = sorted(self.parked)[0]
        self.parked.discard(key)
        self.exported.append(key)
        return ("handle", key)

    def conv_tokens(self, handle):
        return 4096  # only for the log line


PROMPT = {"a": 1, "other": 2, "hold": 3, "b": 4, "c0": 5, "c1": 6, "c2": 7}


class Client:
    """A client that never leaves."""

    def gone(self):
        return False


class LeavingClient:
    def __init__(self, after):
        self.t0 = time.time()
        self.after = after

    def gone(self):
        return time.time() - self.t0 > self.after


def make(n, parked=None):
    engines = [StubEngine(f"card{i}", (parked or {}).get(i, ())) for i in range(n)]
    workers = [pool.Worker(i, i, engines[i]) for i in range(n)]
    return pool.Pool(workers), engines


class Routing(unittest.TestCase):
    def test_first_request_takes_the_first_card(self):
        p, _ = make(3)
        with p.turn("a", Client(), [PROMPT["a"]]) as w:
            self.assertEqual(w.index, 0)
            self.assertEqual(w.busy, 1)

    def test_a_conversation_comes_back_to_its_card(self):
        p, _ = make(3)
        with p.turn("a", Client(), [PROMPT["a"]]) as w:
            first = w.index
        with p.turn("a", Client(), [PROMPT["a"]]) as w:
            self.assertEqual(w.index, first)

    def test_a_busy_card_sends_the_conversation_to_another_one(self):
        p, engines = make(2)
        # conversation "a" is served by card 0 first, so that card is its home; the engine parks it there
        with p.turn("a", Client(), [PROMPT["a"]]) as w:
            self.assertEqual(w.index, 0)
        engines[0].parked.add(PROMPT["a"])
        # now card 0 is busy with a different conversation
        with p.turn("other", Client(), [PROMPT["other"]]) as w:
            self.assertEqual(w.index, 0)
            with p.turn("a", Client(), [PROMPT["a"]]) as w2:
                self.assertEqual(w2.index, 1)
                # the conversation was handed over, not read again
                self.assertEqual(engines[0].exported, [PROMPT["a"]])
                self.assertEqual(engines[1].imported, [PROMPT["a"]])
                self.assertEqual(p.handover_failed, 0)
                self.assertEqual(len(p.handover_ms), 1)

    def test_a_free_card_keeps_the_conversation_and_moves_nothing(self):
        """The handover belongs to the busy branch; a free home card must not export anything."""
        p, engines = make(2)
        with p.turn("a", Client(), [PROMPT["a"]]) as w:
            self.assertEqual(w.index, 0)
        engines[0].parked.add(PROMPT["a"])
        with p.turn("a", Client(), [PROMPT["a"]]) as w:
            self.assertEqual(w.index, 0)
        self.assertEqual(engines[0].exported, [])
        self.assertEqual(engines[1].imported, [])

    def test_the_same_conversation_waits_for_its_card(self):
        p, _ = make(2)
        started = threading.Event()
        release = threading.Event()

        def first():
            with p.turn("a", Client(), [PROMPT["a"]]) as w:
                started.set()
                release.wait(5)

        t = threading.Thread(target=first)
        t.start()
        started.wait(5)
        # a second request for the same conversation must not run on another card at the same time
        got = []

        def second():
            with p.turn("a", Client(), [PROMPT["a"]]) as w:
                got.append(w.index)

        t2 = threading.Thread(target=second)
        t2.start()
        time.sleep(0.3)
        self.assertEqual(got, [], "the second request ran while the first was still going")
        release.set()
        t.join(5)
        t2.join(5)
        self.assertEqual(got, [0])

    def test_a_refused_handover_falls_back_to_reading_again(self):
        p, engines = make(2)
        with p.turn("a", Client(), [PROMPT["a"]]) as w:
            self.assertEqual(w.index, 0)
        engines[0].parked.add(PROMPT["a"])
        engines[1].refuse_import = True
        with p.turn("other", Client(), [PROMPT["other"]]) as w:
            self.assertEqual(w.index, 0)
            with p.turn("a", Client(), [PROMPT["a"]]) as w2:
                self.assertEqual(w2.index, 1)
                self.assertEqual(p.handover_failed, 1)
                self.assertEqual(engines[0].freed, 1, "a refused handle goes back to the source, which gave it out")

    def test_nothing_parked_is_not_a_failure(self):
        p, engines = make(2)
        with p.turn("a", Client(), [PROMPT["a"]]) as w:
            self.assertEqual(w.index, 0)
        # the conversation was not parked (too short, or parking is off): there is nothing to hand over
        with p.turn("other", Client(), [PROMPT["other"]]) as w:
            self.assertEqual(w.index, 0)
            with p.turn("a", Client(), [PROMPT["a"]]) as w2:
                self.assertEqual(w2.index, 1)
                self.assertEqual(p.handover_failed, 0)
                self.assertEqual(engines[0].exported, [])

    def test_a_client_that_leaves_gives_up_its_place(self):
        p, _ = make(1)
        with p.turn("a", Client(), [PROMPT["a"]]):
            pass
        held = threading.Event()

        def hold():
            with p.turn("a", Client(), [PROMPT["a"]]):
                held.set()
                time.sleep(0.6)

        t = threading.Thread(target=hold)
        t.start()
        held.wait(5)
        with self.assertRaises(serving.Gone):
            with p.turn("b", LeavingClient(0.2), [PROMPT["b"]]):
                pass
        t.join(5)

    def test_drain_refuses_new_requests(self):
        p, _ = make(1)
        p.drain(0.1)
        with self.assertRaises(serving.Gone):
            with p.turn("a", Client(), [PROMPT["a"]]):
                pass

    def test_requests_are_served_in_the_order_they_arrived(self):
        """The README promises that requests wait their turn; with several cards the head of the line still goes first."""
        p, _ = make(3)
        order = []
        lock = threading.Lock()
        started = threading.Event()

        def hold_first():
            with p.turn("hold", Client(), [PROMPT["hold"]]):
                started.set()
                time.sleep(0.4)

        t = threading.Thread(target=hold_first)
        t.start()
        started.wait(5)
        # three requests arrive while every card is taken; they must be served in this order
        ts = []
        for i in range(3):
            def go(i=i):
                with p.turn(f"c{i}", Client(), [PROMPT[f"c{i}"]]) as w:
                    with lock:
                        order.append(i)
            th = threading.Thread(target=go)
            th.start()
            ts.append(th)
            time.sleep(0.05)
        t.join(5)
        for th in ts:
            th.join(5)
        self.assertEqual(order, [0, 1, 2])

    def test_stats_names_every_card(self):
        p, _ = make(3)
        with p.turn("a", Client(), [PROMPT["a"]]) as w:
            self.assertEqual(w.index, 0)
        s = p.stats()
        self.assertEqual([c["gpu"] for c in s["cards"]], [0, 1, 2])
        self.assertEqual(s["cards"][0]["served"], 1)
        self.assertEqual(s["conversations"], 1)


class Cards(unittest.TestCase):
    """Cards added and taken out while the server runs (Pool.add, Pool.remove)."""

    def test_an_added_card_takes_requests(self):
        p, _ = make(1)
        p.store = object()
        e = StubEngine("new")
        p.add(pool.Worker(None, 5, e))
        self.assertEqual([w.gpu for w in p.workers], [0, 5])
        with p.turn("a", Client(), [PROMPT["a"]]) as w0:
            with p.turn("b", Client(), [PROMPT["b"]]) as w1:
                self.assertEqual((w0.gpu, w1.gpu), (0, 5))

    def test_removing_moves_the_conversations_and_their_home(self):
        p, engines = make(2, {1: ("a", "b")})
        p.store = object()
        for k in ("a", "b"):
            p.home[k] = p.workers[1]
        moved, _ = p.remove(p.workers[1])
        self.assertEqual(moved, 2)
        self.assertEqual(sorted(engines[0].imported), ["a", "b"])
        self.assertEqual([w.gpu for w in p.workers], [0])
        self.assertIs(p.home["a"], p.workers[0])
        with p.turn("a", Client(), [PROMPT["a"]]) as w:
            self.assertEqual(w.gpu, 0)
        self.assertEqual(engines[0].exported, [])  # it is at home there now: nothing to hand over

    def test_removing_waits_for_the_running_answer(self):
        p, _ = make(2)
        p.store = object()
        done = []
        with p.turn("a", Client(), [PROMPT["a"]]) as w:
            self.assertEqual(w.gpu, 0)
            th = threading.Thread(target=lambda: done.append(p.remove(p.workers[0])))
            th.start()
            time.sleep(0.3)
            self.assertEqual(done, [])  # still answering
            # no new request goes to the card being taken out
            with p.turn("b", Client(), [PROMPT["b"]]) as w2:
                self.assertEqual(w2.gpu, 1)
        th.join(5)
        self.assertEqual(len(done), 1)
        self.assertEqual([w.gpu for w in p.workers], [1])

    def test_never_the_last_card(self):
        p, _ = make(1)
        with self.assertRaises(ValueError):
            p.remove(p.workers[0])
        self.assertEqual(len(p.workers), 1)
        self.assertFalse(p.workers[0].leaving)


if __name__ == "__main__":
    unittest.main(verbosity=2)
