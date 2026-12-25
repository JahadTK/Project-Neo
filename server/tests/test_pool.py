# Project Neo Unity: the routing and handover logic of server/pool.py, without cards or HTTP.
#
#   python3 server/tests/test_pool.py
#
# The engine is a stub that records what was asked of it, so this runs anywhere and in a second.
import os
import random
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
        LONG = [PROMPT["a"]] * 3000  # 3 s to read: the wait is worth that long
        started = threading.Event()
        release = threading.Event()

        def first():
            with p.turn("a", Client(), LONG) as w:
                w.since -= 3.0  # it has read its prompt and begins to write
                started.set()
                release.wait(5)

        t = threading.Thread(target=first)
        t.start()
        started.wait(5)
        # the same request again: card 0 may be done before card 1 has read as much
        got = []

        def second():
            with p.turn("a", Client(), LONG) as w:
                got.append(w.index)

        t2 = threading.Thread(target=second)
        t2.start()
        time.sleep(0.3)
        self.assertEqual(got, [], "the second request ran while the first was still going")
        release.set()
        t.join(5)
        t2.join(5)
        self.assertEqual(got, [0])

    def test_two_equal_requests_together_start_together(self):
        p, _ = make(2)
        long = [PROMPT["a"]] * 5000
        with p.turn("a", Client(), long):
            t0 = time.time()
            with p.turn("a", Client(), long) as w:
                self.assertEqual(w.index, 1)
                self.assertLess(time.time() - t0, 0.6)

    def test_the_wait_for_the_own_card_ends_when_reading_again_would_have_been_quicker(self):
        p, _ = make(2)
        short = [PROMPT["a"]] * 300
        with p.turn("a", Client(), short) as a:
            a.since -= 0.3  # read; the answer begins
            t0 = time.time()
            with p.turn("a", Client(), short) as w:
                self.assertEqual(w.index, 1)
                self.assertTrue(0.2 < time.time() - t0 < 1.0, time.time() - t0)

    def test_conversations_that_only_start_alike_do_not_wait(self):
        """Agents with the same system prompt and tools have the same key (its first 512 tokens); a free card takes the second at once."""
        p, engines = make(2)
        tools = list(range(1000, 1600))
        with p.turn("k", Client(), tools + [1] * 500) as a:
            t0 = time.time()
            with p.turn("k", Client(), tools + [2] * 500) as b:
                self.assertNotEqual(a.index, b.index)
                self.assertLess(time.time() - t0, 0.2)

    def test_the_conversation_is_found_by_its_tokens(self):
        """With one key for several conversations, each still goes to the card that has it."""
        p, engines = make(2)
        have = {0: 1, 1: 2}  # card: the conversation it holds
        for i, e in enumerate(engines):
            e.holds = lambda ids, idle, i=i: (len(ids), idle) if ids[1] == have[i] else (0, False)
        for _ in range(3):
            for i, c in have.items():
                with p.turn("k", Client(), [0, c]) as w:
                    self.assertEqual(w.index, i)

    def test_a_conversation_still_being_set_aside_is_waited_for(self):
        """Another request has just taken its card; the engine parks it in a moment, and then it is handed over, not read again."""
        p, engines = make(2)
        for e in engines:
            e.holds = lambda ids, idle, e=e: (len(ids), False) if ids[0] in e.parked else (0, False)
        a, b = [PROMPT["a"]] * 5000, [PROMPT["b"]] * 5000
        with p.turn("k", Client(), a) as w:
            self.assertEqual(w.index, 0)
        with p.turn("k", Client(), b) as w:
            self.assertEqual(w.index, 0)
            threading.Timer(0.2, lambda: engines[0].parked.add(PROMPT["a"])).start()
            with p.turn("k", Client(), a) as x:
                self.assertEqual(x.index, 1)
                self.assertEqual(engines[1].imported, [PROMPT["a"]])

    def test_one_that_waits_for_its_own_card_does_not_hold_up_the_others(self):
        p, _ = make(2)
        long = [PROMPT["a"]] * 5000
        got = []
        with p.turn("a", Client(), long) as a:
            a.since -= 5.0
            t = threading.Thread(target=lambda: got.append(p._acquire("a", Client(), long)))
            t.start()
            time.sleep(0.2)
            t0 = time.time()
            with p.turn("b", Client(), [PROMPT["b"]] * 50) as w:
                self.assertEqual(w.index, 1)
                self.assertLess(time.time() - t0, 0.6)
                self.assertEqual(got, [])
        t.join(5)
        self.assertEqual(len(got), 1)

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
        with self.assertRaises(serving.Stopping):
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

    def test_a_conversation_of_a_card_being_taken_out_is_handed_over(self):
        """The card still finishes another answer; the next request of a conversation parked there takes it along."""
        p, engines = make(2, {0: [PROMPT["a"]]})
        p.store = "store"
        for e in engines:
            e.holds = lambda ids, idle, e=e: (len(ids), False) if ids[0] in e.parked else (0, False)
        with p.turn("b", Client(), [PROMPT["b"]]) as w:
            self.assertEqual(w.index, 0)
            t = threading.Thread(target=p.remove, args=(w,))
            t.start()
            time.sleep(0.1)
            with p.turn("a", Client(), [PROMPT["a"]]) as x:
                self.assertEqual(x.index, 1)
                self.assertEqual(engines[0].exported, [PROMPT["a"]])
                self.assertEqual(engines[1].imported, [PROMPT["a"]])
        t.join(5)

    def test_never_the_last_card(self):
        p, _ = make(1)
        with self.assertRaises(ValueError):
            p.remove(p.workers[0])
        self.assertEqual(len(p.workers), 1)
        self.assertFalse(p.workers[0].leaving)


    def test_two_cards_taken_out_at_once(self):
        """The second must not go while the first one's conversations are still coming to it."""
        p, engines = make(3, {0: ["a", "b", "c"], 1: ["d"]})
        p.store = object()
        slow = engines[1].conv_import
        engines[1].conv_import = lambda h: (time.sleep(0.1), self.assertIn(p.workers[0] if p.workers[0].index == 1 else w1, p.workers), slow(h))[2]
        w0, w1 = p.workers[0], p.workers[1]
        p.workers[2].busy = 1  # so that card 0's conversations go to card 1
        a = threading.Thread(target=p.remove, args=(w0,))
        a.start()
        time.sleep(0.15)
        p.remove(w1)
        a.join(5)
        self.assertEqual(engines[2].parked, {"a", "b", "c", "d"})


class Slots(unittest.TestCase):
    """Several conversation slots on a card (--slots)."""

    def pool(self, cards=2, slots=2):
        es = {g: StubEngine(f"c{g}") for g in range(cards)}  # a card's slots share its parked conversations
        ws = [pool.Worker(None, g, es[g], slot=i) for g in range(cards) for i in range(slots)]
        for i, w in enumerate(ws):
            w.index = i
        return pool.Pool(ws, store="store"), es

    def test_an_idle_card_comes_before_a_free_slot(self):
        p, _ = self.pool()
        with p.turn("a", None, ["a"]) as a, p.turn("b", None, ["b"]) as b, p.turn("c", None, ["c"]) as c, p.turn("d", None, ["d"]) as d:
            self.assertNotEqual(a.gpu, b.gpu)
            self.assertEqual(len({(w.gpu, w.slot) for w in (a, b, c, d)}), 4)
            self.assertEqual(p.stats()["cards"], [{"gpu": g, "busy": 2, "served": 2, "handovers_in": 0, "handovers_out": 0, "experts": None} for g in (0, 1)])

    def test_a_conversation_comes_back_to_its_slot(self):
        p, _ = self.pool(cards=1)
        with p.turn("a", None, ["a"]) as a, p.turn("b", None, ["b"]) as b:
            pass
        for _ in range(3):
            with p.turn("b", None, ["b"]) as w:
                self.assertIs(w, b)
            with p.turn("a", None, ["a"]) as w:
                self.assertIs(w, a)

    def test_a_short_conversation_is_found_by_its_tokens(self):
        """The key of a conversation of less than 512 tokens changes with every turn; the slot that holds it is found by the engine."""
        p, es = self.pool(cards=1)
        with p.turn("a1", None, [1]) as a, p.turn("b1", None, [2]):
            pass
        for w in p.workers:
            w.engine = StubEngine("c0")
            w.engine.holds = lambda ids, idle, mine=(w is a): (3, idle) if mine and ids[0] == 1 else (0, False)
        with p.turn("b2", None, [2, 2]):
            pass
        with p.turn("a2", None, [1, 1]) as w:
            self.assertIs(w, a)

    def test_the_slot_used_longest_ago_takes_a_new_conversation(self):
        p, _ = self.pool(cards=1)
        with p.turn("a", None, ["a"]) as a, p.turn("b", None, ["b"]):
            pass
        time.sleep(0.02)
        with p.turn("b", None, ["b"]):
            pass
        with p.turn("c", None, ["c"]) as w:
            self.assertIs(w, a)

    def test_no_handover_within_a_card_and_one_to_an_idle_card(self):
        p, es = self.pool()
        with p.turn("a", None, ["a"]) as a:
            pass
        es[a.gpu].parked.add("a")
        other = next(w for w in p.workers if w.gpu == a.gpu and w is not a)
        other.busy = 1  # its card works on another conversation and the other card does nothing: it moves there
        with p.turn("a", None, ["a"]) as w:
            self.assertNotEqual(w.gpu, a.gpu)
            self.assertEqual(es[w.gpu].imported, ["a"])

    def test_the_same_request_twice_does_not_wait_while_a_slot_is_free(self):
        p, _ = self.pool(cards=1, slots=2)
        with p.turn("a", None, ["a"]) as a, p.turn("a", None, ["a"]) as b:
            self.assertIsNot(a, b)
            third = []
            t = threading.Thread(target=lambda: third.append(p._acquire("a", None, ["a"])))
            t.start()
            time.sleep(0.1)
            self.assertEqual(third, [])  # no slot is free: it waits
        t.join(5)
        self.assertEqual(len(third), 1)

    def test_a_card_is_taken_out_with_all_its_slots(self):
        p, es = self.pool()
        es[0].parked |= {"x", "y"}
        self.assertEqual(p.remove(p.workers[1])[0], 2)
        self.assertEqual({w.gpu for w in p.workers}, {1})
        self.assertEqual(es[1].parked, {"x", "y"})
        with self.assertRaises(ValueError):
            p.remove(p.workers[0])


class Wake(unittest.TestCase):
    """load_on_request: a request that finds no card has it loaded once, and all that come meanwhile wait for the same load."""

    def many(self, p, n):
        out = []

        def ask():
            try:
                with p.turn("a", None) as w:
                    out.append(w.gpu)
            except serving.Stopping as e:
                out.append((e.code, str(e)))
        ts = [threading.Thread(target=ask) for _ in range(n)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(10)
            self.assertFalse(t.is_alive())
        return out

    def test_one_load_for_all_round_after_round(self):
        p, loads = pool.Pool([], "store"), []

        def wake():
            loads.append(1)
            time.sleep(0.2)
            p.add(pool.Worker(0, 7, StubEngine(0)))
        p.wake = wake
        for rnd in range(1, 4):
            self.assertTrue(p.rouse())
            self.assertEqual(self.many(p, 10), [7] * 10)
            self.assertEqual(len(loads), rnd)
            self.assertFalse(p.rouse())  # a card has it
            p.last -= 100
            self.assertEqual(p.retire_if_idle(50), [7])
            p.remove(p.workers[0], last=True)

    def test_a_failed_load_is_an_error_for_all_and_tried_once(self):
        p, loads = pool.Pool([], "store"), []

        def wake():
            loads.append(1)
            time.sleep(0.2)
            return "no card is free"
        p.wake = wake
        p.rouse()
        self.assertEqual(self.many(p, 5), [("model_not_loaded", "no card is free")] * 5)
        self.assertEqual(len(loads), 1)
        p.wake = lambda: 1 / 0
        self.assertIn("division", self.many(p, 1)[0][1])

    def test_a_request_as_the_card_goes_brings_it_back(self):
        """It passed the first check while the card was there, and finds it leaving."""
        w = pool.Worker(0, 0, StubEngine(0))
        p = pool.Pool([w], "store")
        p.last -= 100
        p.retire_if_idle(50)

        def wake():
            while p.workers:
                time.sleep(0.01)
            p.add(pool.Worker(0, 1, StubEngine(1)))
        p.wake = wake
        threading.Timer(0.2, p.remove, args=(w,), kwargs={"last": True}).start()
        self.assertEqual(self.many(p, 3), [1, 1, 1])

    def test_off(self):
        p = pool.Pool([], "store")
        self.assertFalse(p.rouse())
        self.assertEqual(self.many(p, 1)[0][0], "model_not_loaded")


class Idle(unittest.TestCase):
    """idle_unload: every card retires in one step, and only when no request came, waits or runs for the whole time."""

    def pool(self, n=2):
        p = pool.Pool([pool.Worker(i, i, StubEngine(i)) for i in range(n)], "store")
        p.last -= 100
        return p

    def test_all_or_nothing(self):
        p = self.pool()
        self.assertEqual(p.retire_if_idle(200), [])
        with p.turn("a", None):
            p.last -= 100  # an answer longer than the limit
            self.assertEqual(p.retire_if_idle(50), [])
        self.assertEqual(p.retire_if_idle(50), [])  # it has just ended
        p.last -= 100
        p.workers[1].receiving = 1
        self.assertEqual(p.retire_if_idle(50), [])
        p.workers[1].receiving = 0
        p.touch()  # a request has come in and is still being read
        self.assertEqual(p.retire_if_idle(50), [])
        p.last -= 100
        self.assertEqual(p.retire_if_idle(50), [0, 1])
        self.assertEqual(p.retire_if_idle(50), [])  # once

    def test_a_request_after_that_gets_the_error_and_the_next_load_serves(self):
        p = self.pool()
        self.assertEqual(p.retire_if_idle(50), [0, 1])
        t0 = time.time()
        with self.assertRaises(serving.Stopping) as e:
            p.turn("a", None).__enter__()
        self.assertLess(time.time() - t0, 0.2)
        self.assertEqual(e.exception.code, "model_not_loaded")
        for w in list(p.workers):  # each goes as the last one: nothing is moved to a card that goes too
            self.assertEqual(p.remove(w, last=True), (0, 0))
        self.assertEqual((p.workers, p.waiting()), ([], 0))
        p.add(pool.Worker(0, 0, StubEngine(0)))
        self.assertFalse(p.asleep)
        with p.turn("a", None) as w:
            self.assertEqual(w.gpu, 0)

    def test_race(self):
        """Requests from many threads while it retires again and again: each is served or gets the error, none hangs."""
        p, out, end = self.pool(3), [], time.time() + 3

        def ask():
            while time.time() < end:
                try:
                    with p.turn("a", None) as w:
                        out.append(w.leaving)
                except serving.Stopping as e:
                    out.append(e.code)
                time.sleep(random.uniform(0.001, 0.02))  # now and then all eight wait, on a fast computer too
        ts = [threading.Thread(target=ask) for _ in range(8)]
        for t in ts:
            t.start()
        n = 0
        while time.time() < end:
            if p.retire_if_idle(0.0005):
                n += 1
                gone = list(p.workers)
                for w in gone:
                    p.remove(w, last=True)
                p.add(*[pool.Worker(i, i, StubEngine(i)) for i in range(3)])
            time.sleep(0.0005)
        for t in ts:
            t.join(5)
            self.assertFalse(t.is_alive())
        self.assertGreater(n, 5)
        self.assertEqual(set(out) - {False, "model_not_loaded"}, set())


if __name__ == "__main__":
    unittest.main(verbosity=2)
