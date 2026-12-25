# Project Neo Unity: several cards, one port.
#
# One process holds one model per card (engine/src/scratch.h), all sharing one conversation store, so a conversation parked
# on one card can be resumed on another. This module decides which card serves a request and moves a conversation when the
# card that holds it is busy. It knows nothing about HTTP or tokens: neo_server.py hands it a Worker per request and the
# pool hands back the worker to run on.
#
# Routing, in order:
#   1. the card that has this conversation (the engine looks for its tokens; the key is only a hint for a request without them),
#      if it is free: its state is resumed in ~20-50 ms;
#   2. any free card, with the conversation handed over if it is parked on a busy one. Conversations that only start alike (agents
#      with the same system prompt and tools) are different ones: none waits for another while a card is free;
#   3. the same conversation is being served (the same request again, or a follow-up that did not wait): whichever is likely to
#      give the first token sooner, waiting for that card or reading the prompt again on a free one (_worth_waiting);
#   4. otherwise wait for any card; a client that disconnects gives up its place.
# With several conversation slots on a card (--slots) see _pick_slot: nobody waits while a slot is free.
# Requests are served in the order they arrived (the README promises that), so a request may only take a card that a
# request which arrived earlier could not have taken, or has left free to wait for its own (3).
# A handover that is refused (evicted, or too little in common) falls back to the target reading the prompt again: correct,
# just slower, and logged.
import collections
import contextlib
import ctypes
import os
import threading
import time

import serving


class Worker:
    """One card, or one of the conversation slots of a card: its engine context, its queue, and what it is doing now."""

    def __init__(self, index, gpu, engine, slot=0):
        self.slot = slot        # the conversation slot on the card
        self.used = 0.0         # when its last request ended
        self.prompt = ()        # the tokens of the request it serves, and since when
        self.since = 0.0
        self.before = ()        # the tokens of the request before it
        self.index = index      # position in the pool
        self.gpu = gpu          # the card, as nvidia-smi numbers it
        self.engine = engine    # neo_server.Engine
        self.queue = serving.Queue()
        self.key = None         # the conversation it is serving, or None
        self.busy = 0
        self.served = 0
        self.handovers_in = 0
        self.handovers_out = 0
        self.leaving = False    # being taken out (Pool.remove): no new requests
        self.receiving = 0      # cards being taken out whose conversations come to this one: it cannot go before they are here

    def __repr__(self):
        return f"Worker(card {self.gpu}, busy={self.busy}, key={self.key})"


class Ticket:
    """A request in the line."""

    def __init__(self):
        self.holding = False  # a card is free, but it waits for the one that serves its conversation


class Pool:
    """The cards, and which conversation each one holds.

    turn(key, client) is a context manager that yields the worker to run on. It reserves that worker for the duration, so
    the caller must not hold it across anything but the request itself.
    """

    def __init__(self, workers, store=None):
        self.workers = list(workers)
        self.store = store          # the engine's shared SlabStore, or None for one card
        self.cv = threading.Condition()
        self.home = {}              # conversation key -> the Worker that last served it (a card taken out is forgotten)
        self.line = collections.deque()  # tickets of the requests waiting, oldest first
        self.closed = False
        self.handover_ms = []       # the last few handovers, for /stats
        self.handover_failed = 0
        self.last = time.monotonic()  # when a request last came or ended (idle_unload)
        self.wake = None            # a function that loads the model again and returns None, or why not (load_on_request); None: nothing does
        self.waking = False         # wake() runs: requests wait for the card it loads
        self.woken = (0, None)      # how many times it has ended, and why it failed the last time
        self.asleep = False         # retired for being idle: the cards are being taken off, or are, and no request is taken

    # ---- what the server asks ----------------------------------------------------------------

    @property
    def busy(self):
        return sum(w.busy for w in self.workers)

    def waiting(self):
        """Requests waiting for a card (for /health)."""
        return self._waiting

    _waiting = 0

    def loaded(self):
        return all(w.engine is not None for w in self.workers)

    @contextlib.contextmanager
    def turn(self, key, client, prompt_ids=()):
        """Reserve a worker for one request of conversation `key`. prompt_ids: the request's tokens, which is what the
        engine matches a parked conversation against when it is handed over (the key is only the router's hint)."""
        w = self._acquire(key, client, prompt_ids)
        try:
            yield w
        finally:
            self._release(w)

    def touch(self):
        """A request has come in: the time without any starts again."""
        self.last = time.monotonic()

    def retire_if_idle(self, seconds):
        """If no request has come, waited or run for that long: every card is marked as leaving in one step, no request is taken from
        here on, and the cards' numbers are returned (the caller takes them out). Else nothing happens: []."""
        with self.cv:
            if (self.closed or not self.workers or self._waiting or time.monotonic() - self.last < seconds
                    or any(w.busy or w.leaving or w.receiving or w.engine is None for w in self.workers)):
                return []
            self.asleep = True
            for w in self.workers:
                w.leaving = True
            self.cv.notify_all()
            return sorted({w.gpu for w in self.workers})

    def rouse(self):
        """No card has the model, and a request wants one (load_on_request): wake() starts, once, and every request that comes meanwhile
        waits for it in the line. False: nothing loads by itself."""
        with self.cv:
            if self.waking:
                return True
            if self.closed or self.wake is None or (self.workers and not self.asleep):
                return False
            self.waking = True

        def run():
            try:
                why = self.wake()
            except Exception as e:  # noqa: BLE001 - the requests that wait must hear of it
                why = str(e) or type(e).__name__
            with self.cv:
                self.waking = False
                self.woken = (self.woken[0] + 1, why)
                self.cv.notify_all()
        threading.Thread(target=run, daemon=True).start()
        return True

    def drain(self, seconds):
        """Stop taking requests; wait for the running ones, no longer than `seconds`."""
        end = time.time() + seconds
        with self.cv:
            self.closed = True
            self.cv.notify_all()
            while any(w.busy for w in self.workers) and time.time() < end:
                self.cv.wait(min(0.2, max(0.0, end - time.time())))

    def stats(self):
        with self.cv:
            cards = {}
            for w in self.workers:
                c = cards.setdefault(w.gpu, {"gpu": w.gpu, "busy": 0, "served": 0, "handovers_in": 0, "handovers_out": 0,
                                              "experts": getattr(w.engine, "on_card", None)})
                for k in ("busy", "served", "handovers_in", "handovers_out"):
                    c[k] += getattr(w, k)
            return {
                "cards": list(cards.values()),
                "slots": max([w.slot for w in self.workers] + [0]) + 1,
                "conversations": len(self.home),
                "handover_failed": self.handover_failed,
                "handover_ms": self.handover_ms[-8:],
            }

    # ---- cards added and taken out while serving ------------------------------------------------

    def add(self, *ws):
        """A card whose model is loaded joins (all its slots): from now on requests can be routed to it."""
        with self.cv:
            self.asleep = False
            self.touch()
            for w in ws:
                w.index = max([x.index for x in self.workers] + [-1]) + 1
                self.workers.append(w)
            self.cv.notify_all()

    def remove(self, w, timeout=None, last=False):
        """Take a card out (w: any of its slots): no new requests go to it, the ones it runs finish, then its conversations
        (the running and the parked ones) move to another card, which they now call home. Returns (moved, tokens). The caller
        closes the engine afterwards (which stores what could not be moved, if storage is on). Never the last card, unless
        last (a server started with no card): then nothing is moved, and the pool is empty afterwards."""
        end = None if timeout is None else time.time() + timeout
        with self.cv:
            if w not in self.workers:
                raise ValueError("that card is not in the pool")
            mine = [x for x in self.workers if x.gpu == w.gpu]
            if not last and not [x for x in self.workers if x.gpu != w.gpu and not x.leaving]:
                raise ValueError("the last card cannot be taken out")
            for x in mine:
                x.leaving = True
            self.cv.notify_all()
            while any(x.busy or x.receiving for x in mine):
                left = None if end is None else end - time.time()
                if left is not None and left <= 0:
                    for x in mine:
                        x.leaving = False
                    self.cv.notify_all()
                    raise TimeoutError("the card's answer did not finish in time")
                self.cv.wait(0.5 if left is None else min(0.5, left))
            for x in mine:
                x.busy += 1  # nothing else runs on it from here on
            others = [x for x in self.workers if x.gpu != w.gpu and not x.leaving]
            if not others:  # the last card (last=True): its conversations stay with it, stored by close if storage is on
                for k, x in list(self.home.items()):
                    if x in mine:
                        del self.home[k]
                for x in mine:
                    self.workers.remove(x)
                self.cv.notify_all()
                self._note(f"card {w.gpu} taken out: it was the last")
                return 0, 0
            # the card that is free, else the least busy: imports are safe while it serves (the engine locks its list)
            dst = min(others, key=lambda x: (x.busy, x.index))
            dst.receiving += 1
        try:
            moved, tokens = self._move_all(mine, dst)
        finally:
            with self.cv:
                dst.receiving -= 1
                self.cv.notify_all()
        with self.cv:
            for k, x in list(self.home.items()):
                if x in mine:
                    self.home[k] = dst
            for x in mine:
                self.workers.remove(x)
            self.cv.notify_all()
        self._note(f"card {w.gpu} taken out: {moved} conversations ({tokens} tokens) moved to card {dst.gpu}")
        return moved, tokens

    def _move_all(self, mine, dst):
        """Every conversation of the card whose workers are `mine` to dst. (how many, their tokens)"""
        moved = tokens = 0
        for x in mine:  # every slot's running conversation; the parked ones are the card's
            while self.store is not None:
                try:
                    h = x.engine.conv_export_next()
                except Exception as e:  # noqa: BLE001 - what is not moved is stored or dropped by close
                    self._note(f"export from card {x.gpu} failed: {e}")
                    break
                if not h:
                    break
                n = x.engine.conv_tokens(h)
                try:
                    if not dst.engine.conv_import(h):
                        raise RuntimeError("import refused")
                except Exception:  # noqa: BLE001
                    x.engine.conv_free(h)
                    self.handover_failed += 1
                    break
                moved += 1
                tokens += n
        return moved, tokens

    # ---- routing -----------------------------------------------------------------------------

    READ = 1000.0  # prompt tokens a card reads in a second, about

    def _acquire(self, key, client, prompt_ids=()):
        me = Ticket()
        with self.cv:
            self.touch()
            tried = self.woken[0] if self.waking else None  # the load it waits for: it is not tried again for this request
            self.line.append(me)
            self._waiting += 1
            try:
                while True:
                    if self.closed:
                        raise serving.Stopping()
                    if (self.asleep or not self.workers) and (self.waking or tried is None) and self.rouse():
                        tried = self.woken[0] if tried is None else tried
                        self.cv.wait(0.5)
                        if client is not None and client.gone():
                            raise serving.Gone()
                        continue
                    if tried is not None and self.woken[0] > tried and self.woken[1] and (self.asleep or not self.workers):
                        raise serving.Stopping(self.woken[1], "model_not_loaded")
                    if self.asleep or not self.workers:  # the last card was taken out, by hand or for being idle, while this waited
                        raise serving.Stopping("No model is loaded any more, so this request was not served: load it on the web page "
                                               "or with ./neo load", "model_not_loaded")
                    # Only the first in the line picks, or the first after those that wait for their own card although another is
                    # free: that is what keeps the order the requests arrived in.
                    if next((t for t in self.line if not t.holding or t is me), None) is me:
                        was = me.holding
                        w = self._pick(key, prompt_ids, me)
                        if w is not None:
                            self.line.remove(me)
                            w.busy += 1
                            w.key = key
                            w.prompt, w.since = prompt_ids, time.monotonic()
                            w.served += 1
                            self.home[key] = w
                            return w
                        if me.holding and not was:
                            self.cv.notify_all()
                    self.cv.wait(0.5 if not me.holding else 0.05)
                    if client is not None and client.gone():
                        raise serving.Gone()
            except BaseException:
                if me in self.line:
                    self.line.remove(me)
                self.cv.notify_all()
                raise
            finally:
                self._waiting -= 1

    def _where(self, prompt_ids, key):
        """(worker, here): who has the conversation these tokens go on with, and whether it is the one that worker's context holds (else
        it is parked on its card). (None, False): nobody. Without tokens, or with an older engine, the key's last worker."""
        home = self.home.get(key)
        if home is not None and (home not in self.workers or home.leaving):
            home = None  # its card is being taken out: the conversation was moved (remove() points it at the new card)
        # a card being taken out still has its conversations until the last answer on it is finished: they are handed over from there
        able = [w for w in self.workers if hasattr(w.engine, "holds")] if prompt_ids else []
        if not able:
            return home, home is not None and home.busy == 0
        ids = (ctypes.c_int * len(prompt_ids))(*prompt_ids)
        best, who, here = 0, None, False
        for w in able:
            n, h = w.engine.holds(ids, w.busy == 0)
            if n > best or (n == best and n and h and not here):
                best, who, here = n, w, h
        return who, here

    @staticmethod
    def _follows(q, prompt_ids):
        """Whether a request with these tokens repeats or follows one with the tokens q (it has all of that one's prompt but its end,
        which asks for the reply and may be written otherwise in the next)."""
        k = len(q) - 16
        return 0 < k <= len(prompt_ids) and list(q[:k]) == list(prompt_ids[:k])

    def _making_room(self, prompt_ids):
        """A card has just been given to another request, and the conversation of this one is still being set aside there (the first
        thing the engine does, some 10 to 50 ms): it can be handed over in a moment."""
        now = time.monotonic()
        return any(w.busy and now - w.since < 1.0 and len(w.before) > self.READ and self._follows(w.before, prompt_ids) for w in self.workers)

    def _twin(self, prompt_ids):
        """(worker, tokens): a running request that this one repeats or follows (it has all of that one's prompt), or (None, 0)."""
        best = (None, 0)
        for w in self.workers:
            if w.busy and len(w.prompt) > best[1] and self._follows(w.prompt, prompt_ids):
                best = (w, len(w.prompt))
        return best

    def _worth_waiting(self, w, n):
        """w serves the conversation of a request that shares n tokens with it, and another card is free. Waiting takes what w still
        has to read, and the rest of its answer: unknown, so taken to be as long as it has been so far. Reading the n tokens again
        takes n / READ. So two that come together both start at once, a follow-up of a long conversation waits for an answer that has
        just begun, and no wait is much longer than reading would have been."""
        again, t = n / self.READ, time.monotonic() - w.since
        p = w.engine.progress() if hasattr(w.engine, "progress") else None
        left = (p[1] - p[0]) / self.READ if p and p[1] == len(w.prompt) else max(0.0, again - t)
        return left + (0 if left else max(0.0, t - again)) < 0.95 * again

    def _pick(self, key, prompt_ids=(), me=None):
        """The worker to use now, or None to wait. Called with the lock held."""
        me = me or Ticket()
        me.holding = False
        free = [w for w in self.workers if w.busy == 0 and not w.leaving]
        if not free:
            return None
        if len(self.workers) == 1:
            return free[0]
        home, here = self._where(prompt_ids, key)
        if any(w.slot for w in self.workers):
            return self._pick_slot(free, home, here, key, prompt_ids)
        # 1. the card that has this conversation, if it is free
        if home is not None and home.busy == 0 and not home.leaving:
            return home
        # 3. the same conversation is being served: its answer may end before another card has read as much
        if prompt_ids:
            twin, n = self._twin(prompt_ids)
            if twin is not None and self._worth_waiting(twin, n):
                me.holding = True
                return None
            if home is None and self._making_room(prompt_ids):
                me.holding = True
                return None
        elif home is not None and home.key == key:
            return None
        # 2. any free card; the conversation is handed over if it is parked somewhere else
        w = free[0]
        if home is not None and home is not w:
            self._note(f"card {home.gpu} is busy with another conversation; handing this one to card {w.gpu}")
            self._handover(home, w, key, prompt_ids)
        return w

    def _pick_slot(self, free, home, here, key, prompt_ids):
        """The same with several conversation slots on a card. A request never waits while a slot is free, not even for a
        running request of the same conversation (the same prompt sent twice, several samples of one, a follow-up that does not wait for the
        answer): the engine shares what the two have in common on a card."""
        load = collections.Counter()  # how many slots of each card work
        for w in self.workers:
            load[w.gpu] += w.busy
        slot = home if here and not home.leaving else None  # the idle slot that has it goes on at once
        if home is None:  # nobody has it parked, but the key's last card may be serving it or just making room for another
            home = self.home.get(key)
            home = home if home in self.workers and not home.leaving else None
        near = home.gpu if home is not None else None
        # a card with nothing to do before one that is busy; then the conversation's own card; there its slot, or the one used longest ago
        w = min(free, key=lambda x: (load[x.gpu], x is not slot, x.gpu != near, x.used, x.index))
        if home is not None and near != w.gpu and self.store is not None:
            self._note(f"card {near} is busy with other conversations; handing this one to card {w.gpu}")
            self._handover(home, w, key, prompt_ids)
        return w

    def _handover(self, src, dst, key, prompt_ids):
        """Move the conversation from src's parked list to dst's. Called with the lock held, and only when both are idle
        for this conversation: src is busy with another one or idle, so its parked list is stable."""
        t0 = time.time()
        try:
            handle = src.engine.conv_export(prompt_ids)
        except Exception as e:  # noqa: BLE001 - a failed handover must never fail the request
            self._note(f"export from card {src.gpu} failed: {e}")
            handle = None
        if handle is None:
            # nothing parked that matches: the target reads the prompt again. Normal, not a failure.
            self._note(f"nothing parked on card {src.gpu} matches")
            return False
        self._note(f"exported {src.engine.conv_tokens(handle)} tokens from card {src.gpu}")
        try:
            if not dst.engine.conv_import(handle):
                raise RuntimeError("import refused")
        except Exception:  # noqa: BLE001
            src.engine.conv_free(handle)  # the source gave the handle out; it takes it back
            self.handover_failed += 1
            return False
        self._note(f"imported into card {dst.gpu}")
        src.handovers_out += 1
        dst.handovers_in += 1
        self.handover_ms.append(round((time.time() - t0) * 1e3, 1))
        return True

    def _note(self, what):
        """A line in the server log, with NEO_POOL_DEBUG=1 (handovers are rare, so this is not noisy)."""
        if os.environ.get("NEO_POOL_DEBUG"):
            print(f"pool: {what}", flush=True)

    def _release(self, w):
        with self.cv:
            w.busy -= 1
            w.used = time.time()
            self.touch()
            if w.busy == 0:
                w.key = None
                w.before, w.prompt = w.prompt, ()
            self.cv.notify_all()
