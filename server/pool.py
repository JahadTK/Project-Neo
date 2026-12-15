# Project Neo Unity: several cards, one port.
#
# One process holds one model per card (engine/src/scratch.h), all sharing one conversation store, so a conversation parked
# on one card can be resumed on another. This module decides which card serves a request and moves a conversation when the
# card that holds it is busy. It knows nothing about HTTP or tokens: solo_server.py hands it a Worker per request and the
# pool hands back the worker to run on.
#
# Routing, in order:
#   1. the card that last served this conversation, if it is free (its parked conversation resumes in ~20-50 ms);
#   2. any free card, with the conversation handed over if it is parked somewhere else;
#   3. if the conversation is running on a card, wait for that card (one conversation is served in order);
#   4. otherwise wait for any card; a client that disconnects gives up its place.
# Requests are served in the order they arrived (the README promises that), so a request may only take a card that a
# request which arrived earlier could not have taken: the head of the line always gets first choice.
# A handover that is refused (evicted, or too little in common) falls back to the target reading the prompt again: correct,
# just slower, and logged.
import collections
import contextlib
import os
import threading
import time

import serving


class Worker:
    """One card: its engine, its queue, and what it is doing now."""

    def __init__(self, index, gpu, engine):
        self.index = index      # position in the pool
        self.gpu = gpu          # the card, as nvidia-smi numbers it
        self.engine = engine    # solo_server.Engine
        self.queue = serving.Queue()
        self.key = None         # the conversation it is serving, or None
        self.busy = 0
        self.served = 0
        self.handovers_in = 0
        self.handovers_out = 0
        self.leaving = False    # being taken out (Pool.remove): no new requests

    def __repr__(self):
        return f"Worker(card {self.gpu}, busy={self.busy}, key={self.key})"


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

    def drain(self, seconds):
        """Stop taking requests; wait for the running ones, no longer than `seconds`."""
        end = time.time() + seconds
        with self.cv:
            self.closed = True
            self.cv.notify_all()
        for w in self.workers:
            w.queue.drain(max(0.0, end - time.time()))

    def stats(self):
        with self.cv:
            return {
                "cards": [{"gpu": w.gpu, "busy": w.busy, "served": w.served,
                           "handovers_in": w.handovers_in, "handovers_out": w.handovers_out} for w in self.workers],
                "conversations": len(self.home),
                "handover_failed": self.handover_failed,
                "handover_ms": self.handover_ms[-8:],
            }

    # ---- cards added and taken out while serving ------------------------------------------------

    def add(self, w):
        """A card whose model is loaded joins: from now on requests can be routed to it."""
        with self.cv:
            w.index = max([x.index for x in self.workers] + [-1]) + 1
            self.workers.append(w)
            self.cv.notify_all()

    def remove(self, w, timeout=None):
        """Take a card out: no new requests go to it, the one it runs finishes, then its conversations (the running one
        and the parked ones) move to another card, which they now call home. Returns (moved, tokens). The caller closes the
        engine afterwards (which stores what could not be moved, if storage is on). Never the last card."""
        end = None if timeout is None else time.time() + timeout
        with self.cv:
            if w not in self.workers:
                raise ValueError("that card is not in the pool")
            if len([x for x in self.workers if not x.leaving]) < 2:
                raise ValueError("the last card cannot be taken out")
            w.leaving = True
            self.cv.notify_all()
            while w.busy:
                left = None if end is None else end - time.time()
                if left is not None and left <= 0:
                    w.leaving = False
                    self.cv.notify_all()
                    raise TimeoutError("the card's answer did not finish in time")
                self.cv.wait(0.5 if left is None else min(0.5, left))
            w.busy += 1  # nothing else runs on it from here on
            others = [x for x in self.workers if x is not w and not x.leaving]
            # the card that is free, else the least busy: imports are safe while it serves (the engine locks its list)
            dst = min(others, key=lambda x: (x.busy, x.index))
        moved = tokens = 0
        while self.store is not None:
            try:
                h = w.engine.conv_export_next()
            except Exception as e:  # noqa: BLE001 - what is not moved is stored or dropped by close
                self._note(f"export from card {w.gpu} failed: {e}")
                break
            if not h:
                break
            n = w.engine.conv_tokens(h)
            try:
                if not dst.engine.conv_import(h):
                    raise RuntimeError("import refused")
            except Exception:  # noqa: BLE001
                w.engine.conv_free(h)
                self.handover_failed += 1
                break
            moved += 1
            tokens += n
        with self.cv:
            for k, x in list(self.home.items()):
                if x is w:
                    self.home[k] = dst
            self.workers.remove(w)
            self.cv.notify_all()
        self._note(f"card {w.gpu} taken out: {moved} conversations ({tokens} tokens) moved to card {dst.gpu}")
        return moved, tokens

    # ---- routing -----------------------------------------------------------------------------

    def _acquire(self, key, client, prompt_ids=()):
        me = object()
        with self.cv:
            self.line.append(me)
            self._waiting += 1
            try:
                while True:
                    if self.closed:
                        raise serving.Gone()
                    # Only the head of the line picks: that is what keeps the order the requests arrived in.
                    if self.line[0] is me:
                        w = self._pick(key, prompt_ids)
                        if w is not None:
                            self.line.popleft()
                            w.busy += 1
                            w.key = key
                            w.served += 1
                            self.home[key] = w
                            return w
                    self.cv.wait(0.5)
                    if client is not None and client.gone():
                        raise serving.Gone()
            except BaseException:
                if me in self.line:
                    self.line.remove(me)
                self.cv.notify_all()
                raise
            finally:
                self._waiting -= 1

    def _pick(self, key, prompt_ids=()):
        """The worker to use now, or None to wait. Called with the lock held."""
        free = [w for w in self.workers if w.busy == 0 and not w.leaving]
        home = self.home.get(key)
        if home is not None and (home not in self.workers or home.leaving):
            home = None  # its card is being taken out: the conversation was moved (remove() points it at the new card)
        # 1. the card that last served this conversation, if it is free
        if home is not None:
            if home.busy == 0:
                return home
            # 3. the same conversation is running there: wait for it, do not run it twice at once
            if home.key == key:
                return None
        if not free:
            return None
        # 2. any free card; the conversation is handed over if it is parked somewhere else
        w = free[0]
        if home is not None and home is not w:
            self._note(f"card {home.gpu} is busy with another conversation; handing this one to card {w.gpu}")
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
            if w.busy == 0:
                w.key = None
            self.cv.notify_all()
