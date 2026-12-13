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
        self.home = {}              # conversation key -> index of the card that last served it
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
                            self.home[key] = w.index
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
        free = [w for w in self.workers if w.busy == 0]
        if not free:
            return None
        # 1. the card that last served this conversation, if it is free
        home = self.home.get(key)
        if home is not None:
            w = self.workers[home]
            if w.busy == 0:
                return w
            # 3. the same conversation is running there: wait for it, do not run it twice at once
            if w.key == key:
                return None
        # 2. any free card; the conversation is handed over if it is parked elsewhere
        w = free[0]
        if home is not None and home != w.index:
            self._note(f"card {home} is busy with another conversation; handing this one to card {w.index}")
            self._handover(self.workers[home], w, key, prompt_ids)
        return w

    def _handover(self, src, dst, key, prompt_ids):
        """Move the conversation from src's parked list to dst's. Called with the lock held, and only when both are idle
        for this conversation: src is busy with another one or idle, so its parked list is stable."""
        t0 = time.time()
        try:
            handle = src.engine.conv_export(prompt_ids)
        except Exception as e:  # noqa: BLE001 - a failed handover must never fail the request
            self._note(f"export from card {src.index} failed: {e}")
            handle = None
        if handle is None:
            # nothing parked that matches: the target reads the prompt again. Normal, not a failure.
            self._note(f"nothing parked on card {src.index} matches")
            return False
        self._note(f"exported {src.engine.conv_tokens(handle)} tokens from card {src.index}")
        try:
            if not dst.engine.conv_import(handle):
                raise RuntimeError("import refused")
        except Exception:  # noqa: BLE001
            src.engine.conv_free(handle)  # the source gave the handle out; it takes it back
            self.handover_failed += 1
            return False
        self._note(f"imported into card {dst.index}")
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
