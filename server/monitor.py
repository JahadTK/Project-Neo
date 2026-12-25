"""Project Neo's web page: the figures it shows, its settings and its restart (the page itself is in server/web).

neo_server calls in here; nothing in here touches a request's answer.

- Req: one request's life, as the page draws it: queued, image encoding, prompt reading, writing.
- Monitor: the last 100 requests, an hour of timeline, one reading a second of the machine (telemetry.py) and of each card.
- The HTTP side (handle_get / handle_post): /neo/stats, /neo/settings, /neo/restart, /neo/hardware, /neo/update-check
  (updates.py: asks GitHub only when the page's button is clicked), and the static page.

The page and its files are public (they hold no data); everything under /neo/ needs the API key when one is set.
"""
import collections
import ctypes
import hashlib
import json
import mimetypes
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

import telemetry
import updates

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WEB = os.path.join(HERE, "web")
sys.path.insert(0, os.path.join(ROOT, "setup"))
try:
    from neolib import conf  # the settings neo uses (neo.conf)
except Exception:  # noqa: a server started from a tree without setup/
    conf = None

HISTORY = 100          # requests kept for the page's table
TIMELINE_S = 3600      # the timeline's longest period
ENOUGH_W, ENOUGH_R = 64, 1024  # tokens written (over a second or more) and read, before a speed can be a record: a short burst is none
SERIES_S = 3600        # one reading a second, for the graphs
HARDWARE = "http://127.0.0.1:18089"  # neo_hardware.py, the root helper (sudo ./neo hardware enable)
DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # it is on this computer: never through a proxy

# settings the page can change without a restart; every other one restarts the server
LIVE = {"reasoning", "api_key", "loop_guard", "loop_escalate", "image_fetch", "image_max_mb", "image_encoder", "balance", "prompt_order",
        "responses_mb", "idle_unload", "load_on_request", "after_unload", "conversations_days", "conversations_unused"}
# settings the page offers (the rest stay with ./neo config)
OFFERED = ("load_at_start", "idle_unload", "load_on_request", "after_unload", "ngram", "ngram_table", "images", "reasoning", "conversations_ram", "conversations_disk",
           "conversations_folder", "conversations_days", "conversations_unused", "balance", "prompt_order", "responses_mb", "host", "port", "api_key",
           "draft_mtp", "draft_lookup", "loop_guard", "loop_escalate", "batch", "stop_grace", "ngram_warm",
           "image_encoder", "image_fetch", "image_max_mb", "image_cache_mb", "image_max_tokens", "image_threads",
           "projector_file", "extra_args")
LIVE.add("service")  # ./neo service on|off: start with the computer
LIVE.add("load_at_start")  # read at the next start only: saving it is all, nothing restarts


def index_bits():
    """The precision of the conversations' index this server runs with (setup/neolib/fit.py chose it at the start)."""
    return int(os.environ.get("NEO_INDEX_BITS") or 32)


def second(w):
    """The other card of a worker whose two cards work as one, or None."""
    return getattr(w.engine, "second", None)


def phys(gpu):
    """The card's number as nvidia-smi shows it: a process given CUDA_VISIBLE_DEVICES=2 calls that card 0."""
    vis = [x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()]
    try:
        return int(vis[gpu]) if vis and all(x.isdigit() for x in vis) else gpu
    except (IndexError, TypeError):
        return gpu


def short(key):
    """A conversation's name on the page: four hex digits of its key."""
    return hashlib.sha1((key or "").encode()).hexdigest()[:4]


FEW = 512  # prompt tokens: the speed of a shorter read says nothing about the card (it is all start-up)


class Req:
    __slots__ = ("id", "conv", "card", "gpu", "t_queued", "t_start", "t_read", "t_end", "n_prompt", "computed", "n_gen",
                 "encode_ms", "images", "images_encoded", "finish", "error", "drafted", "accepted", "phase", "slot", "seen")

    def __init__(self, rid, conv, n_prompt, images):
        self.id, self.conv, self.n_prompt, self.images = rid, conv, n_prompt, images
        self.card = self.gpu = None
        self.slot = 0
        self.t_queued = time.time()
        self.t_start = self.t_read = self.t_end = None
        self.computed = self.n_gen = self.drafted = self.accepted = 0
        self.encode_ms = 0.0
        self.images_encoded = 0
        self.finish = self.error = None
        self.phase = "queued"
        self.seen = None  # while the prompt is read: [tokens at the start, tokens last reported, when]

    # called by neo_server.generate
    def reading(self, worker):
        if worker is not None:
            self.card, self.gpu = worker.index, phys(worker.gpu)
            self.slot = getattr(worker, "slot", 0)
        self.t_start = time.time()
        self.phase = "reading"

    def writing(self, computed, encode_ms, encoded):
        self.t_read = time.time()
        self.computed, self.encode_ms, self.images_encoded = computed, encode_ms, encoded
        self.phase = "writing"

    def done(self, r=None, error=None):
        self.t_end = time.time()
        self.phase = "done"
        if r:
            t = r["timings"]
            self.n_gen, self.finish = r["n_gen"], r["finish"]
            self.drafted, self.accepted = t.get("draft_n", 0), t.get("draft_n_accepted", 0)
        if error:
            self.error = str(error)[:200]

    def progress(self, v):
        """v: (tokens read so far, all of them), as the engine says now. It moves on at the end of each part of the prompt."""
        if v is None or self.phase != "reading" or v[1] != self.n_prompt:
            return
        if self.seen is None:
            if v[0] < v[1]:  # all of it at the first look: that is still the last request's, whose prompt was as long
                self.seen = [v[0], v[0], self.t_start]
        elif v[0] > self.seen[1]:
            self.seen[1:] = v[0], time.time()

    def read_rate(self):
        """Prompt reading speed, image encoding left out once it is known; None until the first part is read, or when too little
        was read to tell."""
        if self.t_read is None:
            a = self.seen
            return (a[1] - a[0]) / max(a[2] - self.t_start, 1e-3) if a and a[1] > a[0] else None
        return self.computed / max(self.t_read - self.t_start - self.encode_ms / 1e3, 1e-3) if self.computed >= FEW else None

    def rate(self):
        """Writing speed: tokens after the first over the time writing (the same rule as timings)."""
        if self.t_read is None:
            return None
        end = self.t_end or time.time()
        return max(self.n_gen - 1, 0) / max(end - self.t_read, 1e-6) if self.n_gen > 1 else None

    def steady(self):
        """Its writing speed once enough was written to tell, else 0."""
        return (self.rate() or 0) if self.n_gen >= ENOUGH_W and self.t_read and (self.t_end or time.time()) - self.t_read >= 1 else 0

    def row(self):
        read_s = (self.t_read - self.t_start) if self.t_read and self.t_start else None
        pure = max(read_s - self.encode_ms / 1e3, 1e-3) if read_s is not None else None  # reading, image encoding left out
        return {"id": self.id, "conv": self.conv, "card": self.gpu, "time": self.t_queued, "phase": self.phase,
                "waited": (self.t_start - self.t_queued) if self.t_start else None,
                "prompt": self.n_prompt, "read": self.computed, "read_s": read_s,
                "read_rate": self.computed / pure if pure and self.computed else None,
                "written": self.n_gen, "write_rate": self.rate(), "finish": self.finish, "error": self.error,
                "images": self.images, "images_encoded": self.images_encoded, "encode_ms": round(self.encode_ms),
                "drafted": self.drafted, "accepted": self.accepted,
                "total_s": (self.t_end or time.time()) - self.t_queued}


def read_total(spans):
    """Tokens a second over the time in which anything was read. spans: [(from, to, tokens)], of any number of conversations, cards and models."""
    busy, end = 0.0, 0.0
    for a, b, _ in sorted(spans):
        busy += max(b - max(a, end), 0)
        end = max(end, b)
    tokens = sum(n for *_, n in spans)
    return tokens / max(busy, 1e-3) if tokens else None


class Monitor:
    def __init__(self, server):
        """server: the neo_server module (POOL, ARGS, VISION and friends are read from it as they change)."""
        self.s = server
        self.t0 = time.time()
        self.lock = threading.Lock()
        self.reqs = collections.deque(maxlen=HISTORY)
        self.live = {}                                   # request id -> Req, while it runs
        self.segments = collections.deque(maxlen=20000)  # (conv, gpu, kind, t0, t1) for the timeline
        self.last_end = {}                               # conv -> (gpu, time its last request ended)
        self.series = collections.deque(maxlen=SERIES_S)
        self.slot_last = {}                              # (gpu, slot) -> what it did last: speeds, conversation, when
        self.tel = None
        self.last = {}
        self.restarting = None
        self.n = 0
        # since the server started, for /metrics: requests by how they ended, tokens, images, drafts
        self.totals = collections.Counter()
        self.finishes = collections.Counter()
        self.known = {}                                  # "write" | "read" -> the last total there was: {"rate", "time"}
        threading.Thread(target=self._sample_loop, daemon=True, name="monitor").start()

    # ---- requests ------------------------------------------------------------------------------------
    def begin(self, key, n_prompt, images=0):
        with self.lock:
            self.n += 1
            r = Req(self.n, short(key), n_prompt, images)
            self.live[r.id] = r
        return r

    def end(self, r, result=None, error=None):
        r.done(result, error)
        with self.lock:
            self.live.pop(r.id, None)
            self.reqs.append(r)
            t = self.totals
            if error is None:
                how = r.finish or "unknown"
            else:  # a client that left is not a failure of the server
                how = "cancelled" if type(error).__name__ in ("Gone", "Stopping", "BrokenPipeError", "ConnectionResetError") else "error"
            self.finishes[how] += 1
            t["prompt"] += r.n_prompt
            t["read"] += r.computed
            t["written"] += r.n_gen
            t["images"] += r.images
            t["images_encoded"] += r.images_encoded
            t["drafted"] += r.drafted
            t["accepted"] += r.accepted
            if r.t_read and r.t_start:
                t["read_s"] += max(r.t_read - r.t_start - r.encode_ms / 1e3, 0.0)
                t["write_s"] += max((r.t_end or r.t_read) - r.t_read, 0.0)
            if r.t_start and r.gpu is not None:
                was = self.slot_last.get((r.gpu, r.slot), {})
                self.slot_last[(r.gpu, r.slot)] = {"write": r.rate() or was.get("write"), "read": r.read_rate() or was.get("read"),
                                                   "conv": r.conv, "end": r.t_end, "context": r.n_prompt + r.n_gen}
                if r.images_encoded and r.encode_ms:
                    enc_end = r.t_start + r.encode_ms / 1e3
                    self.segments.append((r.conv, r.gpu, "encode", r.t_start, min(enc_end, r.t_read or r.t_end)))
                    read_from = min(enc_end, r.t_read or r.t_end)
                else:
                    read_from = r.t_start
                if r.t_read:
                    self.segments.append((r.conv, r.gpu, "read", read_from, r.t_read))
                    self.segments.append((r.conv, r.gpu, "write", r.t_read, r.t_end))
                else:
                    self.segments.append((r.conv, r.gpu, "read", read_from, r.t_end))
                self.last_end[r.conv] = (r.gpu, r.t_end)

    # ---- readings ------------------------------------------------------------------------------------
    def _sample_loop(self):
        try:
            self.tel = telemetry.Telemetry()
        except Exception as e:  # noqa: the page still works without hardware readings
            sys.stderr.write(f"monitor: no hardware readings: {e}\n")
        self.drives = {}
        while True:
            try:
                self._sample()
            except Exception as e:  # noqa
                sys.stderr.write(f"monitor: {e}\n")
            time.sleep(1.0)

    def _sample(self):
        h = self.tel.sample() if self.tel else {}
        with self.lock:
            live = list(self.live.values())
        engines = {(phys(w.gpu), getattr(w, "slot", 0)): w.engine for w in (self.s.POOL.workers if self.s.POOL else [])}
        cards, slots = {}, {}
        for r in live:
            if r.gpu is None:
                continue
            if r.phase == "writing":
                cards[r.gpu] = (cards.get(r.gpu) or 0) + (r.rate() or 0)
                slots[f"{r.gpu}.{r.slot}"] = [r.rate() or 0, 0]
            elif r.phase == "reading":
                e = engines.get((r.gpu, r.slot))
                r.progress(e.progress() if e is not None else None)
                slots[f"{r.gpu}.{r.slot}"] = [0, r.read_rate() or 0]
        mine = {phys(x) for w in (self.s.POOL.workers if self.s.POOL else []) for x in (w.gpu, second(w)) if x is not None}
        gw = {g["index"]: g.get("power") for g in h.get("gpus") or [] if g.get("power") is not None}
        point = {"t": time.time(), "cpu": h.get("cpu"), "ram": h.get("ram_used"), "write": sum(cards.values()),
                 "cards": cards, "slots": slots, "gpus": {g["index"]: g.get("util") for g in h.get("gpus") or []},
                 # watts: every card, Neo's cards, the processor package (None when its energy counter is not readable)
                 "power": {"cards": sum(gw.values()), "neo": sum(v for i, v in gw.items() if i in mine), "cpu": h.get("cpu_power"),
                           "each": gw},
                 "disks": {d: (v["read_mb"], v["write_mb"]) for d, v in (h.get("disks") or {}).items()}}
        self.series.append(point)
        self.last = h
        self.know([self.now_speeds()])

    def now_speeds(self):
        """What all conversations write and read now, tokens a second, and the last write and read that are over: (speed, when it began)."""
        with self.lock:
            live, done = list(self.live.values()), list(self.reqs)[-32:]
        w = max(((r.rate(), r.t_read) for r in done if r.t_read and r.rate()), key=lambda x: x[1], default=None)
        d = max(((r.read_rate(), r.t_start) for r in done + live if r.t_read and r.read_rate()), key=lambda x: x[1], default=None)
        # the first half second of an answer says little
        return {"write": [sum(r.rate() or 0 for r in live if r.phase == "writing" and r.t_read < time.time() - 0.5), w],
                "read": [sum(r.read_rate() or 0 for r in live if r.phase == "reading"), d]}

    def know(self, got):
        """Keeps the last total of all conversations, for when nothing runs. got: now_speeds() of every process. One that began and ended between
        two looks counts by its own speed."""
        for k in ("write", "read"):
            was = self.known.get(k) or {"rate": 0, "time": 0}
            now, over = sum(x[k][0] for x in got), max((x[k][1] for x in got if x[k][1]), key=lambda x: x[1], default=None)
            if now:
                self.known[k] = {"rate": now, "time": time.time()}
            elif over and over[1] > was["time"]:
                self.known[k] = {"rate": over[0], "time": time.time()}

    def spans(self, now):
        """The prompts read in the last minute: when (image encoding left out), and how many tokens."""
        with self.lock:
            rs = [*self.reqs, *self.live.values()]
        return [(min(r.t_start + r.encode_ms / 1e3, r.t_read), r.t_read, r.computed) for r in rs if r.t_start and r.t_read and r.t_read >= now - 60 and r.computed]

    def speeds(self):
        """For the records: tokens a second being written now, by requests that have written enough to tell, and the prompts of the last minute."""
        with self.lock:
            write = sum(r.steady() for r in self.live.values() if r.phase == "writing")
        return {"write": write, "read_spans": self.spans(time.time()), "now": self.now_speeds()}

    def energy(self):
        """Over the last minute: watts on average, tokens written, and tokens per watt-hour of Neo's cards and the processor."""
        with self.lock:
            pts = [p for p in self.series if p["t"] >= time.time() - 60 and p.get("power")]
        if len(pts) < 2:
            return None
        cpu = [p["power"]["cpu"] or 0 for p in pts]
        watts = [p["power"]["neo"] + (p["power"]["cpu"] or 0) for p in pts]
        tok = sum(p["write"] for p in pts)  # one reading a second: tokens a second, added up
        wh = sum(watts) / 3600
        return {"watts": sum(watts) / len(watts), "tokens": tok, "tok_per_wh": tok / wh if wh > 0 and tok > 0 else None, "cpu": sum(cpu) / len(cpu),
                "since": self.t0}

    def log(self, n):
        """The server's log, the last n lines (./neo logs)."""
        path = os.path.join(conf.STATE, "server.log") if conf else None
        if not path or not os.path.exists(path):
            return {"lines": [], "path": None}
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 400_000))
            lines = f.read().decode("utf-8", "replace").splitlines()[-n:]
        return {"lines": lines, "path": path}

    def counters(self):
        with self.lock:
            live = list(self.live.values())
            return {"totals": dict(self.totals), "finishes": dict(self.finishes),
                    "running": sum(r.phase in ("reading", "writing") for r in live), "waiting": sum(r.phase == "queued" for r in live)}

    # ---- the page's figures --------------------------------------------------------------------------
    def stats(self, query):
        s = self.s
        now = time.time()
        window = min(max(int(query.get("window", 10)), 1), 60) * 60
        nreq = min(max(int(query.get("requests", 8)), 1), HISTORY)
        graph_s = min(max(int(query.get("graph", 120)), 30), SERIES_S)
        h = self.last or {}
        with self.lock:
            live = sorted(self.live.values(), key=lambda r: r.t_queued)
            done = list(self.reqs)
            segs = [x for x in self.segments if x[4] >= now - window]
            last_end = dict(self.last_end)
            slot_last = dict(self.slot_last)
            series = [p for p in self.series if p["t"] >= now - graph_s]
        pool = s.POOL
        ready = s.ready() if hasattr(s, "ready") else True
        cards = []
        gpus_tel = {g["index"]: g for g in h.get("gpus") or []}
        homes = {}
        if pool is not None:
            with pool.cv:
                for key, w in getattr(pool, "home", {}).items():
                    gi = phys(pool.workers[w].gpu) if isinstance(w, int) else phys(w.gpu)
                    homes.setdefault(gi, set()).add(short(key))
        parked_total = {"ram": 0, "ram_bytes": 0, "ram_budget": 0}
        stored = None
        groups = {}  # a card's workers: one, or one for each of its conversation slots
        for w in (pool.workers if pool is not None else []):
            groups.setdefault(phys(w.gpu), []).append(w)
        for g, ws in groups.items():
            e = ws[0].engine
            park = e.parked() if (e is not None and ready) else {}  # the card's slots share one list
            if park:
                parked_total["ram"] += park.get("parked", 0)
                parked_total["ram_bytes"] = max(parked_total["ram_bytes"], park.get("bytes_used", 0))  # one shared store
                parked_total["ram_budget"] = max(parked_total["ram_budget"], park.get("bytes_budget", 0))
            if stored is None and e is not None and ready:
                stored = e.stored()
            slots = []
            for w in ws:
                n = getattr(w, "slot", 0)
                run = next((r for r in live if r.gpu == g and r.slot == n and r.phase in ("reading", "writing")), None)
                was = slot_last.get((g, n)) or {}
                if run and run.phase == "reading" and w.engine is not None:
                    run.progress(w.engine.progress())
                slots.append({
                    "slot": n, "written": run.n_gen if run else None,
                    "read_rate": run.read_rate() if run and run.phase == "reading" else None,
                    # the speeds known last, for what it does not do now
                    "last_write": was.get("write"), "last_read": (run.read_rate() if run and run.phase == "writing" else None) or was.get("read"),
                    "last_conv": was.get("conv"), "last_end": was.get("end"), "last_context": was.get("context"),
                    "phase": run.phase if run else "idle", "conv": run.conv if run else None,
                    "context": (run.n_prompt + run.n_gen) if run else None,
                    "rate": run.rate() if run and run.phase == "writing" else None,
                    "read_progress": (w.engine.progress() if run and run.phase == "reading" and w.engine is not None else None),
                })
            last = max((r for r in done if r.gpu == g), key=lambda r: r.t_end, default=None)
            # the card's own line: what its slots do together (one slot: what it does)
            top = next((x for x in slots if x["phase"] == "writing"), None) or next((x for x in slots if x["phase"] == "reading"), slots[0])
            rates = [x["rate"] for x in slots if x["rate"] is not None]
            cards.append({
                "gpu": g, "second": second(ws[0]), "busy": sum(w.busy for w in ws), "served": sum(w.served for w in ws),
                "phase": top["phase"], "conv": top["conv"],
                "context": top["context"], "n_ctx": e.n_ctx if e is not None else None, "experts": getattr(e, "on_card", None),
                "rate": sum(rates) if rates else None,
                "read_rate": sum(x["read_rate"] or 0 for x in slots) or None,
                "read_progress": top["read_progress"],
                "parked_here": park.get("parked", 0) if park else 0,
                "last_conv": last.conv if last else None, "last_end": last.t_end if last else None,
                "slots": slots, "shared": e.slot_stats() if len(ws) > 1 and e is not None else None,
                "hw": gpus_tel.get(g), "hw2": gpus_tel.get(second(ws[0])),
            })
        # totals: writing summed now; prompt reading over the requests read in the last minute; drafting over the window
        writing = sum(c["rate"] or 0 for c in cards)
        spans = self.spans(now)
        win = [r for r in done if r.t_end >= now - window]
        drafted = sum(r.drafted for r in win)
        accepted = sum(r.accepted for r in win)
        # the timeline: each conversation's segments, and the time it sat parked since its last request
        rows = {c["gpu"]: [] for c in cards}
        for conv, gpu, kind, a, b in segs:
            rows.setdefault(gpu, []).append([kind, max(a, now - window), b, conv])
        for r in live:
            if r.t_start and r.gpu is not None:
                kind = "read" if r.phase == "reading" else "write"
                rows.setdefault(r.gpu, []).append([kind, max(r.t_read or r.t_start, now - window), now, r.conv])
        timeline = [{"gpu": g, "segments": v} for g, v in sorted(rows.items())]
        others = [self.other_card(g) for i, g in sorted(gpus_tel.items()) if i not in {x for c in cards for x in (c["gpu"], c["second"])}]
        info = self.server_info()
        empty = bool(s.empty()) if hasattr(s, "empty") else False
        out = {
            "now": now, "up": now - self.t0, "ready": ready,
            "server": info,
            "restarting": self.restarting,
            "totals": {"writing": writing, "reading": read_total(spans), "read_spans": spans,
                       "draft": accepted / drafted if drafted else None, "drafted": drafted,
                       "parked_ram": parked_total, "stored": stored, "last": dict(self.known)},
            "queue": [{"conv": r.conv, "waiting_s": now - r.t_queued, "images": r.images} for r in live if r.phase == "queued"],
            "cards": cards,
            "system": self.system(h, stored),
            "series": [{"t": p["t"], "cpu": p["cpu"], "ram": p["ram"], "write": p["write"],
                        "cards": p["cards"], "slots": p["slots"], "gpus": p["gpus"], "disks": p["disks"], "power": p.get("power")} for p in series],
            "energy": self.energy(),
            **({"counters": self.counters()} if query.get("counters") else {}),  # for /metrics
            "requests": [r.row() for r in reversed(live)] + [r.row() for r in reversed(done)][:max(0, nreq - len(live))],
            "requests_kept": len(done),
            "timeline": timeline[:16], "window": window,
            "warnings": self.warnings(h, cards, stored),
            "other_cards": others,
            # cards being loaded or taken off while the server runs (the several-card server's cards_state())
            "card_changes": [x for x in (self.s.cards_state() if hasattr(self.s, "cards_state") else []) if x.get("state") != "ready"],
            "live_cards": hasattr(self.s, "add_card"),
            # no card has the model and none is loading (load_at_start = off): nothing loads until a Load button or ./neo load
            "empty": empty,
            "can_empty": bool(self.s.may_empty() if hasattr(self.s, "may_empty") else getattr(self.s, "EMPTY_OK", False)),  # the last card can be taken off too
            # taken off after so many minutes without requests, and when; and the running limit (0: never)
            "idle_off": getattr(self.s, "IDLE_OFF", None), "idle_unload": getattr(getattr(self.s, "ARGS", None), "idle_unload", 0),
            # whether a request loads the model when no card has it: off, first, cards by number, or paused (unloaded by hand)
            "load_on_request": "paused" if getattr(self.s, "PAUSED", False) and getattr(self.s.ARGS, "load_on_request", "off") != "off"
                               else getattr(self.s.ARGS, "load_on_request", "off"),
        }
        return out

    def server_info(self):
        s = self.s
        a = s.ARGS
        c = conf.load(quiet=True) if conf else None
        version = conf.version() if conf else "?"
        model = os.path.basename(getattr(a, "model", "") or "")
        variant = next((k for k, mark in (("swift", "Swift"), ("q4", "UD-Q4_K_XL"), ("iq2s", "IQ2_S")) if mark in model), "ista")  # what runs, by its file
        return {"version": version, "variant": variant, "model": model,
                "context": s.POOL.workers[0].engine.n_ctx if s.POOL and s.POOL.workers and s.POOL.workers[0].engine else getattr(a, "ctx", None),
                "gpus": sorted({phys(w.gpu) for w in s.POOL.workers}) if s.POOL else [],
                "card_names": [f"{a}+{b}" if b is not None else str(a) for a, b in sorted({(phys(w.gpu), second(w)) for w in s.POOL.workers})] if s.POOL else [], "slots": getattr(a, "slots", 1), "index_bits": index_bits(),
                "balance": getattr(a, "balance", None), "prompt_order": getattr(a, "prompt_order", None), "images": getattr(s, "VISION", None) is not None,
                "host": getattr(a, "host", None), "port": getattr(a, "port", None), "key": bool(getattr(a, "api_key", None)),
                "managed": self.managed(), "hardware": self.hardware_ok()}

    def system(self, h, stored):
        c = conf.load(quiet=True) if conf else None
        drives = []
        seen = set()
        places = []
        if c:
            model = c.get("model") or ""
            places.append(("Models", os.path.dirname(model) if model else None))
            folder = c.get("conversations_folder") or os.path.join(conf.STATE, "conversations")
            places.append(("Stored conversations", folder if float(c.get("conversations_disk") or 0) > 0 else None))
        disks = h.get("disks") or {}
        for label, path in places:
            if not path:
                continue
            probe = path
            while probe and not os.path.exists(probe):
                probe = os.path.dirname(probe)
            if not probe:
                continue
            try:
                u = shutil.disk_usage(probe)
            except OSError:
                continue
            dev = telemetry.disk_of(probe)
            d = {"label": label, "path": path, "disk": dev, "total": u.total, "used": u.used, "free": u.free,
                 "read_mb": (disks.get(dev) or {}).get("read_mb"), "write_mb": (disks.get(dev) or {}).get("write_mb"),
                 "shared": dev in seen}
            if label == "Stored conversations" and stored:
                d["stored_bytes"], d["stored_limit"], d["stored"] = stored["bytes"], stored["bytes_limit"], stored["stored"]
            seen.add(dev)
            drives.append(d)
        return {"cpu": h.get("cpu"), "cpu_temp": h.get("cpu_temp"), "cpu_power": h.get("cpu_power"),
                "cpu_detail": h.get("cpu_detail"), "static": self.tel.static if self.tel else {},
                "ram_used": h.get("ram_used"), "ram_total": h.get("ram_total"),
                "swap_used": h.get("swap_used"), "swap_total": h.get("swap_total"),
                "disk_read_mb": h.get("disk_read_mb"), "disk_write_mb": h.get("disk_write_mb"), "drives": drives,
                "disks": disks}

    @staticmethod
    def other_card(g):
        """A card Neo does not use: what is on it, and whether the model could go there."""
        free = (g.get("mem_total") or 0) - (g.get("mem_used") or 0)
        p100 = "P100" in (g.get("name") or "")
        return {"gpu": g["index"], "hw": g, "p100": p100,
                "loadable": p100 and free > (11.3 if (g.get("mem_total") or 0) < 14 * 2 ** 30 else 15) * 2 ** 30 and (g.get("util") or 0) < 5}

    def warnings(self, h, cards, stored):
        """[{id, text}]: the id stays the same while the warning means the same thing, so the page can hide it for good."""
        out = []
        for n, g in [(c[a], c.get(b) or {}) for c in cards for a, b in (("gpu", "hw"), ("second", "hw2")) if c.get(a) is not None]:
            if g.get("temp") and g.get("temp_slowdown") and g["temp"] >= g["temp_slowdown"] - 5:
                out.append({"id": f"hot-{n}", "text": f"Card {n} is at {g['temp']} °C, near its slowdown point ({g['temp_slowdown']} °C)."})
            if g.get("reasons") and any("thermal" in x or "hardware slowdown" in x for x in g["reasons"]):
                out.append({"id": f"slow-{n}", "text": f"Card {n} is slowed down: {', '.join(g['reasons'])}."})
        if h.get("ram_total") and h.get("ram_used") and h["ram_used"] > 0.95 * h["ram_total"]:
            out.append({"id": "ram", "text": "Memory is nearly full; parked conversations may be dropped."})
        if h.get("swap_used") and h["swap_used"] > 1 << 30:
            out.append({"id": "swap", "text": f"{h['swap_used'] / 2 ** 30:.1f} GB of swap is in use, which slows the n-gram table down."})
        if stored and stored.get("bytes_limit") and stored["bytes"] > 0.95 * stored["bytes_limit"]:
            out.append({"id": "storage", "text": "The drive space for stored conversations is nearly used up; the oldest are dropped first."})
        if self.s.ARGS and getattr(self.s.ARGS, "host", "") not in ("127.0.0.1", "localhost", "::1") and not self.s.ARGS.api_key:
            out.append({"id": "open", "text": "The server answers the whole network without an API key."})
        return out

    # ---- settings and restart -----------------------------------------------------------------------
    def managed(self):
        """True when ./neo started this process, so the page can restart it."""
        if conf is None:
            return False
        st = conf.state("server") or {}
        ws = st.get("workers", []) if isinstance(st, dict) else st
        return any(isinstance(w, dict) and int(w.get("pid", -1)) == os.getpid() for w in ws)

    def settings(self):
        if conf is None:
            return {"error": "This server was not set up by ./neo, so its settings are not here."}
        c = conf.load(quiet=True) or {}
        vals = {k: c.get(k, conf.KEYS[k][0]) for k in OFFERED}
        vals.update({f"{m}.alias": c.get(f"{m}.alias", "") for m in conf.MODELS})
        vals["api_key"] = "set" if c.get("api_key") else ""
        try:
            from neolib import proc
            vals["service"] = "on" if proc.service_enabled() else "off"
        except Exception:  # noqa
            vals["service"] = None
        cards = []
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,pcie.link.width.max",
                                "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
            for line in r.stdout.strip().splitlines():
                i, n, m, wdt = [x.strip() for x in line.split(",")]
                cards.append({"index": int(i), "name": n, "mib": int(m), "width": wdt})
        except Exception:  # noqa
            pass
        live = sorted(LIVE)
        return {"values": vals, "help": {k: conf.KEYS[k][1] for k in OFFERED}, "live": live, "version": conf.version(),
                "index_bits": index_bits(),
                "managed": self.managed(), "cards": cards, "models": self.model_names(c), "hardware": self.hardware_ok(),
                "empty": bool(self.s.empty()) if hasattr(self.s, "empty") else False}

    @staticmethod
    def model_names(c):
        """The models and the names they have for apps unless one is chosen."""
        from neolib import models
        return [{"key": m, "short": models.VARIANTS[m].short, "quant": models.VARIANTS[m].quant, "name": conf.NAMES[m]} for m in conf.MODELS]

    def change(self, changes):
        """Saves each change through ./neo config (its checks and downloads); live ones also take effect now."""
        results = {}
        neo = os.path.join(ROOT, "neo")
        todo = list(changes.items())
        for i, (k, v) in enumerate(todo):
            if k in results and results[k]["ok"]:
                continue
            if k == "service":
                r = subprocess.run([neo, "service", "on" if str(v) == "on" else "off"], cwd=ROOT, capture_output=True, text=True,
                                   timeout=120, stdin=subprocess.DEVNULL)
                results[k] = {"ok": r.returncode == 0, "message": (r.stdout + r.stderr).strip()[-600:]}
                continue
            if k not in OFFERED and not (conf is not None and k in conf.OF_MODELS and k.endswith(".alias")):
                results[k] = {"ok": False, "error": f"The page does not change {k}."}
                continue
            why = "a setting is one text or number" if not isinstance(v, (str, int, float)) else self.not_from_here(k, str(v))
            if why:
                results[k] = {"ok": False, "message": why}
                continue
            # the key goes through the standard input: every user of the computer can read a command line. "--": a value may begin with a dash
            r = subprocess.run([neo, "config", "--", k, "-" if k == "api_key" and v else str(v)], cwd=ROOT, capture_output=True, text=True, timeout=3600,
                               input=str(v) + "\n" if k == "api_key" else "", env=dict(os.environ, NEO_YES="1"))
            text = (r.stdout + r.stderr).strip()
            ok = r.returncode == 0
            results[k] = {"ok": ok, "message": text[-600:]}
            if ok:
                self.apply_live(k, v)
        return results

    def apply_live(self, k, v):
        """A setting that was just saved (front.py: also in every model's process)."""
        self.live_one(k, v)

    def set_live(self, changes):
        """In a model's process: settings of the whole server that front.py has just saved."""
        for k, v in changes.items():
            if k == "storage" and self.s.POOL.workers:
                self.s.storage_on(str(v[0]), float(v[1]))
            if k == "park_gb" and self.s.POOL is not None and self.s.POOL.store is not None:  # the memory for conversations is shared by the models
                self.s.library().L.neo_store_budget(ctypes.c_void_p(self.s.POOL.store), ctypes.c_long(int(float(v) * 1e9)))  # typed: a plain number is cut to 32 bits
            if k == "disk_gb" and self.s.POOL is not None and self.s.POOL.workers:  # the drive space is shared too
                e = self.s.POOL.workers[0].engine
                if hasattr(e.L, "neo_disk_limit"):
                    e.L.neo_disk_limit(ctypes.c_void_p(e.h), ctypes.c_long(int(float(v) * 1e9)))
            if k in LIVE and k not in ("idle_unload", "load_on_request", "after_unload") and conf is not None:
                self.live_one(k, v)
        return {k: {"ok": True} for k in changes}

    def live_one(self, k, v):
        """A setting that has just been saved takes effect now, if it can."""
        if k == "api_key":
            self.s.ARGS.api_key = (conf.load(quiet=True) or {}).get("api_key") or None  # as it was saved
        if k == "reasoning":
            self.s.ARGS.reasoning_effort = str(v)
        if k in ("loop_guard", "loop_escalate"):  # read by every request
            c = conf.load(quiet=True) or {}
            setattr(self.s.ARGS, k, int(c[k]) if k == "loop_escalate" else c[k])
        if k == "balance" and hasattr(self.s, "set_balance"):
            self.s.set_balance((conf.load(quiet=True) or {})[k])
        if k == "prompt_order" and hasattr(self.s, "set_prompt_order"):
            self.s.set_prompt_order((conf.load(quiet=True) or {})[k])
        if k == "conversations_days" and hasattr(self.s, "set_forget_days"):
            self.s.set_forget_days(conf.seconds((conf.load(quiet=True) or {})[k]) / 86400)
        if k == "after_unload" and hasattr(self.s, "set_after_unload"):
            self.s.set_after_unload((conf.load(quiet=True) or {})[k])
        if k == "load_on_request" and hasattr(self.s, "set_load_on_request"):
            c = conf.load(quiet=True) or {}
            self.s.set_load_on_request("off" if c[k] == "off" else "first")
        if k == "idle_unload" and hasattr(self.s, "set_idle_unload"):
            self.s.set_idle_unload((conf.load(quiet=True) or {})[k])
        if k == "responses_mb" and hasattr(self.s, "responses_api"):
            self.s.responses_api.STORE.resize(float((conf.load(quiet=True) or {})[k]))
        if k == "image_encoder" and getattr(self.s, "VISION", None) is not None:
            self.s.VISION.on_card = (conf.load(quiet=True) or {})[k] == "card"
        if k in ("image_fetch", "image_max_mb") and getattr(self.s, "IMAGE_OPT", None) is not None:
            c = conf.load(quiet=True) or {}
            if k == "image_fetch":
                self.s.IMAGE_OPT.fetch = c[k] == "on"
            else:
                self.s.IMAGE_OPT.max_bytes = int(float(c[k]) * (1 << 20))

    @staticmethod
    def not_from_here(k, v):
        """Why the page may not set this, or "". Whoever has the API key, an app on another computer say, could otherwise have the server
        load a program file of its choice; everything else among the options is a value."""
        if k != "extra_args" or v == ((conf.load(quiet=True) or {}).get(k) if conf else None):
            return ""
        try:
            words = shlex.split(v)
        except ValueError as e:
            return f"extra_args: {e}"
        if any(w.startswith("--li") for w in words):  # --lib, and as argparse takes it shortened
            return "The page does not set --lib, the program file the server runs. In a terminal:  ./neo config extra_args '...'"
        return ""

    def restart_plan(self):
        """What a restart would stop and what it could keep: the page's question."""
        s = self.s
        with self.lock:
            running = [r for r in self.live.values() if r.phase in ("reading", "writing")]
            queued = [r for r in self.live.values() if r.phase == "queued"]
        parked, small, stored = 0, 0, None
        for w in (s.POOL.workers if s.POOL else []):
            if w.engine is None:
                continue
            for x in (w.engine.parked_list() if hasattr(w.engine, "parked_list") else []):
                parked += 1
                small += x["tokens"] < 2048
            if stored is None:
                stored = w.engine.stored()
        if not parked:
            ram = sum((w.engine.parked() or {}).get("parked", 0) for w in s.POOL.workers
                      if w.engine is not None and not getattr(w, "slot", 0)) if s.POOL else 0  # a card's slots share one list
            parked = ram
        return {"running": len(running), "queued": len(queued), "parked_ram": parked, "too_small": small,
                "storage": bool(stored) or bool(os.environ.get("NEO_PARK_DIR")), "can_attach": hasattr(s, "storage_on"), "managed": self.managed()}

    def quiesce(self, when, folder, gb):
        """Before a restart: no new requests; the answers in progress end (when "after": in their own time); storage goes on if folder is given."""
        s = self.s
        s.POOL.drain(3600 if when == "after" else 0)
        late = s.end_answers()  # "now": the answers being written are cut off
        if folder and not late:
            os.makedirs(folder, mode=0o700, exist_ok=True)
            s.storage_on(folder, float(gb))

    def restart(self, when, keep, attach_gb=None):
        s = self.s
        if not self.managed():
            return 409, {"error": "This server was not started by ./neo, so the page cannot restart it."}
        if self.restarting:
            return 409, {"error": "A restart is already on its way."}
        # the new settings must be able to start before this server stops: else nothing would be left running
        try:
            r = subprocess.run([os.path.join(ROOT, "neo"), "restart", "--check"], cwd=ROOT, capture_output=True, text=True,
                               timeout=120, stdin=subprocess.DEVNULL)
        except (OSError, subprocess.TimeoutExpired) as e:
            return 500, {"error": f"The settings could not be checked: {e}"}
        if r.returncode:
            return 400, {"error": "Not restarted, because the new settings cannot start:\n" + (r.stdout + r.stderr).strip()[-800:]}
        folder = None
        if keep and attach_gb and hasattr(s, "storage_on"):
            # storage on for this restart and after it: saved like any setting, switched on in this process before it ends
            r = self.change({"conversations_disk": str(float(attach_gb))})["conversations_disk"]
            if not r["ok"]:
                return 400, {"error": r["message"]}
            c = conf.load(quiet=True) or {}
            folder = c.get("conversations_folder") or os.path.join(conf.STATE, "conversations")
        self.restarting = {"when": when, "keep": bool(keep), "since": time.time()}
        s.KEEP_CONVERSATIONS = bool(keep)

        def run():
            try:
                self.quiesce(when, folder, attach_gb)
            except Exception as e:  # noqa: the restart goes ahead; the conversations are read again
                sys.stderr.write(f"monitor: before the restart: {e}\n")
            # ./neo restart stops this process (it stores the conversations on its way out) and starts the new one. Under
            # the systemd service it must run outside the service, or stopping the service would end it too.
            cmd = [os.path.join(ROOT, "neo"), "restart"]
            if os.environ.get("INVOCATION_ID") and shutil.which("systemd-run"):
                cmd = ["systemd-run", "--user", "--collect", "--quiet", "--property=KillMode=process", f"--working-directory={ROOT}", *cmd]
            subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             start_new_session=True)
        threading.Thread(target=run, daemon=True).start()
        return 200, {"ok": True}

    def card(self, action, gpu, second=None):
        """Loads the model on a card, or takes it off, while the server keeps serving."""
        s = self.s
        if not hasattr(s, "add_card"):
            return 409, {"error": "This server cannot change its cards while it runs; the page restarts it instead."}
        try:
            gpu = int(gpu)
            if action == "load":
                s.add_card(gpu, wait=False, **({} if second is None else {"second": int(second)}))
            elif action == "unload":
                threading.Thread(target=s.remove_card, args=(gpu,), kwargs={"wait": True, "by_hand": True}, daemon=True).start()
            else:
                return 400, {"error": "action is load or unload"}
        except Exception as e:  # noqa: EngineError and friends carry the reason
            return 409, {"error": str(e)}
        return 200, {"ok": True}

    def update_check(self):
        """The Advanced tab's "Check for updates": GitHub's latest release, asked now (never by itself)."""
        r = updates.check(conf.version() if conf else "?")
        if r.get("ok") and r.get("newer") and conf is not None:
            from neolib import update
            r["cannot"] = update.cannot() or ("" if self.managed() else "This server was not started by ./neo.")
        return r

    @staticmethod
    def update_state():
        """How far an update from this page is, or how it ended."""
        if conf is None:
            return {"running": False}
        from neolib import update
        return update.page_state()

    def update(self, back=False):
        """The page's "Update now" (back: "Go back"): ./neo update in a process of its own. It downloads the new version while this server goes on,
        waits for the answers in progress, stops the server, tests the new version and replaces the old one only if that went well."""
        if not self.managed():
            return 409, {"error": "This server was not started by ./neo, so it cannot update itself. In the Project Neo folder:  ./neo update"}
        from neolib import update
        with self.lock:
            now = update.page_state()
            if now["running"] or self.restarting or time.time() - getattr(self, "asked", 0) < 5:
                return 409, {"error": "An update or a restart is already on its way."}
            self.asked = time.time()
        why = update.cannot()
        if why:
            return 409, {"error": why}
        if back and not now["previous"]:
            return 409, {"error": "There is no earlier version to go back to."}
        cmd = [os.path.join(ROOT, "neo"), "update", "--page", *(["--rollback"] if back else [])]
        env = dict(os.environ, NEO_YES="1")
        for k in [k for k in env if k.startswith("NEO_") and k not in ("NEO_YES", "NEO_INSTALL", "NEO_PYTHON", "NEO_ROOT_OK")] + ["CUDA_DEVICE_ORDER"]:
            env.pop(k, None)  # this server's own settings are not the next one's
        if os.environ.get("INVOCATION_ID") and shutil.which("systemd-run"):  # outside the service, which the update stops
            cmd = ["systemd-run", "--user", "--collect", "--quiet", "--property=KillMode=process", f"--working-directory={ROOT}", "--setenv=NEO_YES=1",
                   f"--property=StandardOutput=append:{update.LOG}", f"--property=StandardError=append:{update.LOG}", *cmd]
        fd = os.open(update.LOG, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=fd, stderr=fd, start_new_session=True)
        finally:
            os.close(fd)
        return 200, {"ok": True}

    # ---- the hardware helper -------------------------------------------------------------------------
    def hardware_ok(self):
        try:
            with DIRECT.open(HARDWARE + "/state", timeout=0.5) as r:
                return r.status == 200
        except Exception:  # noqa
            return False

    def hardware(self, method, path, body=None):
        if not re.fullmatch(r"/[a-z]+", path):  # it goes into the address: nothing that could name another host
            return 404, {"error": "no route"}
        req = urllib.request.Request(HARDWARE + path, data=json.dumps(body).encode() if body is not None else None,
                                     method=method, headers={"Content-Type": "application/json"})
        try:
            with DIRECT.open(req, timeout=10) as r:
                return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            try:
                return e.code, json.loads(e.read() or b"{}")
            except ValueError:
                return e.code, {"error": str(e)}
        except Exception as e:  # noqa
            return 503, {"error": f"The hardware helper is not running ({e}). Turn it on with:  sudo ./neo hardware enable"}


def static(handler, path):
    """The page's own files: GET / and /web/... (no data, so no key)."""
    name = "index.html" if path in ("", "/") else path[len("/web/"):]
    full = os.path.realpath(os.path.join(WEB, name))
    if not full.startswith(os.path.realpath(WEB) + os.sep) or not os.path.isfile(full):
        return False
    with open(full, "rb") as f:
        data = f.read()
    handler.send_response(200)
    handler.send_header("Content-Type", (mimetypes.guess_type(full)[0] or "application/octet-stream") +
                        ("; charset=utf-8" if full.endswith((".html", ".js", ".css", ".svg")) else ""))
    handler.send_header("Content-Length", str(len(data)))
    handler.send_header("Cache-Control", "no-cache")
    handler.send_header("X-Content-Type-Options", "nosniff")
    handler.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
                        "object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'self'")
    handler.send_header("X-Frame-Options", "SAMEORIGIN")  # no other site can show the page inside its own and have it clicked
    handler.send_header("Referrer-Policy", "no-referrer")
    handler.end_headers()
    handler.wfile.write(data)
    return True
