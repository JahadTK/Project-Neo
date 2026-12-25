# The models that are loaded, and what loads, unloads and finds them (front.py is the HTTP side).
#
# Every model is loaded on its own: on one card, on several (a copy on each), or on two that work as one. What may go where is decided here, for
# the web page, ./neo load and requests alike.
import os
import sys
import threading
import time

import neo_server as S
import worker
from neolib import conf, fit, forget, models, proc, system
from neolib.ui import Stop


class No(Exception):
    """Something that cannot be done: the reason, and what else the page or ./neo should know (switch: it can, if something is unloaded first)."""

    def __init__(self, msg, code=409, **more):
        super().__init__(msg)
        self.code, self.more = code, more

    def answer(self):
        return self.code, dict(self.more, error=str(self))


def units(cards):
    """'0+1' -> [{0, 1}]; '0,1' -> [{0}, {1}]."""
    return [{int(x) for x in u.split("+")} for u in cards.split(",") if u]


def cards_of(cards):
    return {g for u in units(cards) for g in u}


def on(cards):
    return ("cards " if len(cards) > 1 else "card ") + cards.replace("+", " + ").replace(",", ", ")


def say(text):
    print(f"neo: {text}", file=sys.stderr, flush=True)


def told(e):
    return " ".join([str(e), *getattr(e, "todo", [])])


class Fleet:
    def __init__(self, lib):
        self.lib = lib
        self.mu = threading.RLock()
        self.up = {}         # model -> worker.Worker, in the order they were loaded
        self.leaving = {}    # model -> its copies that are being taken off while the others go on, as ["2"]
        self.failed = {}     # model -> why it could not be loaded, or how it ended
        self.paused = set()  # models unloaded by hand: with after_unload = wait no request loads them
        self.idle = {}       # model -> when it was unloaded for being idle
        self.asked = {}      # model -> when a request last had it loaded
        self.going = {}      # model -> the cards it is about to be loaded on: they are being made free, and it has no process yet
        self.job = None      # a function that says which download runs (front.getting)
        self.closing = False
        self.one = threading.Lock()  # one load at a time: each looks at what is free

    # ---- settings ----------------------------------------------------------------------------------------------------
    @staticmethod
    def conf():
        c = conf.load(quiet=True)
        if c is None:
            raise No("Project Neo is not set up here: run ./neo setup")
        return c

    def remember(self):
        """What is loaded is loaded again at the next start. When nothing is, the setting stays: ./neo load then loads what there was."""
        with self.mu:
            now = [(w.key, w.cards) for w in self.up.values() if not w.ending and w.ready_at]
            if now and not self.closing:
                c = self.conf()
                if conf.loaded(c) != now:
                    conf.save(conf.with_loaded(c, now))

    # ---- what there is -----------------------------------------------------------------------------------------------
    def cards(self, now=False):
        """The computer's cards, from the monitor's last reading (now: a card that looks taken there is asked itself): [{"gpu", "name", "mem_mib", "free_mib", "p100", "small", "model": whose it is,
        "foreign": another program uses it}]."""
        with self.mu:
            whose = {g: m for m, cards in self.going.items() for g in cards_of(cards)}
            whose.update({g: w.key for w in self.up.values() for g in cards_of(w.cards)})
        tel = (S.MON.last or {}).get("gpus") if S.MON else None
        if tel:
            got = [(g["index"], g.get("name") or "", (g.get("mem_total") or 0) >> 20, ((g.get("mem_total") or 0) - (g.get("mem_used") or 0)) >> 20) for g in tel]
        else:
            got = [(x["index"], x["name"], x["total"], x["free"]) for x in system.smi()[0]]
            now = False
        small, there, out = system.small_cards(), {x["index"] for x in system.known()}, []
        for g, name, total, free in sorted(got):
            if g not in there:
                continue
            p100 = "P100" in name
            least = system.VRAM_MIN_SMALL if g in small else system.VRAM_MIN[65536]
            out.append({"gpu": g, "name": name, "mem_mib": total, "free_mib": free, "p100": p100, "small": g in small, "model": whose.get(g),
                        "foreign": g not in whose and p100 and free < least})
        if now and any(x["foreign"] for x in out):
            free = {x["index"]: x["free"] for x in system.smi()[0]}
            for x in out:
                if x["foreign"] and x["gpu"] in free:
                    x["free_mib"] = free[x["gpu"]]
                    x["foreign"] = x["free_mib"] < (system.VRAM_MIN_SMALL if x["small"] else system.VRAM_MIN[65536])
        return out

    @staticmethod
    def given_back(cards, seconds=10):
        """Waits until the driver has given back the memory of a process that has gone, a moment later."""
        end, small = time.time() + seconds, system.small_cards()
        while time.time() < end:
            free = {x["index"]: x["free"] for x in system.smi()[0]}
            if all(free.get(g, 1 << 20) >= (system.VRAM_MIN_SMALL if g in small else system.VRAM_MIN[65536]) for g in cards):
                return
            time.sleep(0.3)

    @staticmethod
    def missing(c, m):
        """Bytes to download for a model that is not here: a table that another model has is not counted."""
        tables = {models.variant_of(conf.view(c, x)).table for x in conf.there(c)}
        return sum(models.SIZE[n] for n in models.variant_of(conf.view(c, m)).files() if n not in tables)

    def library(self):
        """Every model that Neo knows, as the page and ./neo show it."""
        c, job, out = self.conf(), self.job() if self.job else None, []
        with self.mu:
            up, failed, going = dict(self.up), dict(self.failed), dict(self.going)
        used = {x["gpu"]: x["mem_mib"] - x["free_mib"] for x in self.cards()}
        for m in conf.MODELS:
            w = up.get(m)
            d = w.view if w else conf.view(c, m)
            v = models.variant_of(d)
            get = job if job and job["model"] == m else None
            state = "loading" if m in going else w.state() if w else "getting" if get else "failed" if m in failed else "off"
            cards = going.get(m) or (w.cards if w else "")
            x = {"key": m, "title": v.title, "short": v.short, "quant": v.quant, "note": v.about, "name": d["alias"], "large": v.pair, "state": state, "cards": cards,
                 "there": bool(d["model"]) and not models.status(d)["missing"], "size": self.missing(c, m) if not d["model"] else sum(models.SIZE[n] for n in v.files()), "last": c[f"{m}.cards"],
                 "context": int(d["context"]), "slots": int(d["slots"]), "index": d["index_bits"], "index_bits": int(w.env.get("NEO_INDEX_BITS") or 32) if w else None,
                 "error": (w.error if w else "") or failed.get(m, ""), "paused": m in self.paused, "idle": self.idle.get(m), "leaving": list(self.leaving.get(m, ()))}
            if state == "loading":  # by the memory its cards hold; the last tenth is checking and warming up
                mine = cards_of(cards)
                x["progress"] = round(min(0.95, 0.05 + 0.85 * sum(used.get(g, 0) for g in mine) / max(1, 15000 * len(mine))), 2) if m not in going else 0.0
            elif get:
                x["progress"] = get["progress"]
            out.append(x)
        return out

    def limits(self):
        """The longest context for each model by index precision and conversations at once, alone on a card and on two as one: {model: {"one", "two"}}."""
        c = self.conf()
        with_ = lambda m, cards: {b: {str(n): x for n, x in t.items()} for b, t in fit.most_of(conf.view(c, m, cards), None).items()}
        big = next((str(x["gpu"]) for x in self.cards() if x["p100"] and not x["small"]), None)
        small = next((str(x["gpu"]) for x in self.cards() if x["small"]), None)
        return {m: {"one": with_(m, big or "0"), "two": with_(m, "0+1"), **({"small": with_(m, small)} if small and not models.VARIANTS[m].pair else {})} for m in conf.MODELS}

    def ready(self):
        with self.mu:
            ws = list(self.up.values())
        return [w for w in ws if w.state() == "ready"]

    # ---- loading -----------------------------------------------------------------------------------------------------
    def propose(self, m):
        """Cards for a model when none are named: those it had last if they are free, else the first free ones, else those it had last."""
        large, last, cards = models.VARIANTS[m].pair, self.conf()[f"{m}.cards"], {x["gpu"]: x for x in self.cards(now=True)}
        with self.mu:
            if m in self.up:
                return self.up[m].cards
        fits = [g for g, x in cards.items() if x["p100"] and not x["foreign"] and not (large and x["small"])]
        free = [g for g in fits if not cards[g]["model"]]
        if last and cards_of(last) <= set(fits) and (cards_of(last) <= set(free) or not free):
            return last
        use = free or fits
        if not use:
            raise No("No Tesla P100 was found." if not any(x["p100"] for x in cards.values()) else "This model needs a P100 with 16 GB that no other program uses."
                     if large else "No P100 is free: other programs use them.")
        return f"{use[0]}+{use[1]}" if large and len(use) > 1 else str(use[0])

    def plan(self, m, cards=None, options=None):
        """What loading model m on these cards means now: {"view", "settings", "add": cards that join those it has, "off": {model: its cards that must be
        made free}, "again": it is loaded and must start anew, "already"}. Raises No, or neolib's Stop."""
        c = dict(self.conf())
        if m not in conf.MODELS:
            raise No(f"There is no model {str(m)[:100]}. The models: {', '.join(conf.MODELS)}.", 400)
        v = models.VARIANTS[m]
        if not c[f"{m}.model"]:
            raise No(f"{models.cap(v.label)} is not on this computer yet ({self.missing(c, m) / 1e9:.1f} GB to download).", get=True, todo=[f"./neo get {m}"])
        for k, x in (options or {}).items():
            try:
                c[f"{m}.{k}"] = conf.check(f"{m}.{k}", x)
            except ValueError as e:
                raise No(f"{k}: {e}", 400) from None
        cards = conf.check("gpus", cards) if cards else self.propose(m)
        known = {x["gpu"]: x for x in self.cards(now=True)}
        for g in sorted(cards_of(cards)):
            if g not in known:
                raise No(f"Card {g} is not there. The cards here: {', '.join(map(str, known))}.", 400)
            if not known[g]["p100"]:
                raise No(f"Card {g} is a {known[g]['name']}, not a Tesla P100.", 400)
            if known[g]["foreign"]:
                raise No(f"Another program uses card {g}: only {known[g]['free_mib']} of its {known[g]['mem_mib']} MiB are free.")
        with self.mu:
            w = self.up.get(m)
            others = [x for x in self.up.values() if x.key != m]
        add, again = [], False
        if w is not None:
            same = all(w.view[k] == (c[f"{m}.{k}"] or c[k]) for k in ("context", "slots", "index_bits"))
            new = [u for u in cards.split(",") if u not in w.cards.split(",")]
            alike = ("+" in cards) == ("+" in w.cards) and not {g for u in new for g in cards_of(u)} & cards_of(w.cards)
            again = not (same and alike)
            if not again:  # a copy on more cards, beside those it has
                add, cards = new, ",".join(sorted(w.cards.split(",") + new, key=lambda u: min(cards_of(u))))
        d = conf.view(c, m, cards)
        conf.validate_model(d)
        proc.need(c, d)
        off = {x.key: ",".join(u for u in x.cards.split(",") if cards_of(u) & cards_of(cards)) for x in others if cards_of(x.cards) & cards_of(cards)}
        return {"view": d, "settings": c, "add": add, "again": again, "off": off, "already": w is not None and not again and not add}

    def load(self, m, cards=None, options=None, switch=False):
        """Loads a model by hand, beside the others. Returns at once; library() says how far it is. switch: what is in the way is unloaded first."""
        with self.mu:
            if self.closing:
                raise No("The server is stopping.", 503)
            if m in self.going:
                raise No(f"{m} is being loaded already.")
            p = self.plan(m, cards, options)
            d = p["view"]
            if p["already"]:
                now = self.up[m].state()
                if now == "unloading":
                    raise No(f"{m} is just being unloaded; try again when that is done.")
                return {"ok": True, "already": now == "ready", "cards": d["gpus"]}
            taken = [k for k, g in self.going.items() if cards_of(g) & cards_of(d["gpus"])]
            if taken:
                raise No(f"{taken[0]} is just being loaded there; try again when that is done.")
            for k in [*p["off"], *([m] if p["again"] or p["add"] else [])]:
                if self.leaving.get(k):
                    raise No(f"{k} is just being unloaded from {on(','.join(self.leaving[k]))}; try again when that is done.")
                s = self.up[k].state()
                if s not in ("ready", "failed"):
                    raise No(f"{k} is just being {'unloaded' if s == 'unloading' else 'loaded'}; try again when that is done.")
            if (p["off"] or p["again"]) and not switch:
                what = [f"{k} is unloaded from {on(g)}" for k, g in p["off"].items()]
                if p["again"]:
                    what.append(f"{m}, which is loaded on {on(self.up[m].cards)}, starts anew")
                raise No(f"Before that, {' and '.join(what)}.", switch=True, off=p["off"], again=p["again"])
            self.failed.pop(m, None)
            self.paused.discard(m)
            self.idle.pop(m, None)
            conf.save(p["settings"])  # the context and conversations at once chosen for it are its own from now on
            self.going[m] = d["gpus"]
            note = fit.memory_note([d] + [x.view for x in self.up.values() if x.key != m and x.key not in p["off"]])
        threading.Thread(target=self._load, args=(m, p), daemon=True, name=f"load {m}").start()
        slow = f"On one card this model streams a part of itself from system memory ({models.EXPERTS[m] / 1e9:.0f} GB): under half as fast as on two cards that work as one." \
            if models.VARIANTS[m].pair and not conf.paired(d) else ""
        return {"ok": True, "cards": d["gpus"], "note": slow or (note[1] if note else "")}

    def _load(self, m, p):
        with self.one:
            try:
                for k, g in p["off"].items():
                    self.take_off(k, g)
                if p["again"]:
                    self.take_off(m)
                if p["add"]:
                    self._add(m, p)
                else:
                    self.start(p["view"], by_hand=True)
            except Exception as e:  # noqa: BLE001 - told on the page and by ./neo load
                with self.mu:
                    self.failed[m] = told(e)
                say(f"{m} could not be loaded: {e}")
            finally:
                with self.mu:
                    self.going.pop(m, None)

    def _add(self, m, p):
        w = self.up[m]
        for u in p["add"]:
            a = [int(x) for x in u.split("+")]
            self.room(dict(p["view"], gpus=u))
            st, r = w.call("/neo/cards", {"action": "load", "gpu": a[0], "second": a[1] if len(a) > 1 else None}, timeout=30)
            if st != 200:
                raise No(r.get("error") if isinstance(r, dict) else str(r))
            while True:
                st, r = w.call("/neo/part")
                now = next((x for x in (r.get("cards") or [] if st == 200 else []) if x["gpu"] == a[0]), {})
                if now.get("state") == "ready":
                    break
                if now.get("state") == "failed" or w.error or w.ending:
                    raise No(now.get("error") or w.error or "it was unloaded meanwhile")
                time.sleep(0.3)
            with self.mu:
                w.cards = w.view["gpus"] = ",".join(sorted([*w.cards.split(","), u], key=lambda x: min(cards_of(x))))
        self.remember()

    @staticmethod
    def room(d):
        """Its cards have enough free memory (the driver gives it back a moment after a process has gone)."""
        end = time.time() + 15
        while True:
            try:
                return proc.card([d])
            except Stop:
                if time.time() > end:
                    raise
                time.sleep(0.5)

    def start(self, d, by_hand=False, waits=False):
        """Starts the process of the model of view d and, unless it waits for its first request, stays until it serves."""
        c, m = self.conf(), d["variant"]
        if not waits:
            self.room(d)
        with self.mu:
            if self.closing:
                raise No("The server is stopping.", 503)
            others = [w for w in self.up.values() if not w.ending]
            cmd, env = proc.worker(d, self.lib, [w.view for w in others], waits)
            share = self.share(c, [*(w.view for w in others), d])
            if share is not None:
                env["NEO_PARK_GB"] = f"{share:.1f}"
            w = self.up[m] = worker.Worker(m, d, cmd, env, lambda: S.ARGS.api_key, waits)
            self.going.pop(m, None)
            w.start()
        self.divide(share, others)
        say(f"loading {m} on {on(w.cards)}" + (" for a request" if waits else ""))
        if waits:
            return w
        while w.state() == "loading":
            time.sleep(0.3)
        if w.error:
            with self.mu:
                if self.up.get(m) is w:
                    del self.up[m]
            w.finished(5)
            raise No(w.error)
        say(f"{m} serves on {on(w.cards)}, {time.time() - w.t0:.0f} s")
        if by_hand:
            self.remember()
        return w

    @staticmethod
    def share(c, views):
        """GB of system memory for the conversations of each of these models, or None: one alone works it out itself (engine/src/api.cpp)."""
        if c["conversations_ram"] != "auto":
            return float(c["conversations_ram"]) / len(views)
        if len(views) == 1:
            return None
        free = system.ram()[0] - sum(models.experts_ram(d) for d in views) - 8e9
        tables = sum({models.variant_of(d).table: models.table_bytes(d) if c["ngram"] != "drive" else 0 for d in views}.values()) + 2e9 * len(views)
        # at least 2 GB each if there is room beside the experts: the n-gram tables give way a little (they are read from their files), while
        # without any a conversation could not be set aside or stored at all
        return max((free - tables) / 2 / len(views) / 1e9, 2.0 if free > 3e9 * len(views) else 0.0)

    @staticmethod
    def divide(share, ws):
        for w in ws if share is not None else ():
            if w.ready_at:
                threading.Thread(target=w.call, args=("/neo/live", {"park_gb": share}), daemon=True).start()

    # ---- unloading ---------------------------------------------------------------------------------------------------
    def unload(self, m, by_hand=True, cards=None):
        """Takes a model off its cards after its answers in progress; cards: only the copies there ("2", "0+1"), the others go on. Returns at once."""
        with self.mu:
            if self.up.get(m) is None:
                if self.failed.pop(m, None):
                    return {"ok": True}
                raise No(f"{m} is not loaded.")
            w = self.up[m]
            part = [u.strip() for u in str(cards or "").split(",") if u.strip()]
            wrong = [u for u in part if u not in w.cards.split(",")]
            if wrong:
                raise No(f"{m} has no copy on {on(','.join(wrong))}; it is loaded on {on(w.cards)}.")
            busy = self.leaving.get(m, [])
            part = [u for u in part if u not in busy]
            if cards and not part:
                return {"ok": True}  # on its way already
            if part and set(part) | set(busy) < set(w.cards.split(",")):
                if m in self.going:
                    raise No(f"{m} is just being loaded on another card; try again when that is done.")
                self.leaving[m] = [*busy, *part]
                threading.Thread(target=self.take_off, args=(m, ",".join(part)), kwargs={"by_hand": by_hand}, daemon=True, name=f"unload {m}").start()
                return {"ok": True}
            if by_hand:
                self.paused.add(m)
        threading.Thread(target=self.take_off, args=(m,), kwargs={"by_hand": by_hand}, daemon=True, name=f"unload {m}").start()
        return {"ok": True}

    def take_off(self, m, cards="", by_hand=False):
        """Frees these cards of a model (all: its process ends) after its answers in progress. New requests no longer go there."""
        with self.mu:
            w = self.up.get(m)
            if w is None:
                return
            part = [u for u in cards.split(",") if u]
            some = bool(part) and set(part) < set(w.cards.split(","))
            was, w.ending = w.ending, w.ending or not some
        if some:  # its other copies go on: its own process moves the conversations over
            with self.mu:
                self.leaving[m] = list(dict.fromkeys([*self.leaving.get(m, []), *part]))
            try:
                for u in part:
                    g = int(u.split("+")[0])
                    st, r = w.call("/neo/cards", {"action": "unload", "gpu": g}, timeout=30)
                    if st != 200:
                        raise No(r.get("error") if isinstance(r, dict) else str(r))
                    while w.alive() and any(x["gpu"] == g for x in ((w.call("/neo/part")[1] if w.alive() else None) or {}).get("cards", [])):
                        time.sleep(0.2)
                    with self.mu:
                        w.cards = w.view["gpus"] = ",".join(x for x in w.cards.split(",") if x != u)
                    say(f"{m} is unloaded from {on(u)}; it goes on on {on(w.cards)}")
            except No as e:
                say(f"{m} stays on {on(','.join(part))}: {e}")
                if not by_hand:
                    raise
                with self.mu:
                    self.failed[m] = told(e)
            finally:
                with self.mu:
                    self.leaving[m] = [u for u in self.leaving.get(m, []) if u not in part]
            if by_hand:
                self.remember()
            return
        if was:  # it is on its way already
            w.finished()
            return
        while w.alive() and w.working:
            time.sleep(0.1)
        w.stop()
        w.finished()
        self.given_back(cards_of(w.cards))
        with self.mu:
            if self.up.get(m) is w:
                del self.up[m]
            left = [x for x in self.up.values() if not x.ending]
        if left:
            self.divide(self.share(self.conf(), [x.view for x in left]), left)
        say(f"{m} is unloaded; {on(w.cards)} {'are' if len(w.cards) > 1 else 'is'} free")
        if by_hand:
            self.remember()

    def watch(self):
        """Once a second: models whose process broke, those a request should have loaded and did not, and those nobody uses (idle_unload)."""
        turn = 0
        while not self.closing:
            time.sleep(1.0)
            turn += 1
            if turn % 5 == 1:
                try:
                    self.drive()
                except Exception as e:  # noqa: BLE001 - the server goes on
                    say(f"the drive space for conversations: {e}")
            with self.mu:
                ws = [w for w in self.up.values() if not w.ending and w.key not in self.going]
            for w in ws:
                try:
                    self.look(w)
                except Exception as e:  # noqa: BLE001 - the server goes on
                    say(f"{w.key}: {e}")

    def drive(self):
        """conversations_disk is the space for all models together: each loaded one may use what the others leave (at least an equal part), and what
        models that are not loaded have there goes first."""
        c = self.conf()
        total = float(c["conversations_disk"]) * 1e9
        with self.mu:
            ws = {w.key: w for w in self.up.values()}
            busy = {*ws, *self.going}
        if total <= 0:
            return
        freed = forget.trim(c, total, busy)
        if freed:
            say(f"{freed / 1e9:.1f} GB of stored conversations of models that are not loaded were deleted, the oldest first (conversations_disk = {c['conversations_disk']})")
        use = {m: b for m, (_, b) in forget.used(c).items() if m in ws}
        for m, b in forget.shares(total, use).items() if use else ():
            w = ws[m]
            if w.state() == "ready" and abs(b - (w.disk[1] if w.disk[0] == w.p.pid else total)) > 0.05e9:
                if w.call("/neo/live", {"disk_gb": b / 1e9})[0] == 200:
                    w.disk = (w.p.pid, b)

    def look(self, w):
        limit, now = float(S.ARGS.idle_unload), time.time()
        state = w.state()
        if w.error and (w.ready_at or w.waits):  # (a load by hand tells of it itself: start)
            with self.mu:
                if self.up.get(w.key) is w:
                    del self.up[w.key]
                    self.failed[w.key] = w.error
            w.finished(5)
        elif w.waits and not w.ready_at and state == "loading" and now - w.t0 > 5 and not w.working:
            st, r = w.call("/neo/part")  # the request it was started for got an error, or has left
            cards = r.get("cards") or [] if st == 200 else []
            if st == 200 and not any(x["state"] in ("loading", "ready") for x in cards):
                why = next((x.get("error") for x in cards if x["state"] == "failed"), "")
                self.take_off(w.key)
                if why:
                    self.failed[w.key] = why
        elif limit > 0 and w.ready_at and not w.working and now - max(w.used, w.ready_at) > 60 * limit:
            say(f"no request for {w.key} for {limit:g} minutes (idle_unload)")
            self.idle[w.key] = now
            self.unload(w.key, by_hand=False)

    # ---- requests ----------------------------------------------------------------------------------------------------
    def route(self, name):
        """The worker for a request that names this model. A name no model has, or none, goes to the model that was loaded first."""
        c = self.conf()
        m = conf.by_name(c, name) if isinstance(name, str) else None
        with self.mu:
            ws = [w for w in self.up.values() if not w.ending and not w.error]
            w = self.up.get(m) if m else next((w for w in ws if w.ready_at), None) or next(iter(ws), None)
            if w is not None and w in ws:
                return w
            if self.closing:
                raise No("The server is stopping.", 503, what="stopping")
            who = conf.view(c, m)["alias"] if m else "No model"
            if w is not None and w.ending:
                raise No(f"{who} is just being unloaded.", 503)
            if m in self.going or not m and self.going:
                raise No(f"{who if m else 'The model'} is still loading; try again in a moment.", 503, what="model_loading")
            here = ", ".join(x.name for x in ws)
            if m and not c[f"{m}.model"]:
                raise No(f"{who} is not on this computer (./neo get {m})." + (f" Loaded: {here}." if here else ""), 404)
            how, wake = S.ARGS.load_on_request, m or next(iter([k for k, _ in conf.loaded(c)]), None)
            start = f"{who} is {'not ' if m else ''}loaded"
            by_hand = f"load it on the web page or with ./neo load{' ' + m if m else ''}"
            also = f" Loaded: {here}." if here else ""
            if how == "off" or wake is None or not c[f"{wake}.model"]:
                late = " It was unloaded because nobody used it (idle_unload)." if wake in self.idle else ""
                raise No(f"{start}: {by_hand}.{late}{also}", 503)
            if wake in self.paused and S.ARGS.after_unload == "wait":
                raise No(f"{start}. It was unloaded by hand, so requests do not load it until it is loaded by hand again: {by_hand} "
                         f"(after_unload = wait).{also}", 503)
            if wake in self.failed and time.time() - self.asked.get(wake, 0) < 30:  # whoever asks every second must not keep a card busy with it
                raise No(f"{start}, and could not be loaded: {self.failed[wake]}{also}", 503)
            try:
                d = self.for_request(wake, how)
                self.asked[wake] = time.time()
                self.failed.pop(wake, None)
                self.idle.pop(wake, None)
                return self.start(d, waits=True)
            except (No, Stop) as e:
                raise No(f"{start}, and cannot be loaded for this request: {e}{also}", 503) from None

    def for_request(self, m, how):
        """The view to load a model with for a request: only on cards that nobody uses, so a request never takes a card from another model."""
        c, large, cards = self.conf(), models.VARIANTS[m].pair, {x["gpu"]: x for x in self.cards(now=True)}
        free = [g for g, x in cards.items() if x["p100"] and not x["foreign"] and not x["model"] and not (large and x["small"])]
        last = c[f"{m}.cards"]
        if how == "last" and last:
            busy = sorted(cards_of(last) - set(free))
            if busy:
                raise No(f"{on(','.join(map(str, busy)))} {'are' if len(busy) > 1 else 'is'} in use.")
            use = last
        elif not free:
            raise No("no P100 is free.")
        else:
            use = f"{free[0]}+{free[1]}" if (large or "+" in last) and len(free) > 1 else str(free[0])
        d = conf.view(c, m, use)
        conf.validate_model(d)
        proc.need(c, d)
        proc.card([d])
        return d

    def listed(self):
        """The views of the models for /v1/models: those that are loaded first, then the others on this computer, so that an app can be set up for each once."""
        c = self.conf()
        with self.mu:
            ws = [w for w in self.up.values() if not w.ending and not w.error]
        more = conf.there(c)
        return [w.view for w in ws] + [conf.view(c, m) for m in more if m not in [w.key for w in ws]]

    # ---- the end -----------------------------------------------------------------------------------------------------
    def close(self, keep=True):
        with self.mu:
            self.closing = True
            ws = list(self.up.values())
        for w in ws:
            w.stop(keep)
        for w in ws:
            w.finished()
