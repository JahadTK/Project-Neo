# Project Neo's server: one address, one web page, and any number of models behind it.
#
#   front.py --port 8094 --lib PATH [--host ...] [--no-load]        (./neo start runs it: setup/neolib/proc.py, command)
#
# It runs no model itself. Each model that is loaded has a process of its own (worker.py) on the cards chosen for it (fleet.py). A request goes to
# the model it names; /v1/models describes each: its name, context, what it can do and how it reasons.
import argparse
import os
import signal
import subprocess
import sys
import threading
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "setup"))
import anthropic_api  # noqa: E402
import fleet  # noqa: E402
import metrics  # noqa: E402
import monitor  # noqa: E402
import neo_server as S  # noqa: E402
import serving  # noqa: E402
from fleet import No, cards_of  # noqa: E402
from neolib import conf, forget, models, proc  # noqa: E402
from neolib.ui import Stop  # noqa: E402

FLEET = None


def card_of(d):
    """One model of /v1/models: what an app needs to know to use it."""
    v = models.variant_of(d)
    w = FLEET.up.get(d["variant"])
    now = {"ready": "loaded", "loading": "loading"}.get(w.state(), "unloaded") if w else "loading" if d["variant"] in FLEET.going else "unloaded"
    return dict(S.model_card(d["alias"], int(d["context"]), d["images"] == "on", f"{v.short} {v.quant}", v.quant), status={"value": now})  # as llama-server's router says it


# ---- downloads -------------------------------------------------------------------------------------------------------

def getting():
    """The download that runs: {"model", "progress"}, or None."""
    j = conf.state("getting")
    if not j or not proc.alive(j):
        return None
    have = 0
    for p in j["paths"]:
        q = next((q for q in (p, p + ".part") if os.path.exists(q)), None)
        have += os.path.getsize(q) if q else 0
    return {"model": j["model"], "progress": round(min(0.99, have / max(1, j["size"])), 3)}


def get(m):
    """Downloads a model's files, or finds them on this computer (./neo get MODEL), in a process of its own."""
    if m not in conf.MODELS:
        raise No(f"There is no model {str(m)[:100]}.", 400)
    if getting():
        raise No("A download is running already.")
    path = os.path.join(conf.STATE, "get.log")
    FLEET.failed.pop(m, None)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        p = subprocess.Popen([os.path.join(conf.HOME, "neo"), "get", m], cwd=conf.HOME, env=dict(proc.clean_env(), NEO_YES="1"), stdin=subprocess.DEVNULL,
                             stdout=fd, stderr=fd, start_new_session=True)
    finally:
        os.close(fd)

    def end():
        if p.wait():
            with open(path, encoding="utf-8", errors="replace") as f:
                why = f.read().split("Stopped:", 1)[-1].strip()
            FLEET.failed[m] = "It could not be downloaded: " + (why or "see .neo/get.log")[:400]
    threading.Thread(target=end, daemon=True).start()
    return {"ok": True}


# ---- the page's figures of all models ----------------------------------------------------------------------------------

class Monitor(monitor.Monitor):
    records, dirty, kept = None, False, 0.0  # {"write" | "read": {"rate", "time"}}, in .neo/records.json

    def _sample(self):
        super()._sample()
        ws = [w for w in list(FLEET.up.values()) if w.ready_at and not w.ending and (w.working or time.time() - w.used < 5)]
        got = [r["speeds"] for w in ws for st, r in [w.call("/neo/part", timeout=2)] if st == 200 and r.get("speeds")]
        self.record(got)
        if got:
            self.know([g["now"] for g in got])

    def record(self, got):
        """The highest speeds so far, each over all models, cards and conversations together, as the page's two numbers. got: each model's speeds."""
        if self.records is None:
            self.records = conf.state("records") or {}
        spans = [x for g in got for x in g["read_spans"]]
        read = monitor.read_total(spans) if sum(n for *_, n in spans) >= monitor.ENOUGH_R else 0
        for kind, rate in ("write", sum(g["write"] for g in got)), ("read", read):
            if rate > (self.records.get(kind) or {}).get("rate", 0) + 0.05:
                self.records[kind] = {"rate": round(rate, 1), "time": time.time()}
                self.dirty = True
        if self.dirty and time.time() - self.kept > 5:
            conf.save_state("records", self.records)
            self.dirty, self.kept = False, time.time()

    def stats(self, query):
        d = super().stats(query)
        ws = [w for w in list(FLEET.up.values()) if w.ready_at and not w.ending]
        q, got = "?" + "&".join(f"{k}={v}" for k, v in query.items()) if query else "", [None] * len(ws)

        def ask(i):
            st, r = ws[i].call("/neo/stats" + q, timeout=5)
            got[i] = r if st == 200 else None
        ts = [threading.Thread(target=ask, args=(i,), daemon=True) for i in range(len(ws))]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        for i, (w, c) in enumerate(zip(ws, got)):
            if c is not None:
                add(d, c, w, "abcdefgh"[i % 8])
        d["cards"].sort(key=lambda x: x["gpu"])
        d["library"], d["gpus"] = FLEET.library(), FLEET.cards()
        states = {x["state"] for x in d["library"]}
        d["ready"], d["empty"] = "ready" in states, not {"ready", "loading"} & states
        used = {g for x in d["cards"] for g in (x["gpu"], x.get("second"))}
        d["other_cards"] = [x for x in d["other_cards"] if x["gpu"] not in used]
        d["requests"] = sorted(d["requests"], key=lambda r: (r.get("phase") == "done", -(r.get("time") or 0)))[:int(query.get("requests", 8))]
        self.stored(d)
        d["records"] = self.records or conf.state("records") or {}
        d["totals"].pop("read_spans", None)
        d["load_on_request"], d["after_unload"], d["idle_unload"] = S.ARGS.load_on_request, S.ARGS.after_unload, S.ARGS.idle_unload
        return d

    @staticmethod
    def stored(d):
        """The conversations on the drive, of the loaded models and of the others, against the one limit."""
        c = FLEET.conf()
        limit = float(c["conversations_disk"]) * 1e9
        if limit <= 0:
            d["totals"]["stored"] = None
            return
        use, up = forget.used(c), {x["model"] for x in d["cards"]}
        s = d["totals"]["stored"] or dict.fromkeys(("stored", "bytes_written", "bytes_read", "writes", "reads", "evictions", "refused", "damaged", "last_write_ms", "last_read_ms"), 0)
        s["stored"] += sum(n for m, (n, _) in use.items() if m not in up)
        s["bytes"], s["bytes_limit"] = sum(b for _, b in use.values()), int(limit)
        d["totals"]["stored"] = s
        for x in d["system"]["drives"]:
            if x["label"] == "Stored conversations":
                x["stored_bytes"], x["stored_limit"], x["stored"] = s["bytes"], s["bytes_limit"], s["stored"]
        d["warnings"] = [w for w in d["warnings"] if w["id"] != "storage"]  # each process knows only its own part
        if s["bytes"] > 0.95 * limit:
            d["warnings"].append({"id": "storage", "text": "The drive space for stored conversations is nearly used up; the oldest are dropped first."})

    def restart_plan(self):
        d = dict(super().restart_plan(), storage=float(FLEET.conf()["conversations_disk"]) > 0, can_attach=True)
        for w in FLEET.ready():
            st, c = w.call("/neo/restart-plan")
            for k in ("running", "queued", "parked_ram", "too_small") if st == 200 else ():
                d[k] += c[k]
        return d

    def quiesce(self, when, folder, gb):
        FLEET.closing = True
        end = time.time() + (3600 if when == "after" else 8)
        while time.time() < end and any(w.working for w in list(FLEET.up.values())):
            time.sleep(0.2)
        for w in FLEET.ready() if folder else ():
            w.call("/neo/live", {"storage": [os.path.join(folder, w.key), gb]}, timeout=600)

    def apply_live(self, k, v):
        for w in list(FLEET.up.values()):  # there first: a new API key counts for the next call
            w.call("/neo/live", {k: v}, timeout=60)
        c = conf.load(quiet=True) or {}
        if k == "conversations_days":
            S.FORGET_SOON.set()
        if k == "api_key":
            S.ARGS.api_key = c.get("api_key") or None
        elif k in ("idle_unload", "load_on_request", "after_unload", "reasoning"):
            setattr(S.ARGS, {"reasoning": "reasoning_effort"}.get(k, k), c[k])
            if k in ("load_on_request", "after_unload"):
                FLEET.paused.clear()

    def server_info(self):
        c = conf.load(quiet=True) or {}
        return {"version": conf.version(), "variant": "", "model": "", "balance": c.get("balance"), "prompt_order": c.get("prompt_order"),
                "gpus": sorted({g for w in list(FLEET.up.values()) for g in cards_of(w.cards)})}


def add(d, c, w, mark):
    """The figures c of the process of worker w, added to d (both are monitor.Monitor.stats)."""
    for k in ("cards", "queue", "requests"):
        for y in c[k]:
            y["model"], y["name"] = w.key, w.name
        d[k] += c[k]
    for r in c["requests"]:
        r["id"] = f"{mark}{r['id']}"  # each process counts for itself
    d["requests_kept"] += c["requests_kept"]
    a, b = d["totals"], c["totals"]
    drafted = (a["drafted"] or 0) + (b["drafted"] or 0)
    a["draft"] = ((a["draft"] or 0) * (a["drafted"] or 0) + (b["draft"] or 0) * (b["drafted"] or 0)) / drafted if drafted else None
    a["drafted"], a["writing"] = drafted, (a["writing"] or 0) + (b["writing"] or 0)
    a["read_spans"] = [*(a.get("read_spans") or []), *(b.get("read_spans") or [])]
    a["reading"] = monitor.read_total(a["read_spans"])
    a["parked_ram"] = {k: (a["parked_ram"].get(k) or 0) + (b["parked_ram"].get(k) or 0) for k in {**a["parked_ram"], **b["parked_ram"]}}
    if b["stored"]:
        a["stored"] = {k: ((a["stored"] or {}).get(k) or 0) + (b["stored"].get(k) or 0) for k in b["stored"]}
    old, k, used = c["series"], 0, {g for y in c["cards"] for g in (y["gpu"], y.get("second")) if g is not None}
    for p in d["series"]:  # one reading a second in both
        while k + 1 < len(old) and abs(old[k + 1]["t"] - p["t"]) <= abs(old[k]["t"] - p["t"]):
            k += 1
        if old and abs(old[k]["t"] - p["t"]) < 1.5:
            q = old[k]
            p.update(write=(p["write"] or 0) + (q["write"] or 0), cards={**p["cards"], **q["cards"]}, slots={**p["slots"], **q["slots"]})
            if p.get("power"):  # this process has no cards: Neo's are those of the models' processes (a copy: the reading is kept)
                p["power"] = dict(p["power"], neo=(p["power"].get("neo") or 0) + sum(p["power"]["each"].get(g) or 0 for g in used))
    x, y = d.get("energy") or {}, c.get("energy")
    if y:  # watts of the cards that Neo uses, and of the processor once; tokens of the same last minute
        cpu = y.get("cpu", 0)
        watts, tok = x.get("watts", cpu) + y["watts"] - cpu, x.get("tokens", 0) + y["tokens"]
        d["energy"] = dict(y, watts=watts, tokens=tok, tok_per_wh=tok / (watts / 60) if watts and tok else None)
    rows = {r["gpu"]: r["segments"] for r in d["timeline"]}
    for r in c["timeline"]:
        rows[r["gpu"]] = sorted(rows.get(r["gpu"], []) + r["segments"], key=lambda s: s[1])
    d["timeline"] = [{"gpu": g, "segments": v} for g, v in sorted(rows.items())]
    known = {z["id"] for z in d["warnings"]}
    d["warnings"] += [z for z in c["warnings"] if z["id"] not in known and z["id"] != "open"]
    if c.get("counters") and d.get("counters"):
        for part in ("totals", "finishes"):
            for k2, v in c["counters"][part].items():
                d["counters"][part][k2] = d["counters"][part].get(k2, 0) + v
        for part in ("running", "waiting"):
            d["counters"][part] += c["counters"][part]


# ---- HTTP ------------------------------------------------------------------------------------------------------------

ASKS = ("/v1/messages", "/v1/messages/count_tokens", "/v1/chat/completions", "/chat/completions", "/v1/completions", "/completions", "/completion")
OPTIONS = ("context", "slots", "index_bits")


class Handler(S.Handler):
    QUIET = (*S.Handler.QUIET, "/neo/models", "/neo/plan")

    def _no(self, e):
        code, r = e.answer()
        return self._fail(code, r["error"], "server_error" if code == 503 else "invalid_request_error",
                          r.get("what") or ("model_not_loaded" if code == 503 else "model_not_found"))

    def route(self, path, p, body):
        """A POST for a model: passed on to the one it names."""
        if path not in ASKS and not path.startswith(("/v1/responses", "/responses")):
            return self._fail(404, f"There is nothing at {path or '/'}.", what="not_found")
        try:
            w = FLEET.route(p.get("model"))
        except No as e:
            return self._no(e)
        return w.forward(self, body)

    def _kept(self, path):
        """A stored response (GET, DELETE): the model that keeps it answers, or one of them says that nobody does."""
        rid, ws = path.split("responses", 1)[1].strip("/").split("/")[0], FLEET.ready()
        if not rid or not ws:
            return S.responses_api.serve(S, self, path)
        plain = rid.replace("_", "").replace("-", "").isalnum()
        w = next((w for w in ws if len(ws) > 1 and plain and w.call(f"/v1/responses/{rid}")[0] == 200), ws[0])
        return w.forward(self)

    def do_GET(self):
        path = self.path.split("?")[0].rstrip("/")
        self._which(path)
        if (path == "" or path.startswith("/web/")) and monitor.static(self, path):
            return None
        if path == "/health":
            return self.health()
        if not self._allowed():
            return None
        try:
            if path in ("/v1/models", "/models") or path.startswith("/v1/models/"):
                return self.models(path[len("/v1/models/"):] if path.startswith("/v1/models/") else None)
            if path.startswith(("/v1/responses", "/responses")):
                return self._kept(path)
            if path.startswith("/neo/"):
                return self._neo_get(path)
            if path == "/metrics":
                b = metrics.render(S.MON).encode()
                self.send_response(200)
                self.send_header("Content-Type", metrics.CONTENT_TYPE)
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)
                return None
            if path == "/stats":  # one model's counters: ?model=NAME, or those of the one that was loaded first
                name = next((x[6:] for x in self.path.partition("?")[2].split("&") if x.startswith("model=")), None)
                m, ws = conf.by_name(FLEET.conf(), name), FLEET.ready()
                w = next((w for w in ws if m in (None, w.key)), None)
                if w is not None:
                    return w.forward(self)
                late = bool(FLEET.going) or any(w.state() == "loading" for w in list(FLEET.up.values()))
                return self._fail(503, "The model is still loading." if late else "No model is loaded.", "server_error", "model_loading" if late else "model_not_loaded")
        except No as e:
            return self._no(e)
        except (ConnectionError, TimeoutError):
            self.close_connection = True
            return self.log_message("the client closed the connection")
        return self._fail(404, f"There is nothing at {path or '/'}.", what="not_found")

    def health(self):
        ws = list(FLEET.up.values())
        hs = [w.health() for w in ws]
        names = {w.name: h[0] for w, h in zip(ws, hs)}
        c = FLEET.conf()
        for m in list(FLEET.going):
            names[conf.view(c, m)["alias"]] = "loading"
        more = {"images": S.ARGS.images, "models": names, "failed": [{"model": m, "error": e} for m, e in {**FLEET.failed, **{w.key: w.error for w in ws if w.error}}.items()]}
        if "ready" in names.values():
            return self._json(200, {"status": "ok", "loaded": True, "busy": sum(h[1] for h in hs), "waiting": sum(h[2] for h in hs), **more})
        return self._json(503, {"status": "loading" if "loading" in names.values() else "empty", "loaded": False, **more})

    def models(self, one):
        """/v1/models, or one of them: OpenAI's shape with OpenRouter's fields, or Anthropic's for a request with anthropic-version."""
        ds = FLEET.listed()
        if one is not None:
            m = conf.by_name(FLEET.conf(), one)
            ds = [d for d in ds if d["variant"] == m]
            if not ds:
                return self._fail(404, f"There is no model {one[:100]} here; /v1/models lists those there are.", what="model_not_found")
        if self._anth:
            cards = [dict(anthropic_api.model(d["alias"], int(d["context"]) - S.CTX_RESERVE - 1, d["images"] == "on"), display_name=card_of(d)["name"]) for d in ds]
            return self._json(200, cards[0] if one is not None else {"data": cards, "has_more": False, "first_id": cards[0]["id"] if cards else None,
                                                                    "last_id": cards[-1]["id"] if cards else None})
        cards = [card_of(d) for d in ds]
        return self._json(200, cards[0] if one is not None else {"object": "list", "data": cards})

    def do_DELETE(self):
        path = self.path.split("?")[0].rstrip("/")
        self._which(path)
        if not self._allowed():
            return None
        if path.startswith(("/v1/responses/", "/responses/")):
            return self._kept(path)
        return self._fail(404, f"There is nothing to delete at {path or '/'}.", what="not_found")

    def _neo_get(self, path):
        if path == "/neo/models":
            return self._json(200, {"models": FLEET.library(), "cards": FLEET.cards(), "limits": FLEET.limits(), "load_on_request": S.ARGS.load_on_request,
                                    "after_unload": S.ARGS.after_unload})
        return super()._neo_get(path)

    def _neo_post(self, path, p):
        opt = {k: str(p[k]) for k in OPTIONS if p.get(k) not in (None, "")}
        try:
            if path == "/neo/load":
                return self._json(200, FLEET.load(str(p.get("model") or ""), p.get("cards") or None, opt, bool(p.get("switch"))))
            if path == "/neo/plan":  # what loading would do, while one chooses
                r = FLEET.plan(str(p.get("model") or ""), p.get("cards") or None, opt)
                return self._json(200, {k: r[k] for k in ("off", "again", "add", "already")} | {"cards": r["view"]["gpus"]})
            if path == "/neo/unload":
                return self._json(200, FLEET.unload(str(p.get("model") or ""), cards=p.get("cards") or None))
            if path == "/neo/get":
                return self._json(200, get(str(p.get("model") or "")))
        except No as e:
            return self._json(*e.answer())
        except Stop as e:
            return self._json(409, {"error": str(e), "todo": e.todo})
        except ValueError as e:
            return self._json(400, {"error": str(e)})
        if path == "/neo/conversations":
            return self._json(200, {"conversations": self.conversations(), **self.unused()})
        if path == "/neo/forget" and "pick" in p:
            if not isinstance(p["pick"], list) or not all(isinstance(x, dict) and isinstance(x.get("ids"), list) and all(isinstance(i, str) for i in x["ids"]) for x in p["pick"]):
                return self._json(400, {"error": "pick: a list of {model, ids}, from /neo/conversations"})
            return self._json(200, self.forget_these(p["pick"]))
        if path == "/neo/forget":
            return self._json(200, dict(self.forget(bool(p.get("dry")), self.unused()["unused_s"] if p.get("unused") else 0), **self.unused()))
        return super()._neo_post(path, p)

    @staticmethod
    def unused():
        """What the page's "Delete unused" buttons take (conversations_unused)."""
        v = FLEET.conf().get("conversations_unused") or "0"
        return {"unused": v if " " in v or v == "0" else f"{v} day{'s' if v != '1' else ''}", "unused_s": conf.seconds(v)}

    @staticmethod
    def resting(c):
        """[(model, its folder)] of the models that are not loaded, and of what versions before 1.0 left ("")."""
        up = {w.key for w in list(FLEET.up.values())}
        return [(m, d) for m, d in zip(("", *conf.MODELS), forget.folders(c)) if m not in up]

    @classmethod
    def conversations(cls):
        """Every conversation that no request uses, the one used last first (neo_server.conversations), with its model."""
        out = []
        for w in list(FLEET.up.values()):
            st, r = w.call("/neo/conversations", {}, timeout=60)
            out += [dict(x, model=w.key) for x in r.get("conversations", [])] if st == 200 else []
        for m, d in cls.resting(FLEET.conf()):
            for x in forget.listed(d):
                out.append({"name": monitor.short(S.key_of(x["start"])) if x["start"] else None, "where": ["drive"], "gpu": None, "tokens": x["tokens"], "bytes": 0,
                            "drive_bytes": x["bytes"], "age": x["age"], "ids": ["f:" + x["file"]], "model": m})
        return sorted(out, key=lambda x: x["age"])

    @classmethod
    def forget_these(cls, pick):
        total, want = dict.fromkeys(("memory", "memory_bytes", "stored", "stored_bytes"), 0), {}
        for x in pick:
            want.setdefault(str(x.get("model") or ""), []).extend(x["ids"])
        for w in list(FLEET.up.values()):
            ids = want.pop(w.key, None)
            st, r = w.call("/neo/forget", {"ids": ids}, timeout=600) if ids else (0, {})
            for k in total if st == 200 else ():
                total[k] += r.get(k) or 0
        for m, d in cls.resting(FLEET.conf()):
            n, b = forget.delete(d, {i[2:] for i in want.get(m, ()) if i.startswith("f:")})
            total["stored"] += n
            total["stored_bytes"] += b
        return total

    @staticmethod
    def forget(dry, older=0.0):
        """Conversations nobody uses now, and nobody used for `older` seconds: of the loaded models by their processes, of the others in their folders."""
        c, total = FLEET.conf(), dict.fromkeys(("memory", "memory_bytes", "stored", "stored_bytes", "responses", "running"), 0)
        up = list(FLEET.up.values())
        for w in up:
            st, r = w.call("/neo/forget", {"dry": dry, "older": older}, timeout=600)
            for k in total if st == 200 else ():
                total[k] += r.get(k) or 0
        busy = {os.path.join(forget.folder(c), w.key) for w in up}
        for d in forget.folders(c):
            if d not in busy:
                n, b = forget.stored(d, older, dry)
                total["stored"] += n
                total["stored_bytes"] += b
        return total


def forget_resting():
    """conversations_days for the models that are not loaded; a loaded one's process sees to its own (neo_server.forget_watch)."""
    old = conf.seconds(FLEET.conf().get("conversations_days"))
    if old <= 0:
        return 0
    with FLEET.one:  # no model begins to load meanwhile, whose process would have the files open
        n = sum(forget.stored(d, old)[0] for _, d in Handler.resting(FLEET.conf()))
    if n:
        fleet.say(f"deleted {n} stored conversations of models that are not loaded, unused for longer than conversations_days")
    return n


def forget_watch():
    S.FORGET_SOON.wait(60)
    while True:
        S.FORGET_SOON.clear()  # set when the setting changes (Monitor.apply_live)
        try:
            forget_resting()
        except Exception as e:  # noqa: BLE001 - the server goes on
            fleet.say(f"conversations_days: {e}")
        old = conf.seconds((conf.load(quiet=True) or {}).get("conversations_days"))
        S.FORGET_SOON.wait(min(3600, max(30, old / 10)) if old else 3600)


def main():
    global FLEET
    ap = argparse.ArgumentParser(description="Project Neo's server for any number of models (./neo start)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8094)
    ap.add_argument("--lib", required=True, help="the engine library that the models' processes use")
    ap.add_argument("--no-load", action="store_true", help="load nothing at the start (load_at_start = off)")
    ap.add_argument("--stop-grace", type=float, default=8)
    ap.add_argument("--api-key", default=os.environ.get("NEO_API_KEY", ""))
    ap.add_argument("--no-key-on-network", action="store_true")
    ap.add_argument("--allowed-host", action="append", metavar="NAME")
    ap.add_argument("--web-origin", action="append", metavar="ORIGIN")
    a = ap.parse_args()
    if not serving.is_local(a.host) and not a.api_key and not a.no_key_on_network:
        sys.exit(f"neo: cannot start: --host {a.host} opens the server to the network, and there is no API key. Set NEO_API_KEY, or add --no-key-on-network "
                 "if that is really what you want.")
    c = conf.load(quiet=True)
    if c is None:
        sys.exit("neo: cannot start: Project Neo is not set up here (./neo setup)")
    S.ARGS = types.SimpleNamespace(**vars(a), alias="", model="", ctx=None, slots=1, balance=c["balance"], prompt_order=c["prompt_order"], reasoning_effort=c["reasoning"],
                                   idle_unload=c["idle_unload"], load_on_request=c["load_on_request"], after_unload=c["after_unload"], images=c["images"] == "on")
    FLEET = fleet.Fleet(a.lib)
    FLEET.job = getting
    first = [] if a.no_load else conf.views(c)
    FLEET.going.update({d["variant"]: d["gpus"] for d in first})
    try:
        srv = S.Server((a.host, a.port), Handler)
    except OSError as e:
        sys.exit(f"neo: cannot start: cannot listen on {a.host}:{a.port}: {e.strerror}")
    S.MON = Monitor(S)
    stopping = threading.Event()

    def stop(sig, frame):
        if stopping.is_set():  # a second time: at once
            os._exit(0)
        stopping.set()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def begin():  # one after another: the first one answers while the next one loads
        for d in first:
            with FLEET.one:
                try:
                    FLEET.start(d)
                except Exception as e:  # noqa: BLE001 - the others are loaded all the same
                    FLEET.failed[d["variant"]] = fleet.told(e)
                    fleet.say(f"{d['variant']} could not be loaded: {e}")
                finally:
                    FLEET.going.pop(d["variant"], None)
        FLEET.watch()
    threading.Thread(target=begin, daemon=True).start()
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    threading.Thread(target=forget_watch, daemon=True).start()
    print(f"Project Neo server on {a.host}:{a.port}" + ("" if first else " with no model loaded: ./neo load or the web page loads one"), file=sys.stderr, flush=True)
    while not stopping.wait(3600):
        pass
    FLEET.close(S.KEEP_CONVERSATIONS)
    os._exit(0)


if __name__ == "__main__":
    main()
