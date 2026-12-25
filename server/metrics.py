"""GET /metrics: the server's figures in the Prometheus text format (version 0.0.4).

Everything here comes from what the web page already collects (monitor.Monitor: the requests, one hardware reading a
second, and each card's engine counters); nothing is measured twice and nothing touches an answer. Counters run from the
server's start. Like every other path but /health and the page's static files, it needs the API key when one is set.
"""
import time

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"


def _esc(v):
    return str(v).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


class _Out:
    def __init__(self):
        self.lines = []
        self.seen = set()

    def add(self, name, kind, help_, value, labels=None):
        """One sample; the HELP and TYPE lines once per metric, before its first sample. None values are left out."""
        if value is None:
            return
        if name not in self.seen:
            self.seen.add(name)
            self.lines.append(f"# HELP {name} {help_}")
            self.lines.append(f"# TYPE {name} {kind}")
        lab = "{" + ",".join(f'{k}="{_esc(v)}"' for k, v in labels.items()) + "}" if labels else ""
        if isinstance(value, bool):
            value = int(value)
        self.lines.append(f"{name}{lab} {value:.6g}" if isinstance(value, float) else f"{name}{lab} {value}")

    def text(self):
        return "\n".join(self.lines) + "\n"


def render(mon):
    """The /metrics page of monitor.Monitor `mon`."""
    s = mon.s
    q = {"requests": 1, "window": 1, "graph": 30, "counters": 1}
    st = mon.stats(q)  # front.py: of all models
    o = _Out()
    info = st["server"]
    o.add("neo_info", "gauge", "Project Neo: version, model and variant (always 1)", 1,
          {"version": info.get("version") or "?", "model": info.get("model") or "", "variant": info.get("variant") or ""})
    o.add("neo_up_seconds", "gauge", "Seconds since the server started", time.time() - mon.t0)
    o.add("neo_ready", "gauge", "1 when every card has its model loaded", bool(st["ready"]))
    fin, tot, run, wait = (st["counters"][k] for k in ("finishes", "totals", "running", "waiting"))
    for how in sorted(set(fin) | {"stop", "length", "error"}):
        o.add("neo_requests_total", "counter", "Requests answered, by how they ended (stop, length, tool_calls and the like as "
              "the engine saw them; error; cancelled: the client left)", fin.get(how, 0), {"finish": how})
    o.add("neo_requests_running", "gauge", "Requests reading their prompt or writing", run)
    o.add("neo_requests_waiting", "gauge", "Requests waiting for a card", wait)
    o.add("neo_prompt_tokens_total", "counter", "Prompt tokens of the requests answered", tot.get("prompt", 0))
    o.add("neo_prompt_tokens_read_total", "counter", "Prompt tokens actually read (the rest was reused from the running, "
          "parked or stored conversation)", tot.get("read", 0))
    o.add("neo_generated_tokens_total", "counter", "Tokens written", tot.get("written", 0))
    o.add("neo_prompt_seconds_total", "counter", "Seconds spent reading prompts (image encoding left out)", round(tot.get("read_s", 0.0), 3))
    o.add("neo_generation_seconds_total", "counter", "Seconds spent writing", round(tot.get("write_s", 0.0), 3))
    o.add("neo_draft_tokens_total", "counter", "Tokens drafted (MTP and n-gram lookup)", tot.get("drafted", 0))
    o.add("neo_draft_accepted_tokens_total", "counter", "Drafted tokens the model accepted", tot.get("accepted", 0))
    o.add("neo_images_total", "counter", "Images in the prompts answered", tot.get("images", 0))
    o.add("neo_images_encoded_total", "counter", "Images encoded (the others were reused)", tot.get("images_encoded", 0))
    totals = st["totals"]
    o.add("neo_decode_tokens_per_second", "gauge", "Writing speed now, all cards together", float(totals.get("writing") or 0.0))
    o.add("neo_prompt_tokens_per_second", "gauge", "Prompt reading speed over the requests read in the last minute",
          float(totals["reading"]) if totals.get("reading") else None)
    pr = totals.get("parked_ram") or {}
    o.add("neo_conversations_parked", "gauge", "Conversations parked in system memory", pr.get("ram", 0))
    o.add("neo_conversations_parked_bytes", "gauge", "System memory the parked conversations use", pr.get("ram_bytes", 0))
    o.add("neo_conversations_parked_budget_bytes", "gauge", "System memory parked conversations may use", pr.get("ram_budget", 0))
    stored = totals.get("stored")
    o.add("neo_conversations_stored", "gauge", "Conversations stored on the drive (0 with storage off)", (stored or {}).get("stored", 0))
    if stored:
        o.add("neo_conversations_stored_bytes", "gauge", "Bytes of the stored conversations", stored.get("bytes"))
        o.add("neo_conversations_stored_limit_bytes", "gauge", "The storage limit", stored.get("bytes_limit"))
    # each card: Neo's own and the others the hardware reading sees
    for m in st.get("library") or []:
        o.add("neo_model_ready", "gauge", "1 when the model is loaded", m["state"] == "ready", {"model": m["name"], "variant": m["key"]})
    for c in st["cards"]:
        g = {"gpu": c["gpu"], **({"model": c["model"]} if c.get("model") else {})}
        o.add("neo_card_busy", "gauge", "1 while the card serves a request", bool(c["busy"]), g)
        o.add("neo_card_slots", "gauge", "Conversations the card can serve at once", len(c.get("slots") or [0]), g)
        o.add("neo_card_conversations_running", "gauge", "Conversations the card is serving now (reading or writing)",
              sum(x["phase"] != "idle" for x in c.get("slots") or []), g)
        if c.get("shared"):
            o.add("neo_card_steps_total", "counter", "Writing steps of all conversations (cards with several slots)", c["shared"]["steps"], g)
            o.add("neo_card_shared_steps_total", "counter", "Steps of the model that several conversations shared", c["shared"]["shared_steps"], g)
        o.add("neo_card_requests_total", "counter", "Requests the card has served", c["served"], g)
        o.add("neo_card_decode_tokens_per_second", "gauge", "The card's writing speed now", float(c["rate"] or 0.0), g)
        o.add("neo_card_conversations_parked", "gauge", "Conversations parked by this card", c.get("parked_here", 0), g)
    hw = [(c["gpu"], c.get("hw"), True) for c in st["cards"]] + [(x["gpu"], x.get("hw"), False) for x in st.get("other_cards") or []]
    for gpu, h, mine in hw:
        if not h:
            continue
        g = {"gpu": gpu, "neo": "1" if mine else "0"}
        o.add("neo_gpu_memory_used_bytes", "gauge", "VRAM in use (NVML)", h.get("mem_used"), g)
        o.add("neo_gpu_memory_total_bytes", "gauge", "VRAM of the card (NVML)", h.get("mem_total"), g)
        o.add("neo_gpu_temperature_celsius", "gauge", "Card temperature", h.get("temp"), g)
        o.add("neo_gpu_power_watts", "gauge", "Card power draw", h.get("power"), g)
        o.add("neo_gpu_power_limit_watts", "gauge", "Card power limit", h.get("power_limit"), g)
        o.add("neo_gpu_utilization_percent", "gauge", "Card utilization", h.get("util"), g)
        o.add("neo_gpu_sm_clock_mhz", "gauge", "Card SM clock", h.get("sm_clock"), g)
    sysinfo = st.get("system") or {}
    o.add("neo_cpu_utilization_percent", "gauge", "Processor utilization", sysinfo.get("cpu"))
    o.add("neo_cpu_temperature_celsius", "gauge", "Processor package temperature", sysinfo.get("cpu_temp"))
    o.add("neo_cpu_power_watts", "gauge", "Processor package power", sysinfo.get("cpu_power"))
    o.add("neo_memory_used_bytes", "gauge", "System memory in use", sysinfo.get("ram_used"))
    o.add("neo_memory_total_bytes", "gauge", "System memory", sysinfo.get("ram_total"))
    return o.text()
