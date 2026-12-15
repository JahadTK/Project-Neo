"""GET /metrics against a running server: the Prometheus text format, the figures it must have, counters that count, and
the API key. Standard library only.

    python3 server/tests/test_metrics.py http://127.0.0.1:8094 [API_KEY]
"""
import http.client
import json
import re
import sys
import time
from urllib.parse import urlparse

U = urlparse(sys.argv[1])
KEY = sys.argv[2] if len(sys.argv) > 2 else ""
AUTH = {"Authorization": "Bearer " + KEY} if KEY else {}
bad = 0
LINE = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{([a-zA-Z_][a-zA-Z0-9_]*="(?:[^"\\]|\\.)*"(,[a-zA-Z_][a-zA-Z0-9_]*="(?:[^"\\]|\\.)*")*)?\})? '
                  r'(-?[0-9.eE+-]+|NaN|[+-]Inf)$')
NEEDED = ["neo_requests_total", "neo_requests_running", "neo_requests_waiting", "neo_prompt_tokens_total",
          "neo_prompt_tokens_read_total", "neo_generated_tokens_total", "neo_decode_tokens_per_second", "neo_images_total",
          "neo_conversations_parked", "neo_conversations_stored", "neo_gpu_memory_used_bytes", "neo_gpu_temperature_celsius",
          "neo_gpu_power_watts", "neo_card_busy", "neo_info"]


def ok(cond, name, detail=""):
    global bad
    bad += not cond
    print(("ok    " if cond else "FAIL  ") + name + (f"   {detail}" if detail != "" else ""), flush=True)


def get(path, head=None):
    c = http.client.HTTPConnection(U.hostname, U.port, timeout=60)
    c.request("GET", path, headers=AUTH if head is None else head)
    r = c.getresponse()
    b = r.read()
    c.close()
    return r.status, r.getheader("Content-Type"), b.decode()


def scrape():
    s, ct, text = get("/metrics")
    samples, types = {}, {}
    malformed = []
    for ln in text.splitlines():
        if ln.startswith("# TYPE "):
            _, _, name, kind = ln.split(" ", 3)
            types[name] = kind
        elif ln.startswith("#") or not ln:
            continue
        else:
            m = LINE.match(ln)
            if not m:
                malformed.append(ln)
                continue
            samples.setdefault(m.group(1), []).append((m.group(3) or "", float(m.group(5))))
    return s, ct, samples, types, malformed


def total(samples, name, label=None):
    return sum(v for lab, v in samples.get(name, []) if label is None or label in lab)


def main():
    s, ct, a, types, malformed = scrape()
    ok(s == 200, "GET /metrics", s)
    ok(ct.startswith("text/plain") and "version=0.0.4" in ct, "content type of the text format", ct)
    ok(not malformed, "every sample line parses", malformed[:3])
    ok(all(n in types for n in a), "every metric has its TYPE line")
    missing = [n for n in NEEDED if n not in a]
    ok(not missing, "the figures asked for are there", missing)
    gpus = {lab for lab, _ in a.get("neo_gpu_memory_used_bytes", [])}
    ok(any('neo="1"' in g for g in gpus), "per-card VRAM of Neo's own cards", sorted(gpus))
    # a request moves the counters
    body = json.dumps({"messages": [{"role": "user", "content": "Count from one to five."}], "max_tokens": 40,
                       "temperature": 0, "reasoning_effort": "off"})
    c = http.client.HTTPConnection(U.hostname, U.port, timeout=600)
    c.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json", **AUTH})
    r = json.loads(c.getresponse().read())
    c.close()
    time.sleep(0.2)
    _, _, b, _, _ = scrape()
    d = total(b, "neo_requests_total") - total(a, "neo_requests_total")
    ok(d == 1, "neo_requests_total counts the request", d)
    dg = total(b, "neo_generated_tokens_total") - total(a, "neo_generated_tokens_total")
    ok(dg == r["usage"]["completion_tokens"], "neo_generated_tokens_total counts its tokens", f"{dg} / {r['usage']['completion_tokens']}")
    dp = total(b, "neo_prompt_tokens_total") - total(a, "neo_prompt_tokens_total")
    ok(dp == r["usage"]["prompt_tokens"], "neo_prompt_tokens_total counts its prompt", f"{dp} / {r['usage']['prompt_tokens']}")
    dr = total(b, "neo_prompt_tokens_read_total") - total(a, "neo_prompt_tokens_read_total")
    ok(dr == r["timings"]["prompt_n"], "neo_prompt_tokens_read_total counts what was read", f"{dr} / {r['timings']['prompt_n']}")
    if KEY:
        s, _, _ = get("/metrics", head={})
        ok(s == 401, "without the API key: 401", s)
        s, _, _ = get("/metrics", head={"Authorization": "Bearer wrong"})
        ok(s == 401, "with a wrong key: 401", s)
    print("PASS" if not bad else f"FAIL ({bad})")
    sys.exit(1 if bad else 0)


main()
