#!/usr/bin/env python3
"""variants.py: how long a model file thinks, and whether it gets known answers right (ISTA against Swift, setup's variants).

  variants.py run URL MODEL.gguf OUT.jsonl [--max 16384]
      Every reasoning-on prompt of bench/hesitation_prompts.json and every prompt of bench/known_answers.json, greedy,
      reasoning on (xhigh), one after the other. One JSON line per answer: reasoning tokens and answer tokens (counted with
      the model's tokenizer), time to the whole answer, decode rate, and for known answers whether the final ANSWER line is
      right. Resumes: ids already in OUT are skipped. Needs the server's Python packages (for the tokenizer).
  variants.py report LABEL=OUT.jsonl LABEL=OUT.jsonl
      A markdown table of both, and the per-prompt ratio of reasoning tokens (paired, same prompts).
"""
import json
import os
import re
import statistics as st
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ASK = "\n\nThink it through, then end your reply with one line of the form ANSWER: <answer>, with nothing after it."


def prompts():
    h = [dict(p, kind="open") for p in json.load(open(os.path.join(HERE, "hesitation_prompts.json"), encoding="utf-8")) if p["think"]]
    k = [dict(p, kind="known", prompt=p["prompt"] + ASK) for p in json.load(open(os.path.join(HERE, "known_answers.json"), encoding="utf-8"))]
    return h + k


def norm(s):
    s = s.strip().strip("*").strip().rstrip(".").lower()
    s = re.sub(r"(\d)\s*°?\s*c$", r"\1", s)  # 37 °C
    s = re.sub(r"\\boxed\{(.*)\}", r"\1", s)
    s = re.sub(r"[\s,$`]|degrees?|°|%|minutes?|hours?|seconds?|cm\^?2?|square centimetres?", "", s)
    return s.replace("\\(", "").replace("\\)", "").replace("\\frac{2}{15}", "2/15")


def right(content, answers):
    m = re.findall(r"ANSWER:\s*(.+)", content)
    return bool(m) and norm(m[-1]) in {norm(a) for a in answers}


def run(url, model, out, mx):
    sys.path.insert(0, os.path.join(HERE, "..", "server"))
    import solo_server as s
    tok = s.build_tokenizer(s.read_gguf_kv(model))[0]
    n = lambda t: len(tok.encode(t, add_special_tokens=False).ids) if t else 0  # noqa: E731
    done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
    for p in prompts():
        if p["id"] in done:
            continue
        body = {"model": "x", "messages": [{"role": "user", "content": p["prompt"]}], "max_tokens": mx, "temperature": 0.0,
                "top_k": 1, "top_p": 1.0, "seed": 1, "reasoning_effort": "xhigh",
                "chat_template_kwargs": {"enable_thinking": True}}
        req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t = time.time()
        with urllib.request.urlopen(req, timeout=7200) as f:
            res = json.load(f)
        secs = time.time() - t
        ch = res["choices"][0]
        msg = ch["message"]
        rec = {"id": p["id"], "kind": p["kind"], "finish": ch.get("finish_reason"), "secs": round(secs, 2),
               "reasoning_tokens": n(msg.get("reasoning_content")), "answer_tokens": n(msg.get("content")),
               "n_gen": res["usage"]["completion_tokens"], "decode": res["timings"]["predicted_per_second"],
               "reasoning": msg.get("reasoning_content") or "", "content": msg.get("content") or ""}
        if p["kind"] == "known":
            rec["right"] = right(rec["content"], p["answer"])
        with open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"{p['id']}: reasoning {rec['reasoning_tokens']}, answer {rec['answer_tokens']}, {rec['secs']} s, {rec['finish']}"
              + (f", right {rec['right']}" if "right" in rec else ""), flush=True)


def report(pairs):
    data = {}
    for lp in pairs:
        label, path = lp.split("=", 1)
        data[label] = {r["id"]: r for r in map(json.loads, open(path)) if r}
    known_ans = {p["id"]: p["answer"] for p in json.load(open(os.path.join(HERE, "known_answers.json"), encoding="utf-8"))}
    for d in data.values():  # graded again here, so a fix to the grading applies to stored answers too
        for i, r in d.items():
            if i in known_ans:
                r["right"] = right(r["content"], known_ans[i])
    labels = list(data)
    common = sorted(set.intersection(*(set(d) for d in data.values())))
    print(f"{len(common)} prompts in common\n")
    print("| | " + " | ".join(labels) + " |\n| --- |" + " ---: |" * len(labels))
    for name, f in (("reasoning tokens, mean", lambda r: r["reasoning_tokens"]), ("answer tokens, mean", lambda r: r["answer_tokens"]),
                    ("time to the whole answer, mean (s)", lambda r: r["secs"]), ("decode rate, mean (tokens/s)", lambda r: r["decode"])):
        print(f"| {name} | " + " | ".join(f"{st.mean(f(data[L][i]) for i in common):.1f}" for L in labels) + " |")
    print("| reasoning tokens, median | " + " | ".join(f"{st.median(data[L][i]['reasoning_tokens'] for i in common):.0f}" for L in labels) + " |")
    print("| cut off at the token limit | " + " | ".join(str(sum(data[L][i]['finish'] == 'length' for i in common)) for L in labels) + " |")
    known = [i for i in common if data[labels[0]][i]["kind"] == "known"]
    print(f"| known answers right (of {len(known)}) | " + " | ".join(str(sum(data[L][i].get('right', False) for i in known)) for L in labels) + " |")
    if len(labels) == 2:
        a, b = labels
        rat = [data[b][i]["reasoning_tokens"] / data[a][i]["reasoning_tokens"] for i in common if data[a][i]["reasoning_tokens"]]
        tt = [data[b][i]["secs"] / data[a][i]["secs"] for i in common]
        print(f"\n{b} / {a}, per prompt: reasoning tokens median {st.median(rat):.2f} (geometric mean "
              f"{st.geometric_mean(rat):.2f}), time to answer median {st.median(tt):.2f}; {b} shorter on "
              f"{sum(r < 1 for r in rat)} of {len(rat)}")
        for kind in ("open", "known"):
            ids = [i for i in common if data[a][i]["kind"] == kind]
            print(f"  {kind}: {a} {st.mean(data[a][i]['reasoning_tokens'] for i in ids):.0f}, "
                  f"{b} {st.mean(data[b][i]['reasoning_tokens'] for i in ids):.0f} reasoning tokens on average ({len(ids)} prompts)")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        mx = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else 16384
        run(sys.argv[2], sys.argv[3], sys.argv[4], mx)
    else:
        report(sys.argv[2:])
