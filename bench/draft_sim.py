#!/usr/bin/env python3
"""Where drafts fail, and what another way of drafting would give, replayed from traces of the engine. Standard library only.

    NEO_DRAFT_TRACE=all.txt NEO_DRAFT_CHAINS=5: the server records, for every token, what the MTP block proposes five tokens ahead
    NEO_DRAFT_TRACE=plain.txt: ... the windows as they are drafted today, with their times

    python3 bench/draft_sim.py costs plain.txt                the time of a step by its tokens, and of a drafted token
    python3 bench/draft_sim.py table all.txt all.json         accepted drafts by source, place, kind of text and confidence
    python3 bench/draft_sim.py sim all.txt all.json           tokens per second of each policy, and the upper bounds

all.json: the results file of draft_kinds.py from the same run (kinds and temperatures, in order)."""
import collections
import json
import math
import sys

# ms of a step of n tokens (forward, sampling, commit, MTP catch-up) and of one MTP draft: `costs` prints them
COST = [0, 11.5, 15.2, 19.5, 22.4, 27.0, 31.0, 35.5, 38.9, 45.0, 48.6, 52.5, 55.5, 60.3, 64.0, 68.0, 73.0]
MTP = 0.9


def load(path, meta):
    """requests: {kind, temp, prompt, toks, mtp}; toks[j]: the j-th token decided; mtp[j]: (token, probability) proposed for toks[j + 1], ..."""
    reqs, cur = [], None
    for line in open(path):
        if line[-1] != "\n":
            break  # the server was stopped while it wrote
        f = line.split()
        if f[0] == "P":
            cur = {"temp": float(f[1]), "prompt": [int(x) for x in f[4:]], "toks": [], "mtp": []}
            reqs.append(cur)
        elif f[0] == "S":
            cur["toks"].append(int(f[2]))
            cur["mtp"].append([(int(a), float(b)) for a, b in zip(f[3::2], f[4::2])])
    info = json.load(open(meta, encoding="utf-8"))
    assert len(info) == len(reqs), (len(info), len(reqs))
    for r, m in zip(reqs, info):
        r["kind"] = m["kind"]
        assert abs(r["temp"] - m["temp"]) < 1e-6
    return reqs


class Lookup:
    """The engine's index over prompt and answer, for every position of one request."""

    def __init__(self, r, g=3):
        self.seq = r["prompt"] + r["toks"]
        self.n0 = len(r["prompt"])
        self.g = g
        self.idx = collections.defaultdict(list)
        self.done = 0

    def find(self, j, extra=(), maxlen=15, tries=32):
        """after toks[j] (and the drafts extra): (length of the match, what followed)"""
        n, g = self.n0 + j, self.g  # position of the last token
        for i in range(max(self.done, g - 1), n):
            self.idx[tuple(self.seq[i - g + 1:i + 1])].append(i)
        self.done = max(self.done, n)
        s = self.seq
        ctx = s[max(0, n - 70):n + 1] + list(extra)
        best, bm = -1, 0
        for e in reversed(self.idx.get(tuple(ctx[-g:]), [])[-tries:]):
            m = 0
            while m < 64 and m < len(ctx) and e - m >= 0 and s[e - m] == ctx[-1 - m]:
                m += 1
            if m > bm:
                best, bm = e, m
        if best < 0:
            return 0, []
        return bm, s[best + 1:min(best + 1 + maxlen, n + 1)]


def n_ok(d, toks, j):
    k = 0
    while k < len(d) and j + 1 + k < len(toks) and d[k] == toks[j + 1 + k]:
        k += 1
    return k


def best_len(avail, a):
    best, bv, e, ak = 0, 1 / COST[1], 1.0, 1.0
    for k in range(1, min(avail, 15) + 1):
        ak *= a
        e += ak
        if e / COST[k + 1] > bv:
            bv, best = e / COST[k + 1], k
    return best


class Today:
    """the engine before this change"""

    def __init__(self, gate=0.7, mmax=3):
        self.s, self.t = [6, 5], [10, 10]
        self.gate, self.mmax = gate, mmax

    def plan(self, r, j, lk):
        m, d = lk.find(j)
        d = d[:2 * m]
        if d:
            d = d[:best_len(len(d), self.s[1] / self.t[1])]
        if d:
            return d, 0, "lookup"
        kmax = min(self.mmax, max(1, best_len(self.mmax, self.s[0] / self.t[0])))
        n = 0
        for k, (tok, p) in enumerate(r["mtp"][j][:kmax]):
            n += 1
            if k > 0 and p < self.gate:
                break
            d.append(tok)
            if p < self.gate:
                break
        return d, n, "mtp"

    def learn(self, src, K, a):
        i = src == "lookup"
        self.s[i] = self.s[i] * 0.97 + a
        self.t[i] = self.t[i] * 0.97 + a + (a < K)


def run(reqs, make, cost=None):
    """plays the requests with one policy object for all (as a server does); returns per (temp, kind) sums"""
    cost = cost or COST
    out = collections.defaultdict(lambda: [0, 0.0, 0, 0, 0])
    pol = make()
    for r in reqs:
        lk, j, toks = Lookup(r), 0, r["toks"]
        if getattr(pol, "fresh", False):
            pol.__init__(*pol.args)
        o = out[r["temp"], r["kind"]]
        while j < len(toks) - 1:
            d, nm, s = pol.plan(r, j, lk)
            d = d[:15]
            a = n_ok(d, toks, j)
            if d:
                pol.learn(s, len(d), a)
            o[0] += a + 1
            o[1] += cost[len(d) + 1] + MTP * nm
            o[2] += 1
            o[3] += len(d)
            o[4] += a
            j += a + 1
    return out


def oracle(reqs, mmax):
    """the least time possible when it is known beforehand which drafts will be accepted"""
    out = collections.defaultdict(lambda: [0, 0.0, 0, 0, 0])
    for r in reqs:
        toks = r["toks"]
        c = r["mtp"]
        lk = Lookup(r)
        n = len(toks)
        opts = []
        for j in range(n):
            m = n_ok([x[0] for x in c[j][:mmax]], toks, j)
            l = n_ok(lk.find(j)[1], toks, j)
            o = [(0, COST[1])] + [(k, COST[k + 1] + MTP * k) for k in range(1, m + 1)] + [(k, COST[k + 1]) for k in range(1, min(l, 15) + 1)]
            opts.append(o)
        best = [0.0] * (n + 20)
        for j in range(n - 1, -1, -1):
            best[j] = min(t + best[min(n, j + k + 1)] for k, t in opts[j])
        o = out[r["temp"], r["kind"]]
        o[0] += n
        o[1] += best[0]
        o[2] += 1
    return out


def show(name, out, kinds, temps):
    for t in temps:
        a = [out[t, k] for k in kinds]
        n, ms, st, dr, ac = (sum(x[i] for x in a) for i in range(5))
        print(f"{name:<34} t{t:g} {1e3 * n / ms:6.1f} |" + "".join(f" {1e3 * x[0] / x[1]:6.1f}" for x in a) +
              (f" | {dr / st:4.2f} drafted {ac / st:4.2f} accepted/step {ac / max(dr, 1):.3f} {ms / st:5.1f} ms" if dr else ""))


def costs(path):
    steps, drafts, temp = collections.defaultdict(list), collections.defaultdict(list), 0
    for line in open(path):
        f = line.split()
        if f[0] == "P":
            temp = float(f[1])
        if f[0] == "T" and line[-1] == "\n":
            K, look = int(f[2]), int(f[4])
            steps[temp, K + 1].append(float(f[6]))
            if not look:
                drafts[temp, K].append(float(f[5]))
    for name, d in (("step of {} tokens", steps), ("drafting, {} proposed", drafts)):
        for (t, n), v in sorted(d.items()):
            print(f"temp {t:g}, {name.format(n):<24} {len(v):6d} times, mean {sum(v) / len(v):6.2f} median {sorted(v)[len(v) // 2]:6.2f} ms")


def table(reqs):
    kinds = list(dict.fromkeys(r["kind"] for r in reqs))
    temps = sorted({r["temp"] for r in reqs})
    for t in temps:
        print(f"\nMTP block, temp {t:g}: accepted given those before it, token 1 .. 5")
        for k in [*kinds, "all"]:
            ok, tot = [0] * 5, [0] * 5
            for r in reqs:
                if r["temp"] == t and k in (r["kind"], "all"):
                    for j in range(len(r["toks"]) - 6):
                        a = n_ok([x[0] for x in r["mtp"][j]], r["toks"], j)
                        for i in range(min(a + 1, 5)):
                            tot[i] += 1
                            ok[i] += i < a
            print(f"  {k:<7}" + "".join(f" {o / max(1, n):6.3f}" for o, n in zip(ok, tot)) + f"   ({tot[0]} places)")
        print("  by its own probability: share of places, accepted  (token 1 | 2 | 3)")
        edges = [0, .2, .3, .4, .5, .6, .7, .8, .9, .97, 1.01]
        for a, b in zip(edges, edges[1:]):
            s = f"    {a:4.2f} .. {b:4.2f}"
            for i in range(3):
                n = g = al = 0
                for r in reqs:
                    if r["temp"] != t:
                        continue
                    for j in range(len(r["toks"]) - 6):
                        c = r["mtp"][j]
                        if n_ok([x[0] for x in c[:i]], r["toks"], j) < i:
                            continue
                        al += 1
                        if a <= c[i][1] < b:
                            n += 1
                            g += c[i][0] == r["toks"][j + 1 + i]
                s += f"   {n / max(1, al):5.3f} {g / max(1, n):5.3f}"
            print(s)
    print("\nlookup, by the length of its match: places, share of all, first token accepted, mean accepted of 15; MTP's first there, and where they differ: lookup / MTP right")
    for t in temps:
        for lo, hi in ((3, 3), (4, 4), (5, 6), (7, 9), (10, 15), (16, 31), (32, 64)):
            n = al = f1 = acc = mt = df = dl = dm = ag = agn = ag1 = 0
            for r in reqs:
                if r["temp"] != t:
                    continue
                lk = Lookup(r)
                for j in range(len(r["toks"]) - 1):
                    al += 1
                    m, d = lk.find(j)
                    if not lo <= m <= hi or not d:
                        continue
                    a = n_ok(d, r["toks"], j)
                    x = r["mtp"][j][0][0]
                    w = r["toks"][j + 1]
                    n += 1
                    f1 += a > 0
                    acc += a
                    mt += x == w
                    if x == d[0]:
                        ag += 1
                        ag1 += a > 0
                        agn += a
                    else:
                        df += 1
                        dl += d[0] == w
                        dm += x == w
            print(f"  t{t:g} match {lo:2d}-{hi:2d}: {n:5d} {n / max(1, al):6.3f} {f1 / max(1, n):6.3f} {acc / max(1, n):6.2f} | {mt / max(1, n):6.3f} | differ {df:4d}: {dl / max(1, df):.2f} / {dm / max(1, df):.2f} | agree {ag:5d}: first {ag1 / max(1, ag):.3f}, {agn / max(1, ag):5.2f} accepted")


NEXT = (.6, .88)  # a draft accepted after an accepted one that was doubtful, sure (learning these from the last windows gave nothing)
LOOKUP = [9, 10]  # accepted, tried: before the first lookup of an answer


class Odds:
    """draft_chain in gen.cpp: a draft goes in while its chance, times what a token is worth now, pays for its column"""

    fresh = True  # nothing carries over to the next answer, so the same request is drafted the same way again

    def __init__(self, mmax=5, minm=10, ahead=True, recent=True, tail=False):
        self.args = mmax, minm, ahead, recent, tail
        self.mmax, self.minm, self.look_ahead, self.recent, self.tail = mmax, minm, ahead, recent, tail
        self.ms, self.n, self.e = 160.0, 20.0, 0.75
        self.s = list(LOOKUP)

    def chance(self, p, k):
        z = -.861 + .588 * min(9, math.log(p / (1 - p + 1e-5))) - (0, .361, .618)[min(k, 2)]
        return 1 / (1 + math.exp(-z - .337 * (math.log(self.e / (1 - self.e)) if self.recent else 1.3)))

    def plan(self, r, j, lk):
        worth = self.ms / self.n
        m, ld = lk.find(j)
        if m >= self.minm and ld:
            b = best_len(len(ld), self.s[0] / self.s[1])
            if b:
                return ld[:b], 0, "lookup"
        d, cum, n = [], 1.0, 0
        for k in range(self.mmax):
            tok, p = r["mtp"][j][k]
            n += 1
            a = self.chance(p, k)
            cum *= a
            q, v, ahead = cum, 0.0, 0.0
            for i in range(k + 1, self.mmax if self.look_ahead else 0):
                q *= NEXT[a > .9]
                v += q * worth - MTP
                ahead = max(ahead, v - (COST[i + 2] - COST[k + 2]))
            if cum * worth + ahead < COST[k + 2] - COST[k + 1]:
                break
            d.append(tok)
            if ahead <= 0:
                break
        if self.tail and d and ld[:len(d)] == d:  # the lookup has said the same so far: its next ones cost no draft
            for i in range(len(d), min(len(ld), 15)):
                cum *= .75
                if cum * worth < COST[i + 2] - COST[i + 1]:
                    break
                d.append(ld[i])
        return d, n, "mtp"

    def learn(self, src, K, a):
        if src == "lookup":
            self.s = [self.s[0] * .97 + a, self.s[1] * .97 + a + (a < K)]
        else:
            self.e = min(.97, max(.2, self.e * .95 + .05 * (a > 0)))
        self.ms = self.ms * 0.98 + COST[K + 1] + (MTP * K if src == "mtp" else 0)
        self.n = self.n * 0.98 + a + 1


class Carry(Odds):
    fresh = False


class MinMatch(Today):
    """today's, but a match shorter than n tokens is left to the MTP block"""

    def __init__(self, n, **k):
        super().__init__(**k)
        self.n = n

    def plan(self, r, j, lk):
        if lk.find(j)[0] >= self.n:
            return super().plan(r, j, lk)
        f, lk.find = lk.find, lambda j: (0, [])
        try:
            return super().plan(r, j, lk)
        finally:
            lk.find = f


POLICIES = {
    "before, 4 tokens": lambda: Today(mmax=4),
    "before, gate 0.5": lambda: Today(gate=0.5),
    "before, gate 0.8": lambda: Today(gate=0.8),
    **{f"before, match >= {n}": (lambda n=n: MinMatch(n)) for n in (5, 10, 16, 24)},
    "before, match >= 16, gate 0.8": lambda: MinMatch(16, gate=0.8),
    "by chance (now)": Odds,
    "by chance, carried over": Carry,
    "by chance, 3": lambda: Odds(3),
    "by chance, 4": lambda: Odds(4),
    "by chance, not recent": lambda: Odds(recent=False),
    "by chance, no look ahead": lambda: Odds(ahead=False),
    "by chance, match >= 16": lambda: Odds(minm=16),
    "by chance, match >= 24": lambda: Odds(minm=24),
    "by chance, tail": lambda: Odds(tail=True),
}


def sim(reqs):
    kinds = list(dict.fromkeys(r["kind"] for r in reqs))
    temps = sorted({r["temp"] for r in reqs})
    print(f"{'policy':<34}    {'all':>6} |" + "".join(f" {k:>6}" for k in kinds))
    show("no drafts", run(reqs, lambda: type("N", (Today,), {"plan": lambda s, r, j, lk: ([], 0, "")})()), kinds, temps)
    show("before", run(reqs, Today), kinds, temps)
    for name, make in POLICIES.items():
        show(name, run(reqs, make), kinds, temps)
    show("bound: 3 + lookup", oracle(reqs, 3), kinds, temps)
    show("bound: 5 + lookup", oracle(reqs, 5), kinds, temps)


if __name__ == "__main__":
    if sys.argv[1] == "costs":
        costs(sys.argv[2])
    else:
        {"table": table, "sim": sim}[sys.argv[1]](load(sys.argv[2], sys.argv[3]))
