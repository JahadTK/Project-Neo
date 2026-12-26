"""Which contexts fit: on a card (the conversations' index shares it with the model) and in system memory (older text goes there).
The settings, the web page's list and ./neo config use the same numbers; the engine checks again when it loads."""
from . import conf
from . import system as S

# the longest context each slot can have on an empty 16 GB P100, by the index's precision and the number of slots: the engine's own
# plan (it says "up to N tokens" when it refuses more). 1M is the model's own limit. The engine's own code takes some of the card, so these must be
# compared with it before a release: 1.0.0 and 1.1.0 offered 947200 and 1041408, which it no longer loaded
FULL = 1048576
BITS = ("32", "16", "8")
AUTO = ("16", "8")  # what auto takes, in this order: 16 recalls as well as 32 and leaves more of the card for reading prompts in large steps
MOST = {"32": {1: FULL, 2: 478208, 3: 289792, 4: 191488},
        "16": {1: FULL, 2: 924672, 3: 562176, 4: 369664},
        "8": {1: FULL, 2: FULL, 3: 1014784, 4: 685056}}
# the same for each model file whose weights take another amount of the card (variant: table); the others take MOST
MOST_OF = {"iq2s": {"32": {1: FULL, 2: FULL, 3: 776192, 4: 555008}, "16": {n: FULL for n in (1, 2, 3, 4)}, "8": {n: FULL for n in (1, 2, 3, 4)}}}


# a 12 GB card: as many experts of each layer as fit are on it, at least 136 of 256 (engine/src/experts.h)
MOST_SMALL = {"32": {1: FULL, 2: 884736, 3: 548864, 4: 397312}, "16": {1: FULL, 2: FULL, 3: FULL, 4: 778240}, "8": {n: FULL for n in (1, 2, 3, 4)}}
MOST_SMALL_OF = {}
# two cards that work as one: each has half of every conversation's text and the whole index
MOST_PAIR = {"q4": {"32": {1: FULL, 2: 976896, 3: 628736, 4: 456704}, "16": {1: FULL, 2: FULL, 3: FULL, 4: 894976}, "8": {n: FULL for n in (1, 2, 3, 4)}}}
EMPTY_SMALL = 11894  # free on an empty one, with the engine's own start taken off
# what to expect from one, as shares of a 16 GB card's speed. Measured: a 16 GB card held to 12 GB writes 6 to 15% slower and reads as fast. Not
# measured: the 12 GB card's own memory is a quarter slower, which can cost nothing to a quarter on top
SMALL_SAYS = ("A 12 GB card holds about 70% of the model's experts; the others stay in 12.6 GB of system memory and are sent to it as they are "
              "needed. The answers are the same. Expect 70 to 90% of a 16 GB card's speed.")


# one 16 GB card with a model larger than it: experts are streamed, and the card keeps as many as fit beside the conversations
MOST_STREAM = {"q4": {"32": {1: FULL, 2: 366592, 3: 198656, 4: 133120}, "16": {1: FULL, 2: 710656, 3: 387072, 4: 260096}, "8": {1: FULL, 2: FULL, 3: 722944, 4: 481280}}}


def most_of(c, card=None):
    """The limits of the configured model file on that card (None: the tightest of the chosen ones)."""
    v = (c or {}).get("variant")
    if v in MOST_PAIR:
        return (MOST_PAIR if conf.paired(c) else MOST_STREAM)[v]
    big, small = MOST_OF.get(v, MOST), MOST_SMALL_OF.get(v, MOST_SMALL)
    chosen = {card} if card is not None else set(conf.gpus(c)) if c and c.get("gpus") else set()
    if not chosen & S.small_cards():
        return big
    if chosen <= S.small_cards():
        return small
    return {b: {n: min(big[b][n], small[b][n]) for n in big[b]} for b in big}
# with less of the card free: bytes of VRAM a token takes (index, tables; from the engine's plans), and MiB that may be missing before 1M no longer fits
TOKEN_VRAM = {"32": 1420, "16": 735, "8": 400}
SLACK = {("32", 1): 0, ("16", 1): 720, ("8", 1): 1080, ("8", 2): 520}
EMPTY_MIB = 15973  # free on an empty P100, with the engine's own start taken off
START_MIB = 300    # what the engine's start takes
# system memory of a token's older K/V and index key: 11 attention layers, 4,096 tokens to a page
KEY = {"32": 512, "16": 256, "8": 132}
GRACE = 30        # MiB
KEEP = 2 << 30     # the engine leaves this much
START_RAM = 3 << 30  # what a server without conversations takes (embedding rows, snapshots, programs)


def token_ram(bits):
    return 11 * (4352 + KEY[bits]) / 4


def on_card(bits, slots, free_mib=None, table=None, small=False):
    """The longest context by VRAM; free_mib: what the card has for this server (None: an empty card); table: most_of(c); small: a 12 GB card."""
    most = (table or MOST)[bits][slots]
    short = 0 if free_mib is None else max(0, (EMPTY_SMALL if small else EMPTY_MIB) + START_MIB - free_mib - 24 - (0 if small else SLACK.get((bits, slots), 0)))
    n = most - int(short * 1048576 / (slots * TOKEN_VRAM[bits]))
    return max(0, n if n == FULL else n // 1024 * 1024)


def in_memory(bits, conversations, avail):
    """The longest context whose older text fits in avail bytes of system memory with that many conversations full, on all cards together."""
    n = int((avail - KEEP) / (conversations * token_ram(bits)))
    return max(0, min(FULL, n if n >= FULL else n // 1024 * 1024))


def need_ram(bits, conversations, ctx):
    return int(conversations * ctx * token_ram(bits))


def pick(slots, ctx, free_mib=None, table=None):
    """What auto takes for the context with so many slots on a card with free_mib free (None: an empty one), or None if it does not fit."""
    return next((b for b in AUTO if ctx <= on_card(b, slots, free_mib, table)), None)


def resolve(c):
    """(bits, how) for the setting index_bits, one choice for every card and for as long as the server runs. auto is 16,
    or 8 where 16 does not fit: on empty cards, or, when the model loads now and another program has some of a card, on the fullest one."""
    n, ctx = int(c["slots"]), int(c["context"])
    if c["index_bits"] != "auto":
        return c["index_bits"], "as set"
    bits = pick(n, ctx, None, most_of(c)) or "8"
    if c["load_at_start"] != "off":  # off: the cards may be anything's now, and are looked at when the model is loaded
        free = [x["free"] for x in S.smi()[0] if x["index"] in conf.gpus(c) and x["index"] not in S.small_cards()]
        # GRACE: the estimate is careful, and a setup that starts with 16 bits must not change for a few MiB. A card with too little for any
        # start is the start's own business (proc.card)
        if free and S.VRAM_MIN[65536] <= min(free) < EMPTY_MIB + START_MIB - 24 - GRACE:
            bits = pick(n, ctx, min(free) + GRACE, most_of(c)) or "8"
    if bits == AUTO[0]:
        return bits, "automatic"
    return bits, f"automatic: with {n} at once on a card, 16 bits fit up to {on_card('16', n, None, most_of(c)) // 1024}K"


def memory_note(views, avail=None):
    """What full conversations of these models (views, with their cards) would take, when that is more than there is: (kind, text) or None.
    "short": they do not fit; "table": they do, but not beside the n-gram tables. Both only matter as conversations fill up, so nothing is
    refused for them (the engine refuses a context that one card alone could not keep)."""
    from . import models
    if avail is None:
        avail = max(0, S.ram()[1] - START_RAM - sum(models.experts_ram(d) for d in views))
    if not avail or not views:
        return None
    tables = sum({models.variant_of(d).table: models.table_bytes(d) for d in views}.values())
    count = lambda d: len(conf.units(d)) * int(d["slots"])
    want, gb = sum(need_ram(resolve(d)[0], count(d), int(d["context"])) for d in views), lambda x: f"{x / 1e9:.0f} GB"
    if len(views) > 1:
        who, few = "Full conversations of all these models", "Shorter contexts or fewer at once avoid that."
    else:
        d, n = views[0], count(views[0])
        who, few = f"{n} full conversations of {int(d['context']) // 1024}K" if n > 1 else f"A full conversation of {int(d['context']) // 1024}K", \
            "Fewer cards or fewer at once, or a shorter context, avoid that."
        if n > 1 and len(conf.units(d)) > 1:
            who += f" ({d['slots']} on each of {len(conf.units(d))} {'pairs of cards' if conf.paired(d) else 'cards'})"
    need = "need" if len(views) > 1 or count(views[0]) > 1 else "needs"
    if want + KEEP > avail:
        return "short", f"{who} {need} {gb(want)} of system memory, and {gb(avail)} are free: it can run out before all of them are full. {few}"
    if views[0]["ngram"] != "drive" and avail >= tables and want + KEEP + tables > avail:
        one = len({models.variant_of(d).table for d in views}) == 1
        return "table", (f"{who} {need} {gb(want)} of system memory. The n-gram table{'' if one else 's'} ({gb(tables)}) then no longer fit{'s' if one else ''} beside "
                         f"them and {'is' if one else 'are'} partly read from the drive, which writes more slowly; the answers are the same.")
    return None


def own(pids):
    """(VRAM by card in MiB, system memory in bytes) this server's processes hold: free for it after a restart."""
    vram, ram = {}, 0
    for x in S.smi()[0]:
        vram[x["index"]] = sum(m for pid, _, m in S.users(x) if pid in pids)
    for pid in pids:  # RssFile (the n-gram table in memory) is not counted: the system takes it back when it needs it
        for line in S.read(f"/proc/{pid}/status").splitlines():
            if line.startswith(("RssAnon:", "RssShmem:")):
                ram += int(line.split()[1]) * 1024
    return vram, ram


def limits(c, pids=()):
    """For the web page: what is free now, and what each precision and number of slots allows on each card."""
    from . import models
    vram, ram = own(set(pids))
    cards = {x["index"]: x["free"] + vram.get(x["index"], 0) for x in S.smi()[0] if x["p100"]}
    total, avail = S.ram()
    small = S.small_cards()
    return {"card": {g: {b: {str(n): on_card(b, n, f + GRACE, most_of(c, g), g in small) for n in MOST[b]} for b in BITS} for g, f in cards.items()},
            "empty": {g: {b: {str(n): m for n, m in most_of(c, g)[b].items()} for b in BITS} for g in cards}, "free_mib": cards, "small": sorted(small),
            "crowded": [g for g, f in cards.items() if f < (EMPTY_SMALL if g in small else EMPTY_MIB) - 100],
            "ram_free": max(0, avail + ram - START_RAM) if total else None, "ram_keep": KEEP, "table": models.table_bytes(c),
            "ram_token": {b: token_ram(b) for b in BITS}, "experts": models.EXPERTS.get(models.variant_of(c).key, models.EXPERTS_ELSE)}
