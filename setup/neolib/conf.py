"""Paths and the settings file (neo.conf)."""
import json
import os
import re
import tempfile

from .ui import Stop, warn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# an update tests the new version from a staging folder with the installation's own settings and files
HOME = os.environ.get("NEO_INSTALL") or ROOT
STATE = os.path.join(HOME, ".neo")
CONF = os.path.join(HOME, "neo.conf")
LOG = os.path.join(STATE, "server.log")
BEFORE = os.path.join(STATE, "neo.conf.before-1.0")

KEYS = {  # name: (default, what)
    "loaded": ("", "Which models are loaded, and on which cards: ista:0 q4:1+2, with a space between two models. 0,1 is a copy on each card, 0+1 two cards that work as one. Neo writes it as models are loaded and unloaded, and loads them again at the start."),
    "ngram": ("auto", "Where the n-gram table (41 GB, or 22 GB with ngram_table = small) is read from: ram (kept in memory), drive, or auto (ram if it fits). Same answers either way."),
    "ngram_table": ("full", "Which n-gram table for ista, swift and iq2s (q4 has its own, of 11.5 GB): full (41 GB) or small (21.8 GB, the same table rounded to 8 bits: for computers whose memory holds only that one). ./neo config finds or downloads it."),
    "images": ("off", "Image input: on (PNG, JPEG and WebP in chat messages; the 0.9 GB image projector) or off. Text answers are the same either way."),
    "projector_file": ("", "The image projector's file, if it is not next to the model."),
    "load_at_start": ("on", "on: the models that were loaded last are loaded again when the server starts. off: the server starts with no model (nothing on the cards) and answers requests with an error until ./neo load or the web page loads it; ./neo unload takes it off again. For a service that starts at boot and loads only when asked."),
    "idle_unload": ("0", "Minutes without a request after which the model is taken off every card, 0: never. The server goes on, and nothing loads by itself: requests get an error until ./neo load or the web page loads it. Conversations are kept as with ./neo unload (on the drive, if conversations_disk is on)."),
    "load_on_request": ("off", "When a request names a model that is not loaded: off, it gets an error until ./neo load. last: the model is loaded on the cards it had last. first: on the first free P100s. The request waits meanwhile. A model that other programs or models leave no room for is not loaded. Nothing else loads a model."),
    "after_unload": ("wait", "With load_on_request on, after the model is unloaded by hand (./neo unload, Unload on the web page): wait, requests load nothing until ./neo load or Load on the page; load, the next request loads it again, as after idle_unload."),
    "context": ("65536", "Context in tokens, for every model that has none of its own (./neo config q4.context 256K): 64K (65536), 128K, 256K, 512K, 768K or 1M (1048576), or any size in K up to 1M, for example 467K. What does not fit on the card stays in memory."),
    "slots": ("1", "Conversations at once on each card, for every model that has none of its own (q4.slots): 1 (the others wait their turn) to 4. Each has the whole context; they share the card's speed and memory."),
    "index_bits": ("auto", "Precision of each conversation's index on the card: auto, or 32, 16 or 8 bits. auto takes 16, or 8 where 16 does not fit. It raises or lowers the longest context each slot can have: with 2 slots 467K, 903K or 1M; with 3, 283K, 549K or 991K; with 4, 187K, 361K or 669K. With 1 slot, 1M fits at each. Conversations stored on the drive with another precision are read again."),
    "balance": ("balanced", "With several slots, when one reads a prompt while others write, who goes first: writing, balanced or reading."),
    "prompt_order": ("shortest", "With several slots, when several prompts wait to be read: shortest (the least left first), turns (a part of each in turn) or order (one after the other)."),
    "conversations_ram": ("auto", "Memory for conversations that are set aside, in GB: auto, 0 (off) or a number."),
    "conversations_disk": ("0", "Drive space for conversations that do not fit there, in GB, for all models together (the oldest go first). 0: off. The files hold their text."),
    "conversations_folder": ("", "Where those files go (default: .neo/conversations)."),
    "conversations_days": ("0", "Delete conversations by themselves when they were not used for so long, in memory and on the drive: 30 (days), 2 weeks, 12 hours, 45 minutes; 0: never. One in use is never deleted. ./neo forget deletes all of them now."),
    "conversations_unused": ("0", "What the web page's Delete unused buttons take: conversations not used for so long (as conversations_days: 30, 2 weeks, 12 hours, 45 minutes); 0: every one that no request is using."),
    "responses_mb": ("64", "Memory for responses kept for previous_response_id (OpenAI's Responses API), in MB, oldest given up first; never on the drive. 0: none are kept."),
    "port": ("8094", "The port the server listens on."),
    "host": ("127.0.0.1", "127.0.0.1: only this computer. 0.0.0.0: the whole network (an api_key is advised)."),
    "api_key": ("", "Clients must send it as 'Authorization: Bearer KEY'. Empty: no key."),
    "web_origins": ("", "Web apps at other addresses that may use the model from your browser: their addresses, such as https://app.example.com http://localhost:3000. *: any, only with an api_key. Empty: none."),
    "reasoning": ("xhigh", "Default reasoning effort: off, low, high or xhigh. A request can choose its own."),
    # drafting, the loop guard, prompt reading, images and the server (0.6.0: also on the web page's Advanced tab)
    "draft_mtp": ("on", "Drafting with the model's own MTP head: on or off. Only the speed changes."),
    "draft_lookup": ("on", "Drafting from earlier text of the same conversation: on or off. Only the speed changes."),
    "loop_guard": ("nudge", "When the model starts repeating itself: off, report, nudge, end_reasoning or stop."),
    "loop_escalate": ("8192", "With nudge: tokens a loop may go on after the nudge before the reasoning is ended; 0: never."),
    "batch": ("auto", "Prompt tokens read per step: auto, 2048, 1024 or 512. Smaller leaves more VRAM for context, and reads more slowly."),
    "stop_grace": ("8", "Seconds a running answer gets to finish when the server stops."),
    "ngram_warm": ("on", "With the n-gram table in memory: load it in the background at start (on), or as it is needed (off)."),
    "image_encoder": ("card", "Where pictures are encoded: card (the one that reads the prompt: about 0.6 s a photo, no extra VRAM; its other conversations wait that long) or processor (5 to 7 s with AVX2, minutes without)."),
    "image_fetch": ("off", "Images given as http(s) addresses: on fetches them, off accepts only images sent with the request."),
    "image_max_mb": ("20", "The largest image file accepted, in MB."),
    "image_cache_mb": ("256", "Memory for recently read images, in MB, so a repeated image is not read again."),
    "image_max_tokens": ("480", "The most tokens one image becomes (64 to 768); larger images are scaled down. Fewer reads faster, more keeps detail."),
    "image_threads": ("auto", "Processor threads for images: auto (one per core) or a number. With image_encoder = card they only decode and resize."),
    "extra_args": ("", "More options for server/neo_server.py (see its --help)."),
}
RENAMED = {"ctx": "context", "effort": "reasoning"}  # old name: new name
OLD = ("variant", "gpus", "gpu", "model", "ngram_file", "alias")  # before 1.0 there was one model: what the file says of it goes to that model's own

# ---- models ----------------------------------------------------------------------------------------------------------
# Each model file that Neo knows (models.py says more) has settings of its own, named model.setting: q4.context. They all are equal; what is
# loaded where is the setting loaded.
MODELS = ("ista", "swift", "iq2s", "q4")
NAMES = {"ista": "qwen4-35b-a3b-iq3_xxs", "swift": "swift-qwen4-35b-a3b-iq3_xxs", "iq2s": "qwen4-35b-a3b-iq2_s", "q4": "qwen4-35b-a3b-q4_k_xl"}  # in the API
OWN = {"context": "Its context; empty: the setting context.", "slots": "Its conversations at once on each card; empty: the setting slots.",
       "index_bits": "Its context index; empty: the setting index_bits.", "alias": "Its name in the API; empty: {name}.",
       "cards": "The cards it was loaded on last.", "model": "Its file (split 1 of 2).", "ngram_file": "Its n-gram table, if that is not next to it."}
OF_MODELS = {f"{m}.{k}": ("", what.replace("{name}", NAMES[m])) for m in MODELS for k, what in OWN.items()}


def loaded(c):
    """[(model, its cards)], as the setting loaded has them."""
    return [tuple(x.split(":", 1)) for x in c["loaded"].split()]


def with_loaded(c, pairs):
    """c with these models on these cards; each remembers them (NAME.cards)."""
    c = dict(c, loaded=" ".join(f"{m}:{g}" for m, g in pairs))
    c.update({f"{m}.cards": g for m, g in pairs})
    return c


def there(c):
    """The models whose files are set up here."""
    return [m for m in MODELS if c.get(f"{m}.model")]


def main(c):
    """The model meant where none is named: the first that is loaded, else the first there is."""
    return next(iter([m for m, _ in loaded(c)] + there(c)), MODELS[0])


SPAN = {"w": 7 * 86400, "d": 86400, "h": 3600, "m": 60}


def seconds(v):
    """A time as check() stores it ("30", "12 hours"), in seconds."""
    n, _, u = str(v or 0).partition(" ")
    return float(n) * SPAN[(u or "d")[0]]


def view(c, m=None, cards=None):
    """The settings as model m has them: with variant, gpus, context, slots, index_bits, alias, model and ngram_file. The functions that deal
    with one model take this. cards: as it shall be loaded; without, where it is, was last, or nowhere ("")."""
    m = m or main(c)
    d = dict(c, variant=m, model=c[f"{m}.model"], ngram_file=c[f"{m}.ngram_file"], alias=c[f"{m}.alias"] or NAMES[m])
    d.update({k: c[f"{m}.{k}"] or c[k] for k in ("context", "slots", "index_bits")})
    d["gpus"] = cards if cards is not None else dict(loaded(c)).get(m) or c[f"{m}.cards"]
    return d


def put(c, d):
    """c with the files of view d (after models.switch and the like changed them)."""
    return dict(c, projector_file=d["projector_file"], ngram_table=d["ngram_table"], images=d["images"], **{f"{d['variant']}.{k}": d[k] for k in ("model", "ngram_file")})


def views(c):
    """view of every model that is loaded, or shall be at the start."""
    return [view(c, m, g) for m, g in loaded(c)]


def by_name(c, word):
    """The model a word names, by its short name or its name in the API (also the built-in one), or None."""
    word = str(word or "").strip().lower()
    return next((m for m in MODELS if word in (m, (c[f"{m}.alias"] or NAMES[m]).lower())), None) or next((m for m in MODELS if word == NAMES[m]), None)

REMOVED = {}  # name: why it is gone


def version(root=ROOT):
    try:
        with open(os.path.join(root, "VERSION")) as f:
            return f.read().strip()
    except OSError:
        return "unknown"


def load(quiet=False):
    """The settings, or None if setup has not run. Unknown or renamed names give a note, never a failure."""
    if not os.path.exists(CONF):
        return None
    c, old = {k: v[0] for k, v in {**KEYS, **OF_MODELS}.items()}, {}
    with open(CONF, encoding="utf-8") as f:
        for no, line in enumerate(f, 1):
            line = line.strip()
            if not line or line[0] in "#;[":
                continue
            m = re.match(r"([A-Za-z_][\w.]*)\s*=\s*(.*)$", line)
            if not m:
                if not quiet:
                    warn(f"neo.conf line {no} is not 'name = value', ignored: {line}")
                continue
            k, v = m.group(1), m.group(2).strip()
            if k in RENAMED:
                if not quiet:
                    warn(f"neo.conf: '{k}' is now called '{RENAMED[k]}'; its value was carried over")
                k = RENAMED[k]
            if k in REMOVED:
                if not quiet:
                    warn(f"neo.conf: '{k}' is no longer used ({REMOVED[k]})")
                continue
            if k in OLD:
                old[k] = v
                continue
            if k not in KEYS and k not in OF_MODELS:
                if not quiet:
                    warn(f"neo.conf: unknown setting '{k}', ignored")
                continue
            c[k] = v
    return from_one_model(c, old)


def from_one_model(c, old):
    """A file from before 1.0, when variant, gpus, model, ... were one model's: they become that model's own, and it is what is loaded. A name for
    apps that was chosen stays; the old built-in one still works (a name no model has goes to the one that is loaded)."""
    if not old or c["loaded"]:
        return c
    m = old.get("variant") if old.get("variant") in MODELS else MODELS[0]
    c[f"{m}.model"], c[f"{m}.ngram_file"] = old.get("model", ""), old.get("ngram_file", "")
    c[f"{m}.alias"] = "" if old.get("alias", "") in ("", "qwen4-35b-a3b") else old["alias"]
    if c["load_on_request"] not in ("off", "first"):
        c["load_on_request"] = "last"  # it named cards
    return with_loaded(c, [(m, old.get("gpus") or old.get("gpu") or "0")])


# the context sizes setup and the web page offer (web/settings.js has the same list; test_setup.py compares them). The
# release's clean-image test starts the packed engine at every one of them
CONTEXTS = {"64K": 65536, "128K": 131072, "256K": 262144, "512K": 524288, "768K": 786432, "1M": 1048576}


CARDS = r"\d+(\+\d+)?(,\d+(\+\d+)?)*"


def twice(v):
    n = re.findall(r"\d+", v)
    if len({int(x) for x in n}) < len(n):
        raise ValueError("a card is listed twice")
    if "+" in v and not all("+" in x for x in v.split(",")):
        raise ValueError("either every card works alone (0,1,2) or all work in pairs (0+1)")


def check(k, v):
    """The value as it is stored, or ValueError with the reason."""
    v = str(v).strip()
    if k in OF_MODELS:  # as the setting for all; empty: that one, or the built-in
        if v == "" or k.endswith((".context", ".slots", ".index_bits")) and v.lower() in ("default", "-"):
            return ""
        return check({"cards": "gpus"}.get(k.split(".")[1], k.split(".")[1]), v)
    if k == "loaded":
        got, cards = [], []
        for x in re.sub(r"\s*([:,+])\s*", r"\1", v).split():
            m, _, g = x.partition(":")
            if m not in MODELS or not g:
                raise ValueError("loaded names models and their cards, for example ista:0 q4:1+2 (the models: " + ", ".join(MODELS) + ")")
            got.append(f"{m}:{check('gpus', g)}")
            cards += re.findall(r"\d+", g)
        if len({x.split(":")[0] for x in got}) < len(got):
            raise ValueError("a model is there twice; name all its cards together (ista:0,1)")
        if len({int(x) for x in cards}) < len(cards):
            raise ValueError("a card can have only one model")
        return " ".join(got)
    if k == "gpus":
        v = re.sub(r"[\s,]+", ",", v).strip(",")
        v = re.sub(r",?\+,?", "+", v)
        if not re.fullmatch(CARDS, v):
            raise ValueError("a card is a number, as shown by nvidia-smi (0, 1, ...), or 0+1 for two cards that work as one")
        twice(v)
    elif k == "context":
        if re.fullmatch(r"\d+[kK]", v):
            v = str(int(v[:-1]) * 1024)
        elif re.fullmatch(r"1[mM]", v):
            v = "1048576"
        if not v.isdigit() or not 1024 <= int(v) <= 1048576:
            raise ValueError("the context is 64K, 128K, 256K, 512K, 768K or 1M (or a number of tokens, at most 1048576)")
    elif k == "slots":
        if v not in ("1", "2", "3", "4"):
            raise ValueError("slots is 1 (one conversation at a time on each card), 2, 3 or 4")
    elif k == "index_bits":
        v = re.sub(r"[\s-]*bits?$", "", v.lower())
        if v not in ("auto", "32", "16", "8"):
            raise ValueError("index_bits is auto, 32, 16 or 8")
    elif k == "balance":
        v = v.lower()
        if v not in ("writing", "balanced", "reading"):
            raise ValueError("balance is writing, balanced or reading")
    elif k == "prompt_order":
        v = v.lower()
        if v not in ("turns", "shortest", "order"):
            raise ValueError("prompt_order is turns, shortest or order")
    elif k in ("conversations_ram", "conversations_disk"):
        v = {"off": "0"}.get(v.lower(), v.lower())
        if not (re.fullmatch(r"\d+(\.\d+)?", v) or (v == "auto" and k == "conversations_ram")):
            raise ValueError(f"{k} is a number of GB, 0 for off" + (", or auto" if k == "conversations_ram" else ""))
    elif k == "port":
        if not v.isdigit() or not 1 <= int(v) <= 65535:
            raise ValueError("the port is a number from 1024 to 65535")
        if int(v) < 1024:
            raise ValueError("ports below 1024 need administrator rights; pick one from 1024 to 65535")
    elif k == "host":
        v = {"local": "127.0.0.1", "network": "0.0.0.0"}.get(v, v)
        if not re.fullmatch(r"[0-9A-Za-z.:_-]+", v):
            raise ValueError("the host is an address such as 127.0.0.1 or 0.0.0.0")
    elif k == "web_origins":
        v = " ".join(x if x == "*" else x.lower().rstrip("/") for x in re.split(r"[\s,]+", v) if x)
        for x in v.split():
            if x != "*" and not re.fullmatch(r"https?://(\[[0-9a-f:]+\]|[0-9a-z._-]+)(:\d{1,5})?", x):
                raise ValueError("web_origins are addresses such as https://app.example.com or http://localhost:3000, without a path, or *")
    elif k == "reasoning":
        if v not in ("off", "low", "high", "xhigh"):
            raise ValueError("reasoning is off, low, high or xhigh")
    elif k == "ngram":
        v = {"ssd": "drive", "disk": "drive", "memory": "ram"}.get(v.lower(), v.lower())
        if v not in ("auto", "ram", "drive"):
            raise ValueError("ngram is auto, ram or drive (the place of the file is ngram_file)")
    elif k == "ngram_table":
        v = v.lower()
        if v not in ("full", "small"):
            raise ValueError("ngram_table is full (41 GB) or small (21.8 GB, rounded to 8 bits)")
    elif k == "api_key":
        if v and not re.fullmatch(r"[\x21-\x7e]{8,}", v):
            raise ValueError("an API key is 8 or more letters, digits or symbols, without spaces")
    elif k == "images":
        v = {"yes": "on", "true": "on", "1": "on", "no": "off", "false": "off", "0": "off"}.get(v.lower(), v.lower())
        if v not in ("on", "off"):
            raise ValueError("images is on or off")
    elif k in ("draft_mtp", "draft_lookup", "ngram_warm", "image_fetch", "load_at_start"):
        v = {"yes": "on", "true": "on", "1": "on", "no": "off", "false": "off", "0": "off"}.get(v.lower(), v.lower())
        if v not in ("on", "off"):
            raise ValueError(f"{k} is on or off")
    elif k == "loop_guard":
        v = v.lower().replace("-", "_")
        if v not in ("off", "report", "nudge", "end_reasoning", "stop"):
            raise ValueError("loop_guard is off, report, nudge, end_reasoning or stop")
    elif k == "batch":
        v = v.lower()
        if v not in ("auto", "512", "1024", "2048"):
            raise ValueError("batch is auto, 2048, 1024 or 512")
    elif k == "image_encoder":
        v = {"gpu": "card", "cpu": "processor"}.get(v.lower(), v.lower())
        if v not in ("card", "processor"):
            raise ValueError("image_encoder is card or processor")
    elif k == "image_threads":
        v = v.lower()
        if v != "auto" and not (v.isdigit() and 1 <= int(v) <= 256):
            raise ValueError("image_threads is auto or a number of threads")
    elif k in ("conversations_days", "conversations_unused"):
        m = re.fullmatch(r"(\d{1,7})\s*(w|weeks?|d|days?|h|hours?|m|min|minutes?)?", v.lower())
        if v.lower() in ("off", "never"):
            return "0"
        if not m or int(m[1]) * SPAN[(m[2] or "d")[0]] > 3650 * 86400:
            raise ValueError(f"{k} is a time such as 30 days, 2 weeks, 12 hours or 45 minutes (10 years at most; a number alone is days), or 0")
        n, u = int(m[1]), (m[2] or "d")[0]
        return str(n) if u == "d" or not n else f"{n} { {'w': 'week', 'h': 'hour', 'm': 'minute'}[u]}{'s' if n > 1 else ''}"  # days as before 1.1
    elif k == "after_unload":
        v = {"hand": "wait", "pause": "wait", "request": "load", "reload": "load"}.get(v.lower(), v.lower())
        if v not in ("wait", "load"):
            raise ValueError("after_unload is wait (requests load nothing until it is loaded by hand) or load (the next request loads it)")
    elif k == "load_on_request":
        v = {"no": "off", "0ff": "off", "any": "first", "free": "first", "auto": "first"}.get(v.lower(), re.sub(r"[\s,]+", ",", v.lower()).strip(","))
        if re.fullmatch(CARDS, v):  # before 1.0 it named cards
            v = "last"
        if v not in ("off", "last", "first"):
            raise ValueError("load_on_request is off, last (on the cards the model had last) or first (on the first free P100s)")
    elif k == "idle_unload":
        v = {"off": "0", "never": "0"}.get(v.lower(), re.sub(r"\s*(m|min|minutes?)$", "", v.lower()))
        if not re.fullmatch(r"\d+(\.\d+)?", v) or not (float(v) == 0 or 1 <= float(v) <= 10080):
            raise ValueError("idle_unload is a number of minutes from 1 to 10080 (a week), or 0 for never")
        v = f"{float(v):g}"
    elif k in ("loop_escalate", "image_max_tokens"):
        if not v.isdigit():
            raise ValueError(f"{k} is a whole number")
        if k == "image_max_tokens" and not 64 <= int(v) <= 768:
            raise ValueError("image_max_tokens is 64 to 768")
    elif k in ("stop_grace", "image_max_mb", "image_cache_mb", "responses_mb"):
        if not re.fullmatch(r"\d+(\.\d+)?", v) or float(v) > 100000:
            raise ValueError(f"{k} is a number")
        if k == "image_max_mb" and not 1 <= float(v) <= 200:
            raise ValueError("image_max_mb is 1 to 200")
    elif k == "alias":
        if not re.fullmatch(r"[\w.:/-]{1,64}", v):
            raise ValueError("alias is a name of letters, digits and . : / - _")
    elif k in ("model", "ngram_file", "projector_file"):
        v = os.path.abspath(os.path.expanduser(v)) if v else v
    if re.search(r"[\x00-\x1f\x7f\x85\u2028\u2029]", v):  # neo.conf has a setting on each line
        raise ValueError("a setting is one line")
    return v


def gpus(c):
    """Every card the setting names, also both of two that work as one."""
    return sorted({int(g) for g in re.split(r"[,+]", c["gpus"]) if g})


def units(c):
    """The cards as they serve: [(0, None), (1, None)] for 0,1 and [(0, 1)] for 0+1."""
    return [(int(a), int(b) if b else None) for a, _, b in (x.partition("+") for x in c["gpus"].split(",") if x)]


def paired(c):
    return "+" in c["gpus"]


def every_gpu(c):
    """The cards of all models that are loaded, or shall be at the start."""
    return sorted({g for d in views(c) for g in gpus(d)})


def is_local(host):
    return host in ("localhost", "::1") or host.startswith("127.")


def validate(c):
    """Every setting, and each loaded model with its cards. Returns c with the values as they are stored."""
    for k in [*KEYS, *OF_MODELS]:
        try:
            c[k] = check(k, c[k])
        except ValueError as e:
            raise Stop(f"neo.conf: {k} = {c[k]}: {e}", "Fix it with ./neo config, or in the file itself.")
    names = {}
    for m in MODELS:
        n = view(c, m)["alias"].lower()
        if n in names:
            raise Stop(f"The models {names[n]} and {m} have the same name in the API ({n}); requests choose by it.", f"Another one:  ./neo config {m}.alias NAME")
        names[n] = m
    for d in views(c):
        validate_model(d)
    return c


def validate_model(c):
    """Whether one model (a view) can be on its cards with its context and conversations."""
    from . import fit, models, system as S  # the numbers for an empty card; the engine checks again with what is free
    me = c["variant"]
    v, small = models.variant_of(c), set(gpus(c)) & S.small_cards()
    if small and paired(c):
        raise Stop(f"Two cards that work as one must both have 16 GB; card {min(small)} has 12 GB.", "Use it on its own:  ./neo load " + me + " "
                   + ",".join(str(g) for g in gpus(c) if g not in S.small_cards()))
    if small and v.pair:
        raise Stop(f"{models.cap(v.label)} needs 16 GB cards; card {min(small)} has 12 GB.", "A model that fits there:  ./neo load ista")
    n, ctx, bits = int(c["slots"]), int(c["context"]), c["index_bits"]
    M = fit.most_of(c)
    most = M["8" if bits == "auto" else bits][n]
    if ctx > most:
        fewer = [m for m in (3, 2) if m < n and ctx <= M["8" if bits == "auto" else bits][m]]
        less = ["auto"] if bits in ("32", "16") and ctx <= M["8"][n] else []
        index = "" if bits == "auto" else f" and an index of {bits} bits"
        raise Stop(f"{n} conversations at once on a card do not fit with a context of {ctx // 1024}K each{index}: it can be up to {most // 1024}K.",
                   [*([f"A smaller index, chosen by itself:  ./neo config {me}.index_bits {less[0]}"] if less else []),
                    f"Fewer at once:  ./neo config {me}.slots {fewer[0] if fewer else 1}",
                    f"Or a shorter context:  ./neo config {me}.context {most // 1024}K"])
    return c


def open_without_key(c):
    """True when the server answers the network and asks no key: allowed, with a warning (start, status, the page)."""
    return not is_local(c["host"]) and not c["api_key"]


def write_atomic(path, text, mode=0o600):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".tmp-")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.chmod(tmp, mode)
    os.replace(tmp, path)


def save(c):
    out = ["# Project Neo settings. Written by ./neo setup; edit it freely, then ./neo restart.",
           "# It can hold an API key: do not share it.", ""]
    for k, (_, what) in KEYS.items():
        out += [f"# {what}", f"{k} = {c[k]}", ""]
    out += ["# ---- each model's own settings: MODEL.SETTING, for example q4.context = 262144. Empty: as above, or the built-in value.", ""]
    for m in MODELS:
        out += [f"{m}.{k} = {c[f'{m}.{k}']}" for k in OWN if c[f"{m}.{k}"] or k in ("context", "slots") and c[f"{m}.model"]]
        out += [""] if c[f"{m}.model"] else []
    if os.path.exists(CONF) and not os.path.exists(BEFORE):  # a file from before 1.0 is kept for ./neo update --rollback
        with open(CONF, encoding="utf-8") as f:
            text = f.read()
        if not re.search(r"(?m)^\s*loaded\s*=", text):
            write_atomic(BEFORE, text)
    write_atomic(CONF, "\n".join(out))


def state(name, default=None):
    try:
        with open(os.path.join(STATE, name + ".json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def save_state(name, v):
    write_atomic(os.path.join(STATE, name + ".json"), json.dumps(v, indent=1) + "\n")


def drop_state(name):
    try:
        os.remove(os.path.join(STATE, name + ".json"))
    except FileNotFoundError:
        pass


def tilde(p):
    """A path without the user's name in it."""
    h = os.path.expanduser("~")
    return "~" + p[len(h):] if h != "/" and (p == h or p.startswith(h + "/")) else p
