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

KEYS = {  # name: (default, what)
    "variant": ("ista", "Which model file: ista (the original) or swift (UkisAI's fine-tune, trained to think for fewer tokens). Same engine, same n-gram table."),
    "model": ("", "The model file (split 1 of 2)."),
    "ngram_file": ("", "The n-gram table's file, if it is not next to the model (or in ngram/ there). It may be on another drive."),
    "ngram": ("auto", "Where the 41 GB n-gram table is read from: ram (kept in memory), drive, or auto (ram if it fits). Same answers either way."),
    "images": ("off", "Image input: on (PNG, JPEG and WebP in chat messages; the 0.9 GB image projector) or off. Text answers are the same either way."),
    "projector_file": ("", "The image projector's file, if it is not next to the model."),
    "gpus": ("0", "Which cards, by the numbers nvidia-smi shows: one (0) or as many as the computer has (0,1,2,...). They share one port and one model."),
    "load_at_start": ("on", "on: the model loads on the cards when the server starts. off: the server starts with no model (nothing on the cards) and answers requests with an error until ./neo load or the web page loads it; ./neo unload takes it off again. For a service that starts at boot and loads only when asked."),
    "context": ("65536", "Context in tokens: 64K (65536), 128K, 256K, 512K, 768K or 1M (1048576), or any size in K up to 1M, for example 467K. What does not fit on the card stays in memory."),
    "slots": ("1", "Conversations at once on each card: 1 (the others wait their turn) to 4. Each has the whole context; they share the card's speed and memory."),
    "balance": ("balanced", "With several slots, when one reads a prompt while others write, who goes first: writing, balanced or reading."),
    "prompt_order": ("shortest", "With several slots, when several prompts wait to be read: shortest (the least left first), turns (a part of each in turn) or order (one after the other)."),
    "conversations_ram": ("auto", "Memory for conversations that are set aside, in GB: auto, 0 (off) or a number."),
    "conversations_disk": ("0", "Drive space for conversations that do not fit there, in GB. 0: off. The files hold their text."),
    "conversations_folder": ("", "Where those files go (default: .neo/conversations)."),
    "responses_mb": ("64", "Memory for responses kept for previous_response_id (OpenAI's Responses API), in MB, oldest given up first; never on the drive. 0: none are kept."),
    "port": ("8094", "The port the server listens on."),
    "host": ("127.0.0.1", "127.0.0.1: only this computer. 0.0.0.0: the whole network (an api_key is advised)."),
    "api_key": ("", "Clients must send it as 'Authorization: Bearer KEY'. Empty: no key."),
    "reasoning": ("xhigh", "Default reasoning effort: off, low, high or xhigh. A request can choose its own."),
    # drafting, the loop guard, prompt reading, images and the server (0.6.0: also on the web page's Advanced tab)
    "draft_mtp": ("on", "Drafting with the model's own MTP head: on or off. Only the speed changes."),
    "draft_lookup": ("on", "Drafting from earlier text of the same conversation: on or off. Only the speed changes."),
    "loop_guard": ("nudge", "When the model starts repeating itself: off, report, nudge, end_reasoning or stop."),
    "loop_escalate": ("8192", "With nudge: tokens a loop may go on after the nudge before the reasoning is ended; 0: never."),
    "batch": ("auto", "Prompt tokens read per step: auto, 2048, 1024 or 512. Smaller leaves more VRAM for context, and reads more slowly."),
    "alias": ("qwen4-35b-a3b", "The model name the API reports."),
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
RENAMED = {"gpu": "gpus", "ctx": "context", "effort": "reasoning"}  # old name: new name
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
    c = {k: v[0] for k, v in KEYS.items()}
    with open(CONF, encoding="utf-8") as f:
        for no, line in enumerate(f, 1):
            line = line.strip()
            if not line or line[0] in "#;[":
                continue
            m = re.match(r"([A-Za-z_]+)\s*=\s*(.*)$", line)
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
            if k not in KEYS:
                if not quiet:
                    warn(f"neo.conf: unknown setting '{k}', ignored")
                continue
            c[k] = v
    return c


# the context sizes setup and the web page offer (web/settings.js has the same list; test_setup.py compares them). The
# release's clean-image test starts the packed engine at every one of them
CONTEXTS = {"64K": 65536, "128K": 131072, "256K": 262144, "512K": 524288, "768K": 786432, "1M": 1048576}


def check(k, v):
    """The value as it is stored, or ValueError with the reason."""
    v = str(v).strip()
    if k == "gpus":
        v = re.sub(r"[\s,]+", ",", v).strip(",")
        if not re.fullmatch(r"\d+(,\d+)*", v):
            raise ValueError("a card is a number, as shown by nvidia-smi (0, 1, ...)")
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
    elif k == "reasoning":
        if v not in ("off", "low", "high", "xhigh"):
            raise ValueError("reasoning is off, low, high or xhigh")
    elif k == "ngram":
        v = {"ssd": "drive", "disk": "drive", "memory": "ram"}.get(v.lower(), v.lower())
        if v not in ("auto", "ram", "drive"):
            raise ValueError("ngram is auto, ram or drive (the place of the file is ngram_file)")
    elif k == "variant":
        v = v.lower()
        if v not in ("ista", "swift"):
            raise ValueError("variant is ista (the original model) or swift (UkisAI's fine-tune, trained to think for fewer tokens)")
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
    if "\n" in v:
        raise ValueError("a setting is one line")
    return v


def gpus(c):
    return sorted({int(g) for g in c["gpus"].split(",")})


def is_local(host):
    return host in ("localhost", "::1") or host.startswith("127.")


# the longest context each slot can have with 2, 3 and 4 of them on a card (measured with the engine, which checks again at start)
SLOT_CONTEXT = {2: 478208, 3: 289792, 4: 191488}


def validate(c):
    for k in KEYS:
        try:
            c[k] = check(k, c[k])
        except ValueError as e:
            raise Stop(f"neo.conf: {k} = {c[k]}: {e}", "Fix it with ./neo config, or in the file itself.")
    n, ctx = int(c["slots"]), int(c["context"])
    if ctx > SLOT_CONTEXT.get(n, ctx):
        fit = [m for m in (3, 2) if m < n and ctx <= SLOT_CONTEXT[m]]
        raise Stop(f"{n} conversations at once on a card do not fit with a context of {ctx // 1024}K each: with {n}, it can be up to {SLOT_CONTEXT[n] // 1024}K.",
                   [f"Fewer at once:  ./neo config slots {fit[0] if fit else 1}",
                    f"Or a shorter context:  ./neo config context {max(v for v in CONTEXTS.values() if v <= SLOT_CONTEXT[n]) // 1024}K"])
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
