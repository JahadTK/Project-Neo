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
    "model": ("", "The model file (split 1 of 2)."),
    "ngram_file": ("", "The n-gram table's file, if it is not next to the model (or in ngram/ there). It may be on another drive."),
    "ngram": ("auto", "Where the 41 GB n-gram table is read from: ram (kept in memory), drive, or auto (ram if it fits). Same answers either way."),
    "gpus": ("0", "Which card, by the number nvidia-smi shows. (A list such as 0,1 is for a later version.)"),
    "context": ("65536", "Context in tokens: 64K (65536), 128K, 256K, 512K or 768K (786432). What does not fit on the card stays in memory."),
    "conversations_ram": ("auto", "Memory for conversations that are set aside, in GB: auto, 0 (off) or a number."),
    "conversations_disk": ("0", "Drive space for conversations that do not fit there, in GB. 0: off. The files hold their text."),
    "conversations_folder": ("", "Where those files go (default: .neo/conversations)."),
    "port": ("8094", "The port the server listens on."),
    "host": ("127.0.0.1", "127.0.0.1: only this computer. 0.0.0.0: the whole network (needs api_key)."),
    "api_key": ("", "Clients must send it as 'Authorization: Bearer KEY'. Empty: no key."),
    "reasoning": ("xhigh", "Default reasoning effort: off, low, high or xhigh. A request can choose its own."),
    "extra_args": ("", "More options for server/solo_server.py (see its --help)."),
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
        if not v.isdigit() or not 1024 <= int(v) <= 786432:
            raise ValueError("the context is 64K, 128K, 256K, 512K or 768K (or a number of tokens, at most 786432)")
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
    elif k == "api_key":
        if v and not re.fullmatch(r"[\x21-\x7e]{8,}", v):
            raise ValueError("an API key is 8 or more letters, digits or symbols, without spaces")
    elif k in ("model", "ngram_file"):
        v = os.path.abspath(os.path.expanduser(v)) if v else v
    if "\n" in v:
        raise ValueError("a setting is one line")
    return v


def gpus(c):
    return sorted({int(g) for g in c["gpus"].split(",")})


def is_local(host):
    return host in ("localhost", "::1") or host.startswith("127.")


def validate(c):
    for k in KEYS:
        try:
            c[k] = check(k, c[k])
        except ValueError as e:
            raise Stop(f"neo.conf: {k} = {c[k]}: {e}", "Fix it with ./neo config, or in the file itself.")
    if len(gpus(c)) > 1:
        raise Stop(f"neo.conf lists several cards (gpus = {c['gpus']}). One server for several cards is planned, but this "
                   "version runs one card per server.",
                   ["Choose one card:     ./neo config gpus " + str(gpus(c)[0]),
                    "For a second card, clone Project Neo into another folder and set it up there with another port",
                    "and the same models folder. The n-gram table is shared in memory, so it is counted only once."])
    if not is_local(c["host"]) and not c["api_key"]:
        raise Stop("The server is set to answer the whole network, but there is no API key.",
                   ["Set one:            ./neo config api_key SOME-LONG-SECRET",
                    "Or keep it local:   ./neo config host 127.0.0.1"])
    return c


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
