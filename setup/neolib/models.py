"""The model files: find them, ask where they are or should go, download them, check them.

Two files make a working model: split 1 (the weights) and the n-gram table, which the engine wants beside it as split 2;
where they are apart, links in .neo/model put the two together. Nothing is written into a folder of the user's except
files downloaded there on request.

More than one model file is known (VARIANTS). They share the n-gram table byte for byte, so a variant is only its
weights, and the table is taken from the release that carries it under its plain name whichever variant is chosen."""
import glob
import os
import time

from . import conf, net, system as S, ui
from .ui import Stop

# The n-gram table: the same file in every variant (identical bytes and SHA-256), so it is listed once.
NGRAM = "ngram/Qwen4-35B-A3B-ngram-BF16.gguf"
BARE = os.path.basename(NGRAM)
NGRAM_SIZE = 40960917696
NGRAM_SHA = "7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49"
NGRAM_REPO = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
NGRAM_REV = "5ad37d0645bfce69cab202c1077fad1243e25bed"
# The image projector (image input, optional): the vision tower as released, BF16, the same file for every variant. It comes
# from the release that carries the n-gram table, at the same pinned revision.
PROJECTOR = "mmproj-Qwen4-35B-A3B-BF16.gguf"
PROJECTOR_SIZE = 902822048
PROJECTOR_SHA = "93d26db1c905ea7fe0635cd85ff7622c477b94dc5d6fbe3f9926a14ad123d69a"
PROJECTOR_RAM = 1e9  # bytes of memory the image encoder takes: its file; on the processor 1.8 GB more, its weights widened to fp32


class Variant:
    """One known model file: the repository its weights come from, and how to recognise them.

    `split2` is the name the engine expects the n-gram table to have beside split 1. It is not downloaded under that
    name (the table comes from NGRAM_REPO, which carries it as NGRAM); it is only linked to."""

    def __init__(self, key, title, note, label, repo, rev, model, split2, size, sha, draft_set="draft_set_qwen4.txt"):
        self.key, self.title, self.note, self.label = key, title, note, label
        self.repo, self.rev = repo, rev
        self.model, self.split2 = model, split2
        self.draft_set = draft_set  # in engine/data: the tokens this model generates most, for MTP drafting
        self.size = {model: size, NGRAM: NGRAM_SIZE}
        self.sha = {model: sha, NGRAM: NGRAM_SHA}

    def files(self):
        """The two files this variant needs."""
        return (self.model, NGRAM)

    def url(self, name):
        """Where to download one of its files from."""
        repo, rev = (NGRAM_REPO, NGRAM_REV) if name in (NGRAM, PROJECTOR) else (self.repo, self.rev)
        return f"{os.environ.get('HF_ENDPOINT') or 'https://huggingface.co'}/{repo}/resolve/{rev}/{name}"


VARIANTS = {v.key: v for v in (
    Variant("ista", "Qwen4-35B-A3B, GSQ-RCO (ISTA-DASLab)",
            "the original model, quantized by ISTA-DASLab (the default)",
            "the ISTA model",
            "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "5ad37d0645bfce69cab202c1077fad1243e25bed",
            "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf", "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf",
            15537914144, "6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033"),
    Variant("swift", "Swift Qwen4-35B-A3B, GSQ-RCO (UkisAI)",
            "UkisAI's fine-tune of it, trained to think for fewer tokens; same speed, same n-gram table",
            "the Swift model",
            "ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF", "e7d39139c8de44ba535ae9b10c56bfa34870f160",
            "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf", "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf",
            15537914080, "f16bc2bd2fec98d1b9157920e7d02cd7aa7aa5f6d7fa950d97e5a02ca3ec1a8c"),
)}
DEFAULT = "ista"

# The default variant's names, for code that does not care which one is configured.
REPO, REV = VARIANTS[DEFAULT].repo, VARIANTS[DEFAULT].rev
SPLIT1, SPLIT2 = VARIANTS[DEFAULT].model, VARIANTS[DEFAULT].split2
BOTH = (SPLIT1, NGRAM)
SIZE = {n: s for v in VARIANTS.values() for n, s in v.size.items()} | {PROJECTOR: PROJECTOR_SIZE}
SHA = {n: s for v in VARIANTS.values() for n, s in v.sha.items()} | {PROJECTOR: PROJECTOR_SHA}
NAME = {v.model: v.label for v in VARIANTS.values()} | {NGRAM: "the n-gram table", PROJECTOR: "the image projector"}
SPLIT2_NAMES = {v.split2 for v in VARIANTS.values()}
# file name on disk: which file it is (split 2 of any variant is the n-gram table)
FOUND_AS = {**{v.model: v.model for v in VARIANTS.values()}, **{v.split2: NGRAM for v in VARIANTS.values()}, BARE: NGRAM}
MARGIN = 10**9
SKIP = ("proc", "sys", "dev", "run", "snap", "lost+found", "node_modules", "__pycache__")


def variant_of(c):
    """The configured variant; the default when the setting is empty or names one that is gone."""
    return VARIANTS.get((c or {}).get("variant") or DEFAULT, VARIANTS[DEFAULT])


def both(c):
    """The two files of the configured variant."""
    return variant_of(c).files()


def split2_for(path):
    """The name the engine expects the n-gram table to have beside this model file."""
    b = os.path.basename(path)
    return next((v.split2 for v in VARIANTS.values() if v.model == b), SPLIT2)


def total(v=None):
    """The bytes a variant needs on disk: its weights and the shared table."""
    v = v or VARIANTS[DEFAULT]
    return sum(SIZE[n] for n in v.files())


def good(path, name):
    try:
        return os.path.getsize(path) == SIZE.get(name)
    except OSError:
        return False


def clean(text):
    """A typed or given path: ~, quotes, escaped spaces and relative paths all work."""
    t = text.strip()
    if len(t) > 1 and t[0] == t[-1] and t[0] in "\"'":
        t = t[1:-1]
    elif not os.path.exists(os.path.expanduser(t)):
        t = t.replace("\\ ", " ")
    return os.path.abspath(os.path.expanduser(t))


# ---- what is configured ----------------------------------------------------------------------------------------------

def files(c):
    """The configured files: {name: path}. An empty ngram_file setting means: next to the model."""
    m = c["model"]
    if not m:
        return {}
    d = os.path.dirname(m)
    near = [c["ngram_file"]] if c["ngram_file"] else [os.path.join(d, x) for x in (split2_for(m), NGRAM, BARE)]
    return {variant_of(c).model: m, NGRAM: next((p for p in near if good(p, NGRAM)), near[0])}


def status(c):
    """What is missing (names), and whether the contents of both files were checked."""
    f = files(c)
    both_ = both(c)
    miss = [n for n in both_ if n not in f or not good(f[n], n)]
    return {"missing": miss, "verified": not miss and all(verified(f[n], n) for n in both_)}


def where(c):
    """The chosen folders, for messages."""
    f = files(c)
    if not f:
        return "not chosen yet"
    a, b = (os.path.dirname(f[n]) for n in both(c))
    a, b = conf.tilde(a), conf.tilde(b)
    return a if b in (a, a + "/ngram") else f"{a}, with the n-gram table in {b}"


def engine_path(c):
    """The path to give the engine: split 1 with split 2 beside it, through links in .neo/model where needed."""
    f = files(c)
    model, split2 = variant_of(c).model, split2_for(f[variant_of(c).model])
    beside = os.path.join(os.path.dirname(f[model]), split2)
    if os.path.basename(f[model]) == model and good(beside, NGRAM) and os.path.samefile(beside, f[NGRAM]):
        return f[model]
    d = os.path.join(conf.STATE, "model")
    os.makedirs(d, exist_ok=True)
    for name, target in ((model, f[model]), (split2, f[NGRAM])):
        p = os.path.join(d, name)
        if not (os.path.islink(p) and os.readlink(p) == target):
            if os.path.lexists(p):
                os.remove(p)
            os.symlink(target, p)
    return os.path.join(d, model)


TABLE = 42e9  # bytes in memory: the table and the token embedding
SPARE = 7e9  # for the server itself and the system


def mem(n):
    """Memory the way it is sold: a 64 GB computer has 64 of these."""
    return f"{n / 2**30:.0f} GB"


def table_place(c, available=None):
    """('ram' or 'drive', why) for the setting ngram = auto, ram or drive."""
    if available is None:
        available = S.ram()[1]
    fits = available >= TABLE + SPARE + ((PROJECTOR_RAM + (1.8e9 if c.get("image_encoder") == "processor" else 0)) if c.get("images") == "on" else 0)
    if c["ngram"] == "auto":
        return ("ram", f"it fits: {mem(available)} of memory are free") if fits else (
            "drive", f"{mem(available)} of memory are free, and keeping it there needs about {mem(TABLE + SPARE)}")
    if c["ngram"] == "ram" and not fits:
        return "ram", f"as set; but only {mem(available)} of memory are free, so much of it is read from the drive anyway, and less well than with 'drive'"
    return c["ngram"], "as set in neo.conf"


# ---- image input -----------------------------------------------------------------------------------------------------

def projector_places(c, looked=None):
    """Where the projector may be: the setting, beside the model, beside the n-gram table and in the folder above it (the
    other variant's, when its table is shared), and the folders a quick look finds."""
    out = [c["projector_file"]] if c.get("projector_file") else []
    if c.get("model"):
        t = files(c).get(NGRAM)
        real = os.path.dirname(os.path.realpath(t)) if t else None
        out += [os.path.dirname(c["model"])] + ([os.path.dirname(t), real, os.path.dirname(real)] if t else [])
    out += [e["dir"] for e in looked or []]
    out = [p if p.endswith(".gguf") else os.path.join(p, PROJECTOR) for p in out]
    return list(dict.fromkeys(out))


def projector(c):
    """The projector's path if images are on and it is there (size right), else None."""
    if (c or {}).get("images") != "on":
        return None
    return next((p for p in projector_places(c) if good(p, PROJECTOR)), None)


def images_line(c):
    """Image input in a few words, for status and doctor."""
    if c.get("images") != "on":
        return "off (./neo config images on: a 0.9 GB download)"
    p = projector(c)
    if not p:
        return "on, but the image projector is missing (./neo config images on gets it)"
    return f"on, PNG, JPEG and WebP, encoded on the {c.get('image_encoder') or 'card'} ({conf.tilde(p)}" + ("" if verified(p, PROJECTOR) else ", contents not checked yet") + ")"


def images_on(c, check=True, scripted=False):
    """The settings with image input on: the projector found (in the usual places) or downloaded beside the model, and
    checked. Raises Stop with what to do if it cannot be had."""
    c = dict(c, images="on")
    if not c.get("model"):
        raise Stop("The model is not set up yet, and the projector goes beside it.", "Set it up:  ./neo setup")
    got = projector(c) or next((p for p in projector_places(c, look(c)) if good(p, PROJECTOR)), None)
    if not got:
        here = os.path.dirname(c["model"])
        dest = os.path.join(here, PROJECTOR)
        need = SIZE[PROJECTOR] - (os.path.getsize(dest + ".part") if os.path.exists(dest + ".part") else 0)
        if S.drive(here)["free"] < need + MARGIN:
            raise Stop(f"The image projector needs {ui.size(need)} and {conf.tilde(here)} has {ui.size(S.drive(here)['free'])} free.",
                       "Free some room there, then ./neo config images on again")
        if not os.access(here, os.W_OK):
            raise Stop(f"You cannot write to {conf.tilde(here)}, where the projector would go beside the model.",
                       f"Download {PROJECTOR} yourself and set:  ./neo config projector_file FILE")
        if NO_DOWNLOAD or not ui.yes(f"Download the image projector ({ui.size(need)}, from Hugging Face, {NGRAM_REPO}) to {conf.tilde(here)}?",
                                     True, scripted=scripted):
            raise Stop("The image projector was not downloaded; image input stays off.",
                       ["To download it:  ./neo config images on  (in a terminal), or  ./neo setup --images on",
                        "If it is already somewhere:  ./neo config projector_file FILE, then ./neo config images on"])
        got = carry_out({"have": {}, "get": {PROJECTOR: dest}}, check=check, v=variant_of(c), names=(PROJECTOR,))[PROJECTOR]
    elif check:
        verify(got, PROJECTOR)
    c["projector_file"] = "" if os.path.dirname(got) == os.path.dirname(c["model"]) else got
    return c


def table_line(c):
    place, why = table_place(c)
    return f"the n-gram table is {'kept in memory' if place == 'ram' else 'read from the drive'} ({why})"


# ---- finding ---------------------------------------------------------------------------------------------------------

def scan(top, depth=3, end=None, tick=None, seen=None):
    """The files in a folder and a few levels below: [{dir, files, part}], one entry per folder (ngram/ counts as its parent)."""
    out = {}
    base = top.rstrip("/").count("/")
    for d, sub, names in os.walk(top):
        if end and time.time() > end:
            break
        real = os.path.realpath(d)
        if seen is not None:
            if real in seen:
                sub[:] = []
                continue
            seen.add(real)
        if tick:
            tick(d)
        if "ngram" in sub and os.path.islink(os.path.join(d, "ngram")):  # a linked folder, which os.walk does not enter
            names = names + [os.path.join("ngram", BARE)]
        for f in names:
            part = f.endswith(".part")
            n = FOUND_AS.get(os.path.basename(f[:-5] if part else f))
            if not n:
                continue
            p = os.path.join(d, f)
            home = os.path.dirname(d) if os.path.basename(d) == "ngram" and d != top else d
            e = out.setdefault(home, {"dir": home, "files": {}, "part": {}})
            if part:
                e["part"][n] = os.path.getsize(p)
            elif good(p, n) and (n not in e["files"] or f in SPLIT2_NAMES):
                e["files"][n] = p
        sub[:] = sorted(x for x in sub if not x.startswith(".") and x not in SKIP) if d.rstrip("/").count("/") - base < depth else []
    return [e for e in out.values() if e["files"] or e["part"]]


def running():
    """Model files of Project Neo servers that this user runs right now (started by hand, too)."""
    for d in glob.glob("/proc/[0-9]*/cmdline"):
        a = S.read(d).split("\0")
        if any(os.path.basename(x) in ("neo_server.py", "solo_server.py", "multi_gpu_server.py") for x in a[:5]):
            yield from (x for x in a if x.endswith(".gguf") and not x.startswith(conf.STATE))


def usual(c):
    """(folder, depth) of the places worth a quick look, the likeliest first."""
    home = os.path.expanduser("~")
    for p in [*files(c).values(), os.environ.get("NEO_MODEL"), *running()]:
        if p:
            yield os.path.dirname(clean(p)), 1
    hub = os.environ.get("HF_HUB_CACHE") or os.path.join(os.environ.get("HF_HOME") or os.path.join(home, ".cache/huggingface"), "hub")
    for s in sorted(glob.glob(os.path.join(hub, "models--" + NGRAM_REPO.replace("/", "--"), "snapshots", "*"))):
        yield s, 1
    for v in VARIANTS.values():
        for s in sorted(glob.glob(os.path.join(hub, "models--" + v.repo.replace("/", "--"), "snapshots", "*"))):
            yield s, 1
    yield os.path.join(conf.HOME, "models"), 3
    yield conf.HOME, 1
    yield os.path.join(home, "models"), 4
    yield os.path.join(home, "Downloads"), 2
    yield os.path.dirname(conf.HOME), 3
    yield home, 3
    for g in ("/models", "/data", "/srv", "/opt/models", "/mnt", "/media/*/*", "/run/media/*/*"):
        for p in sorted(glob.glob(g)):
            yield p, 4


def drives():
    """Every mounted drive, for the full search."""
    out = []
    for line in S.read("/proc/self/mountinfo").splitlines():
        a, _, b = line.partition(" - ")
        fs, src = (b.split() + ["", ""])[:2]
        if src.startswith("/dev/") or fs.startswith(("nfs", "cifs", "smb", "zfs", "btrfs", "overlay")):
            out.append(S.unescape(a.split()[4]))
    return sorted(set(out), key=len)


def rank(places):
    """Places with both files first; otherwise in the order they were found."""
    return sorted(places, key=lambda e: (len(e["files"]) < 2, not e["files"]))


def look(c, seconds=8):
    """A quick look in the usual places."""
    end, seen, out = time.time() + seconds, set(), []
    for top, depth in usual(c):
        if time.time() > end:
            break
        if os.path.isdir(top):
            out += [e for e in scan(top, depth, end, None, seen) if not any(same_files(e, x) for x in out)]
    return rank(out)


def same_files(a, b):
    return bool(a["files"]) and {os.path.realpath(p) for p in a["files"].values()} == {os.path.realpath(p) for p in b["files"].values()}


def search(seconds=180):
    """Every mounted drive, with a time limit."""
    t0, n, seen, out = time.time(), 0, set(), []
    line = ui.Progress("searching", 1)
    last = [0.0]

    def tick(d):
        nonlocal n
        n += 1
        if time.time() - last[0] > (0.5 if ui.TTY else 20):
            last[0] = time.time()
            line.line(f"  searching, {n} folders, {seconds - (time.time() - t0):.0f} s at most: {conf.tilde(d)[:60]}")
    ui.say(f"  Searching all drives for the two files ({seconds // 60} minutes at most).")
    for top in drives():
        out += [e for e in scan(top, 12, t0 + seconds, tick, seen) if not any(same_files(e, x) for x in out)]
    line.line(f"  searched {n} folders in {time.time() - t0:.0f} s" + (" (stopped at the time limit)" if time.time() > t0 + seconds else ""))
    line.done()
    return rank(out)


# ---- asking ----------------------------------------------------------------------------------------------------------

def describe(e, v=None):
    """What a folder holds, in the words of the variant being chosen."""
    v = v or VARIANTS[DEFAULT]
    f, p = e["files"], e["part"]
    if all(n in f for n in v.files()):
        return f"both files, {ui.size(total(v))}"
    got = [f"only {NAME[n]}, {ui.size(SIZE[n])}" for n in f if n in v.files()]
    got += [f"an unfinished download of {NAME[n]}, {ui.size(b)} so far" for n, b in p.items() if n in v.files() and n not in f]
    return "; ".join(got)


def default_folder():
    """Where to propose a download: ./models, or the drive with the most room if it does not fit there."""
    here = os.path.join(conf.HOME, "models")
    need = total() + MARGIN
    if S.drive(here)["free"] >= need:
        return here
    best = (0, here)
    for p in glob.glob("/mnt/*") + glob.glob("/media/*/*") + glob.glob("/run/media/*/*") + ["/data", "/srv", os.path.expanduser("~")]:
        if os.path.isdir(p) and os.access(p, os.W_OK):
            best = max(best, (S.drive(p)["free"], os.path.join(p, "project-neo-models")))
    return best[1] if best[0] >= need else here


def from_folder(folder):
    """What a given folder (or file) holds: the entry with the most files, in the folder itself or a few levels below."""
    if os.path.isfile(folder):
        folder = os.path.dirname(folder)
    got = rank(scan(folder)) if os.path.isdir(folder) else []
    if not got:
        return {"dir": folder, "files": {}, "part": {}}
    if len(got[0]["files"]) < 2:  # the two files in two folders below it
        e = {"dir": got[0]["dir"], "files": {}, "part": got[0]["part"]}
        for x in got:
            for n, p in x["files"].items():
                e["files"].setdefault(n, p)
        return e
    return got[0]


def given_ngram(text):
    """--ngram FILE_OR_DIR: (path of the file, or None; folder to download it to)"""
    p = clean(text)
    if os.path.isfile(p):
        if not good(p, NGRAM):
            raise Stop(f"{p} is not the n-gram table this version needs (the size differs).", f"The right file is {BARE}, {ui.size(SIZE[NGRAM])}.")
        return p, None
    f = from_folder(p)["files"].get(NGRAM) if os.path.isdir(p) else None
    return f, None if f else p


def choose(c, models=None, ngram=None, find=False, variant=None):
    """Asks for the folder. Returns the plan: {'have': {name: path}, 'get': {name: path}}.

    `variant` is a Variant or its key; without one, the user is asked."""
    v = variant if isinstance(variant, Variant) else VARIANTS[variant] if variant else ask_variant(c)
    ui.head(f"Models ({ui.size(total(v))} in total)")
    places = []
    if models is None:
        if find:
            places = search()
        else:
            ui.say("  Looking for copies that are already here.")
            places = look(c)
    while True:
        e = from_folder(clean(models)) if models is not None else ask_folder(places, ngram, v)
        if e is None:
            places = search()
            continue
        plan = make_plan(e, places, ngram, v)
        if plan:
            return plan
        if models is not None or not ui.interactive():
            raise Stop("The models are still missing.", "Run ./neo setup again when you are ready; --models DIR chooses the folder.")
        places = look(c) if not places else places


def ask_variant(c):
    """Which model file: the menu, with the configured one (or the default) as the suggestion."""
    keys = list(VARIANTS)
    cur = variant_of(c).key
    ui.head("Model")
    ui.say("  Two builds of the same model are known. They need the same engine and the same n-gram table;")
    ui.say("  only the weights differ.")
    w = max(len(v.title) for v in VARIANTS.values())
    for i, k in enumerate(keys, 1):
        v = VARIANTS[k]
        ui.say(f"  {i}  {v.title:<{w}}  {v.note}")
    d = str(keys.index(cur) + 1)

    def check(a):
        if a.isdigit() and 1 <= int(a) <= len(keys):
            return VARIANTS[keys[int(a) - 1]]
        for k in keys:
            if a.lower() in (k, VARIANTS[k].title.lower()):
                return VARIANTS[k]
        raise ValueError(f"choose a number from 1 to {len(keys)}")
    return ui.ask("Which one?", d, check)


def ask_folder(places, ngram, v=None):
    """The menu, or the plain question if nothing was found. None: search all drives."""
    v = v or VARIANTS[DEFAULT]
    n = len(places)
    if places:
        w = min(60, max(len(conf.tilde(e["dir"])) for e in places) + 4)
        for i, e in enumerate(places, 1):
            ui.say(f"  {i}  {conf.tilde(e['dir']):<{w}}{describe(e, v)}")
        ui.say(f"  {n + 1}  another folder: type a path to use it or download there")
        ui.say(f"  {n + 2}  search all drives for the files (can take minutes)")
        q, d = "Which folder?", "1"
    else:
        ui.say("  None found. Type a folder to use it or download there, or 'search' to look on all drives (can take minutes).")
        q, d = "Where should the models go?", short(default_folder())

    def check(a):
        if places and a.isdigit():
            if not 1 <= int(a) <= n + 2:
                raise ValueError(f"choose a number from 1 to {n + 2}, or type a path")
            if int(a) == n + 2:
                return None
            if int(a) == n + 1:
                return check(ui.ask("Folder", short(default_folder())))
            return places[int(a) - 1]
        if a.lower() in ("search", "s"):
            return None
        p = clean(a)
        if os.path.isfile(p) and not p.endswith(".gguf"):
            raise ValueError("that is a file, not a folder")
        if not os.path.exists(p) and p != default_folder():
            ui.say(f"  {conf.tilde(p)} does not exist.")
            if not ui.yes("Create it?", True):
                raise ValueError("choose another folder")
        return from_folder(p)
    return ui.ask(q, d, check)


def short(p):
    """./models instead of the full path, where that is what it is."""
    return "./" + os.path.relpath(p, conf.HOME) if p.startswith(conf.HOME + "/") and os.getcwd() == conf.HOME else conf.tilde(p)


def make_plan(e, places, ngram, v=None):
    """Uses what is there, says what is missing and asks before any download. None: choose again."""
    v = v or VARIANTS[DEFAULT]
    need = v.files()
    have, get = {n: p for n, p in e["files"].items() if n in need}, {}
    to = None
    if ngram is not None:
        path, to = given_ngram(ngram)
        have.pop(NGRAM, None)
        if path:
            have[NGRAM] = path
    for n in need:
        if n in have:
            ui.ok(f"{NAME[n]}: {conf.tilde(have[n])}")
    for n in need:
        if n in have or (n == NGRAM and to):
            continue
        other = next((x["files"][n] for x in places if n in x["files"]), None)
        if other:
            ui.say(f"  {NAME[n].capitalize()} is not there, but there is a copy: {conf.tilde(other)}")
            if ui.yes("Use that one from where it is?", True):
                have[n] = other
    if len(have) == 2:
        return {"have": have, "get": {}}
    if NO_DOWNLOAD:
        raise Stop(f"Missing in {conf.tilde(e['dir'])}: " + " and ".join(NAME[n] for n in need if n not in have) + " (--no-download was given).",
                   ["Leave --no-download out to download it, or say where it is:", "./neo setup --models DIR --ngram FILE_OR_DIR"])
    for n in need:
        if n not in have:
            get[n] = os.path.join(to, BARE) if n == NGRAM and to else os.path.join(e["dir"], n)

    def left(n):
        p = get[n] + ".part"
        return SIZE[n] - (os.path.getsize(p) if os.path.exists(p) else 0)
    if len(get) == 2 and not to and S.drive(e["dir"])["free"] < sum(map(left, get)) + MARGIN and S.drive(e["dir"])["free"] > left(v.model) + MARGIN \
            and ui.interactive():
        ui.warn(f"Both files do not fit there ({ui.size(S.drive(e['dir'])['free'])} free), but the model alone does.")
        a = ui.ask(f"Another folder for the n-gram table ({ui.size(SIZE[NGRAM])})? A path, or 'no'", "no")
        if a.lower() not in ("no", "n"):
            return make_plan(e, places, a, v)
    ui.say("  To download from Hugging Face (" + v.repo + "):")
    by = {}
    for n, p in get.items():
        more = "" if left(n) == SIZE[n] else f", {ui.size(left(n))} of it still missing" if left(n) else ", already here, to be checked"
        ui.say(f"    {NAME[n]:<17} {ui.size(SIZE[n])}{more}, to {conf.tilde(os.path.dirname(p))}")
        dev = os.stat(S.existing(p)).st_dev
        by.setdefault(dev, [p, 0])[1] += left(n)
    for p, need in by.values():
        d = S.drive(p)
        ui.say(f"    The drive: {d['kind']}, {ui.size(d['free'])} free.")
        if d["free"] < need + MARGIN:
            msg = f"Not enough room: {ui.size(need + MARGIN)} are needed and {ui.size(d['free'])} are free."
            if not ui.interactive():
                raise Stop(msg, ["Choose a folder on another drive:  ./neo setup --models DIR", "The n-gram table can go to its own drive:  --ngram DIR"])
            ui.fail(msg, "Choose a folder on another drive.")
            return None
        if d["kind"] in ("hard disk", "network drive"):
            ui.warn(f"That is a {d['kind']}. Loading takes minutes, and it is only usable at all if the n-gram table fits into memory "
                    "(about 46 GB free). An SSD is better.")
        if not os.access(S.existing(p), os.W_OK):
            msg = f"You cannot write to {conf.tilde(S.existing(p))}."
            if not ui.interactive():
                raise Stop(msg, "Choose a folder that belongs to you.")
            ui.fail(msg, "Choose a folder that belongs to you.")
            return None
    if not ui.yes(f"Download {ui.size(sum(map(left, get)))}? (It can be interrupted and continued; the time left is shown.)", True):
        return None
    return {"have": have, "get": get}


NO_DOWNLOAD = False


# ---- getting and checking --------------------------------------------------------------------------------------------

def mark(path):
    st = os.stat(path)
    return [st.st_size, st.st_mtime_ns]


def verified(path, name):
    return conf.state("verified", {}).get(os.path.realpath(path)) == mark(path) + [SHA[name]]


def remember(path, name):
    v = conf.state("verified", {})
    v[os.path.realpath(path)] = mark(path) + [SHA[name]]
    conf.save_state("verified", v)


def verify(path, name):
    if verified(path, name):
        return
    bar = ui.Progress(f"checking {NAME[name]}", SIZE[name])
    got = net.hash_file(path, None, bar.update)
    bar.update(SIZE[name], True)
    bar.done()
    if got != SHA[name]:
        raise Stop(f"{NAME[name].capitalize()} is damaged or another version: {path}",
                   ["Its size is right, but its contents are not (SHA-256).",
                    "Move or delete that file, then run ./neo setup again to download a good copy."])
    remember(path, name)


def carry_out(plan, check=True, v=None, names=None):
    """Downloads what the plan says, checks the files (names: which; default the variant's two, and the projector if the plan
    has it), and returns {name: path}."""
    v = v or VARIANTS[DEFAULT]
    have = dict(plan["have"])
    for n, p in plan["get"].items():
        if not good(p, n):
            try:
                os.makedirs(os.path.dirname(p), exist_ok=True)
            except OSError as e:
                raise Stop(f"Cannot create {os.path.dirname(p)}: {e.strerror}.", "Choose a folder that belongs to you:  ./neo setup --models DIR")
            net.fetch(v.url(n), p, SHA[n], SIZE[n], NAME[n])
            remember(p, n)
            mine = conf.state("downloaded", [])
            if p not in mine:
                conf.save_state("downloaded", mine + [p])
        have[n] = p
    if v.model in plan["get"]:  # our own download: the link there makes the folder complete for other programs, too
        beside = os.path.join(os.path.dirname(have[v.model]), v.split2)
        if not os.path.lexists(beside):
            local = os.path.join(os.path.dirname(have[v.model]), NGRAM)
            near = os.path.exists(local) and os.path.samefile(have[NGRAM], local)
            os.symlink(NGRAM if near else os.path.realpath(have[NGRAM]), beside)
    for n in names or (*v.files(), *([PROJECTOR] if PROJECTOR in have else [])):
        if check:
            verify(have[n], n)
    return have


def switch(c, key, check=True):
    """./neo config variant KEY: the settings with the other variant's weights in place of the current ones.

    They are looked for beside the current model and in the usual places. Where they are not, only they are downloaded
    (15.5 GB), into the current model's folder: the n-gram table is the same file for every variant and stays where it is."""
    v = VARIANTS[key]
    c = dict(c)
    if variant_of(c).key == key and c["model"] and good(c["model"], v.model):
        return c
    table = files(c).get(NGRAM)
    table = table if table and good(table, NGRAM) else None
    here = os.path.dirname(c["model"]) if c["model"] else ""
    got = os.path.join(here, v.model) if here and good(os.path.join(here, v.model), v.model) else None
    if not got:
        got = next((e["files"][v.model] for e in look(c) if v.model in e["files"]), None)
    if not got:
        if not here or not table:
            raise Stop(f"{v.label.capitalize()} is not here, and the setup is not complete.", f"Set it up:  ./neo setup --variant {key}")
        dest = os.path.join(here, v.model)
        need = SIZE[v.model] - (os.path.getsize(dest + ".part") if os.path.exists(dest + ".part") else 0)
        free = S.drive(here)["free"]
        if free < need + MARGIN:
            raise Stop(f"{v.label.capitalize()} needs {ui.size(need)} and {conf.tilde(here)} has {ui.size(free)} free.",
                       f"Download it somewhere else:  ./neo setup --variant {key} --models DIR")
        ui.say(f"  {v.label.capitalize()} is not here. Only it is missing: the n-gram table is shared and stays where it is.")
        if NO_DOWNLOAD or not ui.yes(f"Download it ({ui.size(need)}, from Hugging Face, {v.repo}) to {conf.tilde(here)}?", True, scripted=False):
            raise Stop(f"{v.label.capitalize()} was not downloaded; the setting is unchanged.",
                       [f"To download it:  ./neo config variant {key}  (in a terminal), or  ./neo setup --variant {key}",
                        "If it is already somewhere:  ./neo config model DIR"])
        got = carry_out({"have": {NGRAM: table}, "get": {v.model: dest}}, check=check, v=v)[v.model]
    elif check:
        verify(got, v.model)
    c["model"], c["variant"] = got, key
    if table and not c["ngram_file"] and status(c)["missing"]:  # the table is not beside the new file: point at it
        c["ngram_file"] = os.path.realpath(table)
    return c


def which(c):
    """The configured model in a few words, for status and doctor."""
    v = variant_of(c)
    return f"{v.title} (variant {v.key})"
