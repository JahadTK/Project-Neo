"""The model files: find them, ask where they are or should go, download them, check them.

Two files make a working model: split 1 (the weights) and the n-gram table, which the engine wants beside it as split 2;
where they are apart, links in .neo/model put the two together. Nothing is written into a folder of the user's except
files downloaded there on request.

More than one model file is known (VARIANTS). They share the n-gram table byte for byte, so a variant is only its
weights, and the table is taken from the release that carries it under its plain name whichever variant is chosen."""
import copy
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
# The same table in Q8_0, about half the size and rounded (the setting ngram_table = small)
NGRAM_Q8 = "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"
NGRAM_Q8_SIZE = 21760487616
NGRAM_Q8_SHA = "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"
TABLES = {"full": NGRAM, "small": NGRAM_Q8}  # the setting ngram_table: which file
# The image projector (image input, optional): the vision tower as released, BF16, the same file for every variant. It comes
# from the release that carries the n-gram table, at the same pinned revision.
PROJECTOR = "mmproj-Qwen4-35B-A3B-BF16.gguf"
PROJECTOR_SIZE = 902822048
PROJECTOR_SHA = "93d26db1c905ea7fe0635cd85ff7622c477b94dc5d6fbe3f9926a14ad123d69a"
PROJECTOR_RAM = 1e9  # bytes of memory the image encoder takes: its file; on the processor 1.8 GB more, its weights widened to fp32


def cap(text):
    """The text with a capital first; the names in it stay as they are."""
    return text[:1].upper() + text[1:]


class Variant:
    """One known model file: the repository its weights come from, and how to recognise them.

    `split2` is the name the engine expects the n-gram table to have beside split 1. It is not downloaded under that
    name (the table comes from NGRAM_REPO, which carries it as NGRAM); it is only linked to."""

    def __init__(self, key, title, note, label, repo, rev, model, split2, size, sha, draft_set="draft_set_qwen4.txt", folder="",
                 own=None, pair=False):
        self.key, self.title, self.note, self.label = key, title, note, label
        self.repo, self.rev = repo, rev
        self.model, self.split2 = model, split2
        self.draft_set = draft_set  # in engine/data: the tokens this model generates most, for MTP drafting
        self.size = {model: size, NGRAM: NGRAM_SIZE, NGRAM_Q8: NGRAM_Q8_SIZE}
        self.sha = {model: sha, NGRAM: NGRAM_SHA, NGRAM_Q8: NGRAM_Q8_SHA}
        self.table = NGRAM  # which of TABLES it runs with (with_table)
        self.folder = folder  # in the repository
        self.own = own is not None  # its split 2 is a table of its own: (size, SHA-256)
        self.pair = pair  # larger than one card: meant for two that work as one (gpus = 0+1); on one it streams experts, at under half the speed
        if own:
            self.table, self.size, self.sha = split2, {model: size, split2: own[0]}, {model: sha, split2: own[1]}

    SHORT = {"ista": ("Qwen4 35B", "IQ3_XXS", "The original. Fits on one card."), "swift": ("Swift Qwen4 35B", "IQ3_XXS", "A fine-tune that thinks for fewer tokens. Fits on one card."),
             "iq2s": ("Qwen4 35B", "IQ2_S", "The smallest, a little less accurate. Room for the longest contexts."),
             "q4": ("Qwen4 35B", "Q4_K_XL", "The most accurate. Made for two cards; on one it is less than half as fast.")}
    short, quant, about = (property(lambda self, i=i: self.SHORT[self.key][i]) for i in range(3))  # for the page

    def with_table(self, name):
        v = copy.copy(self)
        v.table = self.table if self.own else name
        return v

    def files(self):
        """The two files this variant needs."""
        return (self.model, self.table)

    def url(self, name):
        """Where to download one of its files from."""
        repo, rev = (NGRAM_REPO, NGRAM_REV) if name in (NGRAM, NGRAM_Q8, PROJECTOR) else (self.repo, self.rev)
        return f"{os.environ.get('HF_ENDPOINT') or 'https://huggingface.co'}/{repo}/resolve/{rev}/{self.folder if repo == self.repo and name in (self.model, self.split2) else ''}{name}"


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
    Variant("iq2s", "Qwen4-35B-A3B, GSQ-RCO, IQ2_S (ISTA-DASLab)",
            "the original in fewer bits: 2.1 GB smaller on the card, and less accurate",
            "the IQ2_S model",
            "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "5ad37d0645bfce69cab202c1077fad1243e25bed",
            "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf", "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf",
            13386391840, "d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11"),
    Variant("q4", "Qwen4-35B-A3B, UD-Q4_K_XL (Unsloth)",
            "Unsloth's larger one, more accurate: for two cards that work as one (gpus = 0+1); on one card less than half as fast. It has its own n-gram table, 11.5 GB",
            "the Q4 model",
            "unsloth/Qwen4-35B-A3B-GGUF", "3260a77d6f04ad2a5b227b1915b6a1d148140fad",
            "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
            24719106144, "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6", folder="UD-Q4_K_XL/",
            own=(11520258240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"), pair=True),
)}
DEFAULT = "ista"

# The default variant's names, for code that does not care which one is configured.
REPO, REV = VARIANTS[DEFAULT].repo, VARIANTS[DEFAULT].rev
SPLIT1, SPLIT2 = VARIANTS[DEFAULT].model, VARIANTS[DEFAULT].split2
BOTH = (SPLIT1, NGRAM)
SIZE = {n: s for v in VARIANTS.values() for n, s in v.size.items()} | {PROJECTOR: PROJECTOR_SIZE}
SHA = {n: s for v in VARIANTS.values() for n, s in v.sha.items()} | {PROJECTOR: PROJECTOR_SHA}
NAME = {v.model: v.label for v in VARIANTS.values()} | {NGRAM: "the n-gram table", NGRAM_Q8: "the small n-gram table", PROJECTOR: "the image projector"} | {v.split2: "the Q4 model's n-gram table" for v in VARIANTS.values() if v.own}
SPLIT2_NAMES = {v.split2 for v in VARIANTS.values()}
# file name on disk: which file it is (split 2 of a variant is the n-gram table, its own one or the shared one)
FOUND_AS = {**{v.model: v.model for v in VARIANTS.values()}, **{v.split2: v.table for v in VARIANTS.values()}, BARE: NGRAM, os.path.basename(NGRAM_Q8): NGRAM_Q8}
MARGIN = 10**9
SKIP = ("proc", "sys", "dev", "run", "snap", "lost+found", "node_modules", "__pycache__")


def variant_of(c):
    """The configured variant (with the configured n-gram table); the default when the setting is empty or names one that is gone."""
    return VARIANTS.get((c or {}).get("variant") or DEFAULT, VARIANTS[DEFAULT]).with_table(TABLES.get((c or {}).get("ngram_table") or "full", NGRAM))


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
    v = variant_of(c)
    near = [c["ngram_file"]] if c["ngram_file"] else [os.path.join(d, x) for x in (split2_for(m), v.table, os.path.basename(v.table))]
    return {v.model: m, v.table: next((p for p in near if good(p, v.table)), near[0])}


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
    v = variant_of(c)
    model, split2 = v.model, split2_for(f[v.model])
    beside = os.path.join(os.path.dirname(f[model]), split2)
    if os.path.basename(f[model]) == model and good(beside, v.table) and os.path.samefile(beside, f[v.table]):
        return f[model]
    d = os.path.join(conf.STATE, "model")
    os.makedirs(d, exist_ok=True)
    for name, target in ((model, f[model]), (split2, f[v.table])):
        p = os.path.join(d, name)
        if not (os.path.islink(p) and os.readlink(p) == target):
            if os.path.lexists(p):
                os.remove(p)
            os.symlink(target, p)
    return os.path.join(d, model)


TABLE = 42e9  # bytes in memory: the table and the token embedding
EXPERTS = {"iq2s": 10.6e9, "q4": 23.0e9}  # bytes of system memory a 12 GB card's experts take (once for all cards): these files, and
EXPERTS_ELSE = 12.6e9       # the others


def streams(c):
    """Whether a card of this model holds only a part of its experts: a 12 GB card, or a single one with a model larger than a card."""
    if not c or not c.get("gpus"):
        return False
    return bool(S.small_cards() & set(conf.gpus(c))) or variant_of(c).pair and not conf.paired(c)


def experts_ram(c):
    """System memory that stays reserved for the experts: only when a card is used that cannot hold them all."""
    return EXPERTS.get(variant_of(c).key, EXPERTS_ELSE) if streams(c) else 0


def table_bytes(c):
    """What the configured n-gram table takes in memory, with the token embedding."""
    return TABLE - NGRAM_SIZE + SIZE[variant_of(c).table]


SPARE = 7e9  # for the server itself and the system


def mem(n):
    """Memory the way it is sold: a 64 GB computer has 64 of these."""
    return f"{n / 2**30:.0f} GB"


def table_place(c, available=None):
    """('ram' or 'drive', why) for the setting ngram = auto, ram or drive."""
    if available is None:
        available = max(0, S.ram()[1] - experts_ram(c))
    need = table_bytes(c) + SPARE
    fits = available >= need + ((PROJECTOR_RAM + (1.8e9 if c.get("image_encoder") == "processor" else 0)) if c.get("images") == "on" else 0)
    if c["ngram"] == "auto":
        return ("ram", f"it fits: {mem(available)} of memory are free") if fits else (
            "drive", f"{mem(available)} of memory are free, and keeping it there needs about {mem(need)}")
    if c["ngram"] == "ram" and not fits:
        return "ram", f"as set; but only {mem(available)} of memory are free, so much of it is read from the drive anyway, and less well than with 'drive'"
    return c["ngram"], "as set in neo.conf"


def place_beside(d, others=()):
    """table_place for model d (a view) next to others that run: models with the same table share one copy of it."""
    free = max(0, S.ram()[1] - experts_ram(d))
    for name, size in {variant_of(o).table: table_bytes(o) for o in others if o["ngram"] != "drive"}.items():
        if name != variant_of(d).table:
            free -= size
    return table_place(d, max(0, free))


def fetch(c, m, check=True):
    """The settings with model m's files set up: they are looked for here, and downloaded after asking if they are nowhere."""
    base = conf.main(c) if c[f"{conf.main(c)}.model"] else next(iter(conf.there(c)), None)
    if base is None:
        raise Stop("No model is set up yet.", "Run ./neo setup")
    return conf.put(c, switch(conf.view(c, m if c[f"{m}.model"] else base), m, check=check))


# ---- image input -----------------------------------------------------------------------------------------------------

def projector_places(c, looked=None):  # c: a view
    """Where the projector may be: the setting, beside the model, beside the n-gram table and in the folder above it (the
    other variant's, when its table is shared), and the folders a quick look finds."""
    out = [c["projector_file"]] if c.get("projector_file") else []
    if c.get("model"):
        t = files(c).get(variant_of(c).table)
        real = os.path.dirname(os.path.realpath(t)) if t else None
        out += [os.path.dirname(c["model"])] + ([os.path.dirname(t), real, os.path.dirname(real)] if t else [])
    for m in conf.MODELS:  # one for all models: it may be beside another one, or beside that one's table
        if c.get(f"{m}.model") and m != c.get("variant"):
            t = files(conf.view(c, m)).get(VARIANTS[m].table)
            out += [os.path.dirname(c[f"{m}.model"])] + ([os.path.dirname(os.path.realpath(t)), os.path.dirname(os.path.dirname(os.path.realpath(t)))] if t else [])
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
            names = names + [os.path.join("ngram", os.path.basename(t)) for t in TABLES.values()]
        for f in names:
            part = f.endswith(".part")
            n = FOUND_AS.get(os.path.basename(f[:-5] if part else f))
            if not n:
                continue
            p = os.path.join(d, f)
            if n == NGRAM and good(p, NGRAM_Q8):  # split 2 of a folder made for the small table
                n = NGRAM_Q8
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


def given_ngram(text, table=NGRAM):
    """--ngram FILE_OR_DIR: (path of the file, or None; folder to download it to)"""
    p = clean(text)
    if os.path.isfile(p):
        if not good(p, table):
            raise Stop(f"{p} is not the n-gram table this version needs (the size differs).",
                       f"The right file is {os.path.basename(table)}, {ui.size(SIZE[table])}.")
        return p, None
    f = from_folder(p)["files"].get(table) if os.path.isdir(p) else None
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
    ui.say("  These builds of the model are known. They need the same engine and the same n-gram table;")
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
        path, to = given_ngram(ngram, v.table)
        have.pop(v.table, None)
        if path:
            have[v.table] = path
    for n in need:
        if n in have:
            ui.ok(f"{NAME[n]}: {conf.tilde(have[n])}")
    for n in need:
        if n in have or (n == v.table and to):
            continue
        other = next((x["files"][n] for x in places if n in x["files"]), None)
        if other:
            ui.say(f"  {cap(NAME[n])} is not there, but there is a copy: {conf.tilde(other)}")
            if ui.yes("Use that one from where it is?", True):
                have[n] = other
    if len(have) == 2:
        return {"have": have, "get": {}}
    if NO_DOWNLOAD:
        raise Stop(f"Missing in {conf.tilde(e['dir'])}: " + " and ".join(NAME[n] for n in need if n not in have) + " (--no-download was given).",
                   ["Leave --no-download out to download it, or say where it is:", "./neo setup --models DIR --ngram FILE_OR_DIR"])
    for n in need:
        if n not in have:
            get[n] = os.path.join(to, os.path.basename(n)) if n == v.table and to else os.path.join(e["dir"], n)

    def left(n):
        p = get[n] + ".part"
        return SIZE[n] - (os.path.getsize(p) if os.path.exists(p) else 0)
    if len(get) == 2 and not to and S.drive(e["dir"])["free"] < sum(map(left, get)) + MARGIN and S.drive(e["dir"])["free"] > left(v.model) + MARGIN \
            and ui.interactive():
        ui.warn(f"Both files do not fit there ({ui.size(S.drive(e['dir'])['free'])} free), but the model alone does.")
        a = ui.ask(f"Another folder for the n-gram table ({ui.size(SIZE[v.table])})? A path, or 'no'", "no")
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
                    f"(about {(SIZE[v.table] + 5e9) / 1e9:.0f} GB free). An SSD is better.")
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
        raise Stop(f"{cap(NAME[name])} is damaged or another version: {path}",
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
            local = os.path.join(os.path.dirname(have[v.model]), v.table)
            near = os.path.exists(local) and os.path.samefile(have[v.table], local)
            os.symlink(v.table if near else os.path.realpath(have[v.table]), beside)
    for n in names or (*v.files(), *([PROJECTOR] if PROJECTOR in have else [])):
        if check:
            verify(have[n], n)
    return have


def switch(c, key, check=True):
    """./neo config variant KEY: the settings with the other variant's weights in place of the current ones.

    They are looked for beside the current model and in the usual places. Where they are not, only they are downloaded
    (15.5 GB), into the current model's folder: the n-gram table is the same file for every variant and stays where it is."""
    v = VARIANTS[key].with_table(TABLES.get(c["ngram_table"], NGRAM))
    c = dict(c)
    if variant_of(c).key == key and c["model"] and good(c["model"], v.model):
        return c
    table = files(c).get(v.table)
    table = table if table and good(table, v.table) else None
    if table is None and c["model"] and v.table != variant_of(c).table:  # to or from a model file with a table of its own
        c["ngram_file"] = ""
        known = [p for p in conf.state("verified", {}) if good(p, v.table)] + [e["files"][v.table] for e in look(c) if v.table in e["files"]]
        table = known[0] if known else os.path.join(os.path.dirname(c["model"]), os.path.basename(v.table))
        if not known:
            get_table(c, v, table, check)
    here = os.path.dirname(c["model"]) if c["model"] else ""
    got = os.path.join(here, v.model) if here and good(os.path.join(here, v.model), v.model) else None
    if not got:
        got = next((e["files"][v.model] for e in look(c) if v.model in e["files"]), None)
    if not got:
        if not here or not table:
            raise Stop(f"{cap(v.label)} is not here, and the setup is not complete.", f"Set it up:  ./neo setup --variant {key}")
        dest = os.path.join(here, v.model)
        need = SIZE[v.model] - (os.path.getsize(dest + ".part") if os.path.exists(dest + ".part") else 0)
        free = S.drive(here)["free"]
        if free < need + MARGIN:
            raise Stop(f"{cap(v.label)} needs {ui.size(need)} and {conf.tilde(here)} has {ui.size(free)} free.",
                       f"Download it somewhere else:  ./neo setup --variant {key} --models DIR")
        ui.say(f"  {cap(v.label)} is not here. Only it is missing: the n-gram table is there and stays where it is.")
        if NO_DOWNLOAD or not ui.yes(f"Download it ({ui.size(need)}, from Hugging Face, {v.repo}) to {conf.tilde(here)}?", True, scripted=False):
            raise Stop(f"{cap(v.label)} was not downloaded; the setting is unchanged.",
                       [f"To download it:  ./neo config variant {key}  (in a terminal), or  ./neo setup --variant {key}",
                        "If it is already somewhere:  ./neo config model DIR"])
        got = carry_out({"have": {v.table: table}, "get": {v.model: dest}}, check=check, v=v)[v.model]
    elif check:
        verify(got, v.model)
    eye = projector(c)
    c["model"], c["variant"] = got, key
    if eye and not projector(c):  # the image projector is the same for every variant, and stays where it is
        c["projector_file"] = os.path.realpath(eye)
    if table and not c["ngram_file"] and status(c)["missing"]:  # the table is not beside the new file: point at it
        c["ngram_file"] = os.path.realpath(table)
    return c


def get_table(c, v, dest, check):
    """Downloads the n-gram table of v to dest, after asking."""
    need = SIZE[v.table] - (os.path.getsize(dest + ".part") if os.path.exists(dest + ".part") else 0)
    room = need + (0 if any(v.model in e["files"] for e in look(c)) else SIZE[v.model])
    free = S.drive(os.path.dirname(dest))["free"]
    if free < room + MARGIN:
        raise Stop(f"{cap(v.label)} needs {ui.size(room)} and {conf.tilde(os.path.dirname(dest))} has {ui.size(free)} free.",
                   f"Download it somewhere else:  ./neo setup --variant {v.key} --models DIR")
    if NO_DOWNLOAD or not ui.yes(f"Download {NAME[v.table]} ({ui.size(need)}, from Hugging Face) to {conf.tilde(os.path.dirname(dest))}?", True, scripted=False):
        raise Stop(f"{cap(NAME[v.table])} was not downloaded; the setting is unchanged.",
                   f"To download it:  ./neo config variant {v.key}  (in a terminal), or  ./neo setup --variant {v.key}")
    carry_out({"have": {}, "get": {v.table: dest}}, check=check, v=v, names=(v.table,))


def switch_table(c, key, check=True):
    """./neo config ngram_table KEY: the settings with the other n-gram table: found beside the current files or in the usual places, or
    downloaded beside the model, after asking. The one used before is left where it is."""
    old, c = c, dict(c, ngram_table=key)
    if variant_of(c).own:  # it has its own table; the setting is for the other model files
        return c
    name = TABLES[key]
    if not c["model"] or not good(c["model"], variant_of(c).model):
        raise Stop("The model is not set up yet, and the table goes beside it.", "Set it up:  ./neo setup")
    here = os.path.dirname(c["model"])
    was = files(old)[variant_of(old).table]
    near = [was, *(os.path.join(d, x) for d in dict.fromkeys((here, os.path.dirname(was), os.path.dirname(os.path.realpath(was)))) for x in (name, os.path.basename(name)))]
    got = next((p for p in near if good(p, name)), None) or next((e["files"][name] for e in look(c) if name in e["files"]), None)
    if not got:
        dest = os.path.join(here, name)
        need = SIZE[name] - (os.path.getsize(dest + ".part") if os.path.exists(dest + ".part") else 0)
        free = S.drive(here)["free"]
        if free < need + MARGIN:
            raise Stop(f"{cap(NAME[name])} needs {ui.size(need)} and {conf.tilde(here)} has {ui.size(free)} free.",
                       ["Free some room there, then try again", f"Or download {os.path.basename(name)} yourself and set:  ./neo config ngram_file FILE"])
        if NO_DOWNLOAD or not ui.yes(f"Download {NAME[name]} ({ui.size(need)}, from Hugging Face, {NGRAM_REPO}) to {conf.tilde(here)}?", True, scripted=False):
            raise Stop(f"{cap(NAME[name])} was not downloaded; the setting is unchanged.",
                       [f"To download it:  ./neo config ngram_table {key}  (in a terminal)"])
        got = carry_out({"have": {}, "get": {name: dest}}, check=check, v=variant_of(c), names=(name,))[name]
    elif check:
        verify(got, name)
    c["ngram_file"] = ""
    if status(c)["missing"] or not os.path.samefile(files(c)[name], got):
        c["ngram_file"] = os.path.realpath(got)
    return c


def which(c):
    """The configured model in a few words, for status and doctor."""
    v = variant_of(c)
    return f"{v.title} (variant {v.key})"
