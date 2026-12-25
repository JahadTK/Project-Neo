"""Stored conversations deleted from the drive while no engine has them open: the server is stopped, or has never loaded a card.
With an open store the engine does it (engine/src/disk.cpp, DiskStore::forget): only it knows which conversations are in use.

The folder is the user's choice and may hold anything. Only files with exactly the names the engine gives are touched, only plain
files of this user, never what a link points to, and never the folder itself."""
import contextlib
import os
import re
import stat
import struct
import time

from . import conf

NAME = re.compile(r"neo-[0-9a-f]{16}\.(idx|dat|tmp)")
MAGIC = b"NEO-CONV "  # how an index begins, whatever its version


def folder(c):
    return os.path.expanduser(c["conversations_folder"]) or os.path.join(conf.STATE, "conversations")


def folders(c):
    """Where conversations are: each model has its own folder below that one; before 1.0 they were in the folder itself."""
    return [folder(c)] + [os.path.join(folder(c), m) for m in conf.MODELS]


def move_in(c, m):
    """What an earlier version stored goes to the folder of model m, once: before any model has its own."""
    base, own = folder(c), os.path.join(folder(c), m)
    if any(os.path.isdir(os.path.join(base, x)) for x in conf.MODELS):
        return
    os.makedirs(own, mode=0o700, exist_ok=True)
    for name, f in ours(base).items():
        for end in sorted(f):  # the data before its index
            with contextlib.suppress(OSError):
                os.rename(os.path.join(base, f"{name}.{end}"), os.path.join(own, f"{name}.{end}"))


def ours(d):
    """{conversation: {ending: lstat}} of the folder's conversation files."""
    out = {}
    try:
        names = os.listdir(d)
    except OSError:
        return out
    for n in names:
        if NAME.fullmatch(n):
            try:
                s = os.lstat(os.path.join(d, n))
            except OSError:
                continue
            if stat.S_ISREG(s.st_mode) and s.st_uid == os.geteuid():
                out.setdefault(n[:-4], {})[n[-3:]] = s
    return out


def stored(d, older=0.0, dry=False):
    """(how many, their bytes) of the conversations last used `older` seconds ago or earlier (0: all), deleted unless dry."""
    n = size = 0
    for name, f in ours(d).items():
        p = os.path.join(d, name)
        if "idx" in f:
            try:
                with open(p + ".idx", "rb") as x:
                    if x.read(len(MAGIC)) != MAGIC:
                        continue  # the name is ours, the contents are not
            except OSError:
                continue
        last = max(s.st_mtime for s in f.values())
        if older > 0 and time.time() - last < older:
            continue
        n += "idx" in f  # data without an index was never finished: it goes too, but it was no conversation
        size += sum(s.st_blocks * 512 for s in f.values())
        for e in () if dry else ("idx", "tmp", "dat"):  # the index first: without it the data means nothing
            if e in f:
                try:
                    os.unlink(p + "." + e)
                except OSError:
                    pass
    return n, size


def listed(d):
    """The folder's conversations: {"file", "tokens" (None: written by another version), "start" (its first tokens), "bytes", "age"}."""
    out = []
    for name, f in ours(d).items():
        if "idx" not in f:
            continue
        tokens = start = None
        try:
            with open(os.path.join(d, name + ".idx"), "rb") as x:  # DiskStore::write_index: 16 bytes, the fingerprint, two sizes, the tokens
                if not x.read(16).startswith(MAGIC):
                    continue
                n = struct.unpack("<Q", x.read(8))[0]
                if n < 4096:
                    x.seek(n + 16, 1)
                    k = struct.unpack("<Q", x.read(8))[0]
                    if 0 < k <= 1 << 21:
                        b = x.read(4 * min(k, 65536))
                        if len(b) == 4 * min(k, 65536):
                            tokens, start = k, list(struct.unpack(f"<{len(b) // 4}i", b))
        except (OSError, struct.error):
            pass
        out.append({"file": name, "tokens": tokens, "start": start, "bytes": sum(s.st_blocks * 512 for s in f.values()),
                    "age": max(0.0, time.time() - max(s.st_mtime for s in f.values()))})
    return out


def delete(d, names):
    """(how many, their bytes) of these conversations of the folder, deleted."""
    n = size = 0
    for name, f in ours(d).items():
        if name in names and "idx" in f:
            try:
                with open(os.path.join(d, name + ".idx"), "rb") as x:
                    if x.read(len(MAGIC)) != MAGIC:
                        continue
            except OSError:
                continue
            n += 1
            size += sum(s.st_blocks * 512 for s in f.values())
            for e in ("idx", "tmp", "dat"):
                if e in f:
                    with contextlib.suppress(OSError):
                        os.unlink(os.path.join(d, name + "." + e))
    return n, size


def used(c):
    """{model: (conversations, bytes)} of what is on the drive; "" for the folder itself, where versions before 1.0 stored."""
    out = {}
    for m, d in zip(("", *conf.MODELS), folders(c)):
        f = ours(d).values()
        out[m] = (sum("idx" in x for x in f), sum(s.st_blocks * 512 for x in f for s in x.values()))
    return out


def trim(c, limit, busy=()):
    """The drive space counts for all models together: while more than `limit` bytes are used, the conversations used longest ago go, of the
    models that are not loaded (busy: those that are; their processes keep to their own part). Returns the bytes that are freed."""
    over, freed, old = sum(b for _, b in used(c).values()) - limit, 0, []
    if over <= 0:
        return 0
    for m, d in zip(("", *conf.MODELS), folders(c)):
        if m not in busy:
            old += [(max(s.st_mtime for s in f.values()), d, n, f) for n, f in ours(d).items()]
    for _, d, n, f in sorted(old, key=lambda x: x[:3]):
        if freed >= over:
            break
        p = os.path.join(d, n)
        try:
            with open(p + ".idx", "rb") as x:
                if x.read(len(MAGIC)) != MAGIC:
                    continue
        except OSError:
            continue
        for e in ("idx", "tmp", "dat"):
            if e in f:
                with contextlib.suppress(OSError):
                    os.unlink(p + "." + e)
        freed += sum(s.st_blocks * 512 for s in f.values())
    return freed


def shares(total, use):
    """How much of `total` each loaded model may use: what the others leave, and at least an equal part. use: {model: bytes}."""
    return {m: max(total - sum(b for k, b in use.items() if k != m), total / len(use)) for m in use}
