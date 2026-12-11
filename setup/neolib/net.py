"""Downloads with resume, retries and a SHA-256 check."""
import hashlib
import os
import ssl
import time
import urllib.error
import urllib.request

from . import ui
from .ui import Stop

AGENT = "project-neo-setup"
TRIES = 8  # attempts in a row without any progress


def wait_s(n):
    return float(os.environ.get("NEO_RETRY_WAIT") or min(60, 2 ** n))


def fetch(url, path, sha256, total, label):
    """Downloads url to path through path.part; a rerun continues the .part file. The file appears only if the hash fits."""
    part = path + ".part"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    h = hashlib.sha256()
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if have > total:
        os.remove(part)
        have = 0
    if have:
        bar = ui.Progress(f"{label}: checking the part already here", have)
        hash_file(part, h, bar.update)
        bar.done()
        ui.say(f"  continuing at {ui.size(have)}")
    bar = ui.Progress(label, total, have)
    fails = 0
    with open(part, "ab") as f:
        while have < total:
            before = have
            try:
                req = urllib.request.Request(url, headers={"User-Agent": AGENT, **({"Range": f"bytes={have}-"} if have else {})})
                with urllib.request.urlopen(req, timeout=60) as r:
                    if have and r.status != 206:  # the server does not resume: start over
                        f.truncate(0)
                        h, have = hashlib.sha256(), 0
                        bar = ui.Progress(label, total)
                    while have < total:
                        b = r.read(min(1 << 20, total - have))
                        if not b:
                            break
                        f.write(b)
                        h.update(b)
                        have += len(b)
                        bar.update(have)
                why = "the connection ended early"
            except urllib.error.HTTPError as e:
                why = f"the server answered {e.code} {e.reason}"
                if e.code in (401, 403, 404, 410):
                    bar.done()
                    raise Stop(f"Cannot download {label}: {why}.\n  {url}",
                               "If a newer Project Neo exists, it may have the right address: ./neo update")
            except ssl.SSLCertVerificationError as e:
                raise no_certificates(e)
            except (urllib.error.URLError, OSError) as e:
                if isinstance(getattr(e, "reason", None), ssl.SSLCertVerificationError):
                    raise no_certificates(e)
                if getattr(e, "errno", None) == 28:
                    raise Stop(f"The drive is full while writing {os.path.basename(path)}.",
                               "Make room and run the same command again; the download continues where it stopped.")
                why = str(getattr(e, "reason", e))
            if have < total:
                fails = 0 if have > before else fails + 1
                if fails >= TRIES:
                    bar.done()
                    raise Stop(f"The download of {label} keeps failing: {why}.",
                               "Check the internet connection and run the same command again; it continues where it stopped.")
                bar.done()
                ui.say(f"  {why}; trying again")
                f.flush()
                time.sleep(wait_s(fails))
        f.flush()
        os.fsync(f.fileno())
    bar.update(have, True)
    bar.done()
    if h.hexdigest() != sha256:
        os.remove(part)
        raise Stop(f"{label} arrived damaged (its SHA-256 is not the expected one). The copy was deleted.",
                   "Run the same command again to download it anew. If it happens twice, the drive or the memory may be faulty.")
    os.replace(part, path)


def no_certificates(e):
    from .system import install_hint
    return Stop("The secure connection could not be checked: this system has no (or outdated) root certificates.",
                [install_hint("ca-certificates"), "and check that the computer's date and time are right."])


def hash_file(path, h=None, progress=None):
    h = h or hashlib.sha256()
    n = 0
    buf = bytearray(8 << 20)
    view = memoryview(buf)
    with open(path, "rb", buffering=0) as f:
        while True:
            k = f.readinto(buf)
            if not k:
                return h.hexdigest()
            h.update(view[:k])
            n += k
            if progress:
                progress(n)
