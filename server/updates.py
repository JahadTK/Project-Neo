"""The web page's "Check for updates" button: GitHub's latest release against the installed version.

The server asks GitHub only when the button is clicked (POST /neo/update-check, under the API key like every /neo/ path);
it never checks by itself. The page's "Update now" runs ./neo update (monitor.Monitor.update, setup/neolib/update.py), which does the checks
and the test on the card. Standard library only.

NEO_UPDATE_API: another address for the latest release's JSON (tests and stand-ins).
"""
import json
import os
import re
import socket
import time
import urllib.error
import urllib.request

REPO = "JahadTK/Project-Neo"
API = f"https://api.github.com/repos/{REPO}/releases/latest"
AGENT = "project-neo-server"
TIMEOUT = 10
NOTES_MAX = 20000   # characters of the release notes passed to the page
REMEMBER_S = 60     # a second click within a minute is answered from the first one, so clicks cannot use up the rate limit


def parse(v):
    """'v0.8.0', '0.8.0', '0.8.0-rc1' -> (0, 8, 0, 0 or -1); None if it is not a version."""
    m = re.fullmatch(r"v?(\d+)\.(\d+)(?:\.(\d+))?(-[0-9A-Za-z.]+)?", str(v or "").strip())
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3) or 0), -1 if m.group(4) else 0


def newer(latest, installed):
    """True if latest is a newer version than installed; None if either is not a version."""
    a, b = parse(latest), parse(installed)
    return None if a is None or b is None else a > b


_last = {}  # url -> (time, answer)


def check(installed, url=None, now=None):
    """What the page shows: {ok, installed, latest, newer, notes, name, published, url, command} or {ok: False, reason, message}.
    reason: offline (no network or GitHub not reached), rate_limited, not_found (no release yet), error."""
    url = url or os.environ.get("NEO_UPDATE_API") or API
    now = time.time() if now is None else now
    got = _last.get(url)
    if got and now - got[0] < REMEMBER_S:
        return dict(got[1], installed=installed, newer=newer(got[1].get("latest"), installed) if got[1].get("ok") else None,
                    remembered=True)
    req = urllib.request.Request(url, headers={"User-Agent": AGENT, "Accept": "application/vnd.github+json",
                                               "X-GitHub-Api-Version": "2022-11-28"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            rel = json.loads(r.read(4 << 20) or b"{}")
    except urllib.error.HTTPError as e:
        return failed(e, installed)
    except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError, OSError) as e:
        why = getattr(e, "reason", e)
        return {"ok": False, "installed": installed, "reason": "offline",
                "message": f"GitHub could not be reached ({why}). Check the network, or try again later."}
    except ValueError:
        return {"ok": False, "installed": installed, "reason": "error", "message": "GitHub's answer was not readable."}
    if not isinstance(rel, dict) or not rel.get("tag_name"):
        return {"ok": False, "installed": installed, "reason": "error", "message": "GitHub's answer has no release in it."}
    tag = str(rel["tag_name"])
    latest = tag[1:] if tag[:1] == "v" else tag
    body = str(rel.get("body") or "")
    out = {"ok": True, "latest": latest, "name": str(rel.get("name") or tag), "published": rel.get("published_at"),
           "url": rel.get("html_url") if str(rel.get("html_url") or "").startswith("https://github.com/") else None,
           "notes": body[:NOTES_MAX] + ("\n..." if len(body) > NOTES_MAX else ""), "command": "./neo update"}
    _last[url] = (now, out)
    return dict(out, installed=installed, newer=newer(latest, installed))


def failed(e, installed):
    h = e.headers or {}
    if e.code in (403, 429) and (h.get("X-RateLimit-Remaining") == "0" or e.code == 429 or h.get("Retry-After")):
        reset = h.get("X-RateLimit-Reset")
        wait = ""
        try:
            if reset:
                wait = f" It resets at {time.strftime('%H:%M', time.localtime(int(reset)))}."
            elif h.get("Retry-After"):
                wait = f" Try again in {int(h.get('Retry-After'))} s."
        except ValueError:
            pass
        return {"ok": False, "installed": installed, "reason": "rate_limited",
                "message": "GitHub's limit for questions from this address (60 an hour) is used up." + wait}
    if e.code == 404:
        return {"ok": False, "installed": installed, "reason": "not_found", "message": "GitHub lists no release of Project Neo."}
    return {"ok": False, "installed": installed, "reason": "error", "message": f"GitHub answered {e.code} {e.reason}."}
