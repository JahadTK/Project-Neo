"""./neo update: fetch, check, test, and only then replace. The new version is tested from .neo/stage with this
installation's settings and models; the installed files change last, in one step."""
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile

from . import conf, engine, proc, system as S, ui
from .ui import Stop

STAGE = os.path.join(conf.STATE, "stage")


def git(*a, ok=True, timeout=600):
    rc, out, err = S.run(["git", "-C", conf.HOME, "-c", "core.fileMode=false", *a], timeout, env=dict(os.environ, GIT_TERMINAL_PROMPT="0", LC_ALL="C"))
    if rc == 127:
        raise Stop("git is not installed.", S.install_hint("git"))
    if rc and ok:
        raise Stop(f"git {a[0]} failed: {(err or out).strip()[-600:]}", "Nothing was changed.")
    return out.strip() if ok else (rc, out.strip(), err.strip())


def check_repo():
    if not os.path.exists(os.path.join(conf.HOME, ".git")):
        raise Stop("This folder is not a git clone (a ZIP download?), so it cannot update itself.",
                   ["Get a clone next to it; the models are reused, not downloaded again:",
                    "git clone https://github.com/JahadTK/Project-Neo.git neo-new && cd neo-new && ./neo setup"])
    mine = git("status", "--porcelain", "--untracked-files=no")
    # a file that differs only in its line endings (CRLF in the repository, LF asked for by .gitattributes, as five files
    # were in 0.5.1) was not changed by anyone, and the update may replace it
    def eol_only(line):
        flag, _, path = line.strip().partition(" ")
        return set(flag) <= {"M"} and git("diff", "--ignore-cr-at-eol", "--quiet", "HEAD", "--", path.strip(), ok=False)[0] == 0
    mine = "\n".join(x for x in mine.splitlines() if not eol_only(x))
    if mine:
        raise Stop("These files were changed by hand, and an update would overwrite them:\n" + "\n".join("    " + x for x in mine.splitlines()[:20]),
                   ["Put your changes aside:     git stash        (later: git stash pop)", "Or throw them away:         git checkout -- .",
                    "Then run the same command again."])


def show(rev, path):
    rc, out, _ = git("show", f"{rev}:{path}", ok=False)
    return out if rc == 0 else ""


def news(old, text):
    """The sections of CHANGELOG.md that are newer than version old."""
    out = []
    for sec in re.split(r"^(?=## )", text, flags=re.M)[1:]:
        if sec[3:].split()[0] == old:
            break
        out.append(sec.rstrip())
    return "\n\n".join(out[:5])


def staged(cmd, *a):
    """Runs a command of the new version's own neo, on this installation."""
    return subprocess.call([sys.executable, "-B", os.path.join(STAGE, "setup/neo_cli.py"), cmd, *a],
                           env=dict(os.environ, NEO_INSTALL=conf.HOME))


def fresh(*a):
    """Runs the installed neo as it is on disk now (the code in this process may be the previous one)."""
    return subprocess.call([sys.executable, "-B", os.path.join(conf.HOME, "setup/neo_cli.py"), *a])


def update():
    check_repo()
    u = conf.state("update")
    if u:
        if git("rev-parse", "HEAD") == u.get("to"):
            ui.say("The last update was interrupted after the new version was installed and tested. Start it with ./neo start")
        else:
            ui.say("The last update was interrupted. Nothing had been replaced; starting over.")
        if any(w["root"] != conf.HOME for w in proc.workers()):
            proc.stop(quiet=True)
    up = git("rev-parse", "--abbrev-ref", "@{upstream}", ok=False)
    remote, branch = up[1].split("/", 1) if up[0] == 0 and "/" in up[1] else ("origin", "main")
    ui.say("Looking for a new version.")
    git("fetch", "--quiet", "--no-tags", remote, branch)
    new, cur = git("rev-parse", "FETCH_HEAD"), git("rev-parse", "HEAD")
    vold = conf.version(conf.HOME)
    if git("merge-base", "--is-ancestor", new, cur, ok=False)[0] == 0:
        conf.drop_state("update")
        ui.say(f"Version {vold} is the newest.")
        return 0
    if git("merge-base", "--is-ancestor", cur, new, ok=False)[0]:
        raise Stop("This clone has commits of its own, so neo cannot update it.", f"Merge by hand:  git pull {remote} {branch}  then ./neo setup")
    vnew = show(new, "VERSION") or new[:8]
    ui.head(f"Version {vold} is installed; {vnew} is available.")
    ui.say(news(vold, show(new, "CHANGELOG.md")) or git("log", "--format=- %s", f"{cur}..{new}", "-n", "20"))
    ui.say()
    if not ui.yes("Update now? Models and settings stay as they are.", True):
        return 0

    c = conf.load(quiet=True)
    ws = proc.workers()
    was = bool(ws)
    conf.save_state("update", {"from": cur, "to": new, "was_running": was})
    shutil.rmtree(STAGE, ignore_errors=True)
    os.makedirs(STAGE)
    raw = subprocess.run(["git", "-C", conf.HOME, "archive", "--format=tar", new], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE).stdout
    with tarfile.open(fileobj=io.BytesIO(raw)) as t:
        t.extractall(STAGE, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
    stopped = False
    try:
        if c is not None:
            ui.head("Getting the new version's engine and packages")
            if staged("_prepare"):
                raise Stop("The new version could not be prepared.", f"Nothing was replaced; version {vold} stays.")
            ui.head("Testing the new version")
            if was and not ui.yes("The test needs the card, so the running server stops for a few minutes and then starts again. Go on?", True):
                ui.say(f"Version {vold} stays. Run ./neo update again when the server may stop; the downloads are kept.")
                return 0
            if was:
                proc.stop()
                stopped = True
            if staged("_try"):
                raise Stop(f"Version {vnew} did not pass its test on this computer.", f"Nothing was replaced; version {vold} stays.")
        keep = {engine.folder(conf.HOME), engine.folder(STAGE)}
        if c is not None:
            keep |= {engine.venv(conf.HOME), engine.venv(STAGE)}
        before = conf.state("previous")
        conf.save_state("previous", {"commit": cur, "version": vold})
        rc, _, err = git("merge", "--ff-only", "--quiet", new, ok=False)
        if rc or git("rev-parse", "HEAD") != new:
            raise Stop(f"git could not put the new files in place: {err[-400:]}", f"Version {vold} stays.")
    except BaseException as e:
        conf.drop_state("update")
        shutil.rmtree(STAGE, ignore_errors=True)
        if stopped:
            ui.say(f"Starting version {vold} again.")
            try:
                proc.start()
            except Stop as s:
                ui.say(f"It did not start: {s}")
        raise e
    conf.drop_state("update")
    shutil.rmtree(STAGE, ignore_errors=True)
    ui.ok(f"version {vnew} is installed")
    if was and fresh("start"):
        ui.say(f"The new version does not start here. Going back to {vold}.")
        go_back(cur)
        if before:  # what --rollback goes back to is again what it was
            conf.save_state("previous", before)
        else:
            conf.drop_state("previous")
        again = "is running again" if fresh("start") == 0 else "is installed again, but does not start either (see above)"
        raise Stop(f"The update was undone; version {vold} {again}.", "Please open a GitHub issue with ./neo doctor's output and ./neo logs.")
    engine.prune(keep)
    ui.say(f"To go back to {vold}:  ./neo update --rollback")
    return 0


def go_back(commit):
    git("reset", "--quiet", "--keep", commit)  # --keep refuses rather than lose local changes


def rollback():
    p = conf.state("previous")
    if not p:
        raise Stop("There is no previous version to go back to.", "Only the last update made with ./neo update can be undone.")
    check_repo()
    vnow = conf.version(conf.HOME)
    if not ui.yes(f"Go back from version {vnow} to {p['version']}?", True):
        return 0
    was = bool(proc.workers())
    if was:
        proc.stop()
    go_back(p["commit"])
    conf.drop_state("previous")
    conf.drop_state("update")
    ui.ok(f"version {p['version']} is installed")
    if os.path.exists(os.path.join(conf.HOME, "setup/neo_cli.py")):
        if conf.load(quiet=True) is not None and fresh("_prepare"):
            raise Stop("The previous version's engine is missing and could not be fetched.", "Run ./neo setup")
        if was:
            return fresh("start")
    ui.say("To get the newest version again:  ./neo update")
    return 0
