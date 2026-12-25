#!/usr/bin/env python3
"""release/release.py VERSION [--dry-run] [--title TITLE] [--config FILE] [--steps a,b,...] [--repack]: Project Neo's
release, in the order it has always been done by hand, stopping before anything public until "yes" is typed.

  check    the clone is clean, VERSION and CHANGELOG.md say VERSION, the tag is not on GitHub yet
  pack     the engine file built on the build machine (release/pack.sh with the pinned toolchain) and pinned in
           setup/engine.json (reused when it was already built from the same source)
  commit   ONE public commit on top of GitHub's main (git commit-tree), so the private history never goes public; the
           paths in [public] exclude are left out. It is kept as the local branch pub-VERSION.
  scan     the files that commit changes, and its message, against the private-details patterns of the config
  gate     clean images on the build machine (box.sh): a fresh install and an update from the previous release, each
           against a stand-in GitHub (a bare repo from a bundle) and a local server for the engine file
  ---- here it asks; only a typed "yes" goes on. --dry-run stops here and prints what publishing would do.
  publish  tag, GitHub release with the engine file, main pushed, the wiki pushed, the pin committed on this branch
  retest   the same clean-image tests against the real GitHub

The config (default .neo/release.conf, which is never committed: it holds host names, paths and the scan patterns) is
made from release/release.conf.example. The state of a release is kept in .neo/release/VERSION/, so a run that stopped
continues; --steps runs only some steps (they still need the earlier ones' results). Standard library only; needs git,
ssh and scp, and gh for publishing.
"""
import argparse
import configparser
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEPS = ["check", "pack", "commit", "scan", "gate", "publish", "retest"]
PUBLIC = {"publish", "retest"}


class Fail(Exception):
    pass


def say(*a):
    print(*a, flush=True)


def head(t):
    say(f"\n==== {t}")


# ---------------------------------------------------------------------------------------------------------- helpers
def run(cmd, *, cwd=ROOT, env=None, input=None, check=True, capture=True):
    r = subprocess.run(cmd, cwd=cwd, env=dict(os.environ, **(env or {})), input=input, stdout=subprocess.PIPE if capture else None,
                       stderr=subprocess.PIPE if capture else None)
    if check and r.returncode:
        err = (r.stderr or b"").decode("utf-8", "replace").strip()[-1500:] if capture else ""
        raise Fail(f"{cmd[0]} {' '.join(cmd[1:3])}... failed ({r.returncode}): {err}")
    return r


def git(*a, env=None, input=None, check=True):
    r = run(["git", "-c", "core.autocrlf=false", *a], env=env, input=input, check=check)
    return r.stdout.decode("utf-8", "replace").strip() if r.returncode == 0 else None


class Config:
    def __init__(self, path):
        if not os.path.exists(path):
            raise Fail(f"No config at {path}. Copy release/release.conf.example there and fill it in (it stays out of git).")
        p = configparser.ConfigParser(interpolation=None)
        p.read(path, encoding="utf-8")
        self.p = p
        self.ssh = p.get("server", "ssh")
        self.dir = p.get("server", "dir")
        self.toolchain = p.get("server", "toolchain")
        self.jobs = p.get("server", "jobs", fallback="8")
        self.box = p.get("server", "box")
        self.rootfs = p.get("server", "rootfs")
        self.models = p.get("server", "models")
        self.card = p.getint("server", "card")
        self.port = p.getint("server", "port")
        self.http_port = p.getint("server", "http_port", fallback=8197)
        self.images = p.get("server", "images", fallback="ubuntu24").split()
        self.remote = p.get("public", "remote", fallback="https://github.com/JahadTK/Project-Neo.git")  # a remote's name or URL
        self.track = p.get("public", "track", fallback="public")  # GitHub's branch is fetched to refs/remotes/TRACK/BRANCH
        self.branch = p.get("public", "branch", fallback="main")
        self.repo = p.get("public", "repo", fallback="JahadTK/Project-Neo")
        self.wiki = p.get("public", "wiki", fallback="")
        self.wiki_branch = p.get("public", "wiki_branch", fallback="master")
        self.exclude = lines(p.get("public", "exclude", fallback=""))
        self.name = p.get("public", "author_name", fallback="")
        self.email = p.get("public", "author_email", fallback="")
        self.trailer = p.get("public", "trailer", fallback="").strip()
        self.patterns = [re.compile(x, re.I) for x in lines(p.get("scan", "patterns", fallback=""))]
        self.allow = [re.compile(x, re.I) for x in lines(p.get("scan", "allow", fallback=""))]
        self.skip = lines(p.get("scan", "skip", fallback="release/release.conf.example"))
        if not self.patterns:
            raise Fail("The config has no [scan] patterns: the private-details scan would find nothing.")


def lines(v):
    return [x.strip() for x in v.splitlines() if x.strip() and not x.strip().startswith("#")]


class Server:
    def __init__(self, cfg):
        self.c = cfg

    def sh(self, script, check=True, input=None):
        """script on the server (sent on stdin); with input, script is one command line and input its stdin."""
        cmd = ["ssh", "-o", "BatchMode=yes", self.c.ssh] + (["bash -s"] if input is None else [script])
        r = run(cmd, input=(script if input is None else input).encode(), check=False)
        out = r.stdout.decode("utf-8", "replace")
        if check and r.returncode:
            raise Fail(f"on the server: {r.stderr.decode('utf-8', 'replace').strip()[-1500:] or out[-1500:]}")
        return out

    def put(self, local, remote):
        run(["scp", "-q", "-o", "BatchMode=yes", local, f"{self.c.ssh}:{remote}"])

    def get(self, remote, local):
        run(["scp", "-q", "-o", "BatchMode=yes", f"{self.c.ssh}:{remote}", local])

    def job(self, unit, script, log, poll=20):
        """script under systemd-run on the server, watched to the end; returns (exit code, log text)."""
        rd = os.path.dirname(log)
        body = f"set -o pipefail\n{script}\n"
        self.sh(f"mkdir -p {rd} && cat > {rd}/{unit}.sh", input=body)
        self.sh(f"systemctl --user stop {unit} 2>/dev/null; rm -f {rd}/{unit}.rc; "
                f"systemd-run --user --unit={unit} --collect -p WorkingDirectory=$HOME "
                f"bash -c 'bash {rd}/{unit}.sh > {log} 2>&1; echo $? > {rd}/{unit}.rc' > /dev/null")
        t0, last = time.time(), ""
        while True:
            time.sleep(poll)
            st = self.sh(f"cat {rd}/{unit}.rc 2>/dev/null; echo; tail -1 {log} 2>/dev/null", check=False).split("\n", 1)
            if st[0].strip():
                rc = int(st[0])
                break
            line = st[1].strip() if len(st) > 1 else ""
            if line and line != last:
                say(f"  [{int(time.time() - t0)} s] {line[:160]}")
                last = line
        return rc, self.sh(f"cat {log}", check=False)


# ---------------------------------------------------------------------------------------------------------- the release
class Release:
    def __init__(self, a, cfg):
        self.a, self.c = a, cfg
        self.v = a.version
        self.tag = "v" + self.v
        self.srv = Server(cfg)
        self.here = os.path.join(ROOT, ".neo", "release", self.v)
        os.makedirs(self.here, exist_ok=True)
        self.state_file = os.path.join(self.here, "state.json")
        self.st = json.load(open(self.state_file)) if os.path.exists(self.state_file) else {}
        self.rd = f"{cfg.dir}/{self.v}"     # on the server
        self.pub_ref = f"refs/heads/pub-{self.v}"

    def save(self):
        with open(self.state_file, "w") as f:
            json.dump(self.st, f, indent=1)

    # ---- check
    def check(self):
        head(f"check: Project Neo {self.v}")
        if git("status", "--porcelain", "--untracked-files=no"):
            raise Fail("The clone has changes that are not committed; the release is made from the last commit.")
        ver = git("show", "HEAD:VERSION")
        if ver != self.v:
            raise Fail(f"VERSION says {ver}, not {self.v}.")
        ch = git("show", "HEAD:CHANGELOG.md")
        if not re.search(rf"^## {re.escape(self.v)}(\s+\([0-9-]+\))?\s*$", ch, re.M):  # dated, as "## 0.7.0 (2026-12-15)"
            raise Fail(f"CHANGELOG.md has no section '## {self.v}' (is it still 'Unreleased'?).")
        if re.search(r"^## Unreleased", ch, re.M):
            say("  note: CHANGELOG.md still has an 'Unreleased' section; it is published as it is.")
        git("fetch", "--quiet", "--no-tags", self.c.remote, f"+refs/heads/{self.c.branch}:{self.upstream()}", "+refs/tags/v*:refs/tags/v*")
        if git("ls-remote", "--tags", self.c.remote, f"refs/tags/{self.tag}"):
            raise Fail(f"{self.tag} is on GitHub already.")
        prev = self.previous()
        say(f"  HEAD {git('rev-parse', '--short', 'HEAD')}, GitHub's {self.c.branch} {git('rev-parse', '--short', self.upstream())} "
            f"({git('show', self.upstream() + ':VERSION')}), the update tests start from {prev}")
        self.st["head"] = git("rev-parse", "HEAD")
        self.save()

    def upstream(self):
        return f"refs/remotes/{self.c.track}/{self.c.branch}"

    def previous(self):
        tags = git("tag", "--merged", self.upstream(), "--sort=-v:refname", "v*").split()
        if not tags:
            raise Fail(f"No release tag on {self.c.remote}/{self.c.branch}.")
        return self.a.previous or tags[0]

    # ---- pack
    def source_id(self):
        sys.path.insert(0, os.path.join(ROOT, "setup"))
        sys.dont_write_bytecode = True
        from neolib import engine  # noqa
        with tempfile.TemporaryDirectory() as t:  # the committed tree, not the working copy
            raw = run(["git", "-c", "core.autocrlf=false", "-c", "core.eol=lf", "archive", "--format=tar", "HEAD", "engine"]).stdout
            import io
            import tarfile
            with tarfile.open(fileobj=io.BytesIO(raw)) as tf:
                tf.extractall(t, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
            return engine.source_id(t)

    def pack(self):
        head("pack: the engine file")
        sid = self.source_id()
        e = self.st.get("engine")
        if e and e.get("source") == sid and not self.a.repack:
            have = self.srv.sh(f"sha256sum {self.rd}/out/{e['file']} 2>/dev/null | cut -c1-64", check=False).strip()
            if have == e["sha256"]:
                say(f"  built before from this source: {e['file']}, {e['sha256'][:16]}... (--repack builds it again)")
                return
        self.srv.sh(f"rm -rf {self.rd}/tree && mkdir -p {self.rd}/tree {self.rd}/out")
        raw = run(["git", "-c", "core.autocrlf=false", "-c", "core.eol=lf", "archive", "--format=tar", "HEAD"]).stdout
        run(["ssh", "-o", "BatchMode=yes", self.c.ssh, f"tar -x -m -C {self.rd}/tree"], input=raw)
        say(f"  {len(raw) / 1e6:.1f} MB of source to the server; building with {self.c.toolchain} (some minutes)")
        rc, log = self.srv.job(f"neo-release-pack-{self.v.replace('.', '')}",
                               f"cd {self.rd}/tree && JOBS={self.c.jobs} bash release/pack.sh {self.rd}/out {self.c.toolchain}",
                               f"{self.rd}/pack.log")
        if rc:
            raise Fail("release/pack.sh failed:\n" + log[-2500:])
        m = json.loads(self.srv.sh(f"cat {self.rd}/tree/setup/engine.json"))
        if m["source"] != sid or m["version"] != self.v:
            raise Fail(f"the pinned engine is for source {m['source'][:12]} / {m['version']}, not this one")
        for line in log.splitlines():
            if "glibc" in line:
                say("  " + line)
        say(f"  {m['file']}: {m['size'] / 1e6:.1f} MB, SHA-256 {m['sha256'][:16]}...")
        self.st["engine"] = m
        self.save()

    # ---- commit
    def public_tree(self):
        """HEAD's tree, with setup/engine.json pinned and the excluded paths left out (a temporary index: no branch changes)."""
        m = self.st.get("engine")
        if not m:
            raise Fail("run the pack step first")
        idx = os.path.join(self.here, "index")
        env = {"GIT_INDEX_FILE": idx}
        if os.path.exists(idx):
            os.remove(idx)
        git("read-tree", "HEAD", env=env)
        blob = git("hash-object", "-w", "--stdin", input=(json.dumps(m, indent=1) + "\n").encode())
        git("update-index", "--cacheinfo", f"100644,{blob},setup/engine.json", env=env)
        gone = []
        for pat in self.c.exclude:
            out = git("ls-files", "-z", "--", pat, env=env)
            for p in filter(None, out.split("\0")):
                git("rm", "-q", "--cached", "--", p, env=env)
                gone.append(p)
        tree = git("write-tree", env=env)
        os.remove(idx)
        return tree, gone

    def commit(self):
        head("commit: one public commit on GitHub's main")
        tree, gone = self.public_tree()
        parent = git("rev-parse", self.upstream())
        title = self.a.title or (f"Project Neo {self.v}" + (" (dry run)" if self.a.dry_run else ""))
        if not self.a.title and not self.a.dry_run:
            raise Fail("--title is needed for the public commit's message (Project Neo VERSION: what is new)")
        msg = title if title.startswith("Project Neo") else f"Project Neo {self.v}: {title}"
        if self.c.trailer:
            msg += "\n\n" + self.c.trailer
        env = {}
        if self.c.name:
            env.update(GIT_AUTHOR_NAME=self.c.name, GIT_COMMITTER_NAME=self.c.name)
        if self.c.email:
            env.update(GIT_AUTHOR_EMAIL=self.c.email, GIT_COMMITTER_EMAIL=self.c.email)
        old = self.st.get("pub")
        if old and git("rev-parse", old + "^{tree}") == tree and git("rev-parse", old + "^") == parent and git("log", "-1", "--format=%B", old).strip() == msg:
            pub = old
            say(f"  unchanged since the last run: {pub[:10]}")
        else:
            pub = git("commit-tree", tree, "-p", parent, "-m", msg, env=env)
        git("update-ref", self.pub_ref, pub)
        n = len(git("diff", "--name-only", parent, pub).split())
        say(f"  {pub[:10]} on {parent[:10]}: {n} files changed, as pub-{self.v}; left out: {', '.join(gone) or 'nothing'}")
        say(f"  message: {msg}")
        if git("rev-list", "--count", f"{parent}..{pub}") != "1":
            raise Fail("the public commit is not exactly one commit on top of GitHub's main")
        self.st["pub"] = pub
        self.save()

    # ---- scan
    def scan(self):
        head("scan: private details in what goes public")
        pub = self.st.get("pub") or git("rev-parse", self.pub_ref)
        parent = git("rev-parse", pub + "^")
        import fnmatch
        files = [f for f in git("diff", "--name-only", "--diff-filter=AMR", parent, pub).split("\n") if f]
        skipped = [f for f in files if any(fnmatch.fnmatch(f, k) for k in self.c.skip)]
        files = [f for f in files if f not in skipped]
        if skipped:
            say(f"  not scanned (the config's skip): {', '.join(skipped)}")
        hits = []
        for f in files:
            raw = run(["git", "cat-file", "blob", f"{pub}:{f}"]).stdout
            if b"\0" in raw[:8000]:
                hits += self.scan_binary(f, raw)
                continue
            for no, line in enumerate(raw.decode("utf-8", "replace").splitlines(), 1):
                hits += [(f, no, line, m) for m in self.matches(line)]
        msg = git("log", "-1", "--format=%B", pub)
        for no, line in enumerate(msg.splitlines(), 1):
            hits += [("(commit message)", no, line, m) for m in self.matches(line)]
        names = "\n".join(files)
        for m in self.matches(names):
            hits.append(("(file names)", 0, m, m))
        say(f"  {len(files)} changed files and the commit message, {len(self.c.patterns)} patterns")
        for f, no, line, m in hits[:60]:
            say(f"  HIT {f}:{no}: {m!r} in {line.strip()[:150]!r}")
        if hits:
            raise Fail(f"{len(hits)} private details found (allow them in the config's [scan] allow if they are not private)")
        say("  nothing found")
        self.st["scanned"] = pub
        self.save()

    def matches(self, line):
        """The pattern matches in line that no allow match covers (an allowed address does not excuse the rest of its line)."""
        ok = [m.span() for a in self.c.allow for m in a.finditer(line)]
        out = []
        for p in self.c.patterns:
            for m in p.finditer(line):
                if not any(a <= m.start() and m.end() <= b for a, b in ok):
                    out.append(m.group(0))
        return out

    def scan_binary(self, f, raw):
        """Images and other binary files: their printable strings (PNG text chunks, EXIF) are scanned too."""
        hits = []
        for s in re.findall(rb"[\x20-\x7e]{6,}", raw):
            t = s.decode("ascii")
            hits += [(f, 0, t, m) for m in self.matches(t)]
        return hits

    # ---- gate (and retest)
    def gate(self, real=False):
        what = "retest: from the real GitHub" if real else "gate: clean images against a stand-in GitHub"
        head(what)
        pub = self.st.get("pub")
        if not real and self.st.get("scanned") != pub:
            raise Fail("the scan has not passed for this commit")
        prev = self.previous()
        m = self.st["engine"]
        pm = json.loads(git("show", f"{prev}:setup/engine.json"))
        g = f"{self.rd}/{'real' if real else 'gate'}"
        if not real:
            bundle = os.path.join(self.here, "public.bundle")
            tags = git("tag", "--merged", self.upstream(), "v*").split()
            git("bundle", "create", "-q", bundle, self.pub_ref, *[f"refs/tags/{t}" for t in tags])
            self.srv.sh(f"rm -rf {g} && mkdir -p {g}/rel")
            self.srv.put(bundle, f"{g}/public.bundle")
        else:
            self.srv.sh(f"rm -rf {g} && mkdir -p {g}")
        script = GATE.format(
            g=g, out=f"{self.rd}/out", file=m["file"], prev_file=pm["file"], prev_sha=pm["sha256"],
            prev_url=f"{pm['base']}/{pm['file']}", version=self.v, prev=prev, box=self.c.box, rootfs=self.c.rootfs,
            models=self.c.models, card=self.c.card, port=self.c.port, http=self.c.http_port, images=" ".join(self.c.images),
            real="1" if real else "", branch=f"pub-{self.v}", repo=f"https://github.com/{self.c.repo}.git",
            unit=f"neo-release-http-{self.v.replace('.', '')}")
        rc, log = self.srv.job(f"neo-release-{'real' if real else 'gate'}-{self.v.replace('.', '')}", script, f"{g}/gate.log", poll=30)
        with open(os.path.join(self.here, ("real" if real else "gate") + ".log"), "w", encoding="utf-8") as f:
            f.write(log)
        checks = re.findall(r"^CHECK (\S+) (PASS|FAIL) ?(.*)$", log, re.M)
        want = len(self.c.images) * 2 * len(GATE_CHECKS) + len(self.c.images) * 3  # + a clean-clone or update line each, and the context sizes
        for name, verdict, detail in checks:
            if verdict == "FAIL" or self.a.verbose:
                say(f"  {verdict} {name} {detail}")
        bad = [c for c in checks if c[1] == "FAIL"]
        say(f"  {len(checks) - len(bad)} of {len(checks)} checks passed ({want} expected); the log: {os.path.join(self.here, 'gate.log')}")
        if rc or bad or len(checks) < want:
            raise Fail(f"the {'retest' if real else 'gate'} did not pass (exit {rc}); see the log")
        self.st["real_passed" if real else "gate_passed"] = pub
        self.save()

    # ---- publish
    def plan(self):
        pub, notes = self.st["pub"], os.path.join(self.here, "notes.md")
        return [
            ["git", "tag", self.tag, pub],
            ["git", "push", self.c.remote, f"refs/tags/{self.tag}"],
            ["gh", "release", "create", self.tag, os.path.join(self.here, self.st["engine"]["file"]), "--repo", self.c.repo,
             "--title", git("log", "-1", "--format=%s", pub), "--notes-file", notes, "--verify-tag"],
            ["git", "push", self.c.remote, f"{pub}:refs/heads/{self.c.branch}"],
        ] + ([["git", "-C", self.c.wiki, "push", "origin", f"HEAD:{self.c.wiki_branch}"]] if self.c.wiki else [])

    def notes(self):
        ch = git("show", f"{self.st['pub']}:CHANGELOG.md")
        sec = re.split(r"^(?=## )", ch, flags=re.M)
        body = next((s for s in sec if s.startswith(f"## {self.v}")), "")
        text = body.split("\n", 1)[1].strip() if body else ""
        with open(os.path.join(self.here, "notes.md"), "w", encoding="utf-8") as f:
            f.write(text + "\n")
        return text

    def confirm(self):
        head("ready to publish")
        pub = self.st["pub"]
        if self.st.get("gate_passed") != pub or self.st.get("scanned") != pub:
            raise Fail("the scan and the gate must pass for this very commit first")
        notes = self.notes()
        say(f"  version {self.v}, commit {pub[:10]}: {git('log', '-1', '--format=%s', pub)}")
        say(f"  engine file {self.st['engine']['file']} ({self.st['engine']['sha256'][:16]}...)")
        say(f"  release notes: {len(notes.splitlines())} lines from CHANGELOG.md ({os.path.join(self.here, 'notes.md')})")
        if self.c.wiki:
            w = subprocess.run(["git", "-C", self.c.wiki, "log", "--oneline", f"origin/{self.c.wiki_branch}..HEAD"],
                               stdout=subprocess.PIPE, text=True).stdout.strip()
            say(f"  wiki: {len(w.splitlines())} commits to push" + (":\n    " + w.replace("\n", "\n    ") if w else ""))
        say("  publishing runs:")
        for c in self.plan():
            say("    " + " ".join(shlex.quote(x) for x in c))
        if self.a.dry_run:
            say("\nDry run: nothing was published. Without --dry-run, this is where it asks for a typed yes.")
            return False
        try:
            ans = input(f"\nPublish Project Neo {self.v} to GitHub? Type yes to go on: ")
        except EOFError:
            ans = ""
        if ans.strip() != "yes":
            say("Not published.")
            return False
        return True

    def publish(self):
        head("publish")
        m = self.st["engine"]
        local = os.path.join(self.here, m["file"])
        if not (os.path.exists(local) and sha256(local) == m["sha256"]):
            self.srv.get(f"{self.rd}/out/{m['file']}", local)
            if sha256(local) != m["sha256"]:
                raise Fail("the engine file arrived with another SHA-256")
        if self.c.wiki and subprocess.run(["git", "-C", self.c.wiki, "status", "--porcelain"], stdout=subprocess.PIPE).stdout.strip():
            raise Fail("the wiki clone has changes that are not committed")
        for c in self.plan():
            say("  " + " ".join(shlex.quote(x) for x in c))
            run(c, capture=False)
        # the private branch carries the pin it was released with
        if git("show", "HEAD:setup/engine.json") != json.dumps(m, indent=1):
            with open(os.path.join(ROOT, "setup/engine.json"), "w", newline="\n") as f:
                f.write(json.dumps(m, indent=1) + "\n")
            git("commit", "-q", "-m", f"Release {self.v}: pin the engine file", "--", "setup/engine.json")
        self.st["published"] = self.st["pub"]
        self.save()


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


GATE_CHECKS = ["installed", "version", "test", "page", "stats", "names"]
# the clean-image tests; {} are filled in by Release.gate. Every check prints CHECK NAME PASS|FAIL DETAIL.
GATE = r"""
set -u
G={g}; OUT={out}; V={version}; PREV={prev}; REAL={real}
K={models}; BOX={box}; ROOTFS={rootfs}
if [ -z "$REAL" ]; then
  git clone -q --bare $G/public.bundle $G/gh.git
  git -C $G/gh.git branch -f main {branch}
  git -C $G/gh.git symbolic-ref HEAD refs/heads/main
  cp $OUT/{file} $G/rel/
  # the previous release installs its own engine file: the published one, checked against its pin
  curl -sfL -o $G/rel/{prev_file} {prev_url} && echo "{prev_sha}  $G/rel/{prev_file}" | sha256sum -c - > /dev/null \
    && echo "CHECK previous-engine PASS {prev_file}" || echo "CHECK previous-engine FAIL {prev_file} not fetched or not the pinned one"
  systemctl --user stop {unit} 2>/dev/null
  systemd-run --user --unit={unit} --collect python3 -m http.server {http} --bind 127.0.0.1 --directory $G/rel > /dev/null
  sleep 2
fi
for I in {images}; do
 for case in fresh update; do
  H=$ROOTFS/$I/home/user; rm -rf $H; mkdir -p $H $ROOTFS/$I/data/models $ROOTFS/$I/gh.git
  EXTRA=()
  if [ -z "$REAL" ]; then
    printf '[url "file:///gh.git"]\n\tinsteadOf = {repo}\n[safe]\n\tdirectory = *\n' > $H/.gitconfig
    EXTRA=(--ro $G/gh.git /gh.git --env NEO_RELEASE_BASE http://127.0.0.1:{http})
  fi
  echo "================ $I $case"
  $BOX $I --ro $K /data/models "${{EXTRA[@]}}" -- bash -c '
I='$I'; case='$case'; V='$V'; PREV='$PREV'; P={port}
chk() {{ if [ "$2" = 1 ]; then echo "CHECK $I-$case-$1 PASS $3"; else echo "CHECK $I-$case-$1 FAIL $3"; fi; }}
mkdir ~/m; ln -s /data/models/* ~/m/
git clone -q {repo} Project-Neo && cd Project-Neo || {{ echo "CHECK $I-$case-installed FAIL clone"; exit 0; }}
if [ $case = update ]; then
  git reset -q --hard $PREV
  ./neo setup --yes --gpu {card} --port $P --models ~/m --skip-verify > ~/o1.txt 2>&1; r=$?
  chk previous-setup $([ $r = 0 ] && echo 1) "$PREV setup exit $r"
  yes y 2>/dev/null | ./neo update > ~/o2.txt 2>&1; r=$?
  chk installed $([ $r = 0 ] && grep -q "is installed" ~/o2.txt && echo 1) "update exit $r: $(grep -E "is installed|did not|Stop|undone" ~/o2.txt | tail -1)"
  ./neo config images on > /dev/null 2>&1; echo "images on: $?"
else
  ./neo setup --yes --gpu {card} --port $P --models ~/m --skip-verify --images on > ~/o1.txt 2>&1; r=$?
  chk installed $([ $r = 0 ] && echo 1) "setup exit $r: $(grep -E "engine:" ~/o1.txt | tail -1)"
  n=$(git status --short | wc -l); chk clean-clone $([ $n = 0 ] && echo 1) "$n changed files after setup"
fi
chk version $([ "$(cat VERSION)" = "$V" ] && echo 1) "VERSION $(cat VERSION)"
./neo start > ~/s.txt 2>&1; tail -2 ~/s.txt
./neo test > ~/t.txt 2>&1; cat ~/t.txt
chk test $(grep -q "All good." ~/t.txt && echo 1) "$(grep -cE "^ +ok" ~/t.txt) ok, $(grep -cE "FAIL" ~/t.txt) failed"
python3 - "$V" "$P" "$I-$case" <<"PY"
# no single quotes in here: this runs inside the single-quoted bash -c of the box
import json, sys, urllib.request
v, p, tag = sys.argv[1:]
u = "http://127.0.0.1:" + p
try:
    page = urllib.request.urlopen(u + "/").read()
    js = urllib.request.urlopen(u + "/web/neo.js").status
    ok = len(page) > 1000 and js == 200
    print("CHECK", tag + "-page", "PASS" if ok else "FAIL", len(page), "bytes")
    d = json.load(urllib.request.urlopen(u + "/neo/stats?requests=3"))
    srv = d["server"]
    ok = d["ready"] and srv["version"] == v
    print("CHECK", tag + "-stats", "PASS" if ok else "FAIL", "version", srv["version"], "images", srv.get("images"), "cards", [c["gpu"] for c in d["cards"]])
    names = [m["id"] for m in json.load(urllib.request.urlopen(u + "/v1/models"))["data"]]
    got = []
    for n in (names[0], "qwen4-35b-a3b"):  # the model by its own name, and by the one that apps of before 1.0 use
        b = json.dumps(dict(model=n, messages=[dict(role="user", content="17 + 25? Only the number.")], max_tokens=20, temperature=0, reasoning_effort="off")).encode()
        r = json.load(urllib.request.urlopen(urllib.request.Request(u + "/v1/chat/completions", b, dict([("Content-Type", "application/json")]))))
        got.append(r["model"] + ": " + r["choices"][0]["message"]["content"].strip())
    print("CHECK", tag + "-names", "PASS" if all("42" in x for x in got) else "FAIL", names, got)
except Exception as e:
    print("CHECK", tag + "-page", "FAIL", e)
    print("CHECK", tag + "-stats", "FAIL", e)
    print("CHECK", tag + "-names", "FAIL", e)
PY
./neo status | head -12
./neo stop | tail -1
# the packed engine starts and answers at every context size that is offered: the largest one leaves no room for an engine
# that has grown by a megabyte or two
if [ $case = fresh ]; then
  bad=""; seen=""
  for c in $(python3 -B -c "import sys; sys.path.insert(0, \"setup\"); from neolib import conf; print(*conf.CONTEXTS)"); do
    ./neo config context $c > ~/c.txt 2>&1 && ./neo start >> ~/c.txt 2>&1 && ./neo test >> ~/c.txt 2>&1; r=$?
    f=$(./neo logs 2>/dev/null | grep -oE "ready: all VRAM reserved, [0-9]+ MiB" | tail -1 | grep -oE "[0-9]+")
    if [ $r = 0 ] && grep -q "All good." ~/c.txt; then seen="$seen $c (${{f:-?}} MiB left)"; else bad="$bad $c"; tail -5 ~/c.txt; fi
    ./neo stop > /dev/null 2>&1
  done
  ./neo config context 64K > /dev/null 2>&1
  chk contexts $([ -z "$bad" ] && [ -n "$seen" ] && echo 1) "started:$seen${{bad:+; NOT:$bad}}"
fi'
 done
done
[ -z "$REAL" ] && systemctl --user stop {unit} 2>/dev/null
echo "gate done"
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("version")
    ap.add_argument("--dry-run", action="store_true", help="every step up to publishing; nothing public, no question")
    ap.add_argument("--title", help="the public commit's message: 'what is new' (Project Neo VERSION: is put in front)")
    ap.add_argument("--config", default=os.path.join(ROOT, ".neo", "release.conf"))
    ap.add_argument("--steps", help="only these steps, e.g. scan,gate")
    ap.add_argument("--previous", help="the release the update test starts from (default: the newest tag on GitHub's main)")
    ap.add_argument("--repack", action="store_true", help="build the engine file again even if this source has one")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    steps = a.steps.split(",") if a.steps else STEPS
    for s in steps:
        if s not in STEPS:
            sys.exit(f"unknown step {s}; the steps are {', '.join(STEPS)}")
    if a.dry_run:
        steps = [s for s in steps if s not in PUBLIC]
    try:
        r = Release(a, Config(a.config))
        for s in steps:
            if s == "publish":
                if not r.confirm():
                    return 1
                r.publish()
            elif s == "retest":
                r.gate(real=True)
            elif s == "gate":
                r.gate()
            else:
                getattr(r, s)()
        if a.dry_run and "gate" in steps:
            r.confirm()
        say("\ndone: " + ", ".join(steps))
        return 0
    except Fail as e:
        say(f"\nSTOPPED: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
