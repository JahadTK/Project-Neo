"""The engine library and the Python packages: which ones belong to this version, and getting them."""
import ctypes.util  # noqa: F401  (loaded here so that a later update cannot change it under us)
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile

from . import conf, net, system as S, ui
from .ui import Stop

LIB = "libneo.so"
OLD_LIB = "libsolo_api.so"  # its name before 0.8.0: a hand build of 0.8 or 0.9 still makes it (a link)
PIP = ("https://files.pythonhosted.org/packages/de/f0/c81e05b613866b76d2d1066490adf1a3dbc4ee9d9c839961c3fc8a6997af/pip-26.0.1-py3-none-any.whl", "bdb1b08f4274833d62c1aa29e20907365a2ceb950410df15fc9521bad440122b", 1787723)
MAMBA = ("https://conda.anaconda.org/conda-forge/linux-64/micromamba-2.10.0-0.tar.bz2",
         "9a97976244929bbae28fb1fae504e74a3e7e6d1932870e3a03321f01b7fbd07b", 7317886)


def manifest(root=conf.ROOT):
    try:
        with open(os.path.join(root, "setup/engine.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def source_id(root=conf.ROOT):
    """A hash of everything the engine library is built from. Code and library belong together when it matches."""
    h = hashlib.sha256()
    files = [os.path.join(root, "engine/CMakeLists.txt")]
    for d in ("engine/src", "engine/third_party"):
        files += [p for p in glob.glob(os.path.join(root, d, "**/*"), recursive=True) if os.path.isfile(p)]
    for p in sorted(files):
        # "/" always: os.path.relpath gives backslashes on Windows, so the same tree would hash differently there and a
        # valid engine would look like one from another version
        h.update(os.path.relpath(p, root).replace(os.sep, "/").encode() + b"\0")
        with open(p, "rb") as f:
            h.update(hashlib.sha256(f.read().replace(b"\r\n", b"\n")).digest())
    return h.hexdigest()


def folder(root=conf.ROOT):
    return os.path.join(conf.STATE, "engine", source_id(root)[:16])


def find(root=conf.ROOT):
    """The installed engine that belongs to the code in root, or None. A library for other code is never returned."""
    d = folder(root)
    try:
        with open(os.path.join(d, "about.json"), encoding="utf-8") as f:
            a = json.load(f)
        p = os.path.join(d, LIB)
        if os.path.getsize(p) == a["size"]:
            return dict(a, path=p)
    except (OSError, ValueError, KeyError):
        pass
    return None


def install(lib, kind, root=conf.ROOT, extra=()):
    d = folder(root)
    tmp = d + ".new"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    for p in (lib, *extra):
        shutil.copyfile(p, os.path.join(tmp, os.path.basename(p)))
    with open(os.path.join(tmp, "about.json"), "w", encoding="utf-8") as f:
        json.dump({"kind": kind, "version": conf.version(root), "size": os.path.getsize(lib)}, f)
    shutil.rmtree(d, ignore_errors=True)
    os.rename(tmp, d)
    return find(root)


def loads(lib, root=conf.ROOT):
    """'' if the library loads on this system and has the functions the server in root calls, else the reason."""
    calls = sorted(set(re.findall(r"\bL\.(solo_\w+)\.argtypes", S.read(os.path.join(root, "server/neo_server.py"))))) or ["solo_open"]
    rc, _, err = S.run([sys.executable, "-I", "-c", "import ctypes,sys; L = ctypes.CDLL(sys.argv[1]); [getattr(L, f) for f in sys.argv[2:]]",
                        lib, *calls], 60)
    return "" if rc == 0 else (err.strip().splitlines() or ["unknown error"])[-1]


def ready_made(root=conf.ROOT):
    """Downloads, checks and installs the release file that belongs to the code in root. Returns '' or why not."""
    m = manifest(root)
    if not m.get("sha256"):
        return "this version has no ready-made engine"
    if m["source"] != source_id(root):
        return "the engine's source code here differs from the released one"
    dl = os.path.join(conf.STATE, "download")
    path = os.path.join(dl, m["file"])
    base = os.environ.get("NEO_RELEASE_BASE") or m["base"]
    if not (os.path.exists(path) and net.hash_file(path) == m["sha256"]):
        ui.say(f"  from {base}/{m['file']}")
        net.fetch(f"{base}/{m['file']}", path, m["sha256"], m["size"], "the ready-made engine")
    ui.ok(f"SHA-256 is the one pinned in setup/engine.json ({m['sha256'][:16]}...)")
    out = os.path.join(dl, "unpacked")
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    with tarfile.open(path) as t:
        for x in t.getmembers():
            if x.isfile():  # flat: only file names count
                with t.extractfile(x) as a, open(os.path.join(out, os.path.basename(x.name)), "wb") as b:
                    shutil.copyfileobj(a, b)
    why = loads(os.path.join(out, LIB), root)
    if not why:
        install(os.path.join(out, LIB), f"ready-made, version {m['version']}", root, [os.path.join(out, "NOTICE.txt")])
    shutil.rmtree(dl, ignore_errors=True)
    return f"it does not load on this system ({why})" if why else ""


def earlier_build(root=conf.ROOT):
    """A library built by hand with engine/build.sh: (path, 'current' or 'old'), or None."""
    p = os.path.join(root, "engine/build", LIB)
    if not os.path.exists(p):
        p = os.path.join(root, "engine/build", OLD_LIB)
    if not os.path.exists(p):
        return None
    t = os.path.getmtime(p)
    src = [os.path.join(root, "engine/CMakeLists.txt")] + glob.glob(os.path.join(root, "engine/src/*"))
    return p, "current" if all(os.path.getmtime(x) < t for x in src) and not loads(p, root) else "old"


def toolchain():
    """Compiler, CMake and CUDA 12.6 in .neo/toolchain: no administrator rights, the system and the driver stay as they are."""
    env = os.path.join(conf.STATE, "toolchain")
    lock = os.path.join(conf.ROOT, "setup/toolchain-linux-64.lock")
    with open(lock, "rb") as f:
        want = hashlib.sha256(f.read()).hexdigest()
    if S.read(os.path.join(env, "ready")) == want:
        return env
    if S.drive(conf.STATE)["free"] < 4e9:
        raise Stop("Building needs about 4 GB of free space in the Project Neo folder.", "Make room and run the same command again.")
    dl = os.path.join(conf.STATE, "download")
    tar = os.path.join(dl, "micromamba.tar.bz2")
    net.fetch(MAMBA[0], tar, MAMBA[1], MAMBA[2], "the package tool (micromamba)")
    exe = os.path.join(dl, "micromamba")
    with tarfile.open(tar) as t, t.extractfile("bin/micromamba") as a, open(exe, "wb") as b:
        shutil.copyfileobj(a, b)
    os.chmod(exe, 0o755)
    shutil.rmtree(env, ignore_errors=True)
    ui.say("  downloading and unpacking the compiler, CMake and CUDA 12.6 (a few minutes)")
    log = os.path.join(conf.STATE, "toolchain.log")
    with open(log, "w") as f:
        rc = subprocess.call([exe, "create", "-y", "--no-rc", "-p", env, "-f", lock], stdin=subprocess.DEVNULL, stdout=f,
                             stderr=subprocess.STDOUT, env=dict(os.environ, MAMBA_ROOT_PREFIX=os.path.join(dl, "mamba")))
    if rc:
        raise Stop("The build tools could not be installed:\n" + tail(log), f"The full log: {log}. Run the same command again to retry.")
    with open(os.path.join(env, "ready"), "w") as f:
        f.write(want)
    shutil.rmtree(dl, ignore_errors=True)
    return env


def build(root=conf.ROOT):
    """Builds the same library as the release file, from the source in root."""
    env = toolchain()
    out = os.path.join(conf.STATE, "build-out")
    shutil.rmtree(out, ignore_errors=True)
    log = os.path.join(conf.STATE, "build.log")
    jobs = int(os.environ.get("NEO_JOBS") or 0) or max(1, min(os.cpu_count() or 1, int(S.ram()[1] / 2.5e9)))
    ui.say(f"  compiling with {jobs} job{'s' if jobs > 1 else ''}: about {max(2, 12 // jobs)} to {max(5, 30 // jobs)} minutes")
    with open(log, "w") as f:
        rc = subprocess.call(["bash", os.path.join(root, "engine/build_release.sh"), env, out, str(jobs)], stdin=subprocess.DEVNULL,
                             stdout=f, stderr=subprocess.STDOUT)
    if rc:
        raise Stop("The engine did not build:\n" + tail(log), f"The full log: {log}. Please open a GitHub issue with it.")
    why = loads(os.path.join(out, LIB))
    if why:
        raise Stop(f"The engine was built but does not load: {why}", "Please open a GitHub issue with the output of ./neo doctor.")
    e = install(os.path.join(out, LIB), "built on this computer", root)
    shutil.rmtree(out, ignore_errors=True)
    return e


def tail(path, n=15):
    return "\n".join("    " + x for x in S.read(path).splitlines()[-n:])


def venv(root=conf.ROOT):
    """The folder of the Python packages that belong to the code in root."""
    with open(os.path.join(root, "setup/requirements.txt"), "rb") as f:
        key = hashlib.sha256(f.read() + sys.version.encode()).hexdigest()[:12]
    return os.path.join(conf.STATE, "venv-" + key)


def python(root=conf.ROOT):
    return os.path.join(venv(root), "bin/python")


def venv_ok(root=conf.ROOT):
    return os.path.exists(os.path.join(venv(root), "ready"))


def packages(root=conf.ROOT):
    """A private Python environment; works without the distribution's venv and pip packages."""
    d = venv(root)
    if venv_ok(root):
        return
    shutil.rmtree(d, ignore_errors=True)
    rc, out, err = S.run([sys.executable, "-I", "-m", "venv", "--without-pip", d], 120)
    if rc:
        raise Stop("Python could not create its private folder: " + (err or out).strip()[-300:], S.install_hint("python3-venv", "python3"))
    dl = os.path.join(conf.STATE, "download")
    pip = os.path.join(dl, os.path.basename(PIP[0]))
    net.fetch(PIP[0], pip, PIP[1], PIP[2], "the Python package tool (pip)")
    with zipfile.ZipFile(pip) as z:
        z.extractall(os.path.join(dl, "pip"))
    r = subprocess.run([os.path.join(d, "bin/python"), "-I", "-c",
                        "import sys; sys.path.insert(0, sys.argv.pop(1)); from pip._internal.cli.main import main; sys.exit(main())",
                        os.path.join(dl, "pip"), "--isolated", "install", "-q",
                        "--disable-pip-version-check", "--no-cache-dir", "--no-deps", "--only-binary", ":all:", "--require-hashes", "-r",
                        os.path.join(root, "setup/requirements.txt")], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONPATH=""))
    if r.returncode == 0:
        r = subprocess.run([os.path.join(d, "bin/python"), "-I", "-c", "import jinja2, tokenizers"], stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT)
    if r.returncode:
        raise Stop("The Python packages could not be installed:\n" + r.stdout.decode("utf-8", "replace")[-1200:],
                   "Check the internet connection and run the same command again.")
    with open(os.path.join(d, "ready"), "w") as f:
        f.write("ok\n")
    shutil.rmtree(dl, ignore_errors=True)


def prune(keep):
    """Deletes engines and Python folders that neither the current nor the previous version uses."""
    for p in glob.glob(os.path.join(conf.STATE, "engine/*")) + glob.glob(os.path.join(conf.STATE, "venv-*")):
        if p not in keep:
            shutil.rmtree(p, ignore_errors=True)
