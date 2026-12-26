"""Tests for ./neo without a GPU and without the model: python3 setup/tests/test_setup.py"""
import contextlib
import hashlib
import http.server
import io
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

TMP = tempfile.mkdtemp(prefix="neo-test-")
os.environ.update(NEO_INSTALL=os.path.join(TMP, "install"), HOME=os.path.join(TMP, "home"), NEO_RETRY_WAIT="0", NO_COLOR="1")
os.makedirs(os.environ["HOME"])
os.makedirs(os.environ["NEO_INSTALL"])
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.dont_write_bytecode = True
from neolib import conf, doctor, engine, fit, forget, hardware, models, net, proc, system as S, ui  # noqa: E402
from neolib.ui import Stop  # noqa: E402

DATA = {models.SPLIT1: os.urandom(3_000_000), models.NGRAM: os.urandom(5_000_000)}


def settings(m="ista", cards="0", **kw):
    """The settings of a new installation as model m has them (conf.view)."""
    c = {k: v[0] for k, v in {**conf.KEYS, **conf.OF_MODELS}.items()}
    c.update({k: v for k, v in kw.items() if k in c})
    return dict(conf.view(c, m, cards), **kw)


class Files(http.server.BaseHTTPRequestHandler):
    """Serves DATA like Hugging Face does, with faults: fault(path, start) returns 'cut', 'bad', 'norange', a status, or None."""
    protocol_version = "HTTP/1.1"
    fault = staticmethod(lambda name, start: None)
    asked = []

    def log_message(self, *a):
        pass

    def do_GET(self):
        name = self.path.split(models.REV + "/")[-1]
        m = re.match(r"bytes=(\d+)-", self.headers.get("Range") or "")
        start = int(m.group(1)) if m else 0
        Files.asked.append((name, start))
        f = Files.fault(name, start)
        if isinstance(f, int):
            self.send_response(f)
            self.send_header("Content-Length", "0")
            return self.end_headers()
        data = DATA[name]
        if f == "bad":
            data = b"XX" + data[2:]
        if f == "norange":
            start, m = 0, None
        self.send_response(206 if m else 200)
        self.send_header("Content-Length", str(len(data) - start))
        self.end_headers()
        if f == "cut":
            self.wfile.write(data[start:start + 1_200_000])
            self.close_connection = True
            return self.connection.shutdown(socket.SHUT_RDWR)
        return self.wfile.write(data[start:])


def quiet(f, *a, **kw):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        try:
            r = f(*a, **kw)
        except Stop as e:
            r = e
    return r, out.getvalue()


class Base(unittest.TestCase):
    def setUp(self):
        shutil.rmtree(conf.STATE, ignore_errors=True)
        if os.path.exists(conf.CONF):
            os.remove(conf.CONF)
        self.dir = tempfile.mkdtemp(dir=TMP)


class Downloads(Base):
    @classmethod
    def setUpClass(cls):
        cls.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Files)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.p = [mock.patch.dict(os.environ, HF_ENDPOINT=f"http://127.0.0.1:{cls.srv.server_port}"),
                 mock.patch.object(models, "SIZE", {k: len(v) for k, v in DATA.items()}),
                 mock.patch.object(models, "SHA", {k: hashlib.sha256(v).hexdigest() for k, v in DATA.items()})]
        for p in cls.p:
            p.start()

    @classmethod
    def tearDownClass(cls):
        for p in cls.p:
            p.stop()
        cls.srv.shutdown()

    def setUp(self):
        super().setUp()
        Files.fault = staticmethod(lambda name, start: None)
        Files.asked = []

    def get(self, folder, ngram=None, find=False, c=None):
        """Setup's Models step with --yes and --models folder."""
        ui.ASSUME_YES = True
        return models.carry_out(models.choose(c or {"model": "", "ngram_file": ""}, folder, ngram, find))

    def check(self, folder):
        s1 = os.path.join(folder, models.SPLIT1)
        self.assertEqual(open(s1, "rb").read(), DATA[models.SPLIT1])
        self.assertEqual(open(os.path.join(folder, models.SPLIT2), "rb").read(), DATA[models.NGRAM])
        st = models.status({"model": s1, "ngram_file": ""})
        self.assertEqual((st["missing"], st["verified"]), ([], True))
        self.assertFalse([f for _, _, fs in os.walk(folder) for f in fs if f.endswith(".part")])

    def test_plain(self):
        r, _ = quiet(self.get, self.dir)
        self.assertEqual(r[models.SPLIT1], os.path.join(self.dir, models.SPLIT1))
        self.check(self.dir)
        n = len(Files.asked)
        quiet(self.get, self.dir)  # a rerun downloads nothing
        self.assertEqual(len(Files.asked), n)

    def test_cut(self):
        Files.fault = staticmethod(lambda name, start: "cut")
        r, _ = quiet(self.get, self.dir)
        self.assertNotIsInstance(r, Stop)
        self.check(self.dir)
        self.assertIn((models.NGRAM, 4_800_000), Files.asked)

    def test_interrupted_and_resumed(self):
        Files.fault = staticmethod(lambda name, start: 503 if start else "cut")
        r, _ = quiet(self.get, self.dir)
        self.assertIsInstance(r, Stop)
        self.assertIn("run the same command again", r.todo[0])
        Files.fault = staticmethod(lambda name, start: None)
        Files.asked = []
        r, out = quiet(self.get, self.dir)
        self.check(self.dir)
        self.assertEqual(Files.asked[0], (models.SPLIT1, 1_200_000))
        self.assertIn("continuing at", out)

    def test_no_resume_on_server(self):
        Files.fault = staticmethod(lambda name, start: "norange" if start else "cut")
        quiet(self.get, self.dir)
        self.check(self.dir)

    def test_damaged(self):
        Files.fault = staticmethod(lambda name, start: "bad")
        r, _ = quiet(self.get, self.dir)
        self.assertIn("damaged", str(r))
        self.assertEqual([f for _, _, fs in os.walk(self.dir) for f in fs], [])
        Files.fault = staticmethod(lambda name, start: None)
        quiet(self.get, self.dir)
        self.check(self.dir)

    def test_gone(self):
        Files.fault = staticmethod(lambda name, start: 404)
        r, _ = quiet(self.get, self.dir)
        self.assertIn("404", str(r))
        self.assertEqual(len(Files.asked), 1)

    def test_no_network(self):
        with mock.patch.dict(os.environ, HF_ENDPOINT="http://127.0.0.1:9"):
            r, _ = quiet(self.get, self.dir)
        self.assertIn("keeps failing", str(r))

    def test_low_disk(self):
        with mock.patch.object(S, "drive", lambda p: {"free": 10**8, "total": 10**9, "fs": "ext4", "kind": "SSD"}):
            r, _ = quiet(self.get, self.dir)
        self.assertIn("Not enough room", str(r))
        self.assertEqual(Files.asked, [])

    def test_damaged_copy_is_found_out(self):
        os.makedirs(os.path.join(self.dir, "ngram"))
        for n, b in DATA.items():
            with open(os.path.join(self.dir, n), "wb") as f:
                f.write(b[:-1] + b"?" if n == models.NGRAM else b)
        r, _ = quiet(self.get, self.dir)
        self.assertIn("damaged or another version", str(r))

    def put(self, d, *names, link=False):
        for n in names:
            p = os.path.join(d, n)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            if link:
                with open(p + ".blob", "wb") as f:
                    f.write(DATA[n])
                os.symlink(p + ".blob", p)
            else:
                with open(p, "wb") as f:
                    f.write(DATA[n])
        return d

    def listing(self, d):
        return sorted(os.path.relpath(os.path.join(a, x), d) for a, _, fs in os.walk(d) for x in fs)

    def test_reuse(self):
        """Copies in a manual layout, as links (the Hugging Face cache), read-only, with a dead split-2 link, deeper down: nothing is
        downloaded, the user's folder stays as it is, and the engine gets a working pair."""
        for layout in ("manual", "cache", "readonly", "deadlink", "deeper", "spaces und ümlaut"):
            d = tempfile.mkdtemp(dir=TMP, prefix=layout)
            self.put(os.path.join(d, "a/b") if layout == "deeper" else d, *DATA, link=layout == "cache")
            if layout == "deadlink":
                os.symlink("/nowhere/else", os.path.join(d, models.SPLIT2))
            if layout == "readonly":
                os.chmod(d, 0o555)
            before = self.listing(d)
            with mock.patch.dict(os.environ, NEO_MODEL=os.path.join(d, models.SPLIT1)):
                found = models.look({"model": "", "ngram_file": ""})
            self.assertIn(2, [len(e["files"]) for e in found], layout)
            r, _ = quiet(self.get, d)
            self.assertEqual((Files.asked, self.listing(d)), ([], before), layout)
            e = models.engine_path({"model": r[models.SPLIT1], "ngram_file": r[models.NGRAM]})
            self.assertEqual(open(e, "rb").read(), DATA[models.SPLIT1])
            self.assertEqual(open(e.replace("00001-of", "00002-of"), "rb").read(), DATA[models.NGRAM])
            os.chmod(d, 0o755)

    def test_only_one_there(self):
        self.put(self.dir, models.SPLIT1)
        r, out = quiet(self.get, self.dir)
        self.assertEqual([n for n, _ in Files.asked], [models.NGRAM])
        self.assertIn("5.0 MB", out)
        self.assertEqual(r[models.NGRAM], os.path.join(self.dir, models.NGRAM))

    def test_two_folders(self):
        a, b = self.put(os.path.join(self.dir, "a"), models.SPLIT1), self.put(os.path.join(self.dir, "b"), models.NGRAM)
        for ngram in (b, os.path.join(b, models.NGRAM)):
            r, _ = quiet(self.get, a, ngram)
            self.assertEqual((r[models.NGRAM], Files.asked), (os.path.join(b, models.NGRAM), []))
        e = models.engine_path({"model": r[models.SPLIT1], "ngram_file": r[models.NGRAM]})
        self.assertTrue(e.startswith(conf.STATE))
        self.assertEqual(self.listing(a), [models.SPLIT1])
        c = os.path.join(self.dir, "c d")  # download the table to a third place
        r, _ = quiet(self.get, a, c)
        self.assertEqual((r[models.NGRAM], [n for n, _ in Files.asked]), (os.path.join(c, models.BARE), [models.NGRAM]))
        bad = os.path.join(self.dir, "bad.gguf")
        open(bad, "w").close()
        self.assertIn("not the n-gram table", str(quiet(self.get, a, bad)[0]))

    def test_no_download(self):
        with mock.patch.object(models, "NO_DOWNLOAD", True):
            r, _ = quiet(self.get, self.dir)
        self.assertIn("Missing in", str(r))
        self.assertEqual(Files.asked, [])

    def answers(self, *a, places=None, find=None, variant=""):
        """The interactive step with typed answers. The variant question comes first; "" takes the suggestion."""
        a = [variant, *a]
        ui.ASSUME_YES = False
        with mock.patch.object(ui, "interactive", lambda: True), mock.patch("builtins.input", lambda q: print(q) or a.pop(0)), \
                mock.patch.object(models, "look", lambda c: places or []), mock.patch.object(models, "search", lambda: find or []):
            r, out = quiet(models.choose, {"model": "", "ngram_file": ""})
        self.assertEqual(a, [])
        return r, out

    def test_questions(self):
        a, b = self.put(os.path.join(self.dir, "a"), *DATA), self.put(os.path.join(self.dir, "b"), models.SPLIT1)
        P = models.scan(a) + models.scan(b)
        r, out = self.answers("", places=P)
        self.assertIn("both files", out)
        self.assertIn("only the ISTA model, 3.0 MB", out)
        self.assertEqual(r["have"][models.SPLIT1], os.path.join(a, models.SPLIT1))
        r, out = self.answers("9", "2", "y", places=P)  # a wrong number; then the model from b and the table from a
        self.assertIn("choose a number from 1 to 4", out)
        self.assertEqual((r["have"][models.SPLIT1], r["have"][models.NGRAM]), (os.path.join(b, models.SPLIT1), os.path.join(a, models.NGRAM)))
        r, out = self.answers("2", "n", "n", "1", places=P)  # no copy, no download, then the first folder
        self.assertEqual(r["have"][models.SPLIT1], os.path.join(a, models.SPLIT1))
        r, out = self.answers("3", "1", find=P, places=models.scan(b))  # 2 is another folder, 3 the search of all drives
        self.assertIn("another folder", out)
        new = os.path.join(self.dir, "new folder")
        r, out = self.answers(new, "n", f"'{new}'", "y", "y")  # nothing found; a folder that does not exist; quotes
        self.assertEqual(r["get"], {n: os.path.join(new, n) for n in DATA})
        self.assertFalse(os.path.exists(new))
        r, out = self.answers("search", "", find=P)
        self.assertEqual(len(r["have"]), 2)
        self.assertEqual(Files.asked, [])

    def test_no_room(self):
        with mock.patch.object(S, "drive", lambda p: {"free": 10**8, "total": 10**9, "fs": "ext4", "kind": "SSD"}):
            self.put(os.path.join(self.dir, "a"), *DATA)
            r, out = self.answers(os.path.join(self.dir, "x"), "y", os.path.join(self.dir, "a"), places=None)
        self.assertIn("Not enough room", out)
        self.assertEqual(len(r["have"]), 2)

    def test_search(self):
        self.put(os.path.join(self.dir, "x/y/z/deep"), *DATA)
        with mock.patch.object(models, "drives", lambda: [self.dir]):
            r, _ = quiet(models.search)
        self.assertEqual([len(e["files"]) for e in r], [2])
        self.assertIn("/", models.drives())

    def test_stale_part_too_long(self):
        open(os.path.join(self.dir, models.SPLIT1 + ".part"), "wb").write(b"x" * 4_000_000)
        quiet(self.get, self.dir)
        self.check(self.dir)


class Variants(Base):
    """The catalogue of known model files: the default is unchanged, and Swift is a second entry."""

    def test_default_is_ista(self):
        """A setup that does not choose keeps the file it always used, and its SHA-256."""
        v = models.variant_of({})
        self.assertEqual((v.key, v.model), ("ista", models.SPLIT1))
        self.assertEqual(v.sha[v.model], "6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033")
        self.assertEqual(v.size[v.model], 15537914144)
        self.assertEqual(models.variant_of({"variant": "nonsense"}).key, "ista")  # a stale setting never breaks a start

    def test_swift(self):
        v = models.VARIANTS["swift"]
        self.assertEqual(v.model, "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
        self.assertEqual(v.size[v.model], 15537914080)
        self.assertEqual(v.sha[v.model], "f16bc2bd2fec98d1b9157920e7d02cd7aa7aa5f6d7fa950d97e5a02ca3ec1a8c")
        self.assertEqual(v.repo, "ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF")

    def test_shared_table(self):
        """Both variants need the same n-gram table, byte for byte, from the release that carries it plainly."""
        a, b = models.VARIANTS["ista"], models.VARIANTS["swift"]
        self.assertEqual(a.sha[models.NGRAM], b.sha[models.NGRAM])
        self.assertEqual(a.size[models.NGRAM], b.size[models.NGRAM])
        self.assertIn("ISTA-DASLab", b.url(models.NGRAM))  # not downloaded twice under two names
        self.assertIn("ukisai", b.url(b.model))

    def test_names_follow_the_variant(self):
        """The engine wants the table beside split 1 under the variant's own split-2 name."""
        for v in models.VARIANTS.values():
            self.assertEqual(models.split2_for(v.model), v.split2)
            self.assertEqual(models.both({"variant": v.key}), v.files())
            self.assertIn(v.model, models.FOUND_AS)
            self.assertIn(v.split2, models.FOUND_AS)

    def test_engine_path_links_the_right_names(self):
        """A Swift model with the table elsewhere is linked as Swift-...-00002-of-00002.gguf, not ISTA's name."""
        v = models.VARIANTS["swift"]
        d, t = os.path.join(self.dir, "m"), os.path.join(self.dir, "t")
        os.makedirs(d)
        os.makedirs(t)
        m, n = os.path.join(d, v.model), os.path.join(t, models.BARE)
        open(m, "wb").write(b"w" * 10)
        open(n, "wb").write(b"t" * 10)
        links = {}

        def link(target, path):  # Windows needs a privilege for real links; the names are what this checks
            links[os.path.basename(path)] = target
        with mock.patch.object(models, "SIZE", {v.model: 10, models.NGRAM: 10}), mock.patch.object(os, "symlink", link):
            e = models.engine_path({"variant": "swift", "model": m, "ngram_file": n})
            self.assertEqual(os.path.basename(e), v.model)
            self.assertEqual(links, {v.model: m, v.split2: n})
            self.assertEqual(models.status({"variant": "swift", "model": m, "ngram_file": n})["missing"], [])

    def test_swift_downloads_from_its_own_repo(self):
        """Choosing Swift fetches its weights, and the table from the release that has it under the plain name."""
        v = models.VARIANTS["swift"]
        links = {}

        calls = []

        def fetch(url, path, sha, size, name):
            calls.append(url)
            open(path, "wb").write(b"x" * 10)
        with mock.patch.object(models, "SIZE", {v.model: 10, models.NGRAM: 10}), \
                mock.patch.object(models, "SHA", {v.model: "a" * 64, models.NGRAM: "b" * 64}), \
                mock.patch.object(models.net, "fetch", fetch), \
                mock.patch.object(os, "symlink", lambda target, path: links.update({os.path.basename(path): target})):
            plan = {"have": {}, "get": {v.model: os.path.join(self.dir, v.model), models.NGRAM: os.path.join(self.dir, models.BARE)}}
            models.carry_out(plan, check=False, v=v)
        self.assertTrue(any("ukisai/Swift" in u and v.model in u for u in calls))
        self.assertTrue(any("ISTA-DASLab" in u and models.BARE in u for u in calls))
        self.assertEqual(links, {v.split2: os.path.realpath(os.path.join(self.dir, models.BARE))})  # the folder is complete for other programs

    def test_split2_of_any_variant_is_the_table(self):
        """A folder as Hugging Face has it (split 2 a real file) is found, whichever variant's names it uses."""
        for v in models.VARIANTS.values():
            d = tempfile.mkdtemp(dir=TMP)
            open(os.path.join(d, v.model), "wb").write(b"w" * 10)
            open(os.path.join(d, v.split2), "wb").write(b"t" * 12)
            with mock.patch.object(models, "SIZE", {**models.SIZE, v.model: 10, v.table: 12}):
                e = models.from_folder(d)
            self.assertEqual(e["files"], {v.model: os.path.join(d, v.model), v.table: os.path.join(d, v.split2)})

    def switch_setup(self, swift_there):
        """An ISTA installation as setup leaves it (table in ngram/, split 2 a link to it); maybe Swift beside it."""
        a, s = models.VARIANTS["ista"], models.VARIANTS["swift"]
        d = os.path.join(self.dir, "models")
        os.makedirs(os.path.join(d, "ngram"))
        open(os.path.join(d, a.model), "wb").write(b"a" * 10)
        open(os.path.join(d, models.NGRAM), "wb").write(b"t" * 12)
        os.symlink(models.NGRAM, os.path.join(d, a.split2))
        if swift_there:
            open(os.path.join(d, s.model), "wb").write(b"s" * 11)
        c = settings()
        c.update(model=os.path.join(d, a.model))
        return d, c, mock.patch.object(models, "SIZE", {a.model: 10, s.model: 11, models.NGRAM: 12})

    def test_switch_to_a_file_that_is_there(self):
        """./neo config variant swift with the file beside the current one: nothing is downloaded, the table is shared."""
        d, c, size = self.switch_setup(True)
        s = models.VARIANTS["swift"]
        with size, mock.patch.object(models.net, "fetch", lambda *a: self.fail("downloaded")):
            n, _ = quiet(models.switch, c, "swift", check=False)
            self.assertEqual((n["variant"], n["model"]), ("swift", os.path.join(d, s.model)))
            self.assertEqual(models.status(n)["missing"], [])
            self.assertEqual(os.path.realpath(models.files(n)[models.NGRAM]), os.path.realpath(os.path.join(d, models.NGRAM)))
            back, _ = quiet(models.switch, n, "ista", check=False)
            self.assertEqual((back["variant"], back["model"]), ("ista", c["model"]))

    def test_switch_downloads_only_the_weights(self):
        """Without the Swift file, only it is downloaded, into the model's folder; the 41 GB table is not fetched again."""
        d, c, size = self.switch_setup(False)
        s = models.VARIANTS["swift"]
        got = []

        def fetch(url, path, sha, n, name):
            got.append(url)
            open(path, "wb").write(b"s" * n)
        with size, mock.patch.object(models.net, "fetch", fetch), mock.patch.object(models, "look", lambda c: []), \
                mock.patch.object(ui, "yes", lambda *a, **k: True), mock.patch.object(S, "drive", lambda p: {"free": 10**13}):
            n, _ = quiet(models.switch, c, "swift", check=False)
            self.assertEqual(len(got), 1)
            self.assertIn("ukisai/Swift", got[0])
            self.assertEqual(n["model"], os.path.join(d, s.model))
            self.assertEqual(os.readlink(os.path.join(d, s.split2)), models.NGRAM)  # beside it, as the engine wants it
            self.assertEqual(models.status(n)["missing"], [])

    def test_switch_without_a_terminal_changes_nothing(self):
        """No download without a yes: the setting stays, and the message says how."""
        d, c, size = self.switch_setup(False)
        with size, mock.patch.object(models.net, "fetch", lambda *a: self.fail("downloaded")), mock.patch.object(models, "look", lambda c: []), \
                mock.patch.object(S, "drive", lambda p: {"free": 10**13}):
            r, out = quiet(models.switch, c, "swift", check=False)
        self.assertIsInstance(r, Stop)
        self.assertIn("./neo setup --variant swift", " ".join(r.todo))

    def test_old_settings_mean_ista(self):
        """A neo.conf from 0.3.0 to 0.5.0 has no variant line: it is the ISTA model, as before."""
        os.makedirs(os.path.dirname(conf.CONF), exist_ok=True)
        open(conf.CONF, "w").write("model = /m/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf\ncontext = 65536\n")
        c = conf.load(quiet=True)
        self.assertEqual((c["loaded"], conf.view(c)["variant"], conf.view(c)["model"]), ("ista:0", "ista", "/m/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"))
        self.assertEqual(models.variant_of(conf.view(c)).model, models.SPLIT1)


CARD = "0, Tesla P100-PCIE-16GB, 16384, 16270, 0, 580.196.07, 16, 16, 3, 00000000:17:00.0, 0x15F810DE, GPU-aaaa"


def machine(smi, pci=("15f8",), apps="", kdrv="nvidia", module="580.196.07", nvrm="NVIDIA UNIX x86_64 Kernel Module  580.196.07", rc=0):
    """Pretends to be a computer: nvidia-smi's answer, the PCI cards, the kernel driver."""
    def run(cmd, *a, **kw):
        if "nvidia-smi" in cmd[0]:
            if smi is None:
                return 127, "", "not found"
            return (rc, apps, "") if any("compute-apps" in x for x in cmd) else (rc, smi, "")
        return real_run(cmd, *a, **kw)

    def read(path, default=""):
        return {"/sys/module/nvidia/version": module, "/proc/driver/nvidia/version": nvrm}.get(path) if path in (
            "/sys/module/nvidia/version", "/proc/driver/nvidia/version") else real_read(path, default)
    return (mock.patch.object(S, "run", run), mock.patch.object(S, "read", read), mock.patch.object(
        S, "pci_cards", lambda: [{"id": x, "p100": x in S.P100, "driver": kdrv, "bus": "0"} for x in pci]))


real_run, real_read = S.run, S.read


class Machines(Base):
    def report(self, *a, **kw):
        with contextlib.ExitStack() as st:
            for p in machine(*a, **kw):
                st.enter_context(p)
            rc, out = quiet(doctor.doctor)
        for secret in (os.environ["HOME"], TMP, socket.gethostname() + " ", "GPU-aaaa", "00000000:17"):
            self.assertNotIn(secret, out)
        return rc, out

    def test_good(self):
        rc, out = self.report(CARD)
        self.assertNotIn("FAIL  N", out)
        self.assertIn("16270 MiB free", out)

    def test_two_cards_one_busy(self):
        rc, out = self.report(CARD + "\n" + CARD.replace("0, Tesla", "1, Tesla", 1).replace("16270, 0", "300, 15970").replace("aaaa", "bbbb")
                              + "\n2, NVIDIA GeForce RTX 3060, 12288, 12000, 1, 580.196.07, 16, 16, 4, 0:1, 0x250310DE, GPU-cccc",
                              apps="GPU-bbbb, 999999, /home/someone/secret-project/python3, 15970")
        self.assertIn("card 1: another program (python3) holds 15970 MiB", out)
        self.assertIn("card 1 is in use", out)
        self.assertNotIn("someone", out)
        self.assertIn("card 2: NVIDIA GeForce RTX 3060: not a P100", out)

    def test_bad_machines(self):
        for want, kw in {
            "No NVIDIA card found": dict(smi=None, pci=(), module="", nvrm=""),
            "The NVIDIA cards here are other models": dict(smi="0, NVIDIA GeForce RTX 3060, 12288, 12000, 1, 595.1, 16, 16, 4, 0:1, 0x250310DE, GPU-c", pci=("2503",)),
            "driver is not installed": dict(smi=None, kdrv="", module="", nvrm=""),
            "nvidia-smi is missing": dict(smi=None),
            "nouveau": dict(smi=None, kdrv="nouveau", module="", nvrm=""),
            "open NVIDIA kernel module": dict(smi="No devices were found", rc=6, nvrm="NVIDIA UNIX Open Kernel Module for x86_64  580.196.07"),
            "driver 595.71.05 no longer supports it": dict(smi="No devices were found", rc=6, module="595.71.05", nvrm="x 595.71.05"),
            "Restart the computer": dict(smi="Failed to initialize NVML: Driver/library version mismatch", rc=18),
            "Above 4G Decoding": dict(smi="No devices were found", rc=6),
            "driver 470.256.02 is too old": dict(smi=CARD.replace("580.196.07", "470.256.02")),
        }.items():
            rc, out = self.report(**kw)
            self.assertIn(want, out)
            self.assertEqual(rc, 1, want)
            self.assertIn("FAIL", out)

    def test_12_gb_card(self):
        """It runs since 1.0.0, if the computer has the memory for the experts that are not on it."""
        small = dict(smi=CARD.replace("16GB, 16384, 16270", "12GB, 12288, 12200").replace("15F8", "15F7"), pci=("15f7",))
        for gb, fails in ((64, False), (8, True)):
            with mock.patch.object(S, "ram", lambda: (gb << 30, gb << 30)):
                rc, out = self.report(**small)
            self.assertIn("the 12 GB model", out)
            self.assertEqual("of system memory that stays reserved" in out, fails, out)
            if fails:
                self.assertEqual(rc, 1)

    def test_hints_never_open_module(self):
        for fam, i in (("ubuntu", "ubuntu"), ("debian", "debian"), ("fedora", "fedora"), ("arch", "arch"), ("other", "x")):
            with mock.patch.object(S, "distro", lambda: {"family": fam, "id": i, "name": "", "version": ""}):
                self.assertTrue(S.driver_hint())
                self.assertNotRegex(" ".join(S.driver_hint()), r"install [^(]*-open")

    def need(self, c, *a, **kw):
        with contextlib.ExitStack() as st:
            for p in machine(*a, **kw):
                st.enter_context(p)
            st.enter_context(mock.patch.object(time, "sleep", lambda s: None))
            return quiet(proc.card, [dict(settings(), **c)])[0]

    def test_card_checks(self):
        self.assertEqual(self.need({}, CARD)[0]["index"], 0)
        self.assertIn("not there", str(self.need({"gpus": "3"}, CARD)))
        r = self.need({}, CARD.replace("16270, 0", "300, 15970"), apps="GPU-aaaa, 999999, /x/python3, 15970")
        self.assertIn("python3 (process 999999) holds 15970 MiB", str(r))
        self.assertIn("No P100 was found", self.need({}, "0, GeForce, 8000, 7000, 1, 580.1, 16, 16, 4, 0:1, 0x250310DE, GPU-c").todo[0])

    def test_several_cards_are_checked_one_by_one(self):
        two = CARD + "\n" + CARD.replace("0, Tesla", "1, Tesla", 1).replace("aaaa", "bbbb")
        self.assertEqual([x["index"] for x in self.need({"gpus": "0,1"}, two)], [0, 1])
        # one of them busy: the message names that card, not the first one
        busy = CARD + "\n" + CARD.replace("0, Tesla", "1, Tesla", 1).replace("16270, 0", "300, 15970").replace("aaaa", "bbbb")
        r = self.need({"gpus": "0,1"}, busy, apps="GPU-bbbb, 999999, /x/python3, 15970")
        self.assertIn("Card 1 has 300 MiB free", str(r))


class Settings(Base):
    def test_round_trip(self):
        c = settings()
        c.update({"q4.model": "/a b/é.gguf"}, api_key="s3cret-key-#1", extra_args='--alias "my model"')
        c = conf.with_loaded({k: c[k] for k in {**conf.KEYS, **conf.OF_MODELS}}, [("q4", "0+1"), ("ista", "2,3")])
        conf.save(c)
        self.assertEqual(conf.load(), c)
        self.assertEqual(os.stat(conf.CONF).st_mode & 0o777, 0o600)

    def test_a_value_is_one_line(self):
        for x in ("\n", "\r", "\x0b", "\x00", "\x85", "\u2028"):
            for k in ("extra_args", "conversations_folder", "q4.model"):
                with self.assertRaises(ValueError, msg=repr(x)):
                    conf.check(k, f"a{x}api_key = 12345678")

    def test_from_the_web_page(self):
        """How server/monitor.py calls ./neo config: a value may begin with a dash, and the key comes by the standard input."""
        conf.save(settings())
        neo = os.path.join(conf.ROOT, "setup", "neo_cli.py")

        def config(*a, **kw):
            return subprocess.run([sys.executable, "-B", neo, "config", "--", *a], capture_output=True, text=True, timeout=60, **kw)
        r = config("extra_args", "--no-mtp", input="")
        self.assertEqual((r.returncode, conf.load()["extra_args"]), (0, "--no-mtp"), r.stdout + r.stderr)
        r = config("api_key", "-", input="a-new-key-123\n")
        self.assertEqual((r.returncode, conf.load()["api_key"]), (0, "a-new-key-123"), r.stdout + r.stderr)
        self.assertNotIn("a-new-key-123", r.stdout + r.stderr)
        self.assertEqual((config("api_key", "", input="").returncode, conf.load()["api_key"]), (0, ""))
        self.assertEqual(config("api_key", "-", input="short\n").returncode, 1)

    def test_old_and_unknown_names(self):
        open(conf.CONF, "w").write("gpu = 2\nctx=98304\nsomething = 1\nnonsense\n# c\n")
        c, out = quiet(conf.load)
        self.assertEqual((c["loaded"], c["context"], c["port"]), ("ista:2", "98304", "8094"))
        self.assertIn("'ctx' is now called 'context'", out)
        self.assertIn("unknown setting 'something'", out)
        self.assertIn("line 4", out)

    def test_contexts(self):
        """The web page offers the sizes of conf.CONTEXTS, which the release's clean-image test starts one by one."""
        with open(os.path.join(conf.ROOT, "server", "web", "models.js"), encoding="utf-8") as f:
            line = next(x for x in f.read().splitlines() if x.startswith("const CONTEXTS = "))
        page = {name: int(v) for v, name in json.loads(line[len("const CONTEXTS = "):].rstrip(";"))}
        self.assertEqual(page, conf.CONTEXTS)
        for name, v in conf.CONTEXTS.items():
            self.assertEqual(conf.check("context", name), str(v))

    def test_values(self):
        for k, v, want in (("context", "96k", "98304"), ("context", "1M", "1048576"), ("context", "1048576", "1048576"), ("host", "network", "0.0.0.0"), ("gpus", "0, 1", "0,1")):
            self.assertEqual(conf.check(k, v), want)
        for k, v in (("context", "2M"), ("context", "1048577"), ("port", "80"), ("port", "x"), ("gpus", "a"), ("reasoning", "lots"), ("api_key", "short"), ("host", "a b")):
            with self.assertRaises(ValueError):
                conf.check(k, v)
        # the engine options of 0.6.0 (the web page's "More engine options")
        for k, v, want in (("draft_mtp", "no", "off"), ("loop_guard", "end-reasoning", "end_reasoning"), ("batch", "1024", "1024"),
                           ("image_threads", "AUTO", "auto"), ("image_max_tokens", "768", "768"), ("stop_grace", "2.5", "2.5"),
                           ("alias", "my-model:v1", "my-model:v1"), ("image_fetch", "1", "on"), ("slots", "2", "2"), ("balance", "Writing", "writing"), ("prompt_order", "Shortest", "shortest"),
                           ("responses_mb", "0", "0")):
            self.assertEqual(conf.check(k, v), want)
        for k, v in (("draft_lookup", "maybe"), ("loop_guard", "loud"), ("batch", "4096"), ("image_max_tokens", "2000"),
                     ("image_max_tokens", "32"), ("image_max_mb", "500"), ("image_threads", "0"), ("alias", "a b"), ("stop_grace", "-1"), ("slots", "5"), ("slots", "0"), ("balance", "fair"), ("prompt_order", "random"), ("responses_mb", "-5")):
            with self.assertRaises(ValueError):
                conf.check(k, v)

    def test_fit(self):
        """Fewer bits never fit less, more slots never fit more, and less free memory never fits more."""
        from neolib import fit
        for free in (None, 15900, 15000, 12000):
            for avail in (200 << 30, 40 << 30, 10 << 30, 1 << 30):
                for n in (1, 2, 3, 4):
                    got = [min(fit.on_card(b, n, free), fit.in_memory(b, n, avail)) for b in ("32", "16", "8")]
                    self.assertEqual(got, sorted(got))
                    self.assertTrue(all(0 <= x <= 1048576 and (x == 1048576 or x % 1024 == 0) for x in got))
                    if n > 1:
                        self.assertLessEqual(fit.on_card("8", n, free), fit.on_card("8", n - 1, free))
        self.assertEqual(fit.on_card("8", 2), 1048576)
        self.assertEqual(fit.on_card("32", 2, 16269), 478208)
        self.assertLess(fit.on_card("32", 2, 15000), 200000)
        # what the engine itself planned with 780 and 1,280 MiB less: never promised more, and not much less
        for bits, n, short, engine in (("32", 2, 780, 199680), ("32", 4, 780, 48128), ("16", 2, 780, 396288), ("16", 3, 780, 195584), ("16", 1, 1280, 293888),
                                       ("8", 1, 1280, 547840), ("8", 2, 780, 736256), ("8", 3, 780, 367616), ("8", 4, 780, 183296)):
            got = fit.on_card(bits, n, 16249 - short)
            self.assertLessEqual(got, engine, (bits, n))
            self.assertGreater(got, engine - 80000, (bits, n))
        self.assertEqual(fit.in_memory("32", 1, 64 << 30), 1048576)
        self.assertLess(fit.in_memory("8", 2, 16 << 30), 1048576 * 0.7)
        self.assertEqual(models.table_bytes({}), 42e9)
        self.assertLess(models.table_bytes({"ngram_table": "small"}), 23e9)

    def test_report_holds_nothing_private(self):
        """Every kind of private text a log can hold is planted, and none may be in the report; what helps with a bug must be."""
        from neolib import report
        import getpass
        c = dict(settings(), api_key="sk-Geheim-4711xyz", extra_args="--kv-window 7 --foo /srv/zulu",
                 conversations_folder="/mnt/walrus/chats", host="0.0.0.0")
        c.update({"ista.alias": "annas-model", "q4.alias": "benno-gross", "q4.model": "/mnt/walrus/q.gguf"})
        clean = report.Clean(c)
        planted = ["Zebulon", "quokka", "walrus", "Geheim", "4711xyz", "annas", "10.1.2.3", "zulu", "benno", "mail.example", "fe80", "marzipan", getpass.getuser()]
        log = os.path.join(conf.STATE, "x.log")
        os.makedirs(conf.STATE, exist_ok=True)
        with open(log, "w", encoding="utf-8") as f:
            f.write("""neo: loaded in 42.1 s: weights 14.51 GB in VRAM, K/V 0.04 GB (int8, 478208 ctx), batch 512, free 175 MiB
neo: draft set /mnt/walrus/neo/engine/data/draft_set_qwen4.txt, 65536 tokens (110.1 MB)
Project Neo server on 10.1.2.3:8094 (ctx 65536, batch 2048, index 32 bits, effort xhigh)
12:00:01 "POST /v1/chat/completions HTTP/1.1" 200 -
12:00:02 "POST /v1/chat/completions HTTP/1.1" 200 -
12:00:03 "GET /quokka/secret?q=marzipan HTTP/1.1" 404 -
12:00:04 400: messages[0]: "my quokka Zebulon" is not a role
12:00:05 400: the model 'annas-model' has no Zebulon for Quokka at anna@mail.example
12:00:06 404: There is nothing at /home/USER/marzipan.
Traceback (most recent call last):
  File "/home/USER/neo/server/neo_server.py", line 1219, in quokka
    say("marzipan")
  File "/usr/lib/python3/json/zulu.py", line 12, in walrus
ValueError: cannot read 'the Zebulon file' from fe80::1:2:3:4 key sk-Geheim-4711xyz, dear Zebulon
neo: card 0 could not be added: out of memory in USER's quokka
[benno-gross] neo: card 1 could not be added: out of memory
terminate called after throwing an instance of 'std::runtime_error'
""".replace("USER", getpass.getuser()))
        lines, asked = report.log(log, clean)
        text = "\n".join(lines) + "\n".join(f"{a} {b}" for a, b in asked) + "\n".join(report.setting(k, c[k]) for k in {**conf.KEYS, **conf.OF_MODELS})
        for x in planted:
            self.assertNotIn(x.lower(), text.lower())
        self.assertEqual(asked[("POST /v1/chat/completions", "200")], 2)
        for x in ("loaded in 42.1 s: weights 14.51 GB", "batch 512", "in neo_server.py, line 1219", "ValueError", "card 0 could not be added: out of memory", "400: messages[0]", "terminate called",
                  "--kv-window --foo (values left out)", "open to the network"):
            self.assertIn(x, text)
        self.assertEqual(report.log(log + ".none", clean)[0], None)
        with open(log, "w", encoding="utf-8") as f:  # a token's number is a word; lines of a kind are counted
            f.writelines(f"neo: the prompt shares {i} tokens with the last sequence ({i + 3} tokens; then token 99{i}7 there, 88{i}8 here): 0 of 9 tokens kept\n" for i in range(9))
        lines = report.log(log, clean)[0]
        self.assertEqual(len(lines), 3)
        self.assertIn("(6 more like it before this one)", lines[2])
        self.assertNotIn("9987", "".join(lines).replace("token", ""))
        self.assertNotIn("there", "".join(lines))
        whole = report.build(c)
        for x in planted[1:]:
            self.assertNotIn(x.lower(), whole.lower())

    def test_bench_groups(self):
        from neolib import bench
        self.assertEqual([bench.groups(1, 1), bench.groups(1, 4), bench.groups(3, 1), bench.groups(4, 2)], [[], [2, 3, 4], [3], [4, 8]])
        self.assertTrue(os.path.getsize(bench.TEXT) > max(bench.READS) * 3.6)

    def test_idle_unload(self):
        for v, want in (("0", "0"), ("off", "0"), ("15", "15"), ("30 min", "30"), ("1.5", "1.5"), ("20 minutes", "20")):
            self.assertEqual(conf.check("idle_unload", v), want)
        for v in ("0.5", "-1", "x", "10081", ""):
            self.assertRaises(ValueError, conf.check, "idle_unload", v)

    def test_load_on_request(self):
        for v, want in (("off", "off"), ("First", "first"), ("last", "last"), ("0, 1", "last")):
            self.assertEqual(conf.check("load_on_request", v), want)
        for v in ("x", "", "first,1", "-1"):
            self.assertRaises(ValueError, conf.check, "load_on_request", v)

    def test_forget_touches_only_its_own_files(self):
        """The folder may hold anything: only exact names, only plain files, and never what a link points to."""
        d = os.path.join(conf.STATE, "chats")
        os.makedirs(os.path.join(d, "sub"))
        put = lambda n, b=b"x": open(os.path.join(d, n), "wb").write(b)
        idx = b"NEO-CONV 1\n" + bytes(40)
        mine = ["neo-0123456789abcdef", "neo-00000000000000aa"]
        for m in mine:
            put(m + ".idx", idx), put(m + ".dat", bytes(9000))
        put("neo-00000000000000bb.dat")  # never finished
        others = ["neo-notes.dat", "neo-0123456789abcdef.idx.bak", "neo-0123456789ABCDEF.dat", "neo-0123456789abcde.dat", "notes.txt", "xneo-0123456789abcdef.dat",
                  "neo-00000000000000cc.idx", "sub/neo-0123456789abcdef.dat", "neo-0123456789abcdef.dat2"]
        for n in others:
            put(n, b"mine, not Neo's")
        put("precious", idx)
        os.symlink(os.path.join(d, "precious"), os.path.join(d, "neo-00000000000000dd.idx"))
        os.symlink(os.path.join(d, "precious"), os.path.join(d, "neo-00000000000000dd.dat"))
        os.makedirs(os.path.join(d, "neo-00000000000000ee.dat"))
        self.assertEqual(forget.stored(d, dry=True)[0], 2)
        self.assertEqual(forget.stored(d, older=86400), (0, 0))
        old = time.time() - 3 * 86400
        for e in (".idx", ".dat"):
            os.utime(os.path.join(d, mine[0] + e), (old, old))
        self.assertEqual(forget.stored(d, older=86400)[0], 1)
        self.assertFalse(os.path.exists(os.path.join(d, mine[0] + ".dat")))
        self.assertTrue(os.path.exists(os.path.join(d, mine[1] + ".dat")))
        self.assertEqual(forget.stored(d)[0], 1)
        left = set(os.listdir(d))
        self.assertEqual(left, {n for n in others if "/" not in n} | {"sub", "precious", "neo-00000000000000dd.idx", "neo-00000000000000dd.dat", "neo-00000000000000ee.dat"})
        self.assertTrue(os.path.exists(os.path.join(d, "sub", "neo-0123456789abcdef.dat")))
        self.assertEqual(forget.stored(d + "/none"), (0, 0))

    def test_chosen_conversations(self):
        """Listed from their files, and deleted by name: only these."""
        d = os.path.join(conf.STATE, "chosen")
        os.makedirs(d)
        name = lambda i: f"neo-{i:016x}"
        for i, toks in ((1, list(range(3000))), (2, [7, 8, 9])):
            with open(os.path.join(d, name(i) + ".idx"), "wb") as f:
                f.write(b"NEO-CONV 1\n".ljust(16, b"\0") + struct.pack("<Q", 5) + b"print" + struct.pack("<QQQ", 1, 2, len(toks)) + struct.pack(f"<{len(toks)}i", *toks) + bytes(64))
            with open(os.path.join(d, name(i) + ".dat"), "wb") as f:
                f.write(bytes(9000))
        for n, b in ((name(3) + ".idx", b"NEO-CONV 9\n"), (name(4) + ".idx", b"not Neo's"), (name(5) + ".dat", b"x")):
            with open(os.path.join(d, n), "wb") as f:
                f.write(b)
        got = {x["file"]: x for x in forget.listed(d)}
        self.assertEqual({k: x["tokens"] for k, x in got.items()}, {name(1): 3000, name(2): 3, name(3): None})
        self.assertEqual((got[name(2)]["start"], got[name(1)]["start"][:3], len(got[name(1)]["start"])), ([7, 8, 9], [0, 1, 2], 3000))
        self.assertEqual(forget.delete(d, {"../" + name(1), "notes", name(9), name(4)}), (0, 0))
        n, b = forget.delete(d, {name(1)})
        self.assertEqual(n, 1)
        self.assertGreater(b, 9000)
        self.assertEqual({x["file"] for x in forget.listed(d)}, {name(2), name(3)})
        self.assertTrue(os.path.exists(os.path.join(d, name(4) + ".idx")))

    def test_conversations_days(self):
        for k in ("conversations_days", "conversations_unused"):
            for v, want, s in (("0", "0", 0), ("off", "0", 0), ("30", "30", 30 * 86400), ("7 days", "7", 7 * 86400), ("2 weeks", "2 weeks", 14 * 86400), ("1w", "1 week", 7 * 86400),
                               ("12 Hours", "12 hours", 43200), ("1 hour", "1 hour", 3600), ("45m", "45 minutes", 2700), ("90 min", "90 minutes", 5400), ("0 hours", "0", 0)):
                self.assertEqual(conf.check(k, v), want)
                self.assertEqual(conf.check(k, want), want)
                self.assertEqual(conf.seconds(want), s)
            for v in ("-1", "1.5", "x", "", "4000", "600 weeks", "3 months", "5 s"):
                self.assertRaises(ValueError, conf.check, k, v)

    def test_after_unload(self):
        for v, want in (("wait", "wait"), ("Load", "load"), ("hand", "wait"), ("request", "load")):
            self.assertEqual(conf.check("after_unload", v), want)
        self.assertRaises(ValueError, conf.check, "after_unload", "x")
        c = settings()
        self.assertEqual(c["after_unload"], "wait")
    def test_small_table(self):
        """ngram_table small|full: the other file is found or fetched, each is checked by its own size, and variants keep the choice."""
        d = os.path.join(self.dir, "tables")
        os.makedirs(os.path.join(d, "ngram"))
        v = models.VARIANTS["ista"]
        size = {**models.SIZE, v.model: 10, models.NGRAM: 12, models.NGRAM_Q8: 7}
        for n in (v.model, models.NGRAM, models.NGRAM_Q8):
            open(os.path.join(d, n), "wb").write(b"t" * size[n])
        c = dict(settings(), model=os.path.join(d, v.model))
        with mock.patch.object(models, "SIZE", size):
            self.assertEqual(models.files(c)[models.NGRAM], os.path.join(d, models.NGRAM))
            s = models.switch_table(c, "small", check=False)
            self.assertEqual((s["ngram_table"], s["ngram_file"]), ("small", ""))
            self.assertEqual(models.files(s)[models.NGRAM_Q8], os.path.join(d, models.NGRAM_Q8))
            self.assertEqual(models.status(s)["missing"], [])
            e = models.engine_path(s)
            self.assertEqual(os.path.getsize(e.replace("00001-of", "00002-of")), 7)
            self.assertEqual(os.path.getsize(models.engine_path(c).replace("00001-of", "00002-of")), 12)
            self.assertEqual(models.switch_table(s, "full", check=False)["ngram_table"], "full")
            self.assertIn(models.NGRAM_Q8, models.from_folder(d)["files"])
            os.remove(os.path.join(d, models.NGRAM_Q8))
            os.symlink(models.NGRAM, os.path.join(d, v.split2))
            self.assertEqual(models.status(s)["missing"], [models.NGRAM_Q8])  # the full one is not taken for it
            with mock.patch.object(models, "look", lambda c, *a: []), mock.patch.object(models, "NO_DOWNLOAD", True):
                self.assertRaises(Stop, models.switch_table, c, "small", False)
        self.assertIn("Q8_0", v.url(models.NGRAM_Q8))
        self.assertRaises(ValueError, conf.check, "ngram_table", "tiny")
        self.assertEqual(models.table_place(dict(c, ngram_table="small"), 35e9)[0], "ram")
        self.assertEqual(models.table_place(c, 35e9)[0], "drive")

    def test_iq2s(self):
        """The IQ2_S file: its own download and limits (2.1 GB less on the card), the same table."""
        from neolib import fit
        v = models.VARIANTS["iq2s"]
        self.assertIn("IQ2_S", v.model)
        self.assertIn("ISTA-DASLab", v.url(v.model))
        self.assertEqual(v.files()[1], models.NGRAM)
        c = dict(settings("iq2s"), slots="2", context="1048576", index_bits="32")
        conf.validate_model(c)  # 32 bits fit 2 x 1M with this file
        self.assertRaises(Stop, conf.validate_model, dict(c, variant="ista"))
        self.assertEqual(fit.resolve(dict(c, index_bits="auto", load_at_start="off"))[0], "16")
        self.assertEqual(fit.resolve(dict(c, variant="ista", index_bits="auto", load_at_start="off"))[0], "8")
        for b in fit.BITS:
            for n in (1, 2, 3, 4):
                self.assertGreaterEqual(fit.most_of(c)[b][n], fit.MOST[b][n])

    def small(self, cards, total, free):
        """This computer with the given cards: {number: 'small' or 'big'}, and so much system memory."""
        from neolib import fit
        S = fit.S
        rows = [dict(index=g, name="Tesla P100-PCIE-12GB" if k == "small" else "Tesla P100-PCIE-16GB", total=12198 if k == "small" else 16384, free=12198 if k == "small" else 16268,
                     p100=True, small=k == "small", driver="580.1", width=16, width_max=16, uuid=str(g)) for g, k in cards.items()]
        return [mock.patch.object(S, "smi", lambda: (rows, "")), mock.patch.object(S, "_SMALL", None), mock.patch.object(S, "ram", lambda: (total, free)),
                mock.patch.object(S, "users", lambda x: [])]

    def test_12gb_cards(self):
        """A 12 GB P100 is accepted, with its own limits; its experts are counted in system memory once, and both kinds may be used together."""
        from neolib import fit, proc
        S = fit.S
        c = dict(settings(), gpus="1")
        GB = 10 ** 9
        with contextlib.ExitStack() as st:
            for m in self.small({0: "big", 1: "small"}, 64 * GB, 60 * GB):
                st.enter_context(m)
            self.assertEqual(S.small_cards(), {1})
            self.assertEqual([x["index"] for x in proc.card([c])], [1])
            self.assertEqual(fit.most_of(c), fit.MOST_SMALL)
            self.assertEqual(fit.most_of(dict(c, gpus="0")), fit.MOST)
            both = fit.most_of(dict(c, gpus="0,1"))
            for b in fit.BITS:
                for n in (1, 2, 3, 4):
                    self.assertEqual(both[b][n], min(fit.MOST[b][n], fit.MOST_SMALL[b][n]))
                    self.assertLessEqual(fit.on_card(b, n, 11000, fit.MOST_SMALL, True), fit.MOST_SMALL[b][n])
                self.assertEqual(fit.on_card(b, 2, fit.EMPTY_SMALL + fit.START_MIB, fit.MOST_SMALL, True), fit.MOST_SMALL[b][2])
            self.assertEqual(models.experts_ram(dict(c, gpus="0")), 0)
            self.assertEqual(models.experts_ram(dict(c, gpus="0,1")), models.experts_ram(c))
            self.assertGreater(models.experts_ram(c), 12e9)
            self.assertEqual(models.table_place(c)[0], "drive")                     # 60 GB, 12.6 of them for the experts
            self.assertEqual(models.table_place(dict(c, gpus="0"))[0], "ram")
            self.assertEqual(models.table_place(dict(c, ngram_table="small"))[0], "ram")
            f = fit.limits(c)
            self.assertEqual(f["small"], [1])
            self.assertEqual(f["empty"][0]["16"]["4"], fit.MOST["16"][4])
            self.assertEqual(f["card"][1]["16"]["2"], fit.MOST_SMALL["16"][2])
        with contextlib.ExitStack() as st:
            for m in self.small({0: "big", 1: "small"}, 16 * GB, 13 * GB):
                st.enter_context(m)
            with self.assertRaises(Stop) as e:
                proc.card([dict(c, gpus="0,1")])
            self.assertIn("12.6 GB", str(e.exception))
            self.assertEqual(len(proc.card([dict(c, gpus="0")])), 1)

    def test_vram_list(self):
        """NEO_TEST_VRAM: one number for every card, or one for each."""
        from neolib import fit
        S = fit.S
        line = lambda g: f"{g}, Tesla P100-PCIE-16GB, 16384, 16268, 116, 580.1, 16, 16, 3, 0000:0{g}:00.0, 0x15F810DE, GPU-{g}\n"
        for v, want in (([0], [16384, 16384]), ([12190], [12190, 12190]), ([0, 12190], [16384, 12190]), ([12190, 0], [12190, 16384])):
            with mock.patch.object(S, "TEST_VRAM", v), mock.patch.object(S, "run", lambda *a, **k: (0, line(0) + line(1), "")):
                x = S.smi()[0]
                self.assertEqual([y["total"] for y in x], want)
                self.assertEqual([y["small"] for y in x], [t < 15000 for t in want])

    def test_index_auto(self):
        """auto: 16 bits, or 8 where they do not fit; 32 only when set."""
        from neolib import fit
        c = settings()
        self.assertEqual(c["index_bits"], "auto")
        real, fit.S.smi = fit.S.smi, lambda: ([dict(index=0, free=16266, small=False), dict(index=1, free=free1, small=False)], "")
        free1 = 16266
        try:
            for slots, ctx, want in (("1", 65536, "16"), ("1", 1048576, "16"), ("2", 478208, "16"), ("2", 924672, "16"),
                                     ("2", 925696, "8"), ("2", 947200, "8"), ("2", 1048576, "8"), ("3", 289792, "16"), ("3", 563200, "8"), ("4", 369664, "16"), ("4", 685056, "8")):
                got = dict(c, slots=slots, context=str(ctx))
                conf.validate_model(got)
                self.assertEqual(fit.resolve(got)[0], want, (slots, ctx))
                self.assertEqual(fit.resolve(dict(got, index_bits="8")), ("8", "as set"))
            self.assertEqual(fit.resolve(dict(c, index_bits="32")), ("32", "as set"))
            full = dict(c, gpus="0,1", slots="2", context="924672")
            free1 = 16230  # a few MiB less: no change
            self.assertEqual(fit.resolve(full)[0], "16")
            free1 = 15900  # another program on one of the cards: one choice for both
            self.assertEqual(fit.resolve(full)[0], "8")
            self.assertEqual(fit.resolve(dict(full, gpus="0"))[0], "16")
            self.assertEqual(fit.resolve(dict(full, load_at_start="off"))[0], "16")
            free1 = 9000  # no start is possible there: the start says so
            self.assertEqual(fit.resolve(full)[0], "16")
        finally:
            fit.S.smi = real
        self.assertRaises(Stop, conf.validate_model, dict(c, slots="4", context="1048576"))
        self.assertRaises(Stop, conf.validate_model, dict(c, slots="3", context="1041408"))  # offered by 1.0.0 and 1.1.0, refused by the engine
        conf.validate_model(dict(c, slots="3", context="1014784"))

    def test_memory_note(self):
        """Full conversations of every card count together; the note never refuses anything."""
        from neolib import fit
        c = dict(settings(), slots="2", context="1048576", index_bits="8")
        self.assertEqual(fit.need_ram("8", 6, 1048576), 6 * fit.need_ram("8", 1, 1048576))
        self.assertIsNone(fit.memory_note([c], 90e9))                                       # 26 GB and the table
        self.assertEqual(fit.memory_note([c], 60e9)[0], "table")
        self.assertIsNone(fit.memory_note([dict(c, ngram="drive")], 60e9))
        self.assertIsNone(fit.memory_note([c], 35e9))                                       # the table is on the drive then anyway
        kind, text = fit.memory_note([dict(c, gpus="0,1,2")], 70e9)                          # one card fits, three do not
        self.assertEqual(kind, "short")
        self.assertIn("6 full conversations of 1024K (2 on each of 3 cards)", text)
        self.assertIsNone(fit.memory_note([dict(c, context="65536", gpus="0,1,2")], 64e9))
        self.assertIsNone(fit.memory_note([c], 0))
        two = [dict(c, slots="1"), dict(settings("q4", "1+2"), slots="1", context="1048576", index_bits="8")]  # another model beside it
        self.assertIsNone(fit.memory_note(two, 120e9))
        kind, text = fit.memory_note(two, 70e9)
        self.assertEqual((kind, "n-gram tables (55 GB)" in text, "all these models" in text), ("table", True, True), text)

    def test_index_bits(self):
        c = settings()
        for v, want in (("8", "8"), ("16-bit", "16"), ("32 bits", "32")):
            self.assertEqual(conf.check("index_bits", v), want)
        for v in ("4", "0", "x", ""):
            self.assertRaises(ValueError, conf.check, "index_bits", v)
        self.assertEqual(conf.check("index_bits", "Auto"), "auto")
        conf.validate_model(dict(c, slots="2", context="1048576", index_bits="8"))
        with self.assertRaises(Stop) as e:
            conf.validate_model(dict(c, slots="2", context="1048576", index_bits="32"))
        self.assertIn("ista.index_bits auto", str(vars(e.exception)) + str(e.exception.args))

    def test_slots_and_context(self):
        c = settings()
        c["index_bits"] = "32"
        for slots, ctx, fits in (("1", "1048576", True), ("2", "393216", True), ("2", "524288", False), ("3", "262144", True), ("4", "262144", False), ("4", "131072", True)):
            if fits:
                conf.validate_model(dict(c, slots=slots, context=ctx))
            else:
                with self.assertRaises(Stop):
                    conf.validate_model(dict(c, slots=slots, context=ctx))

    def test_table_place(self):
        c = settings()
        for gb, mode, want in ((62, "auto", "ram"), (47, "auto", "drive"), (14, "auto", "drive"), (14, "ram", "ram"), (90, "drive", "drive")):
            place, why = models.table_place(dict(c, ngram=mode), gb * 1e9)
            self.assertEqual(place, want, (gb, mode))
            self.assertTrue(why)
        self.assertEqual(conf.check("ngram", "SSD"), "drive")
        with self.assertRaisesRegex(ValueError, "ngram_file"):
            conf.check("ngram", "/some/file.gguf")

    def test_refusals(self):
        c = settings()
        # several cards on one port are supported now (docs/UNITY-PLAN.md); a malformed list is still refused
        self.assertEqual(conf.gpus(dict(c, gpus="0,1")), [0, 1])
        with self.assertRaisesRegex(ValueError, "a card is a number"):
            conf.check("gpus", "0,x")
        # the network without a key is the user's choice (0.6.0): allowed, and flagged for a warning
        self.assertTrue(conf.open_without_key(conf.validate(dict(c, host="0.0.0.0"))))
        self.assertFalse(conf.open_without_key(conf.validate(dict(c, host="0.0.0.0", api_key="long-enough"))))
        self.assertFalse(conf.open_without_key(conf.validate(dict(c, host="127.0.0.1"))))


class Images(Base):
    """./neo config images on|off and the setup question: the projector found or downloaded with its pinned hash; off loads nothing."""

    def installed(self, with_projector):
        d = os.path.join(self.dir, "models")
        os.makedirs(os.path.join(d, "ngram"))
        open(os.path.join(d, models.SPLIT1), "wb").write(b"a" * 10)
        open(os.path.join(d, models.NGRAM), "wb").write(b"t" * 12)
        os.symlink(models.NGRAM, os.path.join(d, models.SPLIT2))
        if with_projector:
            open(os.path.join(d, models.PROJECTOR), "wb").write(b"p" * 9)
        c = settings()
        c.update(model=os.path.join(d, models.SPLIT1))
        return d, c, mock.patch.object(models, "SIZE", {**models.SIZE, models.SPLIT1: 10, models.NGRAM: 12, models.PROJECTOR: 9})

    def test_values(self):
        self.assertEqual(conf.KEYS["images"][0], "off")  # off unless chosen
        for v, want in (("on", "on"), ("YES", "on"), ("off", "off"), ("0", "off")):
            self.assertEqual(conf.check("images", v), want)
        with self.assertRaises(ValueError):
            conf.check("images", "maybe")

    def test_pinned(self):
        """The projector comes from the release that carries the n-gram table, at its pinned revision, with its SHA-256."""
        for v in models.VARIANTS.values():
            u = v.url(models.PROJECTOR)
            self.assertIn(f"{models.NGRAM_REPO}/resolve/{models.NGRAM_REV}/{models.PROJECTOR}", u)
        self.assertEqual(models.SHA[models.PROJECTOR], "93d26db1c905ea7fe0635cd85ff7622c477b94dc5d6fbe3f9926a14ad123d69a")
        self.assertEqual(models.SIZE[models.PROJECTOR], 902822048)

    def test_off_loads_nothing(self):
        d, c, size = self.installed(True)
        with size:
            self.assertIsNone(models.projector(c))
            self.assertIn("off", models.images_line(c))
            with mock.patch.object(engine, "python", lambda: "py"):
                cmd, _ = proc.worker(c, "lib.so")
                self.assertNotIn("--mmproj", cmd)
                cmd, _ = proc.worker(dict(c, images="on"), "lib.so")
                self.assertEqual(cmd[cmd.index("--mmproj") + 1], os.path.join(d, models.PROJECTOR))

    def test_on_with_the_file_there(self):
        d, c, size = self.installed(True)
        with size, mock.patch.object(models.net, "fetch", lambda *a: self.fail("downloaded")):
            n, _ = quiet(models.images_on, c, check=False)
            self.assertEqual((n["images"], n["projector_file"]), ("on", ""))
            self.assertEqual(models.projector(n), os.path.join(d, models.PROJECTOR))
            self.assertIn("on, PNG, JPEG and WebP", models.images_line(n))

    def test_on_downloads_only_the_projector(self):
        d, c, size = self.installed(False)
        got = []

        def fetch(url, path, sha, n, name):
            got.append((url, sha))
            open(path, "wb").write(b"p" * n)
        with size, mock.patch.object(models.net, "fetch", fetch), mock.patch.object(models, "look", lambda c: []), \
                mock.patch.object(ui, "yes", lambda *a, **k: True), mock.patch.object(S, "drive", lambda p: {"free": 10**13}):
            n, _ = quiet(models.images_on, c, check=False)
            self.assertEqual(models.projector(n), os.path.join(d, models.PROJECTOR))
        self.assertEqual(len(got), 1)
        self.assertTrue(got[0][0].endswith(models.PROJECTOR) and got[0][1] == models.PROJECTOR_SHA)

    def test_on_without_a_terminal_changes_nothing(self):
        d, c, size = self.installed(False)
        with size, mock.patch.object(models.net, "fetch", lambda *a: self.fail("downloaded")), mock.patch.object(models, "look", lambda c: []), \
                mock.patch.object(S, "drive", lambda p: {"free": 10**13}):
            r, _ = quiet(models.images_on, c, check=False)
        self.assertIsInstance(r, Stop)
        self.assertIn("./neo setup --images on", " ".join(r.todo))

    def test_missing_projector_stops_the_start(self):
        d, c, size = self.installed(False)
        with size:
            self.assertIn("missing", models.images_line(dict(c, images="on")))

    def test_a_models_process(self):
        """Its cards as they are named, every card visible and numbered as nvidia-smi shows them, on this computer only, with folders of its own."""
        d, c, size = self.installed(True)
        with size, mock.patch.object(engine, "python", lambda: "py"), mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "3"}):
            c = dict(c, host="0.0.0.0", api_key="secret-key", conversations_disk="5")
            for g in ("1", "0,2", "0+2"):
                cmd, env = proc.worker(dict(c, gpus=g), "lib.so")
                self.assertTrue(cmd[2].endswith("multi_gpu_server.py"))
                self.assertNotIn("CUDA_VISIBLE_DEVICES", env)
                self.assertEqual((env["NEO_GPUS"], env["CUDA_DEVICE_ORDER"], env["NEO_PART"]), (g, "PCI_BUS_ID", "ista"))
                self.assertEqual((cmd[cmd.index("--host") + 1], cmd[cmd.index("--alias") + 1]), ("127.0.0.1", "qwen4-35b-a3b-iq3_xxs"))
                self.assertEqual(os.path.basename(env["NEO_PARK_DIR"]), "ista")
                self.assertNotIn("secret-key", " ".join(cmd))
            cmd, env = proc.worker(dict(c, gpus="0+2"), "lib.so", wait=True)
            self.assertEqual(cmd[-3:], ["--no-load", "--load-on-request", "0+2"])
            cmd, env = proc.command(c, {"path": "lib.so"})
            self.assertTrue(cmd[2].endswith("front.py"))
            self.assertEqual((env["NEO_API_KEY"], cmd[cmd.index("--host") + 1]), ("secret-key", "0.0.0.0"))

    def test_memory(self):
        """With images on the encoder's 2 GB count before the table is kept in memory."""
        c = settings()
        need = models.TABLE + models.SPARE
        self.assertEqual(models.table_place(c, need + 1e8)[0], "ram")
        self.assertEqual(models.table_place(dict(c, images="on"), need + 1e8)[0], "drive")


class Engines(Base):
    def test_mismatch_is_never_used(self):
        root = os.path.join(self.dir, "code")
        for f, t in (("engine/CMakeLists.txt", "x"), ("engine/src/a.cu", "one"), ("VERSION", "1")):
            os.makedirs(os.path.dirname(os.path.join(root, f)), exist_ok=True)
            open(os.path.join(root, f), "w").write(t)
        lib = os.path.join(self.dir, engine.LIB)
        open(lib, "wb").write(b"library")
        self.assertIsNone(engine.find(root))
        self.assertEqual(engine.install(lib, "test", root)["kind"], "test")
        open(os.path.join(root, "engine/src/a.cu"), "w").write("two")
        self.assertIsNone(engine.find(root))
        open(os.path.join(root, "engine/src/a.cu"), "w").write("one")
        e = engine.find(root)
        open(e["path"], "ab").write(b"damage")
        self.assertIsNone(engine.find(root))

    def test_line_ends_do_not_count(self):
        ids = []
        for t in ("a\nb\n", "a\r\nb\r\n"):
            root = tempfile.mkdtemp(dir=TMP)
            os.makedirs(root + "/engine/src")
            open(root + "/engine/CMakeLists.txt", "w").write("x")
            open(root + "/engine/src/a.cu", "w", newline="").write(t)
            ids.append(engine.source_id(root))
        self.assertEqual(*ids)


class Processes(Base):
    def test_stale_and_reused_pid(self):
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        w = {"pid": p.pid, "started": proc.started_at(p.pid), "boot": proc.boot()}
        self.assertTrue(proc.alive(w))
        self.assertFalse(proc.alive(dict(w, started="1")))  # the pid now belongs to another process
        self.assertFalse(proc.alive(dict(w, boot="earlier")))  # before a restart of the computer
        p.kill()
        time.sleep(0.2)
        self.assertFalse(proc.alive(w))  # a zombie does not count
        p.wait()
        self.assertFalse(proc.alive(w))

    def test_port(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            s.listen()
            port = s.getsockname()[1]
            self.assertEqual(S.port_free("127.0.0.1", port)[0], False)
            self.assertEqual(S.port_holder(port)[0], os.getpid())
        self.assertTrue(S.port_free("127.0.0.1", port)[0])


class FakeNeo(http.server.BaseHTTPRequestHandler):
    """A running server's answers to ./neo load, unload and status: models load at once."""
    on, asked = {}, []

    def log_message(self, *a):
        pass

    def reply(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        k = FakeNeo
        if self.path == "/health":
            return self.reply(200, {"status": "ok", "loaded": True, "busy": 0, "waiting": 0, "images": False, "models": {conf.NAMES[m]: "ready" for m in k.on}}) if k.on else \
                self.reply(503, {"status": "empty", "loaded": False, "images": False, "models": {}})
        self.reply(200, {"models": [{"key": m, "title": m.upper(), "name": conf.NAMES[m], "state": "ready" if m in k.on else "off", "cards": k.on.get(m, ""), "context": 65536, "slots": 1,
                                     "index_bits": 16, "last": "", "there": m != "swift", "size": 15e9, "error": ""} for m in conf.MODELS],
                         "cards": [{"gpu": 0, "name": "P100", "mem_mib": 16384, "free_mib": 100, "model": next(iter(k.on), None), "foreign": False}]})

    def do_POST(self):
        p, k = json.loads(self.rfile.read(int(self.headers["Content-Length"]))), FakeNeo
        k.asked.append((self.path, p))
        if self.path == "/neo/unload":
            k.on.pop(p["model"], None)
            return self.reply(200, {"ok": True})
        cards = p["cards"] or "0"
        if k.on.get(p["model"]) == cards:
            return self.reply(200, {"ok": True, "already": True, "cards": cards})
        if cards in k.on.values() and not p["switch"]:
            return self.reply(409, {"error": "Before that, something is unloaded.", "switch": True})
        k.on = {m: g for m, g in k.on.items() if g != cards}
        k.on[p["model"]] = cards
        self.reply(200, {"ok": True, "cards": cards, "note": ""})


class LoadAtStart(Base):
    """load_at_start = off: the server starts with no model; ./neo load and ./neo unload put models on the cards and take them off."""

    def setUp(self):
        super().setUp()
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeNeo)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        FakeNeo.on, FakeNeo.asked = {}, []
        c = settings()
        c.update({"ista.model": "/m/a.gguf", "q4.model": "/m/q.gguf"}, load_at_start="off")
        conf.save(conf.with_loaded(c, [("ista", "0")]))
        self.w = {"pid": os.getpid(), "gpus": [], "host": "127.0.0.1", "port": self.srv.server_address[1], "version": conf.version(), "root": conf.ROOT, "time": time.time()}
        self.p = [mock.patch.object(proc, "workers", lambda: [self.w]), mock.patch.object(proc, "alive", lambda w: True), mock.patch.object(S, "smi", lambda: ([], ""))]
        for p in self.p:
            p.start()

    def tearDown(self):
        for p in self.p:
            p.stop()
        self.srv.shutdown()
        self.srv.server_close()

    def test_values(self):
        self.assertEqual(conf.KEYS["load_at_start"][0], "on")
        for v, want in (("off", "off"), ("no", "off"), ("ON", "on"), ("1", "on")):
            self.assertEqual(conf.check("load_at_start", v), want)
        with self.assertRaises(ValueError):
            conf.check("load_at_start", "later")

    def test_the_server_is_told(self):
        c = conf.load()
        with mock.patch.object(engine, "python", lambda: "py"):
            self.assertIn("--no-load", proc.command(c, {"path": "lib.so"})[0])
            self.assertNotIn("--no-load", proc.command(dict(c, load_at_start="on"), {"path": "lib.so"})[0])

    def test_start_waits_for_the_empty_server(self):
        r, out = quiet(proc.wait_ready, conf.load(), self.w)
        self.assertIs(r, True)
        self.assertIn("no model is loaded", out)
        self.assertIn("./neo load", out)

    def test_status(self):
        r, out = quiet(proc.status)
        self.assertIn("state     no model is loaded", out)
        FakeNeo.on = {"q4": "0+1"}
        r, out = quiet(proc.status)
        self.assertIn("state     ready", out)
        self.assertIn("q4        ready on cards 0+1 as one", out)

    def test_load_and_unload(self):
        r, out = quiet(proc.load)
        self.assertIs(r, True, out)
        self.assertEqual(FakeNeo.on, {"ista": "0"})  # what was loaded last
        r, out = quiet(proc.load, ["q4", "1+2"], context="256K", slots="2")
        self.assertEqual((FakeNeo.on, FakeNeo.asked[-1][1]), ({"ista": "0", "q4": "1+2"}, {"model": "q4", "cards": "1+2", "switch": False, "context": "262144", "slots": "2"}))
        self.assertIn(conf.NAMES["q4"], out)
        r, out = quiet(proc.load, ["ista"])
        self.assertIn("already loaded", out)
        r, out = quiet(proc.load, ["iq2s", "0"])
        self.assertIsInstance(r, Stop)
        self.assertIn("./neo load iq2s 0 --switch", " ".join(r.todo))
        r, out = quiet(proc.load, ["iq2s", "0"], switch=True)
        self.assertEqual(FakeNeo.on, {"q4": "1+2", "iq2s": "0"})
        r, out = quiet(proc.unload, conf.NAMES["q4"])
        self.assertEqual(FakeNeo.on, {"iq2s": "0"})
        self.assertIn("Still loaded: iq2s", out)
        r, out = quiet(proc.unload)
        self.assertEqual(FakeNeo.on, {})
        self.assertIn("No model is loaded now", out)
        r, out = quiet(proc.unload)
        self.assertIn("No model is loaded; the cards are free", out)
        for bad in (["x"], ["0"], ["q4", "0+1", "2"], ["q4", "0+0"], ["q4", "0+1,2"]):
            self.assertIsInstance(quiet(proc.load, bad)[0], Stop, bad)

    def test_not_running(self):
        with mock.patch.object(proc, "workers", lambda: []):
            for f in (proc.load, proc.unload):
                r, out = quiet(f)
                self.assertIsInstance(r, Stop)
                self.assertIn("./neo start", " ".join(r.todo))


class Hardware(Base):
    """./neo hardware disable leaves nothing that could apply at boot later (0.8.0: a live test had left apply_at_boot on)."""

    def files(self, d, **saved):
        for name, value in saved.items():
            with open(os.path.join(d, name), "w", encoding="utf-8") as f:
                f.write(value if isinstance(value, str) else json.dumps(value))

    def test_boot_off(self):
        d = self.dir
        cfg = os.path.join(d, "hardware.json")
        s = {"apply_at_boot": True, "gpu": {"power_limits": {"0": 175}}, "fans": {"1": {"mode": "fixed", "pct": 70}}}
        self.files(d, **{"hardware.json": s, "hardware.json.bak": dict(s, apply_at_boot=True), "hardware.json.tmp": "{broken"})
        self.assertEqual(sorted(hardware.boot_off(cfg)), sorted([cfg, cfg + ".bak", cfg + ".tmp"]))
        with open(cfg, encoding="utf-8") as f:
            self.assertEqual(json.load(f), dict(s, apply_at_boot=False))  # the values stay, only boot is off
        with open(cfg + ".bak", encoding="utf-8") as f:
            self.assertIs(json.load(f)["apply_at_boot"], False)
        self.assertFalse(os.path.exists(cfg + ".tmp"))  # not readable: what it would do is unknown, so it goes
        self.assertEqual(hardware.boot_off(cfg), [])  # nothing more to do
        self.assertEqual(hardware.boot_off(os.path.join(d, "none.json")), [])  # no file: nothing

    def test_disable(self):
        d = self.dir
        cfg, unit, lib = os.path.join(d, "hardware.json"), os.path.join(d, "neo-hardware.service"), os.path.join(d, "lib")
        os.makedirs(lib)
        self.files(d, **{"hardware.json": {"apply_at_boot": True, "cpu": {"turbo": False}}, "neo-hardware.service": "[Unit]"})
        self.files(lib, **{"neo_hardware.py": "#"})
        before = os.path.join(d, "hardware-before.json")
        self.files(d, **{"hardware-before.json": {}})
        calls = []
        with mock.patch.object(hardware, "SETTINGS", cfg), mock.patch.object(hardware, "UNIT_FILE", unit), \
                mock.patch.object(hardware, "LIB", lib), mock.patch.object(hardware, "BEFORE", before), \
                mock.patch.object(hardware.os, "geteuid", return_value=0, create=True), \
                mock.patch.object(hardware.subprocess, "run", side_effect=lambda c, **k: calls.append(c)):
            rc, text = quiet(hardware.disable)
        self.assertEqual(rc, 0)
        self.assertIn('"apply at boot" off', text)
        self.assertIn(["systemctl", "disable", "--now", "neo-hardware.service"], calls)
        for p in (unit, os.path.join(lib, "neo_hardware.py"), before):
            self.assertFalse(os.path.exists(p), p)
        with open(cfg, encoding="utf-8") as f:
            self.assertEqual(json.load(f), {"apply_at_boot": False, "cpu": {"turbo": False}})


class Service(unittest.TestCase):
    """A second Project Neo folder leaves the first one's service alone."""

    def test_of_another_folder(self):
        d = tempfile.mkdtemp(dir=TMP)
        mine, other, unit = os.path.join(d, "a"), os.path.join(d, 'b "x" 100%'.replace('"', "'")), os.path.join(d, "u.service")
        for x in (mine, other):
            os.makedirs(x)
            open(os.path.join(x, "neo"), "w").close()
        calls = []

        def run(cmd, *a, **k):
            calls.append(cmd)
            return 0, "", ""

        def write(folder):
            q = os.path.join(folder, "neo").replace("\\", "\\\\").replace("%", "%%")
            open(unit, "w").write(f'[Service]\nExecStart="{q}" start --foreground\n')
        with mock.patch.object(proc, "unit_path", lambda: unit), mock.patch.object(conf, "HOME", mine), mock.patch.object(S, "run", run):
            write(other)
            self.assertEqual(proc.service_of_another(), os.path.join(other, "neo"))
            self.assertFalse(proc.service_enabled() or proc.service_active())
            before = open(unit).read()
            for on in (True, False):
                self.assertRaises(Stop, proc.service, on)
            proc.service_patience()
            self.assertEqual(open(unit).read(), before)
            self.assertEqual([x for x in calls if set(x) & {"start", "stop", "enable", "disable"}], [])
            write(mine)
            self.assertTrue(proc.service_enabled() and proc.service_active())
            write(os.path.join(d, "gone"))  # its folder was moved
            self.assertEqual(proc.service_of_another(), "")
            os.remove(unit)
            self.assertEqual(proc.service_of_another(), "")


class UpdateFromThePage(unittest.TestCase):
    """./neo update --page: what the web page's button runs, and what the page is told."""

    def run_page(self, how, back=False, version=("1.0.0", "1.0.0")):
        from neolib import update
        saved, seen, v = {}, [], iter(version)

        def save(name, x):
            saved[name] = json.loads(json.dumps(x))
            seen.append(x.get("step"))
        with mock.patch.object(conf, "save_state", save), mock.patch.object(conf, "version", lambda *a: next(v)), mock.patch.dict(update._page, clear=True), \
                mock.patch.object(proc, "started_at", lambda pid: "1"), mock.patch.object(proc, "boot", lambda: "b"), \
                mock.patch.object(update, "rollback" if back else "update", how):
            rc = update.from_page(back)
        return rc, saved["update-page"], seen

    def test_endings(self):
        from neolib import update
        rc, u, seen = self.run_page(lambda: update.step("getting", to="1.1.0") or 0, version=("1.0.0", "1.1.0"))
        self.assertEqual((rc, u["running"], u["ok"], u["from"], u["to"], u["message"]), (0, False, True, "1.0.0", "1.1.0", "Version 1.1.0 is installed."))
        self.assertEqual(seen, ["looking", "getting", "getting"])
        self.assertIn("newest", self.run_page(lambda: 0)[1]["message"])

        def bad():
            raise Stop("It did not pass its test.", "Nothing was replaced.")
        rc, u, _ = self.run_page(bad)
        self.assertEqual((rc, u["running"], u["ok"], u["message"]), (1, False, False, "It did not pass its test.\nNothing was replaced."))
        self.assertTrue(self.run_page(lambda: 0, back=True)[1]["back"])

    def test_why_it_was_not_tested(self):
        """A card in use is no failed test, and the page says which program uses it."""
        import neo_cli
        from neolib import update
        kept = {}
        busy = Stop("Card 0 has 172 MiB free. In use by: python (process 7) holds 16096 MiB.", ["Close that program, then try again.", "Or use another card"])
        with mock.patch.object(conf, "save_state", kept.__setitem__), mock.patch.object(conf, "drop_state", lambda n: kept.pop(n, None)), \
                mock.patch.object(proc, "stop", lambda *a, **k: None):
            with mock.patch.object(proc, "start", side_effect=busy), self.assertRaises(Stop):
                neo_cli.try_version()
            self.assertIn("process 7", kept["try"]["why"])
            says = update.not_tested("1.2.0", "1.1.0", kept["try"]["why"])
            self.assertIn("could not be tested", str(says))
            self.assertIn("process 7", str(says))
            self.assertNotIn("did not pass", str(says))
            self.assertIn("version 1.1.0 stays", says.todo[0])
            with mock.patch.object(proc, "start", lambda **k: None), mock.patch.object(proc, "quick_test", lambda: False):
                self.assertEqual(neo_cli.try_version(), 1)
            self.assertNotIn("try", kept)  # it started and answered wrongly: that is a failed test
        self.assertIn("did not pass its test", str(update.not_tested("1.2.0", "1.1.0", None)))

    def test_state(self):
        from neolib import update
        st = {"update-page": {"running": True, "step": "testing", "to": "1.1.0", "pid": 1}, "previous": {"version": "0.9.0"}}
        with mock.patch.object(conf, "state", lambda n, d=None: st.get(n, d)):
            with mock.patch.object(proc, "alive", lambda w: True):
                u = update.page_state()
                self.assertEqual((u["running"], u["step"], u["previous"]), (True, "testing", "0.9.0"))
            with mock.patch.object(proc, "alive", lambda w: False):  # killed, or the computer went off
                u = update.page_state()
                self.assertEqual((u["running"], u["ok"]), (False, False))
                self.assertIn("interrupted", u["message"])


class Models(Base):
    """Every model on its own: its settings, its cards, its name for apps."""

    def test_loaded(self):
        for v, want in (("ista:0 q4:1+2", "ista:0 q4:1+2"), ("ista: 0, 1", "ista:0,1"), ("", ""), ("q4:0 + 1", "q4:0+1")):
            self.assertEqual(conf.check("loaded", v), want)
        for v in ("ista", "x:0", "ista:0 q4:0+1", "ista:0 ista:1", "ista:0+0", "q4:0+1,2"):
            self.assertRaises(ValueError, conf.check, "loaded", v)
        c = conf.with_loaded(settings(), [("q4", "1+2"), ("ista", "0")])
        self.assertEqual((conf.loaded(c), conf.main(c), c["q4.cards"], conf.every_gpu(c)), ([("q4", "1+2"), ("ista", "0")], "q4", "1+2", [0, 1, 2]))
        self.assertEqual((conf.units(conf.view(c, "q4")), conf.paired(conf.view(c, "q4")), conf.units(conf.view(c, "ista"))), ([(1, 2)], True, [(0, None)]))

    def test_own_settings(self):
        c = conf.with_loaded(dict(settings(), context="131072"), [("q4", "0+1")])
        c["q4.context"], c["q4.slots"] = conf.check("q4.context", "512K"), "2"
        q, a = conf.view(c, "q4"), conf.view(c, "ista")
        self.assertEqual((q["context"], q["slots"], a["context"], a["slots"], a["gpus"]), ("524288", "2", "131072", "1", ""))
        self.assertEqual(conf.check("q4.context", "default"), "")
        self.assertRaises(ValueError, conf.check, "q4.context", "2M")
        conf.save(c)
        self.assertEqual(conf.view(conf.load(), "q4")["context"], "524288")

    def test_names(self):
        """Each quant has a name of its own, which can be changed, but no two the same."""
        c = settings()
        self.assertEqual(len({conf.view(c, m)["alias"] for m in conf.MODELS}), len(conf.MODELS))
        for m in conf.MODELS:
            self.assertIn(models.VARIANTS[m].quant.lower(), conf.view(c, m)["alias"])
            self.assertEqual((conf.by_name(c, conf.NAMES[m].upper()), conf.by_name(c, m)), (m, m))
        c["q4.alias"] = "my-model"
        self.assertEqual((conf.by_name(c, "My-Model"), conf.by_name(c, conf.NAMES["q4"]), conf.by_name(c, "gpt-4"), conf.by_name(c, None)), ("q4", "q4", None, None))
        conf.validate(c)
        self.assertRaises(Stop, conf.validate, dict(c, **{"ista.alias": "MY-model"}))

    def test_cards_that_fit(self):
        with mock.patch.object(S, "small_cards", lambda: frozenset({3})):
            for m, g, fine in (("q4", "0+1", True), ("q4", "0", True), ("q4", "0,1", True), ("ista", "0+1", True), ("ista", "3", True), ("ista", "0,3", True), ("q4", "3", False), ("q4", "2+3", False),
                               ("ista", "2+3", False)):
                d = settings(m, g)
                if fine:
                    conf.validate_model(d)
                else:
                    self.assertRaises(Stop, conf.validate_model, d)
            self.assertEqual([models.experts_ram(settings(m, g)) for m, g in (("q4", "0+1"), ("q4", "0"), ("ista", "0"), ("ista", "3"))], [0, 23e9, 0, 12.6e9])
            conf.validate_model(dict(settings("q4", "0+1"), slots="4", context="786432"))
            self.assertRaises(Stop, conf.validate_model, dict(settings("q4", "0"), slots="4", context="786432"))

    def test_a_file_from_before(self):
        """neo.conf of 0.11: its one model becomes that model's own settings; the old file is kept for going back."""
        os.makedirs(os.path.dirname(conf.CONF), exist_ok=True)
        old = "variant = swift\nmodel = /m/s.gguf\nngram_file = /t/n.gguf\ngpus = 0,2\nalias = my-app\ncontext = 478208\nslots = 2\nload_on_request = 1\nport = 8099\n"
        with open(conf.CONF, "w") as f:
            f.write(old)
        with contextlib.suppress(FileNotFoundError):
            os.remove(conf.BEFORE)
        c, out = quiet(conf.load)
        d = conf.view(c)
        self.assertEqual((c["loaded"], d["variant"], d["model"], d["ngram_file"], d["gpus"], d["alias"], d["context"], d["slots"], c["load_on_request"], c["port"]),
                         ("swift:0,2", "swift", "/m/s.gguf", "/t/n.gguf", "0,2", "my-app", "478208", "2", "last", "8099"))
        self.assertNotIn("unknown", out)
        conf.save(c)
        self.assertEqual(open(conf.BEFORE).read(), old)
        self.assertEqual(conf.load(), c)
        conf.save(dict(c, port="8100"))
        self.assertEqual(open(conf.BEFORE).read(), old)  # only the first time

    def test_its_files(self):
        v = models.VARIANTS["q4"]
        self.assertEqual(v.with_table(models.NGRAM_Q8).files(), (v.model, v.split2))  # its own table, whatever ngram_table says
        self.assertTrue(v.url(v.split2).endswith("/unsloth/Qwen4-35B-A3B-GGUF/resolve/" + v.rev + "/UD-Q4_K_XL/" + v.split2))
        self.assertLess(models.table_bytes(settings("q4")), 13e9)

    def test_get(self):
        """./neo get: another model's files are found here and set up beside those there are; each keeps its own n-gram table."""
        a, q = models.VARIANTS["ista"], models.VARIANTS["q4"]
        d, e = tempfile.mkdtemp(dir=TMP), tempfile.mkdtemp(dir=TMP)
        for p, n in ((os.path.join(d, a.model), 10), (os.path.join(d, a.split2), 12), (os.path.join(e, q.model), 11), (os.path.join(e, q.split2), 7)):
            open(p, "wb").write(b"x" * n)
        size = {**models.SIZE, a.model: 10, models.NGRAM: 12, q.model: 11, q.split2: 7}
        with mock.patch.object(models, "SIZE", size), mock.patch.object(models, "look", lambda c, seconds=8: [x for f in (d, e) for x in models.scan(f)]):
            c = conf.with_loaded(settings(), [("ista", "0")])
            c["ista.model"] = os.path.join(d, a.model)
            n = models.fetch(c, "q4", check=False)
            self.assertEqual((conf.there(n), models.status(conf.view(n, "q4"))["missing"], models.status(conf.view(n, "ista"))["missing"]), (["ista", "q4"], [], []))
            self.assertEqual(models.engine_path(conf.view(n, "q4")), os.path.join(e, q.model))
            self.assertEqual(n["loaded"], "ista:0")

    def test_tables(self):
        """Models with the same n-gram table share it; the Q4 model's own comes on top."""
        a, w, q = settings("ista", "0"), settings("swift", "1"), settings("q4", "1+2")
        for d, others, ram, want in ((q, [a], 90e9, "ram"), (q, [a], 52e9, "drive"), (w, [a], 52e9, "ram"), (a, [q], 52e9, "drive"), (a, [], 52e9, "ram")):
            with mock.patch.object(S, "ram", lambda: (int(ram), int(ram))), mock.patch.object(S, "small_cards", lambda: frozenset()):
                self.assertEqual(models.place_beside(d, others)[0], want, (d["variant"], ram))

    def test_the_drive_is_shared(self):
        """conversations_disk counts for all models together: the oldest of models that are not loaded go first, and only as many as needed."""
        d = tempfile.mkdtemp(dir=TMP)
        c, mb = dict(settings(), conversations_folder=d), 1 << 20
        for k, (m, age) in enumerate((("swift", 50), ("swift", 10), ("iq2s", 30), ("q4", 90))):
            os.makedirs(os.path.join(d, m), exist_ok=True)
            for e, b in (("idx", forget.MAGIC), ("dat", b"x" * mb)):
                p = os.path.join(d, m, f"neo-{k:016x}.{e}")
                open(p, "wb").write(b)
                os.utime(p, (time.time() - age,) * 2)
        self.assertEqual({m: n for m, (n, _) in forget.used(c).items()}, {"": 0, "ista": 0, "swift": 2, "iq2s": 1, "q4": 1})
        all_ = sum(b for _, b in forget.used(c).values())
        self.assertEqual(forget.trim(c, all_, {"q4"}), 0)
        self.assertGreaterEqual(forget.trim(c, all_ - mb, {"q4"}), mb)  # q4 is loaded and stays, though it is the oldest
        self.assertEqual({m: n for m, (n, _) in forget.used(c).items() if n}, {"swift": 1, "iq2s": 1, "q4": 1})
        self.assertEqual(forget.shares(20, {"q4": 5, "swift": 19}), {"q4": 10, "swift": 15})
        self.assertEqual(forget.shares(20, {"q4": 25}), {"q4": 20})

    def test_projector_beside_another_model(self):
        """The image projector is one for all models: beside any of them is enough."""
        d, e = tempfile.mkdtemp(dir=TMP), tempfile.mkdtemp(dir=TMP)
        p = os.path.join(d, models.PROJECTOR)
        open(p, "wb").write(b"x" * 9)
        c = dict(settings(), images="on")
        c.update({"swift.model": os.path.join(d, "s.gguf"), "q4.model": os.path.join(e, "q.gguf")})
        with mock.patch.object(models, "good", lambda f, n: os.path.exists(f)):
            for m in ("swift", "q4"):
                self.assertEqual(models.projector(conf.view(c, m)), p)

    def test_stored_before(self):
        """Conversations that an earlier version stored go to the model's own folder, once."""
        d = tempfile.mkdtemp(dir=TMP)
        c = dict(settings(), conversations_folder=d)
        for n in ("neo-0123456789abcdef.idx", "neo-0123456789abcdef.dat", "mine.txt"):
            open(os.path.join(d, n), "w").close()
        forget.move_in(c, "swift")
        self.assertEqual((sorted(os.listdir(d)), sorted(os.listdir(os.path.join(d, "swift")))), (["mine.txt", "swift"], ["neo-0123456789abcdef.dat", "neo-0123456789abcdef.idx"]))
        open(os.path.join(d, "neo-0123456789abcdee.idx"), "w").close()
        forget.move_in(c, "q4")
        self.assertEqual(sorted(os.listdir(d)), ["mine.txt", "neo-0123456789abcdee.idx", "swift"])

    def test_what_moved(self):
        """./neo config with a setting that was the one model's says where it went."""
        import neo_cli
        conf.save(conf.with_loaded(dict(settings(), **{"ista.model": "/m/a.gguf"}), [("ista", "0")]))
        for name, value, says in (("variant", "swift", "./neo load swift"), ("gpus", "0+1", "./neo load ista 0+1"), ("alias", "x", "./neo config ista.alias x")):
            r, _ = quiet(neo_cli.config, types.SimpleNamespace(name=name, value=value))
            self.assertIsInstance(r, Stop)
            self.assertIn(says, " ".join(r.todo))
        with mock.patch.object(proc, "workers", lambda: []), mock.patch.object(S, "smi", lambda: ([], "")):
            r, out = quiet(neo_cli.config, types.SimpleNamespace(name=conf.NAMES["q4"] + ".context", value="256K"))
        self.assertEqual((r, conf.load()["q4.context"]), (0, "262144"), out)


if __name__ == "__main__":
    try:
        unittest.main(warnings="ignore")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
