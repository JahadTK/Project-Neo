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
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

TMP = tempfile.mkdtemp(prefix="neo-test-")
os.environ.update(NEO_INSTALL=os.path.join(TMP, "install"), HOME=os.path.join(TMP, "home"), NEO_RETRY_WAIT="0", NO_COLOR="1")
os.makedirs(os.environ["HOME"])
os.makedirs(os.environ["NEO_INSTALL"])
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.dont_write_bytecode = True
from neolib import conf, doctor, engine, hardware, models, net, proc, system as S, ui  # noqa: E402
from neolib.ui import Stop  # noqa: E402

DATA = {models.SPLIT1: os.urandom(3_000_000), models.NGRAM: os.urandom(5_000_000)}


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
            with mock.patch.object(models, "SIZE", {**models.SIZE, v.model: 10, models.NGRAM: 12}):
                e = models.from_folder(d)
            self.assertEqual(e["files"], {v.model: os.path.join(d, v.model), models.NGRAM: os.path.join(d, v.split2)})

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
        c = {k: v[0] for k, v in conf.KEYS.items()}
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
        self.assertEqual(c["variant"], "ista")
        self.assertEqual(models.variant_of(c).model, models.SPLIT1)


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
            "12 GB model": dict(smi=CARD.replace("16GB, 16384, 16270", "12GB, 12288, 12200").replace("15F8", "15F7"), pci=("15f7",)),
        }.items():
            rc, out = self.report(**kw)
            self.assertIn(want, out)
            self.assertEqual(rc, 1, want)
            self.assertIn("FAIL", out)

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
            return quiet(proc.card, dict({k: v[0] for k, v in conf.KEYS.items()}, **c))[0]

    def test_card_checks(self):
        self.assertEqual(self.need({}, CARD)[0]["index"], 0)
        self.assertIn("not there", str(self.need({"gpus": "3"}, CARD)))
        r = self.need({}, CARD.replace("16270, 0", "300, 15970"), apps="GPU-aaaa, 999999, /x/python3, 15970")
        self.assertIn("python3 (process 999999) holds 15970 MiB", str(r))
        self.assertIn("No 16 GB P100", self.need({}, "0, GeForce, 8000, 7000, 1, 580.1, 16, 16, 4, 0:1, 0x250310DE, GPU-c").todo[0])

    def test_several_cards_are_checked_one_by_one(self):
        two = CARD + "\n" + CARD.replace("0, Tesla", "1, Tesla", 1).replace("aaaa", "bbbb")
        self.assertEqual([x["index"] for x in self.need({"gpus": "0,1"}, two)], [0, 1])
        # one of them busy: the message names that card, not the first one
        busy = CARD + "\n" + CARD.replace("0, Tesla", "1, Tesla", 1).replace("16270, 0", "300, 15970").replace("aaaa", "bbbb")
        r = self.need({"gpus": "0,1"}, busy, apps="GPU-bbbb, 999999, /x/python3, 15970")
        self.assertIn("Card 1 has 300 MiB free", str(r))


class Settings(Base):
    def test_round_trip(self):
        c = {k: v[0] for k, v in conf.KEYS.items()}
        c.update(model="/a b/é.gguf", api_key="s3cret-key-#1", extra_args='--alias "my model"')
        conf.save(c)
        self.assertEqual(conf.load(), c)
        self.assertEqual(os.stat(conf.CONF).st_mode & 0o777, 0o600)

    def test_old_and_unknown_names(self):
        open(conf.CONF, "w").write("gpu = 2\nctx=98304\nsomething = 1\nnonsense\n# c\n")
        c, out = quiet(conf.load)
        self.assertEqual((c["gpus"], c["context"], c["port"]), ("2", "98304", "8094"))
        self.assertIn("'gpu' is now called 'gpus'", out)
        self.assertIn("unknown setting 'something'", out)
        self.assertIn("line 4", out)

    def test_contexts(self):
        """The web page offers the sizes of conf.CONTEXTS, which the release's clean-image test starts one by one."""
        with open(os.path.join(conf.ROOT, "server", "web", "settings.js"), encoding="utf-8") as f:
            line = next(x for x in f.read().splitlines() if x.strip().startswith("context: ["))
        page = {name: int(v) for v, name in json.loads(line.strip()[len("context: "):].rstrip(","))}
        self.assertEqual(page, conf.CONTEXTS)
        with open(os.path.join(conf.ROOT, "server", "web", "settings.js"), encoding="utf-8") as f:  # and the most each slot count fits
            line = next(x for x in f.read().splitlines() if x.startswith("const SLOT_MAX = "))
        most = {int(v) for v, _ in json.loads(line[len("const SLOT_MAX = "):].rstrip(";"))}
        self.assertEqual(most, set(conf.SLOT_CONTEXT.values()))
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

    def test_slots_and_context(self):
        c = {k: v[0] for k, v in conf.KEYS.items()}
        for slots, ctx, fits in (("1", "1048576", True), ("2", "393216", True), ("2", "524288", False), ("3", "262144", True), ("4", "262144", False), ("4", "131072", True)):
            if fits:
                conf.validate(dict(c, slots=slots, context=ctx))
            else:
                with self.assertRaises(Stop):
                    conf.validate(dict(c, slots=slots, context=ctx))

    def test_table_place(self):
        c = {k: v[0] for k, v in conf.KEYS.items()}
        for gb, mode, want in ((62, "auto", "ram"), (47, "auto", "drive"), (14, "auto", "drive"), (14, "ram", "ram"), (90, "drive", "drive")):
            place, why = models.table_place(dict(c, ngram=mode), gb * 1e9)
            self.assertEqual(place, want, (gb, mode))
            self.assertTrue(why)
        self.assertEqual(conf.check("ngram", "SSD"), "drive")
        with self.assertRaisesRegex(ValueError, "ngram_file"):
            conf.check("ngram", "/some/file.gguf")

    def test_refusals(self):
        c = {k: v[0] for k, v in conf.KEYS.items()}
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
        c = {k: v[0] for k, v in conf.KEYS.items()}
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
                cmd, _ = proc.command(c, {"path": "lib.so"})
                self.assertNotIn("--mmproj", cmd)
                cmd, _ = proc.command(dict(c, images="on"), {"path": "lib.so"})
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

    def test_always_the_several_card_server(self):
        """One card or several: multi_gpu_server.py with every card visible, numbered as nvidia-smi shows them."""
        d, c, size = self.installed(True)
        with size, mock.patch.object(engine, "python", lambda: "py"), mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "3"}):
            for g in ("1", "0,2"):
                cmd, env = proc.command(dict(c, gpus=g), {"path": "lib.so"})
                self.assertTrue(cmd[2].endswith("multi_gpu_server.py"))
                self.assertNotIn("CUDA_VISIBLE_DEVICES", env)
                self.assertEqual((env["NEO_GPUS"], env["CUDA_DEVICE_ORDER"]), (g, "PCI_BUS_ID"))

    def test_memory(self):
        """With images on the encoder's 2 GB count before the table is kept in memory."""
        c = {k: v[0] for k, v in conf.KEYS.items()}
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
    """A running server's answers to ./neo load, unload and status: cards load and come off at once."""
    cards, can_empty, loads = set(), True, []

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
            return self.reply(200, {"status": "ok", "loaded": True, "busy": 0, "waiting": 0}) if k.cards else \
                self.reply(503, {"status": "empty", "loaded": False})
        if self.path.startswith("/neo/stats"):
            return self.reply(200, {"cards": [{"gpu": g} for g in sorted(k.cards)], "card_changes": [], "can_empty": k.can_empty})
        return self.reply(503, {"error": {"message": "No model is loaded"}})

    def do_POST(self):
        p = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        k = FakeNeo
        if p["action"] == "load":
            k.loads.append(p["gpu"])
            k.cards.add(p["gpu"])
        else:
            k.cards.discard(p["gpu"])
        self.reply(200, {"ok": True})


class LoadAtStart(Base):
    """load_at_start = off: the server starts with no model; ./neo load and ./neo unload put it on the cards and take it off."""

    def setUp(self):
        super().setUp()
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeNeo)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        FakeNeo.cards, FakeNeo.can_empty, FakeNeo.loads = set(), True, []
        c = {k: v[0] for k, v in conf.KEYS.items()}
        conf.save(dict(c, gpus="0", load_at_start="off"))
        self.w = {"pid": os.getpid(), "gpu": 0, "gpus": [0], "host": "127.0.0.1", "port": self.srv.server_address[1], "context": 65536,
                  "table": "drive", "version": conf.version(), "root": conf.ROOT, "time": time.time()}
        self.p = [mock.patch.object(proc, "workers", lambda: [self.w]), mock.patch.object(proc, "alive", lambda w: True),
                  mock.patch.object(proc, "card", lambda c: None), mock.patch.object(S, "smi", lambda: ([], ""))]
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
        with mock.patch.object(engine, "python", lambda: "py"), mock.patch.object(models, "engine_path", lambda c: "m.gguf"):
            self.assertIn("--no-load", proc.command(c, {"path": "lib.so"})[0])
            self.assertNotIn("--no-load", proc.command(dict(c, load_at_start="on"), {"path": "lib.so"})[0])

    def test_start_waits_for_the_empty_server(self):
        r, out = quiet(proc.wait_ready, conf.load(), self.w)
        self.assertIs(r, True)
        self.assertIn("no model loaded", out)
        self.assertIn("./neo load", out)

    def test_status(self):
        r, out = quiet(proc.status)
        self.assertIn("state     no model loaded", out)
        FakeNeo.cards = {0}
        r, out = quiet(proc.status)
        self.assertIn("state     ready", out)

    def test_load_and_unload(self):
        r, out = quiet(proc.load)
        self.assertIs(r, True, out)
        self.assertEqual((FakeNeo.cards, FakeNeo.loads), ({0}, [0]))  # the gpus setting
        r, out = quiet(proc.load, "0,1")
        self.assertEqual((FakeNeo.cards, FakeNeo.loads), ({0, 1}, [0, 1]))  # card 0 is not loaded twice
        r, out = quiet(proc.load, "0")
        self.assertIn("already loaded", out)
        r, out = quiet(proc.unload)
        self.assertIs(r, True, out)
        self.assertEqual(FakeNeo.cards, set())
        self.assertIn("No model is loaded now", out)
        r, out = quiet(proc.unload)
        self.assertIn("No model is loaded; the cards are free", out)
        r, out = quiet(proc.load, "x")
        self.assertIsInstance(r, Stop)

    def test_a_server_started_with_the_model_keeps_a_card(self):
        FakeNeo.cards, FakeNeo.can_empty = {0}, False
        r, out = quiet(proc.unload)
        self.assertIsInstance(r, Stop)
        self.assertIn("load_at_start = on", str(r))
        self.assertEqual(FakeNeo.cards, {0})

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


if __name__ == "__main__":
    try:
        unittest.main(warnings="ignore")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
