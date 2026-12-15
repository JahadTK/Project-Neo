"""The NEO_* names (0.8.0: SOLO_* before), offline: no card, no model.

1. The engine's fingerprint (engine/src/api.cpp) lists every NEO_* setting of the engine, but none of setup's or the
   server's own (the model's path, the API key, ...): its not_engine list must hold every NEO_* name the code outside the
   engine uses, and no name the engine reads.
2. serving.env_compat: an old SOLO_X becomes NEO_X and is removed, the new name wins when both are set, one note each.
3. Nothing outside the compatibility code still reads or sets an old SOLO_* name.

    python3 server/tests/test_env_names.py
"""
import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "../.."))
sys.path.insert(0, os.path.join(ROOT, "server"))
import serving  # noqa: E402

NAME = re.compile(r"\bNEO_[A-Z0-9_]+")
CODE = (".py", ".sh", ".cpp", ".cu", ".cuh", ".h", ".inc", ".js", ".html", ".yml", ".txt")


def read(p):
    with open(p, encoding="utf-8", errors="replace") as f:
        return f.read()


def walk(*dirs):
    for d in dirs:
        top = os.path.join(ROOT, d)
        if os.path.isfile(top):
            yield top
            continue
        for base, sub, names in os.walk(top):
            sub[:] = [s for s in sub if not s.startswith(".") and s not in ("build", "build-cpu", "third_party", "__pycache__")]
            for n in names:
                if n.endswith(CODE) or n == "neo":
                    yield os.path.join(base, n)


def lists():
    api = read(os.path.join(ROOT, "engine/src/api.cpp"))
    m = re.search(r"not_engine\[\]\s*=\s*\{(.*?)\};", api, re.S)
    h = re.search(r"harmless\[\]\s*=\s*\{(.*?)\};", api, re.S)
    return api, set(re.findall(r'"(NEO_[A-Z0-9_]+)"', m.group(1))), re.findall(r'"(NEO_[A-Z0-9_]*)"', h.group(1))


class Names(unittest.TestCase):
    def test_fingerprint_lists(self):
        api, not_engine, harmless = lists()
        engine = set()
        for p in walk("engine/src"):
            text = read(p)
            if p.endswith("api.cpp"):
                text = re.sub(r"not_engine\[\]\s*=\s*\{.*?\};", "", text, flags=re.S)
            engine |= set(NAME.findall(text))
        options = set(re.findall(r"option\((NEO_[A-Z0-9_]+)", read(os.path.join(ROOT, "engine/CMakeLists.txt"))))
        outside = set()
        for p in walk("server", "setup", "release", ".github", "bench", "neo", "engine/build.sh", "engine/build_release.sh"):
            outside |= set(NAME.findall(read(p)))
        missing = sorted(n for n in outside - engine - options - not_engine - {"NEO_ARITH"}
                         if not any(n.startswith(h) for h in harmless))
        self.assertEqual(missing, [], "NEO_* names used outside the engine that its fingerprint would count: add them to "
                         "not_engine in engine/src/api.cpp")
        both = sorted(not_engine & engine)
        self.assertEqual(both, [], "engine settings on the not_engine list: the fingerprint would miss them")
        self.assertIn('"KEY", "TOKEN", "SECRET", "PASS"', api)

    def test_compat(self):
        env = {"SOLO_PARK_GB": "4", "SOLO_KV_STREAM": "0", "NEO_KV_STREAM": "1", "SOLO_NGRAM": "ssd", "NEO_NGRAM": "ssd",
               "SOLO_": "x", "OTHER": "y"}
        notes = []
        found = serving.env_compat(env, notes.append)
        self.assertEqual(found, ["SOLO_KV_STREAM", "SOLO_NGRAM", "SOLO_PARK_GB"])
        self.assertEqual(env, {"NEO_PARK_GB": "4", "NEO_KV_STREAM": "1", "NEO_NGRAM": "ssd", "SOLO_": "x", "OTHER": "y"})
        self.assertEqual(len(notes), 3)
        self.assertIn("SOLO_PARK_GB is now called NEO_PARK_GB; the old name works until 0.10.0", notes[2])
        self.assertIn("different values", notes[0])  # KV_STREAM: 0 against 1
        self.assertNotIn("different", notes[1])       # NGRAM: the same value
        self.assertEqual(serving.env_compat(env, notes.append), [])  # once

    def test_no_old_names(self):
        allowed = {"engine/src/util.h", "engine/src/api.cpp", "engine/tools/neo_cli.cpp", "server/serving.py",
                   "server/neo_server.py", "setup/neolib/proc.py", "server/tests/test_env_names.py", "server/run.sh",
                   "server/run_unity.sh"}
        stale = []
        for p in walk("engine", "server", "setup", "release", ".github", "bench", "neo"):
            rel = os.path.relpath(p, ROOT).replace(os.sep, "/")
            if rel in allowed:
                continue
            for i, line in enumerate(read(p).splitlines(), 1):
                if re.search(r"\bSOLO_[A-Z]", line):
                    stale.append(f"{rel}:{i}: {line.strip()[:100]}")
        self.assertEqual(stale, [])


if __name__ == "__main__":
    unittest.main()
