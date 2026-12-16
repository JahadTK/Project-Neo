"""The NEO_* names (0.8.0: SOLO_* before), offline: no card, no model.

1. The engine's fingerprint (engine/src/api.cpp) lists every NEO_* setting of the engine, but none of setup's or the
   server's own (the model's path, the API key, ...): its not_engine list must hold every NEO_* name the code outside the
   engine uses, and no name the engine reads.
2. serving.old_names: one note for each old SOLO_X that is still set, and nothing is changed.
3. The old names are gone from the code, but for that note and what recognises a server of an earlier version.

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

    def test_old_names(self):
        env = {"SOLO_PARK_GB": "4", "NEO_KV_STREAM": "1", "SOLO_NGRAM": "ssd", "SOLO_": "x", "OTHER": "y"}
        before, notes = dict(env), []
        self.assertEqual(serving.old_names(env, notes.append), ["SOLO_NGRAM", "SOLO_PARK_GB"])
        self.assertEqual(env, before)
        self.assertEqual(notes[1], "neo: SOLO_PARK_GB is set but not read any more; its name is NEO_PARK_GB")
        self.assertEqual(serving.old_names({"NEO_PARK_GB": "4"}, notes.append), [])
        self.assertEqual(len(notes), 2)

    def test_old_names_are_gone(self):
        # serving.py: the note; proc.py and models.py: the script name of a running server of 0.7 or earlier, which an update
        # must find and stop; cmp_lib.cu: the function names of earlier libraries, which it compares with this one
        allowed = {"server/serving.py", "server/neo_server.py", "setup/neolib/proc.py", "setup/neolib/models.py",
                   "engine/tests/cmp_lib.cu", "server/tests/test_env_names.py"}
        stale = []
        for p in walk("engine", "server", "setup", "release", ".github", "bench", "neo"):
            rel = os.path.relpath(p, ROOT).replace(os.sep, "/")
            if rel in allowed or rel.startswith(("bench/texts/", "bench/results")):
                continue
            for i, line in enumerate(read(p).splitlines(), 1):
                if re.search(r"solo", line, re.I):
                    stale.append(f"{rel}:{i}: {line.strip()[:100]}")
        self.assertEqual(stale, [])


if __name__ == "__main__":
    unittest.main()
