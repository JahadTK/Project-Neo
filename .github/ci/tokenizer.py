"""tokenizer.py OUT: the first 10.9 MB of the model's first file, which hold its tokenizer (the GGUF key/value section),
fetched with one HTTP range request from the pinned Hugging Face revision and checked by SHA-256. The tests that need the
real tokenizer (server/tests/test_constrain.py) read it as the model file; no weights are downloaded.
"""
import hashlib
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../setup"))
sys.dont_write_bytecode = True
from neolib import models  # noqa: E402

LENGTH = 10948282  # the end of the key/value section of the ISTA file's first split
SHA256 = "8fb08448129bc8a4b3e0bbbef4cb70c6c9d537906a292f701e4f345ff0a4226c"


def main(out):
    if os.path.exists(out) and hashlib.sha256(open(out, "rb").read()).hexdigest() == SHA256:
        print(f"{out}: already here, SHA-256 checked")
        return 0
    v = models.VARIANTS[models.DEFAULT]
    url = v.url(v.model)
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes=0-{LENGTH - 1}", "User-Agent": "project-neo-tests"})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read(LENGTH + 1)
            break
        except OSError as e:
            print(f"attempt {attempt + 1}: {e}", file=sys.stderr)
            time.sleep(5 * (attempt + 1))
    else:
        return 1
    if len(data) != LENGTH:
        print(f"got {len(data)} bytes, not {LENGTH} (no range support?)", file=sys.stderr)
        return 1
    got = hashlib.sha256(data).hexdigest()
    if got != SHA256:
        print(f"SHA-256 {got} is not the pinned {SHA256}", file=sys.stderr)
        return 1
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out + ".part", "wb") as f:
        f.write(data)
    os.replace(out + ".part", out)
    print(f"{out}: {LENGTH} bytes of {v.model} at {v.rev[:12]}, SHA-256 checked")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
