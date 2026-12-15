"""Image input. Standard library only.

    python3 server/tests/test_images.py                                  the request side, without a server or a model
    python3 server/tests/test_images.py http://127.0.0.1:8094 A.jpg B.png [API_KEY]
                                                                         and against a running server started with --mmproj

Offline: data URLs, URL rules, sizes, the order and expansion of images in the prompt, their ids and M-RoPE positions.
Live: WebP (lossless, lossy, with alpha) is read; broken, unsupported and oversized images fail with a clear 400 and the server goes on; several images per message and
per conversation; a conversation that goes on, or comes back after another one, does not encode its images again; text-only
requests are unchanged.
"""
import base64
import http.client
import json
import os
import struct
import sys
import zlib
from urllib.parse import urlparse

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import images  # noqa: E402

bad = 0

# small WebP files made with Pillow for this test (64x48, red, the top half half transparent; and two 16x16 frames)
WEBP = {
    "lossless with alpha": "UklGRigAAABXRUJQVlA4TBwAAAAvP8ALEA8wFMM9FP8CjQeIBZP8pTPYHdH/jD8f",
    "lossy": "UklGRk4AAABXRUJQVlA4IEIAAACQAwCdASpAADAAPm02mEkkIyKhIqgAgA2JZwB2AAAt4QkfWPDAAP7wOEP/+A3XxbTL//7xn/9xn/9xn/yIAAAAAAA=",
    "lossy with alpha": "UklGRnwAAABXRUJQVlA4WAoAAAAQAAAAPwAALwAAQUxQSBQAAAABD/DQ/4iIIBZM8pfOYHdE/3N+fFZQOCBCAAAAkAMAnQEqQAAwAD5tNphJJCMioSKoAIANiWcAdgAALeEJH1jwwAD+8DhD//gN18W0y//+8Z//cZ//cZ/8iAAAAAAA",
}
ANIMATED = "UklGRoQAAABXRUJQVlA4WAoAAAACAAAADwAADwAAQU5JTQYAAAAAAAAAAABBTk1GKAAAAAAAAAAAAA8AAA8AAGQAAAJWUDhMDwAAAC8PwAMABxDR//4HIqL/AQBBTk1GKAAAAAAAAAAAAA8AAA8AAGQAAABWUDhMEAAAAC8PwAMAB9D//kf/AxHR/wA="


def ok(cond, name, detail=""):
    global bad
    bad += not cond
    print(("ok    " if cond else "FAIL  ") + name + (f"   {detail}" if detail != "" else ""), flush=True)


def raises(f, *a, has=""):
    try:
        f(*a)
    except images.ImageError as e:
        return has in str(e)
    return False


def chunk(t, d):
    return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)


def png(w, h, idat=None):
    rows = b"".join(b"\x00" + bytes([(x * 11 + y * 3 + c * 70) & 255 for x in range(w) for c in range(3)]) for y in range(h))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress(rows) if idat is None else idat) + chunk(b"IEND", b"")


def data_url(b, mt="image/png"):
    return f"data:{mt};base64," + base64.b64encode(b).decode()


class FakeVision:
    """probe as the engine sizes images (a factor of 32, at most max_tokens), no encoder"""
    tag = b"test"
    dim = 4
    max_tokens = 480

    def probe(self, data):
        if data[:4] != b"\x89PNG":
            raise images.ImageError("not a PNG, JPEG or WebP image")
        w, h = struct.unpack(">II", data[16:24])
        return w, h, max(1, round(w / 32)), max(1, round(h / 32))


def offline():
    opt = images.Options(max_bytes=1 << 20)
    p = png(64, 32)
    ok(images.read_url(data_url(p), opt) == p, "a base64 data URL is read")
    ok(images.read_url(data_url(p)[:30] + "\n" + data_url(p)[30:], opt) == p, "whitespace in the base64 is ignored")
    ok(raises(images.read_url, "data:image/png;base64,@@@", opt, has="not valid base64"), "bad base64 is refused")
    ok(raises(images.read_url, "data:image/png,abc", opt, has="only base64"), "a data URL that is not base64 is refused")
    ok(raises(images.read_url, "https://example.com/a.png", opt, has="does not fetch"), "http(s) URLs are off by default")
    ok(raises(images.read_url, "file:///etc/passwd", opt, has="data URL"), "file URLs are refused")
    ok(raises(images.read_url, "ftp://x/a.png", images.Options(fetch=True), has="data URL"), "only http(s) is fetched")
    ok(raises(images.read_url, data_url(b"\x00" * (2 << 20)), opt, has="larger than 1 MB"), "the size cap holds for data URLs")
    ok(raises(images.read_url, "", opt, has="non-empty"), "an empty URL is refused")

    V = 1000
    fv = FakeVision()
    msgs = [{"role": "system", "content": "s"},
            {"role": "user", "content": [{"type": "text", "text": "two:"}, {"type": "image_url", "image_url": {"url": data_url(png(64, 32))}},
                                         {"type": "image_url", "image_url": data_url(png(96, 64))}]},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_url(png(64, 32))}}]}]
    out, imgs = images.extract(msgs, fv, V, opt)
    ok([x.get("type") for x in out[1]["content"]] == ["text", "image", "image"] and out[3]["content"] == [{"type": "image"}],
       "image parts become {type: image} for the template")
    ok(out[0] is msgs[0] and out[2] is msgs[2], "messages without images are left as they are")
    ok([(i.nx, i.ny) for i in imgs] == [(2, 1), (3, 2), (2, 1)], "three images, in the order the template prints them")
    ok(imgs[0].id == imgs[2].id and imgs[0].id != imgs[1].id and all(i.id >= V for i in imgs),
       "an image's id is n_vocab plus its hash: the same image, the same id")
    ok(images.extract([{"role": "user", "content": "plain"}], None, V, opt)[1] == [], "text-only needs no encoder")
    ok(raises(images.extract, msgs, None, V, opt, has="no image input"), "images without the projector are refused")
    ok(raises(images.extract, [{"role": "assistant", "content": [{"type": "image_url", "image_url": {"url": data_url(p)}}]}], fv, V, opt,
              has="user messages only"), "images in other than user messages are refused")
    ok(raises(images.extract, [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_url(b"GIF89a....")}}]}], fv, V,
              opt, has="messages[0].content[0]"), "a bad image names its place")

    PAD = 7
    ids = [1, 2, 5, PAD, 6, 3, 5, PAD, 6, 5, PAD, 6, 4]
    ex = images.expand(ids, imgs, PAD)
    ok(len(ex) == len(ids) - 3 + 2 + 6 + 2 and ex.count(imgs[1].id) == 6, "each image place becomes nx*ny tokens")
    ok(raises(images.expand, ids[:5], imgs, PAD, has="image places"), "a count of places that does not match is refused")
    by = {i.id: i for i in imgs}
    found = images.runs(ex, V, by)
    ok([s for s, _ in found] == [3, 8, 16], "runs finds every image, also the same image twice")
    ok(raises(images.runs, ex[:4] + ex[5:], V, by, has="cut off"), "a cut-off image is refused")
    ok(raises(images.runs, [1, V + 5, 2], V, by, has="no known image"), "an unknown image id is refused")

    n = len(ex)
    pos = images.positions(n, found)
    t, y, x, z = pos[:n], pos[n:2 * n], pos[2 * n:3 * n], pos[3 * n:]
    # text 0..2, image 1 (2x1) at p = 3: t 3, y 3, x 3 4; then p = 3 + 2 = 5 for 6 3 5; image 2 (3x2) at p = 8
    ok(t[:3] == [0, 1, 2] and t[3:5] == [3, 3] and y[3:5] == [3, 3] and x[3:5] == [3, 4], "an image's tokens take (p, p + row, p + column)")
    ok(t[5:7] == [5, 6] and x[5:7] == [5, 6], "the text after an image goes on at p + max(nx, ny)")
    ok(t[7] == 7 and t[8:14] == [8] * 6 and y[8:14] == [8, 8, 8, 9, 9, 9] and x[8:14] == [8, 9, 10, 8, 9, 10], "a 3x2 grid")
    ok(t[14] == 11 and t[16:18] == [13, 13] and x[16:18] == [13, 14], "and the same image again, later")
    ok(z == list(range(n)), "the fourth block is the cell index")
    plain = images.positions(5, [])
    ok(plain == list(range(5)) * 3 + list(range(5)), "without images every position is the index")


# ---------------------------------------------------------------------------------------------------------------- live
def live(url, ia, ib, key):
    U = urlparse(url)
    head = {"Content-Type": "application/json", **({"Authorization": "Bearer " + key} if key else {})}

    def post(msgs, conv=None, max_tokens=16):
        c = http.client.HTTPConnection(U.hostname, U.port, timeout=900)
        body = {"messages": msgs, "max_tokens": max_tokens, "temperature": 0, "reasoning_effort": "off"}
        c.request("POST", "/v1/chat/completions", json.dumps(body), dict(head, **({"X-Conversation-Id": conv} if conv else {})))
        r = c.getresponse()
        b = json.loads(r.read() or b"{}")
        c.close()
        return r.status, b

    def img(b):
        mt = "image/jpeg" if b[:2] == b"\xff\xd8" else "image/webp" if b[:4] == b"RIFF" else "image/png"
        return {"type": "image_url", "image_url": {"url": data_url(b, mt)}}

    A, B = open(ia, "rb").read(), open(ib, "rb").read()
    jpg = A if A[:2] == b"\xff\xd8" else B
    cases = [
        ("an animated WebP", base64.b64decode(ANIMATED), "animated WebP"),
        ("a WebP cut short", base64.b64decode(WEBP["lossy"])[:60], "cannot read the WebP"),
        ("a WebP bomb", b"RIFF\x19\x00\x00\x00WEBPVP8L\x0d\x00\x00\x00\x2f" + (16000 - 1 | (16000 - 1) << 14).to_bytes(4, "little") + b"\x00" * 8, "pixels"),
        ("GIF", b"GIF89a" + b"\x00" * 40, "GIF images are not supported"),
        ("not an image", b"hello, this is not an image" * 3, "not a PNG, JPEG or WebP"),
        ("empty", b"", "empty"),
        ("a JPEG cut short", jpg[:len(jpg) * 6 // 10], "cut off"),
        ("a PNG cut short", png(64, 64)[:70], "cannot read"),
        ("a decompression bomb", png(30000, 30000, b"\x78\x9c\x00\x00"), "pixels"),
        ("9000x9000", png(9000, 9000, b"\x78\x9c\x00\x00"), "pixels"),
        ("4000x10", png(4000, 10), "200 times"),
    ]
    for name, b, want in cases:
        st, r = post([{"role": "user", "content": [img(b), {"type": "text", "text": "What is this?"}]}])
        msg = (r.get("error") or {}).get("message", "")
        ok(st == 400 and want in msg, f"{name}: 400", msg)
    st, r = post([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]}])
    ok(st == 400 and "fetch" in r["error"]["message"], "an http URL: 400 (fetching is off)", r["error"]["message"])
    st, r = post([{"role": "user", "content": "Say hi."}])
    ok(st == 200 and "images" not in r["timings"], "a text request after them works, with no image timings")
    st, r = post([{"role": "user", "content": [img(png(64, 48)), {"type": "text", "text": "Describe it in five words."}]}])
    ok(st == 200 and r["timings"].get("images") == 1, "a small PNG works")
    for name, b64 in WEBP.items():
        st, r = post([{"role": "user", "content": [img(base64.b64decode(b64)), {"type": "text", "text": "What colour fills this image? One word."}]}])
        a = (r.get("choices") or [{}])[0].get("message", {}).get("content") or (r.get("error") or {}).get("message", "")
        ok(st == 200 and "red" in a.lower(), f"a WebP image, {name}", a)
    st, r = post([{"role": "user", "content": [img(A + b"trailing bytes")]}], max_tokens=4)
    ok(st == 200, "bytes after the end of an image are allowed")

    msgs = [{"role": "user", "content": [{"type": "text", "text": "First"}, img(A), {"type": "text", "text": "then"}, img(B),
                                         {"type": "text", "text": "Name one thing in each."}]}]
    st, r = post(msgs, "img-test-1")
    t = r.get("timings", {})
    ok(st == 200 and t.get("images") == 2 and t.get("images_encoded", 0) + t.get("images_cached", 0) == 2, "two images in one message",
       {k: t.get(k) for k in ("images", "images_encoded", "images_cached", "image_encode_ms")})
    msgs += [r["choices"][0]["message"], {"role": "user", "content": [{"type": "text", "text": "And this one again?"}, img(A)]}]
    st, r = post(msgs, "img-test-1")
    t = r.get("timings", {})
    ok(st == 200 and t.get("images") == 3 and t.get("images_reused") == 2 and t.get("prompt_n", 1e9) < r["usage"]["prompt_tokens"],
       "a conversation goes on: its two images are reused, only the new one is read", {k: t.get(k) for k in ("images", "images_reused", "prompt_n")})
    msgs += [r["choices"][0]["message"], {"role": "user", "content": "Thanks."}]
    other = [{"role": "user", "content": [img(B), {"type": "text", "text": "Another conversation: what is this?"}]}]
    st, r = post(other, "img-test-2")
    ok(st == 200, "another conversation with an image")
    st, r = post(msgs, "img-test-1")
    t = r.get("timings", {})
    ok(st == 200 and t.get("images_reused") == 3 and t.get("images_encoded") == 0, "back from being parked: nothing is encoded",
       {k: t.get(k) for k in ("images", "images_reused", "images_encoded", "prompt_n")})


if __name__ == "__main__":
    offline()
    if len(sys.argv) >= 4:
        live(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else "")
    print("all passed" if not bad else f"{bad} FAILED")
    sys.exit(1 if bad else 0)
