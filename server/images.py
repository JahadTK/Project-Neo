"""Image input for the server: OpenAI-style image_url parts, read into the prompt as image tokens.

An image in a user message becomes, in the prompt, <|vision_start|>, nx*ny image tokens and <|vision_end|>. Every image token
carries the same id: n_vocab plus a hash of the image's bytes (and of the projector and the size cap), so prefix matching,
parked conversations and the store shared by several cards tell images apart with no change of their own; the engine reads
such an id as the image token. The image's rows come from the encoder (engine/src/vision.h, on the CPU, one for the whole
process) and are asked for only by the engine, and only for images in the part of the prompt it actually reads: a
conversation that goes on, or comes back from being parked (on any card), never encodes its images again.

PNG, JPEG and WebP. Base64 data URLs always; http(s) URLs only with --image-fetch, and never from this computer itself. A bad, unsupported or oversized image fails the
request with a clear reason; an image is never dropped silently.
"""
import base64
import binascii
import bisect
import collections
import ctypes
import hashlib
import http.client
import ipaddress
import os
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request


class ImageError(ValueError):
    """An image that cannot be used; the message is meant for the client."""


ROW_FN = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int))
PREP_FN = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_int)


class Vision:
    """The encoder (one per process, whatever the number of cards: its weights are the file's own pages in memory) and the rows of recently
    encoded images. on_card: the card that reads the prompt computes it, in the memory that reading prompts uses; else the processor."""

    def __init__(self, lib, path, cache_mb=256, on_card=True):
        L = ctypes.CDLL(lib) if isinstance(lib, str) else lib
        L.neo_vis_open.restype = ctypes.c_void_p
        L.neo_vis_open.argtypes = [ctypes.c_char_p]
        L.neo_vis_error.restype = ctypes.c_char_p
        L.neo_vis_close.argtypes = [ctypes.c_void_p]
        L.neo_vis_dim.argtypes = [ctypes.c_void_p]
        L.neo_vis_max_tokens.argtypes = [ctypes.c_void_p]
        L.neo_vis_probe.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.POINTER(ctypes.c_int)]
        L.neo_vis_encode.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_void_p, ctypes.c_long,
                                      ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double)]
        self.on_card = on_card
        self.can_card = hasattr(L, "neo_vis_encode_on")
        if self.can_card:
            L.neo_vis_encode_on.argtypes = [ctypes.c_void_p, *L.neo_vis_encode.argtypes]
        self.L = L
        self.v = L.neo_vis_open(path.encode())
        if not self.v:
            raise OSError(f"the image encoder cannot load {path}: {L.neo_vis_error().decode(errors='replace')}")
        self.dim = L.neo_vis_dim(self.v)
        self.max_tokens = L.neo_vis_max_tokens(self.v)
        st = os.stat(path)
        # what an image's rows depend on besides its bytes: the projector and the size cap
        self.tag = f"{os.path.basename(path)}|{st.st_size}|{int(st.st_mtime)}|{self.max_tokens}".encode()
        self.cache = collections.OrderedDict()  # image key -> rows, least recently used first
        self.cache_bytes = 0
        self.cache_limit = int(cache_mb * (1 << 20))
        self.lock = threading.Lock()
        self.stats = {"encoded": 0, "cached": 0, "encode_ms": 0.0, "on_card": 0}

    def probe(self, data):
        """(width, height, nx, ny) from the header, or ImageError."""
        info = (ctypes.c_int * 6)()
        if self.L.neo_vis_probe(self.v, data, len(data), info) != 0:
            raise ImageError(self.L.neo_vis_error().decode(errors="replace"))
        return info[0], info[1], info[4], info[5]

    def rows(self, img, card=None):
        """card: the engine's handle whose prompt needs it. The image's rows: (ctypes float array, whether it was encoded now, milliseconds). Raises ImageError."""
        with self.lock:
            r = self.cache.get(img.key)
            if r is not None:
                self.cache.move_to_end(img.key)
                self.stats["cached"] += 1
                return r, False, 0.0
        n = img.nx * img.ny * self.dim
        out = (ctypes.c_float * n)()
        info = (ctypes.c_int * 6)()
        ms = (ctypes.c_double * 2)()
        t0 = time.time()
        if card is not None and self.on_card and self.can_card:
            got = self.L.neo_vis_encode_on(card, self.v, img.data, len(img.data), out, n, info, ms)
        else:
            got = self.L.neo_vis_encode(self.v, img.data, len(img.data), out, n, info, ms)
        if got < 0:
            raise ImageError(self.L.neo_vis_error().decode(errors="replace"))
        took = (time.time() - t0) * 1e3
        if (info[4], info[5]) != (img.nx, img.ny):  # cannot happen: probe and encode size the image the same way
            raise ImageError(f"the image encoded to {info[4]}x{info[5]} tokens, not the {img.nx}x{img.ny} expected")
        with self.lock:
            self.stats["encoded"] += 1
            self.stats["on_card"] += got
            self.stats["encode_ms"] += took
            if n * 4 <= self.cache_limit:
                self.cache[img.key] = out
                self.cache_bytes += n * 4
                while self.cache_bytes > self.cache_limit:
                    _, old = self.cache.popitem(last=False)
                    self.cache_bytes -= ctypes.sizeof(old)
        return out, True, took


class Image:
    """One image of a request: its bytes, its token grid and the id its tokens carry."""

    def __init__(self, data, w, h, nx, ny, key, tok):
        self.data, self.w, self.h, self.nx, self.ny = data, w, h, nx, ny
        self.n = nx * ny
        self.key = key  # the cache's key
        self.id = tok   # the id of each of its tokens: n_vocab + hash


class Options:
    def __init__(self, fetch=False, max_bytes=20 << 20, fetch_timeout=20.0, fetch_most=60.0):
        self.fetch = fetch
        self.max_bytes = max_bytes
        self.fetch_timeout = fetch_timeout  # seconds without an answer or more data
        self.fetch_most = fetch_most        # seconds for the whole image


MOST_BYTES = 1 << 28    # all images of one request, those fetched included (as much as a request may have)
MOST_TOKENS = 1 << 20   # the longest context there is


def _open(*a, **kw):
    return socket.create_connection(*a, **kw)


def _connect(address, timeout=None, source=None):
    """A connection for a fetch. The addresses behind the name are looked at first, and the connection goes to the very ones looked at,
    so that a name cannot answer differently the second time. Every redirect comes through here too. Programs on this computer trust
    what comes from it (the hardware helper is one), so nobody may reach them with an image's address."""
    host, port = address
    found = [x[4][0] for x in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)]
    for x in found:
        ip = ipaddress.ip_address(x.partition("%")[0])
        ip = getattr(ip, "ipv4_mapped", None) or ip
        if ip.is_loopback or ip.is_link_local or ip.is_unspecified or ip.is_multicast:
            raise ImageError(f"the image URL points at the server's own computer ({host}), which is not fetched from; send the image as a base64 data URL")
    error = None
    for x in found:
        try:
            return _open((x, port), timeout, source)
        except OSError as e:
            error = e
    raise error or OSError("the name has no address")


def _checked(kind):
    def make(host, **kw):
        c = kind(host, **kw)
        c._create_connection = _connect
        return c
    return make


def _through_proxy(req):
    return req.has_proxy() or bool(getattr(req, "_tunnel_host", None))  # the proxy looks the name up, and may be on this computer


class _Http(urllib.request.HTTPHandler):
    def http_open(self, req):
        return super().http_open(req) if _through_proxy(req) else self.do_open(_checked(http.client.HTTPConnection), req)


class _Https(urllib.request.HTTPSHandler):
    def https_open(self, req):
        return super().https_open(req) if _through_proxy(req) else self.do_open(_checked(http.client.HTTPSConnection), req)


class _Redirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urllib.parse.urlsplit(newurl).scheme not in ("http", "https"):
            raise ImageError(f"the image URL redirects to {urllib.parse.urlsplit(newurl).scheme}:, which is not fetched")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def read_url(url, opt):
    """An image_url's bytes: a base64 data URL, or with opt.fetch an http(s) URL. Raises ImageError."""
    if not isinstance(url, str) or not url:
        raise ImageError("image_url.url must be a non-empty string")
    if url.startswith("data:"):
        head, comma, body = url.partition(",")
        if not comma:
            raise ImageError("the data URL has no ',' before its data")
        if not head.endswith(";base64"):
            raise ImageError("only base64 data URLs are read (data:image/png;base64,...)")
        body = "".join(body.split())
        if len(body) * 3 // 4 > opt.max_bytes + 2:
            raise ImageError(f"the image is larger than {opt.max_bytes >> 20} MB")
        try:
            data = base64.b64decode(body + "=" * (-len(body) % 4), validate=True)
        except (binascii.Error, ValueError):
            raise ImageError("the data URL is not valid base64") from None
        if len(data) > opt.max_bytes:
            raise ImageError(f"the image is larger than {opt.max_bytes >> 20} MB")
        return data
    scheme = urllib.parse.urlsplit(url).scheme.lower()
    if scheme not in ("http", "https"):
        raise ImageError("image_url.url must be a data URL (data:image/png;base64,...) or an http(s) URL")
    if not opt.fetch:
        raise ImageError("this server does not fetch image URLs; send the image as a base64 data URL "
                         "(or start the server with --image-fetch)")
    try:
        op = urllib.request.build_opener(_Redirects, _Http, _Https)
        end = time.time() + opt.fetch_most
        req = urllib.request.Request(url, headers={"User-Agent": "project-neo", "Accept": "image/png, image/jpeg, image/webp"})
        with op.open(req, timeout=opt.fetch_timeout) as r:
            n = r.headers.get("Content-Length")
            if n and n.isdigit() and int(n) > opt.max_bytes:
                raise ImageError(f"the image at the URL is larger than {opt.max_bytes >> 20} MB")
            parts, size = [], 0
            while size <= opt.max_bytes:
                d = r.read1(1 << 16)
                if not d:
                    break
                parts.append(d)
                size += len(d)
                if time.time() > end:
                    raise ImageError(f"the image at the URL took longer than {opt.fetch_most:g} seconds")
            data = b"".join(parts)
    except ImageError:
        raise
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as e:
        raise ImageError(f"cannot fetch the image URL: {getattr(e, 'reason', e)}") from None
    if len(data) > opt.max_bytes:
        raise ImageError(f"the image at the URL is larger than {opt.max_bytes >> 20} MB")
    return data


def extract(messages, vision, n_vocab, opt):
    """The messages with each image part replaced by {"type": "image"} (which the chat template renders as
    <|vision_start|><|image_pad|><|vision_end|>), and the images in the order the template prints them. Images are read in
    user messages only. Raises ImageError. Without images the messages come back unchanged."""
    if not isinstance(messages, list):
        return messages, []
    out, images, size, tokens = [], [], 0, 0
    for i, m in enumerate(messages):
        c = m.get("content") if isinstance(m, dict) else None
        if not isinstance(c, list) or not any(isinstance(x, dict) and x.get("type") in ("image_url", "image", "input_image") for x in c):
            out.append(m)
            continue
        if m.get("role") != "user":
            raise ImageError(f"messages[{i}]: images are read in user messages only, not in {m.get('role')} messages")
        if vision is None:
            raise ImageError("this server has no image input: the projector is not loaded (./neo config images on)")
        parts = []
        for j, x in enumerate(c):
            if not isinstance(x, dict) or x.get("type") not in ("image_url", "image", "input_image"):
                parts.append(x)
                continue
            u = x.get("image_url")
            if x.get("type") == "image" and u is None:
                u = x.get("image")
            url = u.get("url") if isinstance(u, dict) else u
            try:
                data = read_url(url, opt)
                w, h, nx, ny = vision.probe(data)
                size, tokens = size + len(data), tokens + nx * ny
                if size > MOST_BYTES or tokens > MOST_TOKENS:
                    raise ImageError("the images up to this one are more than a request can have "
                                     f"({MOST_BYTES >> 20} MB, or {MOST_TOKENS:,} tokens)")
            except ImageError as e:
                raise ImageError(f"messages[{i}].content[{j}]: {e}") from None
            hsh = hashlib.blake2b(data, digest_size=16, key=hashlib.blake2b(vision.tag, digest_size=32).digest()).digest()
            tok = n_vocab + int.from_bytes(hsh[:4], "little") % ((1 << 31) - 1 - n_vocab)
            images.append(Image(data, w, h, nx, ny, hsh, tok))
            parts.append({"type": "image"})
        out.append(dict(m, content=parts))
    return out, images


def expand(ids, images, pad_id):
    """The prompt's ids with each <|image_pad|> (one per image, in order) made the image's tokens."""
    if not images:
        return ids
    where = [k for k, t in enumerate(ids) if t == pad_id]
    if len(where) != len(images):
        raise ImageError(f"the prompt has {len(where)} image places for {len(images)} images")
    out, last = [], 0
    for k, img in zip(where, images):
        out += ids[last:k]
        out += [img.id] * img.n
        last = k + 1
    return out + ids[last:]


def runs(ids, n_vocab, by_id):
    """The images in ids: (start, Image), in order. A run of one image id is one image (every image is between
    <|vision_start|> and <|vision_end|>, so two never touch)."""
    out, i, n = [], 0, len(ids)
    while i < n:
        t = ids[i]
        if t < n_vocab:
            i += 1
            continue
        img = by_id.get(t)
        if img is None:
            raise ImageError("the prompt has an image token of no known image")
        if ids[i:i + img.n] != [t] * img.n:
            raise ImageError("an image's tokens were cut off in the prompt")
        out.append((i, img))
        i += img.n
    return out


def positions(n, found):
    """M-RoPE positions for a prompt of n tokens with the images found (runs()): four blocks of n ints. An image's tokens
    take (t, y, x) = (p, p + row, p + column) and the text after it continues at p + max(nx, ny), as llama.cpp's mtmd and
    the model's own processor do; the fourth block is the cell index, which the engine keeps itself."""
    pos = [0] * (4 * n)
    p, i = 0, 0
    for start, img in found + [(n, None)]:
        k = start - i  # text before this image
        pos[i:start] = range(p, p + k)
        pos[n + i:n + start] = range(p, p + k)
        pos[2 * n + i:2 * n + start] = range(p, p + k)
        p += k
        if img is None:
            break
        for r in range(img.ny):
            a = start + r * img.nx
            pos[a:a + img.nx] = [p] * img.nx
            pos[n + a:n + a + img.nx] = [p + r] * img.nx
            pos[2 * n + a:2 * n + a + img.nx] = range(p, p + img.nx)
        p += max(img.nx, img.ny)
        i = start + img.n
    pos[3 * n:4 * n] = range(n)
    return pos


class Feed:
    """The engine's side of one prefill: which images to encode, and where their rows are (neo_prefill_images)."""

    def __init__(self, vision, found, card=None):
        self.vision = vision
        self.card = card  # the engine that reads the prompt
        self.found = found
        self.starts = [s for s, _ in found]
        self.rows = {}  # index into found -> ctypes rows
        self.error = None
        self.encoded = self.cached = 0
        self.encode_ms = 0.0
        self.asked_from = None
        self.stop = lambda: False  # looked at between two images: the server is ending
        self.prep = PREP_FN(self._prepare)
        self.row = ROW_FN(self._row)

    def _prepare(self, _user, start):
        try:
            self.asked_from = start
            for k, (s, img) in enumerate(self.found):
                if s + img.n <= start or k in self.rows:
                    continue
                if self.stop():
                    return 1
                try:
                    r, enc, ms = self.vision.rows(img, self.card)
                except ImageError as e:
                    raise ImageError(f"image {k + 1} of the prompt: {e}") from None
                self.rows[k] = r
                if enc:
                    self.encoded += 1
                    self.encode_ms += ms
                else:
                    self.cached += 1
            return 0
        except ImageError as e:
            self.error = str(e)
        except Exception as e:  # noqa: never let an exception into the engine
            self.error = f"the image encoder failed: {e}"
        return 1

    def _row(self, _user, i, run):
        try:
            k = bisect.bisect_right(self.starts, i) - 1
            s, img = self.found[k] if k >= 0 else (0, None)
            r = self.rows.get(k)
            if img is None or r is None or not s <= i < s + img.n:
                self.error = "the engine asked for an image row that was not prepared"
                return None
            run[0] = s + img.n - i
            return ctypes.addressof(r) + (i - s) * self.vision.dim * 4
        except Exception as e:  # noqa
            self.error = f"image rows: {e}"
            return None

    def reused(self):
        """Images the engine did not need: they were in the part of the prompt it already held."""
        return len(self.found) - len(self.rows)
