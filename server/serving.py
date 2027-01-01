"""The server's HTTP side: API key, the queue, clients that leave, streams that stay alive during long reads."""
import contextlib
import hmac
import ipaddress
import json
import os
import select
import socket
import sys
import threading
import time
import urllib.parse
from collections import deque

PING = 10.0  # seconds of silence after which a stream sends a comment, so that clients and proxies do not time out


def old_names(environ=None, log=None):
    """The settings were called SOLO_* before 0.8.0, and 0.10.0 no longer reads those names. One line in the log for each that
    is still set, so a setting does not stop working unnoticed. Returns them."""
    environ = os.environ if environ is None else environ
    log = log or (lambda m: print(m, file=sys.stderr, flush=True))
    found = sorted(k for k in environ if k.startswith("SOLO_") and len(k) > 5)
    for k in found:
        log(f"neo: {k} is set but not read any more; its name is NEO_{k[5:]}")
    return found


class Gone(Exception):
    """The client closed the connection."""


class Stopping(Exception):
    """The server is ending: an answer is cut off, or a request that waits is not served."""

    def __init__(self, msg="The server is stopping, so this answer was not finished. Ask again when it is back.", code="stopping"):
        super().__init__(msg)
        self.code = code  # "model_not_loaded": the server goes on, but no card has the model any more


def allowed(headers, key):
    """Whether a request carries the API key (always true without one). The comparison takes the same time for any wrong key."""
    if not key:
        return True
    xk = headers.get("x-api-key")  # Anthropic's header; the same key
    if xk is not None:
        return hmac.compare_digest(xk.strip().encode("utf-8", "replace"), key.encode())
    got = headers.get("Authorization") or ""
    scheme, _, tok = got.partition(" ")
    ok = hmac.compare_digest(tok.strip().encode("utf-8", "replace"), key.encode())
    return ok and scheme.lower() == "bearer"


def is_local(host):
    return host in ("localhost", "::1") or host.startswith("127.")


# ---- web pages of other sites -------------------------------------------------------------------------------------------
# Without an API key, the only thing between this server and any web page its user opens is the browser. A page can send a form to
# this computer without asking (a cross-site post), or give its own name this computer's address and then read answers too (DNS
# rebinding). With a key neither works, since such a page does not have it, and nothing here applies.

# names that a site on the internet cannot have, and names without a dot: a computer is called so on its own network
OWN_NAMES = (".localhost", ".local", ".localdomain", ".lan", ".home", ".home.arpa", ".internal", ".intranet", ".fritz.box", ".ts.net")


def host_name(host):
    """The name or address in a Host header, without the port, in lower case."""
    host = (host or "").strip().lower()
    if host.startswith("["):  # [::1]:8094
        return host[1:].partition("]")[0]
    return host.rpartition(":")[0] if host.count(":") == 1 else host


def known_host(host, more=()):
    """Whether a page opened under this name can only be this server's own: an address, a name of the local network, or one of `more`."""
    name = host_name(host).rstrip(".")
    if not name or "." not in name or name.endswith(OWN_NAMES):  # none at all: a program, since every browser sends one
        return True
    if name == socket.gethostname().lower() or name in {str(x).lower().rstrip(".") for x in more}:
        return True
    try:
        ipaddress.ip_address(name.partition("%")[0])
        return True
    except ValueError:
        return False


def page_refused(headers, method, path, more=()):
    """Why a request to a server without an API key is refused, or "": it could come from a web page of another site.

    - The settings, the log and the figures only under a name that known_host takes.
    - A post from a page (it has an Origin) as JSON: a browser asks this server before it sends JSON to another site, and the server
      never agrees. To the model's own paths, pages of this computer and network may also send it otherwise."""
    own = path.startswith("/neo/") or path in ("/stats", "/metrics")
    if own and not known_host(headers.get("Host"), more):
        name = host_name(headers.get("Host"))[:100]
        return (f"This server has no API key, so its settings and figures are not shown under the name {name}: a web page of another site "
                "could be behind it. Open it by the computer's address, set a key (./neo config api_key KEY), or allow the name "
                f"(./neo config extra_args '--allowed-host {name}').")
    origin = headers.get("Origin")
    if method != "POST" or origin is None or (headers.get("Content-Type") or "").partition(";")[0].strip().lower() == "application/json":
        return ""
    try:
        u = urllib.parse.urlsplit(origin)
        near = u.scheme not in ("http", "https", "") or (u.scheme != "" and known_host(u.netloc, more))  # else null: a page without a site
    except ValueError:
        near = False
    if near and not own:
        return ""
    return "A web page must send its request as JSON (Content-Type: application/json) to a server without an API key."


def page_origin(headers, path, origins, key=False):
    """The origin to allow in the answer to a page of another site, or "": only what the user named, and only the model's own paths,
    never the settings, the log or the figures. "*" counts only with an API key."""
    o = headers.get("Origin")
    path = path.split("?")[0]
    if not o or not isinstance(origins, (list, tuple)) or not (path.startswith("/v1/") or path == "/health"):
        return ""
    return o if o.lower() in {x.lower().rstrip("/") for x in origins} else "*" if key and "*" in origins else ""


def error(msg, kind="invalid_request_error", code=None, param=None):
    return {"error": {"message": msg, "type": kind, "param": param, "code": code}}


class Queue:
    """One request at a time, in the order they came. A client that leaves while it waits gives up its place."""

    def __init__(self):
        self.cv = threading.Condition()
        self.line = deque()
        self.busy = 0
        self.closed = False

    @contextlib.contextmanager
    def turn(self, client):
        me = object()
        with self.cv:
            self.line.append(me)
            try:
                while self.busy or self.line[0] is not me:
                    self.cv.wait(0.5)
                    if client.gone():
                        raise Gone()
            except BaseException:
                self.line.remove(me)
                self.cv.notify_all()
                raise
            self.line.popleft()
            self.busy = 1
        try:
            yield
        finally:
            with self.cv:
                self.busy = 0
                self.cv.notify_all()

    def waiting(self):
        return len(self.line)

    def drain(self, seconds):
        """Waits for the current answer; no more than `seconds`."""
        end = time.time() + seconds
        with self.cv:
            self.closed = True
            while self.busy and time.time() < end:
                self.cv.wait(0.2)


CLIENTS = set()  # the streams with something still to send (flushed)
BACKLOG = 64 << 20  # bytes kept for a client that does not read; an answer waits for it only beyond that


def flushed(seconds):
    """Waits until every stream has sent what it has, no longer than `seconds`: the process is about to end."""
    end = time.time() + seconds
    while CLIENTS and time.time() < end:
        time.sleep(0.02)


class Client:
    """One request's connection. While its request runs, a thread watches it: on_gone() once when the client leaves, and for a
    stream a comment after every PING seconds of silence, or progress reports if the request asked for them."""

    def __init__(self, handler, stream=False):
        self.h = handler
        self.stream = stream
        self.lock = threading.Lock()
        self.left = False
        self.last = time.time()
        self.done = threading.Event()
        self.on_gone = None
        self.progress = None  # a function that gives the next progress chunk, or None
        self.out, self.size, self.more, self.sender = deque(), 0, threading.Condition(), None  # what is still to be sent
        self.plain = getattr(handler, "request_version", "") == "HTTP/1.0"  # such a client does not know chunks: the end is the close

    # the stream's first bytes, its keep-alive, its last bytes (the Anthropic API changes them)
    HELLO, PING, DONE = b": connected\n\n", b": waiting\n\n", b"data: [DONE]\n\n"

    def gone(self):
        if not self.left:
            try:
                r, _, _ = select.select([self.h.connection], [], [], 0)
                self.left = bool(r) and not self.h.connection.recv(1, socket.MSG_PEEK)
            except (OSError, ValueError):
                self.left = True
        return self.left

    def check(self):
        if self.left:
            raise Gone()

    def __enter__(self):
        if self.stream:
            self.h.streaming = True  # from here on an error goes into the stream
            self.h.send_response(200)
            self.h.send_header("Content-Type", "text/event-stream")
            self.h.send_header("Cache-Control", "no-cache")
            self.h.send_header("X-Accel-Buffering", "no")
            if self.plain:
                self.h.send_header("Connection", "close")
                self.h.close_connection = True
            else:
                self.h.send_header("Transfer-Encoding", "chunked")
            self.h.end_headers()
            self.sender = threading.Thread(target=self._send, daemon=True)
            self.sender.start()
            if self.HELLO:
                self.write(self.HELLO)
        threading.Thread(target=self._watch, daemon=True).start()
        return self

    def __exit__(self, kind=None, e=None, tb=None):
        if self.stream and isinstance(e, Stopping) and not self.done.is_set():
            try:
                self.cut(str(e), e.code)
            except Gone:
                pass
        self.done.set()
        if self.sender:  # the card is free by now: only this connection waits until the client has read the rest
            if isinstance(e, Gone):
                self.left = True
            with self.more:
                self.more.notify_all()
            self.sender.join()

    def _send(self):
        """Sends what write() collects. A client that reads slowly, or not at all, holds up this thread and not the card."""
        CLIENTS.add(self)
        try:
            while True:
                with self.more:
                    while not self.out and not self.left and not self.done.is_set():
                        self.more.wait(1)
                    if self.left or not self.out:
                        return
                    data = b"".join(self.out)
                    self.out.clear()
                self.h.wfile.write(data)
                self.h.wfile.flush()
                with self.more:
                    self.size -= len(data)
                    self.more.notify_all()
        except (OSError, ValueError):
            self.left = True
            if self.on_gone and not self.done.is_set():
                self.on_gone()
        finally:
            CLIENTS.discard(self)
            with self.more:
                self.more.notify_all()

    def _put(self, data):
        if self.left:
            raise Gone()
        with self.more:
            while self.size > BACKLOG and not self.left:
                self.more.wait(1)
            self.out.append(data)
            self.size += len(data)
            self.more.notify_all()

    def cut(self, msg, code="stopping"):
        """The server stops in the middle of this stream: its last chunk says so."""
        self.send(error(msg, "server_error", code))
        self.end()

    def _watch(self):
        while not self.done.wait(0.5):
            if self.stream:
                try:
                    c = self.progress() if self.progress else None
                    if c:
                        self.send(c)
                    elif time.time() - self.last > PING:
                        self.write(self.PING)
                except Gone:
                    pass
            if self.gone():
                if self.on_gone and not self.done.is_set():
                    self.on_gone()
                return

    def write(self, data):
        with self.lock:
            if self.done.is_set():
                return
            self._put(data if self.plain else b"%x\r\n%s\r\n" % (len(data), data))
            self.last = time.time()

    def send(self, obj):
        self.write(b"data: " + json.dumps(obj).encode() + b"\n\n")

    def end(self):
        if self.DONE:
            self.write(self.DONE)
        with self.lock:
            if not self.plain:
                self._put(b"0\r\n\r\n")
            self.done.set()
