# The process of one model.
#
# front.py answers at the address people use, and runs no model itself. For each model that is loaded it starts one of these: a neo_server with
# that model's cards, context, conversations and engine settings, which listens on this computer only. Requests are passed on as they came. So the
# models know nothing of each other, each is served by the same code as if it were alone, and a fault in one leaves the others running.
import contextlib
import http.client
import json
import os
import select
import signal
import socket
import subprocess
import sys
import threading
import time

HOP = ("connection", "host", "content-length", "transfer-encoding", "keep-alive", "expect", "upgrade", "te", "trailer", "proxy-connection")


def follow_parent(end):
    """In a model's process: the line to front.py is its standard input. "drop": conversations are not kept (the page's restart). When it closes,
    front.py is gone, however it ended: end() then stores the conversations and ends this process."""
    def run():
        for line in sys.stdin:
            if line.strip() == "drop":
                end(None)
        end("stop")
    threading.Thread(target=run, daemon=True).start()


def closing(answer, origin=""):
    """The beginning of an HTTP answer, with "Connection: close" as its only word about the connection. origin: the web app that may read it."""
    head, rest = answer.split(b"\r\n\r\n", 1)
    lines = [x for x in head.split(b"\r\n") if not x.lower().startswith((b"connection:", b"keep-alive:"))]
    if origin:
        lines += [b"Access-Control-Allow-Origin: " + origin.encode("latin-1", "replace"), b"Vary: Origin"]
    return b"\r\n".join([*lines, b"Connection: close"]) + b"\r\n\r\n" + rest


class Worker:
    AGAIN = 120.0  # seconds: a process that served at least this long and then broke is started again

    def __init__(self, key, view, cmd, env, api_key=lambda: "", waits=False):
        """key: the model; view: its settings with its cards (setup/neolib/conf.py); waits: its first request loads it (load_on_request)."""
        self.key, self.view, self.name, self.cards = key, view, view["alias"], view["gpus"]
        self.cmd, self.env, self.api_key, self.waits = list(cmd), env, api_key, waits
        self.sock = socket.create_server(("127.0.0.1", 0), backlog=128)  # open from here on, so requests can already wait there
        self.port = self.sock.getsockname()[1]
        self.cmd[self.cmd.index("--port") + 1] = str(self.port)
        self.cmd += ["--listen-fd", str(self.sock.fileno())]
        self.t0 = self.t1 = time.time()  # when it was asked for, and when its process was started last
        self.ready_at = None      # when it first served
        self.error = ""           # why it ended, if it was not asked to
        self.ending = False       # it is being unloaded
        self.p = None
        self.disk = (0, 0)       # (its process, the bytes of the drive that one may use): fleet.py, drive()
        self.mu = threading.Lock()
        self.working, self.used = 0, time.time()  # requests passed on that are not answered yet, and when the last one ended
        self._seen = (0.0, "loading", 0, 0)

    # ---- the process -------------------------------------------------------------------------------------------------
    def start(self):
        self.t1 = time.time()
        self.p = subprocess.Popen(self.cmd, env=self.env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                  errors="replace", pass_fds=(self.sock.fileno(),))
        threading.Thread(target=self.watch, args=(self.p,), daemon=True, name=f"model {self.key}").start()

    def watch(self, p):
        """Its log lines go to the server's log with the model before them. If it breaks after it has served, it is started again."""
        last = why = ""
        for line in p.stdout:
            line = line.rstrip()
            last = line.strip() or last
            if "cannot start:" in line:
                why = line.split("cannot start:", 1)[1].strip()
            sys.stderr.write(f"[{self.key}] {line}\n")
            sys.stderr.flush()
        code = p.wait()
        if self.ending:
            return
        served = self.ready_at is not None and time.time() - max(self.t1, self.ready_at) > self.AGAIN
        print(f"neo: the process of {self.key} ended by itself (code {code})" + ("; it is started again" if served else ""), file=sys.stderr, flush=True)
        if served:
            self._seen = (0.0, "loading", 0, 0)
            self.start()
        else:
            self.error = (why or last.removeprefix("neo: ") or f"its process ended with code {code}")[:400]

    def alive(self):
        return self.p is not None and self.p.poll() is None

    def stop(self, keep=True):
        """Asks it to end: it stores its conversations, if storing is on. finished() waits for that."""
        self.ending = True
        if self.p is None:
            return
        with contextlib.suppress(OSError, ValueError):
            if not keep:
                self.p.stdin.write("drop\n")
                self.p.stdin.flush()
        with contextlib.suppress(OSError):
            self.p.send_signal(signal.SIGTERM)

    def finished(self, seconds=250.0):
        if self.p is not None:
            try:
                self.p.wait(seconds)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()
        with contextlib.suppress(OSError):
            self.sock.close()

    # ---- asking it ---------------------------------------------------------------------------------------------------
    def call(self, path, body=None, timeout=10.0):
        """(status, answer); (0, why) if it does not answer."""
        h = {"Content-Type": "application/json"}
        if self.api_key():
            h["Authorization"] = "Bearer " + self.api_key()
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            c.request("GET" if body is None else "POST", path, None if body is None else json.dumps(body).encode(), h)
            r = c.getresponse()
            return r.status, json.loads(r.read() or b"{}")
        except (OSError, ValueError, http.client.HTTPException) as e:
            return 0, str(e)
        finally:
            c.close()

    def health(self):
        """(state, requests it works on, requests that wait). state: loading, ready, unloading or failed."""
        if self.ending:
            return "unloading", self.working, 0
        if self.error:
            return "failed", 0, 0
        t, *seen = self._seen
        if time.time() - t < 0.2:
            return tuple(seen)
        st, h = self.call("/health", timeout=3)
        if st == 200:
            got = ("ready", h.get("busy", 0), h.get("waiting", 0))
            self.ready_at = self.ready_at or time.time()
        else:  # no answer in time from one that serves: it is as it was
            got = tuple(seen) if st == 0 and seen[0] == "ready" and self.alive() else ("loading", 0, 0)
        self._seen = (time.time(), *got)
        return got

    def state(self):
        return self.health()[0]

    def forward(self, handler, body=b""):
        """Passes a request on as it came and the answer back byte for byte; the connection ends with it. When the client leaves, the model's
        process hears of it at once and stops working on the request."""
        with self.mu:
            self.working += 1
        try:
            return self._forward(handler, body)
        finally:
            with self.mu:
                self.working -= 1
                self.used = time.time()

    def _forward(self, handler, body):
        handler.close_connection = True
        try:
            up = socket.create_connection(("127.0.0.1", self.port), timeout=10)
        except OSError:
            return handler._fail(503, f"{self.name} is not there right now; try again in a moment.", "server_error", "model_loading")
        with up:
            up.settimeout(None)
            head = [f"{handler.command} {handler.path} HTTP/1.1", f"Host: 127.0.0.1:{self.port}", "Connection: close", f"Content-Length: {len(body)}"]
            head += [f"{k}: {v}" for k, v in handler.headers.items() if k.lower() not in HOP and "\n" not in v and "\r" not in v]
            got, client, start = False, handler.connection, b""
            try:
                up.sendall("\r\n".join(head).encode("latin-1", "replace") + b"\r\n\r\n" + body)
                watch = [up, client]
                while True:
                    ready = select.select(watch, [], [], 5.0)[0]
                    if not ready and not got and self.error:  # its process ended before it took the request
                        break
                    if client in ready:
                        if not client.recv(1, socket.MSG_PEEK):
                            return handler.log_message("the client closed the connection")
                        watch = [up]  # it sends something more, which nobody reads: the connection ends with this answer
                    if up in ready:
                        d = up.recv(1 << 16)
                        if not d:
                            break
                        if not got:  # its first line and headers: they must say that the connection ends, or the client sends its next request on it
                            start += d
                            if b"\r\n\r\n" not in start:
                                continue
                            d, got = closing(start, handler._origin()), True
                        handler.wfile.write(d)
            except OSError:
                if got:
                    return handler.log_message("the client closed the connection")
            if not got:
                return handler._fail(503, f"{self.name} could not answer: " + (self.error or "its process ended while it worked on this request") + ".",
                                     "server_error", "model_loading")
        return None
