"""Plain terminal output and questions."""
import os
import sys
import time

TTY = sys.stdout.isatty()
COLOR = TTY and not os.environ.get("NO_COLOR") and os.environ.get("TERM") != "dumb"
ASSUME_YES = False


class Stop(Exception):
    """An expected failure: a message, and what to do next."""

    def __init__(self, msg, todo=None):
        super().__init__(msg)
        self.todo = [todo] if isinstance(todo, str) else list(todo or [])


def paint(code, s):
    return f"\033[{code}m{s}\033[0m" if COLOR else s


def say(s=""):
    print(s, flush=True)


def head(s):
    say()
    say(paint("1", s))


def ok(s):
    say(f"  {paint('32', 'ok  ')}  {s}")


def info(s):
    say(f"  info  {s}")


def warn(s, todo=None):
    say(f"  {paint('33', 'note')}  {s}")
    for t in [todo] if isinstance(todo, str) else todo or []:
        say(f"          {t}")


def fail(s, todo=None):
    say(f"  {paint('31', 'FAIL')}  {s}")
    for t in [todo] if isinstance(todo, str) else todo or []:
        say(f"          {t}")


def interactive():
    return sys.stdin.isatty() and not ASSUME_YES


def ask(question, default, check=None):
    """A question with a default; check(text) returns the value or raises ValueError with the reason."""
    while True:
        if interactive():
            try:
                a = input(f"{question} [{default}]: ").strip() or str(default)
            except EOFError:
                a = str(default)
        else:
            a = str(default)
            say(f"{question} [{default}]: {a}")
        try:
            return check(a) if check else a
        except ValueError as e:
            if not interactive():
                raise Stop(str(e))
            say(f"  {e}")


def yes(question, default=True, scripted=None):
    """A yes/no question. Without a terminal, or with --yes: `scripted`, else the default."""
    if not interactive():
        a = default if scripted is None else scripted
        say(f"{question} [{'Y/n' if default else 'y/N'}]: {'yes' if a else 'no'}")
        return a
    while True:
        try:
            a = input(f"{question} [{'Y/n' if default else 'y/N'}]: ").strip().lower()
        except EOFError:
            a = ""
        if not a:
            return default
        if a in ("y", "yes"):
            return True
        if a in ("n", "no"):
            return False


def size(n):
    for unit, d in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if n >= d:
            return f"{n / d:.1f} {unit}"
    return f"{n} bytes"


def duration(s):
    s = int(s)
    if s < 90:
        return f"{s} s"
    if s < 5400:
        return f"{round(s / 60)} min"
    return f"{s // 3600} h {s % 3600 // 60:02d} min"


class Progress:
    """One line that updates in place on a terminal; a line every 30 s in a log."""

    def __init__(self, label, total, start=0):
        self.label, self.total, self.first = label, total, start
        self.t0 = time.time()
        self.last = 0.0 if TTY else time.time()
        self.width = 0

    def update(self, n, force=False):
        now = time.time()
        if not force and now - self.last < (0.5 if TTY else 30):
            return
        self.last = now
        rate = (n - self.first) / max(now - self.t0, 1e-3)
        s = f"  {self.label}: {size(n)} of {size(self.total)} ({100 * n / max(self.total, 1):.0f}%), {size(int(rate))}/s"
        if rate > 1 and n < self.total and now - self.t0 > 2:
            s += f", {duration((self.total - n) / rate)} left"
        self.line(s)

    def line(self, s):
        if TTY:
            print("\r" + s.ljust(self.width), end="", flush=True)
            self.width = len(s)
        else:
            print(s, flush=True)

    def done(self):
        if TTY and self.width:
            print(flush=True)
