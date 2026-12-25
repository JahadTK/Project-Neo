#!/usr/bin/env python3
"""Project Neo's hardware helper, behind the web page's Hardware tab.

It runs as root (neo-hardware.service, installed by  sudo ./neo hardware enable), applies the saved settings at boot when
asked to, runs the fan curves and the cards' idle clocks, and takes the page's changes on 127.0.0.1:18089 only.
Everything a request may change is checked against the fixed list in check(), so the port cannot write anything else. It answers
programs on this computer (Neo's server among them), never a web page: a browser says where a request comes from, and those are refused.

- Processor: boost (intel_pstate no_turbo, or cpufreq/boost on AMD), frequency governor, package power limit (Intel RAPL PL1).
- Cards (nvidia-smi): persistence mode, power limit per card, a clock cap (application clocks: on a P100 this fixes the
  clock), and low clocks when every card has been idle for 3 s, back to the cap as soon as one works.
- Fans (the board's nct67xx chip): per header a name and a mode: "bios" (the board's own curve), "fixed" (a percentage)
  or "curve" (5 points between a sensor's min and max temperature, run every 2 s).
- Safety: every controlled fan to 100% when the processor or a card passes full_above_c; a floor under every fixed speed
  and curve. When the helper stops, everything goes back to what it was before the helper first changed anything
  (hardware-before.json next to the settings): fans to the board, the cards' clocks, power limits and persistence
  mode, the processor's boost, governor and power limit.
- --dry-run: reads everything, changes nothing; what it would do is logged and shown on the page.

Settings: /etc/neo/hardware.json (root-owned; a .bak is kept on every save). Standard library only.
usage: neo_hardware.py [--config PATH] [--port 18089] [--dry-run] [--apply-once]
"""
import copy
import glob
import json
import os
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CONFIG = "/etc/neo/hardware.json"
PORT = 18089
LOOP_S = 2.0
IDLE_AFTER = 3.0
GOVERNORS = ("schedutil", "performance", "powersave", "ondemand", "conservative")
SENSORS = ("cpu", "gpu_max", "gpu0", "gpu1", "gpu2", "gpu3", "gpu4", "gpu5", "gpu6", "gpu7", "systin", "cputin", "nvme")
CURVE_X = (0, 25, 50, 75, 100)
DRY = "--dry-run" in sys.argv

DEFAULT_SETTINGS = {
    "apply_at_boot": False,
    "cpu": {"turbo": True, "governor": "schedutil", "pl1_w": None},
    "gpu": {"persistence": True, "power_limits": {}, "clock_cap": None, "idle_clock": None},
    "fans": {},
    "safety": {"full_above_c": 85, "min_pct": 25},
}


def log(text):
    print(time.strftime("%H:%M:%S"), ("[dry run] " if DRY else "") + text, flush=True)


def read(path, default=None):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return default


def write(path, value):
    if DRY:
        return
    with open(path, "w") as f:
        f.write(str(value))


def hwmon(name):
    for d in glob.glob("/sys/class/hwmon/hwmon*"):
        if (read(f"{d}/name") or "").startswith(name):
            return d
    return None


def smi(*args, timeout=30):
    """nvidia-smi; in a dry run only the reading calls run."""
    if DRY and not any(a.startswith("--query") for a in args):
        return 0, "", ""
    try:
        r = subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout, r.stderr
    except (OSError, subprocess.TimeoutExpired) as e:
        return 1, "", str(e)


class Hardware:
    def __init__(self):
        self.fan_dir = hwmon("nct")
        self.cpu_dir = hwmon("coretemp") or hwmon("k10temp")
        self.nvme_dir = hwmon("nvme")
        self.headers = sorted(int(os.path.basename(p)[3:]) for p in glob.glob(f"{self.fan_dir}/pwm[0-9]")) if self.fan_dir else []
        self.boost = next((p for p in ("/sys/devices/system/cpu/intel_pstate/no_turbo", "/sys/devices/system/cpu/cpufreq/boost")
                           if os.path.exists(p)), None)
        self.rapl = "/sys/class/powercap/intel-rapl:0/constraint_0_power_limit_uw"
        self.defaults = {"fans": {str(i): read(f"{self.fan_dir}/pwm{i}_enable") for i in self.headers}, "pl1_uw": read(self.rapl)}
        self.gpu_info, self.gpu_temps, self.gpu_util = {}, {}, {}
        self.clocks = self._clocks()

    def _clocks(self):
        """Per card: the memory clock and the graphics clocks an application-clock cap may use."""
        out = {}
        rc, text, _ = smi("--query-gpu=index,pci.bus_id", "--format=csv,noheader")
        index = {b.strip(): i.strip() for i, b in (line.split(",", 1) for line in text.strip().splitlines() if "," in line)} if rc == 0 else {}
        rc, text, _ = smi("--query-supported-clocks=gpu_bus_id,memory,graphics", "--format=csv,noheader,nounits")
        for line in text.strip().splitlines() if rc == 0 else []:
            p = [x.strip() for x in line.split(",")]
            if len(p) == 3 and p[0] in index:
                c = out.setdefault(index[p[0]], {"memory": 0, "graphics": set()})
                mem, gr = int(p[1]), int(p[2])
                if mem > c["memory"]:
                    c["memory"], c["graphics"] = mem, set()
                if mem == c["memory"]:
                    c["graphics"].add(gr)
        return {k: {"memory": v["memory"], "graphics": sorted(v["graphics"], reverse=True)} for k, v in out.items()}

    def read_gpus(self):
        rc, out, _ = smi("--query-gpu=index,name,temperature.gpu,power.draw,power.limit,power.min_limit,power.max_limit,"
                         "persistence_mode,utilization.gpu,clocks.sm,clocks.applications.graphics", "--format=csv,noheader,nounits", timeout=10)
        if rc:
            return
        info, temps, util = {}, {}, {}
        num = lambda x: float(x) if x.replace(".", "", 1).isdigit() else None  # noqa: E731
        for line in out.strip().splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) < 11 or not p[0].isdigit():
                continue
            info[p[0]] = {"name": p[1], "temp": num(p[2]), "power": num(p[3]), "limit": num(p[4]), "min": num(p[5]),
                          "max": num(p[6]), "persistence": p[7] == "Enabled", "util": num(p[8]), "clock": num(p[9]),
                          "app_clock": num(p[10]), "clocks": (self.clocks.get(p[0]) or {}).get("graphics", [])}
            temps[int(p[0])], util[int(p[0])] = num(p[2]), num(p[8])
        self.gpu_info, self.gpu_temps, self.gpu_util = info, temps, util

    def sensors(self):
        t = {}
        if self.cpu_dir:
            v = read(f"{self.cpu_dir}/temp1_input")
            t["cpu"] = int(v) / 1000 if v else None
        if self.fan_dir:
            for key, n in (("systin", 1), ("cputin", 2)):
                v = read(f"{self.fan_dir}/temp{n}_input")
                t[key] = int(v) / 1000 if v else None
        if self.nvme_dir:
            v = read(f"{self.nvme_dir}/temp1_input")
            t["nvme"] = int(v) / 1000 if v else None
        for i, temp in self.gpu_temps.items():
            t[f"gpu{i}"] = temp
        gpu = [v for v in self.gpu_temps.values() if v is not None]
        t["gpu_max"] = max(gpu) if gpu else None
        return t

    def fans(self):
        return {str(i): {"rpm": (lambda r: int(r) if r and r.isdigit() else None)(read(f"{self.fan_dir}/fan{i}_input")),
                         "pwm": int(read(f"{self.fan_dir}/pwm{i}", "0") or 0), "enable": read(f"{self.fan_dir}/pwm{i}_enable")}
                for i in self.headers}

    def cpu_state(self):
        pl1 = read(self.rapl)
        b = read(self.boost) if self.boost else None
        return {"turbo": None if b is None else (b == "0" if self.boost.endswith("no_turbo") else b == "1"),
                "governor": read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
                "governors": (read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_available_governors") or "").split(),
                "pl1_w": round(int(pl1) / 1e6) if pl1 and pl1.isdigit() else None,
                "pl1_default_w": round(int(self.defaults.get("pl1_uw") or 0) / 1e6) or None,
                "tdp_w": round(int(read("/sys/class/powercap/intel-rapl:0/constraint_0_max_power_uw", "0") or 0) / 1e6) or None}

    def apply_cpu(self, cpu):
        done = []
        if self.boost and cpu.get("turbo") is not None:
            write(self.boost, ("0" if cpu["turbo"] else "1") if self.boost.endswith("no_turbo") else ("1" if cpu["turbo"] else "0"))
            done.append(f"boost {'on' if cpu['turbo'] else 'off'}")
        for p in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor"):
            write(p, cpu["governor"])
        done.append(f"governor {cpu['governor']}")
        uw = int(cpu["pl1_w"] * 1e6) if cpu.get("pl1_w") else self.defaults.get("pl1_uw")
        if uw and os.path.exists(self.rapl):
            write(self.rapl, uw)
            done.append(f"package power limit {round(int(uw) / 1e6)} W")
        return done

    def set_clock(self, idx, mhz):
        c = self.clocks.get(str(idx)) or {}
        if mhz and c.get("memory"):
            return smi("-i", str(idx), "-ac", f"{c['memory']},{mhz}")[0] == 0
        return smi("-i", str(idx), "-rac")[0] == 0

    def apply_gpu(self, gpu):
        done = []
        smi("-pm", "1" if gpu["persistence"] else "0")
        done.append(f"persistence {'on' if gpu['persistence'] else 'off'}")
        for idx, watts in sorted(gpu.get("power_limits", {}).items()):
            rc, out, _ = smi("-i", str(idx), "-pl", str(watts))
            done.append(f"card {idx} {watts} W" + ("" if rc == 0 else f" (failed: {out.strip()[:80]})"))
        for idx in self.clocks:
            self.set_clock(idx, gpu.get("clock_cap"))
        done.append(f"clock cap {gpu['clock_cap']} MHz" if gpu.get("clock_cap") else "stock clocks")
        if gpu.get("idle_clock"):
            done.append(f"{gpu['idle_clock']} MHz when idle")
        return done

    def snapshot(self):
        """The machine's own settings, before the helper changed anything: what stopping it puts back."""
        rc, out, _ = smi("--query-gpu=index,power.limit,persistence_mode,clocks.applications.memory,clocks.applications.graphics,"
                         "clocks.default_applications.memory,clocks.default_applications.graphics", "--format=csv,noheader,nounits")
        num = lambda x: float(x) if x.replace(".", "", 1).isdigit() else None  # noqa: E731
        cards = {}
        for line in out.strip().splitlines() if rc == 0 else []:
            p = [x.strip() for x in line.split(",")]
            if len(p) == 7 and p[0].isdigit():
                # the limit and clocks the card had, which another tool may have set: not the card's defaults
                app = (num(p[3]), num(p[4]))
                cards[p[0]] = {"power_limit": num(p[1]), "persistence": p[2] == "Enabled",
                               "app_clocks": [int(app[0]), int(app[1])] if None not in app and app != (num(p[5]), num(p[6])) else None}
        return {"fans": dict(self.defaults["fans"]), "pl1_uw": self.defaults["pl1_uw"],
                "boost": read(self.boost) if self.boost else None,
                "governors": {g: read(g) for g in sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor"))},
                "cards": cards}

    def restore(self, snap):
        """Back to snap (snapshot()): fans to the board, the clocks, power limits, processor settings and persistence mode as
        they were. Each part on its own, so one failing does not stop the rest."""
        done = []
        self.all_bios()
        done.append("fans to the board")
        cards = snap.get("cards", {})
        for idx in self.clocks:
            app = (cards.get(idx) or {}).get("app_clocks")
            if app:
                smi("-i", str(idx), "-ac", f"{app[0]},{app[1]}")
            else:
                self.set_clock(idx, None)
        done.append("clocks as before")
        for idx, c in sorted(cards.items()):
            if c.get("power_limit"):
                smi("-i", idx, "-pl", f"{c['power_limit']:g}")
                done.append(f"card {idx} {c['power_limit']:g} W")
        pers = {c.get("persistence") for c in snap.get("cards", {}).values()}
        if len(pers) == 1:
            smi("-pm", "1" if pers.pop() else "0")
        for path, gov in snap.get("governors", {}).items():
            if gov:
                try:
                    write(path, gov)
                except OSError:
                    pass
        if self.boost and snap.get("boost") is not None:
            write(self.boost, snap["boost"])
        if snap.get("pl1_uw") and os.path.exists(self.rapl):
            write(self.rapl, snap["pl1_uw"])
        done.append("processor settings")
        return done

    def fan_bios(self, i):
        d = self.defaults["fans"].get(str(i))
        if d:
            write(f"{self.fan_dir}/pwm{i}_enable", d)

    def fan_set(self, i, pct):
        if read(f"{self.fan_dir}/pwm{i}_enable") != "1":
            write(f"{self.fan_dir}/pwm{i}_enable", "1")
        write(f"{self.fan_dir}/pwm{i}", max(0, min(255, round(pct * 2.55))))

    def all_bios(self):
        for i in self.headers:
            try:
                self.fan_bios(i)
            except OSError as e:
                log(f"fan {i}: back to the board failed: {e}")


def check(new, hw):
    """A complete, checked copy of the settings, or ValueError. Only the keys listed here are kept."""
    s = copy.deepcopy(DEFAULT_SETTINGS)
    new = new or {}
    s["apply_at_boot"] = bool(new.get("apply_at_boot", False))
    c = new.get("cpu") or {}
    s["cpu"]["turbo"] = bool(c.get("turbo", True))
    gov = c.get("governor", "schedutil")
    if gov not in GOVERNORS:
        raise ValueError(f"governor {gov!r} is not one of {', '.join(GOVERNORS)}")
    s["cpu"]["governor"] = gov
    pl1 = c.get("pl1_w")
    if pl1 not in (None, ""):
        pl1 = int(pl1)
        if not 35 <= pl1 <= 400:
            raise ValueError("the package power limit is 35-400 W (or empty for the board's own)")
    s["cpu"]["pl1_w"] = pl1 or None
    g = new.get("gpu") or {}
    s["gpu"]["persistence"] = bool(g.get("persistence", True))
    limits = {}
    for idx, watts in (g.get("power_limits") or {}).items():
        idx = str(int(idx))
        info = hw.gpu_info.get(idx) or {}
        lo, hi = info.get("min") or 100, info.get("max") or 300
        watts = int(watts)
        if not lo <= watts <= hi:
            raise ValueError(f"card {idx}: the power limit is {lo:g}-{hi:g} W")
        limits[idx] = watts
    s["gpu"]["power_limits"] = limits
    allowed = set.intersection(*[set(v["graphics"]) for v in hw.clocks.values()]) if hw.clocks else set()
    for k in ("clock_cap", "idle_clock"):
        v = g.get(k)
        if v not in (None, "", 0):
            v = int(v)
            if v not in allowed:
                raise ValueError(f"{k.replace('_', ' ')}: {v} MHz is not a clock every card supports")
        s["gpu"][k] = v or None
    sf = new.get("safety") or {}
    full = sf.get("full_above_c", 85)  # None: off
    s["safety"]["full_above_c"] = None if full in (None, "") else int(full)
    if s["safety"]["full_above_c"] is not None and not 60 <= s["safety"]["full_above_c"] <= 100:
        raise ValueError("the full-speed temperature is 60-100 °C")
    s["safety"]["min_pct"] = int(sf.get("min_pct", 25))
    if not 10 <= s["safety"]["min_pct"] <= 100:
        raise ValueError("the lowest fan speed is 10-100%")
    for key, f in (new.get("fans") or {}).items():
        i = int(key)
        if i not in hw.headers:
            raise ValueError(f"there is no fan header {i}")
        mode = f.get("mode", "bios")
        if mode not in ("bios", "fixed", "curve"):
            raise ValueError(f"fan {i}: the mode is bios, fixed or curve")
        name = "".join(c for c in str(f.get("name") or "") if c.isprintable())[:40]  # it is written to the log
        fan = {"name": name or f"fan{i}", "mode": mode, "pct": max(0, min(100, int(f.get("pct", 60)))),
               "sensor": f.get("sensor", "cpu"), "min_c": int(f.get("min_c", 30)), "max_c": int(f.get("max_c", 85)),
               "points": [max(0, min(100, int(p))) for p in (f.get("points") or [30, 40, 60, 85, 100])][:5]}
        if fan["sensor"] not in SENSORS:
            raise ValueError(f"fan {i}: unknown sensor {fan['sensor']!r}")
        if not 0 <= fan["min_c"] < fan["max_c"] <= 110:
            raise ValueError(f"fan {i}: the curve needs 0 <= min < max <= 110 °C")
        if len(fan["points"]) != 5:
            raise ValueError(f"fan {i}: a curve has 5 points")
        s["fans"][str(i)] = fan
    return s


def curve_pct(fan, temp):
    if temp is None:
        return 100
    x = max(0.0, min(100.0, 100 * (temp - fan["min_c"]) / (fan["max_c"] - fan["min_c"])))
    pts = list(zip(CURVE_X, fan["points"]))
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return pts[-1][1]


class Service:
    def __init__(self, path):
        self.path = path
        self.hw = Hardware()
        self.hw.read_gpus()
        # the machine's own settings, from before the helper first changed anything. Kept in a file, so that a helper
        # restarted after a crash (or after an update) does not take its own changes for the machine's
        self.factory_path = os.path.join(os.path.dirname(path), "hardware-before.json")
        try:
            with open(self.factory_path) as f:
                self.factory = json.load(f)
            self.hw.defaults["fans"].update(self.factory.get("fans") or {})
            if self.factory.get("pl1_uw"):
                self.hw.defaults["pl1_uw"] = self.factory["pl1_uw"]
        except (OSError, ValueError):
            self.factory = self.hw.snapshot()
            if not DRY:
                os.makedirs(os.path.dirname(self.factory_path), exist_ok=True)
                with open(self.factory_path, "w") as f:
                    json.dump(self.factory, f, indent=2)
        self.stopping = False
        self.lock = threading.RLock()
        self.saved = self._load()
        self.live = copy.deepcopy(self.saved)
        self.targets = {}
        self.idle_since, self.idle_now = None, False
        self.boot = {"time": None, "done": [], "errors": []}
        self.loop_error = None
        self.overheat = False
        self.history = []  # the last changes, for the page (and the only effect of a dry run)

    def _load(self):
        try:
            with open(self.path) as f:
                return check(json.load(f), self.hw)
        except (OSError, ValueError) as e:
            if not isinstance(e, FileNotFoundError):
                log(f"settings: {e}; starting from the current state")
            return self._from_current()

    def _from_current(self):
        """No settings yet: the machine as it is now (fans on the board's curve, stock clocks)."""
        cpu = self.hw.cpu_state()
        s = copy.deepcopy(DEFAULT_SETTINGS)
        s["cpu"].update(turbo=bool(cpu["turbo"]) if cpu["turbo"] is not None else True,
                        governor=cpu["governor"] if cpu["governor"] in GOVERNORS else "schedutil")
        s["gpu"]["power_limits"] = {i: int(v["limit"]) for i, v in self.hw.gpu_info.items() if v.get("limit")}
        s["gpu"]["persistence"] = all(v.get("persistence") for v in self.hw.gpu_info.values()) if self.hw.gpu_info else True
        s["fans"] = {str(i): {"name": f"fan{i}", "mode": "bios", "pct": 60, "sensor": "cpu", "min_c": 30, "max_c": 85,
                              "points": [30, 40, 60, 85, 100]} for i in self.hw.headers}
        return s

    def apply(self, s, why="apply"):
        done, errors = [], []
        for part, fn in (("cpu", self.hw.apply_cpu), ("gpu", self.hw.apply_gpu)):
            try:
                done += fn(s[part])
            except Exception as e:  # noqa: one part failing must not stop the others
                errors.append(f"{part}: {e}")
        with self.lock:
            for key, fan in s["fans"].items():
                i = int(key)
                try:
                    if fan["mode"] == "bios":
                        self.hw.fan_bios(i)
                        self.targets.pop(key, None)
                    elif fan["mode"] == "fixed":
                        pct = max(fan["pct"], s["safety"]["min_pct"])
                        self.hw.fan_set(i, pct)
                        self.targets[key] = pct
                    done.append(f"{fan['name']} {fan['mode']}")
                except OSError as e:
                    errors.append(f"fan {i}: {e}")
            self.live = copy.deepcopy(s)
            self.idle_now = False
            self.history = ([{"time": time.time(), "why": why, "done": done, "errors": errors}] + self.history)[:20]
        log(f"{why}: {', '.join(done)}" + (f"; errors: {'; '.join(errors)}" if errors else ""))
        return done, errors

    def save(self, s):
        if DRY:
            with self.lock:
                self.saved = copy.deepcopy(s)
            log("save: not written (dry run)")
            return
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        if os.path.exists(self.path):
            with open(self.path, "rb") as a, open(self.path + ".bak", "wb") as b:
                b.write(a.read())
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(s, f, indent=2)
        os.replace(tmp, self.path)
        with self.lock:
            self.saved = copy.deepcopy(s)

    def loop(self):
        while True:
            try:
                self.hw.read_gpus()
                temps = self.hw.sensors()
                with self.lock:
                    if self.stopping:
                        return
                    s = self.live
                    hot = [v for k, v in temps.items() if k in ("cpu", "gpu_max") and v is not None]
                    limit = s["safety"]["full_above_c"]
                    self.overheat = bool(hot) and limit is not None and max(hot) >= limit
                    for key, fan in s["fans"].items():
                        if fan["mode"] == "bios":
                            continue
                        if self.overheat:
                            pct = 100
                        elif fan["mode"] == "fixed":
                            pct = max(fan["pct"], s["safety"]["min_pct"])
                        else:
                            want = max(curve_pct(fan, temps.get(fan["sensor"])), s["safety"]["min_pct"])
                            last = self.targets.get(key, want)
                            pct = want if want >= last else max(want, last - 4)
                        self.hw.fan_set(int(key), pct)
                        self.targets[key] = pct
                    idle_clock = s["gpu"].get("idle_clock")
                    if idle_clock:
                        busy = any((u or 0) > 5 for u in self.hw.gpu_util.values())
                        now = time.time()
                        if busy:
                            self.idle_since = None
                            if self.idle_now:
                                for idx in self.hw.clocks:
                                    self.hw.set_clock(idx, s["gpu"].get("clock_cap"))
                                self.idle_now = False
                        else:
                            self.idle_since = self.idle_since or now
                            if not self.idle_now and now - self.idle_since >= IDLE_AFTER:
                                for idx in self.hw.clocks:
                                    self.hw.set_clock(idx, idle_clock)
                                self.idle_now = True
                self.loop_error = None
            except Exception as e:  # noqa: a broken loop hands the fans back to the board
                self.loop_error = repr(e)
                log(f"loop: {e!r}; fans back to the board")
                self.hw.all_bios()
                time.sleep(10)
            time.sleep(LOOP_S if not self.live["gpu"].get("idle_clock") else 0.5)

    def state(self):
        with self.lock:
            return {"saved": self.saved, "live": self.live, "unsaved": self.saved != self.live, "dry_run": DRY,
                    "now": {"cpu": self.hw.cpu_state(), "gpus": self.hw.gpu_info, "fans": self.hw.fans(),
                            "sensors": self.hw.sensors(), "targets": dict(self.targets), "overheat": self.overheat,
                            "idle_clocks": self.idle_now},
                    "headers": self.hw.headers, "sensors": [x for x in SENSORS if x in self.hw.sensors() or not x.startswith("gpu")],
                    "can": {"boost": self.hw.boost is not None, "pl1": os.path.exists(self.hw.rapl), "fans": bool(self.hw.headers),
                            "clocks": bool(self.hw.clocks)},
                    "boot": self.boot, "history": self.history, "loop_error": self.loop_error, "config": self.path}


SERVICE = None


MAX_BODY = 1 << 20  # the settings are a few kilobytes


class Handler(BaseHTTPRequestHandler):
    timeout = 30

    def log_message(self, *a):
        pass

    def _refused(self):
        """True if the request comes from a web page, and has been refused. A browser adds an Origin to every post; a page that has
        given its own name this computer's address is known by that name; and JSON is what a page cannot send without asking."""
        host = (self.headers.get("Host") or "").rpartition(":")[0]
        kind = (self.headers.get("Content-Type") or "").partition(";")[0].strip().lower()
        if self.headers.get("Origin") is None and host in ("127.0.0.1", "localhost") and (self.command == "GET" or kind == "application/json"):
            return False
        self._send(403, {"error": "the helper takes requests from Neo's server only"})
        return True

    def _send(self, status, obj):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self._refused():
            return None
        if self.path == "/state":
            return self._send(200, SERVICE.state())
        self._send(404, {"error": "no route"})

    def do_POST(self):
        if self._refused():
            return None
        n = self.headers.get("Content-Length") or "0"
        if not (n.isascii() and n.isdigit()) or int(n) > MAX_BODY:
            return self._send(413, {"error": "the settings are too long"})
        try:
            body = json.loads(self.rfile.read(int(n)) or b"{}")
        except (ValueError, RecursionError):
            return self._send(400, {"error": "the body is not JSON"})
        if not isinstance(body, dict):
            return self._send(400, {"error": "the body is not an object"})
        try:
            if self.path == "/apply":       # now, not saved
                done, errors = SERVICE.apply(check(body.get("settings"), SERVICE.hw), "apply")
            elif self.path == "/save":      # now, and for the next boot
                s = check(body.get("settings"), SERVICE.hw)
                done, errors = SERVICE.apply(s, "save")
                SERVICE.save(s)
            elif self.path == "/revert":    # back to the saved settings
                done, errors = SERVICE.apply(SERVICE.saved, "undo")
            else:
                return self._send(404, {"error": "no route"})
        except ValueError as e:
            return self._send(400, {"error": str(e)})
        except (TypeError, AttributeError, OverflowError) as e:  # check(): a list where an object belongs, and the like
            return self._send(400, {"error": f"the settings have a wrong shape: {e}"})
        self._send(200, {"done": done, "errors": errors, "state": SERVICE.state()})


def main():
    global SERVICE
    path = sys.argv[sys.argv.index("--config") + 1] if "--config" in sys.argv else CONFIG
    port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else PORT
    SERVICE = Service(path)
    if SERVICE.saved["apply_at_boot"] and os.path.exists(path):
        done, errors = SERVICE.apply(SERVICE.saved, "boot")
        SERVICE.boot = {"time": time.time(), "done": done, "errors": errors}
    if "--apply-once" in sys.argv:
        return

    def stop(*_):
        with SERVICE.lock:
            SERVICE.stopping = True  # the fan loop sets nothing more
            done = SERVICE.hw.restore(SERVICE.factory)
        log("stopping: " + ", ".join(done))
        sys.exit(0)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    threading.Thread(target=SERVICE.loop, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    log(f"neo-hardware on 127.0.0.1:{port}; fans {SERVICE.hw.headers}; cards {sorted(SERVICE.hw.gpu_info)}; settings {path}")
    server.serve_forever()


if __name__ == "__main__":
    main()
