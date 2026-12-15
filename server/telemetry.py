"""Project Neo's hardware readings for the web page (server/web).

Hardware readings for the monitor: every NVIDIA GPU through NVML (ctypes, no packages), CPU, RAM, swap and disk
from /proc. Linux only, standard library only.

Telemetry().sample() returns one reading; values the system can't give are None. Memory is in bytes, rates in MB/s.
CpuDetail (sample()["cpu_detail"]) adds what the Monitor's CPU pop-up shows: load and clock per logical CPU, temperature
per core and for the package (coretemp), package power (Intel RAPL energy counter, which needs read access: root-only
on current kernels), and the motherboard's own sensors (fans, board temperatures).
"""
import glob
import ctypes
import os
import re
import time


class _Utilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class _Memory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class Nvml:
    """The NVIDIA Management Library, read-only: utilisation, memory, temperature, power, PCIe."""
    PCIE_RX = 1                     # NVML_PCIE_UTIL_RX_BYTES: data the GPU received (host to GPU), KB/s
    PCIE_TX = 0
    CLOCK_SM, CLOCK_MEM = 1, 2
    THRESHOLD_SHUTDOWN, THRESHOLD_SLOWDOWN = 0, 1
    # nvmlClocksEventReasons bits (why the clock is below its maximum)
    REASONS = {0x1: "idle", 0x2: "application clock setting", 0x4: "power cap", 0x8: "hardware slowdown",
               0x10: "sync boost", 0x20: "thermal slowdown (driver)", 0x40: "thermal slowdown (hardware)",
               0x80: "power brake", 0x100: "display clock setting"}

    def __init__(self):
        self.lib, self.handles, self.names = None, [], []
        try:
            self.lib = ctypes.CDLL("libnvidia-ml.so.1")
            if self.lib.nvmlInit_v2() != 0:
                self.lib = None
                return
            count = ctypes.c_uint()
            self.lib.nvmlDeviceGetCount_v2(ctypes.byref(count))
            for i in range(count.value):
                handle = ctypes.c_void_p()
                if self.lib.nvmlDeviceGetHandleByIndex_v2(i, ctypes.byref(handle)) == 0:
                    self.handles.append(handle)
                    name = ctypes.create_string_buffer(96)
                    self.lib.nvmlDeviceGetName(handle, name, 96)
                    self.names.append(name.value.decode(errors="replace"))
        except OSError:
            self.lib = None

    def _reasons(self, h):
        mask = self._ull("nvmlDeviceGetCurrentClocksEventReasons", h)
        if mask is None:
            mask = self._ull("nvmlDeviceGetCurrentClocksThrottleReasons", h)
        return None if mask is None else _bits(mask & ~0x1 if mask != 0x1 else mask, self.REASONS)

    def _uint(self, fn, handle, *args):
        value = ctypes.c_uint()
        return value.value if getattr(self.lib, fn)(handle, *args, ctypes.byref(value)) == 0 else None

    def _ull(self, fn, handle):
        value = ctypes.c_ulonglong()
        func = getattr(self.lib, fn, None)
        return value.value if func is not None and func(handle, ctypes.byref(value)) == 0 else None

    def read(self):
        out = []
        for index, h in enumerate(self.handles):
            util, mem = _Utilization(), _Memory()
            ok_util = self.lib.nvmlDeviceGetUtilizationRates(h, ctypes.byref(util)) == 0
            ok_mem = self.lib.nvmlDeviceGetMemoryInfo(h, ctypes.byref(mem)) == 0
            power = self._uint("nvmlDeviceGetPowerUsage", h)
            limit = self._uint("nvmlDeviceGetEnforcedPowerLimit", h)
            rx = self._uint("nvmlDeviceGetPcieThroughput", h, self.PCIE_RX)
            # NVML sometimes returns a garbage counter (about 200 GB/s on a P100); PCIe 4.0 x16 tops out near 32 GB/s
            rx = rx if rx is not None and rx < 64 * 1024 * 1024 else None
            out.append({
                "index": index, "name": self.names[index],
                "util": util.gpu if ok_util else None,
                "mem_used": mem.used if ok_mem else None, "mem_total": mem.total if ok_mem else None,
                "temp": self._uint("nvmlDeviceGetTemperature", h, 0),
                "power": power / 1000 if power is not None else None,
                "power_limit": limit / 1000 if limit is not None else None,
                "pcie_gen": self._uint("nvmlDeviceGetCurrPcieLinkGeneration", h),
                "pcie_gen_max": self._uint("nvmlDeviceGetMaxPcieLinkGeneration", h),
                "pcie_width": self._uint("nvmlDeviceGetCurrPcieLinkWidth", h),
                "pcie_width_max": self._uint("nvmlDeviceGetMaxPcieLinkWidth", h),
                "pcie_rx_mb": rx / 1024 if rx is not None else None,
                "pcie_tx_mb": (lambda tx: tx / 1024 if tx is not None and tx < 64 * 1024 * 1024 else None)(
                    self._uint("nvmlDeviceGetPcieThroughput", h, self.PCIE_TX)),
                "mem_util": util.memory if ok_util else None,
                "sm_clock": self._uint("nvmlDeviceGetClockInfo", h, self.CLOCK_SM),
                "sm_clock_max": self._uint("nvmlDeviceGetMaxClockInfo", h, self.CLOCK_SM),
                "mem_clock": self._uint("nvmlDeviceGetClockInfo", h, self.CLOCK_MEM),
                "temp_slowdown": self._uint("nvmlDeviceGetTemperatureThreshold", h, self.THRESHOLD_SLOWDOWN),
                "temp_shutdown": self._uint("nvmlDeviceGetTemperatureThreshold", h, self.THRESHOLD_SHUTDOWN),
                "pstate": self._uint("nvmlDeviceGetPerformanceState", h),
                "reasons": self._reasons(h),
            })
        return out


def _bits(mask, names):
    return [name for bit, name in names.items() if mask & bit]


def _cpu_times():
    with open("/proc/stat") as f:
        parts = [int(x) for x in f.readline().split()[1:]]
    idle = parts[3] + (parts[4] if len(parts) > 4 else 0)
    return sum(parts), idle


def _meminfo():
    info = {}
    with open("/proc/meminfo") as f:
        for line in f:
            key, value = line.split(":", 1)
            info[key] = int(value.split()[0]) * 1024
    return info


def _disks():
    """Whole disks only (no partitions, loop or RAM devices)."""
    names = [n for n in os.listdir("/sys/block") if not n.startswith(("loop", "ram", "zram", "dm-", "sr"))]
    return set(names)


def _disk_sectors(disks):
    read = written = 0
    each = {}
    with open("/proc/diskstats") as f:
        for line in f:
            p = line.split()
            if p[2] in disks:
                read += int(p[5])
                written += int(p[9])
                each[p[2]] = (int(p[5]), int(p[9]))
    _disk_sectors.each = each
    return read, written


def disk_of(path):
    """The whole disk (sda, nvme0n1) that holds `path`, or None."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    major, minor = os.major(st.st_dev), os.minor(st.st_dev)
    link = os.path.realpath(f"/sys/dev/block/{major}:{minor}")
    if not os.path.exists(link):
        return None
    name = os.path.basename(link)
    parent = os.path.basename(os.path.dirname(link))
    return name if os.path.exists(f"/sys/block/{name}") else parent


def cpu_static():
    name, cores, threads = None, set(), 0
    try:
        with open("/proc/cpuinfo") as f:
            physical = core = None
            for line in f:
                if ":" not in line:
                    continue
                key, value = (s.strip() for s in line.split(":", 1))
                if key == "model name" and name is None:
                    name = value
                elif key == "processor":
                    threads += 1
                elif key == "physical id":
                    physical = value
                elif key == "core id":
                    core = value
                    cores.add((physical, core))
    except OSError:
        pass
    return {"cpu_name": name, "cores": len(cores) or None, "threads": threads or None}


def _read(path, default=None):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return default


def _hwmon(name):
    for d in glob.glob("/sys/class/hwmon/hwmon*"):
        if _read(f"{d}/name") == name:
            return d
    return None


class CpuDetail:
    """Per-CPU load, clocks, temperatures and power for the pop-up; cheap enough to read every second."""
    # Board sensors left out of the pop-up: AUXTIN probes with nothing attached read nonsense (127 C, 3 C).
    BOARD_TEMPS = ("SYSTIN", "CPUTIN")

    def __init__(self):
        self.core_of = {}                     # logical CPU -> physical core id
        try:
            with open("/proc/cpuinfo") as f:
                cpu = None
                for line in f:
                    if line.startswith("processor"):
                        cpu = int(line.split(":")[1])
                    elif line.startswith("core id") and cpu is not None:
                        self.core_of[cpu] = int(line.split(":")[1])
        except OSError:
            pass
        self.coretemp = _hwmon("coretemp")
        self.board = _hwmon("nct6798") or next((_hwmon(n) for n in ("nct6799", "nct6796", "nct6795", "it8686")
                                                 if _hwmon(n)), None)
        self.nvme = _hwmon("nvme")
        self.rapl = "/sys/class/powercap/intel-rapl:0/energy_uj"
        self._last_times, self._last_energy = None, None

    def _times(self):
        out = {}
        with open("/proc/stat") as f:
            for line in f:
                if line.startswith("cpu") and line[3].isdigit():
                    parts = line.split()
                    values = [int(x) for x in parts[1:]]
                    out[int(parts[0][3:])] = (sum(values), values[3] + (values[4] if len(values) > 4 else 0))
        return out

    def sample(self, now):
        try:
            times = self._times()
        except OSError:
            return None
        usage = {}
        if self._last_times:
            for cpu, (total, idle) in times.items():
                t0, i0 = self._last_times.get(cpu, (total, idle))
                usage[cpu] = 100.0 * (1 - (idle - i0) / (total - t0)) if total > t0 else None
        self._last_times = times
        temps, package, high, crit = {}, None, None, None
        if self.coretemp:
            for label_file in glob.glob(f"{self.coretemp}/temp*_label"):
                label = _read(label_file, "")
                value = _read(label_file.replace("_label", "_input"))
                if value is None:
                    continue
                celsius = int(value) / 1000
                if label.startswith("Package"):
                    package = celsius
                    high = int(_read(label_file.replace("_label", "_max"), "0")) / 1000 or None
                    crit = int(_read(label_file.replace("_label", "_crit"), "0")) / 1000 or None
                elif label.startswith("Core "):
                    temps[int(label.split()[1])] = celsius
        threads = []
        for cpu in sorted(times):
            khz = _read(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq")
            core = self.core_of.get(cpu)
            threads.append({"cpu": cpu, "core": core, "usage": usage.get(cpu),
                            "mhz": int(khz) / 1000 if khz else None, "temp": temps.get(core)})
        power, power_note = None, None
        energy = _read(self.rapl)
        if energy is None:
            if os.path.exists(self.rapl):
                power_note = ("needs read access to the RAPL energy counter: "
                              "sudo chmod a+r /sys/class/powercap/intel-rapl:0/energy_uj (until reboot)")
        else:
            energy = int(energy)
            if self._last_energy and energy >= self._last_energy[1]:
                power = (energy - self._last_energy[1]) / 1e6 / max(now - self._last_energy[0], 1e-3)
            self._last_energy = (now, energy)
        board, fans = [], []
        if self.board:
            for label_file in sorted(glob.glob(f"{self.board}/temp*_label")):
                label = _read(label_file, "")
                if label in self.BOARD_TEMPS:
                    value = _read(label_file.replace("_label", "_input"))
                    if value is not None:
                        board.append({"name": label, "temp": int(value) / 1000})
            for fan_file in sorted(glob.glob(f"{self.board}/fan*_input"), key=lambda f: int(re.sub(r"\D", "", f.rsplit("/", 1)[1]) or 0)):
                n = re.sub(r"\D", "", fan_file.rsplit("/", 1)[1])
                rpm = _read(fan_file)
                pwm = _read(f"{self.board}/pwm{n}")
                fans.append({"name": f"fan{n}", "rpm": int(rpm) if rpm else None,
                             "power": round(100 * int(pwm) / 255) if pwm else None})
        if self.nvme:
            value = _read(f"{self.nvme}/temp1_input")
            if value is not None:
                board.append({"name": "NVMe", "temp": int(value) / 1000})
        mhz = [t["mhz"] for t in threads if t["mhz"]]
        return {"threads": threads, "package_temp": package, "temp_high": high, "temp_crit": crit,
                "hottest_core": max(temps.values()) if temps else None, "power": power, "power_note": power_note,
                "mhz_max": max(mhz) if mhz else None, "mhz_mean": sum(mhz) / len(mhz) if mhz else None,
                "board": board, "fans": fans}


class Telemetry:
    def __init__(self):
        self.nvml = Nvml()
        try:
            self.disks = _disks()
        except OSError:
            self.disks = set()
        self._last = None
        self._last_each = None
        self.static = cpu_static()
        if self.nvml.names:
            names = sorted(set(self.nvml.names))
            self.static["gpu_name"] = " + ".join(self.nvml.names) if len(names) > 1 else \
                (f"{names[0]} x{len(self.nvml.names)}" if len(self.nvml.names) > 1 else names[0])
        else:
            self.static["gpu_note"] = "NVML not available"
        self.static["psutil"] = True          # disk rates come from /proc here, so the UI shouldn't ask for psutil
        self.cpu_detail = CpuDetail()

    def sample(self):
        """One reading. Off Linux (a test run on Windows) the /proc parts are simply None."""
        now = time.time()
        try:
            total, idle = _cpu_times()
            read, written = _disk_sectors(self.disks)
            mem = _meminfo()
        except OSError:
            return {"cpu": None, "disk_read_mb": None, "disk_write_mb": None, "gpus": []}
        out = {"cpu": None, "disk_read_mb": None, "disk_write_mb": None}
        if self._last:
            t0, total0, idle0, read0, written0 = self._last
            dt = max(now - t0, 1e-3)
            if total > total0:
                out["cpu"] = 100.0 * (1 - (idle - idle0) / (total - total0))
            out["disk_read_mb"] = (read - read0) * 512 / 1048576 / dt
            out["disk_write_mb"] = (written - written0) * 512 / 1048576 / dt
        each = getattr(_disk_sectors, "each", {})
        last_each = self._last_each or {}
        if self._last:
            dt = max(now - self._last[0], 1e-3)
            out["disks"] = {d: {"read_mb": (r - last_each[d][0]) * 512 / 1048576 / dt,
                                "write_mb": (w - last_each[d][1]) * 512 / 1048576 / dt}
                            for d, (r, w) in each.items() if d in last_each}
        self._last_each = each
        self._last = (now, total, idle, read, written)
        out.update(ram_total=mem.get("MemTotal"), ram_used=mem.get("MemTotal", 0) - mem.get("MemAvailable", 0),
                   swap_total=mem.get("SwapTotal"), swap_used=mem.get("SwapTotal", 0) - mem.get("SwapFree", 0))
        detail = self.cpu_detail.sample(now)
        out["cpu_detail"] = detail
        out["cpu_temp"] = detail["package_temp"] if detail else None
        out["cpu_power"] = detail["power"] if detail else None
        gpus = self.nvml.read() if self.nvml.lib else []
        out["gpus"] = gpus

        def values(key):
            return [g[key] for g in gpus if g[key] is not None]

        def total_of(key):
            v = values(key)
            return sum(v) if v else None

        utils, temps = values("util"), values("temp")
        out.update(gpu_util=sum(utils) / len(utils) if utils else None, gpu_mem_used=total_of("mem_used"),
                   gpu_mem_total=total_of("mem_total"), gpu_temp=max(temps) if temps else None,
                   gpu_power=total_of("power"), gpu_power_limit=total_of("power_limit"),
                   gpu_pcie_rx_mb=total_of("pcie_rx_mb"),
                   gpu_pcie_gen=min(values("pcie_gen")) if values("pcie_gen") else None,
                   gpu_pcie_gen_max=max(values("pcie_gen_max")) if values("pcie_gen_max") else None,
                   gpu_pcie_width=max(values("pcie_width")) if values("pcie_width") else None)
        return out
