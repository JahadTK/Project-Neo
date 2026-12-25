"""What this computer has: cards, driver, memory, drives, distribution. Reads only; changes nothing."""
import glob
import os
import re
import shutil
import socket
import subprocess

P100 = {"15f8": "Tesla P100-PCIE-16GB", "15f9": "Tesla P100-SXM2-16GB", "15f7": "Tesla P100-PCIE-12GB"}
DRIVER_MIN, DRIVER_LAST = 525, 580  # CUDA 12.x needs 525 or newer; 580 is the last branch with Pascal cards
# MiB of VRAM a server takes, by context, at its smallest prompt batch (512)
VRAM_MIN = {65536: 15500, 98304: 15920}
VRAM_MIN_SMALL = 11600  # the same for a 12 GB P100, which takes what there is and streams the other experts
TEST_VRAM = [int(x or 0) for x in (os.environ.get("NEO_TEST_VRAM") or "").split(",")]  # tests: the cards have only so many MiB (engine/src/mem.cpp)


def vram_min(x):
    """MiB that must be free on card x (of smi) to start."""
    return VRAM_MIN_SMALL if x["small"] else VRAM_MIN[65536]


_SMALL = _KNOWN = None


def known():
    """The cards of this computer as nvidia-smi listed them the first time (asked once: cards do not change while a program runs)."""
    global _KNOWN
    if _KNOWN is None:
        _KNOWN = smi()[0]
    return _KNOWN


def small_cards():
    """The numbers of the 12 GB P100s here (asked once: cards do not change while a program runs)."""
    global _SMALL
    if _SMALL is None:
        _SMALL = frozenset(x["index"] for x in smi()[0] if x["small"])
    return _SMALL


def run(cmd, timeout=30, **kw):
    """(exit code, stdout, stderr); exit code 127 if the program is missing."""
    try:
        r = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           timeout=timeout, **kw)
        return r.returncode, r.stdout.decode("utf-8", "replace"), r.stderr.decode("utf-8", "replace")
    except FileNotFoundError:
        return 127, "", "not found"
    except PermissionError:
        return 126, "", "permission denied"
    except subprocess.TimeoutExpired:
        return 124, "", "timed out"


def read(path, default=""):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read().strip()
    except OSError:
        return default


def distro():
    d = dict(re.findall(r'^([A-Z_]+)="?(.*?)"?$', read("/etc/os-release"), re.M))
    ids = [d.get("ID", "")] + d.get("ID_LIKE", "").split()
    fam = next((f for f, names in (("fedora", ("fedora", "rhel", "centos")), ("arch", ("arch",)), ("suse", ("suse", "opensuse")),
                                   ("ubuntu", ("ubuntu",)), ("debian", ("debian",))) if any(n in ids for n in names)), "other")
    return {"name": d.get("PRETTY_NAME", "unknown Linux"), "id": d.get("ID", ""), "version": d.get("VERSION_ID", ""),
            "family": fam}


def install_hint(apt, dnf=None, pacman=None, zypper=None):
    """The exact command for this distribution (never run by neo)."""
    fam = distro()["family"]
    if fam in ("ubuntu", "debian"):
        return f"sudo apt-get install -y {apt}"
    if fam == "fedora":
        return f"sudo dnf install -y {dnf or apt}"
    if fam == "arch":
        return f"sudo pacman -S {pacman or dnf or apt}"
    if fam == "suse":
        return f"sudo zypper install {zypper or dnf or apt}"
    return f"install {apt} with your distribution's package manager"


def driver_hint():
    d = distro()
    if d["family"] == "ubuntu":
        return ["sudo apt-get install -y nvidia-driver-580-server      (not a package ending in -open)", "then restart the computer"]
    if d["family"] == "debian":
        return ["Debian: add 'contrib non-free non-free-firmware' to your package sources, then",
                "sudo apt-get update && sudo apt-get install -y nvidia-driver", "then restart the computer"]
    if d["id"] == "fedora":
        return ["Fedora: enable RPM Fusion (https://rpmfusion.org/Configuration), then",
                "sudo dnf install akmod-nvidia-580xx xorg-x11-drv-nvidia-580xx-cuda",
                "wait until the module is built (a few minutes), then restart the computer"]
    if d["family"] == "arch":
        return ["Arch: install nvidia-580xx-dkms and nvidia-580xx-utils from the AUR, then restart the computer"]
    return ["Install NVIDIA's data center driver, branch 580, proprietary kernel module:",
            "https://docs.nvidia.com/datacenter/tesla/driver-installation-guide/", "then restart the computer"]


def pci_cards():
    """NVIDIA cards on the PCI bus, whether or not a driver runs: [{id, p100, driver, bus}]."""
    out = []
    for d in sorted(glob.glob("/sys/bus/pci/devices/*")):
        if read(d + "/vendor") != "0x10de" or not read(d + "/class").startswith("0x03"):
            continue
        dev = read(d + "/device")[2:].lower()
        drv = os.path.basename(os.path.realpath(d + "/driver")) if os.path.exists(d + "/driver") else ""
        out.append({"id": dev, "p100": dev in P100, "driver": drv, "bus": os.path.basename(d)})
    return out


def smi():
    """(cards, error). Cards as nvidia-smi sees them, in PCI order, which is also the numbering neo uses."""
    q = ["index", "name", "memory.total", "memory.free", "memory.used", "driver_version", "pcie.link.width.current",
         "pcie.link.width.max", "pcie.link.gen.max", "pci.bus_id", "pci.device_id", "uuid"]
    exe = shutil.which("nvidia-smi") or "/usr/bin/nvidia-smi"
    rc, out, err = run([exe, "--query-gpu=" + ",".join(q), "--format=csv,noheader,nounits"])
    if rc:
        return [], "missing" if rc == 127 else (out + " " + err).strip()
    cards = []
    for line in out.splitlines():
        v = [x.strip() for x in line.split(",")]
        if len(v) != len(q):
            continue
        num = lambda x: int(float(x)) if re.fullmatch(r"[\d.]+", x) else 0
        c = {"index": num(v[0]), "name": v[1], "total": num(v[2]), "free": num(v[3]), "used": num(v[4]), "driver": v[5],
             "width": num(v[6]), "width_max": num(v[7]), "gen": num(v[8]), "bus": v[9], "dev": v[10][2:6].lower(), "uuid": v[11]}
        lim = TEST_VRAM[0] if len(TEST_VRAM) == 1 else TEST_VRAM[c["index"]] if c["index"] < len(TEST_VRAM) else 0
        if 0 < lim < c["total"]:
            c.update(total=lim, free=max(0, lim - (c["total"] - c["free"])))
        c["p100"] = c["dev"] in P100 or "P100" in c["name"]
        c["small"] = c["p100"] and 0 < c["total"] < 15000  # the 12 GB card: it holds a part of the experts (engine/src/experts.h)
        cards.append(c)
    return cards, ""


def users(card):
    """Programs holding memory on a card: [(pid, program name, MiB)]."""
    rc, out, _ = run([shutil.which("nvidia-smi") or "nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                      "--format=csv,noheader,nounits"])
    res = []
    for line in out.splitlines() if rc == 0 else []:
        v = [x.strip() for x in line.split(",")]
        if len(v) == 4 and v[0] == card["uuid"]:
            res.append((int(v[1]), "a program" if v[2].startswith("[") else os.path.basename(v[2]), int(v[3]) if v[3].isdigit() else 0))
    return res


def open_module():
    v = read("/proc/driver/nvidia/version")
    return "Open Kernel Module" in v


def cpu():
    info = read("/proc/cpuinfo")
    m = re.search(r"model name\s*:\s*(.*)", info)
    flags = set((re.search(r"^flags\s*:\s*(.*)", info, re.M) or [None, ""])[1].split())
    return {"name": m.group(1) if m else "unknown", "cores": os.cpu_count() or 1, "avx2": "avx2" in flags}


def ram():
    m = {k: int(v) * 1024 for k, v in re.findall(r"^(\w+):\s+(\d+) kB", read("/proc/meminfo"), re.M)}
    return m.get("MemTotal", 0), m.get("MemAvailable", 0)


def existing(path):
    """The path, or its nearest parent that exists."""
    path = os.path.abspath(path)
    while not os.path.exists(path):
        path = os.path.dirname(path)
    return path


def unescape(mount_point):
    """/proc/self/mountinfo writes spaces and tabs in octal."""
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), mount_point)


def drive(path):
    """{free, total, fs, kind}; kind is 'NVMe SSD', 'SSD', 'hard disk', 'network drive' or 'unknown drive'."""
    path = os.path.realpath(existing(path))
    u = shutil.disk_usage(path)
    best = ("", "", "")
    for line in read("/proc/self/mountinfo").splitlines():
        a, _, b = line.partition(" - ")
        a, b = a.split(), b.split()
        if len(a) < 5 or len(b) < 2:
            continue
        mp = unescape(a[4])
        if (path == mp or path.startswith(mp.rstrip("/") + "/")) and len(mp) >= len(best[0]):
            best = (mp, b[0], b[1])
    _, fs, src = best
    kind = "unknown drive"
    if fs.startswith(("nfs", "cifs", "smb", "fuse.sshfs", "9p")):
        kind = "network drive"
    else:
        names = [os.path.basename(os.path.realpath(src))] if src.startswith("/dev/") else []
        try:
            names.append(os.path.basename(os.path.realpath("/sys/dev/block/%d:%d" % (
                os.major(os.stat(path).st_dev), os.minor(os.stat(path).st_dev)))))
        except OSError:
            pass
        for n in names:
            for _ in range(5):  # a partition or a mapped device: go down to the disk
                sysd = os.path.realpath("/sys/class/block/" + n)
                if not os.path.isdir(sysd):
                    break
                slaves = glob.glob(sysd + "/slaves/*")
                if slaves:
                    n = os.path.basename(slaves[0])
                    continue
                if os.path.exists(sysd + "/partition"):
                    n = os.path.basename(os.path.dirname(sysd))
                    continue
                break
            rot = read(f"/sys/class/block/{n}/queue/rotational")
            if n.startswith("nvme"):
                kind = "NVMe SSD"
            elif rot in ("0", "1"):
                kind = "hard disk" if rot == "1" else "SSD"
            if kind != "unknown drive":
                break
    return {"free": u.free, "total": u.total, "fs": fs, "kind": kind}


def port_free(host, port):
    fam = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(fam, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, int(port)))
            return True, ""
        except OSError as e:
            return False, e.strerror or str(e)


def port_holder(port):
    """(pid, name) of this user's process that listens on the port, or None."""
    inodes = set()
    for f in ("/proc/net/tcp", "/proc/net/tcp6"):
        for line in read(f).splitlines()[1:]:
            v = line.split()
            if len(v) > 9 and v[3] == "0A" and int(v[1].rsplit(":", 1)[1], 16) == int(port):
                inodes.add(f"socket:[{v[9]}]")
    for fd in glob.glob("/proc/[0-9]*/fd/*") if inodes else []:
        try:
            if os.readlink(fd) in inodes:
                pid = int(fd.split("/")[2])
                return pid, read(f"/proc/{pid}/comm", "?")
        except OSError:
            pass
    return None
