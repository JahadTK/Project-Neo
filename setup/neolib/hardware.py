"""./neo hardware enable|disable|status: the root helper behind the web page's Hardware tab (server/neo_hardware.py).

enable copies the helper to /usr/local/lib/neo/ (root-owned, so the root service never runs a file a user can edit) and
installs neo-hardware.service. It needs sudo. Nothing changes on the machine until the page changes something.
"""
import json
import os
import shutil
import subprocess
import urllib.request

from . import conf, ui
from .ui import Stop

LIB = "/usr/local/lib/neo"
UNIT = "neo-hardware.service"
UNIT_FILE = f"/etc/systemd/system/{UNIT}"
PORT = 18089
SETTINGS = "/etc/neo/hardware.json"
BEFORE = "/etc/neo/hardware-before.json"  # the machine as it was when the helper first started

SERVICE = """[Unit]
Description=Project Neo hardware helper: processor, card and fan settings for the web page's Hardware tab
After=nvidia-persistenced.service systemd-modules-load.service

[Service]
Type=simple
ExecStart=/usr/bin/python3 {lib}/neo_hardware.py{extra}
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
"""


def answering():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/state", timeout=1) as r:
            return r.status == 200
    except Exception:  # noqa
        return False


def others():
    """Other tools that set the same things (they would fight over the fans and clocks)."""
    found = []
    for unit in ("fancontrol.service", "coolercontrold.service", "nvidia-powerd.service"):
        try:
            r = subprocess.run(["systemctl", "is-active", unit], capture_output=True, text=True)
        except OSError:  # no systemd here
            return found
        if r.stdout.strip() == "active":
            found.append(unit)
    return found


def enable(dry_run=False):
    if os.geteuid() != 0:
        raise Stop("This installs a helper that runs as the administrator.", "Run it with sudo:  sudo ./neo hardware enable")
    clash = [u for u in others() if u != "nvidia-powerd.service"]
    if clash and not dry_run:
        ui.say("These already set hardware on this computer and would fight with the helper over fans and clocks: " + ", ".join(clash))
        if not ui.yes("Install it anyway? (or run with --dry-run to try the page without changing anything)", False):
            return 1
    os.makedirs(LIB, mode=0o755, exist_ok=True)
    src = os.path.join(conf.ROOT, "server", "neo_hardware.py")
    shutil.copyfile(src, f"{LIB}/neo_hardware.py")
    os.chmod(f"{LIB}/neo_hardware.py", 0o755)
    with open(UNIT_FILE, "w") as f:
        f.write(SERVICE.format(lib=LIB, extra=" --dry-run" if dry_run else ""))
    for cmd in (["systemctl", "daemon-reload"], ["systemctl", "enable", UNIT], ["systemctl", "restart", UNIT]):
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            raise Stop(f"{' '.join(cmd)} failed: {r.stderr.strip()}")
    for _ in range(20):
        if answering():
            break
        subprocess.run(["sleep", "0.5"])
    ui.ok("The hardware helper is installed" + (" (dry run: it changes nothing)" if dry_run else "") +
          ". The web page shows a Hardware tab; nothing changes until you change it there.")
    ui.say("It applies saved settings at boot only if you tick that on the page. To remove it:  sudo ./neo hardware disable")
    return 0


def boot_off(path=None):
    """Saved settings stay, but none of them applies at boot any more: apply_at_boot is set false in the file and in its
    .bak (the helper's copy of the save before), so a helper enabled again later starts by changing nothing. Returns the
    files changed. A file that is not valid JSON is removed, since what it would do cannot be known."""
    path, changed = path or SETTINGS, []
    for p in (path, path + ".bak", path + ".tmp"):
        if not os.path.exists(p):
            continue
        try:
            with open(p, encoding="utf-8") as f:
                s = json.load(f)
            if not isinstance(s, dict):
                raise ValueError("not an object")
        except (OSError, ValueError):
            os.remove(p)
            changed.append(p)
            continue
        if s.get("apply_at_boot") is not False:
            s["apply_at_boot"] = False
            tmp = p + ".off"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(s, f, indent=2)
            os.replace(tmp, p)
            changed.append(p)
    return changed


def disable():
    if os.geteuid() != 0:
        raise Stop("Removing the helper needs the administrator.", "Run it with sudo:  sudo ./neo hardware disable")
    for cmd in (["systemctl", "disable", "--now", UNIT],):
        subprocess.run(cmd, capture_output=True, text=True)
    # the helper put the machine back as it was when it stopped; next time it starts from the machine as it is then
    for p in (UNIT_FILE, f"{LIB}/neo_hardware.py", BEFORE):
        if os.path.exists(p):
            os.remove(p)
    subprocess.run(["systemctl", "daemon-reload"], capture_output=True)
    boot_off()
    ui.ok("The hardware helper is removed; fans, clocks, power limits and the processor's settings are as they were before it.")
    if os.path.exists(SETTINGS):
        ui.say(f"Saved settings stay in {SETTINGS}, with \"apply at boot\" off: nothing of them is applied, also if the helper is "
               "enabled again, until you tick it on the page.")
    return 0


def status():
    on = answering()
    ui.say(f"Hardware helper: {'running' if on else 'not running'}" + ("" if on else "  (sudo ./neo hardware enable)"))
    clash = others()
    if clash:
        ui.say("Also setting hardware here: " + ", ".join(clash))
    return 0
