"""./neo hardware enable|disable|status: the root helper behind the web page's Hardware tab (server/neo_hardware.py).

enable copies the helper to /usr/local/lib/neo/ (root-owned, so the root service never runs a file a user can edit) and
installs neo-hardware.service. It needs sudo. Nothing changes on the machine until the page changes something.
"""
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


def disable():
    if os.geteuid() != 0:
        raise Stop("Removing the helper needs the administrator.", "Run it with sudo:  sudo ./neo hardware disable")
    for cmd in (["systemctl", "disable", "--now", UNIT],):
        subprocess.run(cmd, capture_output=True, text=True)
    for p in (UNIT_FILE, f"{LIB}/neo_hardware.py"):
        if os.path.exists(p):
            os.remove(p)
    subprocess.run(["systemctl", "daemon-reload"], capture_output=True)
    ui.ok("The hardware helper is removed; the fans went back to the board and the cards to stock clocks. "
          "Saved settings stay in /etc/neo/hardware.json.")
    return 0


def status():
    on = answering()
    ui.say(f"Hardware helper: {'running' if on else 'not running'}" + ("" if on else "  (sudo ./neo hardware enable)"))
    clash = others()
    if clash:
        ui.say("Also setting hardware here: " + ", ".join(clash))
    return 0
