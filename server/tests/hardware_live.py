#!/usr/bin/env python3
"""The Hardware tab's helper (server/neo_hardware.py), tested on a real machine: every control changed, checked with
nvidia-smi and sysfs, saved for boot, and everything back as it was after disable.

    sudo python3 server/tests/hardware_live.py            the live test: installs the helper (./neo hardware enable),
                                                          changes the machine, and removes the helper at the end
    python3 server/tests/hardware_live.py --dry           no sudo, nothing changes: a helper in --dry-run on another port
                                                          with its own settings file; checks the API, the checks of
                                                          bad values, that what it would do is reported, and that the
                                                          machine is exactly as before

The live test needs: root, a P100 (or any NVIDIA card nvidia-smi can set), no other program setting fans or clocks
(fancontrol, CoolerControl, a vendor tool, scripts), and nothing running on the cards (the clocks are changed). The fan
part needs a board with an nct67xx chip (the nct6775 module loaded); the processor parts need intel_pstate or cpufreq boost,
and Intel RAPL for the power limit. Missing parts are skipped and listed.

Every check prints PASS, FAIL or SKIP; the exit status is the number of failures. If the test is stopped half-way, run
  sudo ./neo hardware disable
which puts everything back.
"""
import glob
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DRY = "--dry" in sys.argv
PORT = 18189 if DRY else 18089
URL = f"http://127.0.0.1:{PORT}"
fails = skips = 0


def result(ok, name, detail=""):
    global fails, skips
    tag = "SKIP" if ok is None else "PASS" if ok else "FAIL"
    fails += ok is False
    skips += ok is None
    print(f"{tag}  {name}" + (f"   {detail}" if detail else ""), flush=True)


def read(p):
    try:
        with open(p) as f:
            return f.read().strip()
    except OSError:
        return None


def smi_query(fields):
    r = subprocess.run(["nvidia-smi", f"--query-gpu=index,{fields}", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return {p[0]: p[1:] for p in ([x.strip() for x in line.split(",")] for line in r.stdout.strip().splitlines()) if p[0].isdigit()}


def machine():
    """Everything the helper can change, as the machine reports it."""
    fan = next((d for d in glob.glob("/sys/class/hwmon/hwmon*") if (read(f"{d}/name") or "").startswith("nct")), None)
    boost = next((p for p in ("/sys/devices/system/cpu/intel_pstate/no_turbo", "/sys/devices/system/cpu/cpufreq/boost")
                  if os.path.exists(p)), None)
    return {"cards": smi_query("power.limit,clocks.applications.graphics,persistence_mode"),
            "governors": sorted({read(g) for g in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor")}),
            "boost": (boost, read(boost)) if boost else None,
            "pl1": read("/sys/class/powercap/intel-rapl:0/constraint_0_power_limit_uw"),
            "fans": {os.path.basename(p): read(p) for p in sorted(glob.glob(f"{fan}/pwm[0-9]_enable"))} if fan else {},
            "fan_dir": fan}


def call(path, body=None):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode() if body is not None else None,
                                 method="POST" if body is not None else "GET", headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def wait_up(t=20):
    for _ in range(t * 2):
        try:
            return call("/state")[1]
        except OSError:
            time.sleep(0.5)
    raise SystemExit("the helper does not answer")


def settings():
    return call("/state")[1]["live"]


def apply(change, path="/apply"):
    s = settings()
    for part, v in change.items():
        if isinstance(v, dict):
            s[part].update(v)
        else:
            s[part] = v
    return call(path, {"settings": s})


def main():
    if not DRY and os.geteuid() != 0:
        sys.exit("The live test needs root: sudo python3 server/tests/hardware_live.py   (or --dry, which changes nothing)")
    before = machine()
    print("before:", json.dumps({k: v for k, v in before.items() if k != "fan_dir"}), flush=True)
    tmp = tempfile.mkdtemp(prefix="neo-hw-test-")
    helper = None
    # the saved settings as they are before the test (None: no file), put back at the end so no test value stays behind
    saved_files = {}
    for p in ("/etc/neo/hardware.json", "/etc/neo/hardware.json.bak"):
        try:
            with open(p, "rb") as f:
                saved_files[p] = f.read()
        except OSError:
            saved_files[p] = None
    if DRY:
        helper = subprocess.Popen([sys.executable, os.path.join(ROOT, "server", "neo_hardware.py"), "--dry-run", "--port", str(PORT),
                                   "--config", os.path.join(tmp, "hardware.json")], stdout=open(os.path.join(tmp, "helper.log"), "w"),
                                  stderr=subprocess.STDOUT)
    else:
        others = [u for u in ("fancontrol.service", "coolercontrold.service")
                  if subprocess.run(["systemctl", "is-active", u], capture_output=True, text=True).stdout.strip() == "active"]
        if others:
            sys.exit("Other programs set fans or clocks here: " + ", ".join(others) + ". Stop them first, or test elsewhere.")
        busy = [i for i, v in smi_query("utilization.gpu,memory.used").items() if float(v[1]) > 500]
        if busy:
            sys.exit(f"Cards {busy} are in use; the test changes their clocks. Stop what runs on them first.")
        r = subprocess.run([os.path.join(ROOT, "neo"), "hardware", "enable"], input="n\n", capture_output=True, text=True)
        result(r.returncode == 0, "sudo ./neo hardware enable", (r.stdout + r.stderr).strip().splitlines()[-1:])
    st = wait_up()
    result(st["dry_run"] == DRY, "the helper answers", f"dry run {st['dry_run']}, fans {st['headers']}, cards {sorted(st['now']['gpus'])}")
    can, gpus = st["can"], st["now"]["gpus"]

    # ---- bad values are refused, and nothing changes
    for change, what in (({"cpu": {"governor": "turbo-max"}}, "an unknown governor"), ({"cpu": {"pl1_w": 5}}, "a 5 W package limit"),
                         ({"gpu": {"power_limits": {"0": 9999}}}, "a 9999 W card limit"), ({"gpu": {"clock_cap": 1234567}}, "an unknown clock"),
                         ({"safety": {"full_above_c": 20}}, "full speed at 20 °C"), ({"fans": {"99": {"mode": "fixed"}}}, "fan header 99")):
        code, out = apply(change)
        result(code == 400, f"refused: {what}", out.get("error", ""))
    result(machine() == before, "nothing changed after the refused requests")

    # ---- each control
    checks = []  # (name, settings change, check of the machine afterwards or None in a dry run)
    if gpus:
        g0 = sorted(gpus)[0]
        lo, hi = gpus[g0]["min"], gpus[g0]["max"]
        want = int(max(lo, min(hi, (gpus[g0]["limit"] or hi) - 25)))
        checks.append((f"card {g0} power limit {want} W", {"gpu": {"power_limits": {g0: want}}},
                       lambda: abs(float(smi_query("power.limit")[g0][0]) - want) < 1))
        clocks = sorted(set.intersection(*[set(v["clocks"]) for v in gpus.values() if v["clocks"]]) or set(), reverse=True)
        if len(clocks) > 2:
            cap, idle = clocks[2], clocks[-1]
            checks.append((f"clock cap {cap} MHz", {"gpu": {"clock_cap": cap}},
                           lambda: all(float(v[0]) == cap for v in smi_query("clocks.applications.graphics").values())))
            checks.append((f"idle clocks {idle} MHz after 3 s", {"gpu": {"idle_clock": idle}},
                           lambda: time.sleep(6) or all(float(v[0]) == idle for v in smi_query("clocks.applications.graphics").values())))
            checks.append(("idle clocks off, clock cap off", {"gpu": {"idle_clock": None, "clock_cap": None}},
                           lambda: time.sleep(2) or all(v[0] == before["cards"][k][1] for k, v in smi_query("clocks.applications.graphics").items())))
        else:
            result(None, "clock cap and idle clocks", "the cards list fewer than 3 clocks")
        pers = gpus[g0]["persistence"]
        checks.append((f"persistence {'off' if pers else 'on'}", {"gpu": {"persistence": not pers}},
                       lambda: all((v[0] == "Enabled") == (not pers) for v in smi_query("persistence_mode").values())))
    else:
        result(None, "cards", "nvidia-smi lists none")
    if can["boost"]:
        checks.append(("processor boost off", {"cpu": {"turbo": False}},
                       lambda: read(before["boost"][0]) == ("1" if before["boost"][0].endswith("no_turbo") else "0")))
    else:
        result(None, "processor boost", "neither intel_pstate nor cpufreq boost")
    govs = st["now"]["cpu"]["governors"]
    other = next((g for g in ("powersave", "performance", "schedutil") if g in govs and g not in before["governors"]), None)
    if other:
        checks.append((f"governor {other}", {"cpu": {"governor": other}}, lambda: machine()["governors"] == [other]))
    else:
        result(None, "governor", f"no other governor among {govs}")
    if can["pl1"] and st["now"]["cpu"]["pl1_w"]:
        pl1 = max(35, st["now"]["cpu"]["pl1_w"] - 20)
        checks.append((f"package power limit {pl1} W", {"cpu": {"pl1_w": pl1}},
                       lambda: read("/sys/class/powercap/intel-rapl:0/constraint_0_power_limit_uw") == str(pl1 * 1000000)))
    else:
        result(None, "package power limit", "no Intel RAPL")
    if st["headers"]:
        h = str(st["headers"][0])
        pwm = f"{before['fan_dir']}/pwm{h}"
        checks.append((f"fan {h} fixed 70%", {"fans": {h: {"mode": "fixed", "pct": 70}}},
                       lambda: time.sleep(3) or (read(pwm + "_enable") == "1" and abs(int(read(pwm)) - 178) <= 2)))
        checks.append((f"fan {h} curve on the processor", {"fans": {h: {"mode": "curve", "sensor": "cpu", "min_c": 0, "max_c": 110,
                                                                          "points": [40, 50, 60, 70, 80]}}},
                       lambda: time.sleep(5) or (read(pwm + "_enable") == "1" and 100 <= int(read(pwm)) <= 210)))
        checks.append((f"fan {h} full speed above 60 °C (processor or card at {max(v for v in st['now']['sensors'].values() if v) or 0:.0f} °C)",
                       {"safety": {"full_above_c": 60}},
                       lambda: time.sleep(4) or (int(read(pwm)) == 255) == (max(v for v in machine_temps() if v) >= 60)))
        checks.append((f"fan {h} back to the board's curve", {"fans": {h: {"mode": "bios"}}, "safety": {"full_above_c": 85}},
                       lambda: time.sleep(3) or read(pwm + "_enable") == before["fans"].get(f"pwm{h}_enable")))
    else:
        result(None, "fans", "no nct67xx fan chip (modprobe nct6775?)")

    for name, change, verify in checks:
        code, out = apply(change)
        took = code == 200 and not out.get("errors")
        if DRY:
            h0 = (out.get("state") or {}).get("history", [{}])[0]
            result(took and bool(h0.get("done")), f"[dry] {name}: accepted and reported", "; ".join(h0.get("done", []))[:160])
        else:
            result(took and bool(verify()), name, "; ".join(out.get("errors", [])))
    if DRY:
        result(machine() == before, "[dry] the machine is exactly as before every change")

    # ---- saved for boot: a restart of the helper is what a boot does
    code, out = call("/save", {"settings": dict(settings(), apply_at_boot=True)})
    result(code == 200, "save for boot", "/etc/neo/hardware.json" if not DRY else "not written in a dry run")
    if not DRY:
        saved = settings()
        result(os.path.exists("/etc/neo/hardware.json") and json.load(open("/etc/neo/hardware.json"))["apply_at_boot"], "the file holds it")
        subprocess.run(["systemctl", "restart", "neo-hardware.service"], check=False)
        st2 = wait_up()
        result(st2["boot"]["done"] != [] and st2["live"] == saved, "applied again when the helper starts (as at boot)",
               "; ".join(st2["boot"]["done"])[:160])
        if gpus and any(c[0].startswith("card") for c in checks):
            result(abs(float(smi_query("power.limit")[g0][0]) - want) < 1, "the card's power limit after the restart")

    # ---- off, and everything back
    if DRY:
        helper.terminate()
        helper.wait(10)
        log = open(os.path.join(tmp, "helper.log")).read()
        result("stopping: fans to the board" in log, "[dry] stopping reports putting everything back", log.strip().splitlines()[-1][:160])
        result(not os.path.exists(os.path.join(tmp, "hardware.json")) and not os.path.exists(os.path.join(tmp, "hardware-before.json")),
               "[dry] no file written")
    else:
        r = subprocess.run([os.path.join(ROOT, "neo"), "hardware", "disable"], capture_output=True, text=True)
        result(r.returncode == 0, "sudo ./neo hardware disable")
        time.sleep(3)
        left = [p for p in ("/etc/neo/hardware.json", "/etc/neo/hardware.json.bak") if os.path.exists(p)
                and json.load(open(p)).get("apply_at_boot") is not False]
        result(not left, "nothing left that would apply at boot", ", ".join(left))
        # the test's own values out again: the saved file as it was before the test (or none)
        for p, data in saved_files.items():
            if data is None:
                if os.path.exists(p):
                    os.remove(p)
            else:
                with open(p, "wb") as f:
                    f.write(data)
    after = machine()
    for k in ("cards", "governors", "boost", "pl1", "fans"):
        result(after[k] == before[k], f"back as before: {k}", "" if after[k] == before[k] else f"{before[k]} -> {after[k]}")
    print(f"{fails} failed, {skips} skipped", flush=True)
    return fails


def machine_temps():
    st = call("/state")[1] if not DRY else {}
    return [v for k, v in (st.get("now", {}).get("sensors") or {}).items() if k in ("cpu", "gpu_max")] or [0]


if __name__ == "__main__":
    sys.exit(main())
