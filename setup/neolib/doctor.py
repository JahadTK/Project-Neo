"""./neo doctor: checks this computer, changes nothing. The report holds no names, paths, addresses or serial numbers."""
import os
import platform
import sys

from . import conf, engine, models, proc, system as S, ui


def doctor():
    c = conf.load(quiet=True)
    bad = 0

    def fail(msg, todo=None):
        nonlocal bad
        bad += 1
        ui.fail(msg, todo)

    ui.say(f"Project Neo {conf.version()}, a check of this computer. Nothing is changed.")
    ui.say("The report below holds no names, paths or serial numbers, so you can paste it into a GitHub issue.")

    ui.head("System")
    d = S.distro()
    ui.info(f"{d['name']}, kernel {platform.release()}, {'glibc ' + platform.libc_ver()[1] if platform.libc_ver()[0] else 'not glibc'}")
    if platform.libc_ver()[0] != "glibc":
        fail("This Linux does not use glibc (Alpine, for example); the ready-made engine cannot run on it.",
             "Use a glibc distribution such as Ubuntu, Debian or Fedora.")
    ui.ok(f"Python {platform.python_version()}")
    if sys.version_info >= (3, 16):
        ui.warn("This Python is newer than the ones Project Neo was tested with (3.9 to 3.15).")
    cpu = S.cpu()
    ui.info(f"{cpu['name']}, {cpu['cores']} threads, AVX2: {'yes' if cpu['avx2'] else 'no'} (not needed)")
    total, _ = S.ram()
    gb = total / 2**30
    d = conf.view(c) if c else None
    place, why = models.table_place(d or {"ngram": "auto"})
    size = f"{models.SIZE[models.variant_of(d).table] / 1e9:.0f} GB"
    if gb < 7:
        ui.warn(f"{gb:.0f} GB of memory is less than Project Neo is meant for: 8 GB is the minimum, 16 GB or more is better.")
    elif place == "ram":
        ui.ok(f"{gb:.0f} GB of memory: the {size} n-gram table is kept in memory ({why})")
    else:
        ui.ok(f"{gb:.0f} GB of memory: the {size} n-gram table is read from the drive ({why}). On an SSD that costs little speed.")

    ui.head("Cards")
    pci, (cards, err) = S.pci_cards(), S.smi()
    p100 = [x for x in cards if x["p100"]]
    if cards:
        drv = cards[0]["driver"]
        major = int(drv.split(".")[0])
        if major < S.DRIVER_MIN:
            fail(f"NVIDIA driver {drv} is too old; CUDA 12 needs {S.DRIVER_MIN} or newer.", S.driver_hint())
        elif major > S.DRIVER_LAST and not p100:
            fail(f"NVIDIA driver {drv} no longer supports the P100. {S.DRIVER_LAST} is the last branch that does.",
                 ["Install the 580 branch instead:"] + S.driver_hint())
        else:
            ui.ok(f"NVIDIA driver {drv} ({S.DRIVER_MIN} to {S.DRIVER_LAST} work)")
    else:
        driver_problem(pci, err, fail)
    for x in cards:
        label = f"card {x['index']}: {x['name']}"
        if not x["p100"]:
            ui.info(f"{label}: not a P100, not used by Project Neo")
            continue
        if x["small"]:
            ui.ok(f"{label}, {x['total']} MiB: the 12 GB model. It holds a part of the experts, the others are sent from system memory")
            ex = models.EXPERTS.get(models.variant_of(c).key, models.EXPERTS_ELSE)
            if total < ex + 4e9:
                fail(f"That needs {ex / 1e9:.1f} GB of system memory that stays reserved, about {(ex + 4e9) / 2**30:.0f} GB with the rest; this computer has {gb:.0f}.")
        else:
            ui.ok(f"{label}, {x['total']} MiB, {x['free']} MiB free")
        if x["width_max"] and x["width"] and x["width"] < 8:
            ui.warn(f"card {x['index']} is connected with only {x['width']} PCIe lanes (of {x['width_max']}).",
                    "Loading the model takes longer. Try another slot if you have one.")
        else:
            ui.info(f"card {x['index']}: PCIe x{x['width']} (the card can do x{x['width_max']})")
        mine = proc.ours(c) if c else {}
        for pid, name, mib in S.users(x):
            who = "this Project Neo server" if pid in mine else f"another program ({name})"
            ui.info(f"card {x['index']}: {who} holds {mib} MiB")
        if x["free"] < S.vram_min(x) and not any(pid in mine for pid, _, _ in S.users(x)):
            ui.warn(f"card {x['index']} is in use: Project Neo needs about {S.vram_min(x)} MiB free, so nearly all of it.",
                    ["Close the program that holds it, or choose another card.",
                     "A desktop should run on another card or the processor's own graphics."])
    if pci and not any(x["p100"] for x in pci) and not p100:
        fail("No Tesla P100 found. The NVIDIA cards here are other models.",
             "Project Neo is written for the P100 only; no other card works.")
    elif cards and not p100 and any(x["p100"] for x in pci):
        fail("There is a P100 in this computer, but the driver does not see it.",
             ["Look at the driver's messages:  sudo dmesg | grep -i nvrm",
              "The usual causes: the BIOS setting 'Above 4G Decoding' is off, or the power cable is missing."])
    usable = [x["index"] for x in p100]
    for m, g in conf.loaded(c) if c else ():
        missing = [x for x in conf.gpus({"gpus": g}) if x not in usable]
        if missing:
            fail(f"{m} is loaded on {g} at the start, but card {', '.join(map(str, missing))} cannot be used.", [f"The usable P100s here: {', '.join(map(str, usable)) or 'none'}", f"Load it elsewhere:  ./neo load {m} CARDS"])
        else:
            ui.ok(f"{m} on {'cards' if len(g) > 1 else 'card'} {g}" + (": they work as one, each with half of the model" if "+" in g else ": each has the whole model, and conversations can move between them" if "," in g else ""))

    ui.head("Models")
    f, miss, both = {}, [], []
    for x in [conf.view(c, m) for m in conf.there(c)] if c else []:
        f.update(models.files(x))
        both += [n for n in models.both(x) if n not in both]
        miss += [n for n in models.status(x)["missing"] if n not in miss]
        ui.info(f"{x['variant']}: {models.variant_of(x).title}")
    if not both:
        both = miss = list(models.BOTH)
    spots = {}
    for n in both:
        p = f.get(n) or os.path.join(conf.HOME, "models", n)
        d = S.drive(p)
        spots.setdefault((os.stat(S.existing(p)).st_dev, d["kind"], d["fs"], d["free"]), []).append(n)
        if f and n not in miss:
            ui.ok(f"{models.NAME[n]} is there" + ("" if models.verified(p, n) else " (size right, contents not checked yet)"))
    if c and c.get("images") == "on":
        pj = models.projector(conf.view(c))
        if pj:
            ui.ok(f"image input is on; {models.NAME[models.PROJECTOR]} is there" + ("" if models.verified(pj, models.PROJECTOR) else
                                                                                   " (size right, contents not checked yet)"))
        else:
            fail(f"Image input is on, but {models.NAME[models.PROJECTOR]} ({models.PROJECTOR}) is missing.",
                 ["To get it:      ./neo config images on", "To go without:  ./neo config images off"])
    elif c:
        ui.info("image input is off; ./neo config images on adds it (a 0.9 GB download)")
    kind = "unknown drive"
    for (_, k, fs, free), names in spots.items():
        kind = k if k in ("hard disk", "network drive") else kind
        need = sum(models.SIZE[n] for n in names if n in miss)
        line = f"{' and '.join(models.NAME[n] for n in names)}: {k} ({fs or 'unknown file system'}), {ui.size(free)} free"
        if need and free < need + models.MARGIN:
            fail(f"{line}; {ui.size(need + models.MARGIN)} are needed.", "Choose another folder:  ./neo setup --models DIR")
        elif need:
            ui.info(f"{line}; {ui.size(need)} to download, unless setup finds a copy")
        else:
            ui.info(line)
    if kind in ("hard disk", "network drive"):
        if place == "drive":
            ui.warn(f"The models are on a {kind}, and the n-gram table is read from there: that is far too slow (several reads for every token).",
                    "Put at least the n-gram table on an SSD:  ./neo setup --ngram DIR")
        else:
            ui.warn(f"The models are on a {kind}: loading takes minutes.", "An SSD is better.")

    ui.head("Software")
    if c is None:
        ui.info("not set up yet")
        ui.info("No compiler and no CUDA toolkit are needed: setup downloads the ready-made engine.")
    else:
        e = engine.find()
        if e:
            ui.ok(f"engine: {e['kind']}")
        else:
            fail("The engine for this version is missing.", "Run ./neo setup")
        ui.ok("Python packages") if engine.venv_ok() else fail("The Python packages are missing.", "Run ./neo setup")
        w = proc.workers()
        if w:
            ui.ok("the server is running")
        else:
            free, why = S.port_free(c["host"], c["port"])
            if free:
                ui.ok(f"port {c['port']} is free")
            else:
                fail(f"Port {c['port']} cannot be used: {why}.", "Choose another:  ./neo config port 8095")

    ui.say()
    if bad:
        ui.say(f"{bad} problem{'s' if bad > 1 else ''} to fix first (FAIL above).")
    elif c is None:
        ui.say("Ready. Next:  ./neo setup")
    else:
        ui.say("No problems found.")
    return 1 if bad else 0


def driver_problem(pci, err, fail):
    """nvidia-smi gave no cards: say why, as exactly as can be told."""
    mine = [x for x in pci if x["p100"]]
    if not pci:
        return fail("No NVIDIA card found in this computer.",
                    ["Project Neo needs a Tesla P100 (16 or 12 GB). If one is installed:",
                     "- check that it sits firmly in the slot and has its power cable (an 8-pin CPU type, not PCIe type)",
                     "- turn on 'Above 4G Decoding' in the BIOS; without it many computers do not show the card",
                     "- in a virtual machine or a container, the card has to be passed through"])
    if not mine:
        return None
    n = f"{len(mine)} Tesla P100{'s' if len(mine) > 1 else ''} found, but "
    loaded = S.read("/sys/module/nvidia/version")
    if S.open_module():
        return fail(n + "the open NVIDIA kernel module is installed. It does not support the P100.",
                    ["Install the proprietary one (remove the packages ending in -open):"] + S.driver_hint())
    if loaded and int(loaded.split(".")[0]) > S.DRIVER_LAST:
        return fail(n + f"driver {loaded} no longer supports it. {S.DRIVER_LAST} is the last branch that does.",
                    ["Install the 580 branch instead:"] + S.driver_hint())
    if any(x["driver"] == "nouveau" for x in mine):
        return fail(n + "it runs on nouveau, the free driver, which has no CUDA.", S.driver_hint())
    if err == "missing" and not loaded:
        return fail(n + "the NVIDIA driver is not installed.", S.driver_hint())
    if "version mismatch" in err:
        return fail(n + "the driver was updated and the old one is still running.", "Restart the computer.")
    if not loaded:
        return fail(n + "the NVIDIA driver is not running.",
                    ["If you just installed it, restart the computer.",
                     "With Secure Boot on, the module must be signed (or turn Secure Boot off).",
                     "See why:  sudo dmesg | grep -i nvidia"])
    if err == "missing":
        return fail(n + "nvidia-smi is missing, although the driver is running.",
                    ["Install the driver's command line tools (the package is usually called nvidia-utils, with the driver's version).",
                     "In a container, pass the card through, for example with Docker:  --gpus all"])
    return fail(n + "the driver does not see it.",
                ["Look at the driver's messages:  sudo dmesg | grep -i nvrm",
                 "The usual causes: the BIOS setting 'Above 4G Decoding' is off, or the power cable is missing."])
