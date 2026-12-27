"""Silent losses: things that hold a PC back with local models without any error message.

Read-only. Nothing on the machine is changed: every fix is an instruction for the person to
apply. A value that cannot be read is said to be unreadable, never guessed, and no speed gain
is announced: measure before and after (``wtl doctor --measure``).

:func:`collect` reads the machine, :func:`judge` turns what was read into findings.
"""

from __future__ import annotations

import ctypes
import glob
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from .config import get_config_dir
from .setups import REPO_URL

# Oldest NVIDIA drivers that can run programs built for CUDA 12, as LM Studio and llama.cpp ship.
CUDA12_DRIVER = {"Windows": (527, 41), "Linux": (525, 60, 13)}
CUDA12_SOURCE = "https://docs.nvidia.com/cuda/archive/12.0.0/cuda-toolkit-release-notes/index.html"
_POWER_SAVER = "a1841308-3541-4fab-bc81-f71556f20b4a"  # Windows' own power saving plan.
NOT_CHECKED = "temperature throttling under a long load, NPU drivers, Resizable BAR on AMD and Intel cards"
TITLES = {
    "ram-speed": "Memory speed",
    "ram-channels": "Memory channels",
    "pcie-width": "Graphics card slot",
    "gpu-driver": "Graphics driver",
    "gpu-power": "Graphics card power limit",
    "llama-cpu-only": "llama.cpp build",
    "lmstudio-cpu-only": "LM Studio engine",
    "on-battery": "Power source",
    "power-saver": "Power plan",
    "shared-memory": "Memory given to the graphics part",
    "model-disk": "Drive holding the models",
    "resizable-bar": "Resizable BAR",
}
SYSTEMS = {"Windows": "Windows", "Linux": "Linux", "Darwin": "macOS"}
_RAM_MATTERS = "Models that do not fit on the graphics card, and running on the processor. A model fully on the card is not affected."


@dataclass(slots=True)
class Finding:
    id: str
    state: str  # "loss", "ok", "info" or "unknown"
    found: str  # What was read.
    matters: str = ""  # What part of running a model it touches.
    fix: str = ""  # What the person can do about it.
    source: str = ""

    @property
    def title(self) -> str:
        return TITLES[self.id]

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "title": self.title}


# --------------------------------------------------------------------------- memory


def rated_speed(part: str) -> int | None:
    """The speed a memory module is sold for, when its maker writes it in the part number."""
    part = part.strip().upper()
    if found := re.match(r"CM[A-Z]{1,2}\d+GX[345]M\d[A-Z](\d{4})[A-Z]?C\d", part):  # Corsair
        return int(found.group(1))
    if found := re.match(r"F[345]-(\d{4})[CJ]\d", part):  # G.Skill
        return int(found.group(1))
    if found := re.match(r"(?:KF|HX)[345](\d{2})C", part):  # Kingston FURY and HyperX
        return int(found.group(1)) * 100
    if found := re.match(r"(?:BL|CP)\d+G(\d{2})C\d", part):  # Crucial Ballistix and Pro
        return int(found.group(1)) * 100
    return None


def even_split(sizes: list[float]) -> tuple[list[float], list[float]] | None:
    """The modules shared between two channels of two slots with the same total on each."""
    for count in range(1, len(sizes)):
        for chosen in combinations(range(len(sizes)), count):
            first = [sizes[i] for i in chosen]
            second = [size for i, size in enumerate(sizes) if i not in chosen]
            if len(first) <= 2 and len(second) <= 2 and abs(sum(first) - sum(second)) < 0.5:
                return sorted(first), sorted(second)
    return None


def _ram_findings(sticks: list[dict[str, Any]] | None, soldered: bool) -> list[Finding]:
    if soldered:
        return []
    if not sticks:
        how = "Run `sudo dmidecode -t memory` to read them." if sys.platform.startswith("linux") else ""
        return [Finding("ram-speed", "unknown", "The memory modules cannot be read without more rights.", _RAM_MATTERS, how)]

    out = []
    running = min(s["running"] for s in sticks if s.get("running")) if any(s.get("running") for s in sticks) else 0
    sold = [(s["part"], max(rated_speed(s["part"]) or 0, s.get("rated") or 0)) for s in sticks]
    faster = sorted({f"{part} is sold for {speed} MT/s" for part, speed in sold if running and speed >= running * 1.05})
    unread = sorted({s["part"] or "unnamed module" for s in sticks if rated_speed(s["part"]) is None and (s.get("rated") or 0) <= running})
    if faster:
        note = f" The rated speed of {', '.join(unread)} cannot be read; the slowest module can hold the others back." if unread else ""
        out.append(Finding(
            "ram-speed", "loss", f"{', '.join(faster)}, but the memory runs at {running} MT/s.{note}", _RAM_MATTERS,
            "In the BIOS, turn on the memory profile (XMP on Intel boards, EXPO or DOCP on AMD boards), save and restart. "
            "If the PC does not start, reset the BIOS. Mixed modules may refuse the faster speed.",
        ))
    elif unread or not running:
        out.append(Finding(
            "ram-speed", "unknown",
            f"The memory runs at {running or '?'} MT/s. What {', '.join(unread) or 'the modules'} can do is not in the part number.",
            _RAM_MATTERS, "Compare with the box or the maker's page.",
        ))
    else:
        out.append(Finding("ram-speed", "ok", f"The memory runs at {running} MT/s, its rated speed."))

    sizes = [round(s["gib"]) for s in sticks]
    channels: dict[str, list[int]] = {}
    for stick, size in zip(sticks, sizes):
        channel = re.search(r"CHANNEL\s*(\w)", str(stick.get("channel") or ""), re.IGNORECASE)
        if channel:
            channels.setdefault(channel.group(1).upper(), []).append(size)
    if len(sticks) == 1:
        out.append(Finding(
            "ram-channels", "loss", f"One memory module of {sizes[0]} GiB: a single channel is in use.", _RAM_MATTERS,
            "Add a second module of the same size in the slot the board's manual names for two channels.",
        ))
    elif len(channels) == 2:
        (a, first), (b, second) = sorted(channels.items())
        held = lambda sizes_: f"{sum(sizes_)} GiB" + (f" ({' + '.join(map(str, sizes_))})" if len(sizes_) > 1 else "")  # noqa: E731
        found = f"Channel {a} holds {held(first)}, channel {b} {held(second)}."
        if sum(first) == sum(second):
            out.append(Finding("ram-channels", "ok", found))
        else:
            split = even_split(sizes)
            fix = (f"Your modules can be shared evenly: {' + '.join(map(str, split[0]))} GiB in one channel and "
                   f"{' + '.join(map(str, split[1]))} GiB in the other. Switch the PC off before moving a module; "
                   "the board's manual says which slots belong to which channel." if split else
                   "Give both channels the same total, for example with a matched pair of modules.")
            out.append(Finding("ram-channels", "loss", f"{found} Only the matched part runs on both channels.", _RAM_MATTERS, fix))
    else:
        out.append(Finding("ram-channels", "unknown", "Which channel each module sits in cannot be read.", _RAM_MATTERS))
    return out


# --------------------------------------------------------------------------- drives


def duration(gib: float, mbs: float) -> str:
    """How long reading ``gib`` takes at ``mbs`` million bytes a second."""
    seconds = gib * 1024**3 / (mbs * 1e6)
    if seconds < 1:
        return "under a second"
    if seconds < 90:
        return f"about {seconds:.0f} s"
    return "about {} min {:02d} s".format(*divmod(round(seconds), 60))


def _disk_findings(disks: list[dict[str, Any]], system: dict[str, Any] | None) -> list[Finding]:
    fast = [d for d in [*disks, *([system] if system else [])] if d.get("kind") == "ssd"]
    best = max(fast, key=lambda d: (d.get("read_mbs") or 0, d.get("free_gib") or 0), default=None)
    out = []
    for disk in disks:
        kind, where, speed = disk["kind"], f"{disk['drive']} ({disk['what']})", disk.get("read_mbs")
        models = disk.get("models") or []
        big = max(models, key=lambda m: m["gib"], default=None)
        measured = f" It reads at {speed:,.0f} MB/s (measured just now)" if speed else ""
        if kind in ("hdd", "network"):
            found = f"Models sit on {'a hard disk' if kind == 'hdd' else 'a network drive'}: {where}."
            if measured:
                found += measured + (f": the largest, {big['name']} ({big['gib']:.1f} GiB), takes {duration(big['gib'], speed)} to read." if big else ".")
                if big and best and best.get("read_mbs"):
                    found += f" The SSD {best['drive']} reads at {best['read_mbs']:,.0f} MB/s: {duration(big['gib'], best['read_mbs'])}."
            fix = "Move the models to an SSD inside this PC and point the app to the new folder."
            total = sum(m["gib"] for m in models)
            if best and best.get("free_gib") is not None and total:
                room = best["free_gib"] - 5  # Leave some free space on the drive.
                if total <= room:
                    fix = (f"All of them ({total:.0f} GiB) fit on {best['drive']}, which has {best['free_gib']:.0f} GiB free: "
                           "move the models folder there and point the app to it.")
                else:
                    fix = f"They take {total:.0f} GiB and {best['drive']} has {best['free_gib']:.0f} GiB free, so not all of them fit. "
                    fix += (f"Move only the ones you use most (about {room:.0f} GiB fit while keeping 5 GiB free) and leave a link in their old place."
                            if room >= 1 else "Free some space on it first, or add a second SSD.")
            out.append(Finding("model-disk", "loss", found,
                               "Loading a model. A model bigger than the free memory is also read from there while answering.", fix))
        elif kind == "usb":
            out.append(Finding("model-disk", "info", f"Models sit on a USB drive: {where}.{measured + '.' if measured else ''}",
                               "Loading a model is limited by the USB link."))
        elif kind == "ssd":
            out.append(Finding("model-disk", "ok", f"Models sit on an SSD: {where}.{measured + '.' if measured else ''}"))
        else:
            out.append(Finding("model-disk", "unknown", f"The kind of drive cannot be read: {where}."))
    return out


_LARGE_ENOUGH = 200 * 1024**2  # A smaller file is read too quickly to time.


def model_size(path: str) -> int:
    """Bytes of a model file, with its other parts when it is split."""
    file = Path(path)
    split = re.match(r"(.*)-\d{5}-of-(\d{5})\.gguf$", file.name, re.IGNORECASE)
    if split:
        return sum(p.stat().st_size for p in file.parent.glob(f"{glob.escape(split.group(1))}-*-of-{split.group(2)}.gguf"))
    return file.stat().st_size


def largest_file(folder: str, limit: int = 20000) -> str | None:
    """The biggest file below ``folder``, looking at no more than ``limit`` files."""
    best, size, seen = None, _LARGE_ENOUGH - 1, 0
    for root, _, names in os.walk(folder):
        for name in names:
            path = os.path.join(root, name)
            try:
                if os.path.getsize(path) > size:
                    best, size = path, os.path.getsize(path)
            except OSError:
                pass
            seen += 1
            if seen >= limit:
                return best
    return best


def read_speed(path: str, seconds: float = 3.0, chunk_mib: int = 8) -> float | None:
    """MB/s of reading a file from its drive, without the system's file cache. Only reads."""
    size = chunk_mib * 1024**2
    total, start = 0, 0.0
    try:
        if sys.platform == "win32":
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.CreateFileW.restype = ctypes.c_void_p
            kernel.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
                                           ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]
            kernel.VirtualAlloc.restype = ctypes.c_void_p
            kernel.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32]
            kernel.ReadFile.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]
            kernel.CloseHandle.argtypes = [ctypes.c_void_p]
            kernel.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
            # Read access, shared with others, existing file, no buffering, read in order.
            handle = kernel.CreateFileW(path, 0x80000000, 1, None, 3, 0x20000000 | 0x08000000, None)
            if handle in (None, ctypes.c_void_p(-1).value):
                return None
            buffer = kernel.VirtualAlloc(None, size, 0x3000, 0x04)  # Page aligned, as unbuffered reads need.
            try:
                read = ctypes.c_uint32()
                start = time.perf_counter()
                while time.perf_counter() - start < seconds and kernel.ReadFile(handle, buffer, size, ctypes.byref(read), None) and read.value:
                    total += read.value
                    if read.value < size:
                        break
            finally:
                elapsed = time.perf_counter() - start
                kernel.VirtualFree(buffer, 0, 0x8000)
                kernel.CloseHandle(handle)
        else:
            with open(path, "rb", buffering=0) as handle:
                if sys.platform == "darwin":
                    import fcntl

                    fcntl.fcntl(handle.fileno(), 48, 1)  # F_NOCACHE
                else:
                    os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                start = time.perf_counter()
                while time.perf_counter() - start < seconds and (chunk := handle.read(size)):
                    total += len(chunk)
                elapsed = time.perf_counter() - start
    except (OSError, AttributeError, ValueError):
        return None
    if total < 64 * 1024**2 or elapsed <= 0:
        return None
    return round(total / elapsed / 1e6)


# --------------------------------------------------------------------------- everything else


def _version(text: str) -> tuple[int, ...]:
    return tuple(int(n) for n in re.findall(r"\d+", text))


def judge(facts: dict[str, Any]) -> list[Finding]:
    """Findings from what was read; losses first. Anything that was not read is left out or unknown."""
    out = _ram_findings(facts.get("sticks"), bool(facts.get("soldered")))
    system = facts.get("os", "")

    for card in facts.get("nvidia") or []:
        width, widest = card.get("width"), card.get("width_max")
        if width and widest:
            out.append(Finding(
                "pcie-width", "loss" if width < widest else "ok",
                f"The card talks over {width} lanes out of {widest}." if width < widest else f"The card uses all {width} of its lanes.",
                "Loading a model, and models split between card and memory. Not a model fully on the card." if width < widest else "",
                "Put the card in the slot closest to the processor and check the slot settings in the BIOS; "
                "the board's manual lists slots with fewer lanes." if width < widest else "",
            ))
        driver, needed = card.get("driver") or "", CUDA12_DRIVER.get(system)
        if driver and needed:
            old = _version(driver) < needed
            out.append(Finding(
                "gpu-driver", "loss" if old else "ok",
                f"NVIDIA driver {driver}" + (f" is older than {'.'.join(map(str, needed))}." if old else ", new enough for CUDA 12 programs."),
                "Programs built for CUDA 12 cannot use the card." if old else "",
                ("Update the driver with your distribution's package manager." if system == "Linux" else "Install the current driver from nvidia.com.") if old else "",
                CUDA12_SOURCE if old else "",
            ))
        limit, default = card.get("power"), card.get("power_default")
        if limit and default:
            held = limit < default * 0.95
            out.append(Finding(
                "gpu-power", "loss" if held else "ok",
                f"The card is limited to {limit:.0f} W; its normal limit is {default:.0f} W." if held else f"The card has its normal power limit ({limit:.0f} W).",
                "Speed of writing and reading on the card." if held else "",
                "A tuning tool or the laptop's power mode set this: put the limit back to normal." if held else "",
            ))
        else:
            out.append(Finding("gpu-power", "unknown", "The card's power limit cannot be read, which is common on laptops."))

    bar, cards = facts.get("bar1_mib"), facts.get("gpus") or []
    # NVIDIA offers Resizable BAR from the RTX 30 series on (compute capability 8.6).
    if bar and bar <= 256 and any(_version(str(g.get("compute") or "0")) >= (8, 6) for g in cards):
        out.append(Finding(
            "resizable-bar", "info", f"Resizable BAR is off: the processor sees {bar} MiB of the card's memory at a time.",
            "Rarely what holds a local model back. No gain is promised.", "It can be turned on in the BIOS (Re-Size BAR Support) if the board supports it.",
        ))

    has_gpu = bool(facts.get("gpus"))
    if has_gpu and facts.get("llama_sees_gpu") is False:
        out.append(Finding(
            "llama-cpu-only", "loss",
            f"The llama.cpp installed{' at ' + facts['llama_path'] if facts.get('llama_path') else ''} sees no graphics card: it runs on the processor only.",
            "Speed of everything run with llama.cpp.", "Install a CUDA, Vulkan, ROCm or Metal build of llama.cpp.",
        ))
    elif has_gpu and facts.get("llama_sees_gpu"):
        out.append(Finding("llama-cpu-only", "ok", "The installed llama.cpp sees the graphics card."))
    if has_gpu and (engine := facts.get("lms_runtime")):
        cpu_only = not re.search(r"cuda|vulkan|rocm|metal|mlx|hip", engine, re.IGNORECASE)
        out.append(Finding(
            "lmstudio-cpu-only", "loss" if cpu_only else "ok",
            f"LM Studio uses {engine}" + (", which runs on the processor only." if cpu_only else "."),
            "Speed of everything run in LM Studio." if cpu_only else "",
            "In LM Studio, open the runtime settings and choose the engine made for your graphics card." if cpu_only else "",
        ))

    if facts.get("on_battery") is not None:
        battery = facts["on_battery"]
        out.append(Finding(
            "on-battery", "loss" if battery else "ok", "Running on battery." if battery else "Plugged in.",
            "Laptops usually slow the processor and the card on battery." if battery else "", "Plug in the charger." if battery else "",
        ))
    if facts.get("power_saver") is not None:
        saver = facts["power_saver"]
        out.append(Finding(
            "power-saver", "loss" if saver else "ok", "Windows is set to power saving." if saver else "Windows is not set to power saving.",
            "Speed, above all on the processor." if saver else "",
            "Settings, System, Power: choose Balanced or Best performance." if saver else "",
        ))

    ram = facts.get("ram_gib") or 0
    shared = next((g for g in facts.get("gpus") or [] if g.get("vendor") == "amd"), None)
    if shared and "ryzen ai max" in str(facts.get("cpu", "")).lower() and shared["vram_gib"] < ram / 4:
        out.append(Finding(
            "shared-memory", "loss", f"The graphics part has {shared['vram_gib']:.0f} GiB of the {ram:.0f} GiB of memory.",
            "Which models and context fit on the graphics part.",
            "Raise Variable Graphics Memory in AMD Software, or the graphics memory size in the BIOS.",
        ))
    if facts.get("wired_limit_mb") is not None:
        value = facts["wired_limit_mb"]
        out.append(Finding(
            "shared-memory", "info",
            "macOS uses its default limit for graphics memory." if not value else f"The graphics memory limit is set to {value} MB.",
            "Which models and context fit on the graphics part.",
            "A bigger model can be allowed until the next restart with `sudo sysctl iogpu.wired_limit_mb=<MB>`; leave memory for the system.",
        ))

    out += _disk_findings(facts.get("model_disks") or [], facts.get("system_disk"))

    order = {"loss": 0, "unknown": 1, "info": 2, "ok": 3}
    return sorted(out, key=lambda f: order[f.state])


# --------------------------------------------------------------------------- reading the machine


def _run(args: list[str], timeout: float = 15.0) -> str:
    try:
        proc = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
                              check=False, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return ""
    return proc.stdout if proc.returncode == 0 else ""


def _powershell(command: str) -> Any:
    out = _run(["powershell", "-NoProfile", "-Command", f"{command} | ConvertTo-Json -Compress"])
    try:
        return json.loads(out)
    except ValueError:
        return None


def _listed(value: Any) -> list[dict[str, Any]]:
    return [v for v in (value if isinstance(value, list) else [value]) if isinstance(v, dict)]


def _memory_modules() -> list[dict[str, Any]] | None:
    if sys.platform == "win32":
        found = _listed(_powershell("Get-CimInstance Win32_PhysicalMemory | Select-Object BankLabel,PartNumber,Capacity,Speed,ConfiguredClockSpeed"))
        return [{
            "channel": str(s.get("BankLabel") or ""), "part": str(s.get("PartNumber") or "").strip(),
            "gib": (s.get("Capacity") or 0) / 1024**3, "rated": int(s.get("Speed") or 0), "running": int(s.get("ConfiguredClockSpeed") or 0),
        } for s in found] or None
    if sys.platform.startswith("linux"):
        sticks = []
        for block in _run(["dmidecode", "-t", "17"]).split("Memory Device")[1:]:
            fields = dict(re.findall(r"^\s*([^:\n]+):\s*(.*)$", block, re.MULTILINE))
            size = re.match(r"(\d+)\s*(MB|GB)", fields.get("Size", ""))
            if not size:
                continue
            number = lambda name: int((re.match(r"\d+", fields.get(name, "")) or [0])[0])  # noqa: E731
            sticks.append({
                "channel": fields.get("Bank Locator", "") + " " + fields.get("Locator", ""), "part": fields.get("Part Number", "").strip(),
                "gib": int(size.group(1)) / (1024 if size.group(2) == "MB" else 1), "rated": number("Speed"),
                "running": number("Configured Memory Speed") or number("Configured Clock Speed"),
            })
        return sticks or None
    return None


def _nvidia() -> list[dict[str, Any]]:
    fields = "driver_version,pcie.link.width.current,pcie.link.width.max,power.limit,power.default_limit"
    cards = []
    for line in _run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"]).splitlines():
        values = [v.strip() for v in line.split(",")]
        if len(values) != 5:
            continue

        def number(text: str) -> float | None:
            try:
                return float(text)
            except ValueError:
                return None

        cards.append({"driver": values[0], "width": number(values[1]) and int(number(values[1])), "width_max": number(values[2]) and int(number(values[2])),
                      "power": number(values[3]), "power_default": number(values[4])})
    return cards


def _on_battery() -> bool | None:
    if sys.platform == "win32":
        class Status(ctypes.Structure):
            _fields_ = [("ac", ctypes.c_ubyte), ("flag", ctypes.c_ubyte), ("percent", ctypes.c_ubyte), ("reserved", ctypes.c_ubyte),
                        ("left", ctypes.c_ulong), ("full", ctypes.c_ulong)]

        status = Status()
        if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)) or status.ac > 1 or status.flag & 128:
            return None  # Unknown, or a computer without a battery.
        return status.ac == 0
    if sys.platform == "darwin":
        out = _run(["pmset", "-g", "batt"])
        return "Battery Power" in out if out else None
    supplies = Path("/sys/class/power_supply")
    try:
        mains = [(p / "online").read_text().strip() for p in supplies.iterdir() if (p / "type").read_text().strip() == "Mains"]
    except OSError:
        return None
    return "1" not in mains if mains else None


def _power_saver() -> bool | None:
    if sys.platform != "win32":
        return None
    found = re.search(r"[0-9a-f]{8}-[0-9a-f-]{27}", _run(["powercfg", "/getactivescheme"]), re.IGNORECASE)
    return found.group(0).lower() == _POWER_SAVER if found else None


def drive_kind(path: str) -> tuple[str, str]:
    """``(drive or mount, "ssd" | "hdd" | "usb" | "network" | "unknown")`` of the drive holding ``path``."""
    if sys.platform == "win32":
        anchor = Path(path).anchor
        if anchor.startswith("\\\\"):
            return anchor, "network"
        letter = anchor[:1].upper()
        if not letter.isalpha():
            return anchor, "unknown"
        if ctypes.windll.kernel32.GetDriveTypeW(f"{letter}:\\") == 4:
            return f"{letter}:", "network"
        disk = _listed(_powershell(
            f"Get-Disk -Number (Get-Partition -DriveLetter {letter} | Select-Object -First 1).DiskNumber | Select-Object Number,BusType"))
        if not disk:
            return f"{letter}:", "unknown"
        if str(disk[0].get("BusType")) == "USB":
            return f"{letter}:", "usb"
        media = next((str(d.get("MediaType")) for d in _listed(_powershell("Get-PhysicalDisk | Select-Object DeviceId,MediaType"))
                      if str(d.get("DeviceId")) == str(disk[0].get("Number"))), "")
        kind = "ssd" if media == "SSD" or str(disk[0].get("BusType")) == "NVMe" else "hdd" if media == "HDD" else "unknown"
        return f"{letter}:", kind
    if sys.platform == "darwin":
        out = _run(["diskutil", "info", _run(["df", "-P", path]).splitlines()[-1].split()[0]]) if _run(["df", "-P", path]) else ""
        if "Protocol:" in out and "USB" in out.split("Protocol:")[1].split("\n")[0]:
            return path, "usb"
        solid = re.search(r"Solid State:\s*(Yes|No)", out)
        return path, {"Yes": "ssd", "No": "hdd"}.get(solid.group(1) if solid else "", "unknown")
    try:
        mounts = [line.split() for line in Path("/proc/mounts").read_text().splitlines()]
        real = os.path.realpath(path)
        device, mount, kind = max((m[:3] for m in mounts if real.startswith(m[1].rstrip("/") + "/") or real == m[1]), key=lambda m: len(m[1]))
        if kind in ("nfs", "nfs4", "cifs", "smb3", "sshfs", "fuse.sshfs"):
            return mount, "network"
        block = Path("/sys/class/block") / Path(os.path.realpath(device)).name
        block = block.resolve()
        if not (block / "queue").exists():
            block = block.parent
        rotating = (block / "queue" / "rotational").read_text().strip()
        return mount, "hdd" if rotating == "1" else "ssd"
    except (OSError, ValueError):
        return path, "unknown"


def model_folders(model_files: list[tuple[str, str]]) -> list[dict[str, Any]]:
    """One entry per drive that holds models, from ``(path, which program)`` pairs."""
    disks: dict[str, dict[str, Any]] = {}
    seen: dict[str, tuple[str, str]] = {}
    for path, program in dict.fromkeys(model_files):
        anchor = Path(path).anchor if sys.platform == "win32" else str(Path(path).parent)
        if anchor not in seen:
            seen[anchor] = drive_kind(path)
        drive, kind = seen[anchor]
        disk = disks.setdefault(drive, {"drive": drive, "kind": kind, "programs": {}, "models": [], "sample": None, "folders": []})
        disk["programs"].setdefault(program, 0)
        try:
            if Path(path).is_file():
                disk["programs"][program] += 1
                size = model_size(path)
                disk["models"].append({"name": Path(path).stem.split("-00001-of-")[0], "gib": round(size / 1024**3, 2)})
                if size >= _LARGE_ENOUGH and (disk["sample"] is None or size > os.path.getsize(disk["sample"])):
                    disk["sample"] = path
            else:
                disk["folders"].append(path)
        except OSError:
            pass
    out = []
    for disk in disks.values():
        sample = disk.pop("sample")
        for folder in disk.pop("folders"):
            sample = sample or largest_file(folder)
        disk["what"] = ", ".join(f"{count} {program} model file{'s' if count > 1 else ''}" if count else program
                                 for program, count in disk.pop("programs").items())
        out.append({**disk, "sample": sample})
    return out


def _free_gib(drive: str) -> float | None:
    try:
        return round(shutil.disk_usage(drive + "\\" if drive.endswith(":") else drive).free / 1024**3, 1)
    except OSError:
        return None


def measured_drives(files: list[tuple[str, str]]) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """The drives holding models with their free space and read speed, and the system drive."""
    disks = model_folders(files)
    for disk in disks:
        sample = disk.pop("sample")
        disk["read_mbs"] = read_speed(sample) if sample else None
        disk["free_gib"] = _free_gib(disk["drive"])
    home = str(Path.home())
    drive, kind = drive_kind(home)
    system = None
    if drive not in {d["drive"] for d in disks}:
        system = {"drive": drive, "kind": kind, "free_gib": _free_gib(drive), "read_mbs": None}
    return disks, system


def model_files() -> list[tuple[str, str]]:
    """``(path, program)`` of the model files and folders found, without starting any program."""
    from .runner import _file_paths, hf_cache_dir, lmstudio_home

    found = [(path, "LM Studio") for path, _ in _file_paths(lmstudio_home()).values()]
    ollama = Path(os.environ.get("OLLAMA_MODELS") or Path.home() / ".ollama" / "models")
    for folder, what in ((ollama, "Ollama"), (hf_cache_dir(), "Hugging Face cache")):
        try:
            if any(folder.iterdir()):
                found.append((str(folder), what))
        except OSError:
            pass
    return found


def lmstudio_engine(home: Path | None = None) -> str:
    """The engine LM Studio has selected for GGUF files, read from its preferences."""
    from .runner import lmstudio_home

    internal = (home or lmstudio_home()) / ".internal"
    try:
        return str(json.loads((internal / "backend-preferences-v2.json").read_text(encoding="utf-8"))["formatDefaults"]["gguf"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    try:
        for entry in json.loads((internal / "backend-preferences-v1.json").read_text(encoding="utf-8")):
            if entry.get("model_format") == "gguf":
                return str(entry["name"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return ""


def _bar1_mib() -> int | None:
    found = re.search(r"BAR1 Memory Usage\s*\n\s*Total\s*:\s*(\d+) MiB", _run(["nvidia-smi", "-q", "-d", "MEMORY"]))
    return int(found.group(1)) if found else None


def board_name() -> str:
    """The maker and model of the computer or its board, to compare with others who have it."""
    if sys.platform == "win32":
        system = _listed(_powershell("Get-CimInstance Win32_ComputerSystem | Select-Object Manufacturer,Model"))
        board = _listed(_powershell("Get-CimInstance Win32_BaseBoard | Select-Object Manufacturer,Product"))
        name = f"{system[0].get('Manufacturer', '')} {system[0].get('Model', '')}" if system else ""
        if (not name.strip() or "System Product" in name or "To Be Filled" in name) and board:
            name = f"{board[0].get('Manufacturer', '')} {board[0].get('Product', '')}"
    elif sys.platform == "darwin":
        name = "Apple " + _run(["sysctl", "-n", "hw.model"]).strip()
    else:
        read = lambda f: Path("/sys/class/dmi/id", f).read_text().strip()  # noqa: E731
        try:
            name = f"{read('sys_vendor')} {read('product_name')}"
        except OSError:
            name = ""
    return " ".join(name.split())[:80]


def collect(hw: Any, files: list[tuple[str, str]], llama_sees_gpu: bool | None = None, lms_runtime: str = "") -> dict[str, Any]:
    """Read what :func:`judge` needs. Only reads; never changes a setting."""
    system = platform.system()
    disks, system_disk = measured_drives(files)
    apple = any(g.vendor == "apple" for g in hw.gpus)
    wired = _run(["sysctl", "-n", "iogpu.wired_limit_mb"]).strip() if apple else ""
    return {
        "os": system,
        "cpu": hw.cpu.name,
        "ram_gib": hw.ram.total_gib,
        "soldered": apple,
        "sticks": None if apple else _memory_modules(),
        "gpus": [{"vendor": g.vendor, "vram_gib": g.vram_total_gib, "compute": g.compute_capability} for g in hw.gpus],
        "nvidia": _nvidia() if any(g.vendor == "nvidia" for g in hw.gpus) else [],
        "bar1_mib": _bar1_mib() if any(g.vendor == "nvidia" for g in hw.gpus) else None,
        "llama_sees_gpu": llama_sees_gpu,
        "lms_runtime": lms_runtime,
        "on_battery": _on_battery(),
        "power_saver": _power_saver(),
        "wired_limit_mb": int(wired) if wired.isdigit() else None,
        "model_disks": disks,
        "system_disk": system_disk,
        "board": board_name(),
    }


def examine(hw: Any) -> tuple[list[Finding], str]:
    """``(findings, board name)`` of this PC."""
    from .tuning import llama_server_sees_gpu

    server = hw.runtimes.llama_server_path
    facts = collect(hw, model_files(), llama_server_sees_gpu(server) if server else None, lmstudio_engine() if hw.runtimes.lmstudio_path else "")
    facts["llama_path"] = server
    return judge(facts), facts["board"]


# --------------------------------------------------------------------------- before and after


def measure_memory(available_gib: float = 8.0, threads: int = 4, seconds: float = 0.8, rounds: int = 5) -> float:
    """GB/s of memory copied by several threads at once, the best of a few rounds."""
    size = (128 if available_gib > 4 else 32) * 1024**2
    pairs = [(ctypes.create_string_buffer(size), ctypes.create_string_buffer(size)) for _ in range(threads)]
    for source, target in pairs:  # Touch every page before timing.
        ctypes.memset(source, 1, size)
        ctypes.memset(target, 0, size)

    best = 0.0
    for _ in range(rounds):
        copied = [0] * threads
        stop = time.perf_counter() + seconds

        def work(i: int) -> None:
            source, target = pairs[i]
            while time.perf_counter() < stop:
                ctypes.memmove(target, source, size)  # Releases Python's lock: the threads really run together.
                copied[i] += size

        workers = [threading.Thread(target=work, args=(i,)) for i in range(threads)]
        start = time.perf_counter()
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
        best = max(best, sum(copied) / (time.perf_counter() - start) / 1e9)
    return round(best, 1)


def record(hw: Any, findings: list[Finding], model: dict[str, Any] | None = None) -> dict[str, Any]:
    """Measure now and keep the result, to compare after a fix."""
    entry = {"date": datetime.now().strftime("%Y-%m-%d %H:%M"), "memory_gbs": measure_memory(hw.ram.available_gib),
             "losses": [f.id for f in findings if f.state == "loss"], "model": model}
    save_measurement(entry)
    return entry


def page_report(hw: Any, measure: bool = False) -> dict[str, Any]:
    """Everything the dashboard shows about this PC."""
    from .community_data import load_traps

    findings, board = examine(hw)
    if measure:
        record(hw, findings)
    history = load_history()
    shareable = trap_report(board, findings)
    before = baseline(history[:-1], history[-1]) if history else None
    return {
        "findings": [f.to_dict() for f in findings], "not_checked": NOT_CHECKED, "board": board,
        "measurement": history[-1] if history else None,
        "changes": compare(before, history[-1]) if before else [],
        "previous_date": before["date"] if before else "",
        "share": {"url": trap_url(shareable), "system": SYSTEMS[shareable["os"]], "losses": [TITLES[i] for i in shareable["losses"]]}
        if shareable else None,
        "others": same_board(board, load_traps()),
    }


def history_path() -> Path:
    return get_config_dir() / "doctor.json"


def load_history() -> list[dict[str, Any]]:
    try:
        entries = json.loads(history_path().read_text(encoding="utf-8"))["measurements"]
    except (OSError, ValueError, KeyError, TypeError):
        return []
    return [e for e in entries if isinstance(e, dict) and isinstance(e.get("date"), str) and isinstance(e.get("memory_gbs"), (int, float))]


def save_measurement(entry: dict[str, Any]) -> None:
    path = history_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"measurements": [*load_history()[-49:], entry]}, indent=1), encoding="utf-8")


def _change(name: str, unit: str, before: float, after: float, noise: float) -> str:
    delta = (after - before) / before
    verdict = "within normal variation" if abs(delta) < noise else f"{delta:+.0%}"
    return f"{name}: {before:g} then, {after:g} {unit} now ({verdict})."


def baseline(earlier: list[dict[str, Any]], now: dict[str, Any]) -> dict[str, Any] | None:
    """The measurement to compare with: the last one taken before what was found changed.

    Measuring twice after a fix then still shows the difference the fix made. When a model
    is timed, only measurements that timed the same one are considered, if there are any.
    """
    if name := (now.get("model") or {}).get("name"):
        earlier = [e for e in earlier if (e.get("model") or {}).get("name") == name] or earlier
    found = set(now.get("losses") or [])
    return next((e for e in reversed(earlier) if set(e.get("losses") or []) != found), earlier[-1] if earlier else None)


def compare(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
    """What changed between two measurements taken on this PC."""
    out = [_change("Memory copy", "GB/s", before["memory_gbs"], after["memory_gbs"], 0.08)]  # Runs differ by up to about 6%.
    old, new = before.get("model") or {}, after.get("model") or {}
    if old.get("name") and old.get("name") == new.get("name") and old.get("engine") == new.get("engine"):
        for key, label in (("tps", "writing"), ("prefill_tps", "reading")):
            if old.get(key) and new.get(key):
                out.append(_change(f"{new['name']}, {label}", "tokens a second", old[key], new[key], 0.10))
    was, now = set(before.get("losses") or []), set(after.get("losses") or [])
    if was == now and any("within normal variation" not in line for line in out):
        out.append("What was found is the same as then, so the difference may only come from other programs running.")
    if fixed := [TITLES[i] for i in sorted(was - now) if i in TITLES]:
        out.append(f"No longer found: {', '.join(fixed)}.")
    if appeared := [TITLES[i] for i in sorted(now - was) if i in TITLES]:
        out.append(f"Newly found: {', '.join(appeared)}.")
    return out


# --------------------------------------------------------------------------- what others found on the same PC


def clean_trap(raw: Any) -> dict[str, Any]:
    """A shared list of traps, keeping only the board name, the system and known findings."""
    if not isinstance(raw, dict):
        raise ValueError("The report is not an object.")
    board = " ".join(re.sub(r"[^A-Za-z0-9 ._()+,-]", "", str(raw.get("board") or "")).split())[:80]
    losses = raw.get("losses") if isinstance(raw.get("losses"), list) else []
    known = sorted({x for x in losses if isinstance(x, str) and x in TITLES})
    if not board or raw.get("os") not in SYSTEMS or not known:
        raise ValueError("A report needs the computer's name, its system and at least one known finding.")
    return {"schema": 1, "board": board, "os": raw["os"], "losses": known}


def trap_report(board: str, findings: list[Finding], system: str | None = None) -> dict[str, Any] | None:
    """What could be shared about this PC: nothing when it has no loss or no name."""
    try:
        return clean_trap({"board": board, "os": system or platform.system(), "losses": [f.id for f in findings if f.state == "loss"]})
    except ValueError:
        return None


def trap_url(report: dict[str, Any]) -> str:
    """The prefilled GitHub form; nothing is sent until the person submits it there."""
    query = {"template": "share-traps.yml", "title": f"[Traps] {report['board']}", "report": json.dumps(report, indent=1)}
    return f"{REPO_URL}/issues/new?{urlencode(query)}"


def same_board(board: str, traps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The shared entries for this computer's name, whatever the system."""
    wanted = " ".join(re.sub(r"[^A-Za-z0-9 ._()+,-]", "", board).split())[:80].lower()
    return [t for t in traps if wanted and t["board"].lower() == wanted]
