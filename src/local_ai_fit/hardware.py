"""Cross-platform hardware scanner (GPU, VRAM, RAM, CPU/AVX, disk, runtimes).

Uses standard-library calls + native CLI tools (nvidia-smi, sysctl, ctypes)
so there are zero heavy runtime dependencies.
"""

from __future__ import annotations

import ctypes
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

from .gpu_db import estimate_ram_bandwidth_gbps, lookup_gpu_specs
from .models import CpuInfo, DetectedRuntimes, DiskInfo, GpuInfo, HardwareInfo, RamInfo

_MIB_TO_GIB = 1.0 / 1024.0
_BYTES_TO_GIB = 1.0 / (1024.0 ** 3)


def _run_cmd(args: list[str], timeout: float = 6.0) -> str | None:
    try:
        res = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _parse_float(value: str | None) -> float | None:
    if not value:
        return None
    cleaned = value.strip()
    if cleaned in {"N/A", "[N/A]", "[Not Supported]", "None", ""}:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _parse_int(value: str | None) -> int | None:
    f = _parse_float(value)
    return int(f) if f is not None else None


def _detect_nvidia_gpus() -> list[GpuInfo]:
    if not shutil.which("nvidia-smi"):
        return []
    query = (
        "index,name,memory.total,memory.free,memory.used,"
        "driver_version,compute_cap,power.limit,pcie.link.gen.current,pcie.link.width.current,"
        "temperature.gpu,utilization.gpu"
    )
    out = _run_cmd(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"])
    if not out:
        return []

    gpus: list[GpuInfo] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        idx = _parse_int(parts[0]) or 0
        name = parts[1]
        mem_total_gib = (_parse_float(parts[2]) or 0.0) * _MIB_TO_GIB
        mem_free_gib = (_parse_float(parts[3]) or 0.0) * _MIB_TO_GIB
        mem_used_gib = (_parse_float(parts[4]) or max(0.0, mem_total_gib - mem_free_gib))
        if len(parts) >= 5 and _parse_float(parts[4]) is not None:
            mem_used_gib = (_parse_float(parts[4]) or 0.0) * _MIB_TO_GIB

        driver = parts[5] if len(parts) > 5 else None
        cc = parts[6] if len(parts) > 6 and parts[6] not in {"N/A", "[N/A]"} else None
        power_w = _parse_float(parts[7]) if len(parts) > 7 else None
        pcie_gen = _parse_int(parts[8]) if len(parts) > 8 else None
        pcie_width = _parse_int(parts[9]) if len(parts) > 9 else None
        temp_c = _parse_int(parts[10]) if len(parts) > 10 else None
        util_pct = _parse_int(parts[11]) if len(parts) > 11 else None

        specs, is_est = lookup_gpu_specs(name, mem_total_gib)
        notes: list[str] = []
        if specs.note:
            notes.append(specs.note)

        # Verify Flash Attention support by compute capability on CUDA
        supports_fa = specs.supports_flash_attn
        if cc:
            try:
                major, minor = (int(x) for x in cc.split(".")[:2])
                if major < 7:
                    supports_fa = False
                    notes.append(f"Compute cap {cc}: Flash Attention unavailable/slow on Pascal or older")
                elif (major, minor) == (7, 5) and not specs.has_tensor_cores:
                    notes.append("GTX 16xx (no Tensor Cores): FP16/KV q8_0 supported; slightly slower prefill")
            except ValueError:
                pass

        if pcie_gen is not None and pcie_width is not None and pcie_gen <= 3 and pcie_width <= 8:
            notes.append(f"Narrow PCIe {pcie_gen}.0 x{pcie_width} link: hybrid offload will incur extra latency")

        gpus.append(
            GpuInfo(
                index=idx,
                name=name,
                vendor="nvidia",
                vram_total_gib=round(mem_total_gib, 2),
                vram_free_gib=round(mem_free_gib, 2),
                vram_used_gib=round(mem_used_gib, 2),
                bandwidth_gbps=specs.bandwidth_gbps,
                bandwidth_estimated=is_est,
                compute_capability=cc,
                driver_version=driver,
                pcie_gen=pcie_gen,
                pcie_width=pcie_width,
                power_limit_w=power_w,
                temp_c=temp_c,
                utilization_pct=util_pct,
                source_tool="nvidia-smi",
                unified_memory=False,
                has_tensor_cores=specs.has_tensor_cores,
                supports_flash_attn=supports_fa,
                notes=notes,
            )
        )
    return gpus


def _detect_apple_gpu(ram_total_gib: float, ram_avail_gib: float) -> list[GpuInfo]:
    if sys.platform != "darwin":
        return []
    chip = _run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"]) or ""
    if "apple" not in chip.lower():
        return []
    # macOS typically allows ~75% of unified memory to be wired by Metal by default.
    usable_total = round(ram_total_gib * 0.75, 2)
    usable_free = round(min(usable_total, ram_avail_gib * 0.85), 2)
    specs, is_est = lookup_gpu_specs(chip, ram_total_gib)
    return [
        GpuInfo(
            index=0,
            name=chip,
            vendor="apple",
            vram_total_gib=usable_total,
            vram_free_gib=usable_free,
            vram_used_gib=round(max(0.0, usable_total - usable_free), 2),
            bandwidth_gbps=specs.bandwidth_gbps,
            bandwidth_estimated=is_est,
            unified_memory=True,
            has_tensor_cores=True,
            supports_flash_attn=True,
            notes=["Unified memory: ~75% of total RAM available to Metal GPU by default"],
        )
    ]


# Graphics built into the processor: models are planned on the processor instead.
_INTEGRATED_GPU = re.compile(
    r"uhd|iris|hd graphics|radeon(\(tm\))? graphics|radeon(\(tm\))? \d{3}m\b|radeon(\(tm\))? (rx )?vega \d+ graphics|"
    r"radeon(\(tm\))? vega|arc(\(tm\))? graphics", re.IGNORECASE)


def is_integrated(name: str, vram_gib: float) -> bool:
    """True for built-in graphics with little memory of its own (8 GiB or more is worth using)."""
    return vram_gib < 8 and bool(_INTEGRATED_GPU.search(name))


def _windows_video_memory() -> dict[str, float]:
    """Memory of each graphics adapter in GiB, from the registry: WMI cannot report more than 4 GiB."""
    if sys.platform != "win32":
        return {}
    import winreg

    out: dict[str, float] = {}
    path = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as root:
            for index in range(winreg.QueryInfoKey(root)[0]):
                try:
                    with winreg.OpenKey(root, winreg.EnumKey(root, index)) as key:
                        name = str(winreg.QueryValueEx(key, "DriverDesc")[0])
                        size = winreg.QueryValueEx(key, "HardwareInformation.qwMemorySize")[0]
                except OSError:
                    continue
                size = int.from_bytes(size, "little") if isinstance(size, bytes) else int(size)
                out[name] = max(out.get(name, 0.0), size * _BYTES_TO_GIB)
    except OSError:
        pass
    return out


def _detect_linux_amd_gpus(drm: Path = Path("/sys/class/drm")) -> list[GpuInfo]:
    """AMD cards as the Linux driver describes them, for PCs without the ROCm tools."""
    gpus: list[GpuInfo] = []
    for device in sorted(drm.glob("card[0-9]*/device")):
        try:
            if (device / "vendor").read_text(encoding="utf-8").strip() != "0x1002":
                continue
            total = int((device / "mem_info_vram_total").read_text(encoding="utf-8")) * _BYTES_TO_GIB
            used_file = device / "mem_info_vram_used"
            used = int(used_file.read_text(encoding="utf-8")) * _BYTES_TO_GIB if used_file.is_file() else 0.0
        except (OSError, ValueError):
            continue
        if total < 3.5:  # The small share a processor reserves for its own graphics.
            continue
        name = ""
        product = device / "product_name"
        if product.is_file():
            name = product.read_text(encoding="utf-8", errors="replace").strip()
        if not name and shutil.which("lspci"):
            found = re.findall(r"\[([^\[\]]*Radeon[^\[\]]*)\]", _run_cmd(["lspci", "-s", device.resolve().name]))
            name = found[-1] if found else ""
        name = name or "AMD Radeon"
        specs, estimated = lookup_gpu_specs(name, total)
        gpus.append(GpuInfo(
            index=len(gpus), name=name, vendor="amd", vram_total_gib=round(total, 2), vram_free_gib=round(total - used, 2),
            vram_used_gib=round(used, 2), bandwidth_gbps=specs.bandwidth_gbps, bandwidth_estimated=estimated,
            has_tensor_cores=specs.has_tensor_cores, supports_flash_attn=specs.supports_flash_attn, source_tool="sysfs",
        ))
    return gpus


def _detect_windows_fallback_gpus() -> list[GpuInfo]:
    if sys.platform != "win32":
        return []
    ps_cmd = (
        "Get-CimInstance Win32_VideoController | "
        "Select-Object Name,AdapterRAM,DriverVersion | ConvertTo-Json -Compress"
    )
    out = _run_cmd(["powershell", "-NoProfile", "-Command", ps_cmd], timeout=8.0)
    if not out:
        return []
    try:
        parsed = json.loads(out)
        items = parsed if isinstance(parsed, list) else [parsed]
    except json.JSONDecodeError:
        return []

    gpus: list[GpuInfo] = []
    idx = 0
    exact = _windows_video_memory()
    for item in items:
        name = str(item.get("Name") or "").strip()
        if not name or any(skip in name.lower() for skip in ("virtual", "basic display", "rdp", "parsec")):
            continue
        raw_ram = item.get("AdapterRAM") or 0
        vram_gib = exact.get(name) or ((float(raw_ram) * _BYTES_TO_GIB) if raw_ram else 0.0)
        if is_integrated(name, vram_gib):
            continue
        vendor = (
            "amd" if any(k in name.lower() for k in ("amd", "radeon")) else
            "intel" if "intel" in name.lower() else
            "nvidia" if "nvidia" in name.lower() else "unknown"
        )
        specs, is_est = lookup_gpu_specs(name, vram_gib)
        notes = [specs.note] if specs.note else []
        if name not in exact and vram_gib >= 3.9 and vendor in ("amd", "intel"):
            notes.append("Note: Windows WMI caps AdapterRAM at 4 GiB for some GPUs; verify actual VRAM")
        gpus.append(
            GpuInfo(
                index=idx,
                name=name,
                vendor=vendor,
                vram_total_gib=round(vram_gib, 2),
                vram_free_gib=round(max(0.0, vram_gib * 0.85), 2),
                vram_used_gib=round(vram_gib * 0.15, 2),
                bandwidth_gbps=specs.bandwidth_gbps,
                bandwidth_estimated=is_est,
                driver_version=item.get("DriverVersion"),
                has_tensor_cores=specs.has_tensor_cores,
                supports_flash_attn=specs.supports_flash_attn,
                notes=notes,
            )
        )
        idx += 1
    return gpus


def _detect_ram() -> RamInfo:
    total_gib = 16.0
    avail_gib = 8.0
    speed_mt_s: int | None = None
    channels = 2
    ddr_gen: str | None = None
    layout_note: str | None = None

    if sys.platform == "win32":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        mem = MEMORYSTATUSEX()
        mem.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            total_gib = mem.ullTotalPhys * _BYTES_TO_GIB
            avail_gib = mem.ullAvailPhys * _BYTES_TO_GIB

        ps_cmd = (
            "Get-CimInstance Win32_PhysicalMemory | "
            "Select-Object BankLabel,Capacity,Speed,ConfiguredClockSpeed,SMBIOSMemoryType | ConvertTo-Json -Compress"
        )
        out = _run_cmd(["powershell", "-NoProfile", "-Command", ps_cmd], timeout=8.0)
        layout_note: str | None = None
        if out:
            try:
                parsed = json.loads(out)
                sticks = parsed if isinstance(parsed, list) else [parsed]
                speeds = [
                    int(s.get("ConfiguredClockSpeed") or s.get("Speed") or 0)
                    for s in sticks
                    if (s.get("ConfiguredClockSpeed") or s.get("Speed"))
                ]
                if speeds:
                    speed_mt_s = max(speeds)
                # Detect asymmetric channel capacity (flex dual-channel, e.g. 8G ChA + 24G ChB)
                ch_caps: dict[str, float] = {}
                for s in sticks:
                    bank = str(s.get("BankLabel") or "CH0").strip().upper()
                    cap_g = float(s.get("Capacity") or 0) * _BYTES_TO_GIB
                    ch_caps[bank] = ch_caps.get(bank, 0.0) + cap_g
                if len(sticks) == 1:
                    channels = 1
                elif len(sticks) >= 8:
                    channels = 4
                else:
                    channels = 2
                if len(ch_caps) == 2:
                    vals = sorted(ch_caps.values())
                    if vals[0] > 0 and vals[1] > vals[0] * 1.15:
                        summary = " and ".join(f"{v:.0f} GiB" for _, v in sorted(ch_caps.items()))
                        layout_note = f"Your two memory channels hold {summary}, so part of your RAM runs at half speed (flex mode)."
                mem_types = {int(s.get("SMBIOSMemoryType") or 0) for s in sticks}
                if 34 in mem_types:
                    ddr_gen = "DDR5"
                elif 26 in mem_types:
                    ddr_gen = "DDR4"
                elif 24 in mem_types:
                    ddr_gen = "DDR3"
            except (json.JSONDecodeError, ValueError, TypeError):
                pass
    elif Path("/proc/meminfo").exists():
        info: dict[str, int] = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if ":" in line:
                key, rest = line.split(":", 1)
                tok = rest.strip().split()
                if tok and tok[0].isdigit():
                    info[key.strip()] = int(tok[0])
        if "MemTotal" in info:
            total_gib = info["MemTotal"] / (1024.0 ** 2)
        if "MemAvailable" in info:
            avail_gib = info["MemAvailable"] / (1024.0 ** 2)
        elif "MemFree" in info:
            avail_gib = info["MemFree"] / (1024.0 ** 2)
    elif sys.platform == "darwin":
        raw_total = _run_cmd(["sysctl", "-n", "hw.memsize"])
        if raw_total and raw_total.isdigit():
            total_gib = int(raw_total) * _BYTES_TO_GIB
        vm_stat = _run_cmd(["vm_stat"])
        if vm_stat:
            page_size = 16384
            free_pages = 0
            for line in vm_stat.splitlines():
                if "page size of" in line:
                    digits = "".join(ch for ch in line if ch.isdigit())
                    if digits:
                        page_size = int(digits)
                if line.startswith(("Pages free:", "Pages inactive:", "Pages speculative:")):
                    val = line.split(":")[1].strip().rstrip(".")
                    if val.isdigit():
                        free_pages += int(val)
            avail_gib = (free_pages * page_size) * _BYTES_TO_GIB

    bw_gbps, bw_est = estimate_ram_bandwidth_gbps(speed_mt_s, channels)
    if layout_note:
        # Flex dual-channel lowers effective sustained bandwidth vs balanced dual-channel
        bw_gbps = round(bw_gbps * 0.72, 1)
    return RamInfo(
        total_gib=round(total_gib, 2),
        available_gib=round(avail_gib, 2),
        speed_mt_s=speed_mt_s,
        channels_estimated=channels,
        ddr_generation=ddr_gen,
        bandwidth_gbps=bw_gbps,
        bandwidth_estimated=bw_est,
        layout_note=layout_note,
    )


def _detect_cpu() -> CpuInfo:
    logical = os.cpu_count() or 1
    physical = max(1, logical // 2)
    name = platform.processor() or "Unknown CPU"
    arch = platform.machine() or "x86_64"
    avx2 = False
    avx512 = False

    if sys.platform == "win32":
        ps_cmd = (
            "Get-CimInstance Win32_Processor | "
            "Select-Object -First 1 Name,NumberOfCores,NumberOfLogicalProcessors | ConvertTo-Json -Compress"
        )
        out = _run_cmd(["powershell", "-NoProfile", "-Command", ps_cmd], timeout=8.0)
        if out:
            try:
                data = json.loads(out)
                if data.get("Name"):
                    name = str(data["Name"]).strip()
                if data.get("NumberOfCores"):
                    physical = int(data["NumberOfCores"])
                if data.get("NumberOfLogicalProcessors"):
                    logical = int(data["NumberOfLogicalProcessors"])
            except (json.JSONDecodeError, ValueError, TypeError):
                pass
        # Probe AVX2/AVX-512 via kernel32 IsProcessorFeaturePresent
        try:
            k32 = ctypes.windll.kernel32
            # PF_AVX2_INSTRUCTIONS_AVAILABLE = 40, PF_AVX512F_INSTRUCTIONS_AVAILABLE = 41
            avx2 = bool(k32.IsProcessorFeaturePresent(40))
            avx512 = bool(k32.IsProcessorFeaturePresent(41))
        except Exception:
            avx2 = "x86" in arch.lower() or "amd64" in arch.lower()
    elif Path("/proc/cpuinfo").exists():
        text = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
        core_ids: set[tuple[str, str]] = set()
        phys_id = "0"
        for line in text.splitlines():
            if line.startswith("model name") and ":" in line:
                name = line.split(":", 1)[1].strip()
            elif line.startswith("physical id") and ":" in line:
                phys_id = line.split(":", 1)[1].strip()
            elif line.startswith("core id") and ":" in line:
                core_ids.add((phys_id, line.split(":", 1)[1].strip()))
            elif line.startswith("flags") and ":" in line:
                flags = line.split(":", 1)[1].split()
                avx2 = "avx2" in flags
                avx512 = any(f.startswith("avx512") for f in flags)
        if core_ids:
            physical = len(core_ids)
    elif sys.platform == "darwin":
        brand = _run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
        if brand:
            name = brand
        phys = _run_cmd(["sysctl", "-n", "hw.physicalcpu"])
        if phys and phys.isdigit():
            physical = int(phys)
        feats = (_run_cmd(["sysctl", "-n", "machdep.cpu.leaf7_features"]) or "").lower()
        avx2 = "avx2" in feats
        avx512 = "avx512" in feats

    return CpuInfo(
        name=name,
        physical_cores=physical,
        logical_cores=logical,
        avx2=avx2,
        avx512=avx512,
        arch=arch,
    )


def _detect_disk(path: str | None = None) -> DiskInfo:
    target = path or (str(Path.home().anchor) if sys.platform == "win32" else str(Path.home()))
    try:
        usage = shutil.disk_usage(target)
        return DiskInfo(
            path=target,
            total_gib=round(usage.total * _BYTES_TO_GIB, 2),
            free_gib=round(usage.free * _BYTES_TO_GIB, 2),
        )
    except OSError:
        return DiskInfo(path=target, total_gib=0.0, free_gib=0.0)


# llama.cpp builds that are not on PATH: official release folder and the one bundled with Unsloth.
_WIN_LLAMA_DIRS: tuple[str, ...] = (
    r"%LOCALAPPDATA%\Programs\llama.cpp",
    r"C:\llama.cpp",
    r"%USERPROFILE%\.unsloth\llama.cpp\build\bin\Release",
    r"%USERPROFILE%\.unsloth\llama.cpp",
)


def _detect_runtimes() -> DetectedRuntimes:
    def _first_existing(bin_names: list[str], win_paths: list[str] | None = None) -> str | None:
        for b in bin_names:
            p = shutil.which(b)
            if p:
                return p
        if sys.platform == "win32" and win_paths:
            for raw in win_paths:
                expanded = os.path.expandvars(raw)
                if Path(expanded).exists():
                    return expanded
        return None

    return DetectedRuntimes(
        ollama_path=_first_existing(["ollama"]),
        llama_cli_path=_first_existing(["llama-cli"], [rf"{d}\llama-cli.exe" for d in _WIN_LLAMA_DIRS]),
        llama_server_path=_first_existing(["llama-server"], [rf"{d}\llama-server.exe" for d in _WIN_LLAMA_DIRS]),
        llama_bench_path=_first_existing(["llama-bench"], [rf"{d}\llama-bench.exe" for d in _WIN_LLAMA_DIRS]),
        lmstudio_path=_first_existing(["lms"], [r"%USERPROFILE%\.lmstudio\bin\lms.exe"]),
        atomic_chat_path=_first_existing(
            ["atomic-chat", "atomic"],
            [r"%LOCALAPPDATA%\Atomic Chat\resources\bin", r"%LOCALAPPDATA%\Atomic Chat\Atomic Chat.exe"],
        ),
        unsloth_path=_first_existing(["unsloth"], [r"%USERPROFILE%\.unsloth\studio\bin"]),
        herdr_path=_first_existing(
            ["herdr", "herdr-app"],
            [r"%LOCALAPPDATA%\Programs\herdr-app", r"%LOCALAPPDATA%\Programs\herdr-core"],
        ),
        jan_path=_first_existing(["jan"]),
        koboldcpp_path=_first_existing(["koboldcpp"]),
    )


def _detect_amd_rocm_gpus() -> list[GpuInfo]:
    """Detect AMD GPUs via amd-smi or rocm-smi (avoids Windows WMI 4 GiB cap)."""
    if shutil.which("amd-smi"):
        out = _run_cmd(["amd-smi", "static", "--json"], timeout=8.0)
        if out:
            try:
                raw = json.loads(out)
                items = raw if isinstance(raw, list) else raw.get("gpu_data", [])
                gpus: list[GpuInfo] = []
                for idx, entry in enumerate(items):
                    asic = entry.get("asic") or {}
                    vram = entry.get("vram") or {}
                    name = str(asic.get("market_name") or f"AMD GPU {idx}").strip()
                    size_mb = float((vram.get("size") or {}).get("value") or 0.0)
                    total_gib = size_mb * _MIB_TO_GIB
                    if total_gib <= 0.1:
                        continue
                    specs, is_est = lookup_gpu_specs(name, total_gib)
                    gpus.append(GpuInfo(
                        index=idx,
                        name=name,
                        vendor="amd",
                        vram_total_gib=round(total_gib, 2),
                        vram_free_gib=round(total_gib * 0.90, 2),
                        vram_used_gib=round(total_gib * 0.10, 2),
                        bandwidth_gbps=specs.bandwidth_gbps,
                        bandwidth_estimated=is_est,
                        has_tensor_cores=specs.has_tensor_cores,
                        supports_flash_attn=specs.supports_flash_attn,
                        notes=[specs.note] if specs.note else ["Detected via amd-smi"],
                    ))
                if gpus:
                    return gpus
            except (json.JSONDecodeError, ValueError, TypeError):
                pass
    if shutil.which("rocm-smi"):
        out = _run_cmd(["rocm-smi", "--showmeminfo", "vram", "--showproductname", "--json"], timeout=8.0)
        if out:
            try:
                raw = json.loads(out)
                gpus = []
                for idx, (k, entry) in enumerate(sorted(raw.items())):
                    if not isinstance(entry, dict):
                        continue
                    total_b = _parse_float(str(entry.get("VRAM Total Memory (B)", ""))) or 0.0
                    used_b = _parse_float(str(entry.get("VRAM Total Used Memory (B)", ""))) or 0.0
                    if total_b <= 0:
                        continue
                    total_gib = total_b * _BYTES_TO_GIB
                    used_gib = used_b * _BYTES_TO_GIB
                    name = str(entry.get("Card series") or entry.get("Card Series") or f"AMD ROCm GPU {idx}").strip()
                    specs, is_est = lookup_gpu_specs(name, total_gib)
                    gpus.append(GpuInfo(
                        index=idx,
                        name=name,
                        vendor="amd",
                        vram_total_gib=round(total_gib, 2),
                        vram_free_gib=round(max(0.0, total_gib - used_gib), 2),
                        vram_used_gib=round(used_gib, 2),
                        bandwidth_gbps=specs.bandwidth_gbps,
                        bandwidth_estimated=is_est,
                        has_tensor_cores=specs.has_tensor_cores,
                        supports_flash_attn=specs.supports_flash_attn,
                        notes=[specs.note] if specs.note else ["Detected via rocm-smi"],
                    ))
                if gpus:
                    return gpus
            except (json.JSONDecodeError, ValueError, TypeError):
                pass
    return []


def _detect_intel_xpu_gpus() -> list[GpuInfo]:
    """Detect Intel Arc / Data Center GPUs via xpu-smi."""
    if not shutil.which("xpu-smi"):
        return []
    out = _run_cmd(["xpu-smi", "discovery", "--json"], timeout=8.0)
    if not out:
        return []
    try:
        raw = json.loads(out)
        devices = raw.get("device_list") if isinstance(raw, dict) else []
        gpus: list[GpuInfo] = []
        for idx, d in enumerate(devices or []):
            name = str(d.get("device_name") or f"Intel GPU {idx}").strip()
            mem_mib = _parse_float(str(d.get("memory_physical_size_byte", "")))
            total_gib = (mem_mib * _BYTES_TO_GIB) if mem_mib else 8.0
            specs, is_est = lookup_gpu_specs(name, total_gib)
            gpus.append(GpuInfo(
                index=idx,
                name=name,
                vendor="intel",
                vram_total_gib=round(total_gib, 2),
                vram_free_gib=round(total_gib * 0.90, 2),
                vram_used_gib=round(total_gib * 0.10, 2),
                bandwidth_gbps=specs.bandwidth_gbps,
                bandwidth_estimated=is_est,
                has_tensor_cores=specs.has_tensor_cores,
                supports_flash_attn=specs.supports_flash_attn,
                notes=[specs.note] if specs.note else ["Detected via xpu-smi"],
            ))
        return gpus
    except (json.JSONDecodeError, ValueError, TypeError):
        return []


def _detect_vulkan_gpus() -> list[GpuInfo]:
    """Universal Vulkan fallback via `vulkaninfo --summary` (accurate VRAM on AMD/Intel)."""
    if not shutil.which("vulkaninfo"):
        return []
    out = _run_cmd(["vulkaninfo", "--summary"], timeout=8.0)
    if not out:
        return []
    gpus: list[GpuInfo] = []
    cur_name: str | None = None
    cur_type: str = ""
    for line in out.splitlines():
        s = line.strip()
        if s.startswith("deviceName"):
            cur_name = s.split("=", 1)[-1].strip()
        elif s.startswith("deviceType"):
            cur_type = s.split("=", 1)[-1].strip()
            # Built-in graphics report no memory size here: planned on the processor.
            if cur_name and not any(kind in cur_type.upper() for kind in ("CPU", "VIRTUAL", "INTEGRATED")):
                lowered = cur_name.lower()
                vendor = (
                    "amd" if any(k in lowered for k in ("amd", "radeon")) else
                    "intel" if "intel" in lowered else
                    "nvidia" if "nvidia" in lowered else "unknown"
                )
                # Default heuristic VRAM when --summary omits heap size
                vram_gib = 8.0 if "DISCRETE" in cur_type.upper() else 4.0
                specs, is_est = lookup_gpu_specs(cur_name, vram_gib)
                gpus.append(GpuInfo(
                    index=len(gpus),
                    name=cur_name,
                    vendor=vendor,
                    vram_total_gib=vram_gib,
                    vram_free_gib=round(vram_gib * 0.88, 2),
                    vram_used_gib=round(vram_gib * 0.12, 2),
                    bandwidth_gbps=specs.bandwidth_gbps,
                    bandwidth_estimated=is_est,
                    has_tensor_cores=specs.has_tensor_cores,
                    supports_flash_attn=specs.supports_flash_attn,
                    notes=["Detected via vulkaninfo (verify exact VRAM if non-NVIDIA)"],
                ))
            cur_name = None
    return gpus


def detect_hardware_steps(disk_path: str | None = None):
    """Yield ``(step_key, detail_dict, elapsed_ms, hardware_partial)`` live as each probe completes."""
    import time

    t0 = time.perf_counter()
    cpu = _detect_cpu()
    yield ("cpu", f"{cpu.name} ({cpu.physical_cores}c/{cpu.logical_cores}t, {'AVX-512' if cpu.avx512 else ('AVX2' if cpu.avx2 else 'std')})", int((time.perf_counter() - t0) * 1000), cpu)

    t0 = time.perf_counter()
    ram = _detect_ram()
    flex = f" • {ram.layout_note}" if ram.layout_note else ""
    yield ("ram", f"{ram.available_gib:.1f} / {ram.total_gib:.1f} GiB free ({ram.ddr_generation or 'RAM'} {ram.speed_mt_s or '?'} MT/s, ~{ram.bandwidth_gbps:.1f} GB/s){flex}", int((time.perf_counter() - t0) * 1000), ram)

    t0 = time.perf_counter()
    gpus = _detect_nvidia_gpus()
    if not gpus:
        gpus = _detect_apple_gpu(ram.total_gib, ram.available_gib)
    if not gpus:
        gpus = _detect_amd_rocm_gpus()
    if not gpus:
        gpus = _detect_intel_xpu_gpus()
    if not gpus:
        gpus = _detect_windows_fallback_gpus()
    if not gpus and sys.platform.startswith("linux"):
        gpus = _detect_linux_amd_gpus()
    if not gpus:
        gpus = _detect_vulkan_gpus()
    if gpus:
        g0 = gpus[0]
        live = f", {g0.temp_c}°C, {g0.utilization_pct}% util" if g0.temp_c is not None else ""
        src = f" ({g0.source_tool})" if g0.source_tool else ""
        gpu_msg = f"{g0.name} — {g0.vram_free_gib:.2f} / {g0.vram_total_gib:.2f} GiB free ({g0.bandwidth_gbps:.0f} GB/s{live}){src}"
    else:
        gpu_msg = "No dedicated GPU detected (CPU-only mode)"
    yield ("gpu", gpu_msg, int((time.perf_counter() - t0) * 1000), gpus)

    t0 = time.perf_counter()
    disk = _detect_disk(disk_path)
    yield ("disk", f"{disk.free_gib:.1f} / {disk.total_gib:.1f} GiB free on {disk.path}", int((time.perf_counter() - t0) * 1000), disk)

    t0 = time.perf_counter()
    runtimes = _detect_runtimes()
    found = [
        n for n, p in (
            ("ollama", runtimes.ollama_path),
            ("llama.cpp", runtimes.llama_server_path or runtimes.llama_cli_path),
            ("lmstudio", runtimes.lmstudio_path),
            ("atomic-chat", runtimes.atomic_chat_path),
            ("unsloth", runtimes.unsloth_path),
            ("herdr", runtimes.herdr_path),
            ("jan", runtimes.jan_path),
            ("koboldcpp", runtimes.koboldcpp_path),
        ) if p
    ]
    yield ("runtimes", ", ".join(found) if found else "None found in PATH", int((time.perf_counter() - t0) * 1000), runtimes)


def detect_hardware(disk_path: str | None = None) -> HardwareInfo:
    """Scan local CPU, RAM, GPUs (CUDA/ROCm/XPU/Metal/Vulkan/WMI), disk, and runtimes."""
    results: dict[str, object] = {}
    for key, _, _, val in detect_hardware_steps(disk_path=disk_path):
        results[key] = val
    return HardwareInfo(
        os_name=platform.system(),
        os_version=platform.release(),
        cpu=results["cpu"],  # type: ignore[arg-type]
        ram=results["ram"],  # type: ignore[arg-type]
        gpus=results["gpu"],  # type: ignore[arg-type]
        disk=results["disk"],  # type: ignore[arg-type]
        runtimes=results["runtimes"],  # type: ignore[arg-type]
    )
