"""Run the dashboard entirely inside a web page (the public website).

The site loads this package into Pyodide, in a web worker. There is no server:
:func:`api` answers the same requests as ``wtl web``, and the hardware comes
from the little a page is allowed to see. What a page cannot see (memory sizes)
is taken from a table or assumed, and said so in the notes shown to the visitor.

Everything except :func:`install` is plain Python and works anywhere.
"""

from __future__ import annotations

import concurrent.futures
import email.parser
import io
import json
import re
import urllib.error
import urllib.request
from typing import Any
from urllib.parse import parse_qs, urlparse

from . import hf_hub
from .calculator import estimate_fit
from .catalog import get_all_models
from .gpu_db import estimate_ram_bandwidth_gbps, lookup_gpu_specs
from .hf_sync import sync_from_registry
from .models import CpuInfo, DetectedRuntimes, DiskInfo, GpuInfo, HardwareInfo, RamInfo
from .provenance import badge
from .quant import get_quant
from .web_api import dispatch, options

# Video memory per model, in the matching order of gpu_db (longer names first).
# The flag marks names sold with several memory sizes, which the visitor should check.
_VRAM_GIB: tuple[tuple[str, int, bool], ...] = (
    ("rtx 5090", 32, False), ("rtx 5080", 16, False), ("rtx 5070 ti", 16, False), ("rtx 5070", 12, False),
    ("rtx 5060 ti", 16, True), ("rtx 5060", 8, False),
    ("rtx 4090 d", 24, False), ("rtx 4090 laptop", 16, False), ("rtx 4090", 24, False), ("rtx 4080 super", 16, False),
    ("rtx 4080 laptop", 12, False), ("rtx 4080", 16, False), ("rtx 4070 ti super", 16, False), ("rtx 4070 ti", 12, False),
    ("rtx 4070 super", 12, False), ("rtx 4070 laptop", 8, False), ("rtx 4070", 12, False), ("rtx 4060 ti", 8, True),
    ("rtx 4060 laptop", 8, False), ("rtx 4060", 8, False), ("rtx 4050 laptop", 6, False),
    ("rtx 3090 ti", 24, False), ("rtx 3090", 24, False), ("rtx 3080 ti", 12, False), ("rtx 3080 laptop", 8, True),
    ("rtx 3080", 10, True), ("rtx 3070 ti", 8, False), ("rtx 3070 laptop", 8, False), ("rtx 3070", 8, False),
    ("rtx 3060 ti", 8, False), ("rtx 3060 laptop", 6, False), ("rtx 3060", 12, True), ("rtx 3050", 8, True),
    ("rtx 2080 ti", 11, False), ("rtx 2080 super", 8, False), ("rtx 2080", 8, False), ("rtx 2070 super", 8, False),
    ("rtx 2070", 8, False), ("rtx 2060 super", 8, False), ("rtx 2060", 6, True),
    ("gtx 1660 ti", 6, False), ("gtx 1660 super", 6, False), ("gtx 1660", 6, False), ("gtx 1650 super", 4, False),
    ("gtx 1650", 4, False), ("gtx 1080 ti", 11, False), ("gtx 1080", 8, False), ("gtx 1070 ti", 8, False),
    ("gtx 1070", 8, False), ("gtx 1060", 6, True),
    ("rtx a6000", 48, False), ("rtx 6000 ada", 48, False), ("rtx a5000", 24, False), ("rtx a4500", 20, False),
    ("rtx a4000", 16, False), ("p40", 24, False), ("t4", 16, False), ("l40s", 48, False), ("l4", 24, False),
    ("a100", 40, True), ("h100", 80, False), ("h200", 141, False),
    ("rx 7900 xtx", 24, False), ("rx 7900 xt", 20, False), ("rx 7900 gre", 16, False), ("rx 7800 xt", 16, False),
    ("rx 7700 xt", 12, False), ("rx 7600 xt", 16, False), ("rx 7600", 8, False), ("rx 9070 xt", 16, False),
    ("rx 9070", 16, False), ("rx 6950 xt", 16, False), ("rx 6900 xt", 16, False), ("rx 6800 xt", 16, False),
    ("rx 6800", 16, False), ("rx 6700 xt", 12, False), ("rx 6600 xt", 8, False), ("rx 6600", 8, False),
    ("arc b580", 12, False), ("arc b570", 10, False), ("arc a770", 16, True), ("arc a750", 8, False),
)

_INTEGRATED = re.compile(r"uhd|iris|hd graphics|radeon graphics|radeon \d{3}m|vega \d+ graphics|arc graphics")
_SOFTWARE = re.compile(r"swiftshader|llvmpipe|basic render|software")

# A phone shares one memory between its system and the model. Counting half of it for the
# model is wtl's own cautious assumption, shown to the visitor.
PHONE_SHARE = 0.5
_PHONE_CTX = 4096
_PHONE_QUANT = "Q4_K_M"
# Families that phone apps built on llama.cpp can be expected to open.
_PHONE_FAMILIES = frozenset({"llama", "qwen2", "qwen3", "qwen35", "gemma", "gemma3", "gemma4", "phi3", "mistral"})

_hardware: HardwareInfo | None = None


# ------------------------------------------------------------------ what the page can see


def gpu_name(renderer: str) -> str:
    """The graphics card inside a WebGL renderer string such as ``ANGLE (NVIDIA, NVIDIA GeForce ..., D3D11)``."""
    name = renderer.replace(", or similar", "").replace("or similar", "").strip()
    wrapped = re.match(r"ANGLE \((.*)\)$", name)
    if wrapped:
        name = wrapped.group(1)
    while re.search(r"\([^()]*\)", name):  # (R), (TM), device ids, driver details
        name = re.sub(r"\s*\([^()]*\)", "", name)
    if wrapped and ", " in name:
        name = name.split(", ")[1]
    name = name.replace("ANGLE Metal Renderer: ", "")
    name = re.sub(r"\s*(Direct3D|OpenGL|Vulkan|D3D)\S*.*$", "", name)
    return " ".join(name.replace("/PCIe/SSE2", "").split())


def describe(seen: dict[str, Any]) -> dict[str, Any]:
    """Turn what a browser reports into a hardware profile, naming every assumption."""
    renderer = str(seen.get("renderer") or "")
    agent = str(seen.get("agent") or "")
    if phone := _phone_system(agent, int(seen.get("touch") or 0)):
        return _describe_phone(phone, seen)
    name = gpu_name(renderer)
    low = name.lower()
    notes: list[str] = []
    memory = seen.get("memory")
    ram = float(memory) if memory else 16.0
    notes.append(
        "The browser only gives a rounded figure for RAM, up to 32 GiB. Check it."
        if memory else "This browser does not report RAM: 16 GiB is assumed. Change it to yours."
    )
    threads = int(seen.get("cores") or 8)
    if not seen.get("cores"):
        notes.append("This browser does not report the processor: 8 threads are assumed.")

    gpu, vram, kind = name, 0.0, "dedicated"
    if not name or _SOFTWARE.search(low):
        gpu, kind = "", "unknown"
        notes.append("This browser hides the graphics card. Type yours below.")
    elif "apple" in low:
        kind = "apple"
        notes.append("Apple chips share memory: about three quarters of the RAM is usable by the GPU.")
        if low == "apple gpu":
            notes.append("The browser does not name the chip. Type it below, for example Apple M3 Pro.")
    elif _INTEGRATED.search(low):
        gpu, kind = "", "integrated"
        notes.append(f"{name} is integrated graphics: models are planned on the processor.")
    else:
        match = next((entry for entry in _VRAM_GIB if entry[0] in low), None)
        if match:
            vram = float(match[1])
            if match[2]:
                notes.append(f"{name} exists with several memory sizes. Check the video memory.")
        else:
            vram = 8.0
            notes.append(f"The video memory of {name} is not known here: 8 GiB is assumed.")
    if "or similar" in renderer:
        notes.append("This browser only gives an approximate graphics card name. Check it.")

    os_name = next((label for key, label in (("Windows", "Windows"), ("Mac OS", "Darwin"), ("Linux", "Linux")) if key in agent), "Unknown")
    return {"gpu": gpu, "vram": vram, "ram": ram, "cores": threads, "kind": kind, "os": os_name, "notes": notes}


def _phone_system(agent: str, touch: int) -> str:
    """``Android`` or ``iOS`` for a phone or a tablet, else an empty string."""
    if "Android" in agent:
        return "Android"
    # An iPad asks for the desktop site and calls itself a Mac, but it has a touch screen.
    if re.search(r"iPhone|iPad|iPod", agent) or ("Macintosh" in agent and touch > 1):
        return "iOS"
    return ""


def _describe_phone(system: str, seen: dict[str, Any]) -> dict[str, Any]:
    """A phone: no video card to guess, and a memory only its owner really knows."""
    # Browsers round this figure and cap it; never start above 8 on a phone.
    memory = min(8.0, float(seen.get("memory") or 0))
    note = (
        f"Your browser reports about {memory:g} GiB of memory, a rounded figure that can be far from the truth. Choose yours."
        if memory else "This phone does not tell web pages its memory: 4 GiB is assumed until you choose."
    )
    return {"gpu": "", "vram": 0.0, "ram": memory or 4.0, "cores": int(seen.get("cores") or 8),
            "kind": "phone", "os": system, "notes": [note]}


def phone_models(ram_gib: float) -> dict[str, Any]:
    """The models on our list that fit in the share of a phone's memory left to them.

    No speed is given: it depends on the phone's chip, which a page cannot see.
    """
    ram = min(64.0, max(1.0, ram_gib))
    budget = ram * PHONE_SHARE
    hardware = build_hardware({"kind": "phone", "ram": ram})
    quant = get_quant(_PHONE_QUANT)
    found = []
    for model in get_all_models():
        if model.family not in _PHONE_FAMILIES or not model.hf_gguf_repo or model.score_source == "estimated":
            continue
        # Only a file the publisher really lists: some repositories have no Q4_K_M at all.
        published = next((f for f in model.files or [] if f.get("quant") == _PHONE_QUANT), None)
        if not published:
            continue
        memory = estimate_fit(hardware, model, quant, ctx_size=_PHONE_CTX, kv_cache_type="f16", include_vision=False).memory
        if memory.total_gib > budget:
            continue
        found.append({
            "name": model.name, "repo": model.hf_gguf_repo, "quant": _PHONE_QUANT, "rank": model.quality_rank,
            "provenance": badge(model.hf_gguf_repo, model.license),
            "memory_gib": round(memory.total_gib, 1), "file_gib": round(published.get("size_gib") or memory.weights_gib, 1),
        })
    found.sort(key=lambda m: (-m["rank"], -m["memory_gib"]))
    return {"ram_gib": ram, "budget_gib": budget, "models": found[:8]}


def build_hardware(profile: dict[str, Any]) -> HardwareInfo:
    """A :class:`HardwareInfo` for the profile the visitor confirmed."""
    ram = max(2.0, float(profile.get("ram") or 16))
    threads = max(1, int(profile.get("cores") or 8))
    if profile.get("kind") == "phone":
        profile = {**profile, "gpu": "", "vram": 0}
    phone = profile.get("kind") == "phone"
    name = str(profile.get("gpu") or "").strip()
    apple = "apple" in name.lower() or bool(re.match(r"m\d\b", name.lower()))
    # macOS lets Metal use about three quarters of unified memory, as in native detection.
    vram = round(ram * 0.75, 2) if apple else float(profile.get("vram") or 0)
    gpus: list[GpuInfo] = []
    if name and vram > 0:
        specs, estimated = lookup_gpu_specs(name, vram)
        gpus.append(GpuInfo(
            index=0, name=name, vendor="apple" if apple else "browser", vram_total_gib=vram, vram_free_gib=vram,
            vram_used_gib=0.0, bandwidth_gbps=specs.bandwidth_gbps, bandwidth_estimated=estimated,
            has_tensor_cores=specs.has_tensor_cores, supports_flash_attn=specs.supports_flash_attn,
            unified_memory=apple, source_tool="browser",
        ))
    bandwidth, estimated = estimate_ram_bandwidth_gbps(None)
    return HardwareInfo(
        os_name=str(profile.get("os") or "Unknown"),
        os_version="",
        # AVX2 is not readable from a page; every x86 processor of the last decade has it.
        cpu=CpuInfo(f"Processor with {threads} threads", max(1, threads // 2), threads, avx2=not (apple or phone)),
        ram=RamInfo(total_gib=ram, available_gib=round(ram * (PHONE_SHARE if phone else 0.85), 2), bandwidth_gbps=bandwidth, bandwidth_estimated=estimated),
        gpus=gpus,
        disk=DiskInfo(path="", total_gib=0.0, free_gib=0.0),
        runtimes=DetectedRuntimes(),
    )


def known_gpus() -> list[dict[str, Any]]:
    """Card names offered in the form, with their video memory."""
    upper = {"rtx", "gtx", "rx", "xt", "xtx", "gre", "a100", "h100", "h200", "p40", "t4", "l4", "l40s"}
    pretty = []
    for name, vram, _ in _VRAM_GIB:
        words = [w.upper() if w in upper or re.fullmatch(r"[ab]\d{3,4}", w) else w.capitalize() for w in name.split()]
        pretty.append({"name": " ".join(words), "vram": vram})
    return pretty


# ------------------------------------------------------------------ calls made by the page


def configure(profile: str) -> str:
    """Use this hardware for the next requests and return the choices the page offers."""
    global _hardware
    _hardware = build_hardware(json.loads(profile))
    return json.dumps({**options(_hardware), "gpus": known_gpus()}, ensure_ascii=False)


def detect(seen: str) -> str:
    return json.dumps(describe(json.loads(seen)), ensure_ascii=False)


def api(url: str) -> str:
    """Answer ``/api/...?query`` like the local dashboard does."""
    if _hardware is None:
        return json.dumps({"error": "The page is still starting."})
    parsed = urlparse(url)
    query = parse_qs(parsed.query)
    if parsed.path == "/api/phone":
        try:
            ram = float(query.get("ram", ["4"])[0])
        except ValueError:
            ram = 4.0
        return json.dumps(phone_models(ram), ensure_ascii=False)
    _, payload = dispatch(parsed.path, query, _hardware)
    return json.dumps(payload, ensure_ascii=False)


def load_models(*urls: str) -> int:
    """Fill the model list from the first reachable registry file; 0 keeps the built-in catalog."""
    for url in urls:
        try:
            models, _ = sync_from_registry(registry_url=url, timeout=15.0)
            return len(models)
        except Exception:
            continue
    return 0


# ------------------------------------------------------------------ adapting Python to the browser


class _SerialExecutor:
    """Stands in for a thread pool: a page has no threads."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __enter__(self) -> _SerialExecutor:
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def map(self, fn: Any, *iterables: Any, **kwargs: Any) -> Any:
        return map(fn, *iterables)

    def submit(self, fn: Any, *args: Any, **kwargs: Any) -> concurrent.futures.Future[Any]:
        future: concurrent.futures.Future[Any] = concurrent.futures.Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except Exception as exc:
            future.set_exception(exc)
        return future


class _Response(io.BytesIO):
    def __init__(self, body: bytes, status: int, headers: Any) -> None:
        super().__init__(body)
        self.status = status
        self.headers = headers


def _urlopen(req: Any, data: Any = None, timeout: float | None = None, **kwargs: Any) -> _Response:
    """``urllib.request.urlopen`` over a synchronous request, which web workers allow."""
    from js import XMLHttpRequest  # type: ignore[import-not-found]

    url = req.full_url if isinstance(req, urllib.request.Request) else str(req)
    xhr = XMLHttpRequest.new()
    xhr.open("GET", url, False)
    xhr.responseType = "arraybuffer"
    # Only Range is forwarded: custom headers would be refused by the cross-origin check.
    wanted = req.get_header("Range") if isinstance(req, urllib.request.Request) else None
    if wanted:
        xhr.setRequestHeader("Range", wanted)
    if timeout:
        xhr.timeout = int(timeout * 1000)
    try:
        xhr.send()
    except Exception as exc:
        raise urllib.error.URLError(str(exc)) from None
    status = int(xhr.status)
    if status == 0:
        raise urllib.error.URLError("the request was blocked or timed out")
    headers = email.parser.Parser().parsestr(str(xhr.getAllResponseHeaders()))
    if status >= 400:
        raise urllib.error.HTTPError(url, status, str(xhr.statusText), headers, None)
    body = xhr.response.to_bytes() if xhr.response else b""
    return _Response(body, status, headers)


def install() -> None:
    """Adapt networking and thread pools; call once, inside the browser only."""
    urllib.request.urlopen = _urlopen
    hf_hub.ThreadPoolExecutor = _SerialExecutor  # type: ignore[misc,assignment]
