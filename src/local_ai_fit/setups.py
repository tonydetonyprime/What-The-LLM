"""Tested setups: a model's settings and test result, shared by people for their graphics card.

Shared entries come from strangers and are applied on other PCs, so only a few typed,
bounded values are kept. Nothing from an entry ever becomes a free command-line argument,
a path or an address.
"""

from __future__ import annotations

import json
import re
from typing import Any
from urllib.parse import urlencode

from .wiring import HARNESS_NEEDS

SCHEMA = 1
REPO_URL = "https://github.com/tonydetonyprime/What-The-LLM"

# setting -> (type, lowest, highest)
_NUMBERS: dict[str, tuple[type, float, float]] = {
    "context": (int, 512, 2_097_152),
    "gpu_layers": (int, 0, 999),
    "cpu_moe": (int, 0, 999),
    "total_layers": (int, 1, 999),
    "batch": (int, 16, 8192),
    "ubatch": (int, 16, 8192),
    "temperature": (float, 0.0, 2.0),
    "top_p": (float, 0.0, 1.0),
    "top_k": (int, 0, 1000),
    "min_p": (float, 0.0, 1.0),
    "repeat_penalty": (float, 0.5, 2.0),
}
_FLAGS = {
    "context": "-c", "gpu_layers": "-ngl", "cpu_moe": "--n-cpu-moe", "batch": "-b", "ubatch": "-ub", "temperature": "--temp",
    "top_p": "--top-p", "top_k": "--top-k", "min_p": "--min-p", "repeat_penalty": "--repeat-penalty",
}
_KV_TYPES = ("f16", "q8_0", "q4_0")
_TOOL_MODES = ("native", "generic", "broken")
_DATE = re.compile(r"20\d\d-[01]\d-[0-3]\d", re.ASCII)
_REPO = re.compile(r"[A-Za-z0-9][\w.-]{0,95}/[A-Za-z0-9][\w.-]{0,95}", re.ASCII)
_FILE = re.compile(r"(?:[\w.()+-]+/){0,3}[\w.()+-]+\.gguf", re.ASCII | re.IGNORECASE)


def _number(value: Any, kind: type, low: float, high: float) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not low <= value <= high or (kind is int and value != int(value)):
        return None
    return int(value) if kind is int else round(float(value), 4)


def clean_settings(raw: Any) -> dict[str, Any]:
    """The known settings with acceptable values; everything else is dropped."""
    if not isinstance(raw, dict):
        return {}
    clean: dict[str, Any] = {}
    for name, (kind, low, high) in _NUMBERS.items():
        value = _number(raw.get(name), kind, low, high)
        if value is not None:
            clean[name] = value
    if raw.get("kv") in _KV_TYPES:
        clean["kv"] = raw["kv"]
    for name in ("flash_attn", "reasoning_off"):
        if isinstance(raw.get(name), bool):
            clean[name] = raw[name]
    return clean


def _text(value: Any, limit: int) -> str:
    text = value if isinstance(value, str) else ""
    text = " ".join("".join(c if c.isprintable() else " " for c in text).split())
    return text[:limit]


def clean_setup(raw: Any) -> dict[str, Any]:
    """A shared setup reduced to its known fields. Raises ``ValueError`` when it is not usable."""
    if not isinstance(raw, dict) or raw.get("schema") != SCHEMA:
        raise ValueError("This is not a tested setup made by What The LLM.")
    repo, file = str(raw.get("repo") or ""), str(raw.get("file") or "")
    if not _REPO.fullmatch(repo) or not _FILE.fullmatch(file) or ".." in file or len(file) > 200:
        raise ValueError("The model must be a .gguf file of a Hugging Face repository.")
    engine = raw.get("engine")
    if engine not in ("llama.cpp", "lmstudio"):
        raise ValueError("Unknown engine.")
    settings = clean_settings(raw.get("settings"))
    if "context" not in settings:
        raise ValueError("The settings do not say which context length was used.")
    total = _number(raw.get("total"), int, 1, 20)
    passed = _number(raw.get("passed"), int, 0, total or 0)
    if total is None or passed is None:
        raise ValueError("The test result is missing.")
    ram = _number(raw.get("ram_gib"), float, 1, 4096)
    vram = _number(raw.get("vram_gib"), float, 0, 2048)
    cards = _number(raw.get("gpus"), int, 0, 16)
    if ram is None or vram is None or cards is None:
        raise ValueError("The memory sizes are missing.")
    return {
        "schema": SCHEMA,
        "gpu": _text(raw.get("gpu"), 80) or "CPU only",
        "gpus": cards,
        "vram_gib": vram,
        "ram_gib": ram,
        "os": raw.get("os") if raw.get("os") in ("Windows", "Linux", "Darwin") else "",
        "engine": engine,
        "uses_gpu": raw.get("uses_gpu") is True,
        "repo": repo,
        "file": file,
        "settings": settings,
        "passed": passed,
        "total": total,
        "tps": _number(raw.get("tps"), float, 0, 100_000),
        "tps_includes_prompt": raw.get("tps_includes_prompt") is True,
        "wtl": _text(raw.get("wtl"), 20),
        # Added later: older shared setups do not have them.
        "runtime": _text(raw.get("runtime"), 60),
        "date": raw["date"] if isinstance(raw.get("date"), str) and _DATE.fullmatch(raw["date"]) else "",
        "prefill_tps": _number(raw.get("prefill_tps"), float, 0, 1_000_000),
        "vram_used_gib": _number(raw.get("vram_used_gib"), float, 0, 2048),
        "gpu_watts": _number(raw.get("gpu_watts"), float, 5, 3000),
        "tool_mode": raw["tool_mode"] if raw.get("tool_mode") in _TOOL_MODES else "",
        "harness": raw["harness"] if isinstance(raw.get("harness"), str) and raw["harness"] in HARNESS_NEEDS else "",
        "speculative": raw["speculative"] if isinstance(raw.get("speculative"), bool) else None,
    }


def model_source(relative_path: str) -> tuple[str, str] | None:
    """``(repository, file)`` on Hugging Face of a model stored the usual way, else None.

    Understands the Hugging Face cache (``models--org--name/snapshots/<hash>/file``) and
    download folders laid out as ``publisher/repository/file``.
    """
    parts = [p for p in relative_path.replace("\\", "/").split("/") if p]
    cached = next((i for i, p in enumerate(parts) if p.startswith("models--")), None)
    if cached is not None:
        repo = parts[cached][len("models--"):].replace("--", "/", 1)
        file = "/".join(parts[cached + 3:]) if parts[cached + 1:cached + 2] == ["snapshots"] else ""
    elif len(parts) >= 3 and ":" not in parts[0]:
        repo, file = "/".join(parts[:2]), "/".join(parts[2:])
    else:
        return None
    return (repo, file) if _REPO.fullmatch(repo) and _FILE.fullmatch(file) else None


def settings_from_command(args: list[str]) -> dict[str, Any]:
    """The shareable part of a llama-server command line."""
    values = dict(zip(args, args[1:]))
    raw: dict[str, Any] = {}
    for name, flag in _FLAGS.items():
        try:
            raw[name] = float(values[flag])
        except (KeyError, ValueError):
            continue
    raw["kv"] = values.get("-ctk", "f16")
    if values.get("-fa") in ("on", "off"):
        raw["flash_attn"] = values["-fa"] == "on"
    raw["reasoning_off"] = values.get("--reasoning") == "off" or values.get("--reasoning-budget") == "0"
    return clean_settings(raw)


def apply_to_command(args: list[str], settings: dict[str, Any], supported: frozenset[str] = frozenset()) -> list[str]:
    """``args`` (a llama-server command tuned for this PC) with a shared setup's values."""
    out = list(args)
    settings = clean_settings(settings)

    def drop(flag: str) -> None:
        while flag in out:
            i = out.index(flag)
            del out[i:i + 2]

    def put(flag: str, value: Any) -> None:
        if flag in out:
            out[out.index(flag) + 1] = str(value)
        else:
            out.extend((flag, str(value)))

    for name, flag in _FLAGS.items():
        if name in settings:
            put(flag, settings[name])
    if "kv" in settings:
        drop("-ctk")
        drop("-ctv")
        if settings["kv"] != "f16":
            put("-ctk", settings["kv"])
            put("-ctv", settings["kv"])
            put("-fa", "on")  # A quantized V cache needs it.
    if "flash_attn" in settings and settings.get("kv", "f16") == "f16":
        put("-fa", "on" if settings["flash_attn"] else "off")
    if "reasoning_off" in settings:
        drop("--reasoning")
        drop("--reasoning-budget")
        if settings["reasoning_off"]:
            modern = not supported or "--reasoning" in supported
            put("--reasoning" if modern else "--reasoning-budget", "off" if modern else "0")
    return out


def share_url(setup: dict[str, Any], name: str) -> str:
    """The prefilled GitHub form; nothing is sent until the person submits it there."""
    query = {
        "template": "share-setup.yml",
        "title": f"[Setup] {name} on {setup['gpu']}"[:200],
        "setup": json.dumps(setup, indent=1),
    }
    return f"{REPO_URL}/issues/new?{urlencode(query)}"
