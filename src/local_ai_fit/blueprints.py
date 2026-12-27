"""Blueprints: a setup described by what it is for, resolved for the PC that imports it.

A blueprint holds no file name and no command: only the use, typed inputs and a few bounded
choices. The model file, context, cache and app settings are computed on each PC, so two
machines get different, correct configurations from the same blueprint. It is JSON, checked
field by field, so a shared one can never slip a command into what gets run.
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from . import language
from .config import get_config_dir, load_config
from .models import FitResult, HardwareInfo
from .service import analyze_catalog
from .setups import REPO_URL
from .tuning import APPS, build_tuning, env_script
from .wiring import HARNESS_NEEDS

USE_CASES = ("general", "coding", "reasoning", "vision", "fast")
PRIORITIES = ("speed", "balanced", "quality")
_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,39}")
_SAMPLING = {"temperature": (0.0, 2.0), "top_p": (0.0, 1.0), "top_k": (0, 200), "min_p": (0.0, 1.0), "repeat_penalty": (0.5, 2.0)}


def _inputs(context: int, agent: str = "") -> dict[str, Any]:
    inputs = {
        "app": {"default": "auto", "about": "Program that will run the model"},
        "context": {"default": context, "about": "Tokens the model reads at once"},
        "priority": {"default": "balanced", "about": "speed, balanced or quality"},
        "memory_gib": {"default": 0, "about": "Memory the model may use in GiB; 0 means all this PC has"},
        "language": {"default": "en", "about": "Language you work in, to count pages"},
    }
    if agent:
        inputs["agent"] = {"default": agent, "about": "Coding assistant that will use the model"}
    return inputs


BUILTIN: dict[str, dict[str, Any]] = {b["name"]: b for b in (
    {
        "schema": 1, "name": "coding-agent", "title": "Coding assistant",
        "about": "A model that can call tools, a long context, and your assistant already pointed at it.",
        "inputs": _inputs(65536, "opencode"), "model": {"use_case": "coding", "tools": True}, "sampling": {},
    },
    {
        "schema": 1, "name": "json-extraction", "title": "Pull data out of text",
        "about": "Short answers that stay the same each time, to turn documents into JSON.",
        "inputs": _inputs(8192), "model": {"use_case": "general", "tools": False}, "sampling": {"temperature": 0.0},
    },
    {
        "schema": 1, "name": "documents", "title": "Ask your documents",
        "about": "A long context to read pages and answer about them, in your language.",
        "inputs": _inputs(32768), "model": {"use_case": "general", "tools": False}, "sampling": {"temperature": 0.3},
    },
)}

_INPUT_NAMES = ("app", "agent", "context", "priority", "memory_gib", "language")


def check_value(name: str, value: Any) -> Any:
    """``value`` for the input ``name``, or ValueError when it is not one it can take."""
    if name == "app" and value in ("auto", *APPS):
        return value
    if name == "agent" and value in ("", "none", *HARNESS_NEEDS):
        return "" if value == "none" else value
    if name == "priority" and value in PRIORITIES:
        return value
    if name == "language" and value in language.NAMES:
        return value
    if name == "context":
        number = int(value)
        if 2048 <= number <= 1_048_576:
            return number
    if name == "memory_gib":
        number = float(value)
        if 0 <= number <= 4096:
            return number
    raise ValueError(f"'{value}' is not a possible value of '{name}'.")


def clean_blueprint(raw: Any) -> dict[str, Any]:
    """The blueprint with only its known fields, each checked."""
    if not isinstance(raw, dict) or raw.get("schema") != 1:
        raise ValueError("This is not a blueprint (schema 1).")
    name = str(raw.get("name") or "")
    if not _NAME.fullmatch(name):
        raise ValueError("A blueprint name is made of small letters, digits and dashes (40 at most).")
    text = lambda key, limit: " ".join(str(raw.get(key) or "").replace("<", "").replace(">", "").split())[:limit]  # noqa: E731
    model = raw.get("model") if isinstance(raw.get("model"), dict) else {}
    if model.get("use_case") not in USE_CASES:
        raise ValueError(f"model.use_case must be one of: {', '.join(USE_CASES)}.")
    given = raw.get("inputs") if isinstance(raw.get("inputs"), dict) else {}
    inputs = _inputs(8192)
    for key, spec in given.items():
        if key not in _INPUT_NAMES or not isinstance(spec, dict):
            raise ValueError(f"Unknown input '{key}'. Possible: {', '.join(_INPUT_NAMES)}.")
        inputs[key] = {"default": check_value(key, spec.get("default")), "about": str(spec.get("about") or "")[:120]}
    sampling = raw.get("sampling") if isinstance(raw.get("sampling"), dict) else {}
    kept = {}
    for key, value in sampling.items():
        if key not in _SAMPLING or isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Unknown sampling setting '{key}'.")
        low, high = _SAMPLING[key]
        if not low <= value <= high:
            raise ValueError(f"{key} must be between {low} and {high}.")
        kept[key] = value
    return {
        "schema": 1, "name": name, "title": text("title", 80) or name, "about": text("about", 300), "inputs": inputs,
        "model": {"use_case": model["use_case"], "tools": bool(model.get("tools"))}, "sampling": kept,
    }


def _pick(results: list[FitResult], priority: str) -> FitResult:
    if priority == "speed":
        on_card = [r for r in results if r.fit_tier in ("optimal_gpu", "tight_gpu") and r.quant.bpw >= 4] or results
        return max(on_card, key=lambda r: r.speed.decode_tps)
    if priority == "quality":
        return max(results, key=lambda r: (r.model.quality_rank, r.quant.bpw))
    return results[0]  # The catalog's own balance of quality, speed and fit.


def resolve(
    blueprint: dict[str, Any], hw: HardwareInfo, values: dict[str, Any] | None = None, *, use_total_vram: bool = True,
) -> dict[str, Any]:
    """The exact setup of ``blueprint`` on ``hw``, with the inputs in ``values`` over its defaults."""
    chosen = {key: spec["default"] for key, spec in blueprint["inputs"].items()}
    for key, value in (values or {}).items():
        if key not in chosen:
            raise ValueError(f"This blueprint has no input '{key}'. It has: {', '.join(chosen)}.")
        chosen[key] = check_value(key, value)
    use, context = blueprint["model"]["use_case"], chosen["context"]
    agent = chosen.get("agent") or None
    mode = {"speed": "speed", "balanced": "balanced", "quality": "quality"}[chosen["priority"]]
    cfg = load_config()
    _, results = analyze_catalog(hw, use_case=use, ctx_size=context, priority=mode, use_total_vram=use_total_vram, config=cfg)
    warnings = []
    if blueprint["model"]["tools"]:  # Models known to call tools, else those nobody has checked yet.
        results = [r for r in results if r.model.supports_tools] or [r for r in results if r.model.supports_tools is None]
    if chosen["memory_gib"]:
        results = [r for r in results if r.memory.total_gib <= chosen["memory_gib"]]
    results = [r for r in results if r.model.max_ctx >= context]
    if not results:
        raise ValueError("No model of the list fits these inputs on this PC. Ask for a shorter context or more memory.")
    fit = _pick(results, chosen["priority"])
    profile = build_tuning(
        hw, fit.model, app=chosen["app"], harness=agent, use_case=use, ctx_size=context, quant_name=fit.quant.name,
        priority=mode, use_total_vram=use_total_vram, vram_reserve_gib=cfg.vram_reserve_gib, ram_reserve_gib=cfg.ram_reserve_gib,
        calibration_factor=cfg.calibration_factor,
    )
    fit = profile.fit
    if agent and context < HARNESS_NEEDS[agent].min_ctx:
        warnings.append(f"{agent} asks for at least {HARNESS_NEEDS[agent].min_ctx:,} tokens of context.")
    read_seconds = context / max(1.0, fit.speed.prefill_tps)
    if read_seconds > 90:
        warnings.append(f"Reading a full context takes about {round(read_seconds / 60)} min here (estimate): "
                        "a shorter context answers much sooner.")
    if blueprint["model"]["tools"] and not fit.model.supports_tools:
        warnings.append("Nothing says this model can call tools: check it with wtl test before relying on it.")
    if fit.fit_tier not in ("optimal_gpu", "tight_gpu"):
        warnings.append("Part of the model runs on the processor: expect it to be slower.")
    sampling = {k: v for k, v in profile.sampling.to_dict().items() if k in _SAMPLING and v is not None}
    sampling.update(blueprint["sampling"])
    ratio = language.PUBLISHED.get(chosen["language"], (None,))[0]
    pages = language.budget(chosen["language"], ratio, fit.ctx_size).pages if ratio else None
    file = next((f["file"] for f in fit.model.files if f.get("quant") == fit.quant.name), None)
    return {
        "blueprint": blueprint["name"], "inputs": chosen, "os": hw.os_name,
        "model": {"id": fit.model.id, "name": fit.model.name, "repo": fit.model.hf_gguf_repo, "quant": fit.quant.name, "file": file},
        "app": profile.app.id, "context": fit.ctx_size, "kv": fit.kv_cache_type,
        "gpu_layers": f"{fit.n_gpu_layers} of {fit.total_layers}", "memory_gib": round(fit.memory.total_gib, 1),
        "tokens_per_second": fit.speed.range_text() + " (estimate)", "pages": pages,
        "sampling": sampling, "settings": [{"name": s.name, "value": s.value, "why": s.why} for s in profile.settings],
        "env": profile.env, "commands": profile.commands,
        # Only the scripts this system can run.
        "files": [f.to_dict() for f in profile.files if not f.name.endswith(".sh" if hw.os_name == "Windows" else ".ps1")],
        "warnings": [*warnings, *profile.warnings],
    }


def summary(resolved: dict[str, Any]) -> dict[str, str]:
    """The lines compared when a blueprint is applied again."""
    model = resolved["model"]
    out = {
        "model": f"{model['name']} {model['quant']}", "file": str(model.get("file") or "?"), "app": resolved["app"],
        "context": f"{resolved['context']:,}", "cache type": str(resolved["kv"]), "layers on the graphics card": resolved["gpu_layers"],
    }
    out.update({f"sampling {k}": str(v) for k, v in resolved["sampling"].items()})
    out.update({s["name"]: str(s["value"]) for s in resolved["settings"]})
    out.update({f"variable {k}": v for k, v in resolved["env"].items()})
    return out


def diff(before: dict[str, str], after: dict[str, str]) -> list[str]:
    out = []
    for key in dict.fromkeys([*before, *after]):
        old, new = before.get(key), after.get(key)
        if old != new:
            out.append(f"{key}: {old if old is not None else '(not set)'} -> {new if new is not None else '(removed)'}")
    return out


# --------------------------------------------------------------------------- kept on this PC


def _folder() -> Path:
    return get_config_dir() / "blueprints"


def imported() -> dict[str, dict[str, Any]]:
    out = {}
    for path in sorted(_folder().glob("*.json")) if _folder().is_dir() else []:
        if path.name.endswith(".applied.json"):
            continue
        try:
            blueprint = clean_blueprint(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
        out[blueprint["name"]] = blueprint
    return out


def save_imported(blueprint: dict[str, Any]) -> Path:
    if blueprint["name"] in BUILTIN:
        raise ValueError(f"'{blueprint['name']}' is the name of a built-in blueprint; give yours another name.")
    _folder().mkdir(parents=True, exist_ok=True)
    path = _folder() / f"{blueprint['name']}.json"
    path.write_text(json.dumps(blueprint, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def last_applied(name: str) -> dict[str, Any] | None:
    try:
        data = json.loads((_folder() / f"{name}.applied.json").read_text(encoding="utf-8"))
        return data if isinstance(data.get("summary"), dict) else None
    except (OSError, ValueError, AttributeError):
        return None


def remember(name: str, resolved: dict[str, Any]) -> None:
    _folder().mkdir(parents=True, exist_ok=True)
    data = {"date": date.today().isoformat(), "summary": summary(resolved)}
    (_folder() / f"{name}.applied.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def start_script(resolved: dict[str, Any]) -> dict[str, str]:
    """The commands as a script for the system the setup was computed for."""
    body = "\n".join([env_script(resolved["env"], "powershell" if resolved["os"] == "Windows" else "bash"), *resolved["commands"]]).strip()
    if resolved["os"] == "Windows":
        return {"name": "start.ps1", "content": body + "\n"}
    return {"name": "start.sh", "content": "#!/usr/bin/env bash\n" + body + "\n"}


def write_files(resolved: dict[str, Any], folder: Path, force: bool = False) -> tuple[list[str], list[str]]:
    """Write the configuration files; a file that exists is kept unless ``force``."""
    folder.mkdir(parents=True, exist_ok=True)
    files = [*resolved["files"], start_script(resolved)]
    written, kept = [], []
    for item in files:
        target = folder / Path(item["name"]).name
        if target.exists() and not force:
            kept.append(str(target))
            continue
        target.write_text(item["content"], encoding="utf-8")
        written.append(str(target))
    return written, kept


def share_url(blueprint: dict[str, Any]) -> str:
    query = {"template": "share-blueprint.yml", "title": f"[Blueprint] {blueprint['title']}"[:200],
             "blueprint": json.dumps(blueprint, indent=1, ensure_ascii=False)}
    return f"{REPO_URL}/issues/new?{urlencode(query)}"
