"""Persistent user configuration and calibration storage.

Stored in:
- Windows: %APPDATA%\\local-ai-fit\\config.json
- Linux/macOS: ~/.config/local-ai-fit/config.json (respects $XDG_CONFIG_HOME)
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def get_config_dir() -> Path:
    if sys.platform == "win32":
        base = os.environ.get("APPDATA")
        if base:
            return Path(base) / "local-ai-fit"
    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg:
        return Path(xdg) / "local-ai-fit"
    return Path.home() / ".config" / "local-ai-fit"


def get_config_path() -> Path:
    return get_config_dir() / "config.json"


def get_custom_models_path() -> Path:
    return get_config_dir() / "custom_models.json"


def get_hf_cache_path() -> Path:
    return get_config_dir() / "hf_cache.json"


@dataclass(slots=True)
class UserConfig:
    default_engine: str = "all"  # all | llama.cpp | ollama | lmstudio
    default_app: str = "auto"  # auto | lmstudio | atomic-chat | ollama | llama.cpp | unsloth-studio | herdr | ...
    default_harness: str = "auto"  # auto | opencode | aider | cline | continue | open-webui | ...
    default_use_case: str = "all"  # all | general | coding | reasoning | vision | fast
    default_priority: str = "balanced"  # balanced | quality | speed | context
    default_ctx: int | None = None  # None -> model's recommended_ctx
    default_kv_cache: str = "auto"  # auto | f16 | q8_0 | q4_0
    vram_reserve_gib: float = 0.25  # Extra safety headroom kept free on GPU
    ram_reserve_gib: float = 2.0  # Safety headroom kept free for OS
    n_parallel: int = 1  # Concurrent request slots (multiplies KV cache)
    use_total_vram: bool = False
    use_total_ram: bool = False
    disk_path: str | None = None  # Drive/folder where models are stored (e.g. D:\\)
    ollama_host: str = "http://127.0.0.1:11434"
    auto_sync_hf: bool = True  # Auto-fetches daily GitHub registry/models.json when stale
    auto_check_models: bool = True  # The dashboard looks once a day for newer versions of downloaded models
    hf_cache_ttl_hours: int = 24
    registry_url: str = "https://raw.githubusercontent.com/tonydetonyprime/What-The-LLM/main/registry/models.json"
    calibration_factor: float = 1.0  # Multiplier updated from real `laf bench`
    calibration_samples: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_VALID_CHOICES: dict[str, set[str]] = {
    "default_engine": {"all", "llama.cpp", "ollama", "lmstudio"},
    "default_app": {
        "auto", "lmstudio", "atomic-chat", "ollama", "llama.cpp",
        "unsloth-studio", "jan", "koboldcpp", "msty", "vllm", "herdr",
    },
    "default_harness": {
        "auto", "opencode", "claude-code", "codex", "aider", "cline", "continue", "open-webui",
        "anythingllm", "lmstudio-chat", "goose", "cherry-studio", "sillytavern", "herdr",
    },
    "default_use_case": {"all", "general", "coding", "reasoning", "vision", "fast"},
    "default_priority": {"balanced", "quality", "speed", "context"},
    "default_kv_cache": {"auto", "f16", "q8_0", "q4_0"},
}


def load_config() -> UserConfig:
    path = get_config_path()
    if not path.exists():
        return UserConfig()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return UserConfig()
        valid_fields = set(UserConfig.__dataclass_fields__.keys())
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        return UserConfig(**filtered)
    except (OSError, json.JSONDecodeError, TypeError):
        return UserConfig()


def save_config(cfg: UserConfig) -> Path:
    path = get_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def coerce_config_value(key: str, raw_value: str) -> Any:
    """Validate and cast a CLI string value into the right UserConfig field type."""
    if key not in UserConfig.__dataclass_fields__:
        raise KeyError(
            f"Unknown config key: {key!r}. Valid keys: {', '.join(k for k in UserConfig.__dataclass_fields__ if k != 'calibration_samples')}"
        )
    if key == "calibration_samples":
        raise ValueError("calibration_samples is managed automatically by `wtl bench --calibrate`.")

    val_s = raw_value.strip()
    if key in ("default_ctx", "disk_path") and val_s.lower() in ("none", "null", "auto", ""):
        return None
    if key == "default_ctx":
        v = int(val_s)
        if v < 256:
            raise ValueError("default_ctx must be >= 256")
        return v
    if key == "n_parallel":
        v = int(val_s)
        if v < 1 or v > 32:
            raise ValueError("n_parallel must be between 1 and 32")
        return v
    if key in ("vram_reserve_gib", "ram_reserve_gib"):
        v = float(val_s)
        if v < 0:
            raise ValueError(f"{key} must be >= 0")
        return round(v, 3)
    if key == "calibration_factor":
        v = float(val_s)
        if not (0.2 <= v <= 5.0):
            raise ValueError("calibration_factor must be between 0.2 and 5.0")
        return round(v, 4)
    if key in ("use_total_vram", "use_total_ram", "auto_sync_hf", "auto_check_models"):
        low = val_s.lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"Expected boolean for {key} (true/false)")
    if key == "hf_cache_ttl_hours":
        v = int(val_s)
        if v < 1 or v > 720:
            raise ValueError("hf_cache_ttl_hours must be between 1 and 720")
        return v
    if key in _VALID_CHOICES:
        low = val_s.lower()
        if low not in _VALID_CHOICES[key]:
            raise ValueError(f"Invalid value for {key}: {val_s!r}. Choices: {sorted(_VALID_CHOICES[key])}")
        return low
    return val_s


def reset_config() -> Path:
    cfg = UserConfig()
    return save_config(cfg)


def update_calibration(
    model_id: str,
    measured_tps: float,
    estimated_tps: float,
    engine: str,
) -> tuple[UserConfig, float]:
    """Blend a real benchmark measurement into the rolling calibration factor."""
    if estimated_tps <= 0 or measured_tps <= 0:
        raise ValueError("Measured and estimated TPS must be > 0.")
    ratio = max(0.3, min(3.0, measured_tps / estimated_tps))
    cfg = load_config()
    samples = list(cfg.calibration_samples)[-9:]  # keep last 10
    samples.append(
        {
            "model": model_id,
            "engine": engine,
            "measured_tps": round(measured_tps, 2),
            "estimated_tps": round(estimated_tps, 2),
            "ratio": round(ratio, 4),
        }
    )
    cfg.calibration_samples = samples
    avg_factor = sum(float(s["ratio"]) for s in samples) / len(samples)
    cfg.calibration_factor = round(avg_factor, 4)
    save_config(cfg)
    return cfg, ratio
