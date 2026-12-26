"""User-defined custom model storage (JSON)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import get_custom_models_path
from .models import ModelSpec


def load_custom_models(path: Path | None = None) -> list[ModelSpec]:
    target = path or get_custom_models_path()
    if not target.exists():
        return []
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            return []
        valid_fields = set(ModelSpec.__dataclass_fields__.keys())
        models: list[ModelSpec] = []
        for entry in raw:
            if not isinstance(entry, dict) or "id" not in entry:
                continue
            filtered = {k: v for k, v in entry.items() if k in valid_fields}
            models.append(ModelSpec(**filtered))
        return models
    except (OSError, json.JSONDecodeError, TypeError):
        return []


def save_custom_models(models: list[ModelSpec], path: Path | None = None) -> Path:
    target = path or get_custom_models_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    data: list[dict[str, Any]] = [m.to_dict() for m in models]
    target.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return target


def add_custom_model(spec: ModelSpec, path: Path | None = None) -> Path:
    models = [m for m in load_custom_models(path) if m.id.lower() != spec.id.lower()]
    models.append(spec)
    return save_custom_models(models, path)


def remove_custom_model(model_id: str, path: Path | None = None) -> bool:
    existing = load_custom_models(path)
    kept = [m for m in existing if m.id.lower() != model_id.strip().lower()]
    if len(kept) == len(existing):
        return False
    save_custom_models(kept, path)
    return True
