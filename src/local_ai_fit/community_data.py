"""The reports people shared, read from the project's GitHub and kept on this PC.

Offline, or when GitHub cannot be reached, the last copy is used; without one there are
simply no reports. Entries are cleaned again here: they were typed by strangers.
"""

from __future__ import annotations

import json
import time
import urllib.request
from typing import Any

from .config import get_config_dir, load_config
from .reports import advice, agent_matrix
from .blueprints import clean_blueprint
from .doctor import TITLES
from .wanted import clean_entry, order
from .language import clean_report
from .setups import clean_setup

SETUPS_URL = "https://raw.githubusercontent.com/tonydetonyprime/What-The-LLM/main/registry/setups.json"
TRAPS_URL = "https://raw.githubusercontent.com/tonydetonyprime/What-The-LLM/main/registry/traps.json"
WORDS_URL = "https://raw.githubusercontent.com/tonydetonyprime/What-The-LLM/main/registry/words.json"
BLUEPRINTS_URL = "https://raw.githubusercontent.com/tonydetonyprime/What-The-LLM/main/registry/blueprints.json"
WANTED_URL = "https://raw.githubusercontent.com/tonydetonyprime/What-The-LLM/main/registry/wanted.json"
_TTL_SECONDS = 6 * 3600
_MAX_BYTES = 5_000_000


def _clean(payload: Any) -> list[dict[str, Any]]:
    entries = payload.get("setups") if isinstance(payload, dict) else None
    out = []
    for raw in entries if isinstance(entries, list) else []:
        try:
            setup = clean_setup(raw)
        except (ValueError, TypeError):
            continue
        out.append({**setup, "author": str(raw.get("author") or "")[:60], "created_at": str(raw.get("created_at") or "")[:20]})
    return out


def _shared(url: str, name: str, offline: bool, timeout: float) -> Any:
    """A published list, read from the copy kept on this PC and refreshed every few hours."""
    cache = get_config_dir() / name
    try:
        fresh = time.time() - cache.stat().st_mtime < _TTL_SECONDS
    except OSError:
        fresh = False
    # Turning off automatic updates also turns off reading what others shared.
    if not offline and not fresh and load_config().auto_sync_hf:
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "wtl-client"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = response.read(_MAX_BYTES)
            json.loads(body)  # Never overwrite a good copy with something unreadable.
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(body)
        except (OSError, ValueError):
            pass
    try:
        return json.loads(cache.read_bytes())
    except (OSError, ValueError):
        return None


def load_reports(offline: bool = False, timeout: float = 4.0) -> list[dict[str, Any]]:
    return _clean(_shared(SETUPS_URL, "reports.json", offline, timeout))


def load_traps(offline: bool = False, timeout: float = 4.0) -> list[dict[str, Any]]:
    """How many people with each computer found each silent loss."""
    payload = _shared(TRAPS_URL, "traps.json", offline, timeout)
    entries = payload.get("boards") if isinstance(payload, dict) else None
    out = []
    for raw in entries if isinstance(entries, list) else []:
        try:
            counts = {k: int(v) for k, v in raw["losses"].items() if k in TITLES}
            out.append({"board": str(raw["board"])[:80], "os": str(raw["os"])[:10], "people": int(raw["people"]), "losses": counts})
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
    return out


def load_words(offline: bool = False, timeout: float = 4.0) -> list[dict[str, Any]]:
    """Tokens per word that others counted, by model."""
    payload = _shared(WORDS_URL, "words.json", offline, timeout)
    entries = payload.get("models") if isinstance(payload, dict) else None
    out = []
    for raw in entries if isinstance(entries, list) else []:
        try:
            out.append({**clean_report(raw), "people": int(raw["people"])})
        except (KeyError, TypeError, ValueError):
            continue
    return out


def load_blueprints(offline: bool = False, timeout: float = 4.0) -> list[dict[str, Any]]:
    """Blueprints others shared, each checked again here."""
    payload = _shared(BLUEPRINTS_URL, "shared_blueprints.json", offline, timeout)
    entries = payload.get("blueprints") if isinstance(payload, dict) else None
    out = []
    for raw in entries if isinstance(entries, list) else []:
        try:
            out.append({"blueprint": clean_blueprint(raw["blueprint"]), "author": str(raw.get("author") or "")[:60],
                        "up": int(raw.get("up") or 0)})
        except (KeyError, TypeError, ValueError):
            continue
    return out


def load_wanted(offline: bool = False, timeout: float = 4.0) -> list[dict[str, Any]]:
    """The wanted board, each request checked again here."""
    payload = _shared(WANTED_URL, "wanted.json", offline, timeout)
    entries = payload.get("requests") if isinstance(payload, dict) else None
    out = []
    for raw in entries if isinstance(entries, list) else []:
        try:
            out.append(clean_entry(raw))
        except (ValueError, TypeError):
            continue
    return order(out)


def load_followed() -> dict[str, Any]:
    """The models this person uses, and what they were already told about."""
    try:
        raw = json.loads((get_config_dir() / "followed.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raw = {}
    raw = raw if isinstance(raw, dict) else {}
    texts = lambda key: [x for x in raw.get(key) or [] if isinstance(x, str)]  # noqa: E731
    seen_at = raw.get("seen_at")
    return {"models": texts("models"), "seen_models": texts("seen_models"), "seen_at": seen_at if isinstance(seen_at, str) else ""}


def save_followed(state: dict[str, Any]) -> None:
    path = get_config_dir() / "followed.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def add_report_advice(profile: Any, offline: bool = False) -> None:
    """Make proposed settings say what people saw with this model in this program."""
    model = profile.fit.model
    repo = model.hf_gguf_repo or model.name
    matrix = agent_matrix(load_reports(offline=offline))
    warnings, notes = advice(matrix, repo, profile.app.id, profile.fit.ctx_size)
    profile.warnings.extend(warnings)
    profile.notes.extend(notes)
