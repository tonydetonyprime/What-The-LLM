"""Live Hugging Face Hub sync & search engine (zero external dependencies).

Fetches trending and recent GGUF LLMs straight from the public Hugging Face
REST API (`https://huggingface.co/api/models`), enriches architecture fields
from `config.json` when publicly accessible, deduplicates forks/quant mirrors,
and persists results in `%APPDATA%/local-ai-fit/hf_cache.json` (or XDG).
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

from . import __version__
from .config import get_hf_cache_path
from .hf_hub import enrich_models
from .models import ModelSpec

_HF_API = "https://huggingface.co/api/models"
_USER_AGENT = f"what-the-llm/{__version__}"
DEFAULT_REGISTRY_URL = "https://raw.githubusercontent.com/tonydetonyprime/What-The-LLM/main/registry/models.json"

_TRUSTED_PUBLISHERS: tuple[str, ...] = (
    "unsloth",
    "bartowski",
    "ggml-org",
    "Qwen",
    "google",
    "nvidia",
    "meta-llama",
    "mistralai",
    "deepseek-ai",
    "openai",
    "zai-org",
    "microsoft",
)

# Skip spam/uncensored duplicate forks when ranking base models during auto-sync.
_NOISE_TOKENS: tuple[str, ...] = (
    "abliterated",
    "heretic",
    "obliterated",
    "uncensored",
    "chips-",
    "unbound",
    "cloudroom",
    "gsq-rco",
    "mmproj",
    "lora",
    "adapter",
    "imatrix",
    "lilicorr",
    "projector",
    "draft",
    "quant-test",
    "test",
)


def _fetch_json(url: str, timeout: float = 10.0) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _canonical_base_name(repo_id: str) -> str:
    """Normalize repo names so forks/mirrors of the same model collapse together."""
    name = repo_id.split("/", 1)[-1].lower()
    for suffix in ("-gguf", "-ud-gguf", "-it", "-instruct", "-chat", "-preview", "-base", "-exp"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    name = re.sub(r"[^a-z0-9.]+", "-", name).strip("-")
    return name


def _extract_moe_params(repo_name: str, total_b: float) -> tuple[bool, float | None]:
    """Extract active parameter count from MoE naming like '35B-A3B', '26B-A4B', '122B-A10B'."""
    m = re.search(r"(\d+(?:\.\d+)?)b[-_ ]?a(\d+(?:\.\d+)?)b", repo_name, flags=re.IGNORECASE)
    if m:
        active = float(m.group(2))
        if 0.2 <= active < max(total_b, active + 0.1):
            return True, active
    return False, None


def _guess_use_cases(repo_id: str, pipeline_tag: str | None) -> list[str]:
    low = repo_id.lower()
    uc: list[str] = []
    if any(k in low for k in ("coder", "code", "devstral", "codestral", "fable")):
        uc.append("coding")
    if any(k in low for k in ("r1", "think", "reason", "gpt-oss", "deepseek", "qwen3.5", "qwen4")):
        uc.append("reasoning")
    if pipeline_tag == "image-text-to-text" or any(k in low for k in ("vision", "vl", "gemma-4", "gemma-3", "muse")):
        uc.append("vision")
    if "general" not in uc:
        uc.append("general")
    if any(k in low for k in ("0.6b", "0.8b", "1b", "1.7b", "2b", "e2b", "3b", "4b", "e4b")):
        uc.append("fast")
    return uc


def _estimate_quality_rank(params_b: float, active_b: float, release_date: str | None, downloads: int | None) -> float:
    """Guess a capability score (0..100) for a model that has no benchmark result.

    The guess comes from size, recency and adoption only, so it stays below the
    measured models of the same size: an untested upload must not be recommended
    over one that was evaluated. Wide adoption raises the ceiling a little.
    """
    import math

    # Effective intelligence scales with both active and total params (MoE bonus).
    eff = (active_b ** 0.45) * (params_b ** 0.55)
    base = 44.0 + 9.0 * math.log2(max(1.0, eff) + 1.0)
    if release_date and release_date >= "2026-06":
        base += 4.0
    elif release_date and release_date >= "2026-01":
        base += 3.0
    elif release_date and release_date >= "2025-06":
        base += 1.0
    adoption = downloads or 0
    ceiling = 90.0 if adoption >= 1_000_000 else 87.0 if adoption >= 100_000 else 84.0
    return round(min(ceiling, max(40.0, base)), 1)


def _guess_base_repo(gguf_repo: str) -> str | None:
    """Map e.g. 'unsloth/gemma-4-12b-it-GGUF' -> plausible base config repo if known."""
    slug = gguf_repo.split("/", 1)[-1]
    clean = re.sub(r"[-_](?:UD[-_])?GGUF$", "", slug, flags=re.IGNORECASE)
    low = clean.lower()
    if low.startswith("gemma-4"):
        return f"google/{clean}"
    if low.startswith("qwen"):
        return f"Qwen/{clean}"
    if low.startswith("gpt-oss"):
        return f"openai/{clean}"
    if low.startswith("llama-"):
        return f"meta-llama/{clean}"
    if low.startswith(("mistral", "devstral", "codestral")):
        return f"mistralai/{clean}"
    if low.startswith("deepseek"):
        return f"deepseek-ai/{clean}"
    return None


def _try_fetch_config_details(repo_id: str) -> dict[str, Any]:
    """Best-effort fetch of public `config.json` from base model repo."""
    base = _guess_base_repo(repo_id)
    if not base:
        return {}
    url = f"https://huggingface.co/{base}/raw/main/config.json"
    try:
        raw = _fetch_json(url, timeout=4.5)
    except Exception:
        return {}
    tc = raw.get("text_config") or raw
    if not isinstance(tc, dict):
        return {}
    lt = tc.get("layer_types") or []
    counts = Counter(lt) if isinstance(lt, list) else Counter()
    out: dict[str, Any] = {}
    for src, dst in (
        ("num_hidden_layers", "n_layers"),
        ("num_key_value_heads", "n_kv_heads"),
        ("head_dim", "head_dim"),
        ("hidden_size", "n_embd"),
        ("vocab_size", "vocab_size"),
        ("max_position_embeddings", "max_ctx"),
        ("sliding_window", "sliding_window"),
    ):
        val = tc.get(src)
        if isinstance(val, int) and val > 0:
            out[dst] = val
    experts = tc.get("num_experts") or tc.get("num_local_experts")
    top_k = tc.get("num_experts_per_tok") or tc.get("top_k_experts")
    if isinstance(experts, int) and experts > 1:
        out["n_experts"] = experts
    if isinstance(top_k, int) and top_k >= 1:
        out["n_active_experts"] = top_k
    if tc.get("kv_lora_rank"):
        out["kv_lora_rank"] = int(tc["kv_lora_rank"])
        out["qk_rope_head_dim"] = int(tc.get("qk_rope_head_dim") or 64)
        out["attention_type"] = "mla"
    if counts:
        if counts.get("linear_attention") and counts.get("full_attention"):
            out["n_kv_layers"] = int(counts["full_attention"])
        elif counts.get("sliding_attention") and counts.get("full_attention"):
            out["n_global_layers"] = int(counts["full_attention"])
    return out


def _repo_to_model_spec(item: dict[str, Any], fetch_config: bool = True) -> ModelSpec | None:
    repo_id = str(item.get("id") or "")
    if not repo_id:
        return None
    pipeline = item.get("pipeline_tag")
    if pipeline not in ("text-generation", "image-text-to-text", None):
        return None

    gguf = item.get("gguf") or {}
    total_params = gguf.get("total")
    if not total_params and isinstance(item.get("safetensors"), dict):
        total_params = item["safetensors"].get("total")
    params_b = float(total_params) / 1e9 if total_params else 0.0
    # Filter bogus/partial shards (e.g. mmproj or adapter repos showing 0.03B)
    if params_b < 0.45:
        return None
    # Sanity-check gguf.total against parameter size advertised in repo name (catches 1.1B draft heads named "74B-A9B"!)
    name_size_match = re.search(r"(?:^|[-_/])(\d+(?:\.\d+)?)b(?:[-_/]|$)", repo_id.lower())
    if name_size_match:
        claimed_b = float(name_size_match.group(1))
        if claimed_b >= 2.0 and (params_b < claimed_b * 0.45 or params_b > claimed_b * 2.5):
            return None

    arch = str(gguf.get("architecture") or "llama")
    max_ctx = int(gguf.get("context_length") or 32768)
    downloads = int(item.get("downloads") or 0)
    last_mod = str(item.get("lastModified") or "")
    release_date = last_mod[:7] if len(last_mod) >= 7 else None

    is_moe, active_b = _extract_moe_params(repo_id, params_b)
    # Sane architecture defaults scaled by parameter count if config.json isn't public
    if params_b <= 3.0:
        d_layers, d_kv, d_hd, d_embd = 28, 4, 128, 2048
    elif params_b <= 10.0:
        d_layers, d_kv, d_hd, d_embd = 32, 4, 128, 4096
    elif params_b <= 35.0:
        d_layers, d_kv, d_hd, d_embd = 48, 8, 128, 4096
    else:
        d_layers, d_kv, d_hd, d_embd = 64, 8, 128, 6144

    details = _try_fetch_config_details(repo_id) if fetch_config else {}
    n_layers = int(details.get("n_layers", d_layers))
    n_kv_heads = int(details.get("n_kv_heads", d_kv))
    head_dim = int(details.get("head_dim", d_hd))
    n_embd = int(details.get("n_embd", d_embd))
    vocab_size = int(details.get("vocab_size", 151936))
    max_ctx = int(details.get("max_ctx", max_ctx))
    n_experts = details.get("n_experts")
    n_active_experts = details.get("n_active_experts")
    if n_experts and not is_moe:
        is_moe = True
        if active_b is None and n_active_experts:
            active_b = round(max(0.5, params_b * (0.12 + 0.88 * (n_active_experts / n_experts))), 2)

    slug = _canonical_base_name(repo_id)
    pretty = re.sub(r"[-_](?:UD[-_])?GGUF$", "", repo_id.split("/", 1)[-1], flags=re.IGNORECASE).replace("-", " ")
    eff_active = active_b if active_b is not None else params_b
    attn_type = details.get("attention_type") or ("mqa" if n_kv_heads == 1 else "gqa")
    from .benchmarks_db import lookup_benchmark_score

    bench_score, score_src = lookup_benchmark_score(repo_id)
    quality_rank = bench_score if bench_score is not None else _estimate_quality_rank(params_b, eff_active, release_date, downloads)
    use_cases = _guess_use_cases(repo_id, pipeline)
    mmproj_gib = (0.65 if params_b < 10 else 0.95) if "vision" in use_cases else 0.0

    return ModelSpec(
        id=f"hf-{slug}" if not slug.startswith(("gemma", "qwen", "llama", "deepseek", "gpt-oss", "muse", "nemotron")) else slug,
        name=pretty,
        family=arch,
        params_b=round(params_b, 2),
        active_params_b=round(active_b, 2) if active_b is not None else None,
        is_moe=is_moe,
        n_experts=int(n_experts) if n_experts else None,
        n_active_experts=int(n_active_experts) if n_active_experts else None,
        n_layers=n_layers,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        n_embd=n_embd,
        max_ctx=max_ctx,
        vocab_size=vocab_size,
        attention_type=attn_type,
        kv_lora_rank=details.get("kv_lora_rank"),
        qk_rope_head_dim=details.get("qk_rope_head_dim"),
        sliding_window=details.get("sliding_window"),
        n_global_layers=details.get("n_global_layers"),
        n_kv_layers=details.get("n_kv_layers"),
        use_cases=use_cases,
        hf_gguf_repo=repo_id,
        ollama_tag=slug.replace("-it", ""),
        lmstudio_search=slug,
        quality_rank=quality_rank,
        score_source=score_src,
        mmproj_gib=mmproj_gib,
        recommended_ctx=min(max_ctx, 16384 if params_b >= 10 else 8192),
        release_date=release_date,
        source="hf_live",
        downloads=downloads,
        notes=f"Synced live from Hugging Face ({repo_id}, arch={arch})",
    )


def specs_from_items(items: list[dict[str, Any]], limit: int, exact: bool = True, skip_noise: bool = False) -> list[ModelSpec]:
    """Turn Hugging Face listing items into deduplicated specs.

    With ``exact`` the real GGUF header and file sizes of each repository are read
    in parallel; the name-based estimate is only kept when that is impossible.
    """
    picked: list[tuple[dict[str, Any], ModelSpec]] = []
    seen: set[str] = set()
    for item in items:
        repo_id = str(item.get("id") or "")
        if skip_noise and any(noise in repo_id.lower() for noise in _NOISE_TOKENS):
            continue
        canon = _canonical_base_name(repo_id)
        if canon in seen:
            continue
        spec = _repo_to_model_spec(item, fetch_config=False)
        if spec is None:
            continue
        seen.add(canon)
        picked.append((item, spec))
        if len(picked) >= limit:
            break
    if not exact:
        return [spec for _, spec in picked]
    enriched = enrich_models([spec for _, spec in picked])
    return [
        spec if spec.files else (_repo_to_model_spec(item, fetch_config=True) or spec)
        for (item, _), spec in zip(picked, enriched)
    ]


def _build_api_url(params: dict[str, Any]) -> str:
    parts = [f"{k}={urllib.parse.quote(str(v))}" for k, v in params.items()]
    for exp in ("downloads", "likes", "lastModified", "gguf", "trendingScore", "pipeline_tag"):
        parts.append(f"expand[]={exp}")
    return f"{_HF_API}?{'&'.join(parts)}"


def search_huggingface_models(query: str, limit: int = 10, fetch_config: bool = True) -> list[ModelSpec]:
    """Live-search GGUF LLMs on Hugging Face Hub by keyword."""
    url = _build_api_url({
        "search": query,
        "filter": "gguf",
        "sort": "downloads",
        "direction": "-1",
        "limit": max(limit * 2, 16),
    })
    return specs_from_items(_fetch_json(url, timeout=12.0), limit, exact=fetch_config)


def sync_huggingface_models(limit: int = 20, fetch_config: bool = True) -> tuple[list[ModelSpec], Path]:
    """Pull trending & trusted recent GGUF LLMs from Hugging Face Hub and cache them."""
    candidates: list[dict[str, Any]] = []
    # 1. Global trending GGUF models
    candidates.extend(
        _fetch_json(
            _build_api_url({"filter": "gguf", "sort": "trendingScore", "direction": "-1", "limit": 45}),
            timeout=12.0,
        )
    )
    # 2. Recent popular models from trusted quantizers / labs
    for author in ("unsloth", "nvidia", "bartowski", "ggml-org"):
        try:
            candidates.extend(
                _fetch_json(
                    _build_api_url({
                        "author": author,
                        "filter": "gguf",
                        "sort": "lastModified",
                        "direction": "-1",
                        "limit": 15,
                    }),
                    timeout=8.0,
                )
            )
        except Exception:
            continue

    # Prefer clean official/trusted repos and collapse forks by canonical name.
    def _rank_repo(item: dict[str, Any]) -> tuple[int, float, int]:
        repo_id = str(item.get("id") or "")
        author = repo_id.split("/", 1)[0]
        trusted = 1 if author in _TRUSTED_PUBLISHERS else 0
        dl = int(item.get("downloads") or 0)
        trend = float(item.get("trendingScore") or 0.0)
        return (trusted, trend, dl)

    candidates.sort(key=_rank_repo, reverse=True)

    synced = specs_from_items(candidates, limit, exact=fetch_config, skip_noise=True)
    if fetch_config:
        exact_builtin_specs()  # Fills the per-repository cache read by the catalog.

    cache_path = get_hf_cache_path()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated_at": time.time(),
        "models": [m.to_dict() for m in synced],
    }
    cache_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return synced, cache_path


def exact_builtin_specs() -> list[ModelSpec]:
    """Built-in catalog entries completed with the real files and header of their repository."""
    from .catalog import MODELS

    return [m for m in enrich_models(MODELS) if m.files]


def load_hf_cache(section: str = "models") -> list[ModelSpec]:
    """Load cached Hugging Face models (returns [] if missing or unreadable).

    ``section="builtin_exact"`` returns the exact data of the built-in catalog.
    """
    path = get_hf_cache_path()
    if not path.exists():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        items = raw.get(section) if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            return []
        valid_fields = set(ModelSpec.__dataclass_fields__.keys())
        out: list[ModelSpec] = []
        for entry in items:
            if isinstance(entry, dict) and "id" in entry:
                filtered = {k: v for k, v in entry.items() if k in valid_fields}
                spec = ModelSpec(**filtered)
                if spec.score_source == "estimated" and section == "models":
                    # Recomputed here so lists cached or published earlier follow the current rule.
                    spec.quality_rank = _estimate_quality_rank(
                        spec.params_b, spec.eff_active_params_b, spec.release_date, spec.downloads
                    )
                out.append(spec)
        return out
    except (OSError, json.JSONDecodeError, TypeError):
        return []


def sync_from_registry(
    registry_url: str = DEFAULT_REGISTRY_URL,
    timeout: float = 4.0,
) -> tuple[list[ModelSpec], Path]:
    """Download the curated daily multi-source registry JSON from GitHub."""
    raw = _fetch_json(registry_url, timeout=timeout)
    items = raw.get("models") if isinstance(raw, dict) else raw
    if not isinstance(items, list) or not items:
        raise ValueError("Registry payload contains no models")
    valid_fields = set(ModelSpec.__dataclass_fields__.keys())
    models: list[ModelSpec] = []
    for entry in items:
        if isinstance(entry, dict) and "id" in entry:
            filtered = {k: v for k, v in entry.items() if k in valid_fields}
            models.append(ModelSpec(**filtered))
    cache_path = get_hf_cache_path()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated_at": time.time(),
        "updated_at_iso": raw.get("updated_at_iso") if isinstance(raw, dict) else None,
        "source": "github_registry",
        "sources": raw.get("sources") if isinstance(raw, dict) else {},
        "models": [m.to_dict() for m in models],
        "builtin_exact": raw.get("builtin_exact") or [] if isinstance(raw, dict) else [],
    }
    cache_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return models, cache_path


def maybe_auto_sync(
    auto_sync_enabled: bool = True,
    ttl_hours: int = 24,
    registry_url: str = DEFAULT_REGISTRY_URL,
) -> bool:
    """Silently refresh the local model cache once per TTL window from GitHub registry.

    Returns True if a refresh succeeded, False if skipped or offline (never raises).
    """
    if not auto_sync_enabled:
        return False
    status = get_hf_cache_status(ttl_hours=ttl_hours)
    if status["exists"] and not status["stale"]:
        return False
    try:
        sync_from_registry(registry_url=registry_url, timeout=3.5)
        return True
    except Exception:
        return False


def get_hf_cache_status(ttl_hours: int = 24) -> dict[str, Any]:
    """Return metadata about the local Hugging Face / Registry cache."""
    path = get_hf_cache_path()
    if not path.exists():
        return {"exists": False, "path": str(path), "count": 0, "age_hours": None, "stale": True, "source": None}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        updated_at = float(raw.get("updated_at") or 0.0)
        models = raw.get("models") or []
        age_h = max(0.0, (time.time() - updated_at) / 3600.0) if updated_at else None
        return {
            "exists": True,
            "path": str(path),
            "count": len(models),
            "age_hours": round(age_h, 1) if age_h is not None else None,
            "stale": (age_h is None or age_h >= ttl_hours),
            "source": raw.get("source") or "hf_live",
            "updated_at_iso": raw.get("updated_at_iso"),
        }
    except (OSError, json.JSONDecodeError, ValueError, TypeError):
        return {"exists": False, "path": str(path), "count": 0, "age_hours": None, "stale": True, "source": None}
