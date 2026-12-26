#!/usr/bin/env python3
"""Multi-source model registry updater for What The LLM (`registry/models.json`).

Pulls fresh open-weight LLM metadata from three public, zero-API-key feeds:
1. Hugging Face Hub (`huggingface.co/api/models` + base `config.json` specs)
2. OpenRouter (`openrouter.ai/api/v1/models` — recency & context metadata)
3. Ollama Library (`ollama.com/library?sort=newest` — exact official tags)

Usage:
    python scripts/update_registry.py
    python scripts/update_registry.py --limit 40 --out registry/models.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

# Ensure local package is importable when invoked directly from repo root or CI.
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from local_ai_fit.hf_sync import (  # noqa: E402
    _canonical_base_name,
    _extract_moe_params,
    _fetch_json,
    _TRUSTED_PUBLISHERS,
    _build_api_url,
    exact_builtin_specs,
    specs_from_items,
)
from local_ai_fit.models import ModelSpec  # noqa: E402

_USER_AGENT = "what-the-llm-registry-bot/0.7.0"
_OPENROUTER_URL = "https://openrouter.ai/api/v1/models"
_OLLAMA_LIBRARY_URL = "https://ollama.com/library?sort=newest"

# Open-weight prefixes tracked from OpenRouter to cross-check context & recency.
_OPEN_WEIGHT_PREFIXES: tuple[str, ...] = (
    "qwen/",
    "google/gemma",
    "meta-llama/",
    "deepseek/",
    "mistralai/",
    "nvidia/",
    "openai/gpt-oss",
    "microsoft/",
    "z-ai/",
    "zai-org/",
    "moonshotai/kimi",
    "tencent/hy",
    "allenai/",
)


def _fetch_ollama_library() -> list[str]:
    req = urllib.request.Request(_OLLAMA_LIBRARY_URL, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=12.0) as resp:
        html = resp.read().decode("utf-8", errors="ignore")
    tags = list(dict.fromkeys(re.findall(r'href="/library/([a-z0-9._-]+)"', html)))
    return tags


def _fetch_openrouter_open_weights() -> dict[str, dict[str, Any]]:
    raw = _fetch_json(_OPENROUTER_URL, timeout=12.0)
    out: dict[str, dict[str, Any]] = {}
    for item in raw.get("data") or []:
        mid = str(item.get("id") or "")
        low = mid.lower()
        if not any(low.startswith(p) for p in _OPEN_WEIGHT_PREFIXES):
            continue
        if ":" in mid:  # skip ':free', ':tee', ':beta' duplicate variants
            continue
        canon = _canonical_base_name(mid)
        created = item.get("created")
        release_date = None
        if isinstance(created, (int, float)) and created > 1_600_000_000:
            release_date = dt.datetime.fromtimestamp(created, tz=dt.timezone.utc).strftime("%Y-%m")
        ctx = item.get("context_length")
        out[canon] = {
            "openrouter_id": mid,
            "name": str(item.get("name") or mid),
            "max_ctx": int(ctx) if isinstance(ctx, int) and ctx > 0 else None,
            "release_date": release_date,
        }
    return out


def _match_ollama_tag(spec: ModelSpec, ollama_slugs: list[str], ollama_set: set[str]) -> str | None:
    """Match a ModelSpec to a real Ollama Library slug (e.g. 'muse-glimmer-1.5', 'qwen3.5')."""
    candidates: list[str] = []
    if spec.ollama_tag:
        base = spec.ollama_tag.split(":", 1)[0].lower()
        candidates.append(base)
    canon = _canonical_base_name(spec.hf_gguf_repo or spec.id)
    candidates.append(canon)
    # Strip trailing parameter size like '-30b', '-4b', '-35b-a3b'
    stripped = re.sub(r"-\d+(?:\.\d+)?b(?:-a\d+(?:\.\d+)?b)?$", "", canon)
    if stripped:
        candidates.append(stripped)
    stripped_it = stripped.replace("-it", "").replace("-instruct", "")
    if stripped_it:
        candidates.append(stripped_it)

    for c in candidates:
        if c in ollama_set:
            # Keep size tag if the original ollama_tag already had one.
            if spec.ollama_tag and ":" in spec.ollama_tag and spec.ollama_tag.startswith(c + ":"):
                return spec.ollama_tag
            m = re.search(r"(\d+(?:\.\d+)?b)(?:-a\d+b)?", canon)
            return f"{c}:{m.group(1)}" if m else c

    # Light prefix match only for distinctive family names (>= 6 chars)
    for slug in ollama_slugs:
        if len(slug) >= 6 and canon.startswith(slug + "-"):
            m = re.search(r"(\d+(?:\.\d+)?b)", canon[len(slug):])
            return f"{slug}:{m.group(1)}" if m else slug
    return None


def _fetch_hf_candidates() -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    queries = [
        {"filter": "gguf", "sort": "trendingScore", "direction": "-1", "limit": 50},
        {"filter": "gguf", "sort": "lastModified", "direction": "-1", "limit": 30},
    ]
    for q in queries:
        try:
            candidates.extend(_fetch_json(_build_api_url(q), timeout=12.0))
        except Exception as exc:
            print(f"[warn] HF query failed ({q}): {exc}", file=sys.stderr)

    for author in ("unsloth", "bartowski", "ggml-org", "nvidia", "Qwen", "google"):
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
                    timeout=10.0,
                )
            )
        except Exception as exc:
            print(f"[warn] HF author fetch failed ({author}): {exc}", file=sys.stderr)
    return candidates


def build_registry(limit: int = 35, fetch_config: bool = True) -> dict[str, Any]:
    sources_ok: dict[str, int] = {}

    # 1. Ollama Library
    ollama_slugs: list[str] = []
    try:
        ollama_slugs = _fetch_ollama_library()
        sources_ok["ollama"] = len(ollama_slugs)
    except Exception as exc:
        print(f"[warn] Ollama library fetch failed: {exc}", file=sys.stderr)
        sources_ok["ollama"] = 0
    ollama_set = set(ollama_slugs)

    # 2. OpenRouter public catalog
    openrouter_map: dict[str, dict[str, Any]] = {}
    try:
        openrouter_map = _fetch_openrouter_open_weights()
        sources_ok["openrouter"] = len(openrouter_map)
    except Exception as exc:
        print(f"[warn] OpenRouter fetch failed: {exc}", file=sys.stderr)
        sources_ok["openrouter"] = 0

    # 3. Hugging Face Hub GGUF trending & trusted labs
    candidates = _fetch_hf_candidates()
    sources_ok["huggingface_raw"] = len(candidates)

    def _rank(item: dict[str, Any]) -> tuple[int, float, int]:
        rid = str(item.get("id") or "")
        author = rid.split("/", 1)[0]
        trusted = 1 if author in _TRUSTED_PUBLISHERS else 0
        trend = float(item.get("trendingScore") or 0.0)
        dl = int(item.get("downloads") or 0)
        return (trusted, trend, dl)

    candidates.sort(key=_rank, reverse=True)

    # Shard filter, deduplication, then real GGUF headers and file sizes for every repository.
    models = specs_from_items(candidates, limit, exact=fetch_config, skip_noise=True)
    for spec in models:
        repo_id = spec.hf_gguf_repo or spec.id
        canon = _canonical_base_name(repo_id)

        # Cross-enrich with OpenRouter metadata
        or_meta = openrouter_map.get(canon)
        if or_meta:
            # The GGUF header is authoritative; only complete what had to be estimated.
            if not spec.files and or_meta.get("max_ctx") and or_meta["max_ctx"] > spec.max_ctx:
                spec.max_ctx = or_meta["max_ctx"]
            if or_meta.get("release_date") and (not spec.release_date or or_meta["release_date"] > spec.release_date):
                spec.release_date = or_meta["release_date"]
            spec.notes = f"{spec.notes} | OpenRouter verified"

        # Cross-enrich with exact Ollama Library tag
        matched_tag = _match_ollama_tag(spec, ollama_slugs, ollama_set)
        if matched_tag:
            spec.ollama_tag = matched_tag

        # Clean MoE hint check
        if not spec.is_moe and not spec.files:
            is_moe, act_b = _extract_moe_params(repo_id, spec.params_b)
            if is_moe:
                spec.is_moe = True
                spec.active_params_b = act_b

        spec.source = "hf_live"

    # Deterministic sort for clean git diffs
    models.sort(key=lambda m: (m.release_date or "0000-00", -(m.downloads or 0), m.id), reverse=True)

    now_ts = time.time()
    return {
        "schema_version": 1,
        "updated_at": round(now_ts, 0),
        "updated_at_iso": dt.datetime.fromtimestamp(now_ts, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sources": sources_ok,
        "ollama_newest": ollama_slugs[:25],
        "count": len(models),
        "models": [m.to_dict() for m in models],
        # Real files and headers of the built-in catalog (ignored by clients older than 1.2).
        "builtin_exact": [m.to_dict() for m in exact_builtin_specs()] if fetch_config else [],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Update registry/models.json from HF + OpenRouter + Ollama.")
    parser.add_argument("--limit", type=int, default=35)
    parser.add_argument("--out", default=str(ROOT / "registry" / "models.json"))
    parser.add_argument("--fast", action="store_true", help="Skip fetching individual config.json files")
    args = parser.parse_args()

    payload = build_registry(limit=args.limit, fetch_config=not args.fast)
    if payload["count"] == 0:
        print("[error] No models fetched from any source — keeping existing registry intact.", file=sys.stderr)
        return 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {payload['count']} models to {out_path} (sources={payload['sources']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
