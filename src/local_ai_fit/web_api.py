"""The dashboard's JSON API, independent of how a request arrives.

``wtl web`` calls :func:`dispatch` from its HTTP server. The public website calls
the same function from Python running inside the visitor's browser
(:mod:`local_ai_fit.browser`), so both always give the same answers.
"""

from __future__ import annotations

from typing import Any

from . import blueprints, gpu_ad, language, trial
from .apps import recommend_apps
from .community_data import add_report_advice, load_blueprints, load_traps
from .catalog import get_all_models
from .config import UserConfig, load_config
from .harness import recommend_harnesses
from .hf_hub import HubError, explore, parse_repo_ref, suggest_repositories
from .hf_sync import get_hf_cache_status, search_huggingface_models, sync_from_registry, sync_huggingface_models
from .media import analyze_media_models
from .models import HardwareInfo, KvCacheType
from .provenance import badge, label
from .reports import class_of
from .service import (
    analyze_catalog,
    analyze_model,
    analyze_repository,
    apply_hardware_overrides,
    build_proposals,
    compare_matrix,
    research_model,
    resolve_model,
)
from .tuning import APPS, USE_CONTEXT, build_tuning, env_script, installed_app
from .wiring import HARNESS_NEEDS

Query = dict[str, list[str]]


def _qstr(qs: Query, key: str, default: str | None = None) -> str | None:
    vals = qs.get(key)
    return vals[0] if vals and vals[0] != "" else default


def _qfloat(qs: Query, key: str, default: float | None = None) -> float | None:
    raw = _qstr(qs, key)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _qint(qs: Query, key: str, default: int | None = None) -> int | None:
    raw = _qstr(qs, key)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _qbool(qs: Query, key: str, default: bool = False) -> bool:
    raw = _qstr(qs, key)
    if raw is None:
        return default
    return raw.lower() in ("1", "true", "yes", "on")


def _build_hw_from_query(base_hw: HardwareInfo, qs: Query) -> HardwareInfo:
    gpu_name = _qstr(qs, "gpu_name")
    gpu_vram = _qfloat(qs, "gpu_vram")
    gpu_bw = _qfloat(qs, "gpu_bw")
    ram_gib = _qfloat(qs, "ram")
    ram_bw = _qfloat(qs, "ram_bw")
    cpu_cores = _qint(qs, "cpu_cores")
    cpu_only = _qbool(qs, "cpu_only", False)
    if any(x is not None for x in (gpu_name, gpu_vram, gpu_bw, ram_gib, ram_bw, cpu_cores)) or cpu_only:
        return apply_hardware_overrides(
            base_hw,
            gpu_vram_gib=gpu_vram,
            gpu_bw_gbps=gpu_bw,
            gpu_name=gpu_name,
            ram_gib=ram_gib,
            ram_bw_gbps=ram_bw,
            cpu_cores=cpu_cores,
            cpu_only=cpu_only,
        )
    return base_hw


def _web_reference(text: str) -> str:
    """The web API takes catalog names and Hugging Face references, never paths on this disk."""
    ref = text.strip().strip('"')
    is_url = ref.lower().startswith(("http://", "https://", "hf.co/", "huggingface.co/"))
    if not ref:
        raise ValueError("Type a model name or a Hugging Face repository.")
    if not is_url and (ref.startswith((".", "/", "~")) or "\\" in ref or ":/" in ref or ref.lower().endswith(".gguf")):
        raise ValueError("Local files are not read from the browser. Run `wtl tune <file.gguf>` in a terminal.")
    return ref


def options(hw: HardwareInfo) -> dict[str, Any]:
    """Choices offered by the page, taken from the same tables as the CLI."""
    return {
        "apps": [{"id": a.id, "name": a.name} for a in APPS.values()],
        "harnesses": list(HARNESS_NEEDS),
        "installedApp": installed_app(hw),
        "models": [{"id": m.id, "name": m.name} for m in get_all_models()],
    }


def _ready_setups(hw: HardwareInfo, qs: Query, use_total_vram: bool) -> list[dict[str, Any]]:
    """Every built-in and shared blueprint, computed for this hardware."""
    known = [("built in", b) for b in blueprints.BUILTIN.values()]
    known += [(f"shared by {e['author']}", e["blueprint"]) for e in load_blueprints()[:6]]
    wanted_language = _qstr(qs, "lang", "en") or "en"
    out = []
    for origin, blueprint in known:
        entry = {"name": blueprint["name"], "title": blueprint["title"], "about": blueprint["about"], "from": origin}
        try:
            values = {"language": wanted_language} if wanted_language in language.NAMES else {}
            resolved = blueprints.resolve(blueprint, hw, values, use_total_vram=use_total_vram)
        except (ValueError, KeyError) as exc:
            out.append({**entry, "error": str(exc)})
            continue
        repo = resolved["model"]["repo"]
        out.append({**entry, **{k: resolved[k] for k in ("model", "app", "context", "memory_gib", "tokens_per_second", "pages",
                                                          "commands", "warnings")},
                    "app_name": APPS[resolved["app"]].name, "provenance": badge(repo) if repo else None})
    return out


def dispatch(path: str, qs: Query, base_hw: HardwareInfo) -> tuple[int, Any]:
    """Answer one API request as ``(HTTP status, JSON-serialisable payload)``."""
    try:
        payload = _route(path, qs, load_config(), base_hw)
    except (HubError, KeyError, ValueError, FileNotFoundError) as exc:
        message = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
        return 400, {"error": str(message)}
    except Exception as exc:
        return 500, {"error": str(exc)}
    if payload is None:
        return 404, {"error": "Not found"}
    return 200, label(payload)  # No model is proposed without saying whose it is.


def _route(path: str, qs: Query, cfg: UserConfig, base_hw: HardwareInfo) -> Any:
    hw = _build_hw_from_query(base_hw, qs)
    use_total_vram = _qbool(qs, "total_vram", cfg.use_total_vram)
    vram_reserve = _qfloat(qs, "vram_reserve", cfg.vram_reserve_gib)
    n_parallel = _qint(qs, "parallel", cfg.n_parallel) or 1
    ctx_size = _qint(qs, "ctx")
    kv_raw = _qstr(qs, "kv")
    kv_type: KvCacheType | None = kv_raw if kv_raw in ("f16", "q8_0", "q4_0") else None  # type: ignore[assignment]

    if path == "/api/scan":
        return hw.to_dict()
    if path == "/api/config":
        return {**cfg.to_dict(), "hf_cache": get_hf_cache_status(cfg.hf_cache_ttl_hours)}
    if path == "/api/sync":
        limit = _qint(qs, "limit", 25) or 25
        src_used = "huggingface_live"
        models = None
        if not _qbool(qs, "live", False):
            try:
                models, cache_path = sync_from_registry(registry_url=cfg.registry_url, timeout=5.0)
                src_used = "github_registry"
            except Exception:
                models = None
        if models is None:
            models, cache_path = sync_huggingface_models(limit=limit, fetch_config=True)
        return {
            "source": src_used,
            "count": len(models),
            "cache_path": str(cache_path),
            "models": [m.to_dict() for m in models],
        }
    if path == "/api/search-hf":
        query = _qstr(qs, "q", "") or ""
        limit = _qint(qs, "limit", 10) or 10
        models = search_huggingface_models(query, limit=limit, fetch_config=True) if query else []
        return {"query": query, "models": [m.to_dict() for m in models]}
    if path == "/api/research":
        return research_model(
            query=_qstr(qs, "q", "") or "",
            hw=hw,
            ctx_size=ctx_size,
            use_case=_qstr(qs, "use_case"),
            priority=_qstr(qs, "priority", "balanced") or "balanced",  # type: ignore[arg-type]
            use_total_vram=use_total_vram,
            vram_reserve_gib=vram_reserve,
            n_parallel=n_parallel,
            online=_qbool(qs, "online", True),
            limit=5,
            config=cfg,
        )
    if path == "/api/recommend":
        hw_out, results = analyze_catalog(
            hw=hw,
            use_case=_qstr(qs, "use_case", "all") or "all",
            ctx_size=ctx_size,
            kv_cache_type=kv_type,
            priority=_qstr(qs, "priority", "balanced") or "balanced",  # type: ignore[arg-type]
            use_total_vram=use_total_vram,
            vram_reserve_gib=vram_reserve,
            n_parallel=n_parallel,
            include_too_large=_qbool(qs, "all", False),
            config=cfg,
        )
        proposals = build_proposals(
            hw=hw_out,
            results=results,
            ctx_size=ctx_size,
            use_total_vram=use_total_vram,
            vram_reserve_gib=vram_reserve if vram_reserve is not None else 0.0,
            ram_reserve_gib=cfg.ram_reserve_gib,
            n_parallel=n_parallel,
            calibration_factor=cfg.calibration_factor,
        )
        return {
            "hardware": hw_out.to_dict(),
            # Which shared reports were made on computers like this one.
            "hardware_class": class_of(hw_out),
            "config": cfg.to_dict(),
            "proposals": proposals,
            "recommendations": [r.to_dict() for r in results],
        }
    if path == "/api/compare":
        return compare_matrix(
            model_id=_qstr(qs, "model", "qwen3-4b") or "qwen3-4b",
            hw=hw,
            ctx_size=ctx_size,
            use_total_vram=use_total_vram,
            vram_reserve_gib=vram_reserve if vram_reserve is not None else 0.0,
            ram_reserve_gib=cfg.ram_reserve_gib,
            n_parallel=n_parallel,
            calibration_factor=cfg.calibration_factor,
        )
    if path == "/api/tune":
        harness = _qstr(qs, "harness")
        online = not _qbool(qs, "offline", False)
        model, named_quant = resolve_model(_web_reference(_qstr(qs, "model", "") or ""), online=online)
        profile = build_tuning(
            hw=hw,
            model=model,
            app=_qstr(qs, "app", "auto") or "auto",
            harness=None if harness in (None, "none") else harness,
            use_case=use if (use := _qstr(qs, "use_case")) in USE_CONTEXT else None,
            ctx_size=ctx_size,
            quant_name=_qstr(qs, "quant") or named_quant,
            kv_cache_type=kv_type,
            priority=_qstr(qs, "priority", cfg.default_priority),  # type: ignore[arg-type]
            thinking={"on": True, "off": False}.get(_qstr(qs, "thinking", "auto") or "auto"),
            n_parallel=n_parallel,
            use_total_vram=use_total_vram,
            use_total_ram=cfg.use_total_ram,
            vram_reserve_gib=vram_reserve if vram_reserve is not None else 0.0,
            ram_reserve_gib=cfg.ram_reserve_gib,
            calibration_factor=cfg.calibration_factor,
            ollama_host=cfg.ollama_host,
        )
        add_report_advice(profile, offline=not online)
        return {
            **profile.to_dict(),
            "model_name": model.name,
            "app_name": profile.app.name,
            "env_script": env_script(profile.env) if profile.env else "",
            "harness_env_script": env_script(profile.wiring.env) if profile.wiring and profile.wiring.env else "",
        }
    if path == "/api/model":
        model_id = _qstr(qs, "id", "") or ""
        if model_id not in {m.id for m in get_all_models()}:
            raise KeyError(f"The model {model_id!r} is not in the list.")
        model, fits, best = analyze_repository(
            model_id, hw=hw, ctx_size=ctx_size, kv_cache_type=kv_type, use_total_vram=use_total_vram,
            vram_reserve_gib=vram_reserve, n_parallel=n_parallel, config=cfg, online=False,
        )
        return {
            "model": model.to_dict(),
            "recommended": best.quant.name if best else None,
            "files": [f.to_dict() for f in fits],
        }
    if path == "/api/traps":
        return {"boards": load_traps()}
    if path == "/api/best":  # What to use for a kind of work, without running anything.
        work = trial.TASKS.get(_qstr(qs, "task", "") or "")
        if work is None:
            return {"tasks": [{"id": t.id, "title": t.title, "kind": t.kind} for t in trial.TASKS.values()],
                    "languages": trial.LANGUAGES}
        if work.kind == "media":
            return {"task": work.id, "kind": "media", "models": trial.media_models(hw, work.id)}
        lang = _qstr(qs, "lang", "en") or "en"
        return {"task": work.id, "kind": work.kind, "suggestions": trial.suggestions(hw, work.id, qs.get("have", [])),
                "examples": [{"title": e.title, "prompt": e.prompt} for e in trial.examples(work.id, lang, seed=0)]}
    if path == "/api/blueprints":
        return {"language": _qstr(qs, "lang", "en"), "languages": language.NAMES, "blueprints": _ready_setups(hw, qs, use_total_vram)}
    if path == "/api/gpu-ad":
        text = _qstr(qs, "text", "") or ""
        if not text.strip():
            raise ValueError("Paste the advert first.")
        price, vram = _qfloat(qs, "price"), _qfloat(qs, "vram")
        return gpu_ad.audit(text[:4000], hw, price, vram)
    if path == "/api/explore":
        kind, sort = _qstr(qs, "kind", "text") or "text", _qstr(qs, "sort", "trending") or "trending"
        return {"kind": kind, "sort": sort, "models": explore(kind, sort, _qstr(qs, "q", "") or "", _qint(qs, "limit", 24) or 24)}
    if path == "/api/hf":
        text = _web_reference(_qstr(qs, "repo", "") or "")
        online = not _qbool(qs, "offline", False)
        if parse_repo_ref(text) is None:
            return {"repositories": suggest_repositories(text, limit=8) if online else []}
        model, fits, best = analyze_repository(
            text, hw=hw, ctx_size=ctx_size, kv_cache_type=kv_type, use_total_vram=use_total_vram,
            vram_reserve_gib=vram_reserve, n_parallel=n_parallel, config=cfg, online=online,
        )
        return {
            "model": model.to_dict(),
            "recommended": best.quant.name if best else None,
            "files": [f.to_dict() for f in fits],
        }
    if path == "/api/apps":
        recs = recommend_apps(
            hw=hw,
            use_case=_qstr(qs, "use_case", cfg.default_use_case) or "all",
            selected_app=_qstr(qs, "app", cfg.default_app),
        )
        return {"apps": [r.to_dict() for r in recs]}
    if path == "/api/media":
        recs = analyze_media_models(
            hw=hw,
            category=_qstr(qs, "category", "all") or "all",
            use_total_vram=use_total_vram,
            vram_reserve_gib=vram_reserve if vram_reserve is not None else 0.25,
            ram_reserve_gib=cfg.ram_reserve_gib,
        )
        return {"media": [r.to_dict() for r in recs]}
    if path == "/api/vs":
        fits = [
            analyze_model(
                _qstr(qs, key, default) or default, hw=hw, ctx_size=ctx_size, use_total_vram=use_total_vram,
                vram_reserve_gib=vram_reserve, n_parallel=n_parallel, config=cfg,
            )[1]
            for key, default in (("a", "qwen3.5-4b"), ("b", "gemma4-e2b"))
        ]
        return {"model_a": fits[0].to_dict(), "model_b": fits[1].to_dict()}
    if path == "/api/harnesses":
        model_id = _qstr(qs, "model")
        fit = None
        if model_id:
            _, fit = analyze_model(model_id, hw=hw, ctx_size=ctx_size, use_total_vram=use_total_vram, config=cfg)
        recs = recommend_harnesses(
            hw=hw,
            use_case=_qstr(qs, "use_case", cfg.default_use_case) or "all",
            engine=_qstr(qs, "engine", cfg.default_engine) or "all",
            fit=fit,
            selected_harness=_qstr(qs, "harness", cfg.default_harness),
            ollama_host=cfg.ollama_host,
        )
        return {"harnesses": [r.to_dict() for r in recs]}
    return None
