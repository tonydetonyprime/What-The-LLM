"""High-level service facade designed for both the CLI and the future Web UI.

Every function returns typed dataclasses with `.to_dict()` helpers so exposing
this over FastAPI / HTTP / JSON requires only thin route wrappers.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from .calculator import estimate_fit
from .catalog import get_all_models, get_model
from .config import UserConfig, load_config
from .gguf_reader import model_spec_from_gguf
from .gpu_db import lookup_gpu_specs
from .hardware import detect_hardware as _detect_hardware
from .hf_hub import enrich_catalog_model, enrich_models, parse_repo_ref, resolve_hf_model, suggest_repositories
from .models import FitResult, GpuInfo, HardwareInfo, KvCacheType, ModelSpec
from .quant import QUANTS, find_model_file, get_quant, quants_for_model
from .recommender import PriorityMode, build_engine_commands, optimize_for_model
from .sampling import compute_max_gpu_context, recommend_sampling


def apply_hardware_overrides(
    hw: HardwareInfo,
    gpu_vram_gib: float | None = None,
    gpu_bw_gbps: float | None = None,
    gpu_name: str | None = None,
    ram_gib: float | None = None,
    ram_bw_gbps: float | None = None,
    cpu_cores: int | None = None,
    cpu_only: bool = False,
) -> HardwareInfo:
    """Return a copy of HardwareInfo with simulated/overridden specs.

    Useful to test a friend's PC configuration or preview a GPU upgrade
    without running on that hardware.
    """
    new_cpu = hw.cpu
    if cpu_cores is not None and cpu_cores >= 1:
        new_cpu = replace(new_cpu, physical_cores=cpu_cores, logical_cores=max(cpu_cores, new_cpu.logical_cores))

    new_ram = hw.ram
    if ram_gib is not None and ram_gib > 0:
        new_ram = replace(new_ram, total_gib=round(ram_gib, 2), available_gib=round(ram_gib * 0.85, 2))
    if ram_bw_gbps is not None and ram_bw_gbps > 0:
        new_ram = replace(new_ram, bandwidth_gbps=round(ram_bw_gbps, 1), bandwidth_estimated=False)

    new_gpus = list(hw.gpus)
    if cpu_only:
        new_gpus = []
    elif gpu_vram_gib is not None or gpu_bw_gbps is not None or gpu_name is not None:
        if new_gpus:
            base_gpu = new_gpus[0]
            target_name = gpu_name or base_gpu.name
            target_vram = round(gpu_vram_gib if gpu_vram_gib is not None else base_gpu.vram_total_gib, 2)
            specs, is_est = lookup_gpu_specs(target_name, target_vram)
            target_bw = round(
                gpu_bw_gbps if gpu_bw_gbps is not None else (specs.bandwidth_gbps if gpu_name else base_gpu.bandwidth_gbps),
                1,
            )
            new_gpus = [
                replace(
                    base_gpu,
                    name=target_name,
                    vram_total_gib=target_vram,
                    vram_free_gib=target_vram,
                    vram_used_gib=0.0,
                    bandwidth_gbps=target_bw,
                    bandwidth_estimated=is_est if (gpu_bw_gbps is None and gpu_name is not None) else False,
                    has_tensor_cores=specs.has_tensor_cores if gpu_name else base_gpu.has_tensor_cores,
                    supports_flash_attn=specs.supports_flash_attn if gpu_name else base_gpu.supports_flash_attn,
                    notes=["Simulated/overridden hardware profile"],
                )
            ]
        else:
            target_name = gpu_name or "Simulated GPU"
            target_vram = round(gpu_vram_gib or 8.0, 2)
            specs, is_est = lookup_gpu_specs(target_name, target_vram)
            target_bw = round(gpu_bw_gbps if gpu_bw_gbps is not None else specs.bandwidth_gbps, 1)
            new_gpus = [
                GpuInfo(
                    index=0,
                    name=target_name,
                    vendor="simulated",
                    vram_total_gib=target_vram,
                    vram_free_gib=target_vram,
                    vram_used_gib=0.0,
                    bandwidth_gbps=target_bw,
                    bandwidth_estimated=is_est if gpu_bw_gbps is None else False,
                    has_tensor_cores=specs.has_tensor_cores,
                    supports_flash_attn=specs.supports_flash_attn,
                    notes=["Simulated/overridden hardware profile"],
                )
            ]

    return replace(hw, cpu=new_cpu, ram=new_ram, gpus=new_gpus)


def detect_hardware(disk_path: str | None = None) -> HardwareInfo:
    cfg = load_config()
    return _detect_hardware(disk_path=disk_path or cfg.disk_path)


def _resolve_kv(cfg: UserConfig, kv_cache_type: KvCacheType | None) -> KvCacheType | None:
    if kv_cache_type is not None:
        return kv_cache_type
    if cfg.default_kv_cache in ("f16", "q8_0", "q4_0"):
        return cfg.default_kv_cache  # type: ignore[return-value]
    return None


def resolve_model(target: str, online: bool = False) -> tuple[ModelSpec, str | None]:
    """Turn anything the user can type into a model, plus the quant it names (if any).

    Accepts a catalog ID, an Ollama tag, a local ``.gguf`` path, or a Hugging Face
    reference (``org/repo``, ``org/repo:QUANT``, ``hf.co/...`` or a full URL).
    With ``online=False`` only data already cached on disk is used.
    """
    text = target.strip().strip('"')
    is_url = text.lower().startswith(("http://", "https://", "hf.co/", "huggingface.co/"))
    if text.lower().endswith(".gguf") and not is_url:
        if not Path(text).expanduser().is_file():
            raise FileNotFoundError(f"GGUF file not found: {text}")
        return model_spec_from_gguf(Path(text).expanduser()), None

    ref = parse_repo_ref(text)
    if ref is None:
        try:
            model = get_model(text)
        except KeyError as exc:
            found = suggest_repositories(text) if online else []
            hint = f" On Hugging Face: {', '.join(found)}" if found else ""
            raise KeyError(f"{exc.args[0]}{hint}") from None
        return (enrich_catalog_model(model) if online else model), None

    for model in get_all_models():  # A repository already in the catalog keeps its curated fields.
        if not ref.filename and (model.hf_gguf_repo or "").lower() == ref.repo_id.lower():
            exact = enrich_catalog_model(model, offline=not online)
            if exact.files:
                return exact, ref.quant
    model = resolve_hf_model(ref, offline=not online)
    return model, ref.quant or (str(model.files[0]["quant"]) if ref.filename and model.files else None)


def analyze_catalog(
    hw: HardwareInfo | None = None,
    use_case: str | None = None,
    ctx_size: int | None = None,
    quant_name: str | None = None,
    kv_cache_type: KvCacheType | None = None,
    priority: PriorityMode | None = None,
    use_total_vram: bool | None = None,
    use_total_ram: bool | None = None,
    vram_reserve_gib: float | None = None,
    ram_reserve_gib: float | None = None,
    n_parallel: int | None = None,
    include_too_large: bool = False,
    limit: int | None = None,
    config: UserConfig | None = None,
) -> tuple[HardwareInfo, list[FitResult]]:
    """Evaluate all built-in + custom models against hardware and rank them."""
    cfg = config or load_config()
    hardware = hw or _detect_hardware(disk_path=cfg.disk_path)
    results: list[FitResult] = []
    uc = (use_case or cfg.default_use_case).lower()
    eff_prio: PriorityMode = (priority or cfg.default_priority)  # type: ignore[assignment]
    eff_ctx = ctx_size if ctx_size is not None else cfg.default_ctx
    eff_kv = _resolve_kv(cfg, kv_cache_type)
    eff_total_vram = cfg.use_total_vram if use_total_vram is None else use_total_vram
    eff_total_ram = cfg.use_total_ram if use_total_ram is None else use_total_ram
    eff_vram_res = cfg.vram_reserve_gib if vram_reserve_gib is None else vram_reserve_gib
    eff_ram_res = cfg.ram_reserve_gib if ram_reserve_gib is None else ram_reserve_gib
    eff_parallel = cfg.n_parallel if n_parallel is None else n_parallel

    for model in get_all_models():
        if uc != "all" and uc not in model.use_cases:
            continue
        if quant_name and model.files and find_model_file(model, quant_name) is None:
            continue  # This format is not published for this model.
        fit = optimize_for_model(
            hw=hardware,
            model=model,
            ctx_size=eff_ctx,
            quant_name=quant_name,
            kv_cache_type=eff_kv,
            priority=eff_prio,
            use_total_vram=eff_total_vram,
            use_total_ram=eff_total_ram,
            vram_reserve_gib=eff_vram_res,
            ram_reserve_gib=eff_ram_res,
            n_parallel=eff_parallel,
            calibration_factor=cfg.calibration_factor,
        )
        if not include_too_large and fit.fit_tier == "too_large":
            continue
        results.append(fit)

    tier_order = {
        "optimal_gpu": 0,
        "tight_gpu": 1,
        "hybrid": 2,
        "cpu_only": 3,
        "too_large": 4,
    }
    results.sort(key=lambda r: (tier_order[r.fit_tier] >= 4, -r.score))
    if limit is not None:
        results = results[:limit]
    return hardware, results


def analyze_model(
    model_id: str,
    hw: HardwareInfo | None = None,
    ctx_size: int | None = None,
    quant_name: str | None = None,
    kv_cache_type: KvCacheType | None = None,
    priority: PriorityMode | None = None,
    use_total_vram: bool | None = None,
    use_total_ram: bool | None = None,
    vram_reserve_gib: float | None = None,
    ram_reserve_gib: float | None = None,
    n_parallel: int | None = None,
    config: UserConfig | None = None,
    online: bool = False,
    include_vision: bool = True,
) -> tuple[HardwareInfo, FitResult]:
    """Optimize any model (see ``resolve_model``) for the machine."""
    cfg = config or load_config()
    hardware = hw or _detect_hardware(disk_path=cfg.disk_path)
    model, named_quant = resolve_model(model_id, online=online)
    fit = optimize_for_model(
        hw=hardware,
        model=model,
        ctx_size=ctx_size if ctx_size is not None else cfg.default_ctx,
        quant_name=quant_name or named_quant,
        include_vision=include_vision,
        kv_cache_type=_resolve_kv(cfg, kv_cache_type),
        priority=(priority or cfg.default_priority),  # type: ignore[arg-type]
        use_total_vram=cfg.use_total_vram if use_total_vram is None else use_total_vram,
        use_total_ram=cfg.use_total_ram if use_total_ram is None else use_total_ram,
        vram_reserve_gib=cfg.vram_reserve_gib if vram_reserve_gib is None else vram_reserve_gib,
        ram_reserve_gib=cfg.ram_reserve_gib if ram_reserve_gib is None else ram_reserve_gib,
        n_parallel=cfg.n_parallel if n_parallel is None else n_parallel,
        calibration_factor=cfg.calibration_factor,
    )
    return hardware, fit


def analyze_repository(
    reference: str,
    hw: HardwareInfo | None = None,
    ctx_size: int | None = None,
    kv_cache_type: KvCacheType | None = None,
    priority: PriorityMode | None = None,
    use_total_vram: bool | None = None,
    use_total_ram: bool | None = None,
    vram_reserve_gib: float | None = None,
    ram_reserve_gib: float | None = None,
    n_parallel: int | None = None,
    config: UserConfig | None = None,
    online: bool = True,
    include_vision: bool = True,
) -> tuple[ModelSpec, list[FitResult], FitResult | None]:
    """Fit every published file of a repository; returns (model, fits, recommended fit)."""
    cfg = config or load_config()
    hardware = hw or _detect_hardware(disk_path=cfg.disk_path)
    model, named_quant = resolve_model(reference, online=online)

    def fit_for(quant: str | None) -> FitResult:
        return optimize_for_model(
            hw=hardware,
            model=model,
            ctx_size=ctx_size if ctx_size is not None else cfg.default_ctx,
            quant_name=quant,
            kv_cache_type=_resolve_kv(cfg, kv_cache_type),
            priority=(priority or cfg.default_priority),  # type: ignore[arg-type]
            use_total_vram=cfg.use_total_vram if use_total_vram is None else use_total_vram,
            use_total_ram=cfg.use_total_ram if use_total_ram is None else use_total_ram,
            vram_reserve_gib=cfg.vram_reserve_gib if vram_reserve_gib is None else vram_reserve_gib,
            ram_reserve_gib=cfg.ram_reserve_gib if ram_reserve_gib is None else ram_reserve_gib,
            n_parallel=cfg.n_parallel if n_parallel is None else n_parallel,
            calibration_factor=cfg.calibration_factor,
            include_vision=include_vision,
        )

    best = fit_for(named_quant)
    names = [str(f["quant"]) for f in reversed(model.files)] or [q.name for q in quants_for_model(model)]
    fits = [fit_for(name) for name in names]
    return model, fits, best if best.fit_tier != "too_large" else None


def analyze_gguf(
    gguf_path: str | Path,
    hw: HardwareInfo | None = None,
    ctx_size: int | None = None,
    kv_cache_type: KvCacheType | None = None,
    use_total_vram: bool | None = None,
    use_total_ram: bool | None = None,
    vram_reserve_gib: float | None = None,
    ram_reserve_gib: float | None = None,
    n_parallel: int | None = None,
    config: UserConfig | None = None,
) -> tuple[HardwareInfo, FitResult]:
    """Parse any local .gguf file header and compute exact fit & optimal flags."""
    cfg = config or load_config()
    hardware = hw or _detect_hardware(disk_path=cfg.disk_path)
    model = model_spec_from_gguf(gguf_path)
    fit = optimize_for_model(
        hw=hardware,
        model=model,
        ctx_size=ctx_size if ctx_size is not None else cfg.default_ctx,
        quant_name=model.exact_quant,
        kv_cache_type=_resolve_kv(cfg, kv_cache_type),
        use_total_vram=cfg.use_total_vram if use_total_vram is None else use_total_vram,
        use_total_ram=cfg.use_total_ram if use_total_ram is None else use_total_ram,
        vram_reserve_gib=cfg.vram_reserve_gib if vram_reserve_gib is None else vram_reserve_gib,
        ram_reserve_gib=cfg.ram_reserve_gib if ram_reserve_gib is None else ram_reserve_gib,
        n_parallel=cfg.n_parallel if n_parallel is None else n_parallel,
        calibration_factor=cfg.calibration_factor,
    )
    return hardware, fit


_READABLE_TPS = 8.0  # About as fast as one reads: slower than this, waiting spoils the better answer.


def slower_but_better(results: list[FitResult], than: FitResult, hw: HardwareInfo) -> FitResult | None:
    """A clearly stronger model than the top pick that still writes fast enough to read along.

    The score favours what fits on the graphics card, so on a small card it keeps naming the
    same tiny models. This is the other honest choice.
    """
    def bits(fit: FitResult) -> float:
        return QUANTS[fit.quant.base].bpw if fit.quant.base in QUANTS else fit.quant.bpw

    # It must leave room for the system and the apps. Shared memory is counted once.
    memory = hw.ram.total_gib + sum(g.vram_total_gib for g in hw.gpus if not g.unified_memory)
    pool = [r for r in results if r.fit_tier != "too_large" and r.speed.decode_tps >= _READABLE_TPS
            and r.model.quality_rank >= than.model.quality_rank + 5 and bits(r) >= 3.0
            and r.memory.weights_gib <= 0.6 * memory]
    return max(pool, key=lambda r: (r.model.quality_rank, r.score), default=None)


def build_proposals(
    hw: HardwareInfo,
    results: list[FitResult],
    ctx_size: int | None = None,
    use_total_vram: bool = False,
    vram_reserve_gib: float = 0.0,
    ram_reserve_gib: float = 2.0,
    n_parallel: int = 1,
    calibration_factor: float = 1.0,
) -> list[dict[str, Any]]:
    """Build up to 5 distinct proposals: Best Overall, Higher Quality, Fastest, Coding, Max Context."""
    usable = [r for r in results if r.fit_tier != "too_large"]
    if not usable:
        return []

    proposals: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, int, str]] = set()

    def _add(label: str, tag: str, reason: str, fit: FitResult) -> None:
        key = (fit.model.id, fit.quant.name, fit.ctx_size, fit.kv_cache_type)
        if key in seen_keys:
            return
        seen_keys.add(key)
        proposals.append({
            "key": tag,
            "label": label,
            "reason": reason,
            "fit": fit.to_dict(),
        })

    # 1. Best Overall (highest composite score)
    best = usable[0]
    _add(
        "Best Overall",
        "overall",
        f"Highest balanced score ({best.score:.0f}/100) across quality, speed, and fit.",
        best,
    )

    smarter = slower_but_better(usable, best, hw)
    if smarter:
        _add(
            "Higher Quality",
            "quality",
            f"A stronger model than {best.model.name}, at about {smarter.speed.decode_tps:.0f} tok/s (estimate).",
            smarter,
        )

    # 2. Fastest (highest decode TPS among good-quality >= 4.0 bpw GPU fits, fallback to all usable)
    gpu_fast_pool = [r for r in usable if r.fit_tier in ("optimal_gpu", "tight_gpu") and r.quant.bpw >= 4.0] or usable
    fastest = max(gpu_fast_pool, key=lambda r: r.speed.decode_tps)
    _add(
        "Fastest Response",
        "fastest",
        f"Peak generation speed (~{fastest.speed.decode_tps:.1f} tok/s) with solid quantization ({fastest.quant.name}).",
        fastest,
    )

    # 3. Best for Coding: a model made for code first, a general one that reasons only without any
    coding_pool = ([r for r in usable if "coding" in r.model.use_cases]
                   or [r for r in usable if "reasoning" in r.model.use_cases] or usable)
    coder = max(coding_pool, key=lambda r: r.score)
    _add(
        "Best for Coding",
        "coding",
        f"Top coding/reasoning pick ({coder.model.quality_rank:.0f} tier, {coder.quant.name}, {coder.ctx_size // 1024}k ctx).",
        coder,
    )

    # 4. Max Context (re-optimize top GPU model with context priority when no explicit ctx is forced)
    ctx_fit: FitResult | None = None
    if ctx_size is None:
        anchor = best.model
        candidate = optimize_for_model(
            hw=hw,
            model=anchor,
            priority="context",
            use_total_vram=use_total_vram,
            vram_reserve_gib=vram_reserve_gib,
            ram_reserve_gib=ram_reserve_gib,
            n_parallel=n_parallel,
            calibration_factor=calibration_factor,
        )
        if candidate.fit_tier != "too_large":
            ctx_fit = candidate
    if ctx_fit is None:
        ctx_fit = max(usable, key=lambda r: (r.ctx_size, r.score))
    _add(
        "Max Context",
        "context",
        f"Pushes context window to {ctx_fit.ctx_size // 1024}k tokens with {ctx_fit.kv_cache_type} KV cache & Flash Attention.",
        ctx_fit,
    )

    return proposals


def compare_matrix(
    model_id: str,
    hw: HardwareInfo,
    ctx_size: int | None = None,
    use_total_vram: bool = False,
    vram_reserve_gib: float = 0.0,
    ram_reserve_gib: float = 2.0,
    n_parallel: int = 1,
    calibration_factor: float = 1.0,
    online: bool = False,
    include_vision: bool = True,
) -> dict[str, Any]:
    """Compute a Quant x KV-Cache matrix for visual heatmaps and CLI tables.

    Uses the files actually published for the model when they are known.
    """
    model, named_quant = resolve_model(model_id, online=online)
    ctx = min(model.max_ctx, ctx_size or model.recommended_ctx)
    if model.files or model.exact_quant:
        quants = quants_for_model(model, named_quant)
    else:
        quants = [get_quant(q) for q in ("Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "IQ4_XS", "Q3_K_L", "Q3_K_M", "IQ3_XXS")]
    kv_types: tuple[KvCacheType, ...] = ("f16", "q8_0", "q4_0")
    rows: list[FitResult] = []
    for q in quants:
        for kv in kv_types:
            fit = estimate_fit(
                hw=hw,
                model=model,
                quant=q,
                ctx_size=ctx,
                kv_cache_type=kv,
                n_parallel=n_parallel,
                use_total_vram=use_total_vram,
                vram_reserve_gib=vram_reserve_gib,
                ram_reserve_gib=ram_reserve_gib,
                calibration_factor=calibration_factor,
                include_vision=include_vision,
            )
            fit.sampling = recommend_sampling(model).to_dict()
            fit.max_gpu_ctx = compute_max_gpu_context(
                hw=hw,
                model=model,
                quant=q,
                kv_cache_type=kv,
                flash_attn=fit.flash_attn,
                n_parallel=n_parallel,
                use_total_vram=use_total_vram,
                vram_reserve_gib=vram_reserve_gib,
                include_vision=include_vision,
            )
            fit.recommendations = build_engine_commands(hw, fit, n_parallel=n_parallel)
            rows.append(fit)
    return {
        "model": model.to_dict(),
        "ctx_size": ctx,
        "quants": [q.name for q in quants],
        "kv_types": list(kv_types),
        "cells": [r.to_dict() for r in rows],
    }


_VERDICT_MAP: dict[str, tuple[str, str]] = {
    "optimal_gpu": ("EXCELLENT FIT", "Runs 100% on GPU with comfortable VRAM headroom and full speed."),
    "tight_gpu": ("GOOD FIT (TIGHT VRAM)", "Runs 100% on GPU, close to your VRAM limit — keep other GPU apps closed or lower ctx slightly."),
    "hybrid": ("PARTIAL FIT (HYBRID)", "Splits layers across GPU + system RAM; usable, but slower due to RAM/PCIe bandwidth."),
    "cpu_only": ("SLOW (CPU ONLY)", "Does not fit on GPU VRAM — runs from system RAM only at reduced tok/s."),
    "too_large": ("NOT RECOMMENDED", "Exceeds available RAM — would swap to disk and crawl."),
}


def research_model(
    query: str,
    hw: HardwareInfo | None = None,
    ctx_size: int | None = None,
    use_case: str | None = None,
    priority: PriorityMode = "balanced",
    use_total_vram: bool | None = None,
    use_total_ram: bool | None = None,
    vram_reserve_gib: float | None = None,
    ram_reserve_gib: float | None = None,
    n_parallel: int | None = None,
    online: bool = True,
    limit: int = 5,
    config: UserConfig | None = None,
) -> dict[str, Any]:
    """Search ANY model name (local catalog first, then live Hugging Face Hub) and return clear fit verdicts."""
    from .hf_sync import search_huggingface_models

    cfg = config or load_config()
    hardware = hw or _detect_hardware(disk_path=cfg.disk_path)
    needle = query.strip().lower()
    exact_hit: ModelSpec | None = None
    if parse_repo_ref(query) is not None or needle.endswith(".gguf"):
        exact_hit, _ = resolve_model(query, online=online)
    tokens = [t for t in needle.replace("-", " ").replace("_", " ").split() if t]

    local_hits = []
    for m in get_all_models() if exact_hit is None else []:
        hay = f"{m.id} {m.name} {m.ollama_tag or ''} {m.hf_gguf_repo or ''}".lower().replace("-", " ").replace("_", " ")
        if needle in hay or (tokens and all(tok in hay for tok in tokens)):
            local_hits.append(m)

    # Query Hugging Face Hub if no local hits (or fewer than 2 hits and online=True)
    hf_hits = []
    hf_error: str | None = None
    if exact_hit is not None:
        hf_hits = [exact_hit]
    elif online and (not local_hits or (len(local_hits) < 2 and len(needle) >= 3)):
        try:
            seen_repos = {m.hf_gguf_repo.lower() for m in local_hits if m.hf_gguf_repo}
            seen_ids = {m.id.lower() for m in local_hits}
            for hm in search_huggingface_models(query, limit=limit, fetch_config=True):
                if hm.id.lower() in seen_ids or (hm.hf_gguf_repo and hm.hf_gguf_repo.lower() in seen_repos):
                    continue
                hf_hits.append(hm)
        except Exception as exc:
            hf_error = str(exc)

    combined = (local_hits + hf_hits)[:limit]
    if online:
        combined = enrich_models(combined)
    local_ids = {m.id for m in local_hits}
    eff_total_vram = cfg.use_total_vram if use_total_vram is None else use_total_vram
    eff_total_ram = cfg.use_total_ram if use_total_ram is None else use_total_ram
    eff_vram_res = cfg.vram_reserve_gib if vram_reserve_gib is None else vram_reserve_gib
    eff_ram_res = cfg.ram_reserve_gib if ram_reserve_gib is None else ram_reserve_gib
    eff_parallel = cfg.n_parallel if n_parallel is None else n_parallel

    verdicts: list[dict[str, Any]] = []
    for model in combined:
        fit = optimize_for_model(
            hw=hardware,
            model=model,
            ctx_size=ctx_size if ctx_size is not None else cfg.default_ctx,
            priority=priority,
            use_total_vram=eff_total_vram,
            use_total_ram=eff_total_ram,
            vram_reserve_gib=eff_vram_res,
            ram_reserve_gib=eff_ram_res,
            n_parallel=eff_parallel,
            calibration_factor=cfg.calibration_factor,
        )
        if use_case and use_case != "all":
            fit.sampling = recommend_sampling(model, use_case=use_case).to_dict()
            fit.recommendations = build_engine_commands(hardware, fit, n_parallel=eff_parallel, use_case=use_case)
        verdict, summary = _VERDICT_MAP[fit.fit_tier]
        verdicts.append({
            "suitable": fit.fit_tier in ("optimal_gpu", "tight_gpu", "hybrid"),
            "verdict": verdict,
            "summary": summary,
            "origin": "local" if model.id in local_ids else "huggingface",
            "fit": fit.to_dict(),
        })

    return {
        "query": query,
        "hardware": hardware.to_dict(),
        "local_count": len(local_hits),
        "hf_count": len(hf_hits),
        "hf_error": hf_error,
        "verdicts": verdicts,
    }


def get_engine_commands(
    model_id: str,
    hw: HardwareInfo | None = None,
    ctx_size: int | None = None,
    quant_name: str | None = None,
    kv_cache_type: KvCacheType | None = None,
    use_total_vram: bool | None = None,
    config: UserConfig | None = None,
) -> dict[str, Any]:
    """Return JSON-ready commands for llama.cpp, Ollama, and LM Studio."""
    cfg = config or load_config()
    hardware, fit = analyze_model(
        model_id=model_id,
        hw=hw,
        ctx_size=ctx_size,
        quant_name=quant_name,
        kv_cache_type=kv_cache_type,
        use_total_vram=use_total_vram,
        config=cfg,
    )
    cmds = build_engine_commands(hardware, fit, n_parallel=cfg.n_parallel)
    return {
        "hardware": hardware.to_dict(),
        "fit": fit.to_dict(),
        "engines": {k: v.to_dict() for k, v in cmds.items()},
    }
