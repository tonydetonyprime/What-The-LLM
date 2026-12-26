"""Automatic parameter optimizer and ready-to-run config generator.

Supports all three target local LLM engines:
- llama.cpp (`llama-server` & `llama-cli`)
- Ollama (`ollama run` + `Modelfile` + environment variables)
- LM Studio (`lms load` CLI + UI settings checklist)
"""

from __future__ import annotations

import re
from typing import Literal

from .calculator import estimate_fit
from .models import EngineCommand, EngineName, FitResult, HardwareInfo, KvCacheType, ModelSpec
from .quant import QUANTS, find_model_file, quants_for_model
from .sampling import compute_max_gpu_context, recommend_sampling

PriorityMode = Literal["balanced", "quality", "speed", "context"]


def llama_model_args(model: ModelSpec, quant_name: str) -> list[str]:
    """llama.cpp arguments that load exactly the recommended file."""
    if model.local_path:
        return ["-m", f'"{model.local_path}"']
    entry = find_model_file(model, quant_name)
    if model.hf_gguf_repo and entry is not None and "@" in str(entry["quant"]):
        return ["-hf", model.hf_gguf_repo, "-hff", f'"{entry["file"]}"']
    if model.hf_gguf_repo:
        return ["-hf", f"{model.hf_gguf_repo}:{quant_name}"]
    return ["-m", f"{model.id}-{quant_name}.gguf"]


def ollama_source(model: ModelSpec, quant_name: str) -> str:
    """What Ollama should pull: the exact Hugging Face file when known, else the library tag."""
    if model.local_path:
        return model.local_path
    if model.hf_gguf_repo and (model.files or model.source == "hf_live"):
        return f"hf.co/{model.hf_gguf_repo}:{quant_name.split('@', 1)[0]}"
    return model.ollama_tag or model.id


def lmstudio_key(model: ModelSpec) -> str:
    """Model key LM Studio gives to a downloaded repository."""
    name = (model.hf_gguf_repo or model.lmstudio_search or model.id).rsplit("/", 1)[-1].lower()
    return re.sub(r"[-_]gguf$", "", name)


def _recommended_threads(hw: HardwareInfo) -> int:
    # Rule of thumb in llama.cpp: physical cores (avoid hyperthreading contention).
    return max(1, hw.cpu.physical_cores)


def _recommended_batch(hw: HardwareInfo, fit: FitResult) -> tuple[int, int]:
    """Return (batch_size, ubatch_size) tuned for VRAM headroom and GPU compute.

    The memory estimate already reserves a compute buffer for a 512-token ubatch, so
    a smaller one is only worth its slower prompt processing when VRAM is tight.
    """
    if fit.n_gpu_layers == 0:
        return (512, 256)
    if fit.fit_tier == "optimal_gpu" or fit.n_cpu_moe > 0:
        return (2048, 512)
    return (512, 256)


def build_engine_commands(
    hw: HardwareInfo,
    fit: FitResult,
    n_parallel: int = 1,
    use_case: str | None = None,
) -> dict[EngineName, EngineCommand]:
    """Generate optimized, copy-paste-ready commands (including sampling params) for all 3 engines."""
    threads = _recommended_threads(hw)
    batch_b, batch_ub = _recommended_batch(hw, fit)
    ngl = 99 if fit.n_gpu_layers == fit.total_layers else fit.n_gpu_layers
    model_file = f"{fit.model.id}-{fit.quant.name}.gguf"
    fa_flag = "on" if fit.flash_attn else "off"
    slots = max(1, int(n_parallel))
    samp = recommend_sampling(fit.model, use_case=use_case)

    # --- 1. llama.cpp ---
    llama_parts = [
        "llama-server",
        *llama_model_args(fit.model, fit.quant.name),
        f"-ngl {ngl}",
        # llama-server shares -c between its slots, so scale it to keep the full context per request.
        f"-c {fit.ctx_size * slots}",
        f"-t {threads}",
        f"-b {batch_b}",
        f"-ub {batch_ub}",
        f"-fa {fa_flag}",
    ]
    if fit.flash_attn and fit.kv_cache_type != "f16":
        llama_parts.extend([
            f"--cache-type-k {fit.kv_cache_type}",
            f"--cache-type-v {fit.kv_cache_type}",
        ])
    llama_parts.extend([
        f"--temp {samp.temperature}",
        f"--top-p {samp.top_p}",
        f"--top-k {samp.top_k}",
        f"--min-p {samp.min_p}",
        f"--repeat-penalty {samp.repeat_penalty}",
    ])
    if samp.presence_penalty > 0:
        llama_parts.append(f"--presence-penalty {samp.presence_penalty}")
    if len(hw.gpus) > 1:
        splits = ",".join(f"{max(1, round(g.vram_total_gib))}" for g in hw.gpus)
        llama_parts.extend(["--tensor-split", splits])
    if fit.n_cpu_moe > 0:
        llama_parts.append(f"--n-cpu-moe {fit.n_cpu_moe}")
    # Explicit port: llama-server's default changed over time (8080, then 9931).
    llama_parts.extend([f"-np {slots}", "--port 8080"])
    llama_cmd = " ".join(llama_parts)

    llama_cli_cmd = llama_cmd.replace("llama-server", "llama-cli", 1).replace(f" -np {slots} --port 8080", "")
    llama_notes = [
        f"Threads set to {threads} physical cores (avoids SMT/HT slowdown during matrix ops).",
        "Use -ngl 99 to offload all layers automatically when VRAM allows." if ngl == 99 else f"Partial offload: {ngl}/{fit.total_layers} layers on GPU.",
        f"Sampling ({samp.mode}): temp={samp.temperature}, top_p={samp.top_p}, top_k={samp.top_k}, min_p={samp.min_p}, repeat_penalty={samp.repeat_penalty}.",
    ]
    if fit.model.hf_gguf_repo:
        llama_notes.append(f"Or load a local file with: -m path\\to\\{model_file}")
    if fit.kv_cache_type != "f16":
        llama_notes.append(
            f"KV cache quantized to {fit.kv_cache_type} (cuts KV VRAM roughly in half vs f16 with Flash Attention)."
        )

    llama_engine = EngineCommand(
        engine="llama.cpp",
        command=llama_cmd,
        extra_config=f"# Interactive CLI variant:\n{llama_cli_cmd}",
        notes=llama_notes,
    )

    # --- 2. Ollama ---
    tag = ollama_source(fit.model, fit.quant.name)
    env_lines = [
        f"OLLAMA_FLASH_ATTENTION={'1' if fit.flash_attn else '0'}",
        f"OLLAMA_KV_CACHE_TYPE={fit.kv_cache_type}",
        "OLLAMA_MAX_LOADED_MODELS=1",
        f"OLLAMA_NUM_PARALLEL={slots}",
    ]
    ps_env = "; ".join('$env:{}="{}"'.format(*line.split("=", 1)) for line in env_lines)
    ollama_cmd = "ollama create opt-model -f Modelfile" if fit.model.local_path else f"ollama run {tag}"
    modelfile_lines = [
        f"FROM {tag}",
        f"PARAMETER num_ctx {fit.ctx_size}",
        # Ollama has no per-expert placement: let it split MoE models on its own.
        *([f"PARAMETER num_gpu {ngl}"] if fit.n_cpu_moe == 0 else []),
        f"PARAMETER num_thread {threads}",
        f"PARAMETER num_batch {batch_ub}",
        f"PARAMETER temperature {samp.temperature}",
        f"PARAMETER top_p {samp.top_p}",
        f"PARAMETER top_k {samp.top_k}",
        f"PARAMETER min_p {samp.min_p}",
        f"PARAMETER repeat_penalty {samp.repeat_penalty}",
    ]
    if samp.presence_penalty > 0:
        modelfile_lines.append(f"PARAMETER presence_penalty {samp.presence_penalty}")

    ollama_extra = (
        "# PowerShell env vars (apply before starting Ollama):\n"
        f"{ps_env}\n\n"
        "# Optional Modelfile (save as Modelfile, then `ollama create opt-model -f Modelfile`):\n"
        + "\n".join(modelfile_lines)
    )
    ollama_notes = [
        "Note: Ollama defaults to 2048-4096 ctx unless num_ctx is set in a Modelfile or API call.",
        f"Sampling ({samp.mode}): {samp.note}",
        "Default Ollama library tags are usually Q4_K_M; pull specific HF quants with `ollama run hf.co/<repo>:<quant>`."
        if not fit.model.hf_gguf_repo
        else f"Exact quant via Ollama: ollama run hf.co/{fit.model.hf_gguf_repo}:{fit.quant.name}",
    ]
    ollama_engine = EngineCommand(
        engine="ollama",
        command=ollama_cmd,
        extra_config=ollama_extra,
        notes=ollama_notes,
    )

    # --- 3. LM Studio ---
    search_key = lmstudio_key(fit.model)
    lms_gpu = "max" if ngl == 99 else f"{ngl / max(1, fit.total_layers):.2f}"
    lms_cmd = f"lms load {search_key} --context-length {fit.ctx_size}" + ("" if fit.n_cpu_moe else f" --gpu {lms_gpu}")
    lms_checklist = (
        f"Model search: {search_key} ({fit.quant.name})\n"
        f"GPU Offload: {'MAX (' + str(fit.total_layers) + '/' + str(fit.total_layers) + ' layers)' if ngl == 99 else f'{ngl}/{fit.total_layers} layers'}\n"
        f"Context Length: {fit.ctx_size}\n"
        f"Flash Attention: {'ON' if fit.flash_attn else 'OFF'}\n"
        f"K Cache Quant: {fit.kv_cache_type.upper()} | V Cache Quant: {fit.kv_cache_type.upper()}\n"
        f"Evaluation Batch Size: {batch_ub} | CPU Threads: {threads}\n"
        f"Temperature: {samp.temperature} | Top P: {samp.top_p} | Top K: {samp.top_k} | Min P: {samp.min_p}\n"
        f"Repeat Penalty: {samp.repeat_penalty}"
        + (f" | Presence Penalty: {samp.presence_penalty}" if samp.presence_penalty > 0 else "")
        + (f"\nForce MoE weights onto CPU: {fit.n_cpu_moe} layers" if fit.n_cpu_moe else "")
        + "\nKeep Model in Memory: ON | Use mmap: ON"
    )
    lmstudio_engine = EngineCommand(
        engine="lmstudio",
        command=lms_cmd,
        extra_config=lms_checklist,
        notes=[
            "Apply these settings in LM Studio -> My Models -> Load Parameters (right sidebar).",
            "Disable speculative/draft models unless you have at least 1-2 GiB spare VRAM.",
        ],
    )

    return {
        "llama.cpp": llama_engine,
        "ollama": ollama_engine,
        "lmstudio": lmstudio_engine,
    }


def optimize_for_model(
    hw: HardwareInfo,
    model: ModelSpec,
    ctx_size: int | None = None,
    quant_name: str | None = None,
    kv_cache_type: KvCacheType | None = None,
    priority: PriorityMode = "balanced",
    use_total_vram: bool = False,
    use_total_ram: bool = False,
    vram_reserve_gib: float = 0.0,
    ram_reserve_gib: float = 2.0,
    n_parallel: int = 1,
    calibration_factor: float = 1.0,
    include_vision: bool = True,
) -> FitResult:
    """Find the best (quant, kv_cache_type, ctx_size) config for a single model."""
    target_ctx = min(model.max_ctx, ctx_size if ctx_size is not None else model.recommended_ctx)

    # Exact .gguf file > files published on Hugging Face > generic quant table.
    quant_candidates = quants_for_model(model, quant_name)

    if kv_cache_type is not None:
        kv_candidates: list[KvCacheType] = [kv_cache_type]
    elif priority == "context":
        kv_candidates = ["q8_0", "q4_0", "f16"]
    elif priority == "quality":
        kv_candidates = ["f16", "q8_0"]
    else:
        kv_candidates = ["q8_0", "f16", "q4_0"]

    # If user didn't force ctx, try requested ctx and smaller fallbacks for context priority
    ctx_candidates = [target_ctx]
    if ctx_size is None and priority == "context":
        for c in (32768, 16384, 8192):
            if c <= model.max_ctx and c not in ctx_candidates:
                ctx_candidates.append(c)

    best: FitResult | None = None
    best_rank = -1.0

    for ctx in ctx_candidates:
        for quant in quant_candidates:
            for kv in kv_candidates:
                fit = estimate_fit(
                    hw=hw,
                    model=model,
                    quant=quant,
                    ctx_size=ctx,
                    kv_cache_type=kv,
                    n_parallel=n_parallel,
                    use_total_vram=use_total_vram,
                    use_total_ram=use_total_ram,
                    vram_reserve_gib=vram_reserve_gib,
                    ram_reserve_gib=ram_reserve_gib,
                    calibration_factor=calibration_factor,
                    include_vision=include_vision,
                )
                # Rank according to user priority
                fit_weight = {
                    "optimal_gpu": 1.25,
                    "tight_gpu": 1.15,
                    "hybrid": 0.72,
                    "cpu_only": 0.45,
                    "too_large": 0.05,
                }[fit.fit_tier]

                if priority == "speed":
                    raw = fit.speed.decode_tps * fit_weight * (0.5 + 0.5 * fit.quant.quality_score)
                elif priority == "quality":
                    # Strongly prefer >=Q4_K_M and full GPU over aggressive Q2/Q3 cramping
                    raw = fit.quant.quality_score * 100.0 * fit_weight + fit.speed.decode_tps * 0.25
                elif priority == "context":
                    raw = (fit.ctx_size / 1024.0) * 10.0 * fit_weight + fit.quant.quality_score * 25.0
                else:  # balanced
                    # Published files mix precisions: judge the format, not the average bits of the file.
                    nominal_bpw = QUANTS[fit.quant.base].bpw if fit.quant.base else fit.quant.bpw
                    if nominal_bpw < 3.0:
                        q_penalty = 0.45  # Heavy degradation (Q2_K / IQ2_XS)
                    elif nominal_bpw < 3.6:
                        q_penalty = 0.72
                    else:
                        q_penalty = 1.0
                    raw = fit.score * fit_weight * q_penalty
                    # Prefer sweet-spot Q4_K_M / Q5_K_M / Q6_K / Q8_0 with q8_0 KV cache
                    if (fit.quant.base or fit.quant.name) in ("Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"):
                        raw *= 1.06
                    if kv == "q8_0":
                        raw *= 1.02

                if raw > best_rank:
                    best_rank = raw
                    best = fit

    assert best is not None
    best.sampling = recommend_sampling(best.model).to_dict()
    best.max_gpu_ctx = compute_max_gpu_context(
        hw=hw,
        model=best.model,
        quant=best.quant,
        kv_cache_type=best.kv_cache_type,
        flash_attn=best.flash_attn,
        n_parallel=n_parallel,
        use_total_vram=use_total_vram,
        vram_reserve_gib=vram_reserve_gib,
        include_vision=include_vision,
    )
    best.recommendations = build_engine_commands(hw, best, n_parallel=n_parallel)
    return best
