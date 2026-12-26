"""Recommended sampling parameters and maximum 100%-GPU context calculator.

Sampling defaults follow published model-card recommendations for modern open
LLM families (Qwen3/3.5/4, Gemma 4, DeepSeek-R1/V4, gpt-oss, Llama 3/4,
Mistral/Devstral, Phi-4) tuned for the target task (coding, reasoning, chat).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .calculator import compute_activation_buffer_bytes, compute_kv_bytes, compute_weights_bytes, effective_vram_budget
from .models import HardwareInfo, KvCacheType, ModelSpec, QuantSpec


@dataclass(slots=True)
class SamplingParams:
    temperature: float
    top_p: float
    top_k: int
    min_p: float
    repeat_penalty: float
    presence_penalty: float = 0.0
    mode: str = "general"  # coding | reasoning | general | vision | fast | creative
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def recommend_sampling(model: ModelSpec, use_case: str | None = None) -> SamplingParams:
    """Return realistic recommended sampling parameters for model family + task."""
    fam = model.family.lower()
    name = model.name.lower()
    task = (use_case or (model.use_cases[0] if model.use_cases else "general")).lower()
    if task == "all":
        task = model.use_cases[0] if model.use_cases else "general"

    # Family-specific published guidance
    if "deepseek" in fam or "deepseek" in name or "r1" in name:
        if task == "coding":
            return SamplingParams(0.6, 0.95, 40, 0.05, 1.0, 0.0, "coding", "DeepSeek official range: temp 0.6 avoids loops during reasoning.")
        return SamplingParams(0.6, 0.95, 40, 0.05, 1.0, 0.0, task, "DeepSeek reasoning card recommends temp 0.5–0.7, top_p 0.95, no repeat penalty.")

    if "qwen35" in fam or "qwen4" in fam or "qwen3" in fam:
        if task == "coding":
            return SamplingParams(0.6, 0.95, 20, 0.0, 1.0, 1.0, "coding", "Qwen3/3.5/4 thinking mode: temp 0.6, top_p 0.95, top_k 20 (use 0.2–0.3 if non-thinking).")
        if task == "reasoning":
            return SamplingParams(0.6, 0.95, 20, 0.0, 1.0, 1.5, "reasoning", "Qwen3/3.5/4 thinking: presence_penalty 1.5 prevents endless reasoning loops.")
        return SamplingParams(0.7, 0.80, 20, 0.0, 1.05, 1.0, task, "Qwen3/3.5/4 balanced chat: temp 0.7, top_p 0.80, top_k 20.")

    if "gemma4" in fam or "gemma3" in fam or "gemma" in name:
        if task == "coding":
            return SamplingParams(0.3, 0.90, 40, 0.05, 1.0, 0.0, "coding", "Gemma 4 coding: lower temp (0.2–0.4) keeps syntax & tool calls deterministic.")
        return SamplingParams(1.0, 0.95, 64, 0.05, 1.0, 0.0, task, "Google Gemma card default: temp 1.0, top_p 0.95, top_k 64.")

    if "gpt-oss" in fam or "gpt-oss" in name:
        if task == "coding":
            return SamplingParams(0.4, 0.95, 40, 0.05, 1.0, 0.0, "coding", "gpt-oss coding: temp 0.3–0.5 for crisp tool calls & diffs.")
        return SamplingParams(0.7, 0.95, 40, 0.05, 1.0, 0.0, task, "gpt-oss balanced reasoning default (temp 0.6–1.0).")

    if "mistral" in fam or "devstral" in name:
        return SamplingParams(0.15 if task == "coding" else 0.35, 0.95, 40, 0.05, 1.05, 0.0, task, "Mistral/Devstral agents perform best at low temperature (0.1–0.35).")

    if "phi" in fam or "phi" in name:
        return SamplingParams(0.2 if task == "coding" else 0.5, 0.90, 40, 0.05, 1.05, 0.0, task, "Phi-4 favors focused low-temperature sampling.")

    # Generic sensible task defaults
    if task == "coding":
        return SamplingParams(0.2, 0.90, 30, 0.05, 1.05, 0.0, "coding", "Low temperature for deterministic code and JSON/tool calls.")
    if task == "reasoning":
        return SamplingParams(0.6, 0.95, 40, 0.05, 1.05, 0.0, "reasoning", "Moderate temperature for chain-of-thought exploration.")
    if task == "fast":
        return SamplingParams(0.5, 0.90, 40, 0.05, 1.05, 0.0, "fast", "Crisp, focused answers for fast assistant tasks.")
    return SamplingParams(0.7, 0.90, 40, 0.05, 1.08, 0.0, task, "Balanced default for general chat and writing.")


def compute_max_gpu_context(
    hw: HardwareInfo,
    model: ModelSpec,
    quant: QuantSpec,
    kv_cache_type: KvCacheType = "q8_0",
    flash_attn: bool = True,
    n_parallel: int = 1,
    use_total_vram: bool = False,
    vram_reserve_gib: float = 0.0,
) -> int:
    """Return the largest standard context length (2k..max_ctx) that fits 100% in VRAM."""
    if not hw.gpus:
        return 0
    budget_bytes = effective_vram_budget(hw, use_total_vram=use_total_vram, vram_reserve_gib=vram_reserve_gib) * (1024.0 ** 3)
    weights_bytes = compute_weights_bytes(model, quant)
    overhead_base = 0.45 * (1024.0 ** 3)
    usable = max(0.0, (budget_bytes - overhead_base) / 1.04)

    candidates = [2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576]
    best = 0
    for ctx in candidates:
        if ctx > model.max_ctx:
            break
        kv_bytes, _ = compute_kv_bytes(model, ctx, kv_cache_type, n_parallel)
        act_bytes = compute_activation_buffer_bytes(model, ctx, flash_attn)
        if weights_bytes + kv_bytes + act_bytes <= usable:
            best = ctx
        else:
            break
    if best == 0 and model.max_ctx >= 1024:
        kv_bytes, _ = compute_kv_bytes(model, 1024, kv_cache_type, n_parallel)
        act_bytes = compute_activation_buffer_bytes(model, 1024, flash_attn)
        if weights_bytes + kv_bytes + act_bytes <= usable:
            return 1024
    return best
