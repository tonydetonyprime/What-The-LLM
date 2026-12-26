"""Recommended sampling parameters and maximum 100%-GPU context calculator.

Sampling values come from the official model cards (Qwen3/3.5/3.6/4, Gemma,
DeepSeek-R1, gpt-oss, GLM-4.7, Nemotron 3, Devstral) or, failing that, from the
defaults the author stored in the GGUF file.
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


def recommend_sampling(
    model: ModelSpec,
    use_case: str | None = None,
    thinking: bool | None = None,
) -> SamplingParams:
    """Return the sampling parameters published for a model family, task and thinking mode.

    ``thinking=None`` assumes the family default (thinking on when the model has it).
    Order of trust: model-card values per task > defaults stored by the author in the
    GGUF file > generic task defaults.
    """
    fam = model.family.lower()
    name = f"{model.name} {model.id}".lower()
    task = (use_case or (model.use_cases[0] if model.use_cases else "general")).lower()
    if task == "all":
        task = model.use_cases[0] if model.use_cases else "general"

    if "deepseek" in name or fam.startswith("deepseek3"):
        return SamplingParams(0.6, 0.95, 0, 0.0, 1.0, 0.0, task, "DeepSeek-R1 model card: temp 0.6, top_p 0.95.")

    if fam.startswith("qwen4"):
        if thinking is False:
            return SamplingParams(0.7, 0.80, 20, 0.0, 1.0, 1.5, task, "Qwen4 model card, non-thinking mode.")
        return SamplingParams(1.0, 0.95, 20, 0.0, 1.0, 0.0, task, "Qwen4 model card, thinking mode.")

    if fam.startswith("qwen35"):  # Qwen3.5 / 3.6 / 3.8 share this architecture
        if thinking is False:
            return SamplingParams(0.7, 0.80, 20, 0.0, 1.0, 1.5, task, "Qwen3.5/3.6 model card, non-thinking mode.")
        if task == "coding":
            return SamplingParams(0.6, 0.95, 20, 0.0, 1.0, 0.0, task, "Qwen3.5/3.6 model card, thinking mode for precise coding.")
        return SamplingParams(1.0, 0.95, 20, 0.0, 1.0, 1.5, task, "Qwen3.5/3.6 model card, thinking mode for general tasks.")

    if fam.startswith("qwen3"):
        if thinking is False or "coder" in name or "instruct" in name:
            return SamplingParams(0.7, 0.80, 20, 0.0, 1.0, 0.0, task, "Qwen3 model card, non-thinking mode.")
        return SamplingParams(0.6, 0.95, 20, 0.0, 1.0, 0.0, task, "Qwen3 model card, thinking mode (never use greedy decoding).")

    if "gemma" in fam or "gemma" in name:
        return SamplingParams(1.0, 0.95, 64, 0.0, 1.0, 0.0, task, "Gemma model card: same values for every task.")

    if "gpt-oss" in fam or "gpt-oss" in name:
        return SamplingParams(1.0, 1.0, 0, 0.0, 1.0, 0.0, task, "OpenAI guidance for gpt-oss: temp 1.0, top_p 1.0.")

    if "glm-4.7" in name or "glm 4.7" in name:
        if task == "coding":
            return SamplingParams(0.7, 1.0, 0, 0.0, 1.0, 0.0, task, "GLM-4.7 model card, agentic coding settings.")
        return SamplingParams(1.0, 0.95, 0, 0.0, 1.0, 0.0, task, "GLM-4.7 model card, default settings.")

    if fam.startswith("nemotron") or "nemotron" in name:
        if task == "coding":
            return SamplingParams(0.6, 0.95, 0, 0.0, 1.0, 0.0, task, "Nemotron 3 model card: temp 0.6 for tool calling.")
        return SamplingParams(1.0, 0.95, 0, 0.0, 1.0, 0.0, task, "Nemotron 3 model card: temp 1.0 for reasoning.")

    if "devstral" in name or "codestral" in name:
        return SamplingParams(0.15, 1.0, 0, 0.0, 1.0, 0.0, task, "Devstral model card: low temperature (0.15).")

    author = model.author_sampling
    if author and "temperature" in author:
        return SamplingParams(
            temperature=float(author["temperature"]),
            top_p=float(author.get("top_p", 1.0)),
            top_k=max(0, int(author.get("top_k", 0))),
            min_p=float(author.get("min_p", 0.0)),
            repeat_penalty=float(author.get("repeat_penalty", 1.0)),
            mode=task,
            note="Defaults stored in the GGUF file by the model author.",
        )

    # Generic task defaults
    if task == "coding":
        return SamplingParams(0.2, 0.95, 40, 0.05, 1.0, 0.0, task, "Generic default: low temperature for code and tool calls.")
    if task == "reasoning":
        return SamplingParams(0.6, 0.95, 40, 0.05, 1.0, 0.0, task, "Generic default: moderate temperature for step-by-step reasoning.")
    if task == "fast":
        return SamplingParams(0.5, 0.95, 40, 0.05, 1.0, 0.0, task, "Generic default for short assistant answers.")
    return SamplingParams(0.7, 0.95, 40, 0.05, 1.0, 0.0, task, "Generic default for chat and writing.")


def compute_max_gpu_context(
    hw: HardwareInfo,
    model: ModelSpec,
    quant: QuantSpec,
    kv_cache_type: KvCacheType = "q8_0",
    flash_attn: bool = True,
    n_parallel: int = 1,
    use_total_vram: bool = False,
    vram_reserve_gib: float = 0.0,
    include_vision: bool = True,
) -> int:
    """Return the largest standard context length (2k..max_ctx) that fits 100% in VRAM."""
    if not hw.gpus:
        return 0
    budget_bytes = effective_vram_budget(hw, use_total_vram=use_total_vram, vram_reserve_gib=vram_reserve_gib) * (1024.0 ** 3)
    weights_bytes = compute_weights_bytes(model, quant)
    overhead_base = 0.45 * (1024.0 ** 3)
    if model.lookup_params_b:
        weights_bytes *= 1.0 - min(0.95, model.lookup_params_b / max(0.01, model.params_b))
    if include_vision:
        budget_bytes -= model.mmproj_gib * (1024.0 ** 3)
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
