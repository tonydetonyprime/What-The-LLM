"""Sampling parameters with their source, and the maximum 100%-GPU context calculator.

Nothing here is presented as the maker's advice unless the maker published it. In
order of trust:

1. ``card``: the model card's advice per task and thinking mode, for that maker's own
   model and version only;
2. ``maker``: the maker's ``generation_config.json`` (:mod:`.maker_sampling`);
3. ``file``: the values stored in the GGUF file by whoever published it;
4. ``usual``: a common starting point, always announced as not coming from the maker.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

from .calculator import compute_activation_buffer_bytes, compute_kv_bytes, compute_weights_bytes, effective_vram_budget
from .maker_sampling import MAKER_SAMPLING
from .models import HardwareInfo, KvCacheType, ModelSpec, QuantSpec

# What a model is used for. The long labels are shared with the dashboard and the CLI.
USES: dict[str, str] = {
    "general": "everyday chat",
    "coding": "writing code",
    "reasoning": "hard problems",
    "writing": "writing texts",
    "translation": "translation",
    "documents": "long documents",
}


@dataclass(slots=True)
class SamplingParams:
    temperature: float
    top_p: float
    top_k: int
    min_p: float
    repeat_penalty: float
    presence_penalty: float = 0.0
    mode: str = "general"  # A key of USES, or vision | fast
    note: str = ""
    basis: str = "usual"  # card | maker | file | usual
    source: str = ""  # Page where the values can be checked

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# -------------------------------------------------------------------- model cards

_CARD = "https://huggingface.co/"
# A model name is its family, its size and packaging words. Anything more is someone
# else's model built on it, and the card's advice is not theirs.
_SIZE = r"[-_](?:e?\d+(?:\.\d+)?[bm]|flash[-_]next)(?:[-_]a\d+(?:\.\d+)?b)?"
_TAIL = r"(?:[-_.](?:it|instruct|qat|q4[-_]0|unquantized|bf16|gguf))*$"
_OFFICIAL: tuple[tuple[str, str, re.Pattern[str]], ...] = tuple(
    (rule, org, re.compile(pattern))
    for rule, org, pattern in (
        ("qwen3.5", "qwen", r"^qwen3\.5" + _SIZE + _TAIL),
        ("qwen3.6", "qwen", r"^qwen3\.6" + _SIZE + _TAIL),
        ("qwen3.8", "qwen", r"^qwen3\.8" + _SIZE + _TAIL),
        ("qwen4", "qwen", r"^qwen4" + _SIZE + _TAIL),
        ("qwen3", "qwen", r"^qwen3" + _SIZE + _TAIL),
        ("gemma4", "google", r"^gemma[-_]?4" + _SIZE + _TAIL),
        ("gpt-oss", "openai", r"^gpt[-_]oss" + _SIZE + _TAIL),
        ("glm4.7", "zai-org", r"^glm[-_]?4\.7" + _TAIL),
        ("nemotron3", "nvidia", r"^(?:nvidia[-_])?nemotron[-_]3[-_](?:nano|super|ultra)(?:" + _SIZE + r")?" + _TAIL),
        ("devstral", "mistralai", r"^devstral(?:[-_]small)?(?:[-_]\d{4})?(?:[-_]24b)?" + _TAIL),
    )
)


def _maker_entry(model: ModelSpec) -> dict[str, Any]:
    return MAKER_SAMPLING.get((model.hf_gguf_repo or "").lower(), {})


def _basename(reference: str) -> str:
    name = reference.rsplit("/", 1)[-1].strip().lower().replace(" ", "-")
    return re.sub(r"^(?:qwen|google|openai|nvidia|zai-org|mistralai)_", "", name)  # Repackagers prefix the maker.


def _official_family(model: ModelSpec) -> str | None:
    """The model-card rule that applies, only to a maker's own model."""
    base = _maker_entry(model).get("base", "")
    if base:
        org, _, name = base.lower().partition("/")
        return next((rule for rule, maker, pattern in _OFFICIAL if maker == org and pattern.match(name)), None)
    names = [_basename(n) for n in (model.hf_gguf_repo, model.id, model.name) if n]
    return next((rule for rule, _, pattern in _OFFICIAL if any(pattern.match(n) for n in names)), None)


def _from_card(family: str, task: str, thinking: bool | None) -> SamplingParams | None:
    """The values printed on the model card for this task, when it prints any."""
    def card(repo: str, temperature: float, top_p: float, top_k: int, note: str, presence: float = 0.0) -> SamplingParams:
        return SamplingParams(temperature, top_p, top_k, 0.0, 1.0, presence, task, note, "card", _CARD + repo)

    if family == "qwen3.5":
        repo = "Qwen/Qwen3.5-9B"
        if thinking is False:
            if task == "reasoning":
                return card(repo, 1.0, 0.95, 20, "Qwen3.5 model card: non-thinking mode, reasoning tasks.", 1.5)
            return card(repo, 0.7, 0.8, 20, "Qwen3.5 model card: non-thinking mode, general tasks.", 1.5)
        if task == "coding":
            return card(repo, 0.6, 0.95, 20, "Qwen3.5 model card: thinking mode, precise coding.")
        return card(repo, 1.0, 0.95, 20, "Qwen3.5 model card: thinking mode, general tasks.", 1.5)
    if family == "qwen3.6":
        repo = "Qwen/Qwen3.6-27B"
        if thinking is False:
            return card(repo, 0.7, 0.8, 20, "Qwen3.6 model card: non-thinking mode.", 1.5)
        if task == "coding":
            return card(repo, 0.6, 0.95, 20, "Qwen3.6 model card: thinking mode, precise coding.")
        return card(repo, 1.0, 0.95, 20, "Qwen3.6 model card: thinking mode, general tasks.")
    if family in ("qwen3.8", "qwen4"):
        repo, label = ("Qwen/Qwen3.8-27B", "Qwen3.8") if family == "qwen3.8" else ("Qwen/Qwen4-35B-A3B", "Qwen4")
        if thinking is False:
            return card(repo, 0.7, 0.8, 20, f"{label} model card: non-thinking mode, every task.", 1.5)
        return card(repo, 1.0, 0.95, 20, f"{label} model card: thinking mode, every task.")
    if family == "qwen3":
        repo = "Qwen/Qwen3-8B"
        if thinking is False:
            return card(repo, 0.7, 0.8, 20, "Qwen3 model card: non-thinking mode, every task.")
        return card(repo, 0.6, 0.95, 20, "Qwen3 model card: thinking mode, every task. Never use greedy decoding.")
    if family == "gemma4":
        return card("google/gemma-4-12B-it", 1.0, 0.95, 64, "Gemma 4 model card: one setting across all use cases.")
    if family == "glm4.7":
        if task == "coding":
            return card("zai-org/GLM-4.7", 0.7, 1.0, 0, "GLM-4.7 model card: the settings it used for coding-agent tests.")
        return card("zai-org/GLM-4.7", 1.0, 0.95, 0, "GLM-4.7 model card: default settings, most tasks.")
    if family == "nemotron3":
        repo = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
        if task == "coding":
            return card(repo, 0.6, 0.95, 0, "Nemotron 3 model card: tool calling.")
        return card(repo, 1.0, 1.0, 0, "Nemotron 3 model card: reasoning tasks.")
    if family == "devstral":
        return card("mistralai/Devstral-Small-2505", 0.15, 1.0, 0, "Devstral model card: its examples use temperature 0.15.")
    return None


# ------------------------------------------------------------------- the choice

# Common starting points, used only when the maker publishes nothing.
_USUAL = {"coding": 0.2, "reasoning": 0.6, "fast": 0.5, "writing": 0.9, "translation": 0.3, "documents": 0.3}


def _published(values: dict[str, Any], task: str, basis: str, note: str, source: str = "") -> SamplingParams:
    return SamplingParams(
        temperature=float(values["temperature"]),
        top_p=float(values.get("top_p", 1.0)),
        top_k=max(0, int(values.get("top_k", 0))),
        min_p=float(values.get("min_p", 0.0)),
        repeat_penalty=float(values.get("repetition_penalty", values.get("repeat_penalty", 1.0))),
        mode=task,
        note=note,
        basis=basis,
        source=source,
    )


def recommend_sampling(
    model: ModelSpec,
    use_case: str | None = None,
    thinking: bool | None = None,
) -> SamplingParams:
    """Return the sampling parameters for a model and a use, saying where they come from.

    ``thinking=None`` assumes the family default (thinking on when the model has it).
    """
    task = (use_case or (model.use_cases[0] if model.use_cases else "general")).lower()
    if task == "all":
        task = model.use_cases[0] if model.use_cases else "general"

    family = _official_family(model)
    if family and (found := _from_card(family, task, thinking)):
        return found

    entry = _maker_entry(model)
    if "temperature" in entry:
        note = "The maker's own default (generation_config.json): they give one setting for every use."
        return _published(entry, task, "maker", note, entry["source"])

    if model.author_sampling and "temperature" in model.author_sampling:
        note = "Stored in the model file by whoever published it."
        return _published(model.author_sampling, task, "file", note)

    note = f"The maker publishes no setting. A usual starting point for {USES.get(task, 'chat')}, to adjust to taste."
    if family == "gpt-oss":
        note = "OpenAI publishes no temperature for gpt-oss. A usual starting point, to adjust to taste."
    return SamplingParams(_USUAL.get(task, 0.7), 0.95, 40, 0.05, 1.0, 0.0, task, note)


def reasoning_level(model: ModelSpec, use_case: str | None) -> str | None:
    """The system-prompt line gpt-oss reads to decide how long to think."""
    if _official_family(model) != "gpt-oss":
        return None
    level = {"general": "low", "translation": "low", "reasoning": "high"}.get(use_case or "general", "medium")
    return f"Reasoning: {level}"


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
