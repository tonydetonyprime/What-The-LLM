"""Complete tuning profiles: one model x one app x one harness x this machine.

``build_tuning`` picks the context, the file and the memory placement the harness
needs, then translates them into every relevant setting of the target application,
each with its value and the reason behind it. Nothing here is a fixed preset: the
values follow the exact model layout and the detected hardware.
"""

from __future__ import annotations

import functools
import re
import shlex
import subprocess
from dataclasses import dataclass, field, replace
from typing import Any, Callable

from .models import FitResult, HardwareInfo, KvCacheType, ModelSpec
from .quant import KV_BYTES_PER_ELEMENT, KV_QUALITY_FACTOR, find_model_file
from .recommender import (
    PriorityMode,
    _recommended_batch,
    _recommended_threads,
    llama_model_args,
    lmstudio_key,
    ollama_source,
    optimize_for_model,
)
from .sampling import USES, SamplingParams, reasoning_level, recommend_sampling
from .wiring import HARNESS_NEEDS, ConfigFile, Endpoint, HarnessNeeds, HarnessWiring, Setting, wire_harness

_MIB = 1024.0 ** 2
_GIB_IN_MIB = 1024.0

# The context each use asks for: (enough to work, as much as helps). This is wtl's own
# choice, not a published figure; it only grows while speed and quality hold.
USE_CONTEXT: dict[str, tuple[int, int]] = {
    "general": (8192, 32768),
    "coding": (32768, 131072),
    "reasoning": (16384, 65536),
    "writing": (16384, 65536),
    "translation": (8192, 16384),
    "documents": (32768, 262144),
}


@dataclass(frozen=True, slots=True)
class AppTarget:
    id: str
    name: str
    base_url: str
    apis: tuple[str, ...]  # API families the local server implements
    api_key: str = "local"


APPS: dict[str, AppTarget] = {
    a.id: a
    for a in (
        AppTarget("llama.cpp", "llama.cpp (llama-server)", "http://127.0.0.1:8080", ("openai", "anthropic", "responses")),
        AppTarget("ollama", "Ollama", "http://127.0.0.1:11434", ("openai", "anthropic", "responses"), "ollama"),
        AppTarget("lmstudio", "LM Studio", "http://127.0.0.1:1234", ("openai", "anthropic", "responses"), "lmstudio"),
        AppTarget("koboldcpp", "KoboldCpp", "http://127.0.0.1:5001", ("openai", "anthropic", "responses")),
        AppTarget("atomic-chat", "Atomic Chat", "http://127.0.0.1:1337", ("openai",)),
        AppTarget("jan", "Jan", "http://127.0.0.1:1337", ("openai",)),
        AppTarget("unsloth-studio", "Unsloth Studio", "http://127.0.0.1:8888", ("openai", "anthropic"), "<API key printed by unsloth run>"),
    )
}


@dataclass(slots=True)
class TuningProfile:
    app: AppTarget
    harness: str | None
    task: str
    fit: FitResult
    served_name: str
    thinking: bool | None
    vision: bool
    sampling: SamplingParams
    settings: list[Setting]
    env: dict[str, str]
    commands: list[str]  # PowerShell-ready, in order
    files: list[ConfigFile]
    wiring: HarnessWiring | None
    notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "app": self.app.id,
            "harness": self.harness,
            "task": self.task,
            "endpoint": {"base_url": self.app.base_url, "model": self.served_name, "apis": list(self.app.apis)},
            "thinking": self.thinking,
            "vision": self.vision,
            "sampling": self.sampling.to_dict(),
            "settings": [s.to_dict() for s in self.settings],
            "env": self.env,
            "commands": self.commands,
            "files": [f.to_dict() for f in self.files],
            "harness_setup": None if self.wiring is None else {
                "settings": [s.to_dict() for s in self.wiring.settings],
                "env": self.wiring.env,
                "run": self.wiring.run,
                "notes": self.wiring.notes,
            },
            "notes": self.notes,
            "warnings": self.warnings,
            "fit": self.fit.to_dict(),
        }


# ------------------------------------------------------------------ installed build


@functools.lru_cache(maxsize=4)
def llama_server_flags(path: str) -> frozenset[str]:
    """Flags accepted by the installed llama-server (empty when it cannot be probed)."""
    return frozenset(re.findall(r"(?<![\w-])--?[a-z][\w-]*", _run_probe(path, "--help")))


@functools.lru_cache(maxsize=4)
def llama_server_sees_gpu(path: str) -> bool | None:
    """Whether the installed llama-server can use a GPU (None when it cannot be probed)."""
    out = _run_probe(path, "--list-devices")
    if "available devices" not in out.lower():
        return None
    return bool(re.search(r"^\s*(?:CUDA|Vulkan|ROCm|HIP|SYCL|MTL|Metal|OpenCL|CANN)\w*\s*:", out, flags=re.MULTILINE | re.IGNORECASE))


def _run_probe(path: str, flag: str) -> str:
    try:
        proc = subprocess.run([path, flag], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return proc.stdout + proc.stderr


# -------------------------------------------------------------------------- choices


def served_name(model: ModelSpec) -> str:
    """Short, stable name the local server exposes to harnesses."""
    name = model.id.rsplit("/", 1)[-1].lower()
    name = re.sub(r"[-_.]gguf$", "", name)
    return re.sub(r"[^a-z0-9._-]+", "-", name).strip("-") or "local-model"


_TIER_RANK = {"optimal_gpu": 0, "tight_gpu": 1, "hybrid": 2, "cpu_only": 3, "too_large": 4}
_SMALLER_CTX = (49152, 32768, 24576, 16384, 8192, 4096)
_LARGER_CTX = (16384, 32768, 49152, 65536, 98304, 131072, 262144)


def pick_context(fit_at: Callable[[int], FitResult], min_ctx: int, good_ctx: int, max_ctx: int) -> FitResult:
    """Largest useful context that costs neither the GPU placement, nor quality, nor speed.

    The harness minimum comes first: an agent that loses its own instructions is
    useless however fast it is. Smaller windows are only used when it cannot load.
    """
    floor = min(min_ctx, max_ctx)
    best = fit_at(floor)
    if best.fit_tier == "too_large":
        for ctx in _SMALLER_CTX:
            if ctx < floor:
                smaller = fit_at(ctx)
                if smaller.fit_tier != "too_large":
                    return smaller
        return best
    for ctx in _LARGER_CTX:
        if not floor < ctx <= min(good_ctx, max_ctx):
            continue
        larger = fit_at(ctx)
        if (
            _TIER_RANK[larger.fit_tier] > _TIER_RANK[best.fit_tier]
            or larger.quant.quality_score < best.quant.quality_score - 0.005
            or KV_QUALITY_FACTOR[larger.kv_cache_type] < KV_QUALITY_FACTOR[best.kv_cache_type] - 0.01
            or larger.speed.decode_tps < best.speed.decode_tps * 0.92
        ):
            break
        best = larger
    return best


def decide_thinking(model: ModelSpec, decode_tps: float, requested: bool | None) -> bool | None:
    """Thinking mode to run with (None when the model has none)."""
    if model.supports_thinking is not True:
        return None
    if not model.thinking_switch:
        return True  # Always on: the template offers no way to turn it off.
    if requested is not None:
        return requested
    return decode_tps >= 12.0  # Below that, minutes of hidden reasoning precede every answer.


def _free_ram_mib(fit: FitResult) -> float:
    return max(0.0, fit.ram_budget_gib - fit.memory.ram_total_gib) * _GIB_IN_MIB


def _checkpoint_mib(model: ModelSpec, kv: KvCacheType) -> float:
    """Size of one llama.cpp context checkpoint (sliding-window cache + recurrent state)."""
    window = (model.sliding_window or 0) + 512
    swa = (model.kv_elems_swa or 0.0) * window * KV_BYTES_PER_ELEMENT[kv]
    return (swa + (model.recurrent_state_bytes or 0.0)) / _MIB


@dataclass(slots=True)
class _Plan:
    """Inputs shared by every application builder."""

    hw: HardwareInfo
    fit: FitResult
    name: str
    needs: HarnessNeeds
    slots: int
    thinking: bool | None
    vision: bool
    samp: SamplingParams

    @property
    def model(self) -> ModelSpec:
        return self.fit.model

    @property
    def ngl(self) -> int:
        return 99 if self.fit.n_gpu_layers == self.fit.total_layers else self.fit.n_gpu_layers

    @property
    def layers_text(self) -> str:
        f = self.fit
        if f.n_cpu_moe:
            return f"All layers on GPU, except the experts of {f.n_cpu_moe} MoE layers"
        if f.n_gpu_layers == 0:
            return "No layer fits in VRAM: runs on CPU"
        if f.n_gpu_layers == f.total_layers:
            return f"All {f.total_layers} layers fit in VRAM"
        return f"{f.n_gpu_layers} of {f.total_layers} layers fit in the {f.vram_budget_gib:.1f} GiB VRAM budget"


@dataclass(slots=True)
class _AppSetup:
    settings: list[Setting]
    commands: list[str]
    env: dict[str, str] = field(default_factory=dict)
    files: list[ConfigFile] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _ctx_reason(p: _Plan) -> str:
    if p.fit.ctx_size >= p.needs.min_ctx:
        if p.needs.id != "none":
            return f"Covers what {p.needs.id} needs ({p.needs.min_ctx // 1024}k minimum: {p.needs.source})"
        if p.needs.task in USES:
            return f"Room for {USES[p.needs.task]} on this PC (wtl's choice, not a published figure)"
        return "Largest window that keeps the best placement"
    return "Largest window this machine can hold"


def _sampling_settings(samp: SamplingParams, names: dict[str, str]) -> list[Setting]:
    """Sampling parameters spelled for one application; neutral penalties are left out."""
    same = "Part of the same usual starting point" if samp.basis == "usual" else "Published with the temperature above"
    why = {
        "temperature": samp.note,
        "top_p": "1.0 = off" if samp.top_p >= 1 else same,
        "top_k": "0 disables it" if samp.top_k == 0 else same,
        "min_p": "Explicit, because engine defaults differ (llama.cpp uses 0.05)",
        "repeat_penalty": "1.0 = off; penalties break code indentation and JSON",
        "presence_penalty": "Published by the model author to avoid endless repetition",
    }
    out = []
    for key, label in names.items():
        value = getattr(samp, key)
        if key == "presence_penalty" and value <= 0:
            continue
        out.append(Setting("Sampling", label, str(value), why[key]))
    return out


# ------------------------------------------------------------------------ llama.cpp


def _llama_cpp(p: _Plan) -> _AppSetup:
    f, m = p.fit, p.model
    threads = _recommended_threads(p.hw)
    batch, ubatch = _recommended_batch(p.hw, f)
    exe = p.hw.runtimes.llama_server_path
    flags = llama_server_flags(exe) if exe else frozenset()
    notes: list[str] = []
    s: list[Setting] = []

    source = llama_model_args(m, f.quant.name)
    for flag, value in zip(source[::2], source[1::2]):
        s.append(Setting("Model", flag, value, f"Exact file, {f.memory.weights_gib:.2f} GiB, {f.quant.bpw:.2f} bits per weight"))
    s.append(Setting("Model", "--alias", p.name, "Stable model name for every harness"))
    if m.mmproj_gib > 0 and not p.vision and not m.local_path:
        s.append(Setting("Memory", "--no-mmproj", "", f"Skips the vision encoder ({m.mmproj_gib:.2f} GiB of VRAM); use --vision to keep it"))
    elif p.vision and m.local_path and m.mmproj_file:
        s.append(Setting("Model", "--mmproj", f'"{m.mmproj_file}"', "Vision encoder found next to the model"))

    s.append(Setting("Memory", "-c", str(f.ctx_size * p.slots), _ctx_reason(p) + (f"; shared by {p.slots} slots" if p.slots > 1 else "")))
    s.append(Setting("Memory", "-np", str(p.slots), "One request at a time gets the whole window" if p.slots == 1 else "Parallel requests, each with its own full window"))
    s.append(Setting("Memory", "-ngl", str(p.ngl), p.layers_text))
    if f.n_cpu_moe:
        s.append(Setting("Memory", "--n-cpu-moe", str(f.n_cpu_moe), "Experts of these layers stay in RAM: far faster than moving whole layers to the CPU"))
    if len(p.hw.gpus) > 1:
        split = ",".join(str(max(1, round(g.vram_total_gib))) for g in p.hw.gpus)
        s.append(Setting("Memory", "--tensor-split", split, "Layers shared in proportion to each GPU's VRAM"))
    s.append(Setting("Memory", "-fa", "on" if f.flash_attn else "off", "Flash Attention: less memory, required to quantize the V cache" if f.flash_attn else "Not supported by this GPU"))
    if f.flash_attn and f.kv_cache_type != "f16":
        s.append(Setting("Memory", "-ctk", f.kv_cache_type, f"KV cache: {f.memory.kv_cache_gib:.2f} GiB instead of {f.memory.kv_cache_gib * KV_BYTES_PER_ELEMENT['f16'] / KV_BYTES_PER_ELEMENT[f.kv_cache_type]:.2f} GiB in f16"))
        s.append(Setting("Memory", "-ctv", f.kv_cache_type, "Same type for V"))
    if f.memory.lookup_gib > 0.05:
        s.append(Setting("Memory", "--lazy-mode", "auto", f"{f.memory.lookup_gib:.1f} GiB of lookup tables stay off the GPU and are read on demand", emit=False))

    free_mib = _free_ram_mib(f)
    cache_ram = int(min(8192, free_mib * 0.5) // 256 * 256)
    s.append(Setting("Memory", "--cache-ram", str(cache_ram), "RAM kept for past prompts so switching conversation is instant" if cache_ram >= 8192 else f"Prompt cache cut to half of the free RAM ({free_mib / 1024:.1f} GiB); the default is 8 GiB", emit=cache_ram < 8192))
    partial_state = bool(m.kv_elems_swa or m.recurrent_state_bytes)
    if partial_state:
        size = _checkpoint_mib(m, f.kv_cache_type)
        count = int(max(4, min(32, free_mib * 0.25 / size))) if size > 0 else 32
        s.append(Setting("Speed", "--ctx-checkpoints", str(count), f"This architecture can only rewind to a checkpoint (~{size:.0f} MiB of RAM each)", emit=count < 32))
    elif p.needs.agent and not p.vision:
        s.append(Setting("Speed", "--cache-reuse", "256", "Reuses chunks of the prompt after the agent edits its middle, instead of re-reading everything"))

    s.append(Setting("Speed", "-t", str(threads), "Physical cores: SMT threads slow matrix math down"))
    s.append(Setting("Speed", "-b", str(batch), "Logical batch for prompt processing"))
    s.append(Setting("Speed", "-ub", str(ubatch), "Physical batch, sized for the free VRAM"))
    headroom = f.vram_budget_gib - f.memory.gpu_total_gib
    spec: list[str] = []
    if p.needs.task == "coding" and not m.recurrent_state_bytes:
        spec.append("ngram-mod")
    if m.has_mtp and (headroom >= 0.5 or f.n_gpu_layers == 0):
        spec.append("draft-mtp")
    if spec:
        why = {
            "ngram-mod": "Guesses text already seen in the context (~16 MB, no draft model): helps when code is rewritten",
            "draft-mtp": "Uses the prediction head built into this model",
            "ngram-mod,draft-mtp": "Repeated code is guessed from the context, the rest by the model's own prediction head",
        }[",".join(spec)]
        s.append(Setting("Speed", "--spec-type", ",".join(spec), why + "; output is unchanged"))
    elif m.has_mtp:
        notes.append("The model has a built-in MTP head (`--spec-type draft-mtp`), left off because less than 0.5 GiB of VRAM is free.")

    s += _sampling_settings(p.samp, {
        "temperature": "--temp", "top_p": "--top-p", "top_k": "--top-k", "min_p": "--min-p",
        "repeat_penalty": "--repeat-penalty", "presence_penalty": "--presence-penalty",
    })
    s.append(Setting("Behavior", "--jinja", "", "Uses the model's own chat template, required for tool calls"))
    if p.thinking is False:
        if flags and "--reasoning" not in flags:
            s.append(Setting("Behavior", "--reasoning-budget", "0", f"Thinking off: at {f.speed.decode_tps:.0f} tok/s it would delay every answer"))
        else:
            s.append(Setting("Behavior", "--reasoning", "off", f"Thinking off: at {f.speed.decode_tps:.0f} tok/s it would delay every answer"))
    elif p.thinking and f.speed.decode_tps < 40:
        budget = int(max(1024, f.speed.decode_tps * 120) // 256 * 256)
        s.append(Setting("Behavior", "--reasoning-budget", str(budget), "Caps thinking at about 2 minutes, which also stops endless loops"))
    s.append(Setting("Behavior", "--no-context-shift", "", "Fails clearly when the window is full instead of silently dropping the instructions"))
    s.append(Setting("Server", "--host", "127.0.0.1", "Local access only"))
    s.append(Setting("Server", "--port", "8080", "Fixed: the default port changed between llama.cpp versions"))
    if _full_read_seconds(f) > 300:
        s.append(Setting("Server", "--timeout", "3600", "Reading a full context takes minutes here; older builds stop at 600 s"))

    if flags:
        for setting in s:
            if setting.emit and setting.name not in flags:
                setting.emit = False
                setting.why += " (not supported by the installed build: left out)"
        if p.hw.gpus and f.n_gpu_layers > 0 and llama_server_sees_gpu(exe or "") is False:
            notes.append(f"The installed llama-server ({exe}) sees no GPU: install a CUDA or Vulkan build, otherwise this runs on the CPU.")
    exe_text = (f'& "{exe}"' if p.hw.os_name == "Windows" else shlex.quote(exe)) if exe and " " in exe else (exe or "llama-server")
    command = " ".join([exe_text, *(f"{x.name} {x.value}".strip() for x in s if x.emit)])
    lines = [f"{x.name} {x.value}".strip() for x in s if x.emit]
    files = [
        ConfigFile("start-llama-server.ps1", "run it in PowerShell", exe_text + " `\n  " + " `\n  ".join(lines) + "\n"),
        ConfigFile("start-llama-server.sh", "run it in bash", "#!/usr/bin/env bash\nset -euo pipefail\nllama-server \\\n  " + " \\\n  ".join(lines) + "\n"),
    ]
    return _AppSetup(s, [command], files=files, notes=notes)


# --------------------------------------------------------------------------- Ollama


def _ollama(p: _Plan) -> _AppSetup:
    f = p.fit
    _, ubatch = _recommended_batch(p.hw, f)
    source = ollama_source(p.model, f.quant.name)
    s = [
        Setting("Model", "FROM", source, f"Exact file, {f.memory.weights_gib:.2f} GiB" if p.model.files or p.model.local_path else "Ollama library tag"),
        Setting("Memory", "num_ctx", str(f.ctx_size), _ctx_reason(p) + "; Ollama's own default is only 4k below 24 GiB of VRAM"),
        Setting("Memory", "num_gpu", "auto" if f.n_cpu_moe else str(p.ngl), "Ollama cannot place experts separately: its own split is safer" if f.n_cpu_moe else p.layers_text, emit=not f.n_cpu_moe),
        Setting("Speed", "num_batch", str(ubatch), "Prompt batch, sized for the free VRAM"),
        Setting("Speed", "num_thread", str(_recommended_threads(p.hw)), "Physical cores"),
        *_sampling_settings(p.samp, {k: k for k in ("temperature", "top_p", "top_k", "min_p", "repeat_penalty", "presence_penalty")}),
    ]
    max_output = _max_output(f.ctx_size, p.thinking)
    s.append(Setting("Behavior", "num_predict", str(max_output), "Stops a runaway answer from filling the window"))
    env = {
        "OLLAMA_FLASH_ATTENTION": "1" if f.flash_attn else "0",
        "OLLAMA_KV_CACHE_TYPE": f.kv_cache_type if f.flash_attn else "f16",
        "OLLAMA_NUM_PARALLEL": str(p.slots),
        "OLLAMA_MAX_LOADED_MODELS": "1",
        "OLLAMA_KEEP_ALIVE": "60m" if p.needs.agent else "15m",
        "OLLAMA_CONTEXT_LENGTH": str(f.ctx_size),
    }
    reasons = {
        "OLLAMA_FLASH_ATTENTION": "Needed for a quantized KV cache",
        "OLLAMA_KV_CACHE_TYPE": f"KV cache of {f.memory.kv_cache_gib:.2f} GiB",
        "OLLAMA_NUM_PARALLEL": "Each extra slot multiplies the KV cache",
        "OLLAMA_MAX_LOADED_MODELS": "A second model would push this one out of VRAM",
        "OLLAMA_KEEP_ALIVE": "Agents pause between calls: avoids reloading the model",
        "OLLAMA_CONTEXT_LENGTH": "Default for clients that do not send num_ctx",
    }
    s += [Setting("Server", k, v, reasons[k]) for k, v in env.items()]
    modelfile = "\n".join([f"FROM {source}", *(f"PARAMETER {x.name} {x.value}" for x in s if x.emit and x.group not in ("Model", "Server"))]) + "\n"
    notes = ["Quit Ollama from the system tray before setting its environment variables, then start it again: they are read at startup."]
    entry = find_model_file(p.model, f.quant.name)
    if entry is not None and int(entry.get("parts") or 1) > 1:
        notes.append(f"This file is split in {entry['parts']} parts: if Ollama refuses it, use the llama.cpp profile instead.")
    if p.thinking is False:
        notes.append("Thinking is off: use `ollama run --think=false`, or send \"think\": false in API requests.")
    return _AppSetup(
        s,
        [f"ollama create {p.name} -f Modelfile", f"ollama run {p.name}"],
        env=env,
        files=[ConfigFile("Modelfile", "current folder", modelfile)],
        notes=notes,
    )


# ------------------------------------------------------------------------ LM Studio


def _lmstudio(p: _Plan) -> _AppSetup:
    f, m = p.fit, p.model
    _, ubatch = _recommended_batch(p.hw, f)
    exe = "lms"
    key = lmstudio_key(m)
    gpu = "off" if f.n_gpu_layers == 0 else "max" if f.n_gpu_layers == f.total_layers else f"{f.n_gpu_layers / max(1, f.total_layers):.2f}"
    s = [
        Setting("Model", "model-key", key, f"{f.quant.name}, {f.memory.weights_gib:.2f} GiB"),
        Setting("Model", "--identifier", p.name, "Stable model name for every harness"),
        Setting("Memory", "--context-length", str(f.ctx_size), _ctx_reason(p)),
        Setting("Memory", "--parallel", str(p.slots), "One request at a time gets the whole window" if p.slots == 1 else "Concurrent predictions"),
    ]
    if f.n_cpu_moe:
        # `lms load --gpu max` would try to put the experts in VRAM too: let LM Studio split by itself.
        s.append(Setting("Memory", "Force MoE weights onto CPU", f"{f.n_cpu_moe} layers", "Set it in the load panel, with GPU Offload at maximum: `lms load` has no option for it", emit=False))
        s.append(Setting("Memory", "GPU Offload", f"{f.total_layers}/{f.total_layers}", p.layers_text, emit=False))
    else:
        s.append(Setting("Memory", "--gpu", gpu, p.layers_text))
    s += [
        Setting("Memory", "Flash Attention", "ON" if f.flash_attn else "OFF", "Load panel, needed for a quantized KV cache", emit=False),
        Setting("Memory", "K / V Cache Quantization", f.kv_cache_type if f.flash_attn else "off", f"KV cache of {f.memory.kv_cache_gib:.2f} GiB", emit=False),
        Setting("Speed", "Evaluation Batch Size", str(ubatch), "Load panel, sized for the free VRAM", emit=False),
        Setting("Speed", "CPU Threads", str(_recommended_threads(p.hw)), "Physical cores", emit=False),
        Setting("Server", "--ttl", "3600", "Unloads the model after one idle hour"),
    ]
    if m.has_mtp and f.vram_budget_gib - f.memory.gpu_total_gib >= 0.5:
        s.append(Setting("Speed", "--speculative-draft-mtp", "", "Uses the prediction head built into this model"))
    s += [replace(x, emit=False) for x in _sampling_settings(p.samp, {
        "temperature": "Temperature", "top_p": "Top P Sampling", "top_k": "Top K Sampling", "min_p": "Min P Sampling",
        "repeat_penalty": "Repeat Penalty", "presence_penalty": "Presence Penalty",
    })]
    if p.thinking is not None:
        s.append(Setting("Behavior", "Thinking", "ON" if p.thinking else "OFF", "Toggle under the chat box" if m.thinking_switch else "Always on for this model", emit=False))
    s.append(Setting("Behavior", "Context Overflow", "Stop at Limit", "Fails clearly instead of dropping the instructions", emit=False))
    load = " ".join([exe, "load", key, *(f"{x.name} {x.value}".strip() for x in s if x.emit and x.name.startswith("--")), "-y"])
    commands = [f"{exe} server start --port 1234", load]
    if m.hf_gguf_repo and not m.local_path:
        commands.insert(0, f"{exe} get https://huggingface.co/{m.hf_gguf_repo}@{f.quant.name.split('@', 1)[0].lower()}")
    return _AppSetup(
        s,
        commands,
        notes=[
            "Settings without a command-line option go in My Models -> gear icon -> Load / Inference: they are then kept for every load.",
            f"If `lms load` does not find the model, copy its exact key from `{exe} ls`.",
        ],
    )


# ------------------------------------------------------------------ other GGUF apps


def _model_url(m: ModelSpec, quant: str) -> str:
    entry = find_model_file(m, quant)
    if m.local_path:
        return f'"{m.local_path}"'
    if m.hf_gguf_repo and entry is not None:
        return f"https://huggingface.co/{m.hf_gguf_repo}/resolve/main/{entry['file']}"
    return f"{served_name(m)}-{quant}.gguf"


def _koboldcpp(p: _Plan) -> _AppSetup:
    f, m = p.fit, p.model
    _, ubatch = _recommended_batch(p.hw, f)
    vendor = p.hw.primary_gpu.vendor.lower() if p.hw.primary_gpu else ""
    s = [
        Setting("Model", "--model", _model_url(m, f.quant.name), f"KoboldCpp downloads it by itself ({f.memory.weights_gib:.2f} GiB)"),
        Setting("Memory", "--contextsize", str(f.ctx_size), _ctx_reason(p)),
        Setting("Memory", "--gpulayers", str(p.ngl), p.layers_text),
    ]
    if f.n_gpu_layers > 0:
        s.append(Setting("Memory", "--usecuda" if vendor in ("nvidia", "simulated") else "--usevulkan", "", "GPU backend for this card"))
    if f.n_cpu_moe:
        s.append(Setting("Memory", "--moecpu", str(f.n_cpu_moe), "Experts of these layers stay in RAM"))
    if f.flash_attn and f.kv_cache_type != "f16":
        s.append(Setting("Memory", "--quantkv", f.kv_cache_type, f"KV cache of {f.memory.kv_cache_gib:.2f} GiB"))
    if not f.flash_attn:
        s.append(Setting("Memory", "--noflashattention", "", "Not supported by this GPU"))
    if p.vision and m.mmproj_file:
        projector = f'"{m.mmproj_file}"' if m.local_path else f"https://huggingface.co/{m.hf_gguf_repo}/resolve/main/{m.mmproj_file}"
        s.append(Setting("Model", "--mmproj", projector, "Vision encoder"))
    s += [
        Setting("Speed", "--batchsize", str(ubatch), "Prompt batch, sized for the free VRAM"),
        Setting("Speed", "--threads", str(_recommended_threads(p.hw)), "Physical cores"),
    ]
    slots = int(min(5, _free_ram_mib(f) * 0.5 / max(1.0, f.memory.kv_cache_gib * _GIB_IN_MIB)))
    if slots >= 1:
        s.append(Setting("Speed", "--smartcache", str(slots), "Keeps past conversations in free RAM, so switching is instant"))
    s.append(Setting("Behavior", "--jinja", "", "Uses the model's own chat template, required for tool calls"))
    if p.thinking is not None and m.thinking_switch:
        s.append(Setting("Behavior", "--jinjathink", "true" if p.thinking else "false", "Thinking mode"))
    s.append(Setting("Server", "--port", "5001", "KoboldCpp default"))
    s.append(Setting("Server", "--skiplauncher", "", "Starts without the settings window"))
    s += [replace(x, emit=False) for x in _sampling_settings(p.samp, {
        "temperature": "temperature", "top_p": "top_p", "top_k": "top_k", "min_p": "min_p",
        "repeat_penalty": "rep_pen", "presence_penalty": "presence_penalty",
    })]
    command = " ".join([p.hw.runtimes.koboldcpp_path or "koboldcpp", *(f"{x.name} {x.value}".strip() for x in s if x.emit)])
    return _AppSetup(s, [command], notes=["Sampling values are entered in the Settings of the web page, or sent by the harness."])


def _jan_family(p: _Plan) -> _AppSetup:
    """Atomic Chat and Jan share the same llama.cpp settings panel."""
    f, m = p.fit, p.model
    batch, ubatch = _recommended_batch(p.hw, f)
    s = [
        Setting("Model", "Hugging Face repository", m.hf_gguf_repo or m.id, f"Hub -> search -> {f.quant.name} ({f.memory.weights_gib:.2f} GiB)", emit=False),
        Setting("Memory", "Context Size", str(f.ctx_size), _ctx_reason(p), emit=False),
        Setting("Memory", "GPU Layers", str(p.ngl), p.layers_text, emit=False),
        Setting("Memory", "Flash Attention", "on" if f.flash_attn else "off", "Needed for a quantized KV cache", emit=False),
        Setting("Memory", "KV Cache K / V Type", f.kv_cache_type if f.flash_attn else "f16", f"KV cache of {f.memory.kv_cache_gib:.2f} GiB", emit=False),
        Setting("Speed", "Threads", str(_recommended_threads(p.hw)), "Physical cores", emit=False),
        Setting("Speed", "Batch / uBatch Size", f"{batch} / {ubatch}", "Sized for the free VRAM", emit=False),
        Setting("Memory", "Parallel Operations", str(p.slots), "One request at a time gets the whole window", emit=False),
    ]
    if f.n_cpu_moe:
        s.append(Setting("Memory", "MoE layers on CPU", str(f.n_cpu_moe), "Experts of these layers stay in RAM", emit=False))
    s += [replace(x, emit=False) for x in _sampling_settings(p.samp, {
        "temperature": "Temperature", "top_p": "Top P", "top_k": "Top K", "min_p": "Min P",
        "repeat_penalty": "Repeat Penalty", "presence_penalty": "Presence Penalty",
    })]
    return _AppSetup(
        s,
        [],
        notes=[
            "These settings are in the model settings panel (gear icon) and in Settings -> Model Providers -> llama.cpp.",
            "Harnesses must send the model ID shown by `curl http://127.0.0.1:1337/v1/models`.",
        ],
    )


def _unsloth(p: _Plan) -> _AppSetup:
    f, m = p.fit, p.model
    target = m.local_path or m.hf_gguf_repo or m.id
    s = [
        Setting("Model", "--model", f'"{target}"' if m.local_path else target, f"{f.memory.weights_gib:.2f} GiB"),
        Setting("Memory", "--max-seq-length", str(f.ctx_size), _ctx_reason(p)),
        Setting("Memory", "--gpu-memory-mode", "auto", "Unsloth places the layers itself and caps the context to the VRAM", emit=False),
        Setting("Memory", "--parallel", str(p.slots), "The default is 4 slots sharing one KV cache"),
    ]
    if not m.local_path:
        s.insert(1, Setting("Model", "--gguf-variant", f.quant.name.split("@", 1)[0], "Best file for this machine"))
    if m.has_mtp:
        s.append(Setting("Speed", "--speculative-type", "mtp", "Uses the prediction head built into this model"))
    elif p.needs.task == "coding":
        s.append(Setting("Speed", "--speculative-type", "ngram", "Guesses repeated code from the context"))
    s += _sampling_settings(p.samp, {
        "temperature": "--temperature", "top_p": "--top-p", "top_k": "--top-k", "min_p": "--min-p",
        "repeat_penalty": "--repetition-penalty", "presence_penalty": "--presence-penalty",
    })
    s.append(Setting("Server", "--port", "8888", "Unsloth default"))
    if p.needs.agent:
        s.append(Setting("Behavior", "--disable-tools", "", "The harness runs its own tools; server-side ones would interfere"))
    return _AppSetup(
        s,
        [" ".join(["unsloth", "run", *(f"{x.name} {x.value}".strip() for x in s if x.emit)])],
        notes=["Harnesses must use the API key printed at startup."],
    )


_APP_BUILDERS: dict[str, Callable[[_Plan], _AppSetup]] = {
    "llama.cpp": _llama_cpp,
    "ollama": _ollama,
    "lmstudio": _lmstudio,
    "koboldcpp": _koboldcpp,
    "atomic-chat": _jan_family,
    "jan": _jan_family,
    "unsloth-studio": _unsloth,
}


# --------------------------------------------------------------------- entry points


def installed_app(hw: HardwareInfo) -> str:
    """Best tuning target among the applications installed on this machine."""
    rt = hw.runtimes
    for app, path in (
        ("llama.cpp", rt.llama_server_path),
        ("ollama", rt.ollama_path),
        ("lmstudio", rt.lmstudio_path),
        ("koboldcpp", rt.koboldcpp_path),
        ("atomic-chat", rt.atomic_chat_path),
        ("jan", rt.jan_path),
        ("unsloth-studio", rt.unsloth_path),
    ):
        # A llama-server that cannot reach the GPU is worse than any app that can.
        if path and not (app == "llama.cpp" and hw.gpus and llama_server_sees_gpu(path) is False):
            return app
    return "llama.cpp"


def _max_output(ctx: int, thinking: bool | None) -> int:
    return min(ctx // 4, 16384 if thinking else 8192)


def _full_read_seconds(fit: FitResult) -> float:
    return fit.ctx_size / max(1.0, fit.speed.prefill_tps)


def _warnings(p: _Plan, app: AppTarget, wanted_thinking: bool | None) -> list[str]:
    f, m, needs = p.fit, p.model, p.needs
    out = list(f.warnings)
    if f.fit_tier == "too_large":
        out.insert(0, "This model does not fit in memory, even with a small context: pick a smaller model or quant.")
    if f.ctx_size < needs.min_ctx:
        limit = "the model's own limit" if f.ctx_size >= m.max_ctx else "the memory limit"
        out.insert(0, f"{needs.id} needs {needs.min_ctx // 1024}k tokens ({needs.source}) but {limit} is {f.ctx_size // 1024}k: expect truncated instructions. Aider or Continue work with less.")
    if needs.agent and m.supports_tools is False:
        out.append(f"The chat template of {m.name} has no tool support: {needs.id} will not be able to edit files or run commands.")
    if needs.api not in app.apis:
        out.append(f"{needs.id} speaks the {needs.api} API, which {app.name} is not known to provide: use llama.cpp, Ollama or LM Studio.")
    if f.speed.decode_tps < 5 and f.fit_tier != "too_large":
        out.append(f"About {f.speed.decode_tps:.1f} tok/s: too slow for interactive work.")
    if f.fit_tier in ("hybrid", "cpu_only") and f.max_gpu_ctx and f.max_gpu_ctx >= 4096 and f.max_gpu_ctx < f.ctx_size:
        out.append(f"With {f.max_gpu_ctx // 1024}k tokens of context, this same file would run entirely on the GPU (--ctx {f.max_gpu_ctx}).")
    if wanted_thinking is False and p.thinking:
        out.append(f"{m.name} always thinks: its chat template has no switch to disable it.")
    return out


def build_tuning(
    hw: HardwareInfo,
    model: ModelSpec,
    app: str = "auto",
    harness: str | None = None,
    use_case: str | None = None,
    ctx_size: int | None = None,
    quant_name: str | None = None,
    kv_cache_type: KvCacheType | None = None,
    priority: PriorityMode = "balanced",
    thinking: bool | None = None,
    vision: bool | None = None,
    n_parallel: int = 1,
    use_total_vram: bool = False,
    use_total_ram: bool = False,
    vram_reserve_gib: float = 0.25,
    ram_reserve_gib: float = 2.0,
    calibration_factor: float = 1.0,
    ollama_host: str | None = None,
) -> TuningProfile:
    """Compute the complete settings of ``app`` for ``model``, tuned for ``harness``."""
    app_id = installed_app(hw) if app == "auto" else app
    if app_id not in APPS:
        raise KeyError(f"No tuning profile for app {app!r}. Available: {', '.join(APPS)}")
    target = APPS[app_id]
    if app_id == "ollama" and ollama_host:
        target = replace(target, base_url=ollama_host.rstrip("/"))
    if harness is not None and harness not in HARNESS_NEEDS:
        raise KeyError(f"Unknown harness {harness!r}. Available: {', '.join(HARNESS_NEEDS)}")
    if harness is not None:
        needs = HARNESS_NEEDS[harness]
    else:
        task = use_case if use_case and use_case != "all" else (model.use_cases[0] if model.use_cases else "general")
        least, most = USE_CONTEXT.get(use_case or "", (min(8192, model.recommended_ctx), 32768))
        needs = HarnessNeeds("none", task, least, most, False, "openai", "")
    task = use_case if use_case and use_case != "all" else needs.task
    # Vision costs VRAM: only keep the encoder when it was asked for or is the point of the task.
    with_vision = model.mmproj_gib > 0 and (vision if vision is not None else task == "vision")

    def fit_at(ctx: int) -> FitResult:
        return optimize_for_model(
            hw=hw, model=model, ctx_size=ctx, quant_name=quant_name, kv_cache_type=kv_cache_type, priority=priority,
            use_total_vram=use_total_vram, use_total_ram=use_total_ram, vram_reserve_gib=vram_reserve_gib,
            ram_reserve_gib=ram_reserve_gib, n_parallel=n_parallel, calibration_factor=calibration_factor,
            include_vision=with_vision,
        )

    fit = fit_at(ctx_size) if ctx_size is not None else pick_context(fit_at, needs.min_ctx, needs.good_ctx, model.max_ctx)
    think = decide_thinking(model, fit.speed.decode_tps, thinking)
    samp = recommend_sampling(model, use_case=task, thinking=think)
    fit.sampling = samp.to_dict()
    plan = _Plan(hw=hw, fit=fit, name=served_name(model), needs=needs, slots=max(1, n_parallel), thinking=think, vision=with_vision, samp=samp)
    setup = _APP_BUILDERS[app_id](plan)

    slow = _full_read_seconds(fit) > 240
    wiring = None
    if harness is not None:
        wiring = wire_harness(harness, Endpoint(
            app=app_id,
            base_url=target.base_url,
            model=plan.name,
            ctx=fit.ctx_size,
            max_output=_max_output(fit.ctx_size, think),
            sampling={k: v for k, v in samp.to_dict().items() if k in ("temperature", "top_p", "top_k", "min_p", "repeat_penalty", "presence_penalty")},
            thinking=think,
            tools=model.supports_tools,
            vision=with_vision,
            slow=slow,
            api_key=target.api_key,
        ))
    notes = list(setup.notes)
    if line := reasoning_level(model, task):
        notes.append(f'Add "{line}" to the system prompt: gpt-oss reads it to decide how long to think (model card).')
    if slow:
        notes.append(f"Reading a completely full context takes about {_full_read_seconds(fit) / 60:.0f} min at ~{fit.speed.prefill_tps:.0f} tok/s; the prompt cache then makes the next requests fast.")
    return TuningProfile(
        app=target,
        harness=harness,
        task=task,
        fit=fit,
        served_name=plan.name,
        thinking=think,
        vision=with_vision,
        sampling=samp,
        settings=setup.settings,
        env=setup.env,
        commands=setup.commands,
        files=[*setup.files, *(wiring.files if wiring else [])],
        wiring=wiring,
        notes=notes,
        warnings=_warnings(plan, target, thinking),
    )


def env_script(env: dict[str, str], shell: str = "powershell") -> str:
    """Render environment variables for one shell."""
    if shell == "powershell":
        return "\n".join("$env:{} = '{}'".format(k, v.replace("'", "''")) for k, v in env.items())
    return "\n".join(f"export {k}={shlex.quote(v)}" for k, v in env.items())
