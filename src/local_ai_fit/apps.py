"""Hardware-aware recommender for local AI launcher apps and orchestrators.

Covers desktop GUIs, lightweight engines, fine-tuning studios, and agent
orchestrators:
- LM Studio, Atomic Chat, Jan, Msty
- Ollama, llama.cpp, KoboldCpp
- Unsloth Studio (inference + QLoRA fine-tuning)
- vLLM / Docker Model Runner (server / multi-user)
- Herdr (agent terminal orchestrator — pairs with an LLM runner)
"""

from __future__ import annotations

import os
import shutil
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .models import HardwareInfo


@dataclass(slots=True)
class AppSpec:
    id: str
    name: str
    category: str  # gui | engine | studio | server | orchestrator
    use_cases: list[str]
    min_ram_gib: float
    min_vram_gib: float
    local_api: str | None
    install_cmd: str
    homepage: str
    summary: str
    best_for: str
    strengths: list[str] = field(default_factory=list)
    binaries: list[str] = field(default_factory=list)
    windows_paths: list[str] = field(default_factory=list)
    is_runner: bool = True  # False for orchestrators like Herdr
    base_rank: float = 80.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class AppRecommendation:
    app: AppSpec
    installed: bool
    installed_path: str | None
    score: float
    fit_note: str
    launch_hint: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "app": self.app.to_dict(),
            "installed": self.installed,
            "installed_path": self.installed_path,
            "score": round(self.score, 1),
            "fit_note": self.fit_note,
            "launch_hint": self.launch_hint,
        }


APPS: list[AppSpec] = [
    AppSpec(
        id="lmstudio",
        name="LM Studio",
        category="gui",
        use_cases=["general", "coding", "vision", "reasoning", "fast"],
        min_ram_gib=8.0,
        min_vram_gib=0.0,
        local_api="http://127.0.0.1:1234/v1",
        install_cmd="winget install ElementLabs.LMStudio",
        homepage="https://lmstudio.ai",
        summary="Polished all-in-one GUI with Hugging Face browser, visual GPU layer sliders, MLX/llama.cpp, and `lms` CLI.",
        best_for="Easiest visual setup & fine manual VRAM/context control",
        strengths=["In-app HF GGUF browser", "Visual GPU offload & KV quant sliders", "OpenAI-compatible API (:1234)"],
        binaries=["lms"],
        windows_paths=[r"%USERPROFILE%\.lmstudio\bin\lms.exe"],
        base_rank=94.0,
    ),
    AppSpec(
        id="atomic-chat",
        name="Atomic Chat",
        category="gui",
        use_cases=["general", "coding", "vision", "reasoning", "fast"],
        min_ram_gib=6.0,
        min_vram_gib=0.0,
        local_api="http://127.0.0.1:1337/v1",
        install_cmd="Download installer from https://atomic.chat",
        homepage="https://github.com/AtomicBot-ai/Atomic-Chat",
        summary="Open-source offline-first desktop AI app & llama.cpp engine (CUDA/Vulkan/CPU), MCP, diffusion, and built-in agent launcher.",
        best_for="Open-source GUI + launching Cline/OpenCode/Goose & local API (:1337)",
        strengths=["100% open-source & offline", "Built-in coding agent launcher + MCP", "Speculative decoding & KV quant"],
        binaries=["atomic-chat", "atomic"],
        windows_paths=[r"%LOCALAPPDATA%\Atomic Chat\resources\bin", r"%LOCALAPPDATA%\Atomic Chat\Atomic Chat.exe"],
        base_rank=93.0,
    ),
    AppSpec(
        id="ollama",
        name="Ollama",
        category="engine",
        use_cases=["coding", "general", "reasoning", "vision", "fast"],
        min_ram_gib=6.0,
        min_vram_gib=0.0,
        local_api="http://127.0.0.1:11434",
        install_cmd="winget install Ollama.Ollama",
        homepage="https://ollama.com",
        summary="Lightweight background daemon & CLI — universal backend plugged into almost every IDE extension and web UI.",
        best_for="Minimal RAM overhead & instant compatibility with dev tools",
        strengths=["Tiny memory footprint", "One-line `ollama run`", "Native support in Aider/Cline/Open WebUI"],
        binaries=["ollama"],
        base_rank=95.0,
    ),
    AppSpec(
        id="llama.cpp",
        name="llama.cpp",
        category="engine",
        use_cases=["coding", "general", "reasoning", "fast"],
        min_ram_gib=4.0,
        min_vram_gib=0.0,
        local_api="http://127.0.0.1:8080/v1",
        install_cmd="winget install ggml.llamacpp",
        homepage="https://github.com/ggml-org/llama.cpp",
        summary="The fastest, lowest-overhead inference engine with full flag-level control (K-quants, IQ-quants, Flash Attn, KV quant).",
        best_for="Maximum tokens/sec on tight VRAM & full control over every flag",
        strengths=["Lowest possible RAM/VRAM overhead", "Day-0 support for new GGUF architectures", "Exact `-ngl`, `-fa`, `--cache-type-k/v`"],
        binaries=["llama-server", "llama-cli"],
        base_rank=93.0,
    ),
    AppSpec(
        id="unsloth-studio",
        name="Unsloth Studio",
        category="studio",
        use_cases=["coding", "reasoning", "general", "vision", "finetune"],
        min_ram_gib=8.0,
        min_vram_gib=0.0,
        local_api="http://127.0.0.1:8888/v1",
        install_cmd="Download from https://unsloth.ai",
        homepage="https://unsloth.ai",
        summary="All-in-one local inference, Data Recipes, and fast zero-code LoRA/QLoRA fine-tuning studio with `unsloth start` agent bridges.",
        best_for="Running local models + fine-tuning / training custom LoRAs (8 GB+ VRAM ideal)",
        strengths=["2x faster / ~70% less VRAM training", "Built-in PDF/CSV Data Recipes", "GGUF/FP8 export & agent bridges"],
        binaries=["unsloth"],
        windows_paths=[r"%USERPROFILE%\.unsloth\studio\bin"],
        base_rank=89.0,
    ),
    AppSpec(
        id="jan",
        name="Jan",
        category="gui",
        use_cases=["general", "fast", "coding"],
        min_ram_gib=4.0,
        min_vram_gib=0.0,
        local_api="http://127.0.0.1:1337/v1",
        install_cmd="winget install Jan.Jan",
        homepage="https://jan.ai",
        summary="Lightweight open-source (Apache 2.0) Tauri/Rust desktop ChatGPT alternative built for strict privacy.",
        best_for="Low-RAM PCs & users who want a clean FOSS offline desktop app",
        strengths=["Very light Tauri/Rust shell", "100% open-source & offline-first", "Clean local OpenAI API"],
        binaries=["jan"],
        base_rank=86.0,
    ),
    AppSpec(
        id="koboldcpp",
        name="KoboldCpp",
        category="engine",
        use_cases=["general", "roleplay", "fast"],
        min_ram_gib=4.0,
        min_vram_gib=0.0,
        local_api="http://127.0.0.1:5001/v1",
        install_cmd="Download single executable from https://github.com/LostRuins/koboldcpp/releases",
        homepage="https://github.com/LostRuins/koboldcpp",
        summary="Zero-install single-file llama.cpp bundle with built-in web UI for creative writing, roleplay, and deep sampler tweaking.",
        best_for="Portable zero-install exe, roleplay, and older/low-VRAM PCs",
        strengths=["Single portable binary", "Rich sampler & story tools", "Great CUDA/Vulkan fallback"],
        binaries=["koboldcpp"],
        base_rank=83.0,
    ),
    AppSpec(
        id="msty",
        name="Msty",
        category="gui",
        use_cases=["general", "reasoning", "coding", "vision"],
        min_ram_gib=8.0,
        min_vram_gib=0.0,
        local_api=None,
        install_cmd="winget install CloudStack.Msty",
        homepage="https://msty.app",
        summary="Feature-rich desktop client built for side-by-side split chats, local RAG knowledge stacks, and hybrid local+cloud workflows.",
        best_for="Comparing multiple models side-by-side & local document RAG",
        strengths=["Split-screen model comparisons", "Polished Knowledge Stacks (RAG)", "Mix local + cloud providers"],
        binaries=["msty"],
        base_rank=85.0,
    ),
    AppSpec(
        id="vllm",
        name="vLLM / Docker Model Runner",
        category="server",
        use_cases=["coding", "reasoning", "general"],
        min_ram_gib=16.0,
        min_vram_gib=16.0,
        local_api="http://127.0.0.1:8000/v1",
        install_cmd="pip install vllm  # or enable Docker Desktop Model Runner",
        homepage="https://docs.vllm.ai",
        summary="Production serving engine with PagedAttention and continuous batching for high-concurrency multi-user setups.",
        best_for="16 GB+ GPUs, home labs, Linux servers, and concurrent users",
        strengths=["Highest multi-user throughput", "PagedAttention KV memory efficiency", "Standard OpenAI API server"],
        binaries=["vllm", "docker"],
        base_rank=80.0,
    ),
    AppSpec(
        id="herdr",
        name="Herdr",
        category="orchestrator",
        use_cases=["coding", "reasoning"],
        min_ram_gib=4.0,
        min_vram_gib=0.0,
        local_api=None,
        install_cmd="irm https://herdr.dev/install.ps1 | iex",
        homepage="https://github.com/herdrdev/herdr",
        summary="Lightweight Rust terminal multiplexer & desktop orchestrator for running multiple AI coding agents in parallel (Working/Idle/Blocked tracking).",
        best_for="Orchestrating coding agents alongside LM Studio / Atomic Chat / Ollama (NOT a weight runner itself)",
        strengths=["Tracks agent state (Working/Idle/Blocked)", "Persistent background daemon panes", "Multi-machine SSH + desktop app (~10 MB)"],
        binaries=["herdr", "herdr-app"],
        windows_paths=[r"%LOCALAPPDATA%\Programs\herdr-app", r"%LOCALAPPDATA%\Programs\herdr-core"],
        is_runner=False,
        base_rank=88.0,
    ),
]


def get_app(app_id: str) -> AppSpec:
    needle = app_id.strip().lower()
    for a in APPS:
        if a.id.lower() == needle or needle in a.name.lower():
            return a
    raise KeyError(f"Unknown app {app_id!r}. Available: {', '.join(a.id for a in APPS)}")


def _detect_app_install(app: AppSpec) -> str | None:
    for b in app.binaries:
        found = shutil.which(b)
        if found:
            return found
    if sys.platform == "win32":
        for raw in app.windows_paths:
            expanded = os.path.expandvars(raw)
            if Path(expanded).exists():
                return expanded
    return None


def recommend_apps(
    hw: HardwareInfo,
    use_case: str = "all",
    selected_app: str | None = None,
    limit: int | None = None,
) -> list[AppRecommendation]:
    """Rank launcher apps & orchestrators matched to the user's exact hardware."""
    uc = use_case.lower()
    gpu = hw.primary_gpu
    vram_total = gpu.vram_total_gib if gpu else 0.0
    ram_total = hw.ram.total_gib

    recs: list[AppRecommendation] = []
    for app in APPS:
        if selected_app and selected_app not in ("auto", "all"):
            if app.id.lower() != selected_app.strip().lower():
                continue

        inst_path = _detect_app_install(app)
        score = app.base_rank
        reasons: list[str] = []

        if inst_path:
            score += 9.0
            reasons.append("Already installed")

        if uc != "all" and uc in app.use_cases:
            score += 8.0
        elif uc != "all" and uc != "all":
            score -= 6.0

        # Hardware-aware scoring
        if ram_total < app.min_ram_gib:
            score -= 18.0
            reasons.append(f"Needs {app.min_ram_gib:.0f}+ GiB RAM")
        if vram_total < app.min_vram_gib:
            score -= 26.0
            reasons.append(f"Best on {app.min_vram_gib:.0f}+ GiB VRAM")

        if app.id == "unsloth-studio":
            if vram_total >= 8.0 and gpu and gpu.vendor == "nvidia":
                score += 6.0
                reasons.append("Great for QLoRA fine-tuning on NVIDIA")
            elif vram_total < 8.0:
                reasons.append("Inference works great; fine-tuning needs 8+ GiB VRAM")
        elif app.id == "vllm":
            if vram_total >= 16.0 and hw.os_name == "Linux":
                score += 12.0
                reasons.append("Ideal server GPU")
            elif hw.os_name == "Windows":
                score -= 10.0
                reasons.append("Needs WSL2/Docker on Windows")
        elif app.id in ("llama.cpp", "koboldcpp", "jan") and vram_total <= 8.0:
            score += 4.0
            reasons.append("Low overhead on <=8 GB VRAM")
        elif app.id in ("lmstudio", "atomic-chat") and vram_total >= 4.0:
            score += 3.0
            reasons.append("Smooth GPU offloading GUI")
        elif app.id == "herdr":
            reasons.append("Orchestrates agents — pair with Atomic Chat / LM Studio / Ollama")
            if uc in ("coding", "reasoning"):
                score += 5.0

        if not reasons:
            reasons.append(app.best_for)

        if app.is_runner:
            launch_hint = (
                f"API: {app.local_api}" if app.local_api else app.install_cmd
            )
        else:
            launch_hint = "Run `herdr` and launch OpenCode/Aider inside panes connected to your runner"

        recs.append(
            AppRecommendation(
                app=app,
                installed=bool(inst_path),
                installed_path=inst_path,
                score=score,
                fit_note=" • ".join(reasons),
                launch_hint=launch_hint,
            )
        )

    recs.sort(key=lambda r: -r.score)
    if limit is not None:
        recs = recs[:limit]
    return recs
