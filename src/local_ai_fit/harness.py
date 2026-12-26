"""AI Harness catalog, recommender, and setup command generator.

A "harness" is the UI / coding-agent layer sitting on top of your local LLM
runtime (llama.cpp, Ollama, or LM Studio) — e.g. OpenCode, Aider, Cline,
Continue.dev, Open WebUI, AnythingLLM, Goose, SillyTavern, Cherry Studio.
"""

from __future__ import annotations

import shutil
from dataclasses import asdict, dataclass, field
from typing import Any

from .models import FitResult, HardwareInfo


@dataclass(slots=True)
class HarnessSpec:
    id: str
    name: str
    category: str  # coding_agent | chat_ui | rag_ui | ide_extension | roleplay | desktop
    use_cases: list[str]
    engines: list[str]  # llama.cpp | ollama | lmstudio
    min_ram_gib: float
    install_cmd: str
    homepage: str
    summary: str
    binaries: list[str] = field(default_factory=list)
    quality_rank: float = 80.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class HarnessRecommendation:
    harness: HarnessSpec
    installed: bool
    installed_path: str | None
    score: float
    setup_cmd: str
    env_hint: str | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "harness": self.harness.to_dict(),
            "installed": self.installed,
            "installed_path": self.installed_path,
            "score": round(self.score, 1),
            "setup_cmd": self.setup_cmd,
            "env_hint": self.env_hint,
            "notes": self.notes,
        }


HARNESSES: list[HarnessSpec] = [
    HarnessSpec(
        id="opencode",
        name="OpenCode",
        category="coding_agent",
        use_cases=["coding", "reasoning"],
        engines=["ollama", "llama.cpp", "lmstudio"],
        min_ram_gib=4.0,
        install_cmd="npm install -g opencode-ai",
        homepage="https://opencode.ai",
        summary="Fast terminal coding agent with tool use, diffs, and local OpenAI/Ollama support.",
        binaries=["opencode"],
        quality_rank=94.0,
    ),
    HarnessSpec(
        id="claude-code",
        name="Claude Code",
        category="coding_agent",
        use_cases=["coding", "reasoning"],
        engines=["llama.cpp", "ollama", "lmstudio"],
        min_ram_gib=8.0,
        install_cmd="npm install -g @anthropic-ai/claude-code",
        homepage="https://code.claude.com/docs",
        summary="Terminal coding agent; runs on local servers that expose the Anthropic Messages API (64k+ context).",
        binaries=["claude"],
        quality_rank=88.0,
    ),
    HarnessSpec(
        id="codex",
        name="Codex CLI",
        category="coding_agent",
        use_cases=["coding", "reasoning"],
        engines=["ollama", "llama.cpp", "lmstudio"],
        min_ram_gib=8.0,
        install_cmd="npm install -g @openai/codex",
        homepage="https://github.com/openai/codex",
        summary="Terminal coding agent; runs on local servers that expose the Responses API (64k+ context).",
        binaries=["codex"],
        quality_rank=86.0,
    ),
    HarnessSpec(
        id="aider",
        name="Aider",
        category="coding_agent",
        use_cases=["coding", "reasoning"],
        engines=["ollama", "llama.cpp", "lmstudio"],
        min_ram_gib=4.0,
        install_cmd="uv tool install aider-chat",
        homepage="https://aider.chat",
        summary="Git-aware CLI pair-programmer; lightweight and great with 4B-32B local models.",
        binaries=["aider"],
        quality_rank=92.0,
    ),
    HarnessSpec(
        id="cline",
        name="Cline / Roo Code",
        category="ide_extension",
        use_cases=["coding", "reasoning"],
        engines=["ollama", "llama.cpp", "lmstudio"],
        min_ram_gib=6.0,
        install_cmd="code --install-extension saoudrizwan.claude-dev",
        homepage="https://cline.bot",
        summary="Autonomous VS Code agent supporting Ollama, LM Studio, and OpenAI-compatible servers.",
        binaries=["code"],
        quality_rank=90.0,
    ),
    HarnessSpec(
        id="continue",
        name="Continue.dev",
        category="ide_extension",
        use_cases=["coding", "fast"],
        engines=["ollama", "llama.cpp", "lmstudio"],
        min_ram_gib=4.0,
        install_cmd="code --install-extension Continue.continue",
        homepage="https://continue.dev",
        summary="Best lightweight IDE autocomplete + chat extension for local LLMs.",
        binaries=["code"],
        quality_rank=89.0,
    ),
    HarnessSpec(
        id="open-webui",
        name="Open WebUI",
        category="chat_ui",
        use_cases=["general", "reasoning", "vision", "coding"],
        engines=["ollama", "llama.cpp", "lmstudio"],
        min_ram_gib=8.0,
        install_cmd="uv tool install open-webui",
        homepage="https://openwebui.com",
        summary="Full-featured ChatGPT-like local web UI with RAG, tools, web search, and vision.",
        binaries=["open-webui"],
        quality_rank=95.0,
    ),
    HarnessSpec(
        id="anythingllm",
        name="AnythingLLM",
        category="rag_ui",
        use_cases=["general", "reasoning", "vision"],
        engines=["ollama", "llama.cpp", "lmstudio"],
        min_ram_gib=6.0,
        install_cmd="winget install MintplexLabs.AnythingLLM",
        homepage="https://anythingllm.com",
        summary="Polished desktop RAG workspace for chatting with local PDFs, notes, and docs.",
        binaries=["anythingllm"],
        quality_rank=87.0,
    ),
    HarnessSpec(
        id="lmstudio-chat",
        name="LM Studio Built-in UI",
        category="desktop",
        use_cases=["general", "coding", "vision", "fast", "reasoning"],
        engines=["lmstudio"],
        min_ram_gib=4.0,
        install_cmd="winget install ElementLabs.LMStudio",
        homepage="https://lmstudio.ai",
        summary="Zero-config desktop chat + local OpenAI API server with visual GPU layer sliders.",
        binaries=["lms"],
        quality_rank=88.0,
    ),
    HarnessSpec(
        id="goose",
        name="Goose",
        category="coding_agent",
        use_cases=["coding", "reasoning", "general"],
        engines=["ollama", "llama.cpp", "lmstudio"],
        min_ram_gib=6.0,
        install_cmd="winget install Block.Goose",
        homepage="https://block.github.io/goose",
        summary="Extensible open-source MCP agent harness for shell, files, and developer workflows.",
        binaries=["goose"],
        quality_rank=86.0,
    ),
    HarnessSpec(
        id="cherry-studio",
        name="Cherry Studio",
        category="desktop",
        use_cases=["general", "vision", "coding", "fast"],
        engines=["ollama", "llama.cpp", "lmstudio"],
        min_ram_gib=4.0,
        install_cmd="winget install Kangfenmao.CherryStudio",
        homepage="https://cherry-ai.com",
        summary="Sleek multi-provider desktop client with assistants, knowledge bases, and MCP.",
        binaries=[],
        quality_rank=85.0,
    ),
    HarnessSpec(
        id="sillytavern",
        name="SillyTavern",
        category="roleplay",
        use_cases=["general", "vision"],
        engines=["llama.cpp", "ollama", "lmstudio"],
        min_ram_gib=4.0,
        install_cmd="git clone https://github.com/SillyTavern/SillyTavern.git",
        homepage="https://sillytavern.app",
        summary="Power-user web frontend for character cards, samplers, and deep prompt control.",
        binaries=[],
        quality_rank=82.0,
    ),
    HarnessSpec(
        id="herdr",
        name="Herdr",
        category="orchestrator",
        use_cases=["coding", "reasoning"],
        engines=["ollama", "llama.cpp", "lmstudio"],
        min_ram_gib=4.0,
        install_cmd="irm https://herdr.dev/install.ps1 | iex",
        homepage="https://github.com/herdrdev/herdr",
        summary="Terminal multiplexer & agent orchestrator (tracks Working/Idle/Blocked panes for coding agents).",
        binaries=["herdr", "herdr-app"],
        quality_rank=88.0,
    ),
]


def get_harness(harness_id: str) -> HarnessSpec:
    needle = harness_id.strip().lower()
    for h in HARNESSES:
        if h.id.lower() == needle or needle in h.name.lower():
            return h
    raise KeyError(
        f"Unknown harness {harness_id!r}. Available: {', '.join(h.id for h in HARNESSES)}"
    )


def _detect_harness_binary(h: HarnessSpec) -> str | None:
    for b in h.binaries:
        found = shutil.which(b)
        if found:
            return found
    return None


def _build_setup(
    h: HarnessSpec,
    engine: str,
    model_tag: str,
    ctx_size: int,
    ollama_host: str = "http://127.0.0.1:11434",
) -> tuple[str, str | None, list[str]]:
    """Build concrete wiring commands connecting a harness to the local engine."""
    eff_engine = engine if engine in h.engines else h.engines[0]
    if eff_engine == "ollama":
        endpoint = ollama_host.rstrip("/")
        oai_endpoint = f"{endpoint}/v1"
        env_hint = f"$env:OLLAMA_API_BASE=\"{endpoint}\""
    elif eff_engine == "lmstudio":
        endpoint = "http://127.0.0.1:1234"
        oai_endpoint = f"{endpoint}/v1"
        env_hint = f"$env:OPENAI_API_BASE=\"{oai_endpoint}\"; $env:OPENAI_API_KEY=\"lm-studio\""
    else:  # llama.cpp
        endpoint = "http://127.0.0.1:8080"
        oai_endpoint = f"{endpoint}/v1"
        env_hint = f"$env:OPENAI_API_BASE=\"{oai_endpoint}\"; $env:OPENAI_API_KEY=\"local\""

    notes: list[str] = [f"Endpoint: {oai_endpoint} (ctx={ctx_size})"]

    if h.id == "aider":
        if eff_engine == "ollama":
            cmd = f"aider --model ollama_chat/{model_tag}"
        else:
            cmd = f"aider --openai-api-base {oai_endpoint} --openai-api-key local --model openai/{model_tag}"
        notes.append("Tip: add `--no-show-model-warnings` for custom local tags.")
    elif h.id == "opencode":
        cmd = "opencode"
        notes.append(f"Configure provider baseURL -> {oai_endpoint}, model -> {model_tag} in opencode.json.")
    elif h.id == "claude-code":
        cmd = f"claude --model {model_tag}"
        env_hint = f"$env:ANTHROPIC_BASE_URL=\"{endpoint}\"; $env:ANTHROPIC_AUTH_TOKEN=\"local\"; $env:ANTHROPIC_API_KEY=\"\""
    elif h.id == "codex":
        cmd = f"codex --oss -m {model_tag}" if eff_engine == "ollama" else "codex --profile wtl-local"
        notes.append(f"Needs the Responses API at {oai_endpoint}.")
    elif h.id == "open-webui":
        if eff_engine == "ollama":
            cmd = "open-webui serve"
            env_hint = f"$env:OLLAMA_BASE_URL=\"{endpoint}\""
        else:
            cmd = "open-webui serve"
            env_hint = f"$env:OPENAI_API_BASE_URL=\"{oai_endpoint}\"; $env:OPENAI_API_KEY=\"local\""
        notes.append("Opens local UI at http://127.0.0.1:8080 (use --port 3000 if llama-server uses 8080).")
    elif h.id == "cline":
        cmd = f"# VS Code -> Cline Settings -> API Provider: {'Ollama' if eff_engine == 'ollama' else 'OpenAI Compatible'}"
        notes.append(f"Base URL: {endpoint if eff_engine == 'ollama' else oai_endpoint} | Model ID: {model_tag}")
    elif h.id == "continue":
        cmd = f"# ~/.continue/config.yaml -> provider: {eff_engine if eff_engine != 'llama.cpp' else 'openai'}, model: {model_tag}"
        notes.append(f"apiBase: {endpoint if eff_engine == 'ollama' else oai_endpoint} | contextLength: {ctx_size}")
    elif h.id == "lmstudio-chat":
        cmd = f"lms server start; lms load {model_tag} --context-length {ctx_size} --gpu max"
        notes.append("Use the Chat tab directly inside LM Studio — zero extra config needed.")
    elif h.id == "goose":
        cmd = "goose configure"
        notes.append(f"Pick OpenAI-compatible ({oai_endpoint}) or Ollama ({endpoint}) and model {model_tag}.")
    elif h.id == "anythingllm":
        cmd = f"# AnythingLLM -> Settings -> LLM Preference -> {eff_engine}"
        notes.append(f"Base URL: {endpoint if eff_engine == 'ollama' else oai_endpoint} | Model: {model_tag}")
    elif h.id == "cherry-studio":
        cmd = f"# Cherry Studio -> Settings -> Model Provider -> {eff_engine}"
        notes.append(f"API Host: {endpoint if eff_engine == 'ollama' else oai_endpoint} | Model: {model_tag}")
    elif h.id == "herdr":
        cmd = "herdr"
        notes.append("Herdr orchestrates coding agents (NOT a weight runner). Start OpenCode/Aider inside Herdr panes connected to Atomic Chat / LM Studio / Ollama.")
        notes.append(f"Example pane endpoint: {oai_endpoint} | Model: {model_tag}")
    else:  # sillytavern
        cmd = "# Start SillyTavern -> API Connections -> Text Completion / Chat Completion"
        notes.append(f"Server URL: {endpoint if eff_engine == 'ollama' else oai_endpoint}")

    notes.append(f"Complete configuration files: wtl tune {model_tag} --harness {h.id}")
    return cmd, env_hint, notes


def recommend_harnesses(
    hw: HardwareInfo,
    use_case: str = "all",
    engine: str = "all",
    fit: FitResult | None = None,
    selected_harness: str | None = None,
    ollama_host: str = "http://127.0.0.1:11434",
    limit: int | None = None,
) -> list[HarnessRecommendation]:
    """Rank AI harnesses for the user's hardware, use case, and chosen engine."""
    uc = use_case.lower()
    if engine == "all":
        # Pick whichever engine is actually installed, fallback to ollama.
        if hw.runtimes.ollama_path:
            pref_engine = "ollama"
        elif hw.runtimes.lmstudio_path:
            pref_engine = "lmstudio"
        elif hw.runtimes.llama_server_path or hw.runtimes.llama_cli_path:
            pref_engine = "llama.cpp"
        else:
            pref_engine = "ollama"
    else:
        pref_engine = engine

    model_tag = (
        (fit.model.ollama_tag if pref_engine == "ollama" else fit.model.id)
        if fit
        else "qwen3:4b" if pref_engine == "ollama" else "qwen3-4b"
    ) or "qwen3:4b"
    ctx_size = fit.ctx_size if fit else 8192

    # If user explicitly picked a harness, return it first with exact setup.
    recs: list[HarnessRecommendation] = []
    for h in HARNESSES:
        if selected_harness and selected_harness not in ("auto", "all"):
            if h.id.lower() != selected_harness.strip().lower():
                continue
        inst_path = _detect_harness_binary(h)
        # LM Studio UI counts as installed if `lms` exists
        if h.id == "lmstudio-chat" and hw.runtimes.lmstudio_path:
            inst_path = hw.runtimes.lmstudio_path

        score = h.quality_rank
        if uc != "all" and uc in h.use_cases:
            score += 12.0
        elif uc != "all":
            score -= 10.0

        if pref_engine in h.engines:
            score += 6.0
        if inst_path:
            score += 5.0
        if hw.ram.total_gib < h.min_ram_gib:
            score -= 20.0
        # Extra bonus for lightweight agents on tight VRAM/RAM
        if hw.ram.total_gib <= 16.0 and h.category in ("coding_agent", "ide_extension"):
            score += 3.0

        setup_cmd, env_hint, notes = _build_setup(h, pref_engine, model_tag, ctx_size, ollama_host=ollama_host)
        recs.append(
            HarnessRecommendation(
                harness=h,
                installed=bool(inst_path),
                installed_path=inst_path,
                score=score,
                setup_cmd=setup_cmd,
                env_hint=env_hint,
                notes=notes,
            )
        )

    recs.sort(key=lambda r: -r.score)
    if limit is not None:
        recs = recs[:limit]
    return recs
