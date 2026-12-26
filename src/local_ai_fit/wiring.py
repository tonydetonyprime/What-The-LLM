"""Connect an AI harness (coding agent, IDE extension, chat UI) to a tuned local server.

Every builder returns real settings of the harness: configuration files in its own
format, environment variables, and the values to type in its UI. The limits given to
the harness always match the server, so it compacts its history before the server
runs out of context.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class Setting:
    """One tuned value, named exactly as the target application spells it."""

    group: str
    name: str
    value: str
    why: str
    emit: bool = True  # False: informative (already the default, or set in the UI)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ConfigFile:
    name: str  # File name written by `wtl tune --out`
    target: str  # Where the application reads it
    content: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class HarnessNeeds:
    """What a harness requires from the model and the server to work properly."""

    id: str
    task: str
    min_ctx: int  # Below this the harness truncates its own instructions or tool results
    good_ctx: int  # Larger windows rarely help and slow prompt processing down
    agent: bool  # Needs reliable tool calling
    api: str  # openai | anthropic | responses
    source: str  # Where min_ctx comes from


_OURS = "wtl default, no published minimum"

HARNESS_NEEDS: dict[str, HarnessNeeds] = {
    h.id: h
    for h in (
        HarnessNeeds("opencode", "coding", 65536, 131072, True, "openai", "Ollama docs, OpenCode integration"),
        HarnessNeeds("claude-code", "coding", 65536, 131072, True, "anthropic", "Ollama docs, Claude Code integration"),
        HarnessNeeds("codex", "coding", 65536, 131072, True, "responses", "Ollama docs, Codex integration"),
        HarnessNeeds("herdr", "coding", 65536, 131072, True, "openai", "same as the agents it orchestrates"),
        HarnessNeeds("cline", "coding", 32768, 131072, True, "openai", "Ollama docs, Cline and Roo Code integrations"),
        HarnessNeeds("goose", "coding", 32768, 131072, True, "openai", _OURS),
        HarnessNeeds("aider", "coding", 16384, 65536, False, "openai", "Aider docs: 8k reserved for the reply, plus the prompt"),
        HarnessNeeds("continue", "coding", 8192, 32768, False, "openai", _OURS),
        HarnessNeeds("open-webui", "general", 8192, 32768, False, "openai", _OURS),
        HarnessNeeds("anythingllm", "general", 8192, 32768, False, "openai", _OURS),
        HarnessNeeds("lmstudio-chat", "general", 8192, 32768, False, "openai", _OURS),
        HarnessNeeds("cherry-studio", "general", 8192, 32768, False, "openai", _OURS),
        HarnessNeeds("sillytavern", "general", 8192, 32768, False, "openai", _OURS),
    )
}


@dataclass(slots=True)
class Endpoint:
    """The tuned local server as seen by a harness."""

    app: str
    base_url: str  # Without /v1
    model: str  # Name to send in API requests
    ctx: int
    max_output: int
    sampling: dict[str, Any]
    thinking: bool | None
    tools: bool | None
    vision: bool
    slow: bool  # Reading a full context takes minutes: harness timeouts must be raised
    api_key: str = "local"

    @property
    def openai_url(self) -> str:
        return f"{self.base_url}/v1"


@dataclass(slots=True)
class HarnessWiring:
    settings: list[Setting] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    files: list[ConfigFile] = field(default_factory=list)
    run: str = ""
    notes: list[str] = field(default_factory=list)


_TIMEOUT_MS = 3_600_000  # One hour, the default read timeout of recent llama-server builds


def _json(data: Any) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def _yaml_str(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)  # A JSON string is a valid YAML scalar


def _opencode(ep: Endpoint) -> HarnessWiring:
    options: dict[str, Any] = {"baseURL": ep.openai_url, "apiKey": ep.api_key}
    if ep.slow:
        options["headerTimeout"] = _TIMEOUT_MS
        options["chunkTimeout"] = _TIMEOUT_MS
    model: dict[str, Any] = {
        "name": f"{ep.model} (local)",
        "tool_call": ep.tools is not False,
        "reasoning": bool(ep.thinking),
        "attachment": ep.vision,
        "limit": {"context": ep.ctx, "output": ep.max_output},
    }
    agent = {k: ep.sampling[k] for k in ("temperature", "top_p") if k in ep.sampling}
    config = {
        "$schema": "https://opencode.ai/config.json",
        "model": f"local/{ep.model}",
        "small_model": f"local/{ep.model}",
        "provider": {
            "local": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "Local (wtl)",
                "options": options,
                "models": {ep.model: model},
            }
        },
        "agent": {"build": agent, "plan": agent},
    }
    settings = [
        Setting("Harness", "limit.context", str(ep.ctx), "Matches the server, so OpenCode compacts before the window overflows"),
        Setting("Harness", "limit.output", str(ep.max_output), "Tokens reserved for one answer"),
        Setting("Harness", "small_model", f"local/{ep.model}", "Keeps titles and summaries on the loaded model instead of a cloud one"),
        Setting("Harness", "agent.*.temperature", str(agent.get("temperature", "default")), "OpenCode sends its own temperature, which would override the server's"),
    ]
    if ep.slow:
        settings.append(Setting("Harness", "options.headerTimeout", str(_TIMEOUT_MS), "The default 5 min is shorter than reading a full context on this machine"))
    return HarnessWiring(
        settings=settings,
        files=[ConfigFile("opencode.json", "~/.config/opencode/opencode.json, or the project root", _json(config))],
        run="opencode",
    )


def _claude_code(ep: Endpoint) -> HarnessWiring:
    env = {
        "ANTHROPIC_BASE_URL": ep.base_url,
        "ANTHROPIC_AUTH_TOKEN": ep.api_key,
        "ANTHROPIC_API_KEY": "",
        "ANTHROPIC_MODEL": ep.model,
        "ANTHROPIC_DEFAULT_OPUS_MODEL": ep.model,
        "ANTHROPIC_DEFAULT_SONNET_MODEL": ep.model,
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": ep.model,
        "CLAUDE_CODE_SUBAGENT_MODEL": ep.model,
        "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(ep.ctx),
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(ep.max_output),
        "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    }
    settings = [
        Setting("Harness", "CLAUDE_CODE_MAX_CONTEXT_TOKENS", str(ep.ctx), "Claude Code cannot know a local model's window; without it, it compacts too late"),
        Setting("Harness", "CLAUDE_CODE_MAX_OUTPUT_TOKENS", str(ep.max_output), "Leaves room for the conversation"),
        Setting("Harness", "CLAUDE_CODE_ATTRIBUTION_HEADER", "0", "This block sits at the start of the prompt; when it changes, the server must re-read everything"),
        Setting("Harness", "ANTHROPIC_DEFAULT_HAIKU_MODEL", ep.model, "Background tasks use the model that is already loaded"),
    ]
    if ep.slow:
        env["API_TIMEOUT_MS"] = str(_TIMEOUT_MS)
        settings.append(Setting("Harness", "API_TIMEOUT_MS", str(_TIMEOUT_MS), "The default 10 min can be shorter than reading a full context on this machine"))
    return HarnessWiring(settings=settings, env=env, run=f"claude --model {ep.model}")


def _codex(ep: Endpoint) -> HarnessWiring:
    config = (
        f"model = {_yaml_str(ep.model)}\n"
        'model_provider = "wtl-local"\n'
        f"model_context_window = {ep.ctx}\n"
        f"model_auto_compact_token_limit = {int(ep.ctx * 0.8)}\n"
        'web_search = "disabled"\n\n'
        "[model_providers.wtl-local]\n"
        'name = "Local (wtl)"\n'
        f"base_url = {_yaml_str(ep.openai_url)}\n"
        'wire_api = "responses"\n'
        + (f"stream_idle_timeout_ms = {_TIMEOUT_MS}\n" if ep.slow else "")
    )
    return HarnessWiring(
        settings=[
            Setting("Harness", "model_context_window", str(ep.ctx), "Matches the server"),
            Setting("Harness", "model_auto_compact_token_limit", str(int(ep.ctx * 0.8)), "Compacts at 80 % so the summary itself still fits"),
            Setting("Harness", "wire_api", "responses", "Codex only speaks the Responses API"),
        ],
        files=[ConfigFile("wtl-local.config.toml", "~/.codex/wtl-local.config.toml", config)],
        run="codex --profile wtl-local",
    )


def _aider(ep: Endpoint) -> HarnessWiring:
    ollama = ep.app == "ollama"
    name = f"ollama_chat/{ep.model}" if ollama else f"openai/{ep.model}"
    small = ep.ctx < 32768
    extra = [f"    max_tokens: {ep.max_output}"]
    if ollama:
        extra.insert(0, f"    num_ctx: {ep.ctx}")
    for key in ("top_p",):
        if key in ep.sampling:
            extra.append(f"    {key}: {ep.sampling[key]}")
    settings_yml = (
        f"- name: {name}\n"
        "  edit_format: diff\n"
        "  use_repo_map: true\n"
        f"  weak_model_name: {name}\n"
        f"  use_temperature: {ep.sampling.get('temperature', 0.2)}\n"
        "  extra_params:\n" + "\n".join(extra) + "\n"
    )
    metadata = {
        name: {
            "max_input_tokens": ep.ctx - ep.max_output,
            "max_output_tokens": ep.max_output,
            "max_tokens": ep.max_output,
            "input_cost_per_token": 0,
            "output_cost_per_token": 0,
            "litellm_provider": name.split("/", 1)[0],
            "mode": "chat",
        }
    }
    map_tokens = 1024 if small else 2048
    env = {"OLLAMA_API_BASE": ep.base_url} if ollama else {"OPENAI_API_BASE": ep.openai_url, "OPENAI_API_KEY": ep.api_key}
    run = f"aider --model {name} --map-tokens {map_tokens}" + (" --timeout 3600" if ep.slow else "")
    return HarnessWiring(
        settings=[
            Setting("Harness", "edit_format", "diff", "Edits only the changed blocks; use `whole` if the model fails to apply its diffs"),
            Setting("Harness", "--map-tokens", str(map_tokens), "Size of the repository map, kept small relative to the window"),
            Setting("Harness", "use_temperature", str(ep.sampling.get("temperature", 0.2)), "Aider sends 0 by default, which makes several model families loop"),
            Setting("Harness", "max_input_tokens", str(ep.ctx - ep.max_output), "Aider warns before the window overflows"),
        ],
        env=env,
        files=[
            ConfigFile(".aider.model.settings.yml", "project root or home folder", settings_yml),
            ConfigFile(".aider.model.metadata.json", "project root or home folder", _json(metadata)),
        ],
        run=run,
    )


def _continue(ep: Endpoint) -> HarnessWiring:
    provider = {"ollama": "ollama", "lmstudio": "lmstudio"}.get(ep.app, "openai")
    base = ep.base_url if provider == "ollama" else f"{ep.openai_url}/"
    capabilities = [c for c, on in (("tool_use", ep.tools), ("image_input", ep.vision)) if on]
    lines = [
        "name: Local (wtl)",
        "version: 1.0.0",
        "schema: v1",
        "models:",
        f"  - name: {_yaml_str(ep.model)}",
        f"    provider: {provider}",
        f"    model: {_yaml_str(ep.model)}",
        f"    apiBase: {base}",
        "    roles: [chat, edit, apply]",
    ]
    if provider == "openai":
        lines.append(f"    apiKey: {ep.api_key}")
    if capabilities:
        lines.append(f"    capabilities: [{', '.join(capabilities)}]")
    lines += [
        "    defaultCompletionOptions:",
        f"      contextLength: {ep.ctx}",
        f"      maxTokens: {ep.max_output}",
    ]
    for src, dst in (("temperature", "temperature"), ("top_p", "topP"), ("top_k", "topK")):
        if ep.sampling.get(src):
            lines.append(f"      {dst}: {ep.sampling[src]}")
    return HarnessWiring(
        settings=[
            Setting("Harness", "contextLength", str(ep.ctx), "Matches the server; a larger value makes Ollama reload the model"),
            Setting("Harness", "roles", "chat, edit, apply", "Autocomplete needs a small fill-in-the-middle model (e.g. qwen2.5-coder-3b), not a chat model"),
        ],
        files=[ConfigFile("config.yaml", "~/.continue/config.yaml", "\n".join(lines) + "\n")],
        run="# Reload the VS Code / JetBrains window after saving the file",
    )


def _goose(ep: Endpoint) -> HarnessWiring:
    ollama = ep.app == "ollama"
    env = {
        "GOOSE_PROVIDER": "ollama" if ollama else "openai",
        "GOOSE_MODEL": ep.model,
        "GOOSE_CONTEXT_LIMIT": str(ep.ctx),
        "GOOSE_MAX_TOKENS": str(ep.max_output),
        "GOOSE_TEMPERATURE": str(ep.sampling.get("temperature", 0.2)),
        "GOOSE_AUTO_COMPACT_THRESHOLD": "0.7",
    }
    if ollama:
        env.update({"OLLAMA_HOST": ep.base_url, "GOOSE_INPUT_LIMIT": str(ep.ctx)})
    else:
        env.update({"OPENAI_HOST": ep.base_url, "OPENAI_BASE_PATH": "v1/chat/completions", "OPENAI_API_KEY": ep.api_key})
    if ep.tools is False:
        env["GOOSE_TOOLSHIM"] = "true"
    return HarnessWiring(
        settings=[
            Setting("Harness", "GOOSE_CONTEXT_LIMIT", str(ep.ctx), "Goose assumes 128k for unknown models"),
            Setting("Harness", "GOOSE_AUTO_COMPACT_THRESHOLD", "0.7", "Compacts earlier: local windows are small"),
        ],
        env=env,
        run="goose session",
    )


def _cline(ep: Endpoint) -> HarnessWiring:
    named = {"ollama": "Ollama", "lmstudio": "LM Studio"}.get(ep.app)
    provider = named or "OpenAI Compatible"
    base = ep.base_url if named else ep.openai_url
    settings = [
        Setting("Harness", "API Provider", provider, "Cline Settings", emit=False),
        Setting("Harness", "Base URL", base, "Address of the tuned server", emit=False),
        Setting("Harness", "Model ID", ep.model, "Name exposed by the server", emit=False),
        Setting("Harness", "Context Window", str(ep.ctx), "Must equal the server context", emit=False),
        Setting("Harness", "Max Output Tokens", str(ep.max_output), "Leaves room for files and tool results", emit=False),
        Setting("Harness", "Temperature", str(ep.sampling.get("temperature", 0.2)), "The value sent by the extension overrides the server's", emit=False),
        Setting("Harness", "Use Compact Prompt", "ON", "Recommended by Cline for local models: much shorter system prompt", emit=False),
        Setting("Harness", "Supports Images", "ON" if ep.vision else "OFF", "Follows the vision projector", emit=False),
    ]
    if ep.slow:
        settings.append(Setting("Harness", "Request Timeout", str(_TIMEOUT_MS), "Milliseconds; reading a large context takes minutes on this machine", emit=False))
    return HarnessWiring(settings=settings, run="# VS Code -> Cline (or Roo Code) -> Settings")


def _open_webui(ep: Endpoint) -> HarnessWiring:
    env: dict[str, str] = {}
    if ep.app == "ollama":
        env["OLLAMA_BASE_URL"] = ep.base_url
    else:
        env.update({"OPENAI_API_BASE_URL": ep.openai_url, "OPENAI_API_KEY": ep.api_key, "ENABLE_OLLAMA_API": "false"})
    params = {k: v for k, v in ep.sampling.items() if k in ("temperature", "top_p", "top_k", "min_p", "repeat_penalty", "presence_penalty")}
    params["max_tokens"] = ep.max_output
    if ep.app == "ollama":
        params["num_ctx"] = ep.ctx
    env["DEFAULT_MODEL_PARAMS"] = json.dumps(params, separators=(",", ":"))
    settings = [Setting("Harness", "DEFAULT_MODEL_PARAMS", env["DEFAULT_MODEL_PARAMS"], "Sampling applied to every chat unless a model overrides it")]
    if ep.slow:
        for key, why in (
            ("ENABLE_FOLLOW_UP_GENERATION", "Suggested questions cost one extra generation per answer"),
            ("ENABLE_TAGS_GENERATION", "Tagging costs one extra generation per chat"),
            ("ENABLE_AUTOCOMPLETE_GENERATION", "Typing suggestions would keep the model busy"),
        ):
            env[key] = "false"
            settings.append(Setting("Harness", key, "false", why))
    return HarnessWiring(
        settings=settings,
        env=env,
        run="open-webui serve --port 3000",
        notes=["Port 3000 avoids a clash with llama-server on 8080.", "Open WebUI stores these values at first start; later changes are made in Admin Settings."],
    )


def _ui_only(label: str) -> Any:
    def build(ep: Endpoint) -> HarnessWiring:
        named = {"ollama": "Ollama", "lmstudio": "LM Studio"}.get(ep.app)
        settings = [
            Setting("Harness", "Provider", named or "OpenAI-compatible", label, emit=False),
            Setting("Harness", "Base URL", ep.base_url if ep.app == "ollama" else ep.openai_url, "Address of the tuned server", emit=False),
            Setting("Harness", "Model", ep.model, "Name exposed by the server", emit=False),
            Setting("Harness", "Context length", str(ep.ctx), "Must equal the server context", emit=False),
            Setting("Harness", "Max response tokens", str(ep.max_output), "Leaves room for the conversation", emit=False),
        ]
        for key in ("temperature", "top_p", "top_k", "min_p"):
            if key in ep.sampling:
                settings.append(Setting("Harness", key, str(ep.sampling[key]), "Model-specific sampling", emit=False))
        return HarnessWiring(settings=settings, run=f"# {label}")

    return build


def _herdr(ep: Endpoint) -> HarnessWiring:
    wiring = _opencode(ep)
    wiring.run = "herdr"
    wiring.notes.append("Herdr orchestrates agents and runs no model itself: these settings are for OpenCode started inside a Herdr pane.")
    return wiring


_BUILDERS: dict[str, Any] = {
    "opencode": _opencode,
    "claude-code": _claude_code,
    "codex": _codex,
    "aider": _aider,
    "continue": _continue,
    "goose": _goose,
    "cline": _cline,
    "open-webui": _open_webui,
    "herdr": _herdr,
    "anythingllm": _ui_only("AnythingLLM -> Settings -> AI Providers -> LLM"),
    "lmstudio-chat": _ui_only("LM Studio -> Chat tab, right sidebar"),
    "cherry-studio": _ui_only("Cherry Studio -> Settings -> Model Provider"),
    "sillytavern": _ui_only("SillyTavern -> API Connections, then AI Response Configuration"),
}


def wire_harness(harness_id: str, endpoint: Endpoint) -> HarnessWiring:
    """Build the full configuration of one harness for a tuned server."""
    if harness_id not in _BUILDERS:
        raise KeyError(f"Unknown harness {harness_id!r}. Available: {', '.join(_BUILDERS)}")
    return _BUILDERS[harness_id](endpoint)
