"""Several models on one PC: chat, code and search, loaded together or one at a time.

Memory per model comes from the same estimate as everywhere else. Loading together is only
proposed when the sum fits on the graphics card; otherwise the models take turns, and the
cost of each change is the reading of the file from disk.
"""

from __future__ import annotations

import shlex
from dataclasses import dataclass, field
from typing import Any

from .models import FitResult, HardwareInfo, ModelSpec
from .provenance import badge
from .service import analyze_catalog
from .tuning import build_tuning, env_script

# Embedding models used to search documents. File sizes read from Hugging Face on 2026-12-27;
# vector size and input length from the model cards.
EMBEDDERS: dict[str, dict[str, Any]] = {
    "en": {"name": "nomic-embed-text v1.5", "repo": "nomic-ai/nomic-embed-text-v1.5-GGUF", "file": "nomic-embed-text-v1.5.Q8_0.gguf",
           "quant": "Q8_0", "bytes": 146_146_432, "dim": 768, "max_tokens": 8192, "ollama": "nomic-embed-text",
           "license": "apache-2.0", "languages": "English"},
    "multi": {"name": "BGE-M3", "repo": "ggml-org/bge-m3-Q8_0-GGUF", "file": "bge-m3-q8_0.gguf", "quant": "Q8_0",
              "bytes": 634_553_760, "dim": 1024, "max_tokens": 8192, "ollama": "bge-m3", "license": "mit",
              "languages": "many languages"},
}
PROCESS_GIB = 0.5  # What each running server takes beyond the model file.
SYSTEM_GIB = 4.0  # RAM left to the system and your programs on a PC without a graphics card.
ROLES = {"chat": ("general", 8192), "code": ("coding", 32768)}
PORTS = {"chat": 8080, "code": 8081, "search": 8082}


@dataclass(slots=True)
class Pick:
    role: str
    name: str
    repo: str
    quant: str
    context: int
    gpu_gib: float
    ram_gib: float
    file_gib: float | None
    speed: str | None
    score: float
    model: ModelSpec | None = field(default=None, repr=False)

    @property
    def on_card(self) -> bool:
        return self.ram_gib < 0.05

    def steps(self) -> list[str]:
        """What it takes before this model runs."""
        facts = badge(self.repo, self.model.license if self.model else EMBEDDERS["en"]["license"])
        out = [f"download {self.file_gib:.1f} GiB" if self.file_gib else "download the file"]
        if facts["gated"]:
            out.append("sign in on Hugging Face and accept the licence")
        out.append(f"licence {facts['license']} ({facts['commercial']} for commercial use)")
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"role": self.role, "name": self.name, "repo": self.repo, "quant": self.quant, "context": self.context,
                "gpu_gib": round(self.gpu_gib, 2), "ram_gib": round(self.ram_gib, 2),
                "file_gib": None if self.file_gib is None else round(self.file_gib, 2),
                "speed_estimate": self.speed, "steps": self.steps()}


def _pick(role: str, fit: FitResult) -> Pick:
    model = fit.model
    size = next((f.get("size_gib") for f in model.files if f.get("quant") == fit.quant.name), None)
    return Pick(role, model.name, model.hf_gguf_repo or model.id, fit.quant.name, fit.ctx_size, fit.memory.gpu_total_gib,
                fit.memory.ram_total_gib, size or fit.memory.weights_gib, fit.speed.range_text(), fit.score, model)


def _embedder(language: str, on_card: bool) -> Pick:
    spec = EMBEDDERS["en" if language == "en" else "multi"]
    size = spec["bytes"] / 1024**3
    used = size + PROCESS_GIB
    return Pick("search", spec["name"], spec["repo"], spec["quant"], spec["max_tokens"], used if on_card else 0.0,
                0.0 if on_card else used, size, None, 0.0)


def plan(
    hw: HardwareInfo, roles: list[str], contexts: dict[str, int] | None = None, language: str = "en",
) -> dict[str, Any]:
    """``{"together": layout or None, "swap": layout, "recommended", "budget_gib", "memory"}``.

    ``memory`` says what the budget is made of: the graphics memory, or the RAM of a PC without a card.
    """
    contexts = {**{k: v[1] for k, v in ROLES.items()}, **(contexts or {})}
    wanted = [r for r in roles if r in ROLES]
    fits: dict[str, list[FitResult]] = {}
    for role in wanted:
        _, results = analyze_catalog(hw, use_case=ROLES[role][0], ctx_size=contexts[role], use_total_vram=True)
        if role == "code":
            results = [r for r in results if r.model.supports_tools] or [r for r in results if r.model.supports_tools is None]
        fits[role] = [r for r in results if r.model.max_ctx >= contexts[role]]
        if not fits[role]:
            raise ValueError(f"No model of the list fits this PC for {role} with {contexts[role]:,} tokens of context.")

    search = "search" in roles
    no_card = not hw.gpus
    if no_card:
        budget = max(0.0, hw.ram.total_gib - SYSTEM_GIB)
    else:
        budget = max((f[0].vram_budget_gib for f in fits.values()), default=0.0) or max(0.0, hw.total_vram_gib - 0.6)

    def takes(pick: Pick) -> float:
        return pick.ram_gib if no_card else pick.gpu_gib

    swap = [_pick(role, fits[role][0]) for role in wanted]
    if search:
        swap.append(_embedder(language, on_card=not no_card and budget >= EMBEDDERS["multi"]["bytes"] / 1024**3 + PROCESS_GIB))

    best: tuple[float, list[Pick]] | None = None
    embed_need = 0.0
    if search:
        embed_need = takes(_embedder(language, on_card=not no_card))
    on_card = {role: [f for f in results if no_card or f.memory.ram_total_gib < 0.05][:10] for role, results in fits.items()}

    def consider(picks: list[Pick], score: float) -> None:
        nonlocal best
        for with_search_counted in ((True,) if no_card else (True, False)) if search else (False,):
            used = sum(takes(p) for p in picks) + (embed_need if with_search_counted else 0.0)
            if used > budget + 1e-6:
                continue
            chosen = picks + ([_embedder(language, on_card=with_search_counted and not no_card)] if search else [])
            value = score + (1 if with_search_counted else 0)  # Keep search on the card when it costs no quality.
            if best is None or value > best[0]:
                best = (value, chosen)

    if len(wanted) == 2 and all(on_card.values()):
        for chat in on_card["chat"]:
            for code in on_card["code"]:
                consider([_pick("chat", chat), _pick("code", code)], chat.score + code.score)
        for code in on_card["code"]:  # One model doing both, loaded once with the longer context.
            chat = next((c for c in fits["chat"] if c.model.id == code.model.id), None)
            if chat is not None and contexts["code"] >= contexts["chat"]:
                shared = _pick("chat and code", code)
                consider([shared], chat.score + code.score)
    elif len(wanted) == 1 and on_card[wanted[0]]:
        for fit in on_card[wanted[0]]:
            consider([_pick(wanted[0], fit)], fit.score)

    together = best[1] if best else None
    quality = lambda picks: sum(p.score * (2 if p.role == "chat and code" else 1) for p in picks if p.role != "search")  # noqa: E731
    recommended = "swap"
    if together is not None and (not wanted or quality(together) >= quality(swap) - 10 * len(wanted)):
        recommended = "together"
    return {"budget_gib": round(budget, 2), "memory": "RAM" if no_card else "graphics memory", "together": together,
            "swap": swap, "recommended": recommended}


def commands(hw: HardwareInfo, picks: list[Pick], app: str) -> tuple[list[str], list[str]]:
    """``(commands, warnings)`` to start the models of a layout with llama.cpp or Ollama."""
    if app == "ollama":
        loaded = len(picks)
        variables = {"OLLAMA_MAX_LOADED_MODELS": str(loaded), "OLLAMA_KEEP_ALIVE": "30m"}
        out = env_script(variables, "powershell" if hw.os_name == "Windows" else "bash").splitlines()
        for p in picks:
            tag = next((e["ollama"] for e in EMBEDDERS.values() if e["repo"] == p.repo), None) or (p.model and p.model.ollama_tag)
            out.append(f"ollama pull {tag or f'hf.co/{p.repo}:{p.quant}'}")
        return [*out, "# Restart Ollama after setting the two variables."], []
    exe = hw.runtimes.llama_server_path
    program = exe or "llama-server"
    if exe and " " in exe:
        program = f'& "{exe}"' if hw.os_name == "Windows" else shlex.quote(exe)
    out, warnings = [], []
    for p in picks:
        port = PORTS.get(p.role, PORTS["chat"])
        if p.role == "search":
            out.append(f"{program} -hf {p.repo}:{p.quant} --embeddings -c {p.context} -b {p.context} -ub {p.context} "
                       f"-ngl {99 if p.on_card else 0} --host 127.0.0.1 --port {port}")
            continue
        profile = build_tuning(hw, p.model, app="llama.cpp", use_case=ROLES["code" if "code" in p.role else "chat"][0],
                               ctx_size=p.context, quant_name=p.quant, use_total_vram=True)
        out += [c.replace("--port 8080", f"--port {port}") for c in profile.commands]
        warnings += [n for n in profile.notes if "sees no GPU" in n]
    return out, list(dict.fromkeys(warnings))
