"""Direct one-command model launcher (`wtl run <model>`)."""

from __future__ import annotations

import shlex
import subprocess
from dataclasses import asdict, dataclass
from typing import Any

from .models import FitResult, HardwareInfo


@dataclass(slots=True)
class LaunchPlan:
    engine: str
    command: str
    notes: list[str]
    can_execute: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_launch_plan(hw: HardwareInfo, fit: FitResult, preferred_engine: str | None = None) -> LaunchPlan:
    """Select the best installed runtime and build the direct launch command."""
    choices: list[tuple[str, bool]] = []
    if preferred_engine and preferred_engine != "auto" and preferred_engine != "all":
        choices.append((preferred_engine, True))
    else:
        choices = [
            ("ollama", bool(hw.runtimes.ollama_path)),
            ("llama.cpp", bool(hw.runtimes.llama_server_path or hw.runtimes.llama_cli_path)),
            ("lmstudio", bool(hw.runtimes.lmstudio_path)),
        ]

    selected = next((name for name, installed in choices if installed), None)
    if selected is None:
        fallback = "ollama"
        rec = fit.recommendations.get(fallback)
        return LaunchPlan(
            engine=fallback,
            command=rec.command if rec else f"ollama run {fit.model.ollama_tag or fit.model.id}",
            notes=["No local runner (ollama / llama-server / lms) was detected in PATH. Install one first or pass --dry-run."],
            can_execute=False,
        )

    rec = fit.recommendations.get(selected)
    if not rec:
        return LaunchPlan(selected, "", [f"No command generated for {selected}."], False)

    cmd = rec.command
    notes = list(rec.notes)
    if selected == "ollama" and fit.model.hf_gguf_repo:
        # Run exact recommended quantization via Ollama HF integration when launching directly
        cmd = f"ollama run hf.co/{fit.model.hf_gguf_repo}:{fit.quant.name}"
        notes.insert(0, f"Launching exact recommended quant ({fit.quant.name}) via Ollama.")
    return LaunchPlan(engine=selected, command=cmd, notes=notes, can_execute=True)


def execute_launch_plan(plan: LaunchPlan) -> int:
    """Run the selected launch command attached to the current terminal."""
    if not plan.can_execute:
        raise RuntimeError(plan.notes[0] if plan.notes else "Cannot execute launch plan.")
    args = shlex.split(plan.command, posix=False)
    proc = subprocess.run(args, check=False)
    return int(proc.returncode)
