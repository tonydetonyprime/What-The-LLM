"""Where a large model lives: graphics memory, RAM, and what is left to the disk."""

from __future__ import annotations

from typing import Any

from .models import HardwareInfo, ModelSpec
from .tuning import build_tuning

_TIER_FLAGS = ("-ngl", "--n-gpu-layers", "--n-cpu-moe", "-ot", "--override-tensor", "-ncmoe", "--load-mode", "--no-mmap", "--mlock")


def tiers(hw: HardwareInfo, model: ModelSpec, quant: str | None = None, context: int | None = None,
          read_mbs: float | None = None) -> dict[str, Any]:
    """The split of one model across the three memories, with the flags that make it so."""
    profile = build_tuning(hw, model, app="llama.cpp", ctx_size=context, quant_name=quant, use_total_vram=True)
    fit = profile.fit
    file_gib = next((f.get("size_gib") for f in fit.model.files if f.get("quant") == fit.quant.name), None) or fit.memory.weights_gib
    ram_room = max(0.0, hw.ram.total_gib - 4)  # Left to the system.
    gpu, ram = fit.memory.gpu_total_gib, fit.memory.ram_total_gib
    disk = max(0.0, ram - ram_room)
    flags = [f"{s.name} {s.value}".strip() for s in profile.settings if s.emit and s.name in _TIER_FLAGS]
    notes = []
    if disk > 0:
        notes.append("More than the RAM can hold: llama.cpp maps the file and reads the rest from the disk while answering, "
                     "which is far slower than any memory. A smaller file or model is the real fix.")
    elif ram > 0.05:
        notes.append("What is in RAM runs at RAM speed: the fewer layers there, the faster.")
    out: dict[str, Any] = {
        "model": fit.model.name, "quant": fit.quant.name, "context": fit.ctx_size, "file_gib": round(file_gib, 1),
        "moe": fit.model.is_moe, "per_layer_table": bool(fit.model.lookup_params_b),
        "gpu_gib": round(gpu, 1), "ram_gib": round(min(ram, ram_room), 1), "disk_gib": round(disk, 1), "flags": flags, "notes": notes,
        "gpu_layers": f"{fit.n_gpu_layers} of {fit.total_layers}", "cpu_expert_layers": fit.n_cpu_moe,
        "speed_estimate": fit.speed.range_text(), "read_mbs": read_mbs,
        "load_seconds": round(file_gib * 1024**3 / (read_mbs * 1e6)) if read_mbs else None,
    }
    if fit.model.lookup_params_b:
        notes.append("This model has a table looked up for each word, kept out of graphics memory (in RAM here).")
    return out
