"""Export ready-to-run launcher scripts and Modelfiles for local engines."""

from __future__ import annotations

from pathlib import Path

from .models import FitResult


def _safe_slug(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in text.lower())


def export_configs(
    fit: FitResult,
    out_dir: str | Path,
    engine: str = "all",
    n_parallel: int = 1,
) -> list[Path]:
    """Write ready-to-use scripts/Modelfiles to ``out_dir`` and return created paths."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    slug = _safe_slug(fit.model.id)
    created: list[Path] = []
    ngl = 99 if fit.n_gpu_layers == fit.total_layers else fit.n_gpu_layers
    slots = max(1, int(n_parallel))

    # 1. llama.cpp launcher (PowerShell + Bash)
    if engine in ("all", "llama.cpp") and "llama.cpp" in fit.recommendations:
        cmd = fit.recommendations["llama.cpp"].command
        ps_path = target / f"run_{slug}_llamacpp.ps1"
        ps_path.write_text(
            "# Genere automatiquement par local-ai-fit (laf)\n"
            f"# {fit.model.name} | {fit.quant.name} | ctx={fit.ctx_size} | KV={fit.kv_cache_type}\n"
            f"Write-Host 'Lancement llama.cpp ({fit.model.name})...' -ForegroundColor Cyan\n"
            f"{cmd}\n",
            encoding="utf-8",
        )
        sh_path = target / f"run_{slug}_llamacpp.sh"
        sh_path.write_text(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            f"# {fit.model.name} | {fit.quant.name} | ctx={fit.ctx_size} | KV={fit.kv_cache_type}\n"
            f"{cmd}\n",
            encoding="utf-8",
        )
        created.extend([ps_path, sh_path])

    # 2. Ollama Modelfile + launchers
    if engine in ("all", "ollama") and "ollama" in fit.recommendations:
        tag = fit.model.ollama_tag or fit.model.id
        opt_tag = f"{slug}-opt"
        modelfile_path = target / f"Modelfile.{slug}"
        modelfile_path.write_text(
            f"FROM {tag}\n"
            f"PARAMETER num_ctx {fit.ctx_size}\n"
            f"PARAMETER num_gpu {ngl}\n"
            f"PARAMETER num_thread {max(1, int(fit.recommendations['ollama'].extra_config.split('num_thread ')[1].splitlines()[0])) if fit.recommendations['ollama'].extra_config and 'num_thread ' in fit.recommendations['ollama'].extra_config else 4}\n",
            encoding="utf-8",
        )
        ps_ollama = target / f"run_{slug}_ollama.ps1"
        ps_ollama.write_text(
            "# Genere automatiquement par local-ai-fit (laf)\n"
            f"$env:OLLAMA_FLASH_ATTENTION = \"{'1' if fit.flash_attn else '0'}\"\n"
            f"$env:OLLAMA_KV_CACHE_TYPE = \"{fit.kv_cache_type}\"\n"
            "$env:OLLAMA_MAX_LOADED_MODELS = \"1\"\n"
            f"$env:OLLAMA_NUM_PARALLEL = \"{slots}\"\n"
            f"ollama create {opt_tag} -f \"{modelfile_path.name}\"\n"
            f"ollama run {opt_tag}\n",
            encoding="utf-8",
        )
        sh_ollama = target / f"run_{slug}_ollama.sh"
        sh_ollama.write_text(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            f"export OLLAMA_FLASH_ATTENTION={'1' if fit.flash_attn else '0'}\n"
            f"export OLLAMA_KV_CACHE_TYPE={fit.kv_cache_type}\n"
            "export OLLAMA_MAX_LOADED_MODELS=1\n"
            f"export OLLAMA_NUM_PARALLEL={slots}\n"
            f"ollama create {opt_tag} -f \"{modelfile_path.name}\"\n"
            f"ollama run {opt_tag}\n",
            encoding="utf-8",
        )
        created.extend([modelfile_path, ps_ollama, sh_ollama])

    # 3. LM Studio checklist + CLI launcher
    if engine in ("all", "lmstudio") and "lmstudio" in fit.recommendations:
        lms = fit.recommendations["lmstudio"]
        txt_path = target / f"lmstudio_{slug}.txt"
        txt_path.write_text(
            f"# LM Studio — {fit.model.name} ({fit.quant.name})\n\n"
            f"CLI: {lms.command}\n\n"
            f"{lms.extra_config or ''}\n",
            encoding="utf-8",
        )
        created.append(txt_path)

    return created
