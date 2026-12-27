"""Sakura-themed Rich terminal CLI for What The LLM (`wtl` / `laf`)."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import webbrowser
from contextlib import nullcontext
from datetime import date
from pathlib import Path
from typing import Any

from rich import box
from rich.columns import Columns
from rich.console import Console
from rich.padding import Padding
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from . import __version__, doctor
from .agent_check import VERDICTS, find_server, run_checks
from .apps import recommend_apps
from .banner import print_banner
from .community_data import add_report_advice, load_followed, load_reports, load_traps, save_followed
from .reports import class_of, model_key, news, regressions, summarize
from .benchmark import run_llama_bench, run_ollama_bench
from . import cli_more
from .catalog import get_all_models
from .launcher import build_launch_plan, execute_launch_plan
from .media import analyze_media_models
from .config import (
    coerce_config_value,
    get_config_path,
    get_custom_models_path,
    load_config,
    reset_config,
    save_config,
    update_calibration,
)
from .custom_models import add_custom_model, load_custom_models, remove_custom_model
from .exporter import export_configs
from .gguf_reader import model_spec_from_gguf
from .harness import HARNESSES, recommend_harnesses
from .hardware import detect_hardware_steps
from .health import reminder
from .hf_sync import (
    get_hf_cache_status,
    maybe_auto_sync,
    search_huggingface_models,
    sync_from_registry,
    sync_huggingface_models,
)
from .models import FitResult, HardwareInfo, ModelSpec
from .quant import validate_quant_label
from .hf_hub import EXPLORE_KINDS, EXPLORE_SORTS, explore, parse_repo_ref, suggest_repositories
from . import provenance
from .service import (
    analyze_catalog,
    analyze_gguf,
    analyze_model,
    analyze_repository,
    apply_hardware_overrides,
    build_proposals,
    compare_matrix,
    detect_hardware,
    research_model,
    resolve_model,
)
from .runner import ENGINES, LocalModel, Runner
from .sampling import USES
from .tuning import APPS as TUNING_APPS
from .tuning import build_tuning, env_script
from .web import serve_web
from .wiring import HARNESS_NEEDS

console = Console()

_BANNER_COMMANDS = ("recommend", "scan", "web", "doctor")  # The entry points; other commands stay compact.

_TIER_STYLE: dict[str, tuple[str, str]] = {
    "optimal_gpu": ("100% GPU", "bold green"),
    "tight_gpu": ("GPU (tight)", "bold yellow"),
    "hybrid": ("Hybrid", "bold cyan"),
    "cpu_only": ("CPU only", "magenta"),
    "too_large": ("Too large", "bold red"),
}


def _bar(pct: float, width: int = 12, color: str = "#ff7fa8") -> Text:
    clamped = max(0.0, min(100.0, pct))
    filled = int(round((clamped / 100.0) * width))
    t = Text()
    t.append("█" * filled, style=color)
    t.append("░" * (width - filled), style="dim")
    return t


class UsageError(ValueError):
    """The command line is incomplete or inconsistent (exit code 2)."""


def _print_json(data: Any) -> None:
    # Escaped to ASCII when piped: a Windows pipe is not UTF-8, and JSON allows both forms.
    print(json.dumps(data, indent=2, ensure_ascii=not sys.stdout.isatty()))


def _ctx_text(tokens: int | None) -> str:
    if not tokens:
        return "—"
    return f"{tokens // 1024}k" if tokens >= 1024 else str(tokens)


def _placement_text(n_gpu_layers: int, total_layers: int, n_cpu_moe: int) -> str:
    text = f"{n_gpu_layers}/{total_layers}"
    return f"{text} ({n_cpu_moe} MoE in RAM)" if n_cpu_moe else text


def _quant_label(text: str) -> str:
    try:
        return validate_quant_label(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


_MODEL_HELP = "Catalog ID, Ollama tag, Hugging Face repo (org/name[:QUANT]) or URL, or a local .gguf file"
_CTX_KV = ["f16", "q8_0", "q4_0"]


def _add_model_args(p: argparse.ArgumentParser, name: str = "model") -> None:
    p.add_argument(name, help=_MODEL_HELP)


def _add_source_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--offline", action="store_true", help="Never query Hugging Face (only cached data)")
    p.add_argument("--no-vision", action="store_true", help="Leave the vision encoder out of the VRAM budget")


def _budget(args: argparse.Namespace, cfg: Any) -> bool:
    """VRAM budget: total when asked for or configured, else what is free right now."""
    if getattr(args, "total_vram", False):
        return True
    return False if getattr(args, "free_vram", False) else cfg.use_total_vram


def _add_hw_override_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("Hardware simulation / overrides (test any PC)")
    g.add_argument("--gpu-name", default=None, help="Simulate GPU model (e.g. 'RTX 3090', 'RTX 4060 Ti')")
    g.add_argument("--gpu-vram", type=float, default=None, help="Simulate total VRAM in GiB")
    g.add_argument("--gpu-bw", type=float, default=None, help="Simulate GPU memory bandwidth in GB/s")
    g.add_argument("--ram", type=float, default=None, help="Simulate total system RAM in GiB")
    g.add_argument("--ram-bw", type=float, default=None, help="Simulate RAM bandwidth in GB/s")
    g.add_argument("--cpu-cores", type=int, default=None, help="Simulate physical CPU core count")
    g.add_argument("--cpu-only", action="store_true", help="Simulate a CPU-only machine")
    g.add_argument("--disk", default=None, help="Disk/folder where models are stored (e.g. D:\\)")
    g.add_argument("--vram-reserve", type=float, default=None, help="Extra VRAM safety reserve in GiB")
    g.add_argument("--ram-reserve", type=float, default=None, help="OS RAM safety reserve in GiB")
    g.add_argument("--parallel", type=int, default=None, help="Concurrent request slots (scales KV cache)")


def _resolve_hw(args: argparse.Namespace, progressive: bool = False) -> HardwareInfo:
    import platform

    disk_arg = getattr(args, "disk", None) or load_config().disk_path
    if progressive and not getattr(args, "json", False):
        name = "" if getattr(args, "banner", False) else f"[bold #ffaec9]What The LLM v{__version__}[/bold #ffaec9] [dim]• [/dim]"
        console.print(f"{name}[dim]Scanning live hardware & model data...[/dim]")
        labels = {
            "cpu": "CPU & SIMD",
            "ram": "RAM & Channels",
            "gpu": "GPU & Live VRAM",
            "disk": "Storage",
            "runtimes": "Local AI Apps",
        }
        collected: dict[str, Any] = {}
        with console.status("[#ff7fa8]Probing system sensors...[/#ff7fa8]", spinner="dots") as st:
            for idx, (key, detail, ms, val) in enumerate(detect_hardware_steps(disk_path=disk_arg), start=1):
                st.update(f"[#ff7fa8]Probing {labels.get(key, key)}...[/#ff7fa8]")
                collected[key] = val
                console.print(f"  [bold green]✓[/bold green] [dim][{idx}/6][/dim] [bold]{labels.get(key, key):15s}[/bold] {detail} [dim]({ms} ms)[/dim]")
        hw = HardwareInfo(
            os_name=platform.system(),
            os_version=platform.release(),
            cpu=collected["cpu"],
            ram=collected["ram"],
            gpus=collected["gpu"],
            disk=collected["disk"],
            runtimes=collected["runtimes"],
        )
    else:
        hw = detect_hardware(disk_path=disk_arg)
    has_override = any(
        getattr(args, attr, None)
        for attr in ("gpu_name", "gpu_vram", "gpu_bw", "ram", "ram_bw", "cpu_cores", "cpu_only")
    )
    if has_override:
        hw = apply_hardware_overrides(
            hw,
            gpu_vram_gib=args.gpu_vram,
            gpu_bw_gbps=args.gpu_bw,
            gpu_name=args.gpu_name,
            ram_gib=args.ram,
            ram_bw_gbps=args.ram_bw,
            cpu_cores=args.cpu_cores,
            cpu_only=args.cpu_only,
        )
    return hw


def _render_hardware(hw: HardwareInfo) -> None:
    cfg = load_config()
    tbl = Table(box=box.ROUNDED, show_header=False, expand=True, border_style="#ff7fa8")
    tbl.add_column("Component", style="bold #ffaec9", width=18)
    tbl.add_column("Details")

    flags = ", ".join([f for f, ok in (("AVX2", hw.cpu.avx2), ("AVX-512", hw.cpu.avx512)) if ok]) or "standard"
    tbl.add_row(
        "CPU",
        f"{hw.cpu.name} ({hw.cpu.physical_cores} phys. cores / {hw.cpu.logical_cores} threads, {flags})",
    )
    ram_used = max(0.0, hw.ram.total_gib - hw.ram.available_gib)
    ram_pct = (ram_used / hw.ram.total_gib * 100.0) if hw.ram.total_gib > 0 else 0.0
    ram_line = Text()
    ram_line.append_text(_bar(ram_pct, 10, "#38bdf8"))
    ram_line.append(
        f"  {hw.ram.available_gib:.1f} / {hw.ram.total_gib:.1f} GiB free"
        f" ({hw.ram.ddr_generation or 'RAM'}, {hw.ram.speed_mt_s or '?'} MT/s, ~{hw.ram.bandwidth_gbps:.1f} GB/s)"
    )
    tbl.add_row("RAM", ram_line)
    if hw.ram.layout_note:
        tbl.add_row("", f"[yellow]• {hw.ram.layout_note}[/yellow]")

    if hw.gpus:
        for g in hw.gpus:
            gpu_pct = (g.vram_used_gib / g.vram_total_gib * 100.0) if g.vram_total_gib > 0 else 0.0
            bw_s = f"{'~' if g.bandwidth_estimated else ''}{g.bandwidth_gbps:.0f} GB/s"
            extra = [bw_s]
            if g.compute_capability:
                extra.append(f"CUDA {g.compute_capability}")
            if g.pcie_gen and g.pcie_width:
                extra.append(f"PCIe {g.pcie_gen}.0 x{g.pcie_width}")
            if g.temp_c is not None:
                extra.append(f"{g.temp_c}°C")
            if g.utilization_pct is not None:
                extra.append(f"{g.utilization_pct}% util")
            extra.append("FA ON" if g.supports_flash_attn else "FA OFF")
            if g.source_tool:
                extra.append(g.source_tool)
            gpu_line = Text()
            gpu_line.append_text(_bar(gpu_pct, 10, "#ff7fa8"))
            gpu_line.append(
                f"  {g.name} — {g.vram_free_gib:.2f} / {g.vram_total_gib:.2f} GiB free ({', '.join(extra)})"
            )
            tbl.add_row(f"GPU {g.index}", gpu_line)
            for note in g.notes:
                tbl.add_row("", f"[dim]• {note}[/dim]")
    else:
        tbl.add_row("GPU", "[yellow]No dedicated GPU detected (CPU-only mode)[/yellow]")

    disk_style = "yellow" if hw.disk.free_gib < 25 else "green"
    tbl.add_row("Storage", f"[{disk_style}]{hw.disk.free_gib:.1f} GiB free[/{disk_style}] / {hw.disk.total_gib:.1f} GiB on {hw.disk.path}")

    found_rt = [
        name
        for name, path in (
            ("ollama", hw.runtimes.ollama_path),
            ("llama-cli", hw.runtimes.llama_cli_path),
            ("llama-server", hw.runtimes.llama_server_path),
            ("llama-bench", hw.runtimes.llama_bench_path),
            ("lmstudio", hw.runtimes.lmstudio_path),
            ("atomic-chat", hw.runtimes.atomic_chat_path),
            ("unsloth", hw.runtimes.unsloth_path),
            ("herdr", hw.runtimes.herdr_path),
            ("jan", hw.runtimes.jan_path),
            ("koboldcpp", hw.runtimes.koboldcpp_path),
        )
        if path
    ]
    cal_str = f"  |  Calibration: ×{cfg.calibration_factor:.2f}" if abs(cfg.calibration_factor - 1.0) >= 0.01 else ""
    tbl.add_row(
        "Runtimes",
        (f"[green]{', '.join(found_rt)}[/green]" if found_rt else "[dim]None in PATH (commands still generated)[/dim]")
        + f"{cal_str}  |  Reserve: {cfg.vram_reserve_gib:.2f} GiB VRAM",
    )
    console.print(Panel(tbl, title=f"[bold #ffaec9]What The LLM v{__version__}[/bold #ffaec9] [dim]• {hw.os_name} {hw.os_version}[/dim]", border_style="#ff7fa8", padding=(0, 0)))


def _render_proposals(proposals: list[dict[str, Any]]) -> None:
    if not proposals:
        return
    cards: list[Panel] = []
    for pr in proposals:
        f = pr["fit"]
        tier_label, tier_style = _TIER_STYLE[f["fit_tier"]]
        ctx_k = f"{f['ctx_size'] // 1024}k" if f["ctx_size"] >= 1024 else str(f["ctx_size"])
        body = (
            f"[bold]{f['model']['name']}[/bold]\n"
            f"[#ffaec9]{f['quant']['name']}[/#ffaec9] • {ctx_k} ctx • KV {f['kv_cache_type']}\n"
            f"[{tier_style}]{tier_label}[/{tier_style}] ({_placement_text(f['n_gpu_layers'], f['total_layers'], f['n_cpu_moe'])})\n"
            f"[bold green]{f['speed']['decode_tps_low']:.0f}–{f['speed']['decode_tps_high']:.0f} tok/s est.[/bold green] • {f['memory']['gpu_total_gib']:.1f}G VRAM • ★ {f['score']:.0f}"
        )
        cards.append(Panel(body, title=f"[bold #ff7fa8]{pr['label']}[/bold #ff7fa8]", border_style="dim", expand=True))
    console.print(Columns(cards, equal=True, expand=True))


def _render_recommendations_table(results: list[FitResult], use_total_vram: bool) -> None:
    budget_note = "total VRAM" if use_total_vram else "current free VRAM"
    table = Table(
        title=f"[bold green]Ranked Local LLMs[/bold green] [dim](budget: {budget_note})[/dim]",
        box=box.ROUNDED,
        expand=True,
    )
    table.add_column("Model", style="bold")
    table.add_column("Quant", justify="center")
    table.add_column("Ctx/KV", justify="center")
    table.add_column("GPU", justify="center")
    table.add_column("VRAM", justify="right")
    table.add_column("RAM", justify="right")
    table.add_column("Tok/s (est.)", justify="right")
    table.add_column("Speed", justify="left")
    table.add_column("Mode", justify="center")
    table.add_column("★", justify="right", style="bold")

    max_tps = max((r.speed.decode_tps for r in results), default=10.0) or 10.0
    for r in results:
        tier_label, tier_style = _TIER_STYLE[r.fit_tier]
        tps_txt = r.speed.range_text() if r.fit_tier != "too_large" else "[red]<1[/red]"
        ctx_k = f"{r.ctx_size // 1024}k" if r.ctx_size >= 1024 else str(r.ctx_size)
        vram_txt = f"{r.memory.gpu_total_gib:.1f}G" if r.n_gpu_layers > 0 else "—"
        ram_txt = f"{r.memory.ram_total_gib:.1f}G" if r.memory.ram_total_gib > 0.05 else "—"
        tag = " [dim](MoE)[/dim]" if (r.model.is_moe and "moe" not in r.model.name.lower()) else ""
        pct = min(100.0, (r.speed.decode_tps / max_tps) * 100.0)
        trust = provenance.of(r.model)
        table.add_row(
            f"{r.model.name}{tag}\n[dim]{r.model.id}[/dim]" + (f"\n[dim]{provenance.short(trust)}[/dim]" if trust else ""),
            r.quant.name,
            f"{ctx_k}/{r.kv_cache_type}",
            f"{r.n_gpu_layers}/{r.total_layers}" + (f"\n[dim]{r.n_cpu_moe} MoE→RAM[/dim]" if r.n_cpu_moe else ""),
            vram_txt,
            ram_txt,
            tps_txt,
            _bar(pct, 8, "#ff7fa8"),
            Text(tier_label, style=tier_style),
            f"{r.score:.0f}",
        )
    console.print(table)
    console.print("[dim]Speeds are estimates from memory bandwidth, not measurements. To measure yours: wtl verify[/dim]")


def _render_memory_bar(fit: FitResult) -> Text:
    m = fit.memory
    budget = max(fit.vram_budget_gib, m.gpu_total_gib, 0.1)
    width = 48
    segs = [
        (m.gpu_weights_gib, "#ff7fa8", "Weights"),
        (m.gpu_kv_gib, "#38bdf8", "KV"),
        (m.mmproj_gib if fit.n_gpu_layers > 0 else 0.0, "#f472b6", "MMProj"),
        (m.compute_buffer_gib if fit.n_gpu_layers > 0 else 0.0, "#a78bfa", "Compute"),
        (m.runtime_overhead_gib, "#f59e0b", "Overhead"),
    ]
    bar = Text()
    used_chars = 0
    for val, color, _ in segs:
        n = int(round((val / budget) * width)) if val > 0 else 0
        if n > 0:
            bar.append("█" * n, style=color)
            used_chars += n
    free_chars = max(0, width - used_chars)
    bar.append("░" * free_chars, style="green")
    bar.append(f"  {fit.vram_utilization_pct:.0f}%", style="bold")
    return bar


def _render_fit_detail(fit: FitResult, engine_filter: str = "all") -> None:
    tier_label, tier_style = _TIER_STYLE[fit.fit_tier]
    mem = fit.memory
    sp = fit.speed

    summary = Table(box=box.SIMPLE, show_header=False, expand=True)
    summary.add_column("K", style="bold #ffaec9", width=22)
    summary.add_column("V")
    summary.add_row("Model", f"[bold]{fit.model.name}[/bold] ({fit.model.params_b:.2f}B params, {fit.model.attention_type.upper()})")
    if fit.model.is_moe:
        summary.add_row("MoE routing", f"{fit.model.eff_active_params_b:.1f}B active/token ({fit.model.n_active_experts}/{fit.model.n_experts} experts)")
    summary.add_row("Status", Text(tier_label, style=tier_style))
    summary.add_row("Quantization", f"{fit.quant.name} ({fit.quant.bpw:.2f} real bpw) — {fit.quant.description}")
    max_ctx_str = f" | Max 100%-GPU ctx: [bold]{fit.max_gpu_ctx // 1024}k[/bold]" if fit.max_gpu_ctx else ""
    summary.add_row(
        "Context & KV",
        f"{fit.ctx_size} tokens{max_ctx_str} | KV: {fit.kv_cache_type} ({mem.bytes_per_token_kv / 1024:.1f} KiB/tok) | Flash Attn: {'ON' if fit.flash_attn else 'OFF'}",
    )
    if fit.sampling:
        sm = fit.sampling
        pres = f" | pres_pen: {sm['presence_penalty']}" if sm.get("presence_penalty", 0) > 0 else ""
        summary.add_row(
            "Sampling",
            f"temp: [bold]{sm['temperature']}[/bold] | top_p: {sm['top_p']} | top_k: {sm['top_k']} | "
            f"min_p: {sm['min_p']} | rep_pen: {sm['repeat_penalty']}{pres}\n[dim]{sm.get('note', '')}[/dim]",
        )
    summary.add_row("VRAM Map", _render_memory_bar(fit))
    mm_txt = f" + [#f472b6]MMProj {mem.mmproj_gib:.2f}G[/#f472b6]" if mem.mmproj_gib > 0 else ""
    slots = f"{fit.n_parallel} slot{'s' if fit.n_parallel > 1 else ''}"
    summary.add_row(
        "Memory",
        f"[#ff7fa8]1. Weights {mem.weights_gib:.2f}G[/#ff7fa8]{mm_txt}\n[#38bdf8]2. KV cache {mem.kv_cache_gib:.2f}G ({slots})[/#38bdf8]\n"
        f"[#a78bfa]3. Compute buffers {mem.compute_buffer_gib:.2f}G[/#a78bfa]\n"
        f"[#f59e0b]4. Overhead: runtime {mem.runtime_overhead_gib:.2f}G"
        + (f", system, screen and reserve {max(0.0, fit.card_vram_gib - fit.vram_budget_gib):.2f}G" if fit.card_vram_gib and fit.n_gpu_layers else "")
        + f"[/#f59e0b]\nModel total [bold]{mem.total_gib:.2f} GiB[/bold]",
    )
    if fit.n_gpu_layers:
        headroom = fit.vram_budget_gib - mem.gpu_total_gib
        little = "  [yellow]little: 0.5 GiB or more is advised[/yellow]" if headroom < 0.5 else ""
        summary.add_row("Headroom", f"{max(0.0, headroom):.2f} GiB of graphics memory left{little}")
    summary.add_row(
        "Placement",
        f"GPU: {mem.gpu_total_gib:.2f} / {fit.vram_budget_gib:.2f} GiB ({_placement_text(fit.n_gpu_layers, fit.total_layers, fit.n_cpu_moe)} layers)  |  "
        f"RAM: {mem.ram_total_gib:.2f} / {fit.ram_budget_gib:.1f} GiB",
    )
    if trust := provenance.of(fit.model):
        summary.add_row("Publisher", provenance.describe(trust))
    summary.add_row(
        "Estimated speed",
        f"Decode: [bold green]{sp.range_text()} tok/s[/bold green] | "
        f"Prefill: ~{sp.prefill_tps:.0f} tok/s (very rough) | Bottleneck: {sp.bottleneck} "
        f"(eff. {sp.effective_gpu_bw_gbps:.0f} GB/s GPU, {sp.effective_ram_bw_gbps:.1f} GB/s RAM)",
    )
    traits = [t for t, on in (
        ("tool calls", fit.model.supports_tools), ("thinking", fit.model.supports_thinking),
        ("vision", fit.model.mmproj_gib > 0), ("MTP head", fit.model.has_mtp),
    ) if on]
    if traits or fit.model.license:
        summary.add_row("Capabilities", ", ".join(traits) + (f"  [dim]license: {fit.model.license}[/dim]" if fit.model.license else ""))
    if fit.model.notes:
        summary.add_row("Source", f"[dim]{fit.model.notes}[/dim]")
    console.print(Panel(summary, title=f"[bold cyan]Detailed Analysis: {fit.model.id}[/bold cyan]", border_style="cyan"))

    if fit.warnings:
        warn_text = "\n".join(f"• {w}" for w in fit.warnings)
        console.print(Panel(warn_text, title="[bold yellow]Warnings & Tips[/bold yellow]", border_style="yellow"))

    for key, rec in fit.recommendations.items():
        if engine_filter != "all" and engine_filter != key:
            continue
        body = f"[bold green]{rec.command}[/bold green]"
        if rec.extra_config:
            body += f"\n\n[dim]{rec.extra_config}[/dim]"
        if rec.notes:
            body += "\n\n" + "\n".join(f"[italic]• {n}[/italic]" for n in rec.notes)
        console.print(Panel(body, title=f"[bold]{rec.engine} Configuration[/bold]", border_style="green"))


def _render_harnesses_table(recs: list[Any], title: str) -> None:
    tbl = Table(title=title, box=box.ROUNDED, expand=True)
    tbl.add_column("ID", style="bold")
    tbl.add_column("Harness")
    tbl.add_column("Category", justify="center")
    tbl.add_column("Installed", justify="center")
    tbl.add_column("★", justify="right", style="bold")
    tbl.add_column("Setup command")
    for r in recs:
        inst = Text("YES", style="bold green") if r.installed else Text("no", style="dim")
        tbl.add_row(r.harness.id, r.harness.name, r.harness.category, inst, f"{r.score:.0f}", r.setup_cmd)
    console.print(tbl)


def _cmd_scan(args: argparse.Namespace) -> int:
    hw = _resolve_hw(args, progressive=True)
    if args.json:
        _print_json(hw.to_dict())
        return 0
    _render_hardware(hw)
    return 0


def _cmd_recommend(args: argparse.Namespace) -> int:
    import time

    cfg = load_config()
    hw = _resolve_hw(args, progressive=True)
    if not args.json:
        t0 = time.perf_counter()
        refreshed = maybe_auto_sync(cfg.auto_sync_hf, cfg.hf_cache_ttl_hours, cfg.registry_url)
        hf_stat = get_hf_cache_status(cfg.hf_cache_ttl_hours)
        n_total = len(get_all_models())
        tag = "updated live!" if refreshed else (f"{hf_stat.get('source') or 'cache'}, {hf_stat.get('age_hours')}h old" if hf_stat["exists"] else "built-in")
        console.print(f"  [bold green]✓[/bold green] [dim][6/6][/dim] [bold]{'Model Registry':15s}[/bold] {n_total} models ready ({tag}) [dim]({int((time.perf_counter() - t0) * 1000)} ms)[/dim]\n")
    else:
        maybe_auto_sync(cfg.auto_sync_hf, cfg.hf_cache_ttl_hours, cfg.registry_url)
    use_total_vram = _budget(args, cfg)
    use_total_ram = True if args.total_ram else None
    vram_res = cfg.vram_reserve_gib if args.vram_reserve is None else args.vram_reserve
    ram_res = cfg.ram_reserve_gib if args.ram_reserve is None else args.ram_reserve
    slots = cfg.n_parallel if args.parallel is None else args.parallel

    hw, results = analyze_catalog(
        hw=hw,
        use_case=args.use_case,
        ctx_size=args.ctx,
        quant_name=args.quant,
        kv_cache_type=args.kv,
        priority=args.priority,
        use_total_vram=use_total_vram,
        use_total_ram=use_total_ram,
        vram_reserve_gib=vram_res,
        ram_reserve_gib=ram_res,
        n_parallel=slots,
        include_too_large=args.all,
        limit=args.limit,
        config=cfg,
    )
    proposals = build_proposals(
        hw=hw,
        results=results,
        ctx_size=args.ctx,
        use_total_vram=bool(use_total_vram),
        vram_reserve_gib=vram_res,
        ram_reserve_gib=ram_res,
        n_parallel=slots,
        calibration_factor=cfg.calibration_factor,
    )
    if args.json:
        _print_json({
            "hardware": hw.to_dict(),
            "config": cfg.to_dict(),
            "proposals": proposals,
            "recommendations": [r.to_dict() for r in results],
        })
        return 0

    _render_hardware(hw)
    if not results:
        console.print("[yellow]No models fit in available memory with these filters.[/yellow]")
        return 0
    _render_proposals(proposals)
    _render_recommendations_table(results, bool(use_total_vram))
    top = results[0]
    console.print(
        f"\n[dim]Next: [bold]wtl check {top.model.id}{' --total-vram' if use_total_vram else ''}[/bold]  |  "
        f"[bold]wtl apps[/bold] (LM Studio, Atomic Chat, Herdr...)  |  "
        f"[bold]wtl web[/bold] (Sakura dashboard)[/dim]"
    )
    if line := reminder():
        console.print(f"[yellow]{line}[/yellow]")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    cfg = load_config()
    hw = _resolve_hw(args)
    engine = args.engine or cfg.default_engine
    harness_choice = args.harness or cfg.default_harness
    use_total_vram = _budget(args, cfg)
    hw, fit = analyze_model(
        model_id=args.model,
        hw=hw,
        ctx_size=args.ctx,
        quant_name=args.quant,
        kv_cache_type=args.kv,
        priority=args.priority,
        use_total_vram=use_total_vram,
        use_total_ram=True if args.total_ram else None,
        vram_reserve_gib=args.vram_reserve,
        ram_reserve_gib=args.ram_reserve,
        n_parallel=args.parallel,
        config=cfg,
        online=not args.offline,
        include_vision=not args.no_vision,
    )
    use_case = fit.model.use_cases[0] if fit.model.use_cases else "all"
    h_recs = recommend_harnesses(
        hw=hw,
        use_case=use_case,
        engine=engine,
        fit=fit,
        selected_harness=harness_choice,
        ollama_host=cfg.ollama_host,
        limit=3,
    )
    if args.json:
        _print_json({
            "hardware": hw.to_dict(),
            "fit": fit.to_dict(),
            "harnesses": [h.to_dict() for h in h_recs],
        })
        return 0
    _render_hardware(hw)
    _render_fit_detail(fit, engine_filter=engine)
    if h_recs:
        _render_harnesses_table(
            h_recs,
            f"[bold #ff7fa8]Recommended AI Harness{' (selected: ' + harness_choice + ')' if harness_choice != 'auto' else ''}[/bold #ff7fa8]",
        )
    console.print(f"[dim]Every setting for your app and harness: [bold]wtl tune {args.model} --harness {h_recs[0].harness.id if h_recs else 'opencode'}[/bold][/dim]")
    return 0


def _cmd_apps(args: argparse.Namespace) -> int:
    cfg = load_config()
    hw = _resolve_hw(args)
    action = args.action
    use_case = args.use_case or cfg.default_use_case
    selected = args.app_id or cfg.default_app

    if action == "use":
        if not args.app_id:
            raise UsageError("Usage: wtl apps use <id|auto>")
        val = coerce_config_value("default_app", args.app_id)
        cfg.default_app = val
        p = save_config(cfg)
        if args.json:
            _print_json({"default_app": val, "path": str(p)})
            return 0
        console.print(f"[green]Default launcher app set to:[/green] [bold]{val}[/bold] [dim]({p})[/dim]")
        return 0

    recs = recommend_apps(
        hw=hw,
        use_case="all" if action == "list" else use_case,
        selected_app=args.app_id if action == "setup" else (selected if action == "recommend" and selected != "auto" else None),
        limit=None if action == "list" else args.limit,
    )
    if args.json:
        _print_json({"apps": [r.to_dict() for r in recs], "default_app": cfg.default_app})
        return 0

    if action == "setup" and recs:
        r = recs[0]
        a = r.app
        strengths = "\n".join(f"• {s}" for s in a.strengths)
        body = (
            f"[bold]{a.name}[/bold] ({a.category}) — {a.summary}\n\n"
            f"Status:    {'[bold green]INSTALLED[/bold green] (' + (r.installed_path or '') + ')' if r.installed else '[dim]Not installed[/dim]'}\n"
            f"Install:   [cyan]{a.install_cmd}[/cyan]\n"
            f"Local API: {a.local_api or 'N/A (orchestrator)'}\n"
            f"Best for:  {a.best_for}\n"
            f"Fit note:  {r.fit_note}\n"
            f"Website:   {a.homepage}\n\n"
            f"{strengths}\n\n[dim]{r.launch_hint}[/dim]"
        )
        console.print(Panel(body, title=f"[bold #ff7fa8]Launcher App: {a.id}[/bold #ff7fa8]", border_style="#ff7fa8"))
        return 0

    tbl = Table(
        title=f"[bold #ff7fa8]Recommended Local AI Apps & Orchestrators[/bold #ff7fa8] [dim](use_case={use_case}, default={cfg.default_app})[/dim]",
        box=box.ROUNDED,
        expand=True,
    )
    tbl.add_column("ID", style="bold")
    tbl.add_column("App")
    tbl.add_column("Type", justify="center")
    tbl.add_column("Installed", justify="center")
    tbl.add_column("★", justify="right", style="bold")
    tbl.add_column("Why it fits your PC")
    for r in recs:
        inst = Text("YES", style="bold green") if r.installed else Text("no", style="dim")
        tbl.add_row(r.app.id, r.app.name, r.app.category, inst, f"{r.score:.0f}", r.fit_note)
    console.print(tbl)
    console.print("[dim]Details: [bold]wtl apps setup atomic-chat[/bold]  |  Pick default: [bold]wtl apps use lmstudio[/bold][/dim]")
    return 0


def _cmd_harness(args: argparse.Namespace) -> int:
    cfg = load_config()
    hw = _resolve_hw(args)
    action = args.action
    engine = args.engine or cfg.default_engine
    use_case = args.use_case or cfg.default_use_case
    selected = args.harness_id or cfg.default_harness

    if action == "use":
        if not args.harness_id:
            raise UsageError("Usage: wtl harness use <id|auto>")
        val = coerce_config_value("default_harness", args.harness_id)
        cfg.default_harness = val
        p = save_config(cfg)
        if args.json:
            _print_json({"default_harness": val, "path": str(p)})
            return 0
        console.print(f"[green]Default AI harness set to:[/green] [bold]{val}[/bold] [dim]({p})[/dim]")
        return 0

    fit = None
    if args.model:
        _, fit = analyze_model(args.model, hw=hw, config=cfg, online=True)

    if action == "list":
        recs = recommend_harnesses(hw=hw, use_case="all", engine=engine, fit=fit, ollama_host=cfg.ollama_host)
    elif action == "setup":
        if not args.harness_id:
            raise UsageError("Usage: wtl harness setup <harness_id> [--model <model>]")
        recs = recommend_harnesses(
            hw=hw,
            use_case=use_case,
            engine=engine,
            fit=fit,
            selected_harness=args.harness_id,
            ollama_host=cfg.ollama_host,
        )
    else:
        recs = recommend_harnesses(
            hw=hw,
            use_case=use_case,
            engine=engine,
            fit=fit,
            selected_harness=selected if selected != "auto" else None,
            ollama_host=cfg.ollama_host,
            limit=args.limit,
        )

    if args.json:
        _print_json({"harnesses": [r.to_dict() for r in recs], "default_harness": cfg.default_harness})
        return 0

    if action == "setup" and recs:
        r = recs[0]
        body = (
            f"[bold]{r.harness.name}[/bold] — {r.harness.summary}\n"
            f"Install: [cyan]{r.harness.install_cmd}[/cyan]\n"
            f"Run:     [bold green]{r.setup_cmd}[/bold green]\n"
        )
        if r.env_hint:
            body += f"Env:     [dim]{r.env_hint}[/dim]\n"
        body += f"Site:    {r.harness.homepage}\n\n" + "\n".join(f"[italic]• {n}[/italic]" for n in r.notes)
        console.print(Panel(body, title=f"[bold #ff7fa8]Harness Setup: {r.harness.id}[/bold #ff7fa8]", border_style="#ff7fa8"))
        return 0

    _render_harnesses_table(
        recs,
        f"[bold #ff7fa8]AI Harnesses[/bold #ff7fa8] [dim](use_case={use_case}, default={cfg.default_harness})[/dim]",
    )
    console.print(
        "[dim]Pick your own: [bold]wtl harness use opencode[/bold]  |  Details: [bold]wtl harness setup aider --model qwen3-4b[/bold][/dim]"
    )
    return 0


def _cmd_inspect_gguf(args: argparse.Namespace) -> int:
    cfg = load_config()
    hw = _resolve_hw(args)
    engine = args.engine or cfg.default_engine
    hw, fit = analyze_gguf(
        gguf_path=args.path,
        hw=hw,
        ctx_size=args.ctx,
        kv_cache_type=args.kv,
        use_total_vram=True if args.total_vram else None,
        use_total_ram=True if args.total_ram else None,
        vram_reserve_gib=args.vram_reserve,
        ram_reserve_gib=args.ram_reserve,
        n_parallel=args.parallel,
        config=cfg,
    )
    if args.json:
        _print_json({"hardware": hw.to_dict(), "fit": fit.to_dict()})
        return 0
    _render_hardware(hw)
    _render_fit_detail(fit, engine_filter=engine)
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    cfg = load_config()
    hw = _resolve_hw(args)
    use_total_vram = True if args.total_vram else cfg.use_total_vram
    matrix = compare_matrix(
        model_id=args.model,
        hw=hw,
        ctx_size=args.ctx or cfg.default_ctx,
        use_total_vram=use_total_vram,
        vram_reserve_gib=cfg.vram_reserve_gib if args.vram_reserve is None else args.vram_reserve,
        ram_reserve_gib=cfg.ram_reserve_gib if args.ram_reserve is None else args.ram_reserve,
        n_parallel=cfg.n_parallel if args.parallel is None else args.parallel,
        calibration_factor=cfg.calibration_factor,
        online=not args.offline,
        include_vision=not args.no_vision,
    )
    if args.json:
        _print_json({"hardware": hw.to_dict(), **matrix})
        return 0

    _render_hardware(hw)
    table = Table(
        title=f"[bold cyan]Quantization × KV Cache Matrix — {matrix['model']['name']} (ctx={matrix['ctx_size']})[/bold cyan]",
        box=box.ROUNDED,
        expand=True,
    )
    table.add_column("Quant")
    table.add_column("KV", justify="center")
    table.add_column("Weights", justify="right")
    table.add_column("KV GiB", justify="right")
    table.add_column("GPU", justify="center")
    table.add_column("VRAM", justify="right")
    table.add_column("Tok/s", justify="right")
    table.add_column("Status", justify="center")
    for r in matrix["cells"]:
        label, style = _TIER_STYLE[r["fit_tier"]]
        table.add_row(
            r["quant"]["name"],
            r["kv_cache_type"],
            f"{r['memory']['weights_gib']:.2f}",
            f"{r['memory']['kv_cache_gib']:.2f}",
            f"{r['n_gpu_layers']}/{r['total_layers']}",
            f"{r['memory']['gpu_total_gib']:.2f}" if r["n_gpu_layers"] > 0 else "—",
            f"{r['speed']['decode_tps']:.1f}",
            Text(label, style=style),
        )
    console.print(table)
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config()
    hw = _resolve_hw(args)
    use_total_vram = _budget(args, cfg)
    _, fit = analyze_model(
        model_id=args.model,
        hw=hw,
        ctx_size=args.ctx,
        quant_name=args.quant,
        kv_cache_type=args.kv,
        use_total_vram=use_total_vram,
        n_parallel=args.parallel,
        vram_reserve_gib=args.vram_reserve,
        ram_reserve_gib=args.ram_reserve,
        config=cfg,
        online=not args.offline,
        include_vision=not args.no_vision,
    )
    plan = build_launch_plan(hw, fit, preferred_engine=args.engine or cfg.default_engine)
    if args.json:  # Machine-readable plan only: the caller decides whether to start it.
        _print_json({"plan": plan.to_dict(), "fit": fit.to_dict()})
        return 0
    body = (
        f"Model:   [bold]{fit.model.name}[/bold] ({fit.quant.name}, ctx={fit.ctx_size}, {_placement_text(fit.n_gpu_layers, fit.total_layers, fit.n_cpu_moe)} GPU)\n"
        f"Engine:  [bold #ffaec9]{plan.engine}[/bold #ffaec9]\n"
        f"Command: [bold green]{plan.command}[/bold green]\n\n"
        + "\n".join(f"[dim]• {n}[/dim]" for n in plan.notes)
    )
    console.print(Panel(body, title="[bold #ff7fa8]Direct Launch Plan[/bold #ff7fa8]", border_style="#ff7fa8"))
    if args.dry_run or not plan.can_execute:
        return 0
    return execute_launch_plan(plan)


def _cmd_vs(args: argparse.Namespace) -> int:
    cfg = load_config()
    hw = _resolve_hw(args)
    use_total_vram = _budget(args, cfg)
    source = {"online": not args.offline, "include_vision": not args.no_vision}
    _, fa = analyze_model(args.model_a, hw=hw, ctx_size=args.ctx, use_total_vram=use_total_vram, config=cfg, **source)
    _, fb = analyze_model(args.model_b, hw=hw, ctx_size=args.ctx, use_total_vram=use_total_vram, config=cfg, **source)
    if args.json:
        _print_json({"hardware": hw.to_dict(), "model_a": fa.to_dict(), "model_b": fb.to_dict()})
        return 0
    _render_hardware(hw)
    tbl = Table(
        title=f"[bold #ff7fa8]{fa.model.name}  VS  {fb.model.name}[/bold #ff7fa8]",
        box=box.ROUNDED,
        expand=True,
    )
    tbl.add_column("Metric", style="bold")
    tbl.add_column(fa.model.name, justify="right")
    tbl.add_column(fb.model.name, justify="right")
    rows = [
        ("Params (active)", f"{fa.model.params_b:.1f}B ({fa.model.eff_active_params_b:.1f}B)", f"{fb.model.params_b:.1f}B ({fb.model.eff_active_params_b:.1f}B)"),
        ("Quant / bpw", f"{fa.quant.name} ({fa.quant.bpw:.2f})", f"{fb.quant.name} ({fb.quant.bpw:.2f})"),
        ("Fit tier", _TIER_STYLE[fa.fit_tier][0], _TIER_STYLE[fb.fit_tier][0]),
        ("GPU layers", _placement_text(fa.n_gpu_layers, fa.total_layers, fa.n_cpu_moe), _placement_text(fb.n_gpu_layers, fb.total_layers, fb.n_cpu_moe)),
        ("VRAM used", f"{fa.memory.gpu_total_gib:.2f} GiB", f"{fb.memory.gpu_total_gib:.2f} GiB"),
        ("MMProj (vision)", f"{fa.memory.mmproj_gib:.2f} GiB", f"{fb.memory.mmproj_gib:.2f} GiB"),
        ("Context / MaxGPU", f"{fa.ctx_size // 1024}k / {(fa.max_gpu_ctx or 0) // 1024}k", f"{fb.ctx_size // 1024}k / {(fb.max_gpu_ctx or 0) // 1024}k"),
        ("KV cache", f"{fa.kv_cache_type} ({fa.memory.kv_cache_gib:.2f} GiB)", f"{fb.kv_cache_type} ({fb.memory.kv_cache_gib:.2f} GiB)"),
        ("Decode speed (est.)", f"{fa.speed.range_text()} tok/s", f"{fb.speed.range_text()} tok/s"),
        ("Publisher", *(provenance.short(p) if (p := provenance.of(f.model)) else "—" for f in (fa, fb))),
        ("Prefill speed (very rough)", f"~{fa.speed.prefill_tps:.0f} tok/s", f"~{fb.speed.prefill_tps:.0f} tok/s"),
        ("Temperature", str((fa.sampling or {}).get("temperature", "—")), str((fb.sampling or {}).get("temperature", "—"))),
        ("Composite score", f"{fa.score:.0f} / 100", f"{fb.score:.0f} / 100"),
    ]
    for metric, va, vb in rows:
        tbl.add_row(metric, va, vb)
    console.print(tbl)
    winner = fa if fa.score >= fb.score else fb
    console.print(f"[bold green]Winner for this PC:[/bold green] [bold]{winner.model.name}[/bold] (score {winner.score:.0f} vs {min(fa.score, fb.score):.0f})")
    return 0


def _cmd_media(args: argparse.Namespace) -> int:
    cfg = load_config()
    hw = _resolve_hw(args)
    use_total_vram = True if args.total_vram else cfg.use_total_vram
    results = analyze_media_models(
        hw=hw,
        category=args.category,
        use_total_vram=use_total_vram,
        vram_reserve_gib=cfg.vram_reserve_gib if args.vram_reserve is None else args.vram_reserve,
        ram_reserve_gib=cfg.ram_reserve_gib if args.ram_reserve is None else args.ram_reserve,
    )
    if args.json:
        _print_json({"hardware": hw.to_dict(), "media": [r.to_dict() for r in results]})
        return 0
    _render_hardware(hw)
    tbl = Table(
        title=f"[bold #ff7fa8]Local Image, Video, Audio & Embedding Models[/bold #ff7fa8] [dim](category={args.category})[/dim]",
        box=box.ROUNDED,
        expand=True,
    )
    tbl.add_column("Model", style="bold")
    tbl.add_column("Type", justify="center")
    tbl.add_column("Prec", justify="center")
    tbl.add_column("VRAM req.", justify="right")
    tbl.add_column("Status", justify="center")
    tbl.add_column("Tool / Est. speed")
    for r in results:
        lbl, style = _TIER_STYLE[r.fit_tier]
        tbl.add_row(
            r.model.name,
            r.model.category,
            r.model.precision,
            f"{r.model.vram_required_gib:.1f}G",
            Text(lbl, style=style),
            f"{r.model.recommended_tool}\n[dim]{r.estimated_speed}[/dim]",
        )
    console.print(tbl)
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    cfg = load_config()
    hw = _resolve_hw(args)
    engine = args.engine or cfg.default_engine
    slots = cfg.n_parallel if args.parallel is None else args.parallel
    _, fit = analyze_model(
        model_id=args.model,
        hw=hw,
        ctx_size=args.ctx,
        quant_name=args.quant,
        kv_cache_type=args.kv,
        priority=args.priority,
        use_total_vram=True if args.total_vram else None,
        vram_reserve_gib=args.vram_reserve,
        ram_reserve_gib=args.ram_reserve,
        n_parallel=slots,
        config=cfg,
        online=not args.offline,
        include_vision=not args.no_vision,
    )
    out_dir = Path(args.out)
    files = export_configs(fit, out_dir=out_dir, engine=engine, n_parallel=slots)
    if args.json:
        _print_json({"files": [str(f) for f in files], "fit": fit.to_dict()})
        return 0
    console.print(Panel(
        "\n".join(f"• [bold green]{f}[/bold green]" for f in files),
        title=f"[bold #ff7fa8]Exported Launchers: {fit.model.name} ({fit.quant.name})[/bold #ff7fa8]",
        border_style="green",
    ))
    return 0


def _cmd_config(args: argparse.Namespace) -> int:
    action = args.action
    if action == "path":
        if args.json:
            _print_json({"path": str(get_config_path())})
        else:
            print(get_config_path())
        return 0
    if action == "reset":
        p = reset_config()
        if args.json:
            _print_json({"path": str(p), "config": load_config().to_dict()})
            return 0
        console.print(f"[green]Configuration reset to defaults:[/green] {p}")
        return 0
    if action == "set":
        if not args.key or args.value is None:
            raise UsageError("Usage: wtl config set <key> <value>")
        cfg = load_config()
        val = coerce_config_value(args.key, args.value)
        setattr(cfg, args.key, val)
        p = save_config(cfg)
        if args.json:
            _print_json({"path": str(p), "key": args.key, "value": val})
            return 0
        console.print(f"[green]Updated:[/green] {args.key} = {val!r}  [dim]({p})[/dim]")
        return 0
    cfg = load_config()
    if args.json:
        _print_json({"path": str(get_config_path()), "config": cfg.to_dict()})
        return 0
    tbl = Table(title=f"[bold #ff7fa8]Configuration ({get_config_path()})[/bold #ff7fa8]", box=box.ROUNDED, show_header=True)
    tbl.add_column("Key", style="bold")
    tbl.add_column("Value")
    for k, v in cfg.to_dict().items():
        tbl.add_row(k, f"{len(v)} sample(s)" if k == "calibration_samples" else str(v))
    console.print(tbl)
    console.print("[dim]Update: wtl config set default_engine ollama | wtl config set default_harness opencode | wtl config reset[/dim]")
    return 0


def _cmd_add_model(args: argparse.Namespace) -> int:
    if args.from_gguf:
        spec = model_spec_from_gguf(args.from_gguf)
        if args.id:
            spec.id = args.id.strip().lower()
        if args.name:
            spec.name = args.name
        if args.ollama_tag:
            spec.ollama_tag = args.ollama_tag
        if args.hf_repo:
            spec.hf_gguf_repo = args.hf_repo
        if args.use_case:
            spec.use_cases = [u.strip() for u in args.use_case.split(",") if u.strip()]
    else:
        if not args.id or not args.params:
            raise UsageError("Provide --from-gguf <file>, or at least <id> --params <billions>.")
        spec = ModelSpec(
            id=args.id.strip().lower(),
            name=args.name or args.id,
            family=args.family or "custom",
            params_b=float(args.params),
            active_params_b=float(args.active_params) if args.active_params else None,
            is_moe=bool(args.active_params and args.active_params < args.params),
            n_layers=int(args.layers),
            n_kv_heads=int(args.kv_heads),
            head_dim=int(args.head_dim),
            n_embd=int(args.embd),
            max_ctx=int(args.max_ctx),
            recommended_ctx=min(int(args.max_ctx), 8192),
            use_cases=[u.strip() for u in (args.use_case or "general").split(",") if u.strip()],
            ollama_tag=args.ollama_tag,
            hf_gguf_repo=args.hf_repo,
            lmstudio_search=args.id.strip().lower(),
            quality_rank=float(args.quality_rank),
            notes="Custom user model",
        )
    path = add_custom_model(spec)
    if args.json:
        _print_json({"path": str(path), "model": spec.to_dict()})
        return 0
    console.print(f"[green]Model added:[/green] [bold]{spec.id}[/bold] ({spec.name}, {spec.params_b:.2f}B) -> {path}")
    return 0


def _cmd_remove_model(args: argparse.Namespace) -> int:
    removed = remove_custom_model(args.id)
    if args.json:
        _print_json({"id": args.id, "removed": removed})
        return 0 if removed else 1
    if removed:
        console.print(f"[green]Removed custom model:[/green] {args.id}")
        return 0
    console.print(f"[yellow]No custom model found with ID {args.id!r}.[/yellow]")
    return 1


def _cmd_sync(args: argparse.Namespace) -> int:
    cfg = load_config()
    source_used = "huggingface_live"
    if not args.live:
        console.print("[dim]Pulling daily multi-source registry (HF + OpenRouter + Ollama) from GitHub...[/dim]")
        try:
            models, path = sync_from_registry(registry_url=cfg.registry_url, timeout=6.0)
            source_used = "github_registry"
        except Exception as exc:
            console.print(f"[yellow]Registry unreachable ({exc}) — falling back to live Hugging Face API...[/yellow]")
            models, path = sync_huggingface_models(limit=args.limit, fetch_config=not args.fast)
    else:
        console.print("[dim]Syncing trending & recent GGUF LLMs live from Hugging Face Hub...[/dim]")
        models, path = sync_huggingface_models(limit=args.limit, fetch_config=not args.fast)
    if args.json:
        _print_json({"source": source_used, "cache_path": str(path), "count": len(models), "models": [m.to_dict() for m in models]})
        return 0
    tbl = Table(
        title=f"[bold #ff7fa8]Synced {len(models)} Live Hugging Face GGUF Models[/bold #ff7fa8]",
        box=box.ROUNDED,
        expand=True,
    )
    tbl.add_column("ID", style="bold")
    tbl.add_column("Name")
    tbl.add_column("Params", justify="right")
    tbl.add_column("Ctx", justify="right")
    tbl.add_column("Updated", justify="center")
    tbl.add_column("Downloads", justify="right")
    for m in models:
        p = f"{m.params_b:.1f}B ({m.eff_active_params_b:.1f}B)" if m.is_moe else f"{m.params_b:.1f}B"
        ctx_k = f"{m.max_ctx // 1024}k" if m.max_ctx >= 1024 else str(m.max_ctx)
        dl = f"{m.downloads / 1e6:.1f}M" if (m.downloads or 0) >= 1_000_000 else (f"{(m.downloads or 0) // 1000}k" if (m.downloads or 0) >= 1000 else str(m.downloads or 0))
        tbl.add_row(m.id, m.name, p, ctx_k, m.release_date or "?", dl)
    console.print(tbl)
    console.print(f"[green]Cached to:[/green] {path}  [dim](merged automatically into `wtl` & `wtl web`)[/dim]")
    return 0


def _cmd_research(args: argparse.Namespace) -> int:
    cfg = load_config()
    hw = _resolve_hw(args)
    use_total_vram = _budget(args, cfg)
    report = research_model(
        query=args.query,
        hw=hw,
        ctx_size=args.ctx,
        use_case=args.use_case,
        priority=args.priority or cfg.default_priority,  # type: ignore[arg-type]
        use_total_vram=use_total_vram,
        use_total_ram=True if args.total_ram else None,
        vram_reserve_gib=args.vram_reserve,
        ram_reserve_gib=args.ram_reserve,
        n_parallel=args.parallel,
        online=not args.offline,
        limit=args.limit,
        config=cfg,
    )
    if args.json:
        _print_json(report)
        return 0

    _render_hardware(hw)
    verdicts = report["verdicts"]
    if not verdicts:
        console.print(f"[yellow]No matching models found locally or on Hugging Face for {args.query!r}.[/yellow]")
        return 0

    tbl = Table(
        title=f"[bold #ff7fa8]Compatibility Research: {args.query!r}[/bold #ff7fa8] "
              f"[dim](local={report['local_count']}, hf={report['hf_count']})[/dim]",
        box=box.ROUNDED,
        expand=True,
    )
    tbl.add_column("Model", style="bold")
    tbl.add_column("Src", justify="center")
    tbl.add_column("Verdict", justify="center")
    tbl.add_column("Quant", justify="center")
    tbl.add_column("Ctx / MaxGPU", justify="center")
    tbl.add_column("Temp", justify="center")
    tbl.add_column("Tok/s", justify="right")
    tbl.add_column("VRAM", justify="right")

    for v in verdicts:
        f = v["fit"]
        tier_label, tier_style = _TIER_STYLE[f["fit_tier"]]
        ctx_k = f"{f['ctx_size'] // 1024}k" if f["ctx_size"] >= 1024 else str(f["ctx_size"])
        mg_k = f"{f['max_gpu_ctx'] // 1024}k" if f.get("max_gpu_ctx") else "—"
        temp = str(f["sampling"]["temperature"]) if f.get("sampling") else "—"
        vram_s = f"{f['memory']['gpu_total_gib']:.1f}G" if f["n_gpu_layers"] > 0 else "—"
        tbl.add_row(
            f"{f['model']['name']}\n[dim]{f['model']['id']}[/dim]",
            "[green]HF[/green]" if v["origin"] == "huggingface" else "[dim]local[/dim]",
            Text(v["verdict"], style=tier_style),
            f["quant"]["name"],
            f"{ctx_k} / {mg_k}",
            temp,
            f"{f['speed']['decode_tps']:.1f}",
            vram_s,
        )
    console.print(tbl)

    top = verdicts[0]
    tf = top["fit"]
    ts = tf.get("sampling") or {}
    console.print(
        Panel(
            f"[bold]{top['verdict']}[/bold] — {top['summary']}\n"
            f"Best config: [bold]{tf['model']['name']}[/bold] • [#ffaec9]{tf['quant']['name']}[/#ffaec9] • "
            f"ctx={tf['ctx_size']} (max 100%-GPU: {tf.get('max_gpu_ctx') or 0}) • KV={tf['kv_cache_type']} • "
            f"{_placement_text(tf['n_gpu_layers'], tf['total_layers'], tf['n_cpu_moe'])} GPU layers • [bold green]{tf['speed']['decode_tps_low']:.0f}–{tf['speed']['decode_tps_high']:.0f} tok/s est.[/bold green]\n"
            f"Sampling: temp=[bold]{ts.get('temperature')}[/bold], top_p={ts.get('top_p')}, top_k={ts.get('top_k')}, "
            f"min_p={ts.get('min_p')}, repeat_penalty={ts.get('repeat_penalty')}\n"
            f"[dim]{ts.get('note', '')}[/dim]\n\n"
            f"[bold green]{tf['recommendations']['llama.cpp']['command']}[/bold green]",
            title=f"[bold cyan]Top Verdict: {tf['model']['id']}[/bold cyan]",
            border_style="cyan",
        )
    )
    return 0


def _cmd_hf(args: argparse.Namespace) -> int:
    cfg = load_config()
    if parse_repo_ref(args.repo) is None and not args.repo.lower().endswith(".gguf"):
        found = [] if args.offline else suggest_repositories(args.repo, limit=args.limit)
        if args.json:
            _print_json({"query": args.repo, "repositories": found})
            return 0 if found else 1
        if not found:
            raise ValueError(f"No GGUF repository found on Hugging Face for {args.repo!r}.")
        console.print(f"[bold #ff7fa8]Hugging Face repositories matching {args.repo!r}[/bold #ff7fa8] [dim](most downloaded first)[/dim]")
        for repo in found:
            console.print(f"  [bold]wtl hf {repo}[/bold]", highlight=False)
        return 0

    hw = _resolve_hw(args)
    model, fits, best = analyze_repository(
        args.repo, hw=hw, ctx_size=args.ctx, kv_cache_type=args.kv, priority=args.priority,
        use_total_vram=_budget(args, cfg), use_total_ram=True if args.total_ram else None,
        vram_reserve_gib=args.vram_reserve, ram_reserve_gib=args.ram_reserve, n_parallel=args.parallel,
        config=cfg, online=not args.offline, include_vision=not args.no_vision,
    )
    if args.json:
        _print_json({
            "model": model.to_dict(),
            "recommended": best.quant.name if best else None,
            "files": [f.to_dict() for f in fits],
        })
        return 0

    traits = [t for t, on in (
        ("tool calls", model.supports_tools), ("thinking", model.supports_thinking),
        (f"vision (+{model.mmproj_gib:.2f} GiB)", model.mmproj_gib > 0), ("MTP head", model.has_mtp),
    ) if on]
    params = f"{model.params_b:.2f}B" + (f" ({model.eff_active_params_b:.2f}B active per token)" if model.eff_active_params_b < model.params_b * 0.98 else "")
    downloads = f"  |  {model.downloads:,} downloads/month" if model.downloads else ""
    console.print(Panel(
        f"[bold]{model.hf_gguf_repo or model.name}[/bold]\n"
        f"{params}  |  {model.family}, {model.n_layers} layers  |  up to {_ctx_text(model.max_ctx)} context{downloads}\n"
        f"Capabilities: {', '.join(traits) or 'text only'}\n"
        + (f"{provenance.describe(p)}\n" if (p := provenance.of(model)) else "")
        +
        f"[dim]{model.notes}[/dim]",
        title="[bold #ff7fa8]Hugging Face Model[/bold #ff7fa8]", border_style="#ff7fa8",
    ))
    shown = fits if args.all else [f for f in fits if f.fit_tier != "too_large"]
    hidden = len(fits) - len(shown)
    moe = any(f.n_cpu_moe for f in shown)
    wide = console.width >= 100
    tbl = Table(
        title=f"[bold green]Published files on this machine[/bold green] [dim](context {_ctx_text(fits[0].ctx_size)}, * = recommended)[/dim]",
        box=box.SIMPLE_HEAD, pad_edge=False,
    )
    tbl.add_column("  Quant", style="bold", no_wrap=True)
    for name in ("Size", "Bits", "Qual.", "GPU", *(["CPU MoE"] if moe else []), *(["VRAM"] if wide else []), "Tok/s est.", "GPU ctx"):
        tbl.add_column(name, justify="right", no_wrap=True)
    tbl.add_column("Mode", justify="center", no_wrap=True)
    for f in shown:
        label, style = _TIER_STYLE[f.fit_tier]
        chosen = best is not None and f.quant.name == best.quant.name
        tbl.add_row(
            f"[bold green]* {f.quant.name}[/bold green]" if chosen else f"  {f.quant.name}",
            f"{f.memory.weights_gib:.1f}G",
            f"{f.quant.bpw:.1f}",
            f"{f.quant.quality_score * 100:.0f}%",
            f"{f.n_gpu_layers}/{f.total_layers}",
            *([str(f.n_cpu_moe or "—")] if moe else []),
            *([f"{f.memory.gpu_total_gib:.1f}G" if f.n_gpu_layers else "—"] if wide else []),
            "—" if f.fit_tier == "too_large" else f.speed.range_text(),
            _ctx_text(f.max_gpu_ctx),
            Text(label, style=style),
        )
    if shown:
        console.print(tbl)
    if hidden:
        budget = "" if args.total_vram and args.total_ram else " with the memory that is free right now (--total-vram --total-ram: with every app closed)"
        console.print(f"[dim]{hidden} larger file(s) do not fit{budget}. Show them with --all.[/dim]")
    if best is None:
        console.print("[yellow]No published file fits in the memory of this machine.[/yellow]")
        return 0
    ref = f"{model.hf_gguf_repo}:{best.quant.name}" if model.hf_gguf_repo and "@" not in best.quant.name else args.repo
    console.print(f"[dim]Next: [bold]wtl tune {ref} --harness opencode[/bold] (all settings)  |  [bold]wtl run {ref}[/bold][/dim]")
    return 0


_GROUP_ORDER = ("Model", "Memory", "Speed", "Sampling", "Behavior", "Server", "Harness")


def _settings_table(settings: list[Any], title: str) -> Table:
    tbl = Table(title=title, box=box.ROUNDED, expand=True)
    tbl.add_column("Group", style="dim", no_wrap=True)
    tbl.add_column("Setting", style="bold", overflow="fold")
    tbl.add_column("Value", style="green", overflow="fold")
    tbl.add_column("Why")
    last = ""
    for item in sorted(settings, key=lambda x: _GROUP_ORDER.index(x.group)):
        tbl.add_row(item.group if item.group != last else "", item.name, item.value or "on", item.why)
        last = item.group
    return tbl


def _write_tuning_files(profile: Any, out: str) -> list[Path]:
    """Write every generated file; existing files are never overwritten silently."""
    target = Path(out)
    target.mkdir(parents=True, exist_ok=True)
    contents = {f.name: f.content for f in profile.files}
    if profile.commands and not any(name.startswith("start-") for name in contents):
        if sys.platform == "win32":
            contents["start-model.ps1"] = "\n".join(profile.commands) + "\n"
        else:
            contents["start-model.sh"] = "#!/usr/bin/env bash\n" + "\n".join(profile.commands) + "\n"
    if profile.env:
        contents["app-env.ps1"] = env_script(profile.env) + "\n"
        contents["app-env.sh"] = env_script(profile.env, "bash") + "\n"
    if profile.wiring and profile.wiring.env:
        contents["harness-env.ps1"] = env_script(profile.wiring.env) + "\n"
        contents["harness-env.sh"] = env_script(profile.wiring.env, "bash") + "\n"
    written: list[Path] = []
    for name, text in contents.items():
        path = target / name
        if path.exists() and path.read_text(encoding="utf-8", errors="replace") != text:
            backup = path.with_name(path.name + ".bak")
            backup.write_bytes(path.read_bytes())
        path.write_text(text, encoding="utf-8", newline="\n")
        written.append(path)
    return written


def _cmd_tune(args: argparse.Namespace) -> int:
    cfg = load_config()
    hw = _resolve_hw(args)
    harness = args.harness or (cfg.default_harness if cfg.default_harness != "auto" else None)
    app = args.app or (cfg.default_app if cfg.default_app in TUNING_APPS else "auto")
    model, named_quant = resolve_model(args.model, online=not args.offline)
    profile = build_tuning(
        hw=hw,
        model=model,
        app=app,
        harness=None if harness == "none" else harness,
        use_case=args.use_case,
        ctx_size=args.ctx or cfg.default_ctx,
        quant_name=args.quant or named_quant,
        kv_cache_type=args.kv or (cfg.default_kv_cache if cfg.default_kv_cache != "auto" else None),  # type: ignore[arg-type]
        priority=args.priority or cfg.default_priority,  # type: ignore[arg-type]
        thinking={"on": True, "off": False}.get(args.thinking),
        vision=True if args.vision else False if args.no_vision else None,
        n_parallel=args.parallel or cfg.n_parallel,
        use_total_vram=_budget(args, cfg),
        use_total_ram=args.total_ram or cfg.use_total_ram,
        vram_reserve_gib=cfg.vram_reserve_gib if args.vram_reserve is None else args.vram_reserve,
        ram_reserve_gib=cfg.ram_reserve_gib if args.ram_reserve is None else args.ram_reserve,
        calibration_factor=cfg.calibration_factor,
        ollama_host=cfg.ollama_host,
    )
    add_report_advice(profile, offline=args.offline)
    written = _write_tuning_files(profile, args.out) if args.out else []
    if args.json:
        _print_json({**profile.to_dict(), "written": [str(f) for f in written]})
        return 0

    f = profile.fit
    tier, style = _TIER_STYLE[f.fit_tier]
    mode = "" if profile.thinking is None else f"  |  thinking {'on' if profile.thinking else 'off'}"
    vision = "" if model.mmproj_gib <= 0 else f"  |  vision {'on' if profile.vision else 'off'}"
    console.print(Panel(
        f"[bold]{model.name}[/bold]  [#ffaec9]{f.quant.name}[/#ffaec9]  →  [bold]{profile.app.name}[/bold]"
        + (f"  →  [bold]{profile.harness}[/bold]" if profile.harness else "")
        + f"\n[{style}]{tier}[/{style}]  |  {_placement_text(f.n_gpu_layers, f.total_layers, f.n_cpu_moe)} layers on GPU  |  "
        f"{_ctx_text(f.ctx_size)} context  |  [bold green]{f.speed.range_text()} tok/s est.[/bold green]  |  "
        f"{f.memory.gpu_total_gib:.1f}/{f.vram_budget_gib:.1f} GiB VRAM  |  {f.memory.ram_total_gib:.1f} GiB RAM\n"
        f"[dim]Task: {profile.task}{mode}{vision}[/dim]",
        title="[bold #ff7fa8]Tuned Profile[/bold #ff7fa8]", border_style="#ff7fa8",
    ))
    if profile.warnings:
        console.print(Panel("\n".join(f"• {w}" for w in profile.warnings), title="[bold yellow]Check first[/bold yellow]", border_style="yellow"))
    console.print(_settings_table(profile.settings, f"[bold #ff7fa8]{profile.app.name} settings[/bold #ff7fa8]"))
    if trust := provenance.of(profile.fit.model):
        console.print(f"[dim]{provenance.describe(trust)}[/dim]", highlight=False)
    if profile.sampling.source:
        console.print(f"[dim]Sampling values published at {profile.sampling.source}[/dim]", highlight=False, soft_wrap=True)
    if profile.wiring:
        console.print(_settings_table(profile.wiring.settings, f"[bold #ff7fa8]{profile.harness} settings[/bold #ff7fa8]"))

    # Commands are printed without borders so they can be copied as they are.
    step = 1
    if profile.commands:
        console.print(f"\n[bold #ffaec9]{step}. Start the model[/bold #ffaec9]")
        if profile.env:
            console.print("[dim]Environment of the Ollama server (PowerShell):[/dim]")
            console.print(env_script(profile.env), style="green", highlight=False, soft_wrap=True, markup=False)
        for f_ in (x for x in profile.files if x.name == "Modelfile"):
            console.print("[dim]Modelfile:[/dim]")
            console.print(f_.content.rstrip(), style="green", highlight=False, soft_wrap=True, markup=False)
        for cmd in profile.commands:
            console.print(cmd, style="green", highlight=False, soft_wrap=True, markup=False)
        step += 1
    if profile.wiring:
        console.print(f"\n[bold #ffaec9]{step}. Connect {profile.harness}[/bold #ffaec9]")
        app_files = {"Modelfile", "start-llama-server.ps1", "start-llama-server.sh"}
        for cfg_file in (x for x in profile.files if x.name not in app_files):
            console.print(f"[dim]{cfg_file.name} → {cfg_file.target}[/dim]", highlight=False)
            console.print(cfg_file.content.rstrip(), style="green", highlight=False, soft_wrap=True, markup=False)
        if profile.wiring.env:
            console.print(env_script(profile.wiring.env), style="green", highlight=False, soft_wrap=True, markup=False)
        console.print(profile.wiring.run, style="bold green", highlight=False, soft_wrap=True, markup=False)
    notes = profile.notes + (profile.wiring.notes if profile.wiring else [])
    if notes:
        console.print("\n" + "\n".join(f"[dim]• {n}[/dim]" for n in notes), highlight=False)
    if written:
        console.print(f"\n[green]Wrote {len(written)} files to {Path(args.out)}:[/green] " + ", ".join(w.name for w in written))
    else:
        console.print("\n[dim]Add [bold]--out <folder>[/bold] to write these files and scripts.[/dim]")
    return 0


def _cmd_search_hf(args: argparse.Namespace) -> int:
    hw = _resolve_hw(args)
    models = search_huggingface_models(args.query, limit=args.limit, fetch_config=True)
    if args.add:
        for m in models:
            add_custom_model(m)
    if args.json:
        _print_json({"query": args.query, "models": [m.to_dict() for m in models]})
        return 0
    if not models:
        console.print(f"[yellow]No GGUF LLMs found on Hugging Face for {args.query!r}.[/yellow]")
        return 0
    tbl = Table(
        title=f"[bold cyan]Hugging Face Live Search: {args.query!r}[/bold cyan]",
        box=box.ROUNDED,
        expand=True,
    )
    tbl.add_column("ID", style="bold")
    tbl.add_column("HF Repo")
    tbl.add_column("Params", justify="right")
    tbl.add_column("Ctx", justify="right")
    tbl.add_column("Date", justify="center")
    tbl.add_column("Downloads", justify="right")
    for m in models:
        p = f"{m.params_b:.1f}B ({m.eff_active_params_b:.1f}B)" if m.is_moe else f"{m.params_b:.1f}B"
        ctx_k = f"{m.max_ctx // 1024}k" if m.max_ctx >= 1024 else str(m.max_ctx)
        dl = f"{m.downloads / 1e6:.1f}M" if (m.downloads or 0) >= 1_000_000 else (f"{(m.downloads or 0) // 1000}k" if (m.downloads or 0) >= 1000 else str(m.downloads or 0))
        tbl.add_row(m.id, m.hf_gguf_repo or "", p, ctx_k, m.release_date or "?", dl)
    console.print(tbl)
    if args.add:
        console.print(f"[green]Added {len(models)} model(s) to your custom catalog![/green]")
    else:
        console.print(f"[dim]Add them to your catalog: [bold]wtl search-hf \"{args.query}\" --add[/bold]  |  GPU: {hw.primary_gpu.name if hw.primary_gpu else 'CPU'}[/dim]")
    return 0


def _cmd_models(args: argparse.Namespace) -> int:
    all_models = get_all_models()
    custom_ids = {m.id.lower() for m in load_custom_models()}
    if args.json:
        _print_json([m.to_dict() for m in all_models])
        return 0
    table = Table(title=f"[bold cyan]Model Catalog ({len(all_models)} models, {len(custom_ids)} custom)[/bold cyan]", box=box.ROUNDED, expand=True)
    table.add_column("ID", style="bold")
    table.add_column("Name")
    table.add_column("Params", justify="right")
    table.add_column("Attn", justify="center")
    table.add_column("Date", justify="center")
    table.add_column("Src", justify="center")
    table.add_column("Max Ctx", justify="right")
    for m in sorted(all_models, key=lambda x: (x.release_date or "0000-00", x.quality_rank), reverse=True):
        p = f"{m.params_b:.1f}B ({m.eff_active_params_b:.1f}B)" if m.is_moe else f"{m.params_b:.1f}B"
        src_badge = "[cyan]custom[/cyan]" if m.id.lower() in custom_ids else ("[green]hf[/green]" if m.source == "hf_live" else "[dim]core[/dim]")
        table.add_row(m.id, m.name, p, m.attention_type.upper(), m.release_date or "—", src_badge, f"{m.max_ctx // 1024}k")
    console.print(table)
    if custom_ids:
        console.print(f"[dim]Custom models stored in {get_custom_models_path()}[/dim]")
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    cfg = load_config()
    hw = detect_hardware(disk_path=cfg.disk_path)
    host = args.host or cfg.ollama_host
    if args.gguf:
        res = run_llama_bench(hw, args.gguf, ctx_tokens=args.prompt_tokens, gen_tokens=args.gen_tokens)
        if args.calibrate and res.decode_tps:
            _, fit = analyze_gguf(args.gguf, hw=hw, config=cfg)
            est_tps = fit.speed.decode_tps / max(0.2, cfg.calibration_factor)
            cfg, _ = update_calibration(fit.model.id, res.decode_tps, est_tps, "llama.cpp")
    elif args.ollama:
        res = run_ollama_bench(args.ollama, host=host)
        if args.calibrate and res.decode_tps:
            try:
                _, fit = analyze_model(args.ollama, hw=hw, config=cfg)
                est_tps = fit.speed.decode_tps / max(0.2, cfg.calibration_factor)
                cfg, _ = update_calibration(fit.model.id, res.decode_tps, est_tps, "ollama")
            except KeyError:
                console.print(f"[yellow]Model {args.ollama!r} is not in catalog; skipping calibration (use `wtl add-model`).[/yellow]")
    else:
        raise UsageError("Provide --gguf <file.gguf> or --ollama <tag> to run a real benchmark.")

    if args.json:
        _print_json(res.to_dict())
        return 0
    extra = ""
    if args.calibrate and res.decode_tps:
        extra = f"\nCalibration updated: [bold green]×{cfg.calibration_factor:.3f}[/bold green] ({len(cfg.calibration_samples)} sample(s))"
    console.print(
        Panel(
            f"Engine: [bold]{res.engine}[/bold]\n"
            f"Model:  {res.model}\n"
            f"Prefill (pp): [bold]{res.prefill_tps} tok/s[/bold]\n"
            f"Decode (tg):  [bold green]{res.decode_tps} tok/s[/bold green]\n"
            f"Duration:     {res.duration_s} s ({res.raw_note}){extra}",
            title="[bold cyan]Real Benchmark Result[/bold cyan]",
            border_style="cyan",
        )
    )
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    cfg = load_config()
    hw = detect_hardware(disk_path=cfg.disk_path)
    checks: list[tuple[str, str, str]] = []

    cli_on_path = shutil.which("wtl") or shutil.which("laf")
    checks.append(("CLI in PATH", "OK" if cli_on_path else "WARN", cli_on_path or "Run `uv tool update-shell` then reopen terminal"))
    checks.append(("GPU detected", "OK" if hw.gpus else "WARN", hw.primary_gpu.name if hw.primary_gpu else "CPU-only mode"))
    checks.append(("nvidia-smi", "OK" if shutil.which("nvidia-smi") else "INFO", shutil.which("nvidia-smi") or "Not found (normal on AMD/Intel/Apple)"))
    checks.append(("Disk space", "OK" if hw.disk.free_gib >= 25 else "WARN", f"{hw.disk.free_gib:.1f} GiB free on {hw.disk.path}" + (" (change via `wtl config set disk_path D:\\`)" if hw.disk.free_gib < 25 else "")))
    for label, p in (
        ("Ollama", hw.runtimes.ollama_path),
        ("llama-server", hw.runtimes.llama_server_path),
        ("llama-bench", hw.runtimes.llama_bench_path),
        ("LM Studio", hw.runtimes.lmstudio_path),
        ("Atomic Chat", hw.runtimes.atomic_chat_path),
        ("Unsloth Studio", hw.runtimes.unsloth_path),
        ("Herdr", hw.runtimes.herdr_path),
        ("Jan", hw.runtimes.jan_path),
        ("KoboldCpp", hw.runtimes.koboldcpp_path),
    ):
        checks.append((label, "OK" if p else "INFO", p or "Not installed"))
    checks.append(("Config", "OK", str(get_config_path())))
    hf_stat = get_hf_cache_status(cfg.hf_cache_ttl_hours)
    auto_note = "auto-sync ON" if cfg.auto_sync_hf else "auto-sync OFF"
    if hf_stat["exists"]:
        src = hf_stat.get("source") or "cache"
        checks.append(("Model registry", "WARN" if hf_stat["stale"] else "OK", f"{hf_stat['count']} models ({src}, {hf_stat['age_hours']}h old, {auto_note})" + (" — run `wtl sync`" if hf_stat["stale"] else "")))
    else:
        checks.append(("Model registry", "INFO", f"Not cached yet ({auto_note}) — run `wtl sync`"))
    checks.append(("Calibration", "OK" if cfg.calibration_samples else "INFO", f"×{cfg.calibration_factor:.3f} ({len(cfg.calibration_samples)} bench)" if cfg.calibration_samples else "Not calibrated yet (`wtl bench --ollama <tag> --calibrate`)"))

    with console.status("Looking for silent losses; close other programs when measuring") if not args.json else nullcontext():
        findings, board = doctor.examine(hw)
    history = doctor.load_history()
    measurement = None
    if args.measure or args.model:
        model = _time_model(hw, args.model, args.engine, quiet=args.json) if args.model else None
        with console.status("Timing a memory copy; close other programs for a fair result") if not args.json else nullcontext():
            measurement = doctor.record(hw, findings, model)
    before = doctor.baseline(history, measurement) if measurement else None
    changes = doctor.compare(before, measurement) if before else []
    report = doctor.trap_report(board, findings)
    others = doctor.same_board(board, load_traps()) if board else []

    if args.json:
        _print_json({
            "checks": [{"name": n, "status": s, "detail": d} for n, s, d in checks], "board": board,
            "findings": [f.to_dict() for f in findings], "not_checked": doctor.NOT_CHECKED, "measurement": measurement,
            "previous": before, "changes": changes, "others": others,
            "share_url": doctor.trap_url(report) if report else None,
        })
        return 0

    tbl = Table(title="[bold #ff7fa8]What The LLM — System Doctor[/bold #ff7fa8]", box=box.ROUNDED, expand=True)
    tbl.add_column("Check", style="bold", width=20)
    tbl.add_column("Status", justify="center", width=8)
    tbl.add_column("Details")
    style_map = {"OK": "bold green", "WARN": "bold yellow", "INFO": "dim"}
    for name, status, detail in checks:
        tbl.add_row(name, Text(status, style=style_map[status]), detail)
    console.print(tbl)

    console.print(Text("\nSilent losses (read only, nothing is changed)", style="bold #ff7fa8"))
    labels = {"loss": ("Loss", "bold yellow"), "unknown": ("Not readable", "dim"), "info": ("Note", "dim")}
    if not any(f.state == "loss" for f in findings):
        console.print("None found in what could be read.")
    for f in findings:
        if f.state == "ok":
            continue
        console.print(Text.assemble(("\n" + labels[f.state][0], labels[f.state][1]), "  ", (f.title, "bold")))
        lines = [f.found]
        lines += [f"Affects: {f.matters}"] if f.matters else []
        lines += [f"What to do: {f.fix}"] if f.fix else []
        lines += [f"Source: {f.source}"] if f.source else []
        console.print(Padding(Text("\n".join(lines)), (0, 0, 0, 4)))
    if fine := [f.title for f in findings if f.state == "ok" and f.id not in {x.id for x in findings if x.state == "loss"}]:
        console.print(Text(f"\nFine: {', '.join(fine)}.", style="green"))
    console.print(Text(f"Not checked: {doctor.NOT_CHECKED}.", style="dim"))

    if measurement:
        console.print(f"\nMemory copy measured on {measurement['date']}: [bold]{measurement['memory_gbs']:g} GB/s[/bold]")
        timed = measurement["model"]
        if timed:
            line = f"{timed['name']}: {timed.get('tps') or '?'} tokens a second writing, {timed.get('prefill_tps') or '?'} reading."
            if timed.get("tps") and timed.get("gpu_watts"):
                line += f" Graphics card: {timed['gpu_watts']:g} W, {timed['tps'] / timed['gpu_watts']:.3f} tokens a second per watt."
            console.print(Text(line))
        for line in changes:
            console.print(Text(f"Since {before['date']}. {line}"))
        if not before:
            console.print("Saved. Apply a fix, restart if needed, then run the same command to see the difference.")
    else:
        console.print("\nTo see what a fix really changes: [bold]wtl doctor --measure[/bold], apply it, then run it again.")
        console.print("[dim]Add --model <name> to time a model too (names: wtl verify).[/dim]")

    for other in others:
        counts = ", ".join(f"{doctor.TITLES[k]} ({v})" for k, v in sorted(other["losses"].items(), key=lambda x: -x[1]))
        console.print(Text(f"\n{other['people']} shared result(s) for this computer on {doctor.SYSTEMS.get(other['os'], other['os'])}: {counts}."))
    if report:
        console.print("\nTo help others with this computer, you can share the names of the problems found. All that would be public, under your GitHub name:")
        console.print(Text(f"    {report['board']}, {doctor.SYSTEMS[report['os']]}: " + ", ".join(doctor.TITLES[k] for k in report["losses"])))
        console.print("Nothing is sent until you submit the form there.")
        console.print(Text(doctor.trap_url(report), style="dim"), soft_wrap=True)
    return 0


def _time_model(hw: HardwareInfo, wanted: str, engine: str, quiet: bool) -> dict[str, Any]:
    """The speed of one model on this PC, as ``wtl verify`` measures it."""
    runner = Runner(lambda: hw, open_url=lambda url: None, open_app=False)
    model = _pick_local(runner.models(), wanted)
    try:
        state = runner.start(model.key, engine)
        with console.status(f"Loading and timing {model.name}; this can take a few minutes") if not quiet else nullcontext():
            while state["state"] == "starting":
                time.sleep(0.5)
                state = runner.status()
            if state["state"] != "ready":
                raise RuntimeError(state.get("message") or "The model did not start.")
            runner.test()
            runner.wait_test()
            state = runner.status()
    finally:
        runner.stop()
    test = state.get("test") or {}
    if test.get("error"):
        raise RuntimeError(test["error"])
    return {"name": model.name, "engine": state.get("engine") or engine, "tps": test.get("tps"), "prefill_tps": test.get("prefill_tps"),
            "gpu_watts": test.get("gpu_watts")}


def _cmd_test(args: argparse.Namespace) -> int:
    server = find_server(args.url, args.model)
    context = f"{server.context:,} tokens of context" if server.context else "context size not reported"
    console.print(Text.assemble(("Testing ", "bold"), (server.model, "bold #ff7fa8"), (f"  {server.url}, {context}", "dim")))

    unicode_ok = console.encoding.lower().startswith("utf")

    def show(check) -> None:
        # A piped Windows stream cannot print the marks, and "?" would not say which way it went.
        mark = ("✓" if unicode_ok else "OK", "bold green") if check.passed else ("✗" if unicode_ok else "NO", "bold red")
        detail = "" if check.passed else f": {check.detail}"
        console.print(Text.assemble("  ", mark, f" {check.title}{detail}", (f"  ({check.seconds:.1f} s)", "dim")))

    report = run_checks(server, timeout=args.timeout, on_check=show)
    agent = None
    if args.agent:
        needs = HARNESS_NEEDS[args.agent]
        context_ok = None if server.context is None else server.context >= needs.min_ctx
        tools_ok = report.verdict == "passed" or not needs.agent
        agent = {"id": needs.id, "min_context": needs.min_ctx, "context_ok": context_ok, "tools_ok": tools_ok}
    ok = report.verdict == "passed" and (agent is None or agent["context_ok"] is not False)
    if args.json:
        _print_json({**report.to_dict(), "agent": agent})
        return 0 if ok else 1

    console.print()
    if report.tokens_per_second is not None:
        how = " (prompt reading included)" if report.speed_includes_prompt else ""
        console.print(f"Speed: {report.tokens_per_second:.1f} tok/s{how}")
    style = {"passed": "bold green", "partial": "bold yellow", "no_tools": "bold red"}[report.verdict]
    console.print(Text(f"{VERDICTS[report.verdict]} ({report.passed}/{len(report.checks)})", style=style))
    if agent and agent["context_ok"] is False:
        console.print(f"[yellow]{args.agent} needs at least {agent['min_context']:,} tokens of context; this server loaded {server.context:,}.[/yellow]")
    elif agent and agent["context_ok"] is None:
        console.print(f"[dim]{args.agent} needs at least {agent['min_context']:,} tokens of context; check the server's setting.[/dim]")
    console.print("[dim]A short check of tool use. It does not measure how good the model's code is.[/dim]")
    return 0 if ok else 1


def _pick_local(models: list[LocalModel], wanted: str) -> LocalModel:
    exact = [m for m in models if wanted in (m.key, m.name)]
    low = wanted.lower()
    close = exact or [m for m in models if low in m.name.lower() or low in m.key.lower()]
    if exact or len(close) == 1:
        return close[0]
    if not close:
        raise UsageError(f"No model on this PC matches {wanted!r}. Run `wtl verify` to list them.")
    raise UsageError(f"Several models match {wanted!r}: " + ", ".join(m.key for m in close[:8]))


def _cmd_follow(args: argparse.Namespace) -> int:
    state = load_followed()
    if args.model:
        name = args.model.strip()[:200]
        try:  # A catalog name is kept as its repository, which is what reports name.
            name = resolve_model(name, online=False)[0].hf_gguf_repo or name
        except (KeyError, OSError, ValueError, RuntimeError):
            pass
        others = [m for m in state["models"] if model_key(m) != model_key(name)]
        state["models"] = others if args.remove else [*others, name]
        save_followed(state)
    if args.json:
        _print_json({"followed": state["models"]})
    elif state["models"]:
        console.print("You follow:")
        for name in state["models"]:
            console.print(Text(f"  {name}"))
        console.print("See what changed for them with: wtl news")
    else:
        console.print("You follow no model yet. Add one with: wtl follow <model>")
    return 0


def _cmd_news(args: argparse.Namespace) -> int:
    cfg = load_config()
    state = load_followed()
    hw = detect_hardware(disk_path=cfg.disk_path)
    kind, gpu = class_of(hw), hw.gpus[0].name if hw.gpus else "CPU only"
    reports = load_reports(offline=args.offline)
    since = args.since or state["seen_at"]
    items = news(summarize(reports), regressions(reports), gpu, kind, state["models"], since or "0")
    if not args.offline:
        maybe_auto_sync(cfg.auto_sync_hf, cfg.hf_cache_ttl_hours, cfg.registry_url)
    _, results = analyze_catalog(hw=hw, use_case="all", priority=cfg.default_priority, limit=None, config=cfg)
    fitting = {r.model.id: r.model.name for r in results}
    if state["seen_models"]:
        items += [{"kind": "model", "repo": key, "text": f"New in the list and fits your PC: {name}."}
                  for key, name in fitting.items() if key not in set(state["seen_models"])]
    if not args.since:
        save_followed({**state, "seen_at": date.today().isoformat(), "seen_models": sorted(fitting)})
    if args.json:
        _print_json({"class": kind, "gpu": gpu, "since": since, "followed": state["models"], "news": items})
        return 0
    console.print(Text(f"{gpu} ({kind}), {f'since {since}' if since else 'first look'}"))
    for item in items:
        console.print(Text(f"  - {item['text']}"))
    if not items:
        console.print("  Nothing new in what people reported.")
    if not state["models"]:
        console.print("Follow the models you use to be told when something does better: wtl follow <model>")
    return 0


def _cmd_explore(args: argparse.Namespace) -> int:
    models = explore(args.kind, args.sort, args.query or "", args.limit)
    if args.json:
        _print_json({"kind": args.kind, "sort": args.sort, "models": models})
        return 0
    table = Table(title=f"Hugging Face, {args.kind} models, {args.sort}", box=box.ROUNDED)
    table.add_column("Repository", overflow="fold")
    table.add_column("Publisher and license", overflow="fold")
    table.add_column("Downloads", justify="right")
    table.add_column("Created")
    for m in models:
        table.add_row(Text(m["repo"]), provenance.describe(m["provenance"]), f"{m['downloads']:,}", m["created"])
    console.print(table)
    if not models:
        console.print("Nothing found.")
    console.print("This is Hugging Face's own list: we have not checked these models.")
    if models and models[0]["gguf"]:
        console.print("See whether one runs on this PC: wtl hf <repository>")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    """Load a model, check that it can use tools, time it, and prepare what others could reuse."""
    cfg = load_config()
    hw = detect_hardware(disk_path=cfg.disk_path)
    runner = Runner(lambda: hw, open_url=lambda url: None, open_app=False)
    local = runner.models()
    if not args.model:
        if args.json:
            _print_json({"models": [m.to_dict() for m in local]})
            return 0
        if not local:
            console.print("No model that llama.cpp or LM Studio can run was found on this PC.")
            return 1
        table = Table(title="Models on this PC", box=box.ROUNDED)
        for column in ("Name to type", "Model", "Size", "Can be shared"):
            table.add_column(column, overflow="fold")
        for m in local:
            table.add_row(m.key, f"{m.name} {m.quant}", f"{m.size_gib:.1f} GiB", "yes" if m.repo and m.file else "no, source unknown")
        console.print(table)
        console.print("Then: wtl verify <name>")
        return 0

    model = _pick_local(local, args.model)
    unicode_ok = console.encoding.lower().startswith("utf")
    try:
        state = runner.start(model.key, args.engine)
        console.print(Text.assemble(("Loading ", "bold"), (model.name, "bold #ff7fa8"), (f" with {ENGINES[state['engine']]}", "dim")))
        while state["state"] == "starting":
            time.sleep(0.5)
            state = runner.status()
        if state["state"] != "ready":
            raise RuntimeError(state.get("message") or "The model did not start.")
        console.print("Checking that it can use tools, then timing it. This can take a few minutes.")
        runner.test(args.agent or "")
        shown = 0
        while True:
            state = runner.status()
            test = state.get("test") or {}
            for check in test.get("checks", [])[shown:]:
                mark = ("✓" if unicode_ok else "OK", "bold green") if check["passed"] else ("✗" if unicode_ok else "NO", "bold red")
                console.print(Text.assemble("  ", mark, f" {check['title']}" + ("" if check["passed"] else f": {check['detail']}")))
            shown = len(test.get("checks", []))
            if not test.get("running"):
                break
            time.sleep(0.5)
        runner.wait_test()
    finally:
        runner.stop()

    test, share = state.get("test") or {}, state.get("share") or {}
    if test.get("error"):
        raise RuntimeError(test["error"])
    if args.json:
        _print_json({
            "model": model.to_dict(), "engine": state["engine"], "checks": test["checks"], "passed": test["passed"],
            "total": test["total"], "tps": test["tps"], "tps_includes_prompt": test["tps_includes_prompt"],
            "setup": share.get("setup"), "share_url": share.get("url"), "why_not": share.get("why_not"),
        })
        return 0

    speed = "not measured"
    if test["tps"]:
        speed = f"{test['tps']} tokens a second" + (", prompt reading included" if test["tps_includes_prompt"] else " while writing")
    console.print(Text.assemble((f"\n{test['passed']} of {test['total']} checks passed", "bold"), f", {speed}."))
    if test["tps"] and test.get("gpu_watts"):
        console.print(f"The graphics card drew {test['gpu_watts']:g} W on average: {test['tps'] / test['gpu_watts']:.3f} tokens a second per watt.")
    if share.get("url"):
        table = Table(title="To help people with the same card, this is everything that would be public", box=box.SIMPLE, show_header=False)
        table.add_column(style="dim")
        table.add_column(overflow="fold")
        for key, value in share["setup"].items():
            if value in (None, "") or key == "schema":
                continue
            shown_value = ", ".join(f"{k} {v}" for k, v in value.items()) if isinstance(value, dict) else str(value)
            table.add_row(key.replace("_", " "), shown_value)
        console.print(table)
        console.print("It would be public under your GitHub name. Nothing is sent until you submit the form there.")
        console.print(Text(share["url"], style="dim"), soft_wrap=True)
        if args.open:
            webbrowser.open(share["url"])
    elif share.get("why_not"):
        console.print(Text(share["why_not"], style="yellow"))
    return 0


def _cmd_web(args: argparse.Namespace) -> int:
    serve_web(host=args.host, port=args.port, open_browser=not args.no_browser)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wtl",
        description="What The LLM — Local LLM hardware analyzer, interactive Web UI, AI harness picker, and optimizer CLI.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command")

    # web
    p_web = sub.add_parser("web", help="Launch the interactive Sakura Web Dashboard")
    p_web.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    p_web.add_argument("--port", type=int, default=8765, help="Port (default: 8765)")
    p_web.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    p_web.set_defaults(func=_cmd_web)

    # scan
    p_scan = sub.add_parser("scan", help="Inspect detected hardware and installed runtimes")
    _add_hw_override_args(p_scan)
    p_scan.add_argument("--json", action="store_true", help="JSON output")
    p_scan.set_defaults(func=_cmd_scan)

    # recommend (default)
    p_rec = sub.add_parser("recommend", help="Show top proposals and rank compatible models")
    p_rec.add_argument("--use-case", choices=["all", "general", "coding", "reasoning", "vision", "fast"], default=None)
    p_rec.add_argument("--priority", choices=["balanced", "quality", "speed", "context"], default=None)
    p_rec.add_argument("--ctx", type=int, default=None, help="Target context size (e.g. 8192, 16384)")
    p_rec.add_argument("--quant", type=_quant_label, default=None, help="Force a quantization format (e.g. Q4_K_M, UD-Q4_K_XL)")
    p_rec.add_argument("--kv", choices=["f16", "q8_0", "q4_0"], default=None, help="Force KV cache type")
    p_rec.add_argument("--total-vram", action="store_true", help="Use total VRAM (apps closed)")
    p_rec.add_argument("--free-vram", action="store_true", help="Force current free VRAM budget")
    p_rec.add_argument("--total-ram", action="store_true", help="Use total RAM minus OS reserve")
    p_rec.add_argument("--all", action="store_true", help="Include models that do not fit")
    p_rec.add_argument("--limit", type=int, default=15, help="Max models to display")
    _add_hw_override_args(p_rec)
    p_rec.add_argument("--json", action="store_true", help="JSON output")
    p_rec.set_defaults(func=_cmd_recommend)

    # check
    p_chk = sub.add_parser("check", help="Deep analysis + optimal configs for one model")
    _add_model_args(p_chk)
    _add_source_args(p_chk)
    p_chk.add_argument("--ctx", type=int, default=None)
    p_chk.add_argument("--quant", type=_quant_label, default=None, help="Force a published quantization format")
    p_chk.add_argument("--kv", choices=["f16", "q8_0", "q4_0"], default=None)
    p_chk.add_argument("--priority", choices=["balanced", "quality", "speed", "context"], default=None)
    p_chk.add_argument("--engine", choices=["all", "llama.cpp", "ollama", "lmstudio"], default=None)
    p_chk.add_argument("--harness", choices=["auto", *[h.id for h in HARNESSES]], default=None, help="Pick AI harness")
    p_chk.add_argument("--total-vram", action="store_true")
    p_chk.add_argument("--free-vram", action="store_true")
    p_chk.add_argument("--total-ram", action="store_true")
    _add_hw_override_args(p_chk)
    p_chk.add_argument("--json", action="store_true")
    p_chk.set_defaults(func=_cmd_check)

    # tune
    p_tune = sub.add_parser("tune", help="Every setting for a model, tuned for your app and AI harness")
    _add_model_args(p_tune)
    p_tune.add_argument("--app", choices=["auto", *TUNING_APPS], default=None, help="Application that runs the model (default: best one installed)")
    p_tune.add_argument("--harness", choices=["none", *HARNESS_NEEDS], default=None, help="Agent, IDE extension or chat UI that uses it")
    p_tune.add_argument("--use-case", choices=[*USES, "vision", "fast"], default=None, help="What you use the model for: it sets the context and the sampling")
    p_tune.add_argument("--ctx", type=int, default=None, help="Force a context size instead of the one the harness needs")
    p_tune.add_argument("--quant", type=_quant_label, default=None, help="Force a published quantization format")
    p_tune.add_argument("--kv", choices=_CTX_KV, default=None, help="Force KV cache type")
    p_tune.add_argument("--priority", choices=["balanced", "quality", "speed", "context"], default=None)
    p_tune.add_argument("--thinking", choices=["auto", "on", "off"], default="auto", help="Reasoning mode (auto: off when the model is too slow for it)")
    p_tune.add_argument("--vision", action="store_true", help="Keep the vision encoder in VRAM")
    p_tune.add_argument("--no-vision", action="store_true", help="Leave the vision encoder out")
    p_tune.add_argument("--offline", action="store_true", help="Never query Hugging Face (only cached data)")
    p_tune.add_argument("--out", default=None, help="Write the generated scripts and configuration files to this folder")
    p_tune.add_argument("--total-vram", action="store_true", help="Use total VRAM (apps closed)")
    p_tune.add_argument("--free-vram", action="store_true", help="Force current free VRAM budget")
    p_tune.add_argument("--total-ram", action="store_true", help="Use total RAM minus OS reserve")
    _add_hw_override_args(p_tune)
    p_tune.add_argument("--json", action="store_true", help="JSON output")
    p_tune.set_defaults(func=_cmd_tune)

    # hf
    p_hf = sub.add_parser("hf", help="Check every GGUF file of any Hugging Face repository on this machine")
    p_hf.add_argument("repo", help="org/name, hf.co/... or full URL (original or GGUF repository), or a search text")
    p_hf.add_argument("--ctx", type=int, default=None, help="Context size to test")
    p_hf.add_argument("--kv", choices=_CTX_KV, default=None, help="Force KV cache type")
    p_hf.add_argument("--priority", choices=["balanced", "quality", "speed", "context"], default=None)
    p_hf.add_argument("--all", action="store_true", help="Also list the files that do not fit")
    p_hf.add_argument("--limit", type=int, default=10, help="Max repositories for a text search")
    p_hf.add_argument("--total-vram", action="store_true")
    p_hf.add_argument("--free-vram", action="store_true")
    p_hf.add_argument("--total-ram", action="store_true")
    _add_source_args(p_hf)
    _add_hw_override_args(p_hf)
    p_hf.add_argument("--json", action="store_true")
    p_hf.set_defaults(func=_cmd_hf)

    # run / vs / media
    p_run = sub.add_parser("run", help="Launch a model directly using your installed runner")
    _add_model_args(p_run)
    _add_source_args(p_run)
    p_run.add_argument("--engine", choices=["auto", "ollama", "llama.cpp", "lmstudio"], default="auto")
    p_run.add_argument("--ctx", type=int, default=None)
    p_run.add_argument("--quant", type=_quant_label, default=None, help="Force a published quantization format")
    p_run.add_argument("--kv", choices=["f16", "q8_0", "q4_0"], default=None)
    p_run.add_argument("--dry-run", action="store_true", help="Print the exact launch command without running")
    p_run.add_argument("--total-vram", action="store_true")
    p_run.add_argument("--free-vram", action="store_true")
    _add_hw_override_args(p_run)
    p_run.add_argument("--json", action="store_true")
    p_run.set_defaults(func=_cmd_run)

    p_vs = sub.add_parser("vs", help="Compare two models side-by-side on your hardware")
    _add_model_args(p_vs, "model_a")
    _add_model_args(p_vs, "model_b")
    _add_source_args(p_vs)
    p_vs.add_argument("--ctx", type=int, default=None)
    p_vs.add_argument("--total-vram", action="store_true")
    p_vs.add_argument("--free-vram", action="store_true")
    _add_hw_override_args(p_vs)
    p_vs.add_argument("--json", action="store_true")
    p_vs.set_defaults(func=_cmd_vs)

    p_med = sub.add_parser("media", help="Check local Image (FLUX/SDXL), Video (Wan), Audio (Whisper/TTS) & Embeddings")
    p_med.add_argument("--category", choices=["all", "image", "video", "audio", "embedding"], default="all")
    p_med.add_argument("--total-vram", action="store_true")
    _add_hw_override_args(p_med)
    p_med.add_argument("--json", action="store_true")
    p_med.set_defaults(func=_cmd_media)

    # export
    p_exp = sub.add_parser("export", help="Export ready-to-run launchers (.ps1, .sh, Modelfile, LM Studio)")
    _add_model_args(p_exp)
    _add_source_args(p_exp)
    p_exp.add_argument("--out", default="./wtl-export", help="Output folder (default: ./wtl-export)")
    p_exp.add_argument("--engine", choices=["all", "llama.cpp", "ollama", "lmstudio"], default=None)
    p_exp.add_argument("--ctx", type=int, default=None)
    p_exp.add_argument("--quant", type=_quant_label, default=None, help="Force a published quantization format")
    p_exp.add_argument("--kv", choices=["f16", "q8_0", "q4_0"], default=None)
    p_exp.add_argument("--priority", choices=["balanced", "quality", "speed", "context"], default=None)
    p_exp.add_argument("--total-vram", action="store_true")
    _add_hw_override_args(p_exp)
    p_exp.add_argument("--json", action="store_true")
    p_exp.set_defaults(func=_cmd_export)

    # inspect-gguf
    p_gguf = sub.add_parser("inspect-gguf", help="Parse a local .gguf header and optimize it")
    p_gguf.add_argument("path", help="Path to .gguf file")
    p_gguf.add_argument("--ctx", type=int, default=None)
    p_gguf.add_argument("--kv", choices=["f16", "q8_0", "q4_0"], default=None)
    p_gguf.add_argument("--engine", choices=["all", "llama.cpp", "ollama", "lmstudio"], default=None)
    p_gguf.add_argument("--total-vram", action="store_true")
    p_gguf.add_argument("--total-ram", action="store_true")
    _add_hw_override_args(p_gguf)
    p_gguf.add_argument("--json", action="store_true")
    p_gguf.set_defaults(func=_cmd_inspect_gguf)

    # compare
    p_cmp = sub.add_parser("compare", help="Compare quant × KV cache matrix for a model")
    _add_model_args(p_cmp)
    _add_source_args(p_cmp)
    p_cmp.add_argument("--ctx", type=int, default=None)
    p_cmp.add_argument("--total-vram", action="store_true")
    _add_hw_override_args(p_cmp)
    p_cmp.add_argument("--json", action="store_true")
    p_cmp.set_defaults(func=_cmd_compare)

    # apps
    p_apps = sub.add_parser("apps", help="Recommend local AI launcher apps (LM Studio, Atomic Chat, Unsloth Studio, Herdr...)")
    p_apps.add_argument("action", nargs="?", choices=["recommend", "list", "setup", "use"], default="recommend")
    p_apps.add_argument("app_id", nargs="?", default=None, help="App ID (e.g. lmstudio, atomic-chat, ollama, unsloth-studio, herdr, auto)")
    p_apps.add_argument("--use-case", choices=["all", "general", "coding", "reasoning", "vision", "fast", "finetune", "roleplay"], default=None)
    p_apps.add_argument("--limit", type=int, default=8)
    _add_hw_override_args(p_apps)
    p_apps.add_argument("--json", action="store_true")
    p_apps.set_defaults(func=_cmd_apps)

    # harness
    p_h = sub.add_parser("harness", help="Recommend, list, configure, or pick your AI harness")
    p_h.add_argument("action", nargs="?", choices=["recommend", "list", "setup", "use"], default="recommend")
    p_h.add_argument("harness_id", nargs="?", default=None, help="Harness ID (e.g. opencode, aider, cline, auto)")
    p_h.add_argument("--use-case", choices=["all", "general", "coding", "reasoning", "vision", "fast"], default=None)
    p_h.add_argument("--engine", choices=["all", "llama.cpp", "ollama", "lmstudio"], default=None)
    p_h.add_argument("--model", default=None, help="Target model to prefill setup")
    p_h.add_argument("--limit", type=int, default=6)
    _add_hw_override_args(p_h)
    p_h.add_argument("--json", action="store_true")
    p_h.set_defaults(func=_cmd_harness)

    # config
    p_cfg = sub.add_parser("config", help="View or customize persistent defaults")
    p_cfg.add_argument("action", nargs="?", choices=["show", "set", "reset", "path"], default="show")
    p_cfg.add_argument("key", nargs="?", default=None)
    p_cfg.add_argument("value", nargs="?", default=None)
    p_cfg.add_argument("--json", action="store_true")
    p_cfg.set_defaults(func=_cmd_config)

    # add-model / remove-model / models
    p_add = sub.add_parser("add-model", help="Add a custom model to your catalog")
    p_add.add_argument("id", nargs="?", default=None, help="Short ID (e.g. mistral-small-3)")
    p_add.add_argument("--from-gguf", default=None, help="Import exact metadata from a .gguf file")
    p_add.add_argument("--name", default=None)
    p_add.add_argument("--family", default="custom")
    p_add.add_argument("--params", type=float, default=None, help="Total parameters in billions (B)")
    p_add.add_argument("--active-params", type=float, default=None, help="Active parameters (MoE)")
    p_add.add_argument("--layers", type=int, default=32)
    p_add.add_argument("--kv-heads", type=int, default=8)
    p_add.add_argument("--head-dim", type=int, default=128)
    p_add.add_argument("--embd", type=int, default=4096)
    p_add.add_argument("--max-ctx", type=int, default=32768)
    p_add.add_argument("--quality-rank", type=float, default=75.0)
    p_add.add_argument("--use-case", default="general", help="Comma-separated list (coding,reasoning,general)")
    p_add.add_argument("--ollama-tag", default=None)
    p_add.add_argument("--hf-repo", default=None)
    p_add.add_argument("--json", action="store_true")
    p_add.set_defaults(func=_cmd_add_model)

    p_rm = sub.add_parser("remove-model", help="Remove a custom model")
    p_rm.add_argument("id")
    p_rm.add_argument("--json", action="store_true")
    p_rm.set_defaults(func=_cmd_remove_model)

    p_mod = sub.add_parser("models", help="List built-in, HF-synced, and custom models")
    p_mod.add_argument("--json", action="store_true")
    p_mod.set_defaults(func=_cmd_models)

    # research
    p_res = sub.add_parser("research", help="Type any model name to check if your PC can run it (+ sampling & ctx)")
    p_res.add_argument("query", help="Model name or keyword (e.g. 'gemma 4 12b', 'qwen4', 'gpt-oss-20b')")
    p_res.add_argument("--use-case", choices=["all", "general", "coding", "reasoning", "vision", "fast"], default=None)
    p_res.add_argument("--priority", choices=["balanced", "quality", "speed", "context"], default=None)
    p_res.add_argument("--ctx", type=int, default=None)
    p_res.add_argument("--offline", action="store_true", help="Only search local/cached catalog")
    p_res.add_argument("--total-vram", action="store_true")
    p_res.add_argument("--free-vram", action="store_true")
    p_res.add_argument("--total-ram", action="store_true")
    p_res.add_argument("--limit", type=int, default=5)
    _add_hw_override_args(p_res)
    p_res.add_argument("--json", action="store_true")
    p_res.set_defaults(func=_cmd_research)

    # sync & search-hf
    p_sync = sub.add_parser("sync", help="Update model catalog from daily GitHub registry (HF + OpenRouter + Ollama)")
    p_sync.add_argument("--live", action="store_true", help="Query Hugging Face Hub API directly instead of daily registry")
    p_sync.add_argument("--limit", type=int, default=20, help="Max models for --live mode (default: 20)")
    p_sync.add_argument("--fast", action="store_true", help="Skip fetching individual config.json files in --live mode")
    p_sync.add_argument("--json", action="store_true")
    p_sync.set_defaults(func=_cmd_sync)

    p_shf = sub.add_parser("search-hf", help="Search any GGUF LLM live on Hugging Face Hub")
    p_shf.add_argument("query", help="Search keyword (e.g. 'gemma-4', 'qwen4', 'nemotron')")
    p_shf.add_argument("--limit", type=int, default=10)
    p_shf.add_argument("--add", action="store_true", help="Save matches to your custom catalog")
    _add_hw_override_args(p_shf)
    p_shf.add_argument("--json", action="store_true")
    p_shf.set_defaults(func=_cmd_search_hf)

    # bench
    p_b = sub.add_parser("bench", help="Run a real benchmark (llama-bench or Ollama)")
    p_b.add_argument("--gguf", default=None, help="Local GGUF file for llama-bench")
    p_b.add_argument("--ollama", default=None, help="Installed Ollama tag")
    p_b.add_argument("--host", default=None, help="Ollama server URL")
    p_b.add_argument("--prompt-tokens", type=int, default=512)
    p_b.add_argument("--gen-tokens", type=int, default=128)
    p_b.add_argument("--calibrate", action="store_true", help="Save rolling speed calibration factor")
    p_b.add_argument("--json", action="store_true")
    p_b.set_defaults(func=_cmd_bench)

    # doctor
    p_test = sub.add_parser("test", help="Check that a running model can use tools, as coding agents need")
    p_test.add_argument("--url", help="Server address (default: look for llama.cpp, LM Studio and Ollama on this PC)")
    p_test.add_argument("--model", help="Model to test, when the server offers several")
    p_test.add_argument("--agent", choices=list(HARNESS_NEEDS), help="Also check what this agent needs")
    p_test.add_argument("--timeout", type=float, default=180.0, help="Longest wait for one answer, in seconds (default: 180)")
    p_test.add_argument("--json", action="store_true", help="JSON output")
    p_test.set_defaults(func=_cmd_test)

    p_verify = sub.add_parser("verify", help="Run a model on this PC, check tool use, time it and share the result")
    p_verify.add_argument("model", nargs="?", help="Name of a model on this PC; leave out to list them")
    p_verify.add_argument("--engine", choices=["auto", *ENGINES], default="auto", help="Program that runs the model (default: the best installed)")
    p_verify.add_argument("--agent", choices=list(HARNESS_NEEDS), help="Note which coding agent you tried it with")
    p_verify.add_argument("--open", action="store_true", help="Open the sharing form in the browser")
    p_verify.add_argument("--json", action="store_true", help="JSON output")
    p_verify.set_defaults(func=_cmd_verify)

    p_explore = sub.add_parser("explore", help="Browse every model on Hugging Face by kind: trending, new, most liked or most downloaded")
    p_explore.add_argument("query", nargs="?", help="Only repositories matching this text")
    p_explore.add_argument("--kind", choices=list(EXPLORE_KINDS), default="text")
    p_explore.add_argument("--sort", choices=list(EXPLORE_SORTS), default="trending")
    p_explore.add_argument("--limit", type=int, default=20, help="How many (up to 100)")
    p_explore.add_argument("--json", action="store_true", help="Output as JSON")
    p_explore.set_defaults(func=_cmd_explore)

    p_follow = sub.add_parser("follow", help="Keep track of the models you use")
    p_follow.add_argument("model", nargs="?", help="Catalog name or Hugging Face repository; omit to list")
    p_follow.add_argument("--remove", action="store_true", help="Stop following it")
    p_follow.add_argument("--json", action="store_true", help="Output as JSON")
    p_follow.set_defaults(func=_cmd_follow)

    p_news = sub.add_parser("news", help="What changed for your graphics card, from what people reported")
    p_news.add_argument("--since", help="Only what is newer than this date (YYYY-MM-DD); default: your last look")
    p_news.add_argument("--offline", action="store_true", help="Use the last copy of the reports")
    p_news.add_argument("--json", action="store_true", help="Output as JSON")
    p_news.set_defaults(func=_cmd_news)

    p_doc = sub.add_parser("doctor", help="Find what holds this PC back without any error message (read only)")
    p_doc.add_argument("--measure", action="store_true", help="Time a memory copy and compare with last time")
    p_doc.add_argument("--model", help="Also time this model (a name from `wtl verify`); implies --measure")
    p_doc.add_argument("--engine", choices=["auto", *ENGINES], default="auto", help="Program that runs the model")
    p_doc.add_argument("--json", action="store_true", help="Output as JSON")
    p_doc.set_defaults(func=_cmd_doctor)

    cli_more.register(sub, _add_hw_override_args)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args_list = list(sys.argv[1:] if argv is None else argv)
    if not args_list:
        args_list = ["recommend"]
    args = parser.parse_args(args_list)
    for stream in (sys.stdout, sys.stderr):
        # A piped Windows stream is often cp1252: replace what it cannot encode instead of crashing.
        if hasattr(stream, "reconfigure") and (stream.encoding or "").lower().replace("-", "") != "utf8":
            stream.reconfigure(errors="replace")
    as_json = bool(getattr(args, "json", False))
    was_quiet = console.quiet
    console.quiet = was_quiet or as_json  # In JSON mode stdout only ever carries the JSON document.
    args.banner = args.command in _BANNER_COMMANDS and print_banner(console, __version__)
    try:
        return int(args.func(args))
    except (KeyError, OSError, ValueError, RuntimeError) as exc:
        message = str(exc.args[0]) if isinstance(exc, KeyError) and exc.args else str(exc)
        if as_json:
            _print_json({"error": message})
        else:
            console.print(Text.assemble(("Error: ", "bold red"), message))
        return 2 if isinstance(exc, UsageError) else 1
    except KeyboardInterrupt:
        return 130
    finally:
        console.quiet = was_quiet


if __name__ == "__main__":
    raise SystemExit(main())
