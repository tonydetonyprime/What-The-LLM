"""Sakura-themed Rich terminal CLI for What The LLM (`wtl` / `laf`)."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

from rich import box
from rich.columns import Columns
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from . import __version__
from .apps import recommend_apps
from .benchmark import run_llama_bench, run_ollama_bench
from .catalog import get_all_models, get_model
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
from .hf_sync import (
    get_hf_cache_status,
    maybe_auto_sync,
    search_huggingface_models,
    sync_from_registry,
    sync_huggingface_models,
)
from .models import FitResult, HardwareInfo, KvCacheType, ModelSpec
from .quant import QUANTS
from .service import (
    analyze_catalog,
    analyze_gguf,
    analyze_model,
    apply_hardware_overrides,
    build_proposals,
    compare_matrix,
    detect_hardware,
    research_model,
)
from .web import serve_web

console = Console()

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


def _print_json(data: Any) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False))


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
        console.print(f"[bold #ffaec9]What The LLM v{__version__}[/bold #ffaec9] [dim]• Scanning live hardware & model data...[/dim]")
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
            f"[{tier_style}]{tier_label}[/{tier_style}] ({f['n_gpu_layers']}/{f['total_layers']} GPU)\n"
            f"[bold green]{f['speed']['decode_tps']:.1f} tok/s[/bold green] • {f['memory']['gpu_total_gib']:.1f}G VRAM • ★ {f['score']:.0f}"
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
    table.add_column("Tok/s", justify="right")
    table.add_column("Speed", justify="left")
    table.add_column("Mode", justify="center")
    table.add_column("★", justify="right", style="bold")

    max_tps = max((r.speed.decode_tps for r in results), default=10.0) or 10.0
    for r in results:
        tier_label, tier_style = _TIER_STYLE[r.fit_tier]
        tps_txt = f"{r.speed.decode_tps:.1f}" if r.fit_tier != "too_large" else "[red]<1[/red]"
        ctx_k = f"{r.ctx_size // 1024}k" if r.ctx_size >= 1024 else str(r.ctx_size)
        vram_txt = f"{r.memory.gpu_total_gib:.1f}G" if r.n_gpu_layers > 0 else "—"
        ram_txt = f"{r.memory.ram_total_gib:.1f}G" if r.memory.ram_total_gib > 0.05 else "—"
        tag = " [dim](MoE)[/dim]" if (r.model.is_moe and "moe" not in r.model.name.lower()) else ""
        pct = min(100.0, (r.speed.decode_tps / max_tps) * 100.0)
        table.add_row(
            f"{r.model.name}{tag}\n[dim]{r.model.id}[/dim]",
            r.quant.name,
            f"{ctx_k}/{r.kv_cache_type}",
            f"{r.n_gpu_layers}/{r.total_layers}",
            vram_txt,
            ram_txt,
            tps_txt,
            _bar(pct, 8, "#ff7fa8"),
            Text(tier_label, style=tier_style),
            f"{r.score:.0f}",
        )
    console.print(table)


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
    summary.add_row(
        "Breakdown",
        f"[#ff7fa8]Weights {mem.weights_gib:.2f}G[/#ff7fa8] + [#38bdf8]KV {mem.kv_cache_gib:.2f}G[/#38bdf8]{mm_txt} + "
        f"[#a78bfa]Compute {mem.compute_buffer_gib:.2f}G[/#a78bfa] + [#f59e0b]Overhead {mem.runtime_overhead_gib:.2f}G[/#f59e0b] = [bold]{mem.total_gib:.2f} GiB[/bold]",
    )
    summary.add_row(
        "Placement",
        f"GPU: {mem.gpu_total_gib:.2f} / {fit.vram_budget_gib:.2f} GiB ({fit.n_gpu_layers}/{fit.total_layers} layers)  |  "
        f"RAM: {mem.ram_total_gib:.2f} / {fit.ram_budget_gib:.1f} GiB",
    )
    summary.add_row(
        "Roofline Speed",
        f"Decode: [bold green]{sp.decode_tps:.1f} tok/s[/bold green] ({sp.decode_tps_low:.1f}–{sp.decode_tps_high:.1f}) | "
        f"Prefill: ~{sp.prefill_tps:.0f} tok/s | Bottleneck: {sp.bottleneck} "
        f"(eff. {sp.effective_gpu_bw_gbps:.0f} GB/s GPU, {sp.effective_ram_bw_gbps:.1f} GB/s RAM)",
    )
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
    use_total_vram = True if args.total_vram else (cfg.use_total_vram if not args.free_vram else False)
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
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    cfg = load_config()
    hw = _resolve_hw(args)
    engine = args.engine or cfg.default_engine
    harness_choice = args.harness or cfg.default_harness
    use_total_vram = True if args.total_vram else (cfg.use_total_vram if not args.free_vram else False)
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
    return 0


def _cmd_apps(args: argparse.Namespace) -> int:
    cfg = load_config()
    hw = _resolve_hw(args)
    action = args.action
    use_case = args.use_case or cfg.default_use_case
    selected = args.app_id or cfg.default_app

    if action == "use":
        if not args.app_id:
            console.print("[red]Usage: wtl apps use <id|auto>[/red]")
            return 2
        val = coerce_config_value("default_app", args.app_id)
        cfg.default_app = val
        p = save_config(cfg)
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
            console.print("[red]Usage: wtl harness use <id|auto>[/red]")
            return 2
        val = coerce_config_value("default_harness", args.harness_id)
        cfg.default_harness = val
        p = save_config(cfg)
        console.print(f"[green]Default AI harness set to:[/green] [bold]{val}[/bold] [dim]({p})[/dim]")
        return 0

    fit = None
    if args.model:
        _, fit = analyze_model(args.model, hw=hw, config=cfg)

    if action == "list":
        recs = recommend_harnesses(hw=hw, use_case="all", engine=engine, fit=fit, ollama_host=cfg.ollama_host)
    elif action == "setup":
        if not args.harness_id:
            console.print("[red]Usage: wtl harness setup <harness_id> [--model <model_id>][/red]")
            return 2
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
    use_total_vram = True if args.total_vram else (cfg.use_total_vram if not args.free_vram else False)
    _, fit = analyze_model(
        model_id=args.model,
        hw=hw,
        ctx_size=args.ctx,
        quant_name=args.quant,
        kv_cache_type=args.kv,
        use_total_vram=use_total_vram,
        config=cfg,
    )
    plan = build_launch_plan(hw, fit, preferred_engine=args.engine or cfg.default_engine)
    if args.json:
        _print_json({"plan": plan.to_dict(), "fit": fit.to_dict()})
        return 0
    body = (
        f"Model:   [bold]{fit.model.name}[/bold] ({fit.quant.name}, ctx={fit.ctx_size}, {fit.n_gpu_layers}/{fit.total_layers} GPU)\n"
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
    use_total_vram = True if args.total_vram else (cfg.use_total_vram if not args.free_vram else False)
    _, fa = analyze_model(args.model_a, hw=hw, ctx_size=args.ctx, use_total_vram=use_total_vram, config=cfg)
    _, fb = analyze_model(args.model_b, hw=hw, ctx_size=args.ctx, use_total_vram=use_total_vram, config=cfg)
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
        ("GPU layers", f"{fa.n_gpu_layers}/{fa.total_layers}", f"{fb.n_gpu_layers}/{fb.total_layers}"),
        ("VRAM used", f"{fa.memory.gpu_total_gib:.2f} GiB", f"{fb.memory.gpu_total_gib:.2f} GiB"),
        ("MMProj (vision)", f"{fa.memory.mmproj_gib:.2f} GiB", f"{fb.memory.mmproj_gib:.2f} GiB"),
        ("Context / MaxGPU", f"{fa.ctx_size // 1024}k / {(fa.max_gpu_ctx or 0) // 1024}k", f"{fb.ctx_size // 1024}k / {(fb.max_gpu_ctx or 0) // 1024}k"),
        ("KV cache", f"{fa.kv_cache_type} ({fa.memory.kv_cache_gib:.2f} GiB)", f"{fb.kv_cache_type} ({fb.memory.kv_cache_gib:.2f} GiB)"),
        ("Decode speed", f"{fa.speed.decode_tps:.1f} tok/s", f"{fb.speed.decode_tps:.1f} tok/s"),
        ("Prefill speed", f"~{fa.speed.prefill_tps:.0f} tok/s", f"~{fb.speed.prefill_tps:.0f} tok/s"),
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
    )
    out_dir = Path(args.out)
    files = export_configs(fit, out_dir=out_dir, engine=engine, n_parallel=slots)
    console.print(Panel(
        "\n".join(f"• [bold green]{f}[/bold green]" for f in files),
        title=f"[bold #ff7fa8]Exported Launchers: {fit.model.name} ({fit.quant.name})[/bold #ff7fa8]",
        border_style="green",
    ))
    return 0


def _cmd_config(args: argparse.Namespace) -> int:
    action = args.action
    if action == "path":
        print(get_config_path())
        return 0
    if action == "reset":
        p = reset_config()
        console.print(f"[green]Configuration reset to defaults:[/green] {p}")
        return 0
    if action == "set":
        if not args.key or args.value is None:
            console.print("[red]Usage: wtl config set <key> <value>[/red]")
            return 2
        cfg = load_config()
        val = coerce_config_value(args.key, args.value)
        setattr(cfg, args.key, val)
        p = save_config(cfg)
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
            console.print("[red]Provide --from-gguf <file> OR at least <id> --params <billions>.[/red]")
            return 2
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
    console.print(f"[green]Model added:[/green] [bold]{spec.id}[/bold] ({spec.name}, {spec.params_b:.2f}B) -> {path}")
    return 0


def _cmd_remove_model(args: argparse.Namespace) -> int:
    if remove_custom_model(args.id):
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
    use_total_vram = True if args.total_vram else (cfg.use_total_vram if not args.free_vram else False)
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
            f"{tf['n_gpu_layers']}/{tf['total_layers']} GPU layers • [bold green]{tf['speed']['decode_tps']:.1f} tok/s[/bold green]\n"
            f"Sampling: temp=[bold]{ts.get('temperature')}[/bold], top_p={ts.get('top_p')}, top_k={ts.get('top_k')}, "
            f"min_p={ts.get('min_p')}, repeat_penalty={ts.get('repeat_penalty')}\n"
            f"[dim]{ts.get('note', '')}[/dim]\n\n"
            f"[bold green]{tf['recommendations']['llama.cpp']['command']}[/bold green]",
            title=f"[bold cyan]Top Verdict: {tf['model']['id']}[/bold cyan]",
            border_style="cyan",
        )
    )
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
        console.print("[red]Provide --gguf <file.gguf> or --ollama <tag> to run a real benchmark.[/red]")
        return 2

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
    if hw.ram.ddr_generation == "DDR4" and hw.ram.speed_mt_s and hw.ram.speed_mt_s <= 2400:
        checks.append(("RAM speed", "WARN", f"DDR4 {hw.ram.speed_mt_s} MT/s — check XMP/DOCP in BIOS to boost hybrid/CPU offload"))
    else:
        checks.append(("RAM speed", "OK", f"{hw.ram.ddr_generation or 'RAM'} {hw.ram.speed_mt_s or '?'} MT/s ({hw.ram.bandwidth_gbps:.1f} GB/s)"))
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

    if args.json:
        _print_json({"checks": [{"name": n, "status": s, "detail": d} for n, s, d in checks]})
        return 0

    tbl = Table(title="[bold #ff7fa8]What The LLM — System Doctor[/bold #ff7fa8]", box=box.ROUNDED, expand=True)
    tbl.add_column("Check", style="bold", width=20)
    tbl.add_column("Status", justify="center", width=8)
    tbl.add_column("Details")
    style_map = {"OK": "bold green", "WARN": "bold yellow", "INFO": "dim"}
    for name, status, detail in checks:
        tbl.add_row(name, Text(status, style=style_map[status]), detail)
    console.print(tbl)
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
    p_rec.add_argument("--quant", choices=list(QUANTS.keys()), default=None, help="Force quantization format")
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
    p_chk.add_argument("model", help="Model ID or Ollama tag (e.g. qwen3-4b, llama3.1-8b)")
    p_chk.add_argument("--ctx", type=int, default=None)
    p_chk.add_argument("--quant", choices=list(QUANTS.keys()), default=None)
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

    # run / vs / media
    p_run = sub.add_parser("run", help="Launch a model directly using your installed runner")
    p_run.add_argument("model", help="Model ID or tag")
    p_run.add_argument("--engine", choices=["auto", "ollama", "llama.cpp", "lmstudio"], default="auto")
    p_run.add_argument("--ctx", type=int, default=None)
    p_run.add_argument("--quant", choices=list(QUANTS.keys()), default=None)
    p_run.add_argument("--kv", choices=["f16", "q8_0", "q4_0"], default=None)
    p_run.add_argument("--dry-run", action="store_true", help="Print the exact launch command without running")
    p_run.add_argument("--total-vram", action="store_true")
    p_run.add_argument("--free-vram", action="store_true")
    _add_hw_override_args(p_run)
    p_run.add_argument("--json", action="store_true")
    p_run.set_defaults(func=_cmd_run)

    p_vs = sub.add_parser("vs", help="Compare two models side-by-side on your hardware")
    p_vs.add_argument("model_a", help="First model ID")
    p_vs.add_argument("model_b", help="Second model ID")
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
    p_exp.add_argument("model", help="Model ID or tag")
    p_exp.add_argument("--out", default="./wtl-export", help="Output folder (default: ./wtl-export)")
    p_exp.add_argument("--engine", choices=["all", "llama.cpp", "ollama", "lmstudio"], default=None)
    p_exp.add_argument("--ctx", type=int, default=None)
    p_exp.add_argument("--quant", choices=list(QUANTS.keys()), default=None)
    p_exp.add_argument("--kv", choices=["f16", "q8_0", "q4_0"], default=None)
    p_exp.add_argument("--priority", choices=["balanced", "quality", "speed", "context"], default=None)
    p_exp.add_argument("--total-vram", action="store_true")
    _add_hw_override_args(p_exp)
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
    p_cmp.add_argument("model", help="Model ID or tag")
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
    p_add.set_defaults(func=_cmd_add_model)

    p_rm = sub.add_parser("remove-model", help="Remove a custom model")
    p_rm.add_argument("id")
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
    p_doc = sub.add_parser("doctor", help="System diagnostics (PATH, GPU, RAM, disk, runtimes)")
    p_doc.add_argument("--json", action="store_true")
    p_doc.set_defaults(func=_cmd_doctor)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args_list = list(sys.argv[1:] if argv is None else argv)
    if not args_list:
        args_list = ["recommend"]
    args = parser.parse_args(args_list)
    try:
        return int(args.func(args))
    except (KeyError, FileNotFoundError, ValueError, RuntimeError) as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
