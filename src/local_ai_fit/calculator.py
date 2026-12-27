"""Physics-based memory sizing and roofline speed estimator for local LLMs.

Implements the exact formulas from:
- Google DeepMind "How to Scale Your Model" (roofline, KV cache, decode BW)
- Modular / BentoML "LLM Inference Handbook"
- EleutherAI "Transformer Math 101" (runtime overhead)
- Kipply "Transformer Inference Arithmetic"
- llama.cpp GGUF empirical bit-widths & Flash Attention memory layout
"""

from __future__ import annotations

import math

from .models import (
    FitResult,
    FitTier,
    GpuInfo,
    HardwareInfo,
    KvCacheType,
    MemoryBreakdown,
    ModelSpec,
    QuantSpec,
    SpeedEstimate,
)
from .quant import KV_BYTES_PER_ELEMENT, KV_DECODE_OVERHEAD, KV_QUALITY_FACTOR, find_model_file

_BYTES_PER_GIB = 1024.0 ** 3
_BYTES_PER_GB = 10.0 ** 9

# Typical overhead reserves so the OS/display server never stalls or swaps.
_GPU_CONTEXT_BASE_GIB = 0.45
_GPU_FRAGMENTATION_RATIO = 0.04
_RAM_OS_RESERVE_GIB = 2.0
_DEFAULT_UBATCH = 512
_LAZY_TABLE_GIB = 4.0


def compute_weights_bytes(model: ModelSpec, quant: QuantSpec) -> float:
    """Total weight footprint in bytes (exact file size when parsed from GGUF)."""
    if model.exact_file_size_gib is not None and (
        model.exact_quant is None or model.exact_quant.upper() == quant.name.upper()
    ):
        return model.exact_file_size_gib * _BYTES_PER_GIB
    published = find_model_file(model, quant.name)
    if published is not None:
        return float(published["size_gib"]) * _BYTES_PER_GIB
    # Empirical metadata / tensor header overhead (~35 MiB + scales with vocab)
    metadata_bytes = (25.0 + min(200.0, model.vocab_size / 2000.0)) * (1024.0 ** 2)
    return (model.params_b * 1e9) * (quant.bpw / 8.0) + metadata_bytes


def compute_kv_bytes(
    model: ModelSpec,
    ctx_size: int,
    kv_cache_type: KvCacheType = "f16",
    n_parallel: int = 1,
) -> tuple[float, float]:
    """Return (total_kv_bytes, bytes_per_token_kv) across all layers."""
    b_elem = KV_BYTES_PER_ELEMENT[kv_cache_type]

    if model.kv_elems_full is not None:
        # Exact per-layer layout read from the GGUF header.
        per_token = model.kv_elems_full * b_elem
        window_cells = 0
        if model.kv_elems_swa and model.sliding_window:
            # llama.cpp keeps window + one micro-batch, padded to 256 cells.
            window_cells = min(ctx_size, -(-(model.sliding_window + _DEFAULT_UBATCH) // 256) * 256)
        per_slot = (
            per_token * ctx_size
            + (model.kv_elems_swa or 0.0) * b_elem * window_cells
            + (model.recurrent_state_bytes or 0.0)
        )
        return per_slot * n_parallel, per_token

    if model.attention_type == "mla" and model.kv_lora_rank:
        # DeepSeek-V3 / R1 Multi-Latent Attention: caches compressed latent + RoPE key
        rope_dim = model.qk_rope_head_dim or 64
        per_token_per_layer = (model.kv_lora_rank + rope_dim) * b_elem
        bytes_per_token = model.n_layers * per_token_per_layer
        return bytes_per_token * ctx_size * n_parallel, bytes_per_token

    # Standard MHA / GQA / MQA: 2 (K & V) * n_kv_heads * head_dim * b_elem
    per_layer_per_token = 2.0 * model.n_kv_heads * model.head_dim * b_elem

    # Hybrid linear/DeltaNet + full-attention models (e.g. Qwen3.5 / Qwen4):
    # Only the full-attention layers store a growing KV cache; linear layers hold a fixed tiny state.
    if model.n_kv_layers is not None and 0 < model.n_kv_layers < model.n_layers:
        kv_layers = model.n_kv_layers
        linear_layers = model.n_layers - kv_layers
        # Fixed recurrent state per linear DeltaNet layer (~8 MiB)
        fixed_linear_state = linear_layers * 8.0 * (1024.0 ** 2)
        bytes_per_token = kv_layers * per_layer_per_token
        total = bytes_per_token * ctx_size * n_parallel + fixed_linear_state * n_parallel
        return total, bytes_per_token

    if model.sliding_window and model.sliding_window < ctx_size:
        global_layers = (
            model.n_global_layers
            if model.n_global_layers is not None
            else max(1, model.n_layers // 6)
        )
        local_layers = max(0, model.n_layers - global_layers)
        local_ctx = model.sliding_window
        total = (
            global_layers * per_layer_per_token * ctx_size
            + local_layers * per_layer_per_token * local_ctx
        ) * n_parallel
        avg_per_token = total / max(1, ctx_size * n_parallel)
        return total, avg_per_token

    bytes_per_token = model.n_layers * per_layer_per_token
    return bytes_per_token * ctx_size * n_parallel, bytes_per_token


def compute_activation_buffer_bytes(
    model: ModelSpec,
    ctx_size: int,
    flash_attn: bool,
    n_ubatch: int = 512,
) -> float:
    """Working compute buffer (activations / scratchpad) in bytes."""
    # Base scratchpad scales with hidden dimension and micro-batch size.
    base = max(96.0 * (1024.0 ** 2), n_ubatch * model.n_embd * 4.0 * 12.0)
    if flash_attn:
        # Flash Attention keeps attention scores in SRAM tiles -> near-linear memory
        return base + ctx_size * model.n_embd * 2.0
    # Without Flash Attention, attention score matrix grows with ubatch * ctx
    attn_heads_est = max(model.n_kv_heads, model.n_embd // max(1, model.head_dim))
    score_matrix = attn_heads_est * min(ctx_size, 16384) * min(n_ubatch, 512) * 4.0
    return base + score_matrix


def effective_vram_budget(
    hw: HardwareInfo,
    use_total_vram: bool = False,
    vram_reserve_gib: float = 0.0,
) -> float:
    """Return usable VRAM budget in GiB (respecting current free VRAM and user reserve)."""
    if not hw.gpus:
        return 0.0
    if use_total_vram:
        # Even when closing background apps, Windows/Linux display uses ~0.35 GiB
        base = hw.total_vram_gib - (0.0 if hw.primary_gpu and hw.primary_gpu.unified_memory else 0.35)
    else:
        base = hw.total_free_vram_gib
    return max(0.0, base - max(0.0, vram_reserve_gib))


def effective_ram_budget(
    hw: HardwareInfo,
    use_total_ram: bool = False,
    ram_reserve_gib: float = _RAM_OS_RESERVE_GIB,
) -> float:
    if use_total_ram:
        return max(0.0, hw.ram.total_gib - max(0.0, ram_reserve_gib))
    return max(0.0, hw.ram.available_gib - min(0.5, max(0.0, ram_reserve_gib)))


def _estimate_gpu_efficiency(gpu: GpuInfo | None, quant: QuantSpec, kv_type: KvCacheType) -> float:
    """Real-world achieved fraction of theoretical GPU VRAM bandwidth during decode."""
    if gpu is None:
        return 0.0
    base = 0.78 if gpu.has_tensor_cores else 0.70
    if gpu.vendor == "apple":
        base = 0.76
    elif gpu.vendor in ("amd", "intel"):
        base = 0.68
    return base * quant.decode_efficiency * KV_DECODE_OVERHEAD[kv_type]


def _estimate_ram_efficiency(hw: HardwareInfo, quant: QuantSpec) -> float:
    """Achieved fraction of theoretical DDR bandwidth for llama.cpp CPU decode."""
    base = 0.65 if hw.cpu.avx512 else (0.58 if hw.cpu.avx2 else 0.42)
    return base * min(1.0, quant.decode_efficiency * 1.02)


def _estimate_compute_tflops(gpu: GpuInfo | None, hw: HardwareInfo) -> float:
    """Rough effective FP16/mixed prefill throughput in TFLOPs."""
    if gpu is not None:
        # Scale loosely by bandwidth & tensor cores for realistic llama.cpp prefill
        if gpu.has_tensor_cores:
            return max(2.0, gpu.bandwidth_gbps * 0.065)
        return max(0.8, gpu.bandwidth_gbps * 0.025)
    # CPU-only prefill
    cores = max(1, hw.cpu.physical_cores)
    return cores * (0.16 if hw.cpu.avx512 else (0.09 if hw.cpu.avx2 else 0.04))


def estimate_fit(
    hw: HardwareInfo,
    model: ModelSpec,
    quant: QuantSpec,
    ctx_size: int | None = None,
    kv_cache_type: KvCacheType = "f16",
    flash_attn: bool | None = None,
    n_parallel: int = 1,
    n_ubatch: int = 512,
    use_total_vram: bool = False,
    use_total_ram: bool = False,
    vram_reserve_gib: float = 0.0,
    ram_reserve_gib: float = _RAM_OS_RESERVE_GIB,
    calibration_factor: float = 1.0,
    include_vision: bool = True,
) -> FitResult:
    """Compute exact VRAM/RAM split, max GPU layers, fit tier, and speed estimate."""
    gpu = hw.primary_gpu
    target_ctx = min(model.max_ctx, ctx_size if ctx_size is not None else model.recommended_ctx)
    use_fa = (gpu.supports_flash_attn if gpu else False) if flash_attn is None else flash_attn
    if gpu and not gpu.supports_flash_attn and flash_attn is None:
        use_fa = False

    # Quantized KV cache in llama.cpp requires Flash Attention.
    warnings: list[str] = []
    if kv_cache_type != "f16" and not use_fa:
        warnings.append(
            f"KV cache {kv_cache_type} requires Flash Attention; falling back to f16"
        )
        kv_cache_type = "f16"

    weights_bytes = compute_weights_bytes(model, quant)
    mmproj_gib = model.mmproj_gib if (include_vision and model.mmproj_gib > 0) else 0.0
    if include_vision and mmproj_gib == 0.0 and "vision" in model.use_cases:
        # Sensible conservative estimate for multimodal vision projector (mmproj)
        mmproj_gib = 0.65 if model.params_b < 10 else 0.95
    mmproj_bytes = mmproj_gib * _BYTES_PER_GIB
    # Per-layer / n-gram embedding tables stay on the host; llama.cpp reads them from disk
    # on demand above 4 GiB (--lazy-mode auto), so only smaller ones need resident RAM.
    lookup_bytes = weights_bytes * min(0.95, (model.lookup_params_b or 0.0) / max(0.01, model.params_b))
    lookup_ram_bytes = lookup_bytes if lookup_bytes <= _LAZY_TABLE_GIB * _BYTES_PER_GIB else 0.0
    file_bytes = weights_bytes
    weights_bytes -= lookup_bytes
    kv_bytes, bytes_per_token_kv = compute_kv_bytes(model, target_ctx, kv_cache_type, n_parallel)
    compute_bytes = compute_activation_buffer_bytes(model, target_ctx, use_fa, n_ubatch)

    # Approximate share of non-block weights (token embeddings + LM output head)
    embed_share = min(0.22, max(0.04, (model.vocab_size * model.n_embd * 2.0 * (quant.bpw / 16.0)) / max(1.0, weights_bytes)))
    layer_weights_total = weights_bytes * (1.0 - embed_share)
    non_layer_bytes = weights_bytes * embed_share
    bytes_per_layer_w = layer_weights_total / max(1, model.n_layers)
    bytes_per_layer_kv = kv_bytes / max(1, model.n_layers)

    vram_budget_gib = effective_vram_budget(
        hw, use_total_vram=use_total_vram, vram_reserve_gib=vram_reserve_gib
    )
    ram_budget_gib = effective_ram_budget(
        hw, use_total_ram=use_total_ram, ram_reserve_gib=ram_reserve_gib
    )

    # Runtime overhead on GPU (CUDA/Metal/Vulkan context + fragmentation margin)
    gpu_base_overhead_bytes = (_GPU_CONTEXT_BASE_GIB * _BYTES_PER_GIB) if gpu else 0.0
    gpu_budget_bytes = vram_budget_gib * _BYTES_PER_GIB
    usable_for_model_bytes = max(
        0.0,
        (gpu_budget_bytes - gpu_base_overhead_bytes - compute_bytes - mmproj_bytes) / (1.0 + _GPU_FRAGMENTATION_RATIO),
    )

    # Layer-by-layer placement: reserve output/embed layer on GPU when doing full offload
    full_model_bytes = weights_bytes + kv_bytes
    if gpu is None or gpu_budget_bytes <= (gpu_base_overhead_bytes + compute_bytes + bytes_per_layer_w):
        n_gpu_layers = 0
    elif full_model_bytes <= usable_for_model_bytes:
        n_gpu_layers = model.n_layers
    else:
        # Leave embed/LM head in RAM when partially offloading to keep extra layers on GPU
        per_layer_total = bytes_per_layer_w + bytes_per_layer_kv
        n_gpu_layers = int(math.floor(usable_for_model_bytes / max(1.0, per_layer_total)))
        n_gpu_layers = max(0, min(model.n_layers - 1, n_gpu_layers))

    # MoE alternative to a layer split: keep attention, KV and dense weights on the GPU and
    # leave only the experts of the first N layers in RAM (llama.cpp --n-cpu-moe N).
    n_cpu_moe = 0
    expert_bytes = file_bytes * model.eff_expert_params_b / max(0.01, model.params_b)
    moe_layers = max(1, model.n_layers - model.n_dense_lead)
    if gpu is not None and n_gpu_layers < model.n_layers and expert_bytes > 0:
        room = usable_for_model_bytes - (weights_bytes - expert_bytes) - kv_bytes
        if room >= 0:
            on_gpu = min(moe_layers, int(room // (expert_bytes / moe_layers)))
            n_cpu_moe = model.n_dense_lead + moe_layers - on_gpu
            n_gpu_layers = model.n_layers
    cpu_expert_bytes = expert_bytes * max(0, n_cpu_moe - model.n_dense_lead) / moe_layers

    gpu_frac = n_gpu_layers / max(1, model.n_layers)
    if n_gpu_layers == model.n_layers:
        gpu_w_bytes = weights_bytes - cpu_expert_bytes
        gpu_kv_bytes = kv_bytes
        ram_w_bytes = cpu_expert_bytes
        ram_kv_bytes = 0.0
        gpu_overhead_bytes = gpu_base_overhead_bytes + (gpu_w_bytes + gpu_kv_bytes) * _GPU_FRAGMENTATION_RATIO
    elif n_gpu_layers > 0:
        gpu_w_bytes = layer_weights_total * gpu_frac
        gpu_kv_bytes = kv_bytes * gpu_frac
        ram_w_bytes = weights_bytes - gpu_w_bytes
        ram_kv_bytes = kv_bytes - gpu_kv_bytes
        gpu_overhead_bytes = gpu_base_overhead_bytes + (gpu_w_bytes + gpu_kv_bytes) * _GPU_FRAGMENTATION_RATIO
    else:
        gpu_w_bytes = 0.0
        gpu_kv_bytes = 0.0
        ram_w_bytes = weights_bytes
        ram_kv_bytes = kv_bytes
        gpu_overhead_bytes = 0.0

    gpu_total_bytes = (gpu_w_bytes + gpu_kv_bytes + compute_bytes + gpu_overhead_bytes + mmproj_bytes) if n_gpu_layers > 0 else 0.0
    ram_total_bytes = ram_w_bytes + ram_kv_bytes + lookup_ram_bytes + ((compute_bytes + mmproj_bytes) if n_gpu_layers == 0 else 0.0)
    total_bytes = weights_bytes + lookup_ram_bytes + kv_bytes + compute_bytes + gpu_overhead_bytes + mmproj_bytes

    memory = MemoryBreakdown(
        weights_gib=file_bytes / _BYTES_PER_GIB,
        kv_cache_gib=kv_bytes / _BYTES_PER_GIB,
        compute_buffer_gib=compute_bytes / _BYTES_PER_GIB,
        runtime_overhead_gib=gpu_overhead_bytes / _BYTES_PER_GIB,
        total_gib=total_bytes / _BYTES_PER_GIB,
        bytes_per_layer_weights=bytes_per_layer_w,
        bytes_per_layer_kv=bytes_per_layer_kv,
        bytes_per_token_kv=bytes_per_token_kv,
        gpu_weights_gib=gpu_w_bytes / _BYTES_PER_GIB,
        gpu_kv_gib=gpu_kv_bytes / _BYTES_PER_GIB,
        gpu_total_gib=gpu_total_bytes / _BYTES_PER_GIB,
        ram_weights_gib=ram_w_bytes / _BYTES_PER_GIB,
        ram_kv_gib=ram_kv_bytes / _BYTES_PER_GIB,
        ram_total_gib=ram_total_bytes / _BYTES_PER_GIB,
        mmproj_gib=mmproj_gib,
        lookup_gib=lookup_bytes / _BYTES_PER_GIB,
    )

    vram_util_pct = (memory.gpu_total_gib / vram_budget_gib * 100.0) if vram_budget_gib > 0 else 0.0

    # Determine fit tier
    if memory.ram_total_gib > ram_budget_gib:
        fit_tier: FitTier = "too_large"
        warnings.append(
            f"Needs {memory.ram_total_gib:.1f} GiB RAM but only ~{ram_budget_gib:.1f} GiB available (would swap to disk!)"
        )
    elif n_cpu_moe > 0:
        fit_tier = "hybrid"
        warnings.append(
            f"Experts of {n_cpu_moe}/{model.n_layers} layers stay in RAM (--n-cpu-moe {n_cpu_moe}); everything else runs on the GPU"
        )
    elif n_gpu_layers == model.n_layers:
        if vram_util_pct <= 88.0:
            fit_tier = "optimal_gpu"
        else:
            fit_tier = "tight_gpu"
            warnings.append(
                f"Uses {vram_util_pct:.0f}% of VRAM budget; close heavy apps or lower ctx / quantize KV cache for safety"
            )
    elif n_gpu_layers > 0:
        fit_tier = "hybrid"
        warnings.append(
            f"Hybrid split ({n_gpu_layers}/{model.n_layers} layers on GPU): RAM bandwidth limits decode speed"
        )
    else:
        fit_tier = "cpu_only"
        warnings.append("CPU-only mode: decode speed will be bound by system RAM bandwidth")

    # Disk space sanity warning
    if hw.disk.free_gib > 0 and memory.weights_gib + 1.0 > hw.disk.free_gib:
        warnings.append(
            f"Low disk space ({hw.disk.free_gib:.1f} GiB free vs {memory.weights_gib:.1f} GiB model file)"
        )

    # Warning for unified memory / older GPUs / MoE
    if model.is_moe and n_cpu_moe == 0 and fit_tier in ("hybrid", "cpu_only"):
        warnings.append(
            f"MoE ({model.eff_active_params_b:.1f}B active / {model.params_b:.1f}B total): stays fast despite offload!"
        )
    if lookup_bytes > lookup_ram_bytes:
        warnings.append(
            f"{lookup_bytes / _BYTES_PER_GIB:.1f} GiB of n-gram embedding tables are read from disk on demand: keep this model on an SSD"
        )
    if model.has_mtp:
        warnings.append("This file has a built-in predictor (MTP): apps that use it can answer several times faster than estimated")
    if model.compute_multiplier > 1.05:
        warnings.append(f"Looped architecture: about {model.compute_multiplier:.1f}x more compute per token than its size suggests")
    if quant.needs_imatrix:
        warnings.append(f"{quant.name} needs an imatrix-calibrated GGUF (e.g. bartowski/unsloth) for best quality")
    if not use_fa and target_ctx >= 8192:
        warnings.append("Flash Attention is off at >=8k context: memory & prefill speed will suffer")
    if not use_total_vram and gpu and gpu.vram_used_gib >= 1.0:
        warnings.append(
            f"{gpu.vram_used_gib:.1f} GiB VRAM currently used by other apps (re-run with --total-vram for max potential)"
        )

    # --- Roofline Speed Estimate (Decode = memory-bandwidth bound) ---
    # For MoE models, only active weights are streamed per generated token.
    active_ratio = min(1.0, model.eff_active_params_b / max(0.01, model.params_b - (model.lookup_params_b or 0.0)))
    loop_factor = max(1.0, model.compute_multiplier)
    # Assume average context fill during a real chat session is ~50% of max ctx (capped for realism).
    avg_kv_read_bytes = min(kv_bytes, kv_bytes * 0.5)

    # Asymmetric multi-GPU: harmonic-weighted effective bandwidth across GPUs proportional to VRAM share
    if len(hw.gpus) > 1:
        total_v = sum(max(0.1, g.vram_total_gib) for g in hw.gpus)
        inv_sum = sum((max(0.1, g.vram_total_gib) / total_v) / max(1.0, g.bandwidth_gbps) for g in hw.gpus)
        combined_bw = 1.0 / max(1e-6, inv_sum)
        # Small inter-GPU PCIe/NVLink sync factor
        eff_gpu_bw_gbps = combined_bw * _estimate_gpu_efficiency(gpu, quant, kv_cache_type) * 0.90
        warnings.append(
            f"Multi-GPU ({len(hw.gpus)} GPUs): asymmetric VRAM-weighted BW ~{combined_bw:.0f} GB/s"
        )
    else:
        eff_gpu_bw_gbps = (gpu.bandwidth_gbps * _estimate_gpu_efficiency(gpu, quant, kv_cache_type)) if gpu else 0.0
    eff_ram_bw_gbps = hw.ram.bandwidth_gbps * _estimate_ram_efficiency(hw, quant)

    active_gpu_gb = ((gpu_w_bytes * active_ratio * loop_factor) + (avg_kv_read_bytes * gpu_frac)) / _BYTES_PER_GB
    active_ram_gb = ((ram_w_bytes * active_ratio * loop_factor) + (avg_kv_read_bytes * (1.0 - gpu_frac))) / _BYTES_PER_GB

    # Share of the expert weights streamed for each generated token.
    idle_b = max(0.0, model.params_b - (model.lookup_params_b or 0.0) - model.eff_active_params_b)
    expert_use = max(0.0, 1.0 - idle_b / model.eff_expert_params_b) if model.eff_expert_params_b > 0 else 1.0

    t_decode = 0.0
    bottleneck = "gpu_bandwidth"
    if n_cpu_moe > 0:
        gpu_expert_bytes = expert_bytes - cpu_expert_bytes
        dense_bytes = weights_bytes - expert_bytes
        t_gpu = (dense_bytes + gpu_expert_bytes * expert_use + avg_kv_read_bytes) / _BYTES_PER_GB / max(1.0, eff_gpu_bw_gbps)
        t_ram = (cpu_expert_bytes * expert_use) / _BYTES_PER_GB / max(1.0, eff_ram_bw_gbps)
        # One GPU -> CPU -> GPU round trip per offloaded layer.
        t_decode = t_gpu + t_ram + 0.0012 + n_cpu_moe * 0.00005
        bottleneck = "ram_bandwidth" if t_ram > t_gpu else "gpu_bandwidth"
    elif n_gpu_layers == model.n_layers and eff_gpu_bw_gbps > 0:
        t_decode = active_gpu_gb / eff_gpu_bw_gbps
        bottleneck = "gpu_bandwidth"
    elif n_gpu_layers == 0:
        t_decode = active_ram_gb / max(1.0, eff_ram_bw_gbps)
        bottleneck = "ram_bandwidth"
    else:
        # Hybrid: stream GPU share over VRAM BW, RAM share over DDR BW, plus PCIe sync per token
        pcie_factor = 1.0
        if gpu and gpu.pcie_gen and gpu.pcie_width:
            # Gen3 x16 ~= 15.75 GB/s; Gen4 x16 ~= 31.5 GB/s
            link_gbps = (0.985 * (2 ** max(0, gpu.pcie_gen - 3)) * gpu.pcie_width) if gpu.pcie_gen >= 3 else 4.0
            pcie_factor = max(0.0, (model.n_embd * 4.0 * 2.0) / _BYTES_PER_GB) / max(1.0, link_gbps)
        t_gpu = active_gpu_gb / max(1.0, eff_gpu_bw_gbps)
        t_ram = active_ram_gb / max(1.0, eff_ram_bw_gbps)
        # Per-token host-device barrier latency (~0.8-2.5ms)
        t_sync = 0.0012 + pcie_factor
        t_decode = t_gpu + t_ram + t_sync
        bottleneck = "pcie_hybrid" if t_ram >= t_gpu * 0.4 else "gpu_bandwidth"

    if fit_tier == "too_large":
        t_decode *= 8.0  # Disk swap penalty
        bottleneck = "disk_swap"

    # Tiny fixed kernel launch overhead per token (~0.6ms on GPU)
    t_decode += 0.0006 if n_gpu_layers > 0 else 0.001
    cal = max(0.2, min(5.0, calibration_factor))
    decode_tps = (1.0 / max(1e-4, t_decode)) * cal
    # Always a range. Uncalibrated, the real speeds measured so far were 10 to 35% above the
    # estimate; the 20% below is our own margin for other PCs. A calibration narrows it.
    low, high = (0.90, 1.10) if cal != 1.0 else (0.80, 1.35)
    decode_tps_low, decode_tps_high = decode_tps * low, decode_tps * high

    # --- Prefill Speed Estimate (compute bound) ---
    # FLOPs per prompt token ~= 2 * active_params
    eff_tflops = _estimate_compute_tflops(gpu if n_gpu_layers > 0 else None, hw)
    if n_gpu_layers > 0 and (n_gpu_layers < model.n_layers or n_cpu_moe > 0):
        cpu_tf = _estimate_compute_tflops(None, hw)
        on_card = gpu_frac
        if n_cpu_moe > 0:  # Every layer is on the card, but the experts left in RAM are not computed there at full speed.
            in_ram = cpu_expert_bytes * expert_use
            on_card = 1.0 - in_ram / max(1.0, (weights_bytes - expert_bytes) + expert_bytes * expert_use)
        eff_tflops = (eff_tflops * on_card) + (cpu_tf * (1.0 - on_card))
        eff_tflops *= 0.65
    prefill_tps = (eff_tflops * 1e12) / max(1.0, 2.0 * model.eff_active_params_b * loop_factor * 1e9)
    if fit_tier == "too_large":
        prefill_tps *= 0.1

    # --- Composite Score (0..100) ---
    fit_bonus = {
        "optimal_gpu": 1.00,
        "tight_gpu": 0.94,
        "hybrid": 0.72,
        "cpu_only": 0.50,
        "too_large": 0.08,
    }[fit_tier]
    eff_quality = model.quality_rank * quant.quality_score * KV_QUALITY_FACTOR[kv_cache_type]
    # Smooth speed utility: 30+ TPS = near-1.0, 10 TPS = ~0.65, 2 TPS = ~0.25
    speed_score = min(100.0, (math.log1p(decode_tps) / math.log1p(55.0)) * 100.0)
    ctx_score = min(100.0, (math.log2(max(512, target_ctx)) / math.log2(32768)) * 100.0)

    score = (0.48 * eff_quality + 0.34 * speed_score + 0.18 * ctx_score) * fit_bonus

    return FitResult(
        model=model,
        quant=quant,
        ctx_size=target_ctx,
        kv_cache_type=kv_cache_type,
        flash_attn=use_fa,
        n_gpu_layers=n_gpu_layers,
        total_layers=model.n_layers,
        fit_tier=fit_tier,
        memory=memory,
        speed=SpeedEstimate(
            decode_tps=decode_tps,
            decode_tps_low=decode_tps_low,
            decode_tps_high=decode_tps_high,
            prefill_tps=prefill_tps,
            bottleneck=bottleneck,
            effective_gpu_bw_gbps=eff_gpu_bw_gbps,
            effective_ram_bw_gbps=eff_ram_bw_gbps,
        ),
        vram_budget_gib=vram_budget_gib,
        ram_budget_gib=ram_budget_gib,
        vram_utilization_pct=vram_util_pct,
        score=score,
        warnings=warnings,
        n_cpu_moe=n_cpu_moe,
        n_parallel=n_parallel,
        card_vram_gib=hw.total_vram_gib if hw.gpus else 0.0,
    )
