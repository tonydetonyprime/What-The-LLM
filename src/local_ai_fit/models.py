"""Core data models for hardware, LLMs, memory sizing, and engine configs.

All memory quantities use binary GiB (1 GiB = 1024^3 bytes) internally unless
explicitly suffixed with ``_gb`` (decimal GB = 10^9 bytes) or ``_bytes``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

AttentionType = Literal["mha", "gqa", "mqa", "mla"]
FitTier = Literal["optimal_gpu", "tight_gpu", "hybrid", "cpu_only", "too_large"]
EngineName = Literal["llama.cpp", "ollama", "lmstudio"]
KvCacheType = Literal["f16", "q8_0", "q4_0"]
UseCase = Literal["general", "coding", "reasoning", "vision", "fast", "all"]


@dataclass(slots=True)
class GpuInfo:
    index: int
    name: str
    vendor: str  # nvidia, amd, intel, apple, unknown
    vram_total_gib: float
    vram_free_gib: float
    vram_used_gib: float
    bandwidth_gbps: float
    bandwidth_estimated: bool = False
    compute_capability: str | None = None
    driver_version: str | None = None
    pcie_gen: int | None = None
    pcie_width: int | None = None
    power_limit_w: float | None = None
    temp_c: int | None = None
    utilization_pct: int | None = None
    source_tool: str | None = None  # nvidia-smi | amd-smi | rocm-smi | xpu-smi | sysctl | wmi | vulkaninfo
    unified_memory: bool = False
    has_tensor_cores: bool = False
    supports_flash_attn: bool = True
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class CpuInfo:
    name: str
    physical_cores: int
    logical_cores: int
    avx2: bool = False
    avx512: bool = False
    arch: str = "x86_64"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class RamInfo:
    total_gib: float
    available_gib: float
    speed_mt_s: int | None = None
    channels_estimated: int = 2
    ddr_generation: str | None = None
    bandwidth_gbps: float = 35.0
    bandwidth_estimated: bool = True
    layout_note: str | None = None  # e.g. "Asymmetric flex-mode: ChA 8G / ChB 24G"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class DiskInfo:
    path: str
    total_gib: float
    free_gib: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class DetectedRuntimes:
    ollama_path: str | None = None
    llama_cli_path: str | None = None
    llama_server_path: str | None = None
    llama_bench_path: str | None = None
    lmstudio_path: str | None = None
    atomic_chat_path: str | None = None
    unsloth_path: str | None = None
    herdr_path: str | None = None
    jan_path: str | None = None
    koboldcpp_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class HardwareInfo:
    os_name: str
    os_version: str
    cpu: CpuInfo
    ram: RamInfo
    gpus: list[GpuInfo]
    disk: DiskInfo
    runtimes: DetectedRuntimes = field(default_factory=DetectedRuntimes)

    @property
    def primary_gpu(self) -> GpuInfo | None:
        if not self.gpus:
            return None
        return max(self.gpus, key=lambda g: g.vram_total_gib)

    @property
    def total_vram_gib(self) -> float:
        return sum(g.vram_total_gib for g in self.gpus)

    @property
    def total_free_vram_gib(self) -> float:
        return sum(g.vram_free_gib for g in self.gpus)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["total_vram_gib"] = round(self.total_vram_gib, 2)
        data["total_free_vram_gib"] = round(self.total_free_vram_gib, 2)
        return data


@dataclass(slots=True)
class QuantSpec:
    name: str
    bpw: float  # Real average bits per weight (e.g. Q4_K_M ~ 4.89, Q8_0 ~ 8.50)
    quality_score: float  # 0..1 relative retention vs BF16
    decode_efficiency: float  # Relative throughput multiplier (IQ quants pay dequant cost)
    needs_imatrix: bool = False
    description: str = ""
    base: str | None = None  # Reference quant for published variants (e.g. UD-Q4_K_XL -> Q4_K_M)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ModelSpec:
    id: str
    name: str
    family: str
    params_b: float  # Total parameters in billions
    n_layers: int
    n_kv_heads: int
    head_dim: int
    n_embd: int
    max_ctx: int
    use_cases: list[str] = field(default_factory=list)
    active_params_b: float | None = None  # For MoE; defaults to params_b
    is_moe: bool = False
    n_experts: int | None = None
    n_active_experts: int | None = None
    attention_type: AttentionType = "gqa"
    # Multi-Latent Attention (DeepSeek-V3 / R1)
    kv_lora_rank: int | None = None
    qk_rope_head_dim: int | None = None
    # Hybrid sliding-window attention (e.g. Gemma 3/4: local : global)
    sliding_window: int | None = None
    n_global_layers: int | None = None
    # Hybrid linear + full attention (e.g. Qwen3.5 / Qwen4 DeltaNet: only full layers keep growing KV cache)
    n_kv_layers: int | None = None
    # Metadata for exact engine commands & freshness
    vocab_size: int = 128256
    ollama_tag: str | None = None
    hf_gguf_repo: str | None = None
    lmstudio_search: str | None = None
    quality_rank: float = 70.0  # 0..100 rough capability benchmark tier
    score_source: str = "curated"  # curated (our ordering) | estimated (by size)
    mmproj_gib: float = 0.0  # Extra VRAM for vision/audio encoder projector when active
    recommended_ctx: int = 8192
    release_date: str | None = None  # YYYY-MM
    source: str = "builtin"  # builtin | hf_live | custom
    downloads: int | None = None
    notes: str = ""
    exact_file_size_gib: float | None = None  # Set when inspecting a real .gguf
    exact_quant: str | None = None
    # Exact KV layout summed over layers, read from GGUF headers (K + V elements per cached token).
    kv_elems_full: float | None = None  # Layers whose cache grows with the full context
    kv_elems_swa: float | None = None  # Sliding-window layers (cache capped at the window)
    recurrent_state_bytes: float | None = None  # Fixed Mamba / DeltaNet state per sequence
    expert_params_b: float | None = None  # Routed MoE expert weights (offloadable with --n-cpu-moe)
    n_dense_lead: int = 0  # Leading dense layers before the first MoE layer
    # Per-layer / n-gram embedding tables: looked up in RAM or on SSD, never streamed per token
    lookup_params_b: float | None = None
    compute_multiplier: float = 1.0  # Looped models run part of their layers several times per token
    # Published GGUF files with exact sizes: {"quant", "base_quant", "file", "size_gib", "parts"}
    files: list[dict[str, Any]] = field(default_factory=list)
    mmproj_file: str | None = None
    local_path: str | None = None
    author_sampling: dict[str, Any] | None = None  # Defaults published by the model author
    supports_tools: bool | None = None  # From the chat template (None = unknown)
    supports_thinking: bool | None = None
    thinking_switch: bool = False  # Chat template accepts `enable_thinking`
    has_mtp: bool = False  # Embedded multi-token-prediction head (built-in speculative decoding)
    license: str | None = None

    @property
    def eff_active_params_b(self) -> float:
        return self.active_params_b if self.active_params_b is not None else self.params_b

    @property
    def eff_expert_params_b(self) -> float:
        """Routed expert weights in billions (exact when known, else derived from active params)."""
        if self.expert_params_b is not None:
            return min(self.expert_params_b, self.params_b)
        if not self.is_moe or self.active_params_b is None or self.active_params_b >= self.params_b:
            return 0.0
        idle = self.params_b - (self.lookup_params_b or 0.0) - self.active_params_b
        used = (self.n_active_experts or 0) / self.n_experts if self.n_experts else 0.0
        return min(self.params_b * 0.98, idle / max(0.05, 1.0 - used))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class MemoryBreakdown:
    weights_gib: float
    kv_cache_gib: float
    compute_buffer_gib: float
    runtime_overhead_gib: float
    total_gib: float
    bytes_per_layer_weights: float
    bytes_per_layer_kv: float
    bytes_per_token_kv: float
    gpu_weights_gib: float
    gpu_kv_gib: float
    gpu_total_gib: float
    ram_weights_gib: float
    ram_kv_gib: float
    ram_total_gib: float
    mmproj_gib: float = 0.0
    lookup_gib: float = 0.0  # Embedding tables kept off the GPU

    def to_dict(self) -> dict[str, Any]:
        return {k: round(v, 4) if isinstance(v, float) else v for k, v in asdict(self).items()}


@dataclass(slots=True)
class SpeedEstimate:
    decode_tps: float
    decode_tps_low: float
    decode_tps_high: float
    prefill_tps: float
    bottleneck: str  # gpu_bandwidth, ram_bandwidth, pcie_hybrid, compute, disk_swap
    effective_gpu_bw_gbps: float
    effective_ram_bw_gbps: float

    def range_text(self) -> str:
        """The estimated tokens a second as ``low–high``, never as a single figure."""
        return "–".join(f"{v:.1f}" if v < 10 else f"{v:.0f}" for v in (self.decode_tps_low, self.decode_tps_high))

    def to_dict(self) -> dict[str, Any]:
        return {k: round(v, 2) if isinstance(v, float) else v for k, v in asdict(self).items()}


@dataclass(slots=True)
class EngineCommand:
    engine: EngineName
    command: str
    extra_config: str | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class FitResult:
    model: ModelSpec
    quant: QuantSpec
    ctx_size: int
    kv_cache_type: KvCacheType
    flash_attn: bool
    n_gpu_layers: int
    total_layers: int
    fit_tier: FitTier
    memory: MemoryBreakdown
    speed: SpeedEstimate
    vram_budget_gib: float
    ram_budget_gib: float
    vram_utilization_pct: float
    score: float  # 0..100 composite score (fit + quality + speed + context)
    warnings: list[str] = field(default_factory=list)
    recommendations: dict[str, EngineCommand] = field(default_factory=dict)
    sampling: dict[str, Any] | None = None
    max_gpu_ctx: int | None = None
    n_cpu_moe: int = 0  # MoE layers whose experts stay in RAM (llama.cpp --n-cpu-moe)
    n_parallel: int = 1  # Conversations served at once; each has its own KV cache
    card_vram_gib: float = 0.0  # All the graphics memory there is, free or not

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model.to_dict(),
            "quant": self.quant.to_dict(),
            "ctx_size": self.ctx_size,
            "kv_cache_type": self.kv_cache_type,
            "flash_attn": self.flash_attn,
            "n_gpu_layers": self.n_gpu_layers,
            "total_layers": self.total_layers,
            "fit_tier": self.fit_tier,
            "n_parallel": self.n_parallel,
            "card_vram_gib": round(self.card_vram_gib, 2),
            "memory": self.memory.to_dict(),
            "speed": self.speed.to_dict(),
            "vram_budget_gib": round(self.vram_budget_gib, 3),
            "ram_budget_gib": round(self.ram_budget_gib, 3),
            "vram_utilization_pct": round(self.vram_utilization_pct, 1),
            "score": round(self.score, 1),
            "warnings": self.warnings,
            "recommendations": {k: v.to_dict() for k, v in self.recommendations.items()},
            "sampling": self.sampling,
            "max_gpu_ctx": self.max_gpu_ctx,
            "n_cpu_moe": self.n_cpu_moe,
        }
