"""Empirical GGUF quantization bit-widths and KV cache element sizes.

Values follow llama.cpp reference benchmarks (e.g. Llama 3.1 8B tensor mixes)
and GGUF block layouts:
- Q8_0: 32 weights x 8 bits + 1 FP16 scale (2B) = 34B / 32 = 8.50 bpw
- Q6_K: 256-weight super-blocks ~= 6.56 bpw
- Q5_K_M: mixed 5/6-bit K-quant ~= 5.70 bpw
- Q4_K_M: mixed 4/5/6-bit K-quant ~= 4.89 bpw
- IQ4_XS: importance-matrix 4-bit ~= 4.46 bpw
- IQ3_XXS: importance-matrix 3-bit ~= 3.06 bpw
"""

from __future__ import annotations

from .models import KvCacheType, QuantSpec

QUANTS: dict[str, QuantSpec] = {
    "BF16": QuantSpec("BF16", 16.00, 1.000, 1.00, False, "Full 16-bit brain float (reference)"),
    "F16": QuantSpec("F16", 16.00, 1.000, 1.00, False, "Full 16-bit IEEE float (reference)"),
    "Q8_0": QuantSpec("Q8_0", 8.50, 0.998, 0.98, False, "Near-lossless 8-bit uniform block quant"),
    "Q6_K": QuantSpec("Q6_K", 6.56, 0.992, 0.94, False, "Excellent quality, minimal perplexity delta"),
    "Q5_K_M": QuantSpec("Q5_K_M", 5.70, 0.985, 0.92, False, "Sweet spot for high quality on tight VRAM"),
    "Q5_K_S": QuantSpec("Q5_K_S", 5.54, 0.980, 0.92, False, "Slightly smaller 5-bit K-quant"),
    "Q4_K_M": QuantSpec("Q4_K_M", 4.89, 0.968, 0.95, False, "Industry-standard default balance of speed/quality"),
    "Q4_K_S": QuantSpec("Q4_K_S", 4.60, 0.955, 0.95, False, "Compact 4-bit K-quant"),
    "Q4_0": QuantSpec("Q4_0", 4.50, 0.940, 1.00, False, "Legacy 4-bit, fastest CPU/older GPU kernels"),
    "IQ4_XS": QuantSpec("IQ4_XS", 4.46, 0.962, 0.88, True, "Compact imatrix 4-bit, strong quality per byte"),
    "Q3_K_L": QuantSpec("Q3_K_L", 3.85, 0.925, 0.86, False, "Larger 3-bit K-quant"),
    "Q3_K_M": QuantSpec("Q3_K_M", 3.55, 0.905, 0.86, False, "Usable 3-bit when VRAM is constrained"),
    "IQ3_M": QuantSpec("IQ3_M", 3.45, 0.918, 0.80, True, "Imatrix 3-bit, beats Q3_K_M on quality"),
    "IQ3_XXS": QuantSpec("IQ3_XXS", 3.06, 0.875, 0.76, True, "Extreme 3-bit compression (higher dequant cost)"),
    "Q2_K": QuantSpec("Q2_K", 2.63, 0.780, 0.82, False, "Heavy degradation, avoid for coding/reasoning"),
    "IQ2_XS": QuantSpec("IQ2_XS", 2.31, 0.760, 0.72, True, "Emergency fit only for huge models"),
}

# Ordered from highest quality to smallest footprint for automatic selection.
RECOMMENDED_QUANT_ORDER: tuple[str, ...] = (
    "Q8_0",
    "Q6_K",
    "Q5_K_M",
    "Q4_K_M",
    "IQ4_XS",
    "Q4_K_S",
    "Q3_K_L",
    "Q3_K_M",
    "IQ3_M",
    "IQ3_XXS",
    "Q2_K",
)

# Exact bytes per scalar element in llama.cpp KV cache (including block scales).
# q8_0: 32 int8 (32B) + fp16 scale (2B) = 34B / 32 = 1.0625 B/elem
# q4_0: 32 4-bit (16B) + fp16 scale (2B) = 18B / 32 = 0.5625 B/elem
KV_BYTES_PER_ELEMENT: dict[KvCacheType, float] = {
    "f16": 2.0,
    "q8_0": 34.0 / 32.0,
    "q4_0": 18.0 / 32.0,
}

# Approximate perplexity/quality penalty when quantizing KV cache.
KV_QUALITY_FACTOR: dict[KvCacheType, float] = {
    "f16": 1.00,
    "q8_0": 0.992,
    "q4_0": 0.945,
}

# Minor decode throughput penalty due to on-the-fly KV dequant at long ctx.
KV_DECODE_OVERHEAD: dict[KvCacheType, float] = {
    "f16": 1.00,
    "q8_0": 0.97,
    "q4_0": 0.92,
}


def get_quant(name: str) -> QuantSpec:
    """Resolve a quantization spec case-insensitively."""
    key = name.upper().replace("-", "_")
    if key in QUANTS:
        return QUANTS[key]
    raise KeyError(f"Unknown quantization format: {name!r}. Known: {', '.join(QUANTS)}")
