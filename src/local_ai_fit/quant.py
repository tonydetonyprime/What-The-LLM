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

import re
from typing import Any

from .models import KvCacheType, ModelSpec, QuantSpec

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


# Published formats outside the main table: (reference quant, quality vs BF16).
# Their bits-per-weight always comes from the real file size, never from this table.
_VARIANT_REFERENCE: dict[str, tuple[str, float]] = {
    "F32": ("BF16", 1.000),
    "Q8_K_XL": ("Q8_0", 0.999),
    "Q6_K_XL": ("Q6_K", 0.994),
    "Q6_K_L": ("Q6_K", 0.993),
    "Q5_K_XL": ("Q5_K_M", 0.987),
    "Q5_K_L": ("Q5_K_M", 0.986),
    "Q5_1": ("Q5_K_S", 0.978),
    "Q5_0": ("Q5_K_S", 0.975),
    "Q4_K_XL": ("Q4_K_M", 0.972),
    "Q4_K_L": ("Q4_K_M", 0.970),
    "MXFP4": ("Q4_K_M", 0.968),
    "NVFP4": ("Q4_K_M", 0.965),
    "IQ4_NL": ("IQ4_XS", 0.963),
    "Q4_1": ("Q4_0", 0.945),
    "Q3_K_XL": ("Q3_K_L", 0.930),
    "IQ3_S": ("IQ3_M", 0.905),
    "IQ3_XS": ("IQ3_XXS", 0.890),
    "Q3_K_S": ("Q3_K_M", 0.885),
    "Q2_K_XL": ("Q2_K", 0.820),
    "Q2_K_L": ("Q2_K", 0.795),
    "IQ2_M": ("IQ2_XS", 0.800),
    "IQ2_S": ("IQ2_XS", 0.780),
    "Q2_K_S": ("Q2_K", 0.760),
    "IQ2_XXS": ("IQ2_XS", 0.720),
    "IQ1_M": ("IQ2_XS", 0.640),
    "IQ1_S": ("IQ2_XS", 0.600),
    "TQ2_0": ("IQ2_XS", 0.700),
    "TQ1_0": ("IQ2_XS", 0.700),
}

_QUANT_LABEL_RE = re.compile(
    r"(?:^|[-_. ])((?:UD-|AD-)?(?:(?:IQ|TQ|Q)[1-8](?:_(?:K|0|1|NL|XXS|XS|S|M|L|XL))+|BF16|FP16|F16|F32|MXFP4|NVFP4))(?=$|[-_. ])",
    re.IGNORECASE,
)


def parse_quant_label(filename: str) -> str | None:
    """Extract the published quant label from a GGUF filename (e.g. ``UD-Q4_K_XL``)."""
    stem = re.sub(r"\.gguf$", "", filename.replace("\\", "/").rsplit("/", 1)[-1], flags=re.IGNORECASE)
    matches = _QUANT_LABEL_RE.findall(stem)
    if not matches:
        return None
    return matches[-1].upper().replace("FP16", "F16")


def validate_quant_label(text: str) -> str:
    """Normalize a quant label typed by the user (any published format is accepted)."""
    label = text.strip().upper()
    if label in QUANTS or "@" in label or parse_quant_label(f"model-{label}.gguf") == label.replace("FP16", "F16"):
        return label.replace("FP16", "F16")
    raise ValueError(f"unknown quantization format {text!r} (examples: Q4_K_M, IQ4_XS, UD-Q4_K_XL)")


def base_quant_name(label: str) -> str:
    """Map a published label to its closest entry in ``QUANTS``."""
    key = re.sub(r"^(?:UD|AD)-", "", label.upper())
    if key in QUANTS:
        return key
    if key in _VARIANT_REFERENCE:
        return _VARIANT_REFERENCE[key][0]
    return "Q4_K_M"


def variant_quant(label: str, size_gib: float, params_b: float) -> QuantSpec:
    """Build a QuantSpec whose bits-per-weight comes from the real file size."""
    key = re.sub(r"^(?:UD|AD)-", "", label.upper())
    base = QUANTS[base_quant_name(label)]
    quality = _VARIANT_REFERENCE[key][1] if key in _VARIANT_REFERENCE else base.quality_score
    bpw = size_gib * (1024.0 ** 3) * 8.0 / (params_b * 1e9) if params_b > 0 else base.bpw
    return QuantSpec(
        name=label,
        bpw=round(bpw, 2),
        quality_score=quality,
        decode_efficiency=base.decode_efficiency,
        needs_imatrix=False,  # Already baked into the published file
        description=f"Published file ({size_gib:.2f} GiB)",
        base=base.name,
    )


def find_model_file(model: ModelSpec, quant_name: str) -> dict[str, Any] | None:
    """Return the published file entry matching a quant label (exact label first, then its base)."""
    wanted = quant_name.upper()
    for f in model.files:
        if str(f["quant"]).upper() == wanted:
            return f
    for f in model.files:
        if re.sub(r"^(?:UD|AD)-", "", str(f["quant"]).upper()) == wanted.replace("-", "_"):
            return f
    return None


def quants_for_model(model: ModelSpec, quant_name: str | None = None) -> list[QuantSpec]:
    """List the quantizations that can actually be used for a model, best quality first.

    Real published files win over the generic table, so a recommendation always
    points to a file that exists and whose size is known.
    """
    if model.exact_file_size_gib is not None and model.exact_quant:
        own = variant_quant(model.exact_quant, model.exact_file_size_gib, model.params_b)
        if quant_name is None or quant_name.upper().replace("-", "_") == model.exact_quant.upper().replace("-", "_"):
            return [own]
    if model.files:
        if quant_name is not None:
            entry = find_model_file(model, quant_name)
            if entry is None:
                raise KeyError(
                    f"{quant_name} is not published for {model.hf_gguf_repo or model.id}. "
                    f"Available: {', '.join(str(f['quant']) for f in model.files)}"
                )
            return [variant_quant(entry["quant"], entry["size_gib"], model.params_b)]
        specs = [variant_quant(f["quant"], f["size_gib"], model.params_b) for f in model.files]
        compact = [s for s in specs if s.bpw <= 9.5]
        return sorted(compact or specs, key=lambda s: -s.bpw)
    if quant_name is not None:
        return [get_quant(quant_name)]
    return [QUANTS[q] for q in RECOMMENDED_QUANT_ORDER]
