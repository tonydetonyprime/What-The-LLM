"""Pure-Python GGUF binary header parser (v2/v3).

Reads exact metadata (architecture, per-layer KV heads, sliding windows, MoE
layout, author sampling defaults) from any seekable stream: a local ``.gguf``
file or a remote one fetched with HTTP Range requests. Weights are never loaded.

The per-layer cache layout mirrors what llama.cpp really allocates (checked
against ``llama_kv_cache`` / ``llama_memory_recurrent`` logs on hybrid, sliding
window and MLA models).
"""

from __future__ import annotations

import glob
import re
import struct
from pathlib import Path
from typing import Any, BinaryIO

from .models import ModelSpec
from .quant import QUANTS, base_quant_name, parse_quant_label

_GGUF_MAGIC = b"GGUF"

# GGUF metadata value type IDs
_TYPE_UINT8 = 0
_TYPE_INT8 = 1
_TYPE_UINT16 = 2
_TYPE_INT16 = 3
_TYPE_UINT32 = 4
_TYPE_INT32 = 5
_TYPE_FLOAT32 = 6
_TYPE_BOOL = 7
_TYPE_STRING = 8
_TYPE_ARRAY = 9
_TYPE_UINT64 = 10
_TYPE_INT64 = 11
_TYPE_FLOAT64 = 12

# llama.cpp `llama_ftype` identifiers.
_FILE_TYPE_TO_QUANT: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    7: "Q8_0",
    8: "Q5_0",
    9: "Q5_1",
    10: "Q2_K",
    11: "Q3_K_S",
    12: "Q3_K_M",
    13: "Q3_K_L",
    14: "Q4_K_S",
    15: "Q4_K_M",
    16: "Q5_K_S",
    17: "Q5_K_M",
    18: "Q6_K",
    19: "IQ2_XXS",
    20: "IQ2_XS",
    21: "Q2_K_S",
    22: "IQ3_XS",
    23: "IQ3_XXS",
    24: "IQ1_S",
    25: "IQ4_NL",
    26: "IQ3_S",
    27: "IQ3_M",
    28: "IQ2_S",
    29: "IQ2_M",
    30: "IQ4_XS",
    31: "IQ1_M",
    32: "BF16",
    36: "TQ1_0",
    37: "TQ2_0",
}

# Architectures whose sliding-window layout is hardcoded in llama.cpp rather than
# stored in the file: one full-attention layer every N layers.
_SWA_PERIOD: dict[str, int] = {
    "gemma2": 2,
    "gemma3": 6,
    "gemma3n": 5,
    "gpt-oss": 2,
    "cohere2": 4,
    "exaone4": 4,
    "olmo3": 4,
}

_SCALAR_SIZES: dict[int, int] = {
    _TYPE_UINT8: 1,
    _TYPE_INT8: 1,
    _TYPE_BOOL: 1,
    _TYPE_UINT16: 2,
    _TYPE_INT16: 2,
    _TYPE_UINT32: 4,
    _TYPE_INT32: 4,
    _TYPE_FLOAT32: 4,
    _TYPE_UINT64: 8,
    _TYPE_INT64: 8,
    _TYPE_FLOAT64: 8,
}

_SCALAR_FORMATS: dict[int, str] = {
    _TYPE_UINT8: "<B",
    _TYPE_INT8: "<b",
    _TYPE_UINT16: "<H",
    _TYPE_INT16: "<h",
    _TYPE_UINT32: "<I",
    _TYPE_INT32: "<i",
    _TYPE_FLOAT32: "<f",
    _TYPE_BOOL: "<?",
    _TYPE_UINT64: "<Q",
    _TYPE_INT64: "<q",
    _TYPE_FLOAT64: "<d",
}

# Sanity limits: headers may come from untrusted repositories.
_MAX_STRING_BYTES = 64 * 1024 * 1024
_MAX_KV_PAIRS = 100_000
_MAX_TENSORS = 1_000_000
_MAX_ARRAY_KEEP = 4096


def _read_exact(f: BinaryIO, n: int) -> bytes:
    data = f.read(n)
    if len(data) != n:
        raise ValueError("Unexpected EOF while parsing GGUF header")
    return data


def _read_string(f: BinaryIO) -> str:
    length = struct.unpack("<Q", _read_exact(f, 8))[0]
    if length > _MAX_STRING_BYTES:
        raise ValueError(f"Unreasonable GGUF string length: {length}")
    return _read_exact(f, length).decode("utf-8", errors="replace")


def _skip_array_body(f: BinaryIO, elem_type: int, count: int) -> None:
    if elem_type in _SCALAR_SIZES:
        f.seek(_SCALAR_SIZES[elem_type] * count, 1)
        return
    for _ in range(count):
        _skip_value(f, elem_type)


def _skip_value(f: BinaryIO, vtype: int) -> None:
    if vtype in _SCALAR_SIZES:
        f.seek(_SCALAR_SIZES[vtype], 1)
    elif vtype == _TYPE_STRING:
        length = struct.unpack("<Q", _read_exact(f, 8))[0]
        f.seek(length, 1)
    elif vtype == _TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(f, 12))
        _skip_array_body(f, elem_type, count)
    else:
        raise ValueError(f"Unsupported GGUF metadata type: {vtype}")


def _read_value(f: BinaryIO, vtype: int, max_array_keep: int = _MAX_ARRAY_KEEP) -> Any:
    if vtype in _SCALAR_FORMATS:
        fmt = _SCALAR_FORMATS[vtype]
        return struct.unpack(fmt, _read_exact(f, struct.calcsize(fmt)))[0]
    if vtype == _TYPE_STRING:
        return _read_string(f)
    if vtype == _TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(f, 12))
        if count > max_array_keep:
            _skip_array_body(f, elem_type, count)
            return f"<array[{count}]>"
        return [_read_value(f, elem_type, max_array_keep) for _ in range(count)]
    raise ValueError(f"Unsupported GGUF metadata type: {vtype}")


def _read_tensor_totals(f: BinaryIO, tensor_count: int) -> tuple[int, int, dict[int, float], int]:
    """Return (all parameters, routed MoE expert parameters, size of one expert per layer,
    bytes of data the file needs at the least to hold its last tensor)."""
    total = experts = needed = 0
    one_expert: dict[int, float] = {}
    for _ in range(min(tensor_count, _MAX_TENSORS)):
        name = _read_string(f)
        n_dims = struct.unpack("<I", _read_exact(f, 4))[0]
        if n_dims > 8:
            raise ValueError(f"Unreasonable GGUF tensor rank: {n_dims}")
        dims = struct.unpack(f"<{n_dims}Q", _read_exact(f, 8 * n_dims))
        _, offset = struct.unpack("<IQ", _read_exact(f, 12))  # ggml type, data offset
        count = 1
        for d in dims:
            count *= d
        total += count
        needed = max(needed, offset + count // 8)  # No format stores a value in less than one bit.
        if "_exps." in name and dims:
            experts += count
            layer = re.match(r"blk\.(\d+)\.", name)
            if layer and n_dims >= 3:  # Expert tensors are stacked along their third dimension.
                il = int(layer.group(1))
                one_expert[il] = one_expert.get(il, 0.0) + count / max(1, dims[2])
    return total, experts, one_expert, needed


def read_gguf_stream(
    f: BinaryIO,
    file_size_bytes: int,
    stop_at_tokenizer: bool = False,
    read_tensors: bool = False,
) -> dict[str, Any]:
    """Parse header + metadata KV pairs from an open GGUF stream.

    ``stop_at_tokenizer`` ends the scan at the vocabulary (stored after the
    architecture keys), which keeps remote reads down to a few hundred KiB.
    """
    magic = _read_exact(f, 4)
    if magic != _GGUF_MAGIC:
        raise ValueError(f"Not a valid GGUF file (magic={magic!r})")
    version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(f, 20))
    if version not in (2, 3):
        raise ValueError(f"Unsupported GGUF version: {version}")
    if kv_count > _MAX_KV_PAIRS:
        raise ValueError(f"Unreasonable GGUF metadata count: {kv_count}")

    metadata: dict[str, Any] = {
        "_version": version,
        "_tensor_count": tensor_count,
        "_kv_count": kv_count,
        "_file_size_bytes": file_size_bytes,
    }
    for _ in range(kv_count):
        key = _read_string(f)
        vtype = struct.unpack("<I", _read_exact(f, 4))[0]
        # Keep only useful small fields; skip tokenizer bloat quickly.
        if key.startswith("tokenizer.ggml.") and key != "tokenizer.ggml.model":
            if key == "tokenizer.ggml.tokens" and vtype == _TYPE_ARRAY:
                elem_type, count = struct.unpack("<IQ", _read_exact(f, 12))
                metadata["_vocab_size"] = count
                arch = metadata.get("general.architecture")
                if stop_at_tokenizer and f"{arch}.block_count" in metadata:
                    metadata["_truncated"] = True
                    return metadata
                _skip_array_body(f, elem_type, count)
            else:
                _skip_value(f, vtype)
            continue
        metadata[key] = _read_value(f, vtype)
    if read_tensors:
        total, experts, one_expert, needed = _read_tensor_totals(f, tensor_count)
        alignment = int(metadata.get("general.alignment") or 32)
        metadata["_data_needed"] = (f.tell() + alignment - 1) // alignment * alignment + needed
        metadata["_param_count"] = total
        metadata["_expert_param_count"] = experts
        metadata["_one_expert_params"] = one_expert
    return metadata


def read_gguf_metadata(path: str | Path, read_tensors: bool = False) -> dict[str, Any]:
    """Parse header + metadata KV pairs from a GGUF file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"GGUF file not found: {file_path}")
    with file_path.open("rb") as f:
        return read_gguf_stream(f, file_path.stat().st_size, read_tensors=read_tensors)


def _per_layer(value: Any, n_layers: int, default: int) -> list[int]:
    """Expand a scalar-or-array header field to one integer per layer."""
    if isinstance(value, list) and value:
        vals = [int(v) for v in value[:n_layers]]
        return vals + [vals[-1]] * (n_layers - len(vals))
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return [int(value)] * n_layers
    return [default] * n_layers


def _max_int(value: Any) -> int:
    """Integer value of a header field stored either once or per layer."""
    if isinstance(value, list):
        return max((int(v) for v in value), default=0)
    return int(value or 0)


def has_per_layer_experts(meta: dict[str, Any]) -> bool:
    """True when layers are not all alike in a MoE model: only the tensor table is exact then."""
    arch = meta.get("general.architecture")
    return _max_int(meta.get(f"{arch}.expert_count")) > 1 and any(
        isinstance(meta.get(f"{arch}.{name}"), list)
        for name in ("expert_count", "expert_used_count", "expert_feed_forward_length", "feed_forward_length")
    )


def _expert_params_from_fields(meta: dict[str, Any], arch: str, n_layers: int, n_embd: int, dense_lead: int) -> float:
    """Routed expert parameters computed from header fields (0 when they are not described)."""
    ffn = meta.get(f"{arch}.expert_feed_forward_length")
    if ffn is None:
        return 0.0
    sizes = _per_layer(ffn, n_layers, 0)
    dense_ffn = meta.get(f"{arch}.feed_forward_length")
    if isinstance(dense_ffn, list) and not isinstance(ffn, list):
        # Hybrid models: layers without any feed-forward block have no experts either.
        sizes = [size if width > 0 else 0 for size, width in zip(sizes, _per_layer(dense_ffn, n_layers, 0))]
    counts = _per_layer(meta.get(f"{arch}.expert_count"), n_layers, 0)
    # Experts working on a reduced latent size are plain up + down projections; others also have a gate.
    latent = int(meta.get(f"{arch}.moe_latent_size") or 0)
    width, projections = (latent, 2) if latent else (n_embd, 3)
    return float(sum(size * n for size, n in zip(sizes[dense_lead:], counts[dense_lead:])) * width * projections)


def _swa_layers(meta: dict[str, Any], arch: str, n_layers: int) -> list[bool]:
    """Tell which layers use a sliding attention window."""
    if not meta.get(f"{arch}.attention.sliding_window"):
        return [False] * n_layers
    pattern = meta.get(f"{arch}.attention.sliding_window_pattern")
    if isinstance(pattern, list) and pattern:
        flags = [bool(v) for v in pattern[:n_layers]]
        return flags + [False] * (n_layers - len(flags))
    period = int(pattern) if isinstance(pattern, int) and not isinstance(pattern, bool) else _SWA_PERIOD.get(arch, 0)
    if period < 2:
        # Unknown layout: assume full attention, which never under-estimates memory.
        return [False] * n_layers
    return [il % period < period - 1 for il in range(n_layers)]


def kv_layout_from_metadata(meta: dict[str, Any]) -> dict[str, Any]:
    """Compute the exact KV cache layout llama.cpp allocates for this header."""
    arch = str(meta.get("general.architecture") or "llama")

    def get(name: str, default: Any = None) -> Any:
        return meta.get(f"{arch}.{name}", default)

    block_count = int(get("block_count") or 32)
    n_layers = max(1, block_count - int(get("nextn_predict_layers") or 0))
    n_embd = int(get("embedding_length") or 4096)
    heads = _per_layer(get("attention.head_count"), n_layers, 32)
    kv_heads = _per_layer(get("attention.head_count_kv"), n_layers, 0)
    if get("attention.head_count_kv") is None:
        kv_heads = list(heads)
    default_dim = n_embd // max(1, max(heads))
    k_len = int(get("attention.key_length") or default_dim)
    v_len = int(get("attention.value_length") or k_len)
    k_swa = int(get("attention.key_length_swa") or k_len)
    v_swa = int(get("attention.value_length_swa") or v_len)
    swa = _swa_layers(meta, arch, n_layers)
    if get("attention.key_length_mla"):
        v_len = v_swa = 0  # MLA caches one compressed latent (+ RoPE key) per token
    ffn = _per_layer(get("feed_forward_length"), n_layers, 1)
    n_kv_owner = n_layers - int(get("attention.shared_kv_layers") or 0)

    d_conv = int(get("ssm.conv_kernel") or 0)
    d_state = int(get("ssm.state_size") or 0)
    d_inner = int(get("ssm.inner_size") or get("ssm.d_inner") or 0)
    n_group = int(get("ssm.group_count") or 0)
    interval = int(get("full_attention_interval") or 0)
    has_ssm = d_state > 0 and d_inner > 0
    recurrent_flags = get("attention.recurrent_layers")
    pattern = str(get("layer_pattern") or "")  # One character per layer: M = SSM, * = attention, - = MLP

    # Looped models repeat a middle block; by default every pass keeps its own cache.
    loops = max(1, int(get("num_loops") or 1))
    loop_start = int(get("input_layer_count") or 0)
    loop_end = loop_start + int(get("recurrent_layer_count") or 0)
    cached_loops = 1 if get("recurrent_kv_cache_mode") == "last_loop" else loops

    def is_recurrent(il: int) -> bool:
        if not has_ssm:
            return False
        if isinstance(recurrent_flags, list) and il < len(recurrent_flags):
            return bool(recurrent_flags[il])
        if len(pattern) == n_layers:
            return pattern[il] == "M"
        if interval > 0:
            return (il + 1) % interval != 0
        return kv_heads[il] == 0 and ffn[il] == 0

    full = sliding = 0.0
    n_full = n_swa = n_recurrent = 0
    for il in range(n_layers):
        passes = cached_loops if loop_start <= il < loop_end else 1
        if is_recurrent(il):
            n_recurrent += passes
            continue
        if kv_heads[il] <= 0 or il >= n_kv_owner or (len(pattern) == n_layers and pattern[il] != "*"):
            continue
        if swa[il]:
            sliding += passes * kv_heads[il] * (k_swa + v_swa)
            n_swa += 1
        else:
            full += passes * kv_heads[il] * (k_len + v_len)
            n_full += 1
    # f32 convolution state (R) + SSM / delta-net state (S) per recurrent layer.
    state_elems = max(0, d_conv - 1) * (d_inner + 2 * n_group * d_state) + d_state * d_inner
    return {
        "n_layers": n_layers,
        "n_embd": n_embd,
        "kv_elems_full": full,
        "kv_elems_swa": sliding,
        "recurrent_state_bytes": float(n_recurrent * state_elems * 4),
        "n_full_layers": n_full,
        "n_swa_layers": n_swa,
        "n_recurrent_layers": n_recurrent,
        "n_kv_heads": max(kv_heads) or 1,
        "n_heads": max(heads),
        "head_dim": k_len,
        "compute_multiplier": 1.0 + (loops - 1) * max(0, loop_end - loop_start) / n_layers,
    }


def _lookup_params(meta: dict[str, Any], arch: str, n_layers: int, vocab: int) -> float:
    """Parameters held in embedding tables that are looked up instead of streamed.

    Covers n-gram tables (Qwen4 / Hy4 "engram") and per-layer embeddings (Gemma 3n / Gemma 4 E-series).
    """
    width = int(meta.get(f"{arch}.embedding_length_per_layer_input") or 0)
    if width <= 0:
        return 0.0
    sizes = meta.get(f"{arch}.ple.head_vocab_sizes")
    if isinstance(sizes, list) and sizes:
        return float(sum(int(s) for s in sizes)) * width
    return float(width) * vocab * n_layers


def _author_sampling(meta: dict[str, Any]) -> dict[str, Any] | None:
    """Sampling defaults the model author stored in the file (``general.sampling.*``)."""
    names = {
        "temp": "temperature",
        "top_k": "top_k",
        "top_p": "top_p",
        "min_p": "min_p",
        "penalty_repeat": "repeat_penalty",
    }
    out: dict[str, Any] = {}
    for src, dst in names.items():
        val = meta.get(f"general.sampling.{src}")
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            out[dst] = int(val) if dst == "top_k" else round(float(val), 4)
    return out or None


def template_capabilities(template: str | None) -> dict[str, Any]:
    """Derive tool-calling / thinking support from a Jinja chat template."""
    if not template:
        return {"supports_tools": None, "supports_thinking": None, "thinking_switch": False}
    low = template.lower()
    switch = "enable_thinking" in low
    return {
        "supports_tools": bool(re.search(r"\btools\b|tool_call", low)),
        "supports_thinking": switch or "<think>" in low or "reasoning" in low or "thinking" in low,
        "thinking_switch": switch,
    }


def spec_from_metadata(
    meta: dict[str, Any],
    stem: str,
    total_params: float | None = None,
    quant_label: str | None = None,
) -> ModelSpec:
    """Build a ModelSpec from parsed GGUF metadata (local file or remote header)."""
    arch = str(meta.get("general.architecture") or "llama")
    if f"{arch}.block_count" not in meta:
        kind = meta.get("general.type") or arch
        raise ValueError(f"{stem} is not a text-generation GGUF (type={kind}, arch={arch})")
    layout = kv_layout_from_metadata(meta)
    n_layers = layout["n_layers"]
    file_size = float(meta["_file_size_bytes"])

    ftype = meta.get("general.file_type")
    quant = (
        quant_label
        or parse_quant_label(stem)
        or (_FILE_TYPE_TO_QUANT.get(ftype) if isinstance(ftype, int) else None)
        or "Q4_K_M"
    )
    params = float(total_params or meta.get("_param_count") or 0.0)
    if params <= 0:
        params = max(1e8, file_size * 8.0 / QUANTS[base_quant_name(quant)].bpw)
    params_b = params / 1e9

    n_experts = _max_int(meta.get(f"{arch}.expert_count"))
    n_used = _max_int(meta.get(f"{arch}.expert_used_count"))
    is_moe = n_experts > 1
    vocab = int(meta.get("_vocab_size") or meta.get(f"{arch}.vocab_size") or 32000)
    lookup_b = min(_lookup_params(meta, arch, n_layers, vocab), params * 0.9) / 1e9
    dense_lead = int(meta.get(f"{arch}.leading_dense_block_count") or 0)
    expert_b: float | None = None
    active_b = params_b - lookup_b
    if is_moe:
        experts = float(meta.get("_expert_param_count") or 0.0)
        if experts <= 0:
            experts = _expert_params_from_fields(meta, arch, n_layers, layout["n_embd"], dense_lead)
        if experts <= 0:
            experts = params * 0.85
        expert_b = min(experts, (params - lookup_b * 1e9) * 0.98) / 1e9
        one_expert = meta.get("_one_expert_params") or {}
        if one_expert:
            used = _per_layer(meta.get(f"{arch}.expert_used_count"), max(n_layers, max(one_expert) + 1), n_used)
            active_b -= expert_b - sum(size * used[il] for il, size in one_expert.items()) / 1e9
        else:
            active_b -= expert_b * (1.0 - n_used / n_experts)

    kv_heads, n_heads = layout["n_kv_heads"], layout["n_heads"]
    kv_lora_rank = meta.get(f"{arch}.attention.kv_lora_rank")
    is_mla = bool(kv_lora_rank and meta.get(f"{arch}.attention.key_length_mla"))
    attn = "mla" if is_mla else ("mqa" if kv_heads == 1 else ("gqa" if kv_heads < n_heads else "mha"))
    window = meta.get(f"{arch}.attention.sliding_window")
    max_ctx = int(meta.get(f"{arch}.context_length") or 8192)
    caps = template_capabilities(meta.get("tokenizer.chat_template"))
    return ModelSpec(
        id=stem.lower(),
        name=str(meta.get("general.name") or stem),
        family=arch,
        params_b=round(params_b, 3),
        active_params_b=round(active_b, 3) if (is_moe or lookup_b > 0) else None,
        is_moe=is_moe,
        n_experts=n_experts if is_moe else None,
        n_active_experts=n_used if is_moe else None,
        n_layers=n_layers,
        n_kv_heads=kv_heads,
        head_dim=layout["head_dim"],
        n_embd=layout["n_embd"],
        max_ctx=max_ctx,
        attention_type=attn,  # type: ignore[arg-type]
        kv_lora_rank=int(kv_lora_rank) if is_mla else None,
        qk_rope_head_dim=int(meta.get(f"{arch}.rope.dimension_count") or 64) if is_mla else None,
        sliding_window=int(window) if window and layout["n_swa_layers"] else None,
        n_global_layers=layout["n_full_layers"] if layout["n_swa_layers"] else None,
        n_kv_layers=layout["n_full_layers"] if layout["n_recurrent_layers"] else None,
        vocab_size=vocab,
        use_cases=["general"],
        recommended_ctx=min(max_ctx, 8192),
        exact_quant=quant,
        kv_elems_full=layout["kv_elems_full"],
        kv_elems_swa=layout["kv_elems_swa"],
        recurrent_state_bytes=layout["recurrent_state_bytes"],
        expert_params_b=round(expert_b, 3) if expert_b is not None else None,
        n_dense_lead=dense_lead,
        lookup_params_b=round(lookup_b, 3) if lookup_b > 0 else None,
        compute_multiplier=round(layout["compute_multiplier"], 3),
        author_sampling=_author_sampling(meta),
        has_mtp=bool(meta.get(f"{arch}.nextn_predict_layers")),
        license=str(meta["general.license"]) if meta.get("general.license") else None,
        **caps,
    )


def _sibling_mmproj(file_path: Path) -> Path | None:
    """Smallest vision/audio projector stored next to a local model file."""
    found = [p for p in file_path.parent.glob("*.gguf") if "mmproj" in p.name.lower()]
    return min(found, key=lambda p: p.stat().st_size) if found else None


def _local_shards(file_path: Path) -> list[Path]:
    """All parts of a split GGUF (or just the file itself)."""
    m = re.match(r"(.*)-\d{5}-of-(\d{5})\.gguf$", file_path.name, flags=re.IGNORECASE)
    if not m:
        return [file_path]
    parts = sorted(file_path.parent.glob(f"{glob.escape(m.group(1))}-*-of-{m.group(2)}.gguf"))
    if len(parts) != int(m.group(2)):
        raise ValueError(f"Split GGUF is incomplete: found {len(parts)} of {int(m.group(2))} parts for {file_path.name}")
    return parts


def model_spec_from_gguf(path: str | Path) -> ModelSpec:
    """Build an exact ModelSpec directly from a local .gguf file (split files supported)."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"GGUF file not found: {file_path}")
    parts = _local_shards(file_path)
    meta = read_gguf_metadata(parts[0], read_tensors=True)
    for extra in parts[1:]:
        more = read_gguf_metadata(extra, read_tensors=True)
        meta["_param_count"] += more["_param_count"]
        meta["_expert_param_count"] += more["_expert_param_count"]
        for il, size in more["_one_expert_params"].items():
            meta["_one_expert_params"][il] = meta["_one_expert_params"].get(il, 0.0) + size
    size = sum(p.stat().st_size for p in parts)
    meta["_file_size_bytes"] = size

    stem = re.sub(r"-\d{5}-of-\d{5}$", "", parts[0].stem)
    spec = spec_from_metadata(meta, stem)
    spec.exact_file_size_gib = round(size / (1024.0 ** 3), 4)
    spec.local_path = str(parts[0])
    projector = _sibling_mmproj(file_path)
    if projector is not None:
        spec.mmproj_file = str(projector)
        spec.mmproj_gib = round(projector.stat().st_size / (1024.0 ** 3), 3)
        spec.use_cases = ["general", "vision"]
    spec.notes = (
        f"Parsed directly from GGUF v{meta['_version']} ({meta['_tensor_count']} tensors, arch={spec.family})"
    )
    return spec
