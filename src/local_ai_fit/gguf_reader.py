"""Pure-Python GGUF binary header parser (v2/v3).

Reads exact metadata (architecture, layer count, KV heads, head dim, context
length, quantization guess) directly from any local ``.gguf`` file without
loading weights into memory or needing external libraries.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any, BinaryIO

from .models import ModelSpec
from .quant import QUANTS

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
    23: "IQ3_XXS",
    27: "IQ3_M",
    29: "IQ4_XS",
    32: "BF16",
}


def _read_exact(f: BinaryIO, n: int) -> bytes:
    data = f.read(n)
    if len(data) != n:
        raise ValueError("Unexpected EOF while parsing GGUF header")
    return data


def _read_string(f: BinaryIO) -> str:
    length = struct.unpack("<Q", _read_exact(f, 8))[0]
    if length > 64 * 1024 * 1024:
        raise ValueError(f"Unreasonable GGUF string length: {length}")
    return _read_exact(f, length).decode("utf-8", errors="replace")


def _skip_value(f: BinaryIO, vtype: int) -> None:
    sizes = {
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
    if vtype in sizes:
        f.seek(sizes[vtype], 1)
    elif vtype == _TYPE_STRING:
        length = struct.unpack("<Q", _read_exact(f, 8))[0]
        f.seek(length, 1)
    elif vtype == _TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(f, 12))
        if elem_type in sizes:
            f.seek(sizes[elem_type] * count, 1)
        else:
            for _ in range(count):
                _skip_value(f, elem_type)
    else:
        raise ValueError(f"Unsupported GGUF metadata type: {vtype}")


def _read_value(f: BinaryIO, vtype: int, max_array_keep: int = 16) -> Any:
    fmt_map = {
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
    if vtype in fmt_map:
        fmt = fmt_map[vtype]
        return struct.unpack(fmt, _read_exact(f, struct.calcsize(fmt)))[0]
    if vtype == _TYPE_STRING:
        return _read_string(f)
    if vtype == _TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(f, 12))
        if count > max_array_keep:
            # Skip huge arrays (e.g. tokenizer vocabulary lists) fast.
            sizes = {
                _TYPE_UINT8: 1, _TYPE_INT8: 1, _TYPE_BOOL: 1,
                _TYPE_UINT16: 2, _TYPE_INT16: 2,
                _TYPE_UINT32: 4, _TYPE_INT32: 4, _TYPE_FLOAT32: 4,
                _TYPE_UINT64: 8, _TYPE_INT64: 8, _TYPE_FLOAT64: 8,
            }
            if elem_type in sizes:
                f.seek(sizes[elem_type] * count, 1)
            else:
                for _ in range(count):
                    _skip_value(f, elem_type)
            return f"<array[{count}]>"
        return [_read_value(f, elem_type, max_array_keep) for _ in range(count)]
    raise ValueError(f"Unsupported GGUF metadata type: {vtype}")


def read_gguf_metadata(path: str | Path) -> dict[str, Any]:
    """Parse header + metadata KV pairs from a GGUF file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"GGUF file not found: {file_path}")

    with file_path.open("rb") as f:
        magic = _read_exact(f, 4)
        if magic != _GGUF_MAGIC:
            raise ValueError(f"Not a valid GGUF file (magic={magic!r})")
        version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(f, 20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version: {version}")

        metadata: dict[str, Any] = {
            "_version": version,
            "_tensor_count": tensor_count,
            "_kv_count": kv_count,
            "_file_size_bytes": file_path.stat().st_size,
        }
        for _ in range(kv_count):
            key = _read_string(f)
            vtype = struct.unpack("<I", _read_exact(f, 4))[0]
            # Keep only useful small fields; skip tokenizer bloat quickly.
            if key.startswith("tokenizer.ggml.") and key not in {"tokenizer.ggml.model"}:
                if key == "tokenizer.ggml.tokens" and vtype == _TYPE_ARRAY:
                    elem_type, count = struct.unpack("<IQ", _read_exact(f, 12))
                    metadata["_vocab_size"] = count
                    if elem_type == _TYPE_STRING:
                        for _ in range(count):
                            _skip_value(f, elem_type)
                    else:
                        _skip_value(f, vtype)
                else:
                    _skip_value(f, vtype)
                continue
            metadata[key] = _read_value(f, vtype)
    return metadata


def model_spec_from_gguf(path: str | Path) -> ModelSpec:
    """Build an exact ModelSpec directly from a local .gguf file."""
    file_path = Path(path)
    meta = read_gguf_metadata(file_path)
    arch = str(meta.get("general.architecture") or "llama")
    name = str(meta.get("general.name") or file_path.stem)
    file_size_gib = float(meta["_file_size_bytes"]) / (1024.0 ** 3)

    n_layers = int(meta.get(f"{arch}.block_count") or 32)
    n_embd = int(meta.get(f"{arch}.embedding_length") or 4096)
    n_heads = int(meta.get(f"{arch}.attention.head_count") or 32)
    kv_raw = meta.get(f"{arch}.attention.head_count_kv")
    if isinstance(kv_raw, list) and kv_raw:
        n_kv_heads = int(max(kv_raw))
    else:
        n_kv_heads = int(kv_raw or n_heads)
    head_dim = int(
        meta.get(f"{arch}.attention.key_length")
        or (n_embd // max(1, n_heads))
    )
    max_ctx = int(meta.get(f"{arch}.context_length") or 8192)
    vocab_size = int(meta.get("_vocab_size") or meta.get(f"{arch}.vocab_size") or 32000)

    n_experts = meta.get(f"{arch}.expert_count")
    n_active_experts = meta.get(f"{arch}.expert_used_count")
    is_moe = bool(n_experts and int(n_experts) > 1)

    kv_lora_rank = meta.get(f"{arch}.attention.kv_lora_rank")
    attn_type = "mla" if kv_lora_rank else ("mqa" if n_kv_heads == 1 else ("gqa" if n_kv_heads < n_heads else "mha"))

    ftype = meta.get("general.file_type")
    quant_guess = _FILE_TYPE_TO_QUANT.get(int(ftype), "Q4_K_M") if isinstance(ftype, int) else "Q4_K_M"
    if quant_guess not in QUANTS:
        # Try extracting from filename
        upper = file_path.stem.upper()
        for qname in sorted(QUANTS, key=len, reverse=True):
            if qname in upper:
                quant_guess = qname
                break
        else:
            quant_guess = "Q4_K_M"

    # Estimate parameter count from file size and quant bpw
    bpw = QUANTS[quant_guess].bpw
    est_params_b = max(0.1, (float(meta["_file_size_bytes"]) * 8.0 / bpw) / 1e9)
    active_params_b = est_params_b
    if is_moe and n_experts and n_active_experts:
        # Rough share: dense/attention layers ~15%, routed experts ~85%
        active_params_b = est_params_b * (0.15 + 0.85 * (int(n_active_experts) / int(n_experts)))

    sliding_window = meta.get(f"{arch}.attention.sliding_window")
    return ModelSpec(
        id=file_path.stem.lower(),
        name=name,
        family=arch,
        params_b=round(est_params_b, 2),
        active_params_b=round(active_params_b, 2),
        is_moe=is_moe,
        n_experts=int(n_experts) if n_experts else None,
        n_active_experts=int(n_active_experts) if n_active_experts else None,
        n_layers=n_layers,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        n_embd=n_embd,
        max_ctx=max_ctx,
        attention_type=attn_type,  # type: ignore[arg-type]
        kv_lora_rank=int(kv_lora_rank) if kv_lora_rank else None,
        qk_rope_head_dim=int(meta.get(f"{arch}.attention.key_length", 64)) if kv_lora_rank else None,
        sliding_window=int(sliding_window) if sliding_window else None,
        vocab_size=vocab_size,
        use_cases=["general"],
        recommended_ctx=min(max_ctx, 8192),
        exact_file_size_gib=round(file_size_gib, 4),
        exact_quant=quant_guess,
        notes=f"Parsed directly from GGUF v{meta['_version']} ({meta['_tensor_count']} tensors, arch={arch})",
    )
