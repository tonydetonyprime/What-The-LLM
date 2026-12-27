"""Resolve ANY Hugging Face model repository into an exact, sizeable ModelSpec.

Accepts ``org/repo``, ``org/repo:QUANT``, ``hf.co/...`` references and full
``https://huggingface.co/...`` URLs. For GGUF repositories the real file sizes
and the real GGUF header (read with HTTP Range requests, a few hundred KiB) are
used, so nothing is guessed from the model name. For original (safetensors)
repositories, the best published GGUF conversion is located automatically.

Stdlib only. Results are cached on disk and reused when offline.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from . import __version__
from .config import get_config_dir
from .gguf_reader import has_per_layer_experts, read_gguf_stream, spec_from_metadata, template_capabilities
from .models import ModelSpec
from .provenance import badge
from .quant import base_quant_name, parse_quant_label

HUB = "https://huggingface.co"
_USER_AGENT = f"what-the-llm/{__version__}"
_GIB = 1024.0 ** 3
_CACHE_SCHEMA = 1

# Quantizers and labs whose conversions are preferred when several exist.
TRUSTED_PUBLISHERS: tuple[str, ...] = (
    "unsloth",
    "bartowski",
    "ggml-org",
    "lmstudio-community",
    "qwen",
    "google",
    "nvidia",
    "mistralai",
    "microsoft",
    "openai",
    "mradermacher",
)

# Pipelines that are not text generators: `wtl media` covers these.
_NON_LLM_PIPELINES: frozenset[str] = frozenset({
    "text-to-image",
    "image-to-image",
    "text-to-video",
    "image-to-video",
    "text-to-speech",
    "text-to-audio",
    "automatic-speech-recognition",
    "image-classification",
    "object-detection",
    "image-segmentation",
    "depth-estimation",
})

_REPO_RE = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")
_SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})(?=\.gguf$)", re.IGNORECASE)
_SIDE_DIRS = {"mtp", "draft", "drafts", "dflash", "eagle", "eagle3", "engram", "imatrix", "lora", "loras"}
_SIDE_PREFIXES = ("mtp-", "dflash-", "draft-", "eagle", "lora-", "imatrix")


class HubError(RuntimeError):
    """A Hugging Face repository could not be resolved."""


@dataclass(slots=True)
class RepoRef:
    repo_id: str
    quant: str | None = None
    filename: str | None = None
    revision: str = "main"


def parse_repo_ref(text: str) -> RepoRef | None:
    """Parse a Hugging Face reference; returns None when the text is not one."""
    raw = text.strip()
    had_host = False
    m = re.match(r"^(?:https?://)?(?:www\.)?(?:huggingface\.co|hf\.co)/(.+)$", raw, flags=re.IGNORECASE)
    if m:
        had_host = True
        raw = m.group(1).split("?", 1)[0].split("#", 1)[0].strip("/")
    revision = "main"
    filename = None
    if had_host:
        parts = [urllib.parse.unquote(p) for p in raw.split("/")]
        if len(parts) >= 4 and parts[2] in ("blob", "resolve", "tree", "raw"):
            revision = parts[3]
            if len(parts) > 4 and parts[-1].lower().endswith(".gguf"):
                filename = "/".join(parts[4:])
        raw = "/".join(parts[:2])
    quant = None
    if ":" in raw:
        raw, quant = raw.split(":", 1)
    if not _REPO_RE.match(raw) or raw.lower().endswith(".gguf"):
        return None
    return RepoRef(repo_id=raw, quant=quant or None, filename=filename, revision=revision)


# --------------------------------------------------------------------------- HTTP


def _request(url: str, headers: dict[str, str] | None = None) -> urllib.request.Request:
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT, **(headers or {})})
    token = os.environ.get("HF_TOKEN")
    if token and urllib.parse.urlsplit(url).hostname == "huggingface.co":
        # "Unredirected": the token is never forwarded to the storage CDN.
        req.add_unredirected_header("Authorization", f"Bearer {token}")
    return req


def _hub_error(repo_id: str, exc: Exception) -> HubError:
    if isinstance(exc, urllib.error.HTTPError):
        if exc.code in (401, 403, 404):
            return HubError(
                f"{repo_id} was not found on Hugging Face, or it is private/gated. "
                "For gated models, accept the license on the model page and set the HF_TOKEN environment variable."
            )
        if exc.code == 429:
            return HubError("Hugging Face rate limit reached; retry in a few minutes or set HF_TOKEN.")
        return HubError(f"Hugging Face returned HTTP {exc.code} for {repo_id}.")
    return HubError(f"Hugging Face is unreachable and {repo_id} is not cached yet ({exc}).")


def fetch_json(url: str, timeout: float = 10.0) -> Any:
    with urllib.request.urlopen(_request(url), timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _fetch_paged(url: str, timeout: float, max_pages: int = 10) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    next_url: str | None = url
    for _ in range(max_pages):
        if not next_url:
            break
        with urllib.request.urlopen(_request(next_url), timeout=timeout) as resp:
            items.extend(json.loads(resp.read().decode("utf-8")))
            m = re.search(r'<([^>]+)>;\s*rel="next"', resp.headers.get("Link") or "")
        next_url = m.group(1) if m and m.group(1).startswith(f"{HUB}/") else None
    return items


class HttpRangeFile:
    """Minimal seekable reader that downloads only the byte ranges it needs."""

    def __init__(self, url: str, size: int, timeout: float = 15.0, first_chunk: int = 256 * 1024, max_bytes: int = 96 * 1024 * 1024):
        self._url = url
        self._size = size
        self._timeout = timeout
        self._chunk = first_chunk
        self._budget = max_bytes
        self._pos = 0
        self._start = 0
        self._buf = b""
        self.bytes_downloaded = 0

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = 0) -> int:
        base = {0: 0, 1: self._pos, 2: self._size}[whence]
        self._pos = max(0, base + offset)
        return self._pos

    def _fill(self, need: int) -> None:
        end = min(self._size, self._pos + max(need, self._chunk)) - 1
        if self.bytes_downloaded + (end - self._pos + 1) > self._budget:
            raise ValueError("Remote GGUF header is unreasonably large")
        req = _request(self._url, {"Range": f"bytes={self._pos}-{end}"})
        with urllib.request.urlopen(req, timeout=self._timeout) as resp:
            if resp.status != 206 and self._pos != 0:
                raise ValueError("Server does not support HTTP Range requests")
            data = resp.read(end - self._pos + 1)
        self.bytes_downloaded += len(data)
        self._start, self._buf = self._pos, data
        self._chunk = min(self._chunk * 2, 4 * 1024 * 1024)

    def read(self, n: int) -> bytes:
        if n <= 0 or self._pos >= self._size:
            return b""
        rel = self._pos - self._start
        if rel < 0 or rel + n > len(self._buf):
            self._fill(n)
            rel = 0
        out = self._buf[rel:rel + n]
        self._pos += len(out)
        return out


# --------------------------------------------------------------- repository listing


def group_gguf_files(entries: list[dict[str, Any]], params: float = 0.0) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Group a repository listing into model variants and the smallest vision projector.

    Shards are merged into one variant. Draft heads, LoRAs, imatrix files and
    anything too small to hold the model weights are left out.
    """
    merged: dict[tuple[str, int], dict[str, Any]] = {}
    projector: dict[str, Any] | None = None
    for entry in entries:
        path = str(entry.get("path") or "")
        size = int(entry.get("size") or 0)
        if not path.lower().endswith(".gguf") or size <= 0:
            continue
        base = path.rsplit("/", 1)[-1].lower()
        folders = {p.lower() for p in path.split("/")[:-1]}
        if "mmproj" in base:
            if projector is None or size < projector["size"]:
                projector = {"file": path, "size": size}
            continue
        if folders & _SIDE_DIRS or base.startswith(_SIDE_PREFIXES) or "imatrix" in base:
            continue
        shard = _SHARD_RE.search(path)
        expected = int(shard.group(2)) if shard else 1
        # Some repositories publish the same quant both whole and split: keep them apart.
        slot = merged.setdefault((_SHARD_RE.sub("", path), expected), {"file": path, "size": 0, "parts": 0})
        slot["size"] += size
        slot["parts"] += 1
        slot["file"] = min(slot["file"], path)

    variants: list[dict[str, Any]] = []
    used: set[str] = set()
    seen: set[str] = set()
    for (key, expected), slot in sorted(merged.items(), key=lambda kv: (len(kv[0][0]), kv[0])):
        if slot["parts"] != expected or key in seen:
            continue  # Missing shard (upload in progress), or already available as a single file.
        if params > 0 and slot["size"] * 8.0 / params < 0.9:
            continue  # Fewer than ~1 bit per weight: a draft head or adapter, not the model.
        seen.add(key)
        label = parse_quant_label(key) or "GGUF"
        if label in used:
            stem = key.rsplit("/", 1)[-1][: -len(".gguf")]
            label = f"{label}@{stem}"
        used.add(label)
        variants.append({
            "quant": label,
            "base_quant": base_quant_name(label.split("@", 1)[0]),
            "file": slot["file"],
            "size_gib": round(slot["size"] / _GIB, 4),
            "parts": slot["parts"],
        })
    variants.sort(key=lambda v: v["size_gib"])
    return variants, projector


def read_remote_gguf_header(repo_id: str, filename: str, size: int, revision: str = "main", timeout: float = 15.0) -> dict[str, Any]:
    """Read architecture metadata of a remote GGUF without downloading the model."""
    url = f"{HUB}/{repo_id}/resolve/{urllib.parse.quote(revision, safe='')}/{urllib.parse.quote(filename)}"
    stream = HttpRangeFile(url, size, timeout=timeout)
    meta = read_gguf_stream(stream, size, stop_at_tokenizer=True)  # type: ignore[arg-type]
    if has_per_layer_experts(meta):
        # A few MiB more: only the tensor table tells how many experts each layer really has.
        stream = HttpRangeFile(url, size, timeout=timeout)
        meta = read_gguf_stream(stream, size, read_tensors=True)  # type: ignore[arg-type]
        if int(meta.get("split.count") or 0) > 1:  # The first part does not list every tensor.
            meta["_expert_param_count"] = 0
            meta["_one_expert_params"] = {}
    return meta


# --------------------------------------------------------------------- disk cache


def _cache_path(ref: RepoRef) -> Path:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{ref.repo_id}@{ref.revision}".replace("/", "--"))
    return get_config_dir() / "hf_repos" / f"{slug}.json"


def _load_cached(ref: RepoRef) -> tuple[ModelSpec, float] | None:
    try:
        raw = json.loads(_cache_path(ref).read_text(encoding="utf-8"))
        if raw.get("schema") != _CACHE_SCHEMA:
            return None
        valid = set(ModelSpec.__dataclass_fields__)
        spec = ModelSpec(**{k: v for k, v in raw["model"].items() if k in valid})
        return spec, (time.time() - float(raw["fetched_at"])) / 3600.0
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def _store_cached(ref: RepoRef, spec: ModelSpec) -> None:
    path = _cache_path(ref)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema": _CACHE_SCHEMA, "fetched_at": time.time(), "model": spec.to_dict()}
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass  # The cache only saves time; a read-only profile must not break the command.


# ---------------------------------------------------------------- spec construction


def spec_fields_from_config(raw: dict[str, Any]) -> dict[str, Any]:
    """Extract architecture fields from a Transformers ``config.json``."""
    tc = raw.get("text_config") or raw.get("llm_config") or raw
    if not isinstance(tc, dict):
        return {}
    out: dict[str, Any] = {}
    for src, dst in (
        ("num_hidden_layers", "n_layers"),
        ("num_key_value_heads", "n_kv_heads"),
        ("head_dim", "head_dim"),
        ("hidden_size", "n_embd"),
        ("vocab_size", "vocab_size"),
        ("max_position_embeddings", "max_ctx"),
        ("sliding_window", "sliding_window"),
    ):
        val = tc.get(src)
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            out[dst] = val
    heads = tc.get("num_attention_heads")
    if isinstance(heads, int) and heads > 0:
        out.setdefault("n_kv_heads", heads)
        if "n_embd" in out:
            out.setdefault("head_dim", out["n_embd"] // heads)
    if tc.get("use_sliding_window") is False:
        out.pop("sliding_window", None)
    experts = tc.get("num_experts") or tc.get("num_local_experts") or tc.get("n_routed_experts")
    top_k = tc.get("num_experts_per_tok") or tc.get("top_k_experts")
    if isinstance(experts, int) and experts > 1:
        out["n_experts"] = experts
        ffn = tc.get("moe_intermediate_size") or tc.get("intermediate_size")
        lead = tc.get("first_k_dense_replace") or 0
        if isinstance(ffn, int) and "n_layers" in out and "n_embd" in out:
            out["expert_params_b"] = (out["n_layers"] - lead) * experts * 3 * out["n_embd"] * ffn / 1e9
            out["n_dense_lead"] = lead
    if isinstance(top_k, int) and top_k >= 1:
        out["n_active_experts"] = top_k
    if tc.get("kv_lora_rank"):
        out["kv_lora_rank"] = int(tc["kv_lora_rank"])
        out["qk_rope_head_dim"] = int(tc.get("qk_rope_head_dim") or 64)
        out["attention_type"] = "mla"
    kinds = tc.get("layer_types")
    counts = Counter(kinds) if isinstance(kinds, list) else Counter()
    if counts.get("linear_attention") and counts.get("full_attention"):
        out["n_kv_layers"] = int(counts["full_attention"])
    elif counts.get("sliding_attention") and counts.get("full_attention"):
        out["n_global_layers"] = int(counts["full_attention"])
    elif counts and not counts.get("sliding_attention"):
        out.pop("sliding_window", None)
    return out


def _spec_from_config(repo_id: str, info: dict[str, Any], timeout: float) -> ModelSpec:
    """Size a repository that has no GGUF, from config.json and the safetensors index."""
    try:
        cfg = fetch_json(f"{HUB}/{repo_id}/resolve/main/config.json", timeout=timeout)
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            raise HubError(
                f"{repo_id} is gated and no public GGUF conversion was found. "
                "Accept its license on Hugging Face and set HF_TOKEN."
            ) from exc
        raise HubError(f"{repo_id} has neither GGUF files nor a config.json: it is not a loadable LLM repository.") from exc
    except (OSError, ValueError) as exc:
        raise _hub_error(repo_id, exc) from exc
    fields = spec_fields_from_config(cfg if isinstance(cfg, dict) else {})
    total = float((info.get("safetensors") or {}).get("total") or 0.0)
    if total <= 0 or "n_layers" not in fields or "n_embd" not in fields:
        raise HubError(f"{repo_id} does not expose enough metadata (parameter count, layers) to be sized.")
    params_b = total / 1e9
    experts_b = fields.pop("expert_params_b", None)
    n_exp, n_act = fields.get("n_experts"), fields.get("n_active_experts")
    active_b = None
    if experts_b and n_exp and n_act:
        experts_b = min(experts_b, params_b * 0.98)
        active_b = round(params_b - experts_b * (1.0 - n_act / n_exp), 3)
    heads = fields.setdefault("n_kv_heads", 8)
    fields.setdefault("head_dim", 128)
    fields.setdefault("max_ctx", 32768)
    fields.setdefault("attention_type", "mqa" if heads == 1 else "gqa")
    return ModelSpec(
        id=repo_id.lower(),
        name=repo_id.split("/", 1)[1],
        family=str(cfg.get("model_type") or "unknown"),
        params_b=round(params_b, 3),
        active_params_b=active_b,
        is_moe=bool(n_exp),
        expert_params_b=round(experts_b, 3) if experts_b else None,
        **fields,
    )


def _find_gguf_conversion(repo_id: str, timeout: float) -> tuple[str, int] | None:
    """Best public GGUF conversion of an original repository, as (repo_id, downloads)."""
    query = urllib.parse.urlencode([
        ("filter", f"base_model:quantized:{repo_id}"),
        ("filter", "gguf"),
        ("sort", "downloads"),
        ("direction", "-1"),
        ("limit", "30"),
    ])
    items = fetch_json(f"{HUB}/api/models?{query}", timeout=timeout)
    noise = ("abliterated", "uncensored", "heretic", "-mtp-", "draft", "artemis", "bonsai")
    clean = [i for i in items if not any(n in str(i.get("id", "")).lower() for n in noise)] or items
    if not clean:
        return None

    def rank(item: dict[str, Any]) -> tuple[int, int]:
        author = str(item["id"]).split("/", 1)[0].lower()
        trust = len(TRUSTED_PUBLISHERS) - TRUSTED_PUBLISHERS.index(author) if author in TRUSTED_PUBLISHERS else 0
        # Any trusted publisher beats unknown ones; among them, downloads decide.
        return (1 if trust else 0, int(item.get("downloads") or 0))

    best = max(clean, key=rank)
    return str(best["id"]), int(best.get("downloads") or 0)


def _use_cases(repo_id: str, params_b: float, spec: ModelSpec, has_vision: bool) -> list[str]:
    low = repo_id.lower()
    out: list[str] = []
    if any(k in low for k in ("coder", "code", "devstral", "swe")):
        out.append("coding")
    out.append("general")
    if spec.supports_thinking:
        out.append("reasoning")
    if has_vision:
        out.append("vision")
    if params_b <= 5.0:
        out.append("fast")
    return out


def resolve_hf_model(
    reference: str | RepoRef,
    timeout: float = 12.0,
    ttl_hours: float = 24.0,
    offline: bool = False,
) -> ModelSpec:
    """Return an exact ModelSpec for any Hugging Face LLM repository.

    Raises ``HubError`` with an actionable message when the repository cannot be used.
    A stale cache entry is used silently when Hugging Face is unreachable.
    """
    ref = parse_repo_ref(reference) if isinstance(reference, str) else reference
    if ref is None:
        raise HubError(f"{reference!r} is not a Hugging Face repository (expected org/name).")
    cached = _load_cached(ref)
    if cached is not None and (offline or cached[1] < ttl_hours):
        spec = cached[0]
    elif offline:
        raise HubError(f"{ref.repo_id} is not cached yet; run once without --offline.")
    else:
        try:
            spec = _resolve_online(ref, timeout)
            _store_cached(ref, spec)
        except urllib.error.HTTPError as exc:
            raise _hub_error(ref.repo_id, exc) from exc
        except (OSError, json.JSONDecodeError) as exc:
            if cached is None:
                raise _hub_error(ref.repo_id, exc) from exc
            spec = cached[0]
    return _select_file(spec, ref)


def _select_file(spec: ModelSpec, ref: RepoRef) -> ModelSpec:
    """Restrict the spec to one file when the reference names a file."""
    if ref.filename:
        wanted = _SHARD_RE.sub("", ref.filename)
        spec.files = [f for f in spec.files if _SHARD_RE.sub("", f["file"]) == wanted]
        if not spec.files:
            raise HubError(f"{ref.filename} is not a loadable model file in {ref.repo_id}.")
    return spec


def _resolve_online(ref: RepoRef, timeout: float) -> ModelSpec:
    expand = "&".join(
        f"expand[]={e}"
        for e in ("gguf", "safetensors", "downloads", "lastModified", "pipeline_tag", "cardData", "gated", "createdAt")
    )
    info = fetch_json(f"{HUB}/api/models/{ref.repo_id}?{expand}", timeout=timeout)
    pipeline = info.get("pipeline_tag")
    if pipeline in _NON_LLM_PIPELINES:
        raise HubError(f"{ref.repo_id} is a {pipeline} model, not an LLM. Use `wtl media` to size image, video and audio models.")
    rev = urllib.parse.quote(ref.revision, safe="")
    listing = _fetch_paged(f"{HUB}/api/models/{ref.repo_id}/tree/{rev}?recursive=true", timeout)
    gguf = info.get("gguf") or {}
    params = float(gguf.get("total") or 0.0)
    files, projector = group_gguf_files(listing, params)

    if not files:
        found = _find_gguf_conversion(ref.repo_id, timeout)
        if found is not None and found[0].lower() != ref.repo_id.lower():
            spec = _resolve_online(RepoRef(found[0], ref.quant), timeout)
            spec.notes = f"{ref.repo_id} has no GGUF; using its most trusted conversion {found[0]} ({found[1]:,} downloads/month)"
            return spec
        spec = _spec_from_config(ref.repo_id, info, timeout)
        spec.notes = "No GGUF published yet: sizes are estimates, and the model needs vLLM/Transformers or a conversion"
        spec.recommended_ctx = min(spec.max_ctx, 8192)
        return _finish(spec, ref.repo_id, info, has_vision=False)

    # Every quant shares the same header. Without a known parameter count, the biggest file is
    # the safest pick: small ones may be draft heads that the size filter could not reject.
    sample = files[0] if params > 0 else files[-1]
    raw_size = next(int(e["size"]) for e in listing if e.get("path") == sample["file"])
    meta = read_remote_gguf_header(ref.repo_id, sample["file"], raw_size, ref.revision, timeout=max(timeout, 15.0))
    meta["_file_size_bytes"] = sample["size_gib"] * _GIB
    if gguf.get("chat_template"):
        meta["tokenizer.chat_template"] = gguf["chat_template"]
    stem = re.sub(r"[-_.]?GGUF$", "", ref.repo_id.split("/", 1)[1], flags=re.IGNORECASE)
    try:
        spec = spec_from_metadata(meta, stem, total_params=params or None, quant_label=sample["quant"].split("@", 1)[0])
    except (TypeError, KeyError, IndexError, OverflowError) as exc:
        raise HubError(f"{ref.repo_id} uses a GGUF header this version cannot read ({exc}).") from exc
    if params <= 0:
        # Re-check the listing now that the parameter count is known from the header.
        files, projector = group_gguf_files(listing, spec.params_b * 1e9)
    spec.exact_quant = None  # Several files: the quant is chosen per machine.
    spec.files = files
    if projector is not None:
        spec.mmproj_file = projector["file"]
        spec.mmproj_gib = round(projector["size"] / _GIB, 3)
    spec.hf_gguf_repo = ref.repo_id
    spec.name = stem.replace("_", " ")
    spec.notes = f"Exact sizes and header read from Hugging Face ({len(files)} GGUF files, arch={spec.family})"
    return _finish(spec, ref.repo_id, info, has_vision=projector is not None)


def _finish(spec: ModelSpec, repo_id: str, info: dict[str, Any], has_vision: bool) -> ModelSpec:
    """Fill the fields shared by GGUF and safetensors repositories."""
    from .benchmarks_db import lookup_benchmark_score
    from .hf_sync import _estimate_quality_rank

    spec.id = repo_id.lower()
    spec.lmstudio_search = repo_id
    spec.source = "hf_live"
    spec.downloads = int(info.get("downloads") or 0)
    created = str(info.get("createdAt") or info.get("lastModified") or "")
    spec.release_date = created[:7] if len(created) >= 7 else None
    card = info.get("cardData") or {}
    if not spec.license and isinstance(card.get("license"), str):
        spec.license = card["license"]
    score, source = lookup_benchmark_score(repo_id)
    spec.score_source = source
    spec.quality_rank = score if score is not None else _estimate_quality_rank(
        spec.params_b, spec.eff_active_params_b, spec.release_date, spec.downloads
    )
    if spec.supports_thinking is None:
        for key, val in template_capabilities((info.get("gguf") or {}).get("chat_template")).items():
            setattr(spec, key, val)
    spec.use_cases = _use_cases(repo_id, spec.params_b, spec, has_vision)
    spec.recommended_ctx = min(spec.max_ctx, 16384 if spec.params_b >= 10 else 8192)
    return spec


def enrich_catalog_model(model: ModelSpec, offline: bool = False, ttl_hours: float = 24.0, timeout: float = 6.0) -> ModelSpec:
    """Replace a catalog entry's estimates with the exact data of its GGUF repository.

    Curated fields (id, name, tags, quality) are kept. Any network problem leaves
    the catalog entry untouched.
    """
    if model.files or model.local_path or not model.hf_gguf_repo:
        return model
    try:
        live = resolve_hf_model(model.hf_gguf_repo, timeout=timeout, ttl_hours=ttl_hours, offline=offline)
    except (HubError, ValueError):
        return model if offline else _with_published_files(model, timeout)
    return merge_exact_data(model, live)


def _with_published_files(model: ModelSpec, timeout: float) -> ModelSpec:
    """Gated repositories hide their headers, but their list of files stays public."""
    try:
        listing = _fetch_paged(f"{HUB}/api/models/{model.hf_gguf_repo}/tree/main?recursive=true", timeout)
    except (OSError, ValueError):
        return model
    files, _ = group_gguf_files(listing, model.params_b * 1e9)
    return replace(model, files=files) if files else model


def merge_exact_data(model: ModelSpec, live: ModelSpec) -> ModelSpec:
    """Architecture and files from ``live``, curated identity fields from ``model``."""
    if not live.files:
        return model
    return replace(
        live,
        id=model.id,
        name=model.name,
        use_cases=[u for u in model.use_cases if u != "vision" or live.mmproj_gib > 0] or ["general"],
        ollama_tag=model.ollama_tag,
        lmstudio_search=model.lmstudio_search,
        quality_rank=model.quality_rank,
        score_source=model.score_source,
        recommended_ctx=min(live.max_ctx, model.recommended_ctx),
        release_date=model.release_date or live.release_date,
        source=model.source,
    )


def enrich_models(models: list[ModelSpec], ttl_hours: float = 24.0, workers: int = 6) -> list[ModelSpec]:
    """Enrich several catalog entries at once (order preserved, failures left untouched)."""
    if not models:
        return []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda m: enrich_catalog_model(m, ttl_hours=ttl_hours, timeout=10.0), models))


# What can be browsed: Hugging Face's own task name, and whether only GGUF repositories are wanted
# (the ones llama.cpp, LM Studio and Ollama can run).
# name: (Hugging Face task, whether the files are GGUF, so that their size says what a PC can run)
EXPLORE_KINDS = {
    "text": ("text-generation", True),
    "code": ("text-generation", True),
    "reasoning": ("text-generation", True),
    "translation": ("translation", True),
    "vision": ("image-text-to-text", True),
    "documents": ("image-text-to-text", True),
    "image": ("text-to-image", False),
    "edit": ("image-to-image", False),
    "video": ("text-to-video", False),
    "speech": ("automatic-speech-recognition", False),
    "voice": ("text-to-speech", False),
    "music": ("text-to-audio", False),
    "search": ("feature-extraction", False),
}
# Kinds with no task on Hugging Face: found by a word in the name (by a tag when words are typed),
# or by a tag the publisher declares.
_BY_NAME = {"code": ("coder", "code"), "documents": ("ocr", "ocr")}
_BY_TAG = {"reasoning": "reasoning"}
EXPLORE_SORTS = {"trending": "trendingScore", "new": "createdAt", "likes": "likes", "downloads": "downloads"}


def explore(kind: str = "text", sort: str = "trending", query: str = "", limit: int = 24, timeout: float = 8.0) -> list[dict[str, Any]]:
    """Every public model of one kind on Hugging Face, in Hugging Face's order.

    Nothing here is chosen or checked by us: each entry only carries what the Hub declares.
    """
    if kind not in EXPLORE_KINDS or sort not in EXPLORE_SORTS:
        raise ValueError(f"Kind is one of {', '.join(EXPLORE_KINDS)} and order one of {', '.join(EXPLORE_SORTS)}.")
    task, gguf = EXPLORE_KINDS[kind]
    params = [("pipeline_tag", task), ("sort", EXPLORE_SORTS[sort]), ("direction", "-1"), ("limit", str(max(1, min(limit, 100))))]
    if gguf:
        params.append(("filter", "gguf"))
    if kind in _BY_TAG:
        params.append(("filter", _BY_TAG[kind]))
    word, tag = _BY_NAME.get(kind, ("", ""))
    if query.strip():
        params.append(("search", query.strip()[:100]))
        if tag:  # One name search at a time: the typed words win.
            params.append(("filter", tag))
    elif word:
        params.append(("search", word))
    params += [("expand[]", name) for name in ("cardData", "gated", "downloads", "likes", "createdAt")]
    try:
        items = fetch_json(f"{HUB}/api/models?{urllib.parse.urlencode(params)}", timeout=timeout)
    except urllib.error.HTTPError as exc:
        raise _hub_error("The model list", exc) from exc
    except (OSError, ValueError) as exc:
        raise HubError(f"Hugging Face is unreachable ({exc}).") from exc

    found = []
    for item in items if isinstance(items, list) else []:
        repo = item.get("id") if isinstance(item, dict) else None
        if not isinstance(repo, str) or not _REPO_RE.match(repo):
            continue
        card = item.get("cardData") if isinstance(item.get("cardData"), dict) else {}
        licence = card.get("license_name") if card.get("license") == "other" else card.get("license")
        licence = licence[0] if isinstance(licence, list) and licence else licence
        found.append({
            "repo": repo,
            "gguf": gguf,
            "downloads": int(item.get("downloads") or 0),
            "likes": int(item.get("likes") or 0),
            "created": str(item.get("createdAt") or "")[:10],
            "provenance": badge(repo, licence.lower()[:60] if isinstance(licence, str) else None, bool(item.get("gated"))),
        })
    return found


def suggest_repositories(query: str, limit: int = 5, timeout: float = 6.0) -> list[str]:
    """Repository ids matching a free-text query, most downloaded first ([] when offline)."""
    params = urllib.parse.urlencode({"search": query, "filter": "gguf", "sort": "downloads", "direction": "-1", "limit": limit})
    try:
        return [str(i["id"]) for i in fetch_json(f"{HUB}/api/models?{params}", timeout=timeout)]
    except (OSError, ValueError, KeyError):
        return []
