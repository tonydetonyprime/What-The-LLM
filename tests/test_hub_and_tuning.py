"""Hugging Face resolution, exact GGUF layouts, per-app tuning, harness wiring and CLI output (offline)."""

from __future__ import annotations

import io
import json
import struct
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import replace
from email.message import Message
from pathlib import Path
from typing import Any

import pytest
from test_calculator import _make_hw

from local_ai_fit import cli, launcher, tuning
from local_ai_fit.calculator import compute_kv_bytes
from local_ai_fit.catalog import get_all_models
from local_ai_fit.config import get_hf_cache_path
from local_ai_fit.gguf_reader import model_spec_from_gguf, spec_from_metadata
from local_ai_fit.hf_hub import HubError, enrich_catalog_model, group_gguf_files, parse_repo_ref, resolve_hf_model
from local_ai_fit.models import ModelSpec, DetectedRuntimes
from local_ai_fit.quant import parse_quant_label, validate_quant_label
from local_ai_fit.recommender import lmstudio_key, optimize_for_model
from local_ai_fit.service import analyze_repository, resolve_model
from local_ai_fit.tuning import APPS, build_tuning, env_script
from local_ai_fit.wiring import HARNESS_NEEDS

GIB = 1024 ** 3


# ------------------------------------------------------------------ synthetic files


def _gguf_string(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def _gguf_value(value: Any) -> bytes:
    if isinstance(value, bool):
        return struct.pack("<IB", 7, value)
    if isinstance(value, int):
        return struct.pack("<II", 4, value)
    if isinstance(value, float):
        return struct.pack("<If", 6, value)
    if isinstance(value, str):
        return struct.pack("<I", 8) + _gguf_string(value)
    if value and isinstance(value[0], str):
        return struct.pack("<IIQ", 9, 8, len(value)) + b"".join(_gguf_string(v) for v in value)
    return struct.pack("<IIQ", 9, 4, len(value)) + b"".join(struct.pack("<I", v) for v in value)


def _gguf(meta: dict[str, Any], tensors: list[tuple[str, tuple[int, ...]]] | None = None) -> bytes:
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors or []), len(meta))
    for key, value in meta.items():
        out += _gguf_string(key) + _gguf_value(value)
    for name, dims in tensors or []:
        out += _gguf_string(name) + struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, 0, 0)
    return out


def _dense_header(**extra: Any) -> dict[str, Any]:
    return {
        "general.architecture": "qwen3",
        "qwen3.block_count": 32,
        "qwen3.context_length": 131072,
        "qwen3.embedding_length": 2560,
        "qwen3.attention.head_count": 20,
        "qwen3.attention.head_count_kv": 4,
        "qwen3.attention.key_length": 128,
        "qwen3.attention.value_length": 128,
        **extra,
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.tokens": ["a", "b", "c"],
    }


TEMPLATE = "{% if tools %}<tool_call>{% endif %}{% if enable_thinking %}<think>{% endif %}"


class FakeHub:
    """In-memory Hugging Face: API metadata, file listings and HTTP Range downloads."""

    def __init__(self) -> None:
        self.repos: dict[str, dict[str, Any]] = {}
        self.conversions: dict[str, list[dict[str, Any]]] = {}
        self.search: list[str] = []
        self.online = True
        self.requests: list[str] = []

    def add(self, repo: str, files: dict[str, tuple[int, bytes]], params: float = 4.2e9, **info: Any) -> None:
        self.repos[repo] = {
            "files": files,
            "info": {
                "id": repo, "downloads": 1234, "createdAt": "2026-11-02T00:00:00Z",
                "cardData": {"license": "apache-2.0"},
                "gguf": {"total": params, "chat_template": TEMPLATE}, **info,
            },
        }

    def urlopen(self, req: Any, timeout: float = 0) -> Any:
        url = req.full_url if hasattr(req, "full_url") else req
        self.requests.append(url)
        if not self.online:
            raise urllib.error.URLError("offline")
        parts = urllib.parse.urlsplit(url)
        if parts.hostname == "raw.githubusercontent.com":  # Shared reports: none here.
            raise urllib.error.URLError("offline")
        assert parts.hostname == "huggingface.co"
        path = urllib.parse.unquote(parts.path).strip("/").split("/")
        if path == ["api", "models"]:
            query = urllib.parse.parse_qs(parts.query)
            base = next((f.split(":", 2)[2] for f in query["filter"] if f.startswith("base_model:")), None)
            return self._reply(self.conversions.get(base, []) if base else [{"id": r} for r in self.search])
        repo = "/".join(path[2:4] if path[0] == "api" else path[:2])
        entry = self.repos.get(repo)
        if entry is None:
            raise urllib.error.HTTPError(url, 404, "Not Found", Message(), None)
        if path[0] == "api":
            if "tree" in path:
                return self._reply([{"type": "file", "path": p, "size": s} for p, (s, _) in entry["files"].items()])
            return self._reply(entry["info"])
        data = entry["files"]["/".join(path[4:])][1]
        if entry["info"].get("gated"):
            raise urllib.error.HTTPError(url, 401, "Unauthorized", Message(), None)
        start, end = req.get_header("Range").removeprefix("bytes=").split("-")
        return self._reply(data[int(start):int(end) + 1], status=206)

    @staticmethod
    def _reply(body: Any, status: int = 200) -> Any:
        resp: Any = io.BytesIO(body if isinstance(body, bytes) else json.dumps(body).encode())
        resp.status = status
        resp.headers = Message()
        return resp


@pytest.fixture
def hub(monkeypatch) -> FakeHub:
    fake = FakeHub()
    monkeypatch.setattr(urllib.request, "urlopen", fake.urlopen)
    header = _gguf(_dense_header())
    fake.add("acme/Tiny-4B-GGUF", {
        "Tiny-4B-Q4_K_M.gguf": (int(2.5 * GIB), header),
        "Tiny-4B-UD-Q4_K_XL.gguf": (int(2.7 * GIB), header),
        "Tiny-4B-Q8_0.gguf": (int(4.2 * GIB), header),
        "mmproj-F16.gguf": (int(0.6 * GIB), b""),
        "mtp-Tiny-4B-Q4_K_M.gguf": (int(0.05 * GIB), b""),
        "README.md": (100, b""),
    })
    return fake


# ----------------------------------------------------------------- labels and references


@pytest.mark.parametrize(("name", "label"), [
    ("Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf", "UD-Q4_K_XL"),
    ("model.Q5_K_M.gguf", "Q5_K_M"),
    ("gpt-oss-20b-mxfp4.gguf", "MXFP4"),
    ("BF16/model-BF16-00001-of-00002.gguf", "BF16"),
    ("plain-model.gguf", None),
])
def test_quant_labels_come_from_real_file_names(name: str, label: str | None) -> None:
    assert parse_quant_label(name) == label


def test_quant_labels_typed_by_the_user() -> None:
    assert validate_quant_label("ud-q4_k_xl") == "UD-Q4_K_XL"
    assert validate_quant_label("iq4_xs") == "IQ4_XS"
    with pytest.raises(ValueError, match="unknown quantization"):
        validate_quant_label("banana")


def test_repository_references() -> None:
    ref = parse_repo_ref("https://huggingface.co/acme/Tiny-4B-GGUF/blob/main/sub/Tiny-4B-Q4_K_M.gguf?download=true")
    assert ref is not None
    assert (ref.repo_id, ref.filename, ref.revision) == ("acme/Tiny-4B-GGUF", "sub/Tiny-4B-Q4_K_M.gguf", "main")
    ref = parse_repo_ref("hf.co/acme/Tiny-4B-GGUF:Q8_0")
    assert ref is not None and (ref.repo_id, ref.quant) == ("acme/Tiny-4B-GGUF", "Q8_0")
    assert parse_repo_ref("qwen3.5-4b") is None
    assert parse_repo_ref("models/file.gguf") is None


def test_file_grouping_merges_shards_and_keeps_whole_files() -> None:
    def entry(path: str, gib: float) -> dict[str, Any]:
        return {"type": "file", "path": path, "size": int(gib * GIB)}

    files, projector = group_gguf_files([
        entry("M-Q8_0-00001-of-00002.gguf", 20), entry("M-Q8_0-00002-of-00002.gguf", 14),
        entry("M-Q4_K_M.gguf", 19), entry("M-Q4_K_M-00001-of-00002.gguf", 10), entry("M-Q4_K_M-00002-of-00002.gguf", 9),
        entry("mmproj-F16.gguf", 0.9), entry("mmproj-F32.gguf", 1.7), entry("M-draft-Q8_0.gguf", 0.4),
    ], params=35e9)
    by_quant = {f["quant"]: f for f in files}
    assert set(by_quant) == {"Q8_0", "Q4_K_M"}
    assert by_quant["Q8_0"]["size_gib"] == pytest.approx(34, abs=0.01)
    assert by_quant["Q4_K_M"]["file"] == "M-Q4_K_M.gguf"
    assert projector is not None and projector["file"] == "mmproj-F16.gguf"


# ------------------------------------------------------------------------ exact headers


def _spec(tmp_path: Path, meta: dict[str, Any], tensors: list[tuple[str, tuple[int, ...]]]) -> ModelSpec:
    path = tmp_path / "Model-Q4_K_M.gguf"
    path.write_bytes(_gguf(meta, tensors))
    return model_spec_from_gguf(path)


def test_header_per_layer_heads_and_sliding_window(tmp_path: Path) -> None:
    spec = _spec(tmp_path, {
        "general.architecture": "gemma3", "gemma3.block_count": 12, "gemma3.context_length": 131072,
        "gemma3.embedding_length": 1024, "gemma3.attention.head_count": 4, "gemma3.attention.head_count_kv": 1,
        "gemma3.attention.key_length": 256, "gemma3.attention.value_length": 256, "gemma3.attention.sliding_window": 1024,
    }, [("token_embd.weight", (1024, 1000))])
    # Every sixth layer is global: 2 layers grow with the context, 10 stop at window + one 512 batch.
    kv_bytes, _ = compute_kv_bytes(spec, 32768, "f16")
    assert kv_bytes == pytest.approx((2 * 32768 + 10 * (1024 + 512)) * 512 * 2)


def test_header_hybrid_recurrent_layers_do_not_grow(tmp_path: Path) -> None:
    spec = _spec(tmp_path, {
        "general.architecture": "nemotron_h", "nemotron_h.block_count": 4, "nemotron_h.context_length": 65536,
        "nemotron_h.embedding_length": 1024, "nemotron_h.feed_forward_length": [0, 4096, 0, 4096],
        "nemotron_h.attention.head_count": 8, "nemotron_h.attention.head_count_kv": [0, 0, 2, 0],
        "nemotron_h.ssm.conv_kernel": 4, "nemotron_h.ssm.state_size": 16, "nemotron_h.ssm.inner_size": 2048,
    }, [("token_embd.weight", (1024, 1000))])
    small, _ = compute_kv_bytes(spec, 8192, "f16")
    large, _ = compute_kv_bytes(spec, 16384, "f16")
    assert large - small == pytest.approx(8192 * 2 * 256 * 2)  # Only the attention layer: 2 heads x (128 K + 128 V) x 2 B
    assert spec.recurrent_state_bytes > 0


def test_header_experts_that_change_per_layer(tmp_path: Path) -> None:
    arch = "nemotron_h_moe"
    meta = {
        "general.architecture": arch, f"{arch}.block_count": 3, f"{arch}.context_length": 8192,
        f"{arch}.embedding_length": 4096, f"{arch}.feed_forward_length": [0, 2048, 4096],
        f"{arch}.attention.head_count": 32, f"{arch}.expert_count": 64,
        f"{arch}.expert_used_count": [0, 2, 1], f"{arch}.expert_feed_forward_length": [0, 2048, 4096],
        f"{arch}.moe_latent_size": 1024,
    }
    tensors: list[tuple[str, tuple[int, ...]]] = [("token_embd.weight", (4096, 131072))]
    for il, ffn, experts in ((1, 2048, 64), (2, 4096, 32)):  # Layer 2 was pruned to 32 experts.
        tensors += [(f"blk.{il}.ffn_up_exps.weight", (1024, ffn, experts)), (f"blk.{il}.ffn_down_exps.weight", (ffn, 1024, experts, 1))]
    spec = _spec(tmp_path, meta, tensors)
    dense, one_a, one_b = 4096 * 131072 / 1e9, 2 * 1024 * 2048 / 1e9, 2 * 1024 * 4096 / 1e9
    assert spec.params_b == pytest.approx(dense + 64 * one_a + 32 * one_b, abs=1e-3)
    assert spec.active_params_b == pytest.approx(dense + 2 * one_a + 1 * one_b, abs=1e-3)
    # Without the tensor table, the header fields alone give the size before pruning.
    fields_only = spec_from_metadata({**meta, "_file_size_bytes": 1e9}, "m", total_params=2e9)
    assert fields_only.expert_params_b == pytest.approx(64 * one_a + 64 * one_b, abs=1e-3)


# ------------------------------------------------------------------- repository resolution


def test_resolve_gguf_repository_exactly(hub: FakeHub) -> None:
    spec = resolve_hf_model("acme/Tiny-4B-GGUF")
    assert [f["quant"] for f in spec.files] == ["Q4_K_M", "UD-Q4_K_XL", "Q8_0"]
    assert spec.params_b == pytest.approx(4.2)
    assert (spec.n_layers, spec.max_ctx, spec.license, spec.release_date) == (32, 131072, "apache-2.0", "2026-11")
    assert spec.mmproj_gib == pytest.approx(0.6, abs=0.01)
    assert spec.supports_tools and spec.supports_thinking and spec.thinking_switch


def test_resolution_is_cached_and_works_offline(hub: FakeHub) -> None:
    with pytest.raises(HubError, match="not cached yet"):
        resolve_hf_model("acme/Tiny-4B-GGUF", offline=True)
    first = resolve_hf_model("acme/Tiny-4B-GGUF")
    hub.online = False
    assert resolve_hf_model("acme/Tiny-4B-GGUF", offline=True).to_dict() == first.to_dict()
    assert resolve_hf_model("acme/Tiny-4B-GGUF", ttl_hours=0).to_dict() == first.to_dict()  # Stale, but better than nothing.


def test_original_repository_leads_to_its_trusted_conversion(hub: FakeHub) -> None:
    hub.add("lab/Tiny-4B", {"model.safetensors": (8 * GIB, b"")}, gguf=None)
    hub.add("unsloth/Tiny-4B-GGUF", hub.repos["acme/Tiny-4B-GGUF"]["files"])
    hub.conversions["lab/Tiny-4B"] = [{"id": "stranger/Tiny-4B-GGUF", "downloads": 10 ** 7}, {"id": "unsloth/Tiny-4B-GGUF", "downloads": 500}]
    spec = resolve_hf_model("lab/Tiny-4B")
    assert spec.hf_gguf_repo == "unsloth/Tiny-4B-GGUF"
    assert "lab/Tiny-4B has no GGUF" in spec.notes


def test_repositories_that_cannot_be_used_explain_why(hub: FakeHub) -> None:
    hub.add("lab/Painter", {}, pipeline_tag="text-to-image")
    hub.add("lab/Voice-GGUF", {"Voice-Q4_K_M.gguf": (2 * GIB, _gguf({"general.architecture": "tts"}))}, params=4e9)
    with pytest.raises(HubError, match="text-to-image model, not an LLM"):
        resolve_hf_model("lab/Painter")
    with pytest.raises(HubError, match="private/gated"):
        resolve_hf_model("lab/Missing")
    with pytest.raises(ValueError, match="not a text-generation GGUF"):
        resolve_hf_model("lab/Voice-GGUF")


def test_gated_repository_still_lists_its_real_files(hub: FakeHub) -> None:
    hub.add("google/Gated-4B-GGUF", {"Gated-4B-Q4_0.gguf": (int(2.4 * GIB), b"")}, gated="manual")
    model = replace(next(m for m in get_all_models() if not m.is_moe), hf_gguf_repo="google/Gated-4B-GGUF", params_b=4.2, files=[])
    assert [f["quant"] for f in enrich_catalog_model(model).files] == ["Q4_0"]
    hub.online = False
    assert enrich_catalog_model(model) == model


def test_resolve_model_accepts_every_kind_of_reference(hub: FakeHub, tmp_path: Path) -> None:
    assert resolve_model("qwen3.5-4b")[0].id == "qwen3.5-4b"
    model, quant = resolve_model("hf.co/acme/Tiny-4B-GGUF:UD-Q4_K_XL", online=True)
    assert (model.hf_gguf_repo, quant) == ("acme/Tiny-4B-GGUF", "UD-Q4_K_XL")
    local = tmp_path / "Mine-Q4_K_M.gguf"
    local.write_bytes(_gguf(_dense_header(), [("token_embd.weight", (2560, 100))]))
    assert resolve_model(str(local))[0].local_path
    hub.search = ["acme/Tiny-4B-GGUF"]
    with pytest.raises(KeyError, match="acme/Tiny-4B-GGUF"):
        resolve_model("tiny", online=True)


def test_every_published_file_is_analyzed(hub: FakeHub) -> None:
    _, fits, best = analyze_repository("acme/Tiny-4B-GGUF", hw=_make_hw(), use_total_vram=True, include_vision=False)
    assert [f.quant.name for f in fits] == ["Q8_0", "UD-Q4_K_XL", "Q4_K_M"]
    assert fits[-1].memory.weights_gib == pytest.approx(2.5, abs=0.01)
    assert best is not None and best.quant.name in {f.quant.name for f in fits}
    with pytest.raises(KeyError, match="IQ1_S is not published"):
        analyze_repository("acme/Tiny-4B-GGUF:IQ1_S", hw=_make_hw())


def test_registry_carries_exact_builtin_data() -> None:
    registry = json.loads((Path(__file__).parents[1] / "registry" / "models.json").read_text(encoding="utf-8"))
    for model in registry["models"] + registry["builtin_exact"]:
        assert 0.1 < model["params_b"] < 5000, model["id"]
        assert (model["active_params_b"] or 0) <= model["params_b"], model["id"]
        for f in model["files"]:
            bits = f["size_gib"] * GIB * 8 / (model["params_b"] * 1e9)
            assert 1.0 < bits < 33, (model["id"], f)
    path = get_hf_cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(registry), encoding="utf-8")
    exact = {m.id: m for m in get_all_models()}["qwen3.5-4b"]
    assert exact.files and exact.kv_elems_full


# ------------------------------------------------------------------------- tuning profiles


@pytest.fixture
def tiny(hub: FakeHub) -> ModelSpec:
    return resolve_hf_model("acme/Tiny-4B-GGUF")


@pytest.mark.parametrize("app", list(APPS))
def test_every_app_and_harness_gets_a_complete_profile(app: str, tiny: ModelSpec) -> None:
    for harness in [None, *HARNESS_NEEDS]:
        p = build_tuning(hw=_make_hw(), model=tiny, app=app, harness=harness, use_total_vram=True)
        json.dumps(p.to_dict())
        assert p.settings and all(s.why for s in p.settings)
        if harness:
            assert p.wiring is not None and p.wiring.run
            assert p.fit.ctx_size >= min(HARNESS_NEEDS[harness].min_ctx, tiny.max_ctx)
            assert all(s.why for s in p.wiring.settings)


def test_llama_cpp_command_matches_the_fit(tiny: ModelSpec) -> None:
    p = build_tuning(hw=_make_hw(), model=tiny, app="llama.cpp", harness="opencode", use_total_vram=True, n_parallel=1)
    args = p.commands[0].split()
    assert args[args.index("-hf") + 1] == f"acme/Tiny-4B-GGUF:{p.fit.quant.name}"
    assert args[args.index("-c") + 1] == str(p.fit.ctx_size)
    assert "--jinja" in args and "--no-mmproj" in args
    config = json.loads(next(f.content for f in p.files if f.name == "opencode.json"))
    provider = next(iter(config["provider"].values()))
    alias = args[args.index("--alias") + 1]
    assert provider["models"][alias]["limit"]["context"] == p.fit.ctx_size
    assert provider["options"]["baseURL"] == "http://127.0.0.1:8080/v1"


def test_larger_context_never_costs_kv_quality(tiny: ModelSpec) -> None:
    def fit_at(ctx: int) -> Any:
        fit = optimize_for_model(hw=_make_hw(), model=tiny, ctx_size=ctx, use_total_vram=True, include_vision=False)
        return replace(fit, kv_cache_type="q8_0" if ctx <= 16384 else "q4_0")

    assert tuning.pick_context(fit_at, 16384, 65536, 131072).ctx_size == 16384


def test_thinking_follows_speed_and_user_choice(tiny: ModelSpec) -> None:
    assert tuning.decide_thinking(tiny, 40.0, None) is True
    assert tuning.decide_thinking(tiny, 4.0, None) is False
    assert tuning.decide_thinking(tiny, 4.0, True) is True
    assert tuning.decide_thinking(replace(tiny, supports_thinking=False), 40.0, None) is None


def test_codex_profile_is_valid_toml(tiny: ModelSpec) -> None:
    tomllib = pytest.importorskip("tomllib")  # Python 3.11+
    p = build_tuning(hw=_make_hw(), model=tiny, app="lmstudio", harness="codex", use_total_vram=True)
    config = tomllib.loads(next(f.content for f in p.files if f.name.endswith(".toml")))
    provider = config["model_providers"][config["model_provider"]]
    assert provider["wire_api"] == "responses" and provider["base_url"].endswith(":1234/v1")
    assert config["model_context_window"] == p.fit.ctx_size


def test_environment_scripts_are_quoted() -> None:
    env = {"A": "it's $HOME"}
    assert env_script(env) == "$env:A = 'it''s $HOME'"
    assert env_script(env, "bash").startswith("export A=") and "$HOME" in env_script(env, "bash")


def test_gpu_blind_llama_server_is_not_preferred(monkeypatch, tiny: ModelSpec) -> None:
    hw = replace(_make_hw(), runtimes=DetectedRuntimes(llama_server_path="llama-server", lmstudio_path="lms"))
    fit = optimize_for_model(hw=hw, model=tiny, use_total_vram=True)
    for sees_gpu, expected in ((False, "lmstudio"), (True, "llama.cpp"), (None, "llama.cpp")):
        monkeypatch.setattr(tuning, "llama_server_sees_gpu", lambda _p, v=sees_gpu: v)
        monkeypatch.setattr(launcher, "llama_server_sees_gpu", lambda _p, v=sees_gpu: v)
        assert tuning.installed_app(hw) == expected
        assert launcher.build_launch_plan(hw, fit).engine == expected
    assert lmstudio_key(tiny) == "tiny-4b"


# ------------------------------------------------------------------------------------- CLI


@pytest.fixture
def run_cli(hub: FakeHub, monkeypatch, capsys) -> Any:
    monkeypatch.setattr(cli, "detect_hardware", lambda disk_path=None: _make_hw())

    def run(*argv: str) -> tuple[int, str]:
        code = cli.main(list(argv))
        return code, capsys.readouterr().out

    return run


@pytest.mark.parametrize("argv", [
    ("hf", "acme/Tiny-4B-GGUF"),
    ("tune", "acme/Tiny-4B-GGUF", "--app", "ollama", "--harness", "aider"),
    ("check", "acme/Tiny-4B-GGUF:UD-Q4_K_XL"),
    ("run", "acme/Tiny-4B-GGUF", "--dry-run"),
    ("vs", "acme/Tiny-4B-GGUF", "qwen3.5-4b"),
    ("compare", "acme/Tiny-4B-GGUF"),
    ("config", "path"),
    ("config", "set", "default_ctx", "8192"),
])
def test_json_output_is_only_json(run_cli: Any, argv: tuple[str, ...]) -> None:
    code, out = run_cli(*argv, "--json")
    assert code == 0
    assert out.isascii()  # Readable through a Windows pipe, whatever its code page.
    assert "error" not in json.loads(out)


def test_json_errors_stay_json(run_cli: Any) -> None:
    code, out = run_cli("check", "no-such-model", "--json")
    assert code == 1 and "no-such-model" in json.loads(out)["error"]
    code, out = run_cli("config", "set", "--json")
    assert code == 2 and json.loads(out)["error"].startswith("Usage:")
    code, out = run_cli("tune", "acme/Tiny-4B-GGUF", "--quant", "IQ1_S", "--json")
    assert code == 1 and "UD-Q4_K_XL" in json.loads(out)["error"]


def test_human_output_of_new_commands(run_cli: Any) -> None:
    code, out = run_cli("hf", "acme/Tiny-4B-GGUF", "--total-vram")
    assert code == 0 and "Q8_0" in out and "wtl tune acme/Tiny-4B-GGUF" in out
    code, out = run_cli("tune", "acme/Tiny-4B-GGUF", "--app", "llama.cpp", "--harness", "claude-code", "--total-vram")
    assert code == 0 and "ANTHROPIC_BASE_URL" in out and "llama-server" in out


def test_tune_writes_files_and_keeps_a_backup(run_cli: Any, tmp_path: Path) -> None:
    out_dir = tmp_path / "profile"
    argv = ("tune", "acme/Tiny-4B-GGUF", "--app", "llama.cpp", "--harness", "opencode", "--out", str(out_dir), "--json")
    code, out = run_cli(*argv)
    written = [Path(p).name for p in json.loads(out)["written"]]
    assert code == 0 and {"opencode.json", "start-llama-server.ps1"} <= set(written)
    config = out_dir / "opencode.json"
    config.write_text('{"mine": true}', encoding="utf-8")
    run_cli(*argv)
    assert (out_dir / "opencode.json.bak").read_text(encoding="utf-8") == '{"mine": true}'
    assert "provider" in json.loads(config.read_text(encoding="utf-8"))


def test_web_page_tune_and_hf_endpoints() -> None:
    import json
    import threading
    import urllib.error
    import urllib.request

    from local_ai_fit.web import create_server

    server = create_server(host="127.0.0.1", port=0)
    base = f"http://127.0.0.1:{server.server_address[1]}"
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def get(path: str) -> tuple[int, str]:
        try:
            with urllib.request.urlopen(base + path, timeout=15) as response:
                return response.status, response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode("utf-8")

    try:
        page = get("/")[1]
        assert 'role="tablist"' in page and "claude-code" in page
        assert not any(mark in page for mark in ("__LOGO__", "__FAVICON__", "__OPTIONS__"))

        status, body = get("/api/tune?model=qwen3.5-4b&app=ollama&harness=claude-code&offline=1&gpu_vram=12&ram=32")
        profile = json.loads(body)
        assert status == 200
        assert (profile["app"], profile["harness"]) == ("ollama", "claude-code")
        assert profile["commands"] and profile["harness_setup"]["run"] and "OLLAMA_" in profile["env_script"]

        # The browser must not be able to make the server read files of this computer.
        for reference in ("../secret.gguf", "C:/models/x.gguf", "%5C%5Chost%5Cshare%5Cx.gguf", "model.gguf"):
            status, body = get(f"/api/tune?model={reference}&offline=1")
            assert status == 400 and "Local files" in json.loads(body)["error"]

        status, body = get("/api/tune?model=no-such-model&offline=1")
        assert status == 400 and "no-such-model" in json.loads(body)["error"]
        assert json.loads(get("/api/hf?repo=gemma&offline=1")[1]) == {"repositories": []}
    finally:
        server.shutdown()
        server.server_close()


def test_untested_model_is_never_ranked_above_measured_ones() -> None:
    from local_ai_fit.hf_sync import _estimate_quality_rank, load_hf_cache

    # A 20B upload nobody measured stays below the 20B-27B models that were (92 to 96.5),
    # however recent or popular it is.
    assert _estimate_quality_rank(20.4, 20.4, "2026-12", 10_000) <= 84.0
    assert _estimate_quality_rank(20.4, 20.4, "2026-12", 5_000_000) <= 90.0
    assert _estimate_quality_rank(2.0, 2.0, "2026-12", 10_000) < 70.0

    # Lists written with the older, higher guesses are corrected when they are read.
    stale = _spec_dict(id="hf-unknown-20b", quality_rank=99.0, score_source="estimated", params_b=20.4)
    measured = _spec_dict(id="hf-measured-20b", quality_rank=92.0, score_source="curated", params_b=20.4)
    path = get_hf_cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"models": [stale, measured]}), encoding="utf-8")
    ranks = {m.id: m.quality_rank for m in load_hf_cache()}
    assert ranks["hf-unknown-20b"] <= 84.0
    assert ranks["hf-measured-20b"] == 92.0


def _spec_dict(**over: Any) -> dict[str, Any]:
    spec = replace(get_all_models()[0], **over)
    return spec.to_dict()
