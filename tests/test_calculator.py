"""Unit tests for VRAM/KV-cache math, MoE/MLA, GGUF reader, and recommenders."""

from __future__ import annotations

import struct
from dataclasses import replace
from pathlib import Path

from local_ai_fit.calculator import compute_kv_bytes, compute_weights_bytes, estimate_fit
from local_ai_fit.catalog import get_model
from local_ai_fit.gguf_reader import model_spec_from_gguf
from local_ai_fit.models import CpuInfo, DiskInfo, GpuInfo, HardwareInfo, RamInfo
from local_ai_fit.quant import get_quant
from local_ai_fit.recommender import build_engine_commands, optimize_for_model


def _make_hw(
    vram_total: float = 6.0,
    vram_free: float = 5.5,
    bw_gbps: float = 192.0,
    ram_total: float = 32.0,
    ram_avail: float = 24.0,
    ram_bw: float = 51.2,
    has_tc: bool = False,
) -> HardwareInfo:
    return HardwareInfo(
        os_name="Windows",
        os_version="11",
        cpu=CpuInfo("Ryzen 7 5700X", 8, 16, avx2=True, avx512=False),
        ram=RamInfo(ram_total, ram_avail, speed_mt_s=3200, channels_estimated=2, ddr_generation="DDR4", bandwidth_gbps=ram_bw),
        gpus=[
            GpuInfo(
                index=0,
                name="NVIDIA GeForce GTX 1660",
                vendor="nvidia",
                vram_total_gib=vram_total,
                vram_free_gib=vram_free,
                vram_used_gib=vram_total - vram_free,
                bandwidth_gbps=bw_gbps,
                compute_capability="7.5",
                pcie_gen=3,
                pcie_width=16,
                has_tensor_cores=has_tc,
                supports_flash_attn=True,
            )
        ],
        disk=DiskInfo("C:\\", 1000.0, 400.0),
    )


def test_kv_cache_exact_gqa_formula() -> None:
    # Llama 3.1 8B: 32 layers, 8 kv heads, 128 head_dim
    m = get_model("llama3.1-8b")
    kv_f16, per_tok_f16 = compute_kv_bytes(m, 8192, "f16")
    # 2 * 32 * 8 * 128 * 2 bytes = 131072 bytes/token = 128 KiB/token -> 1 GiB at 8192 ctx
    assert abs(per_tok_f16 - 131072.0) < 1e-6
    assert abs(kv_f16 / (1024 ** 3) - 1.0) < 1e-6

    kv_q8, _ = compute_kv_bytes(m, 8192, "q8_0")
    assert abs((kv_q8 / kv_f16) - (34.0 / 64.0)) < 1e-6


def test_kv_cache_mla_is_much_smaller() -> None:
    m = get_model("deepseek-r1-671b")
    kv_mla, per_tok = compute_kv_bytes(m, 16384, "f16")
    # 61 * (512 + 64) * 2 = 70272 bytes/token (tiny compared to standard MHA 128 heads)
    assert abs(per_tok - (61 * 576 * 2)) < 1e-6
    assert kv_mla / (1024 ** 3) < 1.2


def test_kv_cache_sliding_window_gemma3() -> None:
    m = get_model("gemma3-12b")
    # At 16k ctx, most layers stay capped at sliding window 1024
    kv_sw, _ = compute_kv_bytes(m, 16384, "f16")
    no_sw = get_model("gemma3-12b")
    # Compare vs full 48-layer global attention
    full_global = 48 * 2 * 8 * 256 * 2 * 16384
    assert kv_sw < full_global * 0.30


def test_weights_use_real_bpw() -> None:
    m = get_model("llama3.1-8b")
    w_q4km = compute_weights_bytes(m, get_quant("Q4_K_M")) / (1024 ** 3)
    w_q8 = compute_weights_bytes(m, get_quant("Q8_0")) / (1024 ** 3)
    assert 4.4 < w_q4km < 4.9
    assert 7.8 < w_q8 < 8.3


def test_fit_tiers_and_hybrid_offload() -> None:
    hw = _make_hw(vram_total=6.0, vram_free=5.5, ram_total=32.0, ram_avail=24.0)
    small = estimate_fit(hw, get_model("qwen3-4b"), get_quant("Q4_K_M"), ctx_size=8192, kv_cache_type="q8_0")
    assert small.fit_tier in ("optimal_gpu", "tight_gpu")
    assert small.n_gpu_layers == small.total_layers
    assert small.speed.decode_tps > 25.0

    big = estimate_fit(hw, get_model("qwen3-14b"), get_quant("Q4_K_M"), ctx_size=8192, kv_cache_type="q8_0")
    assert big.fit_tier == "hybrid"
    assert 0 < big.n_gpu_layers < big.total_layers
    assert big.speed.decode_tps < small.speed.decode_tps


def test_moe_speed_beats_same_size_dense() -> None:
    hw = _make_hw(vram_total=24.0, vram_free=22.0, bw_gbps=936.0, has_tc=True)
    moe = estimate_fit(hw, get_model("qwen3-30b-a3b"), get_quant("Q4_K_M"), ctx_size=8192, kv_cache_type="q8_0")
    dense = estimate_fit(hw, get_model("qwen3-32b"), get_quant("Q4_K_M"), ctx_size=8192, kv_cache_type="q8_0")
    assert moe.speed.decode_tps > dense.speed.decode_tps * 5.0


def test_engine_commands_generated_for_all_three() -> None:
    hw = _make_hw()
    fit = optimize_for_model(hw, get_model("qwen3-4b"), ctx_size=8192)
    cmds = build_engine_commands(hw, fit)
    assert set(cmds.keys()) == {"llama.cpp", "ollama", "lmstudio"}
    assert "llama-server" in cmds["llama.cpp"].command
    assert "-t 8" in cmds["llama.cpp"].command
    assert "ollama run" in cmds["ollama"].command
    assert "Modelfile" in (cmds["ollama"].extra_config or "")
    assert "lms load" in cmds["lmstudio"].command


def test_gguf_header_reader(tmp_path: Path) -> None:
    # Build a minimal valid GGUF v3 file in temp dir
    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def kv_str(k: str, v: str) -> bytes:
        return pack_str(k) + struct.pack("<I", 8) + pack_str(v)

    def kv_u32(k: str, v: int) -> bytes:
        return pack_str(k) + struct.pack("<II", 4, v)

    kvs = [
        kv_str("general.architecture", "qwen3"),
        kv_str("general.name", "Test Qwen3 Mini"),
        kv_u32("general.file_type", 15),  # Q4_K_M
        kv_u32("qwen3.block_count", 28),
        kv_u32("qwen3.embedding_length", 2048),
        kv_u32("qwen3.attention.head_count", 16),
        kv_u32("qwen3.attention.head_count_kv", 8),
        kv_u32("qwen3.attention.key_length", 128),
        kv_u32("qwen3.context_length", 32768),
    ]
    gguf_file = tmp_path / "test-qwen3-Q4_K_M.gguf"
    with gguf_file.open("wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, 0, len(kvs)))
        for item in kvs:
            f.write(item)
        # Pad fake weights so size is ~10 MiB
        f.write(b"\x00" * (10 * 1024 * 1024))

    spec = model_spec_from_gguf(gguf_file)
    assert spec.family == "qwen3"
    assert spec.n_layers == 28
    assert spec.n_kv_heads == 8
    assert spec.head_dim == 128
    assert spec.exact_quant == "Q4_K_M"
    assert spec.max_ctx == 32768


def test_config_coercion_and_calibration_math() -> None:
    from local_ai_fit.config import coerce_config_value

    assert coerce_config_value("default_engine", "ollama") == "ollama"
    assert coerce_config_value("vram_reserve_gib", "0.75") == 0.75
    assert coerce_config_value("n_parallel", "2") == 2
    assert coerce_config_value("use_total_vram", "true") is True
    assert coerce_config_value("default_ctx", "auto") is None


def test_hardware_overrides_and_reserves() -> None:
    from local_ai_fit.service import apply_hardware_overrides

    hw = _make_hw(vram_total=6.0, vram_free=4.0, bw_gbps=192.0)
    sim = apply_hardware_overrides(hw, gpu_name="RTX 3090", gpu_vram_gib=24.0, ram_gib=64.0)
    assert sim.primary_gpu is not None
    assert sim.primary_gpu.vram_total_gib == 24.0
    assert sim.primary_gpu.bandwidth_gbps == 936.0
    assert sim.ram.total_gib == 64.0

    # Reserve reduces usable VRAM budget
    fit_no_res = estimate_fit(hw, get_model("qwen3-4b"), get_quant("Q4_K_M"), ctx_size=8192, vram_reserve_gib=0.0)
    fit_with_res = estimate_fit(hw, get_model("qwen3-4b"), get_quant("Q4_K_M"), ctx_size=8192, vram_reserve_gib=1.0)
    assert abs((fit_no_res.vram_budget_gib - fit_with_res.vram_budget_gib) - 1.0) < 1e-6


def test_export_creates_launchers_for_all_engines(tmp_path: Path) -> None:
    from local_ai_fit.exporter import export_configs

    hw = _make_hw()
    fit = optimize_for_model(hw, get_model("qwen3-4b"), ctx_size=8192)
    files = export_configs(fit, out_dir=tmp_path, engine="all", n_parallel=2)
    names = {p.name for p in files}
    assert "run_qwen3-4b_llamacpp.ps1" in names
    assert "run_qwen3-4b_llamacpp.sh" in names
    assert "Modelfile.qwen3-4b" in names
    assert "run_qwen3-4b_ollama.ps1" in names
    assert "lmstudio_qwen3-4b.txt" in names
    assert 'OLLAMA_NUM_PARALLEL = "2"' in (tmp_path / "run_qwen3-4b_ollama.ps1").read_text(encoding="utf-8")


def test_custom_models_roundtrip(tmp_path: Path) -> None:
    from local_ai_fit.custom_models import add_custom_model, load_custom_models, remove_custom_model

    db = tmp_path / "custom_models.json"
    spec = get_model("qwen3-4b")
    spec = type(spec)(**{**spec.to_dict(), "id": "my-custom-4b", "name": "My Custom 4B"})
    add_custom_model(spec, path=db)
    loaded = load_custom_models(path=db)
    assert len(loaded) == 1 and loaded[0].id == "my-custom-4b"
    assert remove_custom_model("my-custom-4b", path=db) is True
    assert load_custom_models(path=db) == []


def test_harness_recommend_and_select() -> None:
    from local_ai_fit.config import coerce_config_value
    from local_ai_fit.harness import recommend_harnesses

    assert coerce_config_value("default_harness", "opencode") == "opencode"
    hw = _make_hw(vram_total=12.0, vram_free=11.0, ram_total=32.0, ram_avail=24.0)
    fit = optimize_for_model(hw, get_model("qwen2.5-coder-7b"), ctx_size=8192)
    coding = recommend_harnesses(hw, use_case="coding", engine="ollama", fit=fit, limit=3)
    assert len(coding) == 3
    assert coding[0].harness.id in ("opencode", "aider", "open-webui", "cline", "continue")

    chosen = recommend_harnesses(hw, use_case="coding", engine="llama.cpp", fit=fit, selected_harness="aider")
    assert len(chosen) == 1
    assert chosen[0].harness.id == "aider"
    assert "http://127.0.0.1:8080/v1" in chosen[0].setup_cmd


def test_proposals_and_compare_matrix() -> None:
    from local_ai_fit.service import analyze_catalog, build_proposals, compare_matrix

    hw = _make_hw(vram_total=12.0, vram_free=11.0, bw_gbps=360.0, ram_total=32.0, ram_avail=24.0, has_tc=True)
    _, results = analyze_catalog(hw=hw, use_total_vram=True)
    props = build_proposals(hw=hw, results=results, use_total_vram=True)
    assert len(props) >= 2
    assert props[0]["key"] == "overall"
    coding = next((p for p in props if p["key"] == "coding"), None)
    assert coding is None or "coding" in coding["fit"]["model"]["use_cases"]

    small = _make_hw(vram_total=6.0, vram_free=5.2, bw_gbps=190.0, ram_total=32.0, ram_avail=24.0, has_tc=True)
    _, found = analyze_catalog(hw=small)
    by_key = {p["key"]: p["fit"] for p in build_proposals(hw=small, results=found)}
    smarter = by_key["quality"]  # A small card gets a second choice: stronger, slower, still readable.
    assert smarter["model"]["quality_rank"] > by_key["overall"]["model"]["quality_rank"]
    assert smarter["speed"]["decode_tps"] >= 8

    matrix = compare_matrix("qwen3-4b", hw=hw, ctx_size=8192, use_total_vram=True)
    assert len(matrix["cells"]) == len(matrix["quants"]) * len(matrix["kv_types"])


def test_web_server_endpoints() -> None:
    import json
    import threading
    import urllib.request
    from local_ai_fit.web import create_server

    server = create_server(host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        html = urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5).read().decode("utf-8")
        assert "What The" in html
        rec = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/recommend?gpu_name=RTX+3090&gpu_vram=24&ram=64", timeout=5).read())
        assert "proposals" in rec and len(rec["recommendations"]) > 0
        cmp_data = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/compare?model=qwen3-4b&gpu_vram=12", timeout=5).read())
        assert len(cmp_data["cells"]) > 0
        har = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/harnesses?use_case=coding", timeout=5).read())
        assert len(har["harnesses"]) > 0
    finally:
        server.shutdown()
        server.server_close()


def test_hybrid_linear_attention_kv_cache() -> None:
    # Qwen3.5 9B has 32 layers total, only 8 full-attention KV layers (24 linear DeltaNet)
    m = get_model("qwen3.5-9b")
    assert m.n_kv_layers == 8
    kv_total, per_tok = compute_kv_bytes(m, 16384, "f16")
    # Only 8 layers contribute per-token KV: 8 * 2 * 4 * 256 * 2 = 32768 B/tok
    assert abs(per_tok - 32768.0) < 1e-6
    assert kv_total / (1024 ** 3) < 0.85


def test_hf_sync_helpers() -> None:
    from local_ai_fit.hf_sync import _canonical_base_name, _extract_moe_params, _repo_to_model_spec

    assert _canonical_base_name("unsloth/gemma-4-12b-it-GGUF") == "gemma-4-12b"
    assert _extract_moe_params("unsloth/Qwen4-35B-A3B-GGUF", 35.0) == (True, 3.0)
    spec = _repo_to_model_spec(
        {
            "id": "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF",
            "pipeline_tag": "text-generation",
            "downloads": 83656,
            "lastModified": "2026-12-22T10:00:00Z",
            "gguf": {"total": 4_120_000_000, "architecture": "dory2", "context_length": 262144},
        },
        fetch_config=False,
    )
    assert spec is not None
    assert spec.params_b == 4.12
    assert spec.max_ctx == 262144
    assert spec.release_date == "2026-12"
    assert spec.source == "hf_live"


def test_sampling_and_max_gpu_context() -> None:
    from local_ai_fit.sampling import compute_max_gpu_context, recommend_sampling

    qwen = get_model("qwen3.5-4b")
    s_code = recommend_sampling(qwen, use_case="coding")
    assert s_code.temperature == 0.6 and s_code.top_k == 20
    gemma = get_model("gemma4-e2b")
    s_chat = recommend_sampling(gemma, use_case="general")
    assert s_chat.temperature == 1.0 and s_chat.top_k == 64

    hw = _make_hw(vram_total=6.0, vram_free=5.6)
    max_ctx = compute_max_gpu_context(hw, qwen, get_quant("Q4_K_M"), kv_cache_type="q8_0", use_total_vram=True)
    assert max_ctx >= 16384


def test_research_model_verdict_offline() -> None:
    from local_ai_fit.service import research_model

    hw = _make_hw(vram_total=6.0, vram_free=5.5, ram_total=32.0, ram_avail=24.0)
    rep = research_model("qwen3.5 4b", hw=hw, use_total_vram=True, online=False)
    assert len(rep["verdicts"]) >= 1
    v0 = rep["verdicts"][0]
    assert v0["suitable"] is True
    assert v0["fit"]["sampling"] is not None
    assert v0["fit"]["max_gpu_ctx"] is not None
    assert "--temp" in v0["fit"]["recommendations"]["llama.cpp"]["command"]
    assert "PARAMETER temperature" in v0["fit"]["recommendations"]["ollama"]["extra_config"]


def test_apps_recommender_and_api() -> None:
    from local_ai_fit.apps import get_app, recommend_apps
    from local_ai_fit.config import coerce_config_value

    assert coerce_config_value("default_app", "atomic-chat") == "atomic-chat"
    assert get_app("herdr").is_runner is False
    hw = _make_hw(vram_total=6.0, vram_free=5.5, ram_total=32.0, ram_avail=24.0)
    recs = recommend_apps(hw, use_case="coding")
    ids = {r.app.id for r in recs}
    assert {"lmstudio", "atomic-chat", "ollama", "llama.cpp", "unsloth-studio", "herdr"}.issubset(ids)
    # vLLM should be penalized on 6GB Windows hardware
    vllm = next(r for r in recs if r.app.id == "vllm")
    lmstudio = next(r for r in recs if r.app.id == "lmstudio")
    assert lmstudio.score > vllm.score


def test_registry_auto_sync_offline_safe(monkeypatch, tmp_path: Path) -> None:
    import json
    from local_ai_fit import config, hf_sync

    # Verify checked-in registry/models.json exists and parses cleanly
    reg_path = Path(__file__).resolve().parents[1] / "registry" / "models.json"
    assert reg_path.exists()
    data = json.loads(reg_path.read_text(encoding="utf-8"))
    assert data["count"] >= 10
    assert {"ollama", "openrouter", "huggingface_raw"}.issubset(data["sources"].keys())

    # Verify maybe_auto_sync handles unreachable URL silently
    monkeypatch.setattr(config, "get_config_dir", lambda: tmp_path)
    monkeypatch.setattr(hf_sync, "get_hf_cache_path", lambda: tmp_path / "hf_cache.json")
    assert hf_sync.maybe_auto_sync(True, 24, "http://127.0.0.1:9/nonexistent.json") is False
    assert config.UserConfig().auto_sync_hf is True


def test_mmproj_vision_and_multigpu_split() -> None:
    # Multimodal vision model accounts for mmproj encoder VRAM when include_vision=True
    gemma = get_model("gemma4-e2b")
    hw = _make_hw(vram_total=8.0, vram_free=7.5)
    f_vis = estimate_fit(hw, gemma, get_quant("Q4_K_M"), ctx_size=8192, include_vision=True)
    f_txt = estimate_fit(hw, gemma, get_quant("Q4_K_M"), ctx_size=8192, include_vision=False)
    assert f_vis.memory.mmproj_gib > 0.4
    assert f_txt.memory.mmproj_gib == 0.0
    assert f_vis.memory.total_gib > f_txt.memory.total_gib

    # Asymmetric multi-GPU emits --tensor-split and harmonic-weighted BW warning
    hw2 = _make_hw(vram_total=12.0, vram_free=11.0, bw_gbps=360.0)
    hw2.gpus.append(GpuInfo(1, "RTX 3090", "nvidia", 24.0, 23.0, 1.0, 936.0, has_tensor_cores=True))
    fit2 = optimize_for_model(hw2, get_model("qwen3.5-27b"), ctx_size=8192, use_total_vram=True)
    assert "--tensor-split" in fit2.recommendations["llama.cpp"].command
    assert any("Multi-GPU" in w for w in fit2.warnings)


def test_launcher_media_and_benchmarks_db() -> None:
    from local_ai_fit.benchmarks_db import lookup_benchmark_score
    from local_ai_fit.launcher import build_launch_plan
    from local_ai_fit.media import analyze_media_models

    score, src = lookup_benchmark_score("unsloth/Qwen4-35B-A3B-GGUF")
    assert score is not None and src == "curated"
    _, est_src = lookup_benchmark_score("unknown/brand-new-xyz-7b")
    assert est_src == "estimated"

    hw = _make_hw(vram_total=6.0, vram_free=5.5)
    media = analyze_media_models(hw, category="image", use_total_vram=True)
    assert len(media) >= 4
    fit = optimize_for_model(hw, get_model("qwen3.5-4b"), ctx_size=8192, use_total_vram=True)
    plan = build_launch_plan(hw, fit, preferred_engine="ollama")
    assert "ollama run" in plan.command


def test_bogus_hf_shard_rejected_and_mmproj_verified() -> None:
    from local_ai_fit.hf_sync import _repo_to_model_spec

    # A 1.11B draft/corrupted shard claiming to be 74B must be rejected!
    bad = _repo_to_model_spec(
        {
            "id": "someone/Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF",
            "pipeline_tag": "text-generation",
            "downloads": 5000,
            "gguf": {"total": 1_110_000_000, "architecture": "llama", "context_length": 65536},
        },
        fetch_config=False,
    )
    assert bad is None

    # Verified HF mmproj sizes
    assert get_model("gemma4-e2b").mmproj_gib == 0.92
    assert get_model("qwen3.5-4b").mmproj_gib == 0.63


def test_built_in_predictor_is_announced() -> None:
    model = get_model("qwen3-4b")
    plain = estimate_fit(_make_hw(), model, get_quant("Q4_K_M"), ctx_size=8192)
    ahead = estimate_fit(_make_hw(), replace(model, has_mtp=True), get_quant("Q4_K_M"), ctx_size=8192)
    assert not any("MTP" in w for w in plain.warnings)
    assert any("MTP" in w for w in ahead.warnings)
    assert ahead.speed.decode_tps == plain.speed.decode_tps  # Announced, not guessed.

