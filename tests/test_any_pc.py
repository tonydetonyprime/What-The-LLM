"""Every PC gets an answer that fits its own memory, in its own system's words."""

from __future__ import annotations

from dataclasses import replace

import pytest
from hardware_matrix import PROFILES

from local_ai_fit import blueprints, hardware, planner
from local_ai_fit.calculator import estimate_fit
from local_ai_fit.catalog import get_model
from local_ai_fit.quant import get_quant
from local_ai_fit.service import analyze_catalog
from local_ai_fit.web_api import dispatch

EVERY_PC = pytest.mark.parametrize("hw", PROFILES.values(), ids=PROFILES.keys())


@EVERY_PC
def test_the_recommended_model_fits_this_pc(hw):
    for use, context in (("general", 8192), ("coding", 32768)):
        _, results = analyze_catalog(hw, use_case=use, ctx_size=context, use_total_vram=True)
        best = results[0]
        assert best.fit_tier != "too_large" and best.speed.decode_tps > 0
        assert best.memory.gpu_total_gib <= hw.total_vram_gib + 0.1
        assert best.memory.ram_total_gib <= hw.ram.total_gib


@EVERY_PC
def test_every_blueprint_resolves_and_writes_a_script_for_this_system(hw, tmp_path):
    for blueprint in blueprints.BUILTIN.values():
        resolved = blueprints.resolve(blueprint, hw)
        written, _ = blueprints.write_files(resolved, tmp_path / blueprint["name"])
        script = "start.ps1" if hw.os_name == "Windows" else "start.sh"
        assert any(path.endswith(script) for path in written)
        assert not any(path.endswith(".ps1") for path in written) or hw.os_name == "Windows"


@EVERY_PC
def test_several_models_stay_inside_the_memory_that_counts(hw):
    result = planner.plan(hw, ["chat", "code", "search"])
    assert result["memory"] == ("graphics memory" if hw.gpus else "RAM")
    if result["together"]:
        used = sum(p.gpu_gib if hw.gpus else p.ram_gib for p in result["together"])
        assert used <= result["budget_gib"] + 1e-6
    lines, _ = planner.commands(hw, result[result["recommended"]], "ollama")
    assert lines[0].startswith("$env:" if hw.os_name == "Windows" else "export ")


def test_a_slow_machine_is_told_how_long_reading_takes():
    resolved = blueprints.resolve(blueprints.BUILTIN["coding-agent"], PROFILES["old office PC"])
    assert any("Reading a full context takes about" in w for w in resolved["warnings"])
    fast = blueprints.resolve(blueprints.BUILTIN["coding-agent"], PROFILES["high end"])
    assert not any("Reading a full context" in w for w in fast["warnings"])


def test_experts_left_in_ram_slow_prompt_reading():
    hw, model = PROFILES["small laptop"], get_model("qwen3.5-35b-a3b")
    split = estimate_fit(hw, model, get_quant("Q4_K_M"), ctx_size=8192, use_total_vram=True)
    big = replace(PROFILES["two cards"], cpu=hw.cpu)
    whole = estimate_fit(big, model, get_quant("Q4_K_M"), ctx_size=8192, use_total_vram=True)
    assert split.n_cpu_moe > 0 and split.speed.prefill_tps < whole.speed.prefill_tps / 4


def test_built_in_graphics_are_not_taken_for_a_graphics_card():
    for name in ("Intel(R) UHD Graphics 630", "Intel(R) Iris(R) Xe Graphics", "AMD Radeon(TM) Graphics", "AMD Radeon 780M",
                 "Intel(R) Arc(TM) Graphics"):
        assert hardware.is_integrated(name, 1.0), name
    for name in ("AMD Radeon RX 7800 XT", "Intel(R) Arc(TM) B580 Graphics", "NVIDIA GeForce RTX 4060"):
        assert not hardware.is_integrated(name, 4.0), name
    assert not hardware.is_integrated("AMD Radeon(TM) Graphics", 64)  # A large shared memory is worth using.


def test_an_amd_card_is_read_from_linux_without_extra_tools(tmp_path):
    for card, vram in (("card0", 16 * 1024**3), ("card1", 512 * 1024**2)):
        device = tmp_path / card / "device"
        device.mkdir(parents=True)
        (device / "vendor").write_text("0x1002\n", encoding="utf-8")
        (device / "mem_info_vram_total").write_text(f"{vram}\n", encoding="utf-8")
        (device / "product_name").write_text("Radeon RX 7800 XT\n", encoding="utf-8")
    (gpu,) = hardware._detect_linux_amd_gpus(tmp_path)
    assert gpu.vram_total_gib == 16 and gpu.vendor == "amd" and not gpu.bandwidth_estimated


@EVERY_PC
def test_the_dashboard_offers_ready_setups_and_reads_an_advert_on_this_pc(hw):
    status, payload = dispatch("/api/blueprints", {"lang": ["fr"], "total_vram": ["1"]}, hw)
    assert status == 200 and payload["language"] == "fr" and len(payload["blueprints"]) == 3
    for setup in payload["blueprints"]:
        assert setup.get("error") or (setup["commands"] and setup["app_name"] and setup["memory_gib"] > 0)
    status, advert = dispatch("/api/gpu-ad", {"text": ["RTX 3060 12GB used for mining, no invoice"]}, hw)
    assert status == 200 and advert["gpu"] and advert["flags"] and advert["now"]["model"]
    assert dispatch("/api/gpu-ad", {}, hw)[0] == 400
