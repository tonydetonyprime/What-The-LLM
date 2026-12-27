"""Processors are advised from documented limits; long runs and memory tiers are summed up."""

from __future__ import annotations

from dataclasses import replace

from test_blueprints import pc

from local_ai_fit import devices, sustain, tiers
from local_ai_fit.agent_check import Server
from local_ai_fit.catalog import get_model


def test_amd_npu_generation_comes_from_the_processor_name():
    assert devices.amd_generation("AMD Ryzen AI 9 HX 370 w/ Radeon 890M") == "xdna2"
    assert devices.amd_generation("AMD Ryzen AI Max+ 395") == "xdna2"
    assert devices.amd_generation("AMD Ryzen 7 8845HS") == "xdna1"
    assert devices.amd_generation("AMD Ryzen 7 5800X") == ""


def test_npu_advice_says_what_not_to_give_it_and_why():
    laptop = replace(pc(6, 32), gpus=[])
    intel = devices.advise(laptop, [{"vendor": "intel", "name": "Intel(R) AI Boost", "driver": "1"}])
    assert intel["tasks"][0]["use"] == "NPU or integrated graphics"
    assert any("1,024" in a["text"] for a in intel["avoid"]) and all(a["source"].startswith("https://") for a in intel["avoid"])
    old = devices.advise(replace(laptop, cpu=replace(laptop.cpu, name="AMD Ryzen 7 7840U")), [{"vendor": "amd", "name": "NPU", "driver": ""}])
    assert "XDNA2" in old["avoid"][0]["text"]
    desktop = devices.advise(pc(12, 32), [])
    assert desktop["avoid"] == [] and desktop["tasks"][0]["use"].startswith("RTX")


def test_a_long_run_shows_what_is_kept_and_when_it_settles(monkeypatch):
    speeds = iter([50.0, 48.0, 44.0, 40.0, 40.0, 40.5, 40.0, 40.0])
    now = [0]

    def measure(server, timeout):
        now[0] += 30
        return next(speeds), None

    monkeypatch.setattr(sustain, "measure_speed", measure)
    monkeypatch.setattr(sustain, "card_state", lambda: None)
    samples = sustain.run(Server("x", "m"), 4, clock=lambda: now[0])
    summary = sustain.summarize(samples)
    assert summary["start_tps"] == 49.0 and summary["end_tps"] == 40.0 and summary["kept"] == 0.82
    assert summary["plateau_after_seconds"] == samples[3]["seconds"]


def test_history_keeps_runs_of_the_same_model(tmp_path, monkeypatch):
    monkeypatch.setattr(sustain, "get_config_dir", lambda: tmp_path)
    assert sustain.record("cold", "m", {"start_tps": 1, "end_tps": 1}) == []
    assert [e["label"] for e in sustain.record("hot", "m", {"start_tps": 1, "end_tps": 1})] == ["cold"]


def test_a_model_too_big_for_the_memory_spills_to_disk():
    big = get_model("qwen3.5-35b-a3b")
    small_pc = tiers.tiers(pc(6, 16), big, quant="Q8_0", context=8192, read_mbs=100)
    large_pc = tiers.tiers(pc(48, 96), big, quant="Q8_0", context=8192)
    assert small_pc["disk_gib"] > 0 and small_pc["load_seconds"] > 0 and small_pc["notes"]
    assert large_pc["disk_gib"] == 0 and large_pc["load_seconds"] is None
