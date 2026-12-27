"""Several models on one PC, and the power they draw."""

from __future__ import annotations

from test_blueprints import pc

from local_ai_fit import planner, power
from local_ai_fit.setups import clean_setup


def test_a_small_card_takes_turns_and_a_large_one_keeps_them_loaded():
    small = planner.plan(pc(6, 16), ["chat", "code", "search"])
    large = planner.plan(pc(48, 96), ["chat", "code", "search"])
    assert large["recommended"] == "together"
    assert sum(p.gpu_gib for p in large["together"]) <= large["budget_gib"]
    assert [p.role for p in small["swap"]] == ["chat", "code", "search"]
    if small["together"]:
        assert sum(p.gpu_gib for p in small["together"]) <= small["budget_gib"]


def test_commands_give_each_model_its_own_port_and_the_embedder_its_flag():
    hw = pc(48, 96)
    picks = planner.plan(hw, ["chat", "code", "search"], language="fr")["swap"]
    lines, _ = planner.commands(hw, picks, "llama.cpp")
    text = "\n".join(lines)
    assert "--port 8080" in text and "--port 8081" in text
    assert "bge-m3-Q8_0-GGUF:Q8_0 --embeddings" in text and "--port 8082" in text
    ollama = "\n".join(planner.commands(hw, picks, "ollama")[0])
    assert "OLLAMA_MAX_LOADED_MODELS = '3'" in ollama and "ollama pull bge-m3" in ollama


def test_search_alone_and_what_it_takes_before_a_model_runs():
    result = planner.plan(pc(6, 16), ["search"])
    (pick,) = result["swap"]
    assert pick.role == "search" and pick.on_card and pick.steps()[0] == "download 0.1 GiB"
    assert any("apache-2.0" in step for step in pick.steps())


def test_power_is_the_average_of_what_was_sampled(monkeypatch):
    values = iter([100.0, 120.0])
    monkeypatch.setattr(power, "card_watts", lambda: next(values, None))
    with power.PowerSampler(interval=0.001) as sampler:
        while len(sampler.samples) < 2:
            pass
    assert sampler.watts == 110.0
    assert power.PowerSampler().watts is None


def test_shared_setups_keep_a_plausible_power_reading():
    setup = {"schema": 1, "gpu": "RTX 3060", "vram_gib": 12, "repo": "a/b", "file": "m.gguf", "engine": "llama.cpp", "settings": {"context": 4096},
             "total": 4, "passed": 4, "ram_gib": 32, "gpus": 1,
             "gpu_watts": 120.5}
    assert clean_setup(setup)["gpu_watts"] == 120.5
    assert clean_setup({**setup, "gpu_watts": 9999999})["gpu_watts"] is None
