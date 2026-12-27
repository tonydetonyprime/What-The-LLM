"""Shared reports: tiers, weighting by age and program version, and what they change."""

from __future__ import annotations

import json
import urllib.parse
from datetime import date
from typing import Any

import pytest

from local_ai_fit import hf_hub
from local_ai_fit.community_data import load_reports
from local_ai_fit.reports import advice, agent_matrix, hardware_class, model_key, news, regressions, summarize, tier
from local_ai_fit.setups import clean_setup

TODAY = date(2026, 12, 27)


def _report(**changes: Any) -> dict[str, Any]:
    return {
        "schema": 1, "gpu": "NVIDIA GeForce GTX 1660", "gpus": 1, "vram_gib": 6, "ram_gib": 32, "os": "Windows",
        "engine": "llama.cpp", "uses_gpu": True, "repo": "org/Model-4B-GGUF", "file": "Model-4B-Q4_K_M.gguf",
        "settings": {"context": 16384, "gpu_layers": 33}, "passed": 4, "total": 4, "tps": 10.0, "date": "2026-12-20",
        **changes,
    }


@pytest.mark.parametrize("changes, expected", [
    ({"tps": 30.0}, "platinum"),
    ({"tps": 30.0, "uses_gpu": False}, "gold"),
    ({}, "gold"),
    ({"tps": 5.0}, "silver"),
    ({"passed": 3, "tps": 30.0}, "silver"),
    ({"tps": None}, "silver"),
    ({"tps": 2.0}, "bronze"),
    ({"passed": 1}, "bronze"),
    ({"passed": 0}, "borked"),
    ({"passed": 2, "tool_mode": "broken"}, "borked"),
])
def test_tiers(changes: dict[str, Any], expected: str) -> None:
    assert tier(_report(**changes)) == expected


def test_new_fields_are_bounded_and_optional() -> None:
    old = clean_setup(_report(date=None))
    assert (old["runtime"], old["tool_mode"], old["harness"], old["date"], old["prefill_tps"]) == ("", "", "", "", None)
    clean = clean_setup(_report(
        runtime="llama.cpp b6000", tool_mode="native", harness="opencode", prefill_tps=250.5, vram_used_gib=4.2,
        speculative=True, settings={"context": 4096, "cpu_moe": 12},
    ))
    assert clean["harness"] == "opencode" and clean["settings"]["cpu_moe"] == 12 and clean["speculative"] is True
    hostile = clean_setup(_report(tool_mode="rm -rf", harness="calc.exe", date="yesterday", prefill_tps="fast", speculative="yes"))
    assert (hostile["tool_mode"], hostile["harness"], hostile["date"], hostile["prefill_tps"], hostile["speculative"]) == ("", "", "", None, None)


def test_recent_reports_and_current_programs_weigh_more() -> None:
    old = [_report(tps=30.0, date="2025-12-27", runtime="llama.cpp b5000") for _ in range(3)]
    new = [_report(tps=10.0, date="2026-12-26", runtime="llama.cpp b6000")]
    (line,) = summarize(old + new, today=TODAY)
    # Three year-old reports count for less than one of yesterday.
    assert line["n"] == 4 and line["tps"] == 10.0 and line["tier"] == "gold"
    assert (line["tps_min"], line["tps_max"]) == (10.0, 30.0)


def test_a_date_typed_in_the_future_does_not_beat_the_one_github_gave() -> None:
    (line,) = summarize([_report(date="2029-01-01", created_at="2026-10-02T08:00:00Z")], today=TODAY)
    assert line["latest"] == "2026-10-02"


def test_computers_are_grouped_by_what_matters() -> None:
    assert hardware_class(_report()) == "6 GB graphics card"
    assert hardware_class(_report(uses_gpu=False)) == "processor only"
    assert hardware_class(_report(gpu="Apple M4 Pro", vram_gib=18, ram_gib=24)) == "Apple, 24 GB"
    assert len(summarize([_report(), _report(vram_gib=24, gpu="NVIDIA GeForce RTX 4090")], today=TODAY)) == 2


def test_one_model_keeps_its_name_across_converters() -> None:
    names = ("lmstudio-community/NVIDIA-Nemotron-3-Nano-4B-GGUF", "unsloth/Nemotron-3-Nano-4B-GGUF",
             "NVIDIA-Nemotron-3-Nano-4B-Q8_0.gguf")
    assert len({model_key(n) for n in names}) == 1


def test_advice_follows_what_was_reported() -> None:
    matrix = agent_matrix([
        _report(tool_mode="native", harness="opencode"),
        _report(tool_mode="native", file="Model-4B-Q8_0.gguf", settings={"context": 32768}),
        _report(engine="lmstudio", passed=0),
    ])
    llama = next(r for r in matrix if r["engine"] == "llama.cpp")
    assert (llama["verdict"], llama["min_context"], llama["min_quant"]) == ("native", 16384, "Q4_K_M")
    assert llama["harnesses"] == {"opencode": "native"}
    warnings, notes = advice(matrix, "someone/Model-4B-GGUF", "llama.cpp", 8192)
    assert "smaller than any that was shown to work" in warnings[0] and "16,384" in notes[0]
    warnings, _ = advice(matrix, "org/Model-4B-GGUF", "lmstudio", 32768)
    assert "tool calling is broken" in warnings[0]
    assert advice(matrix, "org/Another-GGUF", "llama.cpp", 8192) == ([], [])


def test_a_newer_program_that_does_worse_is_pointed_out() -> None:
    old = _report(tps=20.0, runtime="LM Studio llama.cpp 2.90.0")
    new = _report(tps=11.0, runtime="LM Studio llama.cpp 2.91.0")
    (found,) = regressions([old, new])
    assert (found["what"], found["before"], found["after"], found["version"]) == ("speed", 20.0, 11.0, "LM Studio llama.cpp 2.91.0")
    assert regressions([old, _report(tps=19.0, runtime="LM Studio llama.cpp 2.91.0")]) == []
    (broke,) = regressions([old, _report(passed=0, runtime="LM Studio llama.cpp 2.91.0")])
    assert broke["what"] == "tools"


def test_news_only_says_what_reports_show() -> None:
    mine = _report(repo="org/Old-GGUF", file="Old-Q4_K_M.gguf", tps=9.0, date="2026-11-01")
    better = _report(repo="org/New-GGUF", file="New-Q4_K_M.gguf", tps=25.0, date="2026-12-20")
    elsewhere = _report(repo="org/Big-GGUF", file="Big-Q4_K_M.gguf", tps=99.0, gpu="NVIDIA GeForce RTX 4090", vram_gib=24)
    summaries = summarize([mine, better, elsewhere], today=TODAY)
    found = news(summaries, [], "NVIDIA GeForce GTX 1660", "6 GB graphics card", followed=["org/Old-GGUF"], since="2026-12-01")
    assert [(n["kind"], n["repo"]) for n in found] == [("better", "org/New-GGUF"), ("tuning", "org/Old-GGUF")]
    # Following nothing: only what is new since the last visit.
    found = news(summaries, [], "NVIDIA GeForce GTX 1660", "6 GB graphics card", since="2026-12-01")
    assert [(n["kind"], n["repo"]) for n in found] == [("report", "org/New-GGUF")]


def test_reports_work_offline_from_the_last_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    assert load_reports() == []  # No network in tests, and no copy yet.
    from local_ai_fit.config import get_config_dir

    get_config_dir().mkdir(parents=True, exist_ok=True)
    (get_config_dir() / "reports.json").write_text(json.dumps({"setups": [_report(), {"repo": "nonsense"}]}), encoding="utf-8")
    assert [r["repo"] for r in load_reports(offline=True)] == ["org/Model-4B-GGUF"]


def test_the_weekly_page_only_shows_the_week_and_escapes_what_people_typed(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("build_digest", Path(__file__).parents[1] / "scripts" / "build_digest.py")
    digest = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(digest)
    lists = {
        "setups.json": [_report(date="2026-12-26"), _report(file="Old-Q4_K_M.gguf", date="2026-10-01")],
        "community.json": [{"repo": "org/Shared-GGUF", "name": "<script>", "why": "<img src=x>", "created_at": "2026-12-25T00:00:00Z"}],
        "models.json": [],
    }
    monkeypatch.setattr(digest, "_load", lambda name, key: lists.get(name, []))
    page = digest.render(today=TODAY)
    assert "Model-4B-Q4_K_M.gguf" in page and "Old-Q4_K_M.gguf" not in page
    assert "&lt;script&gt;" in page and "<script>" not in page and "<img" not in page


def test_browsing_hugging_face_keeps_its_order_and_says_whose_each_model_is(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[str] = []

    def fake(url: str, timeout: float = 10.0) -> Any:
        asked.append(url)
        return [
            {"id": "bartowski/Some-GGUF", "cardData": {"license": "other", "license_name": "OpenMDW-1.1"}, "downloads": 5,
             "createdAt": "2026-12-22T16:14:25.000Z"},
            {"id": "not a repository"},
            {"id": "someone/Other-GGUF", "gated": "auto", "cardData": {"license": ["mit"]}},
        ]

    monkeypatch.setattr(hf_hub, "fetch_json", fake)
    first, second = hf_hub.explore("text", "new", "gemma", limit=500)
    assert "filter=gguf" in asked[0] and "sort=createdAt" in asked[0] and "search=gemma" in asked[0] and "limit=100" in asked[0]
    assert (first["repo"], first["created"], first["provenance"]["publisher"]) == ("bartowski/Some-GGUF", "2026-12-22", "converter")
    assert first["provenance"]["license"] == "openmdw-1.1" and first["provenance"]["commercial"] == "conditions"
    assert second["provenance"]["gated"] is True and second["provenance"]["publisher"] == "unknown"
    hf_hub.explore("video")
    assert "filter=gguf" not in asked[1] and "pipeline_tag=text-to-video" in asked[1]
    with pytest.raises(ValueError):
        hf_hub.explore("everything")


def test_explore_narrows_the_kinds_hugging_face_has_no_task_for(monkeypatch) -> None:
    asked: list[list[tuple[str, str]]] = []

    def fake(url: str, timeout: float = 0) -> list[dict]:
        asked.append(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))
        return []

    monkeypatch.setattr(hf_hub, "fetch_json", fake)
    hf_hub.explore("code", "likes")
    hf_hub.explore("code", "likes", "qwen")
    hf_hub.explore("reasoning")
    hf_hub.explore("music")
    assert ("sort", "likes") in asked[0] and ("search", "coder") in asked[0]
    assert ("search", "qwen") in asked[1] and ("filter", "code") in asked[1] and ("search", "coder") not in asked[1]
    assert ("filter", "reasoning") in asked[2] and ("filter", "gguf") in asked[2]
    assert ("pipeline_tag", "text-to-audio") in asked[3] and ("filter", "gguf") not in asked[3]
