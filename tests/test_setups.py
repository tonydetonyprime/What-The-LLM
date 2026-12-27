"""Tested setups: the safe format, the shared list and applying one."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest

from local_ai_fit.setups import apply_to_command, clean_settings, clean_setup, model_source, settings_from_command, share_url

_spec = importlib.util.spec_from_file_location("update_community", Path(__file__).resolve().parents[1] / "scripts" / "update_community.py")
update_community = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(update_community)


def _setup(**changes: Any) -> dict[str, Any]:
    return {
        "schema": 1, "gpu": "NVIDIA GeForce GTX 1660", "gpus": 1, "vram_gib": 6, "ram_gib": 32, "os": "Windows",
        "engine": "llama.cpp", "uses_gpu": True, "repo": "org/model-GGUF", "file": "model-Q4_K_M.gguf",
        "settings": {"context": 16384, "gpu_layers": 33}, "passed": 4, "total": 4, "tps": 9.5, "wtl": "2.0",
        **changes,
    }


@pytest.mark.parametrize("path, expected", [
    ("org/repo/m-Q4.gguf", ("org/repo", "m-Q4.gguf")),
    ("org\\repo\\Q8\\m-00001-of-00002.gguf", ("org/repo", "Q8/m-00001-of-00002.gguf")),
    ("hub/models--unsloth--Qwen-GGUF/snapshots/abc/m.gguf", ("unsloth/Qwen-GGUF", "m.gguf")),
    ("C:/Users/someone/m.gguf", None),
    ("m.gguf", None),
])
def test_model_source(path: str, expected: tuple[str, str] | None) -> None:
    assert model_source(path) == expected


def test_nothing_but_known_bounded_values_survives() -> None:
    hostile = {
        "context": 4096, "gpu_layers": "99; calc", "temperature": 9, "kv": "f64", "top_k": True,
        "--log-file": "C:/x", "host": "0.0.0.0", "args": ["--path", "/"],
    }
    assert clean_settings(hostile) == {"context": 4096}
    clean = clean_setup(_setup(extra="x", gpu="A\ncard\x1b[31m", settings=hostile))
    assert "extra" not in clean and clean["gpu"] == "A card [31m" and clean["settings"] == {"context": 4096}


@pytest.mark.parametrize("changes", [
    {"schema": 2}, {"repo": "https://evil.example/x"}, {"file": "../../secret.gguf"}, {"file": "model.exe"},
    {"engine": "shell"}, {"settings": {}}, {"passed": 9}, {"ram_gib": None},
])
def test_unusable_setups_are_refused(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        clean_setup(_setup(**changes))


def test_a_shared_setup_changes_only_its_own_values() -> None:
    mine = ["llama-server", "-m", "my.gguf", "-c", "8192", "-ngl", "20", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
            "--temp", "0.6", "--reasoning", "off", "--host", "127.0.0.1", "--port", "8080"]
    out = apply_to_command(mine, {"context": 16384, "gpu_layers": 33, "kv": "f16", "reasoning_off": False, "--host": "0.0.0.0"})
    assert out == ["llama-server", "-m", "my.gguf", "-c", "16384", "-ngl", "33", "-fa", "on", "--temp", "0.6", "--host", "127.0.0.1", "--port", "8080"]
    shared = settings_from_command(mine)
    assert shared["context"] == 8192 and shared["kv"] == "q8_0" and shared["reasoning_off"] is True
    assert settings_from_command(apply_to_command(["llama-server"], shared)) == shared  # Round trip.


def test_the_share_link_carries_exactly_the_setup() -> None:
    setup = clean_setup(_setup())
    query = parse_qs(urlparse(share_url(setup, "Model")).query)
    assert query["template"] == ["share-setup.yml"]
    assert json.loads(query["setup"][0]) == setup


def _issue(number: int, setup: Any, author: str = "ana", up: int = 0) -> dict[str, Any]:
    text = setup if isinstance(setup, str) else json.dumps(setup)
    return {"number": number, "body": f"### Setup\r\n\r\n```json\r\n{text}\r\n```", "user": {"login": author}, "reactions": {"+1": up}}


def test_the_list_is_built_from_checked_issues() -> None:
    issues = [
        _issue(1, _setup(tps=5)),
        _issue(2, _setup(tps=9), up=3),  # The same person and file: replaces the first.
        _issue(3, _setup(file="missing.gguf"), author="bo"),
        _issue(4, "{not json", author="cy"),
        {"number": 5, "body": "### Hugging Face repository\n\norg/model"},  # A model, not a setup.
    ]
    setups, rejected = update_community.build_setups(issues, [], lambda repo: {"model-Q4_K_M.gguf"})
    assert [(s["issue"], s["author"], s["tps"], s["up"]) for s in setups] == [(2, "ana", 9.0, 3)]
    assert [issue["number"] for issue, _ in rejected] == [3, 4]
