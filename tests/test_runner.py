"""Starting and stopping local models, without any real engine."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from local_ai_fit import runner as runner_module
from local_ai_fit import web
from local_ai_fit.runner import LocalModel, Runner, cached_gguf_models, lmstudio_models, server_command
from local_ai_fit.wiring import Setting


def _lmstudio_home(tmp_path: Path, gguf: Path) -> Path:
    home = tmp_path / ".lmstudio"
    (home / ".internal").mkdir(parents=True)
    index = {"models": [{"defaultIdentifier": "org/model", "entryPoint": {"absPath": str(gguf)}}, {"defaultIdentifier": "odd"}, "junk"]}
    (home / ".internal" / "model-index-cache.json").write_text(json.dumps(index), encoding="utf-8")
    return home


def test_lmstudio_library_is_read_with_the_file_of_each_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gguf = tmp_path / "model-Q4_K_M.gguf"
    gguf.write_bytes(b"GGUF")
    listing = [
        {"type": "llm", "modelKey": "org/model", "displayName": "Model", "sizeBytes": 2 * 1024**3, "quantization": {"name": "Q4_K_M"}, "trainedForToolUse": True},
        {"type": "llm", "modelKey": "unindexed"},
        {"type": "embedding", "modelKey": "embed"},
    ]
    monkeypatch.setattr(runner_module.subprocess, "run", lambda *a, **k: type("P", (), {"stdout": json.dumps(listing)}))
    models = lmstudio_models("lms", _lmstudio_home(tmp_path, gguf))
    assert [(m.key, m.engines, m.path) for m in models] == [
        ("org/model", ["lmstudio", "llama.cpp"], str(gguf)),
        ("unindexed", ["lmstudio"], None),
    ]
    assert (models[0].size_gib, models[0].quant, models[0].tools) == (2.0, "Q4_K_M", True)
    assert "path" not in models[0].to_dict()  # Folders of this PC are not sent to the page.


def test_cached_files_skip_projectors_extra_shards_and_tiny_files(tmp_path: Path) -> None:
    folder = tmp_path / "models--org--repo" / "snapshots" / "abc"
    folder.mkdir(parents=True)
    for name, size in (("big-Q4_K_M.gguf", 300), ("mmproj-big.gguf", 300), ("vocab.gguf", 1), ("split-Q8_0-00001-of-00002.gguf", 150), ("split-Q8_0-00002-of-00002.gguf", 150)):
        with (folder / name).open("wb") as handle:
            handle.truncate(size * 1024**2)
    models = cached_gguf_models(tmp_path)
    assert sorted((m.name, m.quant) for m in models) == [("big-Q4_K_M", "Q4_K_M"), ("split-Q8_0", "Q8_0")]
    assert all(m.engines == ["llama.cpp"] for m in models)


def test_server_command_takes_the_tuned_settings_and_the_free_port() -> None:
    profile = type("Profile", (), {"settings": [
        Setting("Model", "-m", '"C:\\my models\\a.gguf"', ""),
        Setting("Behavior", "--jinja", "", ""),
        Setting("Memory", "--cache-ram", "8192", "", emit=False),
        Setting("Server", "--port", "8080", ""),
    ]})
    assert server_command("llama-server", profile, 9001) == ["llama-server", "-m", "C:\\my models\\a.gguf", "--jinja", "--port", "9001"]


class _FakeProcess:
    """``lms load``: returns at once with the given exit code."""

    def __init__(self, returncode: int = 0, output: str = "") -> None:
        self.returncode, self.output = returncode, output

    def communicate(self, timeout: float | None = None) -> tuple[str, None]:
        return self.output, None

    def poll(self) -> int:
        return self.returncode

    def terminate(self) -> None:
        pass


def _runner(monkeypatch: pytest.MonkeyPatch, process: _FakeProcess) -> tuple[Runner, list[list[str]]]:
    calls: list[list[str]] = []
    hw = type("HW", (), {"gpus": [], "runtimes": type("R", (), {"llama_server_path": None, "lmstudio_path": "lms"})})
    model = LocalModel("org/model", "Model", 2.0, "Q4_K_M", True, ["lmstudio"])
    monkeypatch.setattr(runner_module, "lmstudio_models", lambda lms: [LocalModel(**{**model.to_dict(), "path": None})])
    monkeypatch.setattr(runner_module, "lmstudio_app", lambda: None)
    monkeypatch.setattr(runner_module.subprocess, "Popen", lambda args, **k: calls.append(args) or process)
    monkeypatch.setattr(runner_module.subprocess, "run", lambda args, **k: calls.append(args))
    return Runner(lambda: hw), calls


def _settled(runner: Runner) -> dict[str, Any]:
    for _ in range(100):
        state = runner.status()
        if state["state"] != "starting":
            return state
        time.sleep(0.02)
    raise AssertionError("still starting")


def test_lmstudio_model_is_loaded_then_unloaded_by_our_own_name(monkeypatch: pytest.MonkeyPatch) -> None:
    runner, calls = _runner(monkeypatch, _FakeProcess())
    runner.start("org/model")
    assert _settled(runner)["state"] == "ready"  # The finished load command is not a crash.
    assert runner.stop()["state"] == "idle"
    assert calls[1][:5] == ["lms", "load", "org/model", "--identifier", "wtl-chat"]
    assert calls[-1] == ["lms", "unload", "wtl-chat"]
    assert not any("--all" in call for call in calls)


def test_a_failed_load_shows_what_lmstudio_said(monkeypatch: pytest.MonkeyPatch) -> None:
    runner, _ = _runner(monkeypatch, _FakeProcess(1, "\x1b[31mNot enough memory\x1b[0m"))
    runner.start("org/model")
    state = _settled(runner)
    assert state["state"] == "failed" and state["message"].endswith("Not enough memory")


def test_only_listed_models_and_supported_engines_can_be_started(monkeypatch: pytest.MonkeyPatch) -> None:
    runner, calls = _runner(monkeypatch, _FakeProcess())
    with pytest.raises(ValueError):
        runner.start("C:/Windows/notepad.exe")
    with pytest.raises(ValueError):
        runner.start("org/model", "llama.cpp")
    assert calls == []


# --------------------------------------------------------------------------- the web endpoints


class _StubRunner:
    def __init__(self) -> None:
        self.started: list[tuple[str, str]] = []

    def status(self) -> dict[str, Any]:
        return {"state": "idle"}

    def start(self, key: str, engine: str, settings: dict[str, Any] | None = None) -> dict[str, Any]:
        self.started.append((key, engine))
        return {"state": "starting"}


@pytest.fixture()
def dashboard(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[str, str, _StubRunner]]:
    monkeypatch.setattr(web, "maybe_auto_sync", lambda *a: None)
    stub = _StubRunner()
    server = web.create_server(port=0, runner=stub)  # type: ignore[arg-type]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    with urllib.request.urlopen(url) as response:
        token = response.read().decode().split('"runToken": "')[1].split('"')[0]
    yield url, token, stub
    server.shutdown()
    server.server_close()


def _post(url: str, headers: dict[str, str]) -> int:
    request = urllib.request.Request(f"{url}/api/run", data=b'{"key": "org/model"}', headers=headers)
    try:
        with urllib.request.urlopen(request) as response:
            return response.status
    except urllib.error.HTTPError as exc:
        return exc.code


def test_only_the_dashboard_page_can_start_a_model(dashboard: tuple[str, str, _StubRunner]) -> None:
    url, token, stub = dashboard
    assert _post(url, {}) == 403  # No token: any website could send this.
    assert _post(url, {"X-WTL-Token": "guess"}) == 403
    assert _post(url, {"X-WTL-Token": token, "Origin": "https://evil.example"}) == 403
    assert _post(url, {"X-WTL-Token": token, "Host": "evil.example"}) == 403  # DNS rebinding.
    assert stub.started == []
    assert _post(url, {"X-WTL-Token": token, "Origin": url}) == 200
    assert stub.started == [("org/model", "auto")]


def test_a_dashboard_open_to_the_network_cannot_start_anything(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(web, "maybe_auto_sync", lambda *a: None)
    server = web.create_server(host="0.0.0.0", port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        with urllib.request.urlopen(url) as response:
            assert '"runToken"' not in response.read().decode()
        assert _post(url, {"X-WTL-Token": ""}) == 403
    finally:
        server.shutdown()
        server.server_close()


def test_the_model_page_lists_every_published_file() -> None:
    from local_ai_fit.service import detect_hardware
    from local_ai_fit.catalog import MODELS
    from local_ai_fit.web_api import dispatch

    hw = detect_hardware()
    model_id = MODELS[0].id  # Built in, so present without any download cache.
    status, data = dispatch("/api/model", {"id": [model_id]}, hw)
    assert status == 200 and data["model"]["hf_gguf_repo"] and data["files"]
    assert dispatch("/api/model", {"id": ["../../etc/passwd"]}, hw)[0] == 400


def test_wtl_run_uses_the_name_lmstudio_gave_the_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from local_ai_fit import launcher

    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"GGUF")
    monkeypatch.setattr(launcher, "lmstudio_models", lambda lms: [LocalModel("org/model", "Model", 1.0, "Q8_0", True, ["lmstudio"], str(gguf))])
    hw = type("HW", (), {"gpus": [], "runtimes": type("R", (), {"llama_server_path": None, "llama_cli_path": None, "ollama_path": None, "lmstudio_path": "lms"})})
    rec = type("Rec", (), {"command": "lms load made-up-name --gpu 1", "notes": []})
    fit = type("Fit", (), {"recommendations": {"lmstudio": rec}, "model": type("M", (), {"local_path": str(gguf), "hf_gguf_repo": None})})
    assert launcher.build_launch_plan(hw, fit).command == "lms load org/model --gpu 1"
