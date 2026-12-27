"""The health check of downloaded models (offline: a fake Hugging Face)."""

from __future__ import annotations

import hashlib
import io
import json
import os
import urllib.error
from pathlib import Path
from typing import Any

import pytest
from test_hub_and_tuning import TEMPLATE, _dense_header, _gguf

from local_ai_fit import cli, health

NO_TOOLS = "{% for m in messages %}{{ m.content }}{% endfor %}"
SAVED = 1_780_000_000  # 2026-05-28, the day the copies were downloaded.


def _model(template: str = TEMPLATE, pad: int = 0, **extra: Any) -> bytes:
    meta = _dense_header(**({"tokenizer.chat_template": template} if template else {}), **extra)
    return _gguf(meta, [("blk.0.ffn.weight", (64, 64))]) + bytes(2048 + pad)


def _write(path: Path, data: bytes, saved: int = SAVED) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    os.utime(path, (saved, saved))
    return path


@pytest.fixture(autouse=True)
def _small_files(monkeypatch, tmp_path):
    monkeypatch.setattr(health, "MIN_BYTES", 0)
    monkeypatch.setattr(health, "lmstudio_home", lambda: tmp_path / "lms")
    monkeypatch.setattr(health, "hf_cache_dir", lambda: tmp_path / "hfcache")
    monkeypatch.setenv("OLLAMA_MODELS", str(tmp_path / "ollama"))


def _repo(tmp_path: Path, data: bytes, when: str = "2026-03-01T00:00:00Z", template: str = TEMPLATE,
          file: str = "m-Q4_K_M.gguf", title: str = "Upload") -> dict[str, Any]:
    return {"files": {file: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "when": when, "title": title}},
            "template": template, "base": "maker/model"}


def _cached(tmp_path: Path, data: bytes, repo: str = "org/model-GGUF", file: str = "m-Q4_K_M.gguf") -> Path:
    return _write(tmp_path / "hfcache" / f"models--{repo.replace('/', '--')}" / "snapshots" / "abc" / file, data)


def _check(monkeypatch, published: dict[str, Any] | None = None, **options: Any) -> dict[str, Any]:
    def fake(repo: str) -> dict[str, Any]:
        if published is None:
            raise urllib.error.URLError("offline")
        return published

    monkeypatch.setattr(health, "published", fake)
    monkeypatch.setattr(health, "maker_template", lambda base: TEMPLATE)
    return health.check(health.discover(), **options)


def _only(result: dict[str, Any]) -> tuple[str, str]:
    (entry,) = result["models"]
    return entry["state"], " ".join(f["what"] for f in entry["findings"])


def test_current_file_is_fine(tmp_path, monkeypatch) -> None:
    data = _model()
    _cached(tmp_path, data)
    state, said = _only(_check(monkeypatch, _repo(tmp_path, data)))
    assert state == "ok" and "Same size" in said
    state, said = _only(_check(monkeypatch, _repo(tmp_path, data), deep=True))
    assert state == "ok" and said == ""


def test_corrected_version_published_later(tmp_path, monkeypatch) -> None:
    _cached(tmp_path, _model())
    newer = _repo(tmp_path, _model(pad=256), when="2026-07-14T10:00:00Z", title="Fix the chat template")
    state, said = _only(_check(monkeypatch, newer))
    assert state == "update" and "Fix the chat template" in said and "2026-07-14" in said


def test_same_size_but_other_content_needs_the_deep_check(tmp_path, monkeypatch) -> None:
    data = _model()
    _cached(tmp_path, data)
    newer = _repo(tmp_path, data[:-1] + b"x", when="2026-07-14T10:00:00Z")
    assert _only(_check(monkeypatch, newer))[0] == "ok"
    assert _only(_check(monkeypatch, newer, deep=True))[0] == "update"


def test_smaller_than_published_and_unchanged_since(tmp_path, monkeypatch) -> None:
    data = _model(pad=512)
    _cached(tmp_path, data[:-100])
    state, said = _only(_check(monkeypatch, _repo(tmp_path, data)))
    assert state == "problem" and "did not finish" in said


def test_renamed_and_changed_after_download(tmp_path, monkeypatch) -> None:
    _cached(tmp_path, _model())
    other = _repo(tmp_path, _model(pad=64), when="2026-07-17T00:00:00Z", file="new/other-Q4.gguf", title="New drafter")
    state, said = _only(_check(monkeypatch, other))
    assert state == "update" and "no longer published under this name" in said and "New drafter" in said


def test_template_that_loses_tool_calls(tmp_path, monkeypatch) -> None:
    data = _model(NO_TOOLS)
    _cached(tmp_path, data)
    state, said = _only(_check(monkeypatch, _repo(tmp_path, data, template=NO_TOOLS), deep=True))
    assert state == "problem" and "Tool calls will not work" in said


def test_offline_checks_the_file_and_says_so(tmp_path, monkeypatch) -> None:
    _cached(tmp_path, _model(""))
    result = _check(monkeypatch, online=False)
    state, said = _only(result)
    assert state == "problem" and "no chat template" in said and "checked offline" in said
    assert result["online"] is False


def test_unreachable_is_unsure_never_fine(tmp_path, monkeypatch) -> None:
    _cached(tmp_path, _model())
    result = _check(monkeypatch)
    state, said = _only(result)
    assert state == "unknown" and "could not be reached" in said and result["online"] is False


def test_cut_damaged_missing_part_and_double(tmp_path, monkeypatch) -> None:
    folder = tmp_path / "hfcache" / "models--org--model-GGUF" / "snapshots" / "abc"
    whole = _model()
    _write(folder / "cut.gguf", whole[: len(whole) - 2048])
    _write(folder / "junk.gguf", b"not a model" * 100)
    _write(folder / "split-00001-of-00002.gguf", _model(**{"split.count": 2}))
    _write(folder / "twice.gguf", _model(pad=8))
    _write(tmp_path / "hfcache" / "models--copy--model-GGUF" / "snapshots" / "abc" / "twice.gguf", _model(pad=8))
    result = _check(monkeypatch, online=False, deep=True)
    said = {e["name"]: " ".join(f["what"] for f in e["findings"]) for e in result["models"]}
    assert "cut short" in said["cut"] and "not a readable" in said["junk"] and "parts are missing" in said["split"]
    assert len(result["duplicates"]) == 1 and len(result["duplicates"][0]) == 2


def test_ollama_library_update(tmp_path, monkeypatch) -> None:
    data = _model()
    digest = hashlib.sha256(data).hexdigest()
    _write(tmp_path / "ollama" / "blobs" / f"sha256-{digest}", data)
    manifest = tmp_path / "ollama" / "manifests" / "registry.ollama.ai" / "library" / "qwen" / "8b"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"layers": [{"mediaType": "application/vnd.ollama.image.model", "digest": f"sha256:{digest}"}]}))
    monkeypatch.setattr(health, "ollama_published", lambda name, tag: [digest])
    assert _only(_check(monkeypatch))[0] == "ok"
    monkeypatch.setattr(health, "ollama_published", lambda name, tag: ["f" * 64])
    (entry,) = _check(monkeypatch)["models"]
    assert entry["state"] == "update" and entry["findings"][0]["fix"] == "Run: ollama pull qwen:8b"


def test_command_json_is_clean(tmp_path, monkeypatch, capsys) -> None:
    _cached(tmp_path, _model())
    assert cli.main(["health", "--offline", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["counts"]["unknown"] == 1
    assert cli.main(["health", "--offline"]) == 0
    assert "Offline" in capsys.readouterr().out


def test_published_reads_the_hub(monkeypatch) -> None:
    info = {"sha": "abc", "gguf": {"chat_template": "T"}, "cardData": {"base_model": ["maker/model"]}}
    tree = [{"type": "file", "path": "a.gguf", "size": 5, "lfs": {"oid": "1" * 64},
             "lastCommit": {"date": "2026-01-02T00:00:00.000Z", "title": "Upload"}},
            {"type": "file", "path": "README.md", "size": 1}]
    monkeypatch.setattr(health, "fetch_json", lambda url, timeout: info)
    monkeypatch.setattr(health, "_fetch_paged", lambda url, timeout: tree)
    found = health.published("org/model-GGUF")
    assert found["base"] == "maker/model" and found["template"] == "T" and list(found["files"]) == ["a.gguf"]
    assert health._published_after(found["files"]["a.gguf"], 0) and not health._published_after(found["files"]["a.gguf"], SAVED)


def test_maker_template_from_tokenizer_config(monkeypatch) -> None:
    class Reply(io.BytesIO):
        def __enter__(self) -> "Reply":
            return self

        def __exit__(self, *_: object) -> None:
            self.close()

    def fake(request, timeout):
        if request.full_url.endswith(".jinja"):
            raise urllib.error.URLError("missing")
        return Reply(json.dumps({"chat_template": [{"name": "tool_use", "template": "{{ tools }}"}]}).encode())

    monkeypatch.setattr("urllib.request.urlopen", fake)
    assert health.maker_template("maker/model") == "{{ tools }}"
