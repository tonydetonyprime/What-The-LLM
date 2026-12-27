"""Replacing a model by its corrected version (offline: a Hugging Face served from this PC)."""

from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from test_health import SAVED, _cached, _model, _small_files, _write  # noqa: F401  (the fixture)

from local_ai_fit import cli, health

NAME = "m-Q4_K_M.gguf"
OLD, NEW = _model(), _model(pad=4000)


class _Now(threading.Event):
    """No waiting between two tries."""

    def wait(self, timeout: float | None = None) -> bool:
        return self.is_set()


class _Hub(BaseHTTPRequestHandler):
    content: dict[str, bytes] = {}
    ranges: list[str | None] = []
    cut_first = 0  # Bytes sent before the first connection drops
    ignore_range = False

    def log_message(self, *args: Any) -> None:
        pass

    def do_GET(self) -> None:
        data = self.content[self.path.rsplit("/", 1)[-1]]
        asked = self.headers.get("Range")
        self.ranges.append(asked)
        start = int(asked.removeprefix("bytes=").rstrip("-")) if asked and not self.ignore_range else 0
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(len(data) - start))
        self.end_headers()
        body = data[start:]
        if self.cut_first and len(self.ranges) == 1:
            body = body[: self.cut_first]
        self.wfile.write(body)


@pytest.fixture
def hub(monkeypatch) -> Iterator[type[_Hub]]:
    _Hub.content, _Hub.ranges, _Hub.cut_first, _Hub.ignore_range = {NAME: NEW}, [], 0, False
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Hub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(health, "HUB", f"http://127.0.0.1:{server.server_address[1]}")
    monkeypatch.setattr(health, "maker_template", lambda base: "")
    yield _Hub
    server.shutdown()
    server.server_close()


def _publish(monkeypatch, files: dict[str, bytes], **changes: Any) -> None:
    entry = {n: {"bytes": len(d), "sha256": hashlib.sha256(d).hexdigest(), "when": "2026-09-01T00:00:00Z", "title": "Fix template", **changes}
             for n, d in files.items()}
    monkeypatch.setattr(health, "published", lambda repo: {"sha": "rev1", "files": entry, "template": "", "base": ""})


def _in_lmstudio(monkeypatch, tmp_path: Path, files: dict[str, bytes]) -> list[Path]:
    paths = [_write(tmp_path / "lms" / "models" / "org" / "model-GGUF" / name, data) for name, data in files.items()]
    monkeypatch.setattr(health, "_file_paths", lambda home: {str(i): (str(p), f"org/model-GGUF/{p.name}") for i, p in enumerate(paths)})
    return paths


def _the_model() -> health.ModelFile:
    (model,) = health.discover()
    return model


def _left(path: Path) -> list[str]:
    return sorted(p.name for p in path.parent.iterdir())


def test_a_corrected_model_is_replaced_once_verified(tmp_path, monkeypatch, hub) -> None:
    (path,) = _in_lmstudio(monkeypatch, tmp_path, {NAME: OLD})
    _publish(monkeypatch, {NAME: NEW})
    (entry,) = health.check([_the_model()])["models"]
    assert entry["state"] == "update" and entry["update_bytes"] == len(NEW)
    seen: list[tuple[int, int]] = []
    result = health.update(_the_model(), lambda done, total: seen.append((done, total)), _Now())
    assert path.read_bytes() == NEW and _left(path) == [NAME]
    assert result["bytes"] == len(NEW) and seen[-1] == (len(NEW), len(NEW))
    (after,) = health.check([_the_model()])["models"]
    assert after["state"] == "ok" and after["update_bytes"] is None  # Its checksum is known: no deep check needed.


@pytest.mark.parametrize("ignore_range", [False, True])
def test_a_dropped_connection_goes_on(tmp_path, monkeypatch, hub, ignore_range) -> None:
    (path,) = _in_lmstudio(monkeypatch, tmp_path, {NAME: OLD})
    _publish(monkeypatch, {NAME: NEW})
    hub.cut_first, hub.ignore_range = 1000, ignore_range
    seen: list[int] = []
    health.update(_the_model(), lambda done, total: seen.append(done), _Now())
    assert path.read_bytes() == NEW and seen[-1] == len(NEW)
    assert hub.ranges[0] is None and hub.ranges[1] == "bytes=1000-"


def test_the_old_copy_stays_when_anything_goes_wrong(tmp_path, monkeypatch, hub) -> None:
    (path,) = _in_lmstudio(monkeypatch, tmp_path, {NAME: OLD})

    def refused(words: str) -> None:
        with pytest.raises(ValueError, match=words):
            health.update(_the_model(), cancelled=_Now())
        assert path.read_bytes() == OLD and _left(path) == [NAME]

    _publish(monkeypatch, {NAME: NEW})
    hub.content = {NAME: NEW[:-1] + b"x"}
    refused("not the published file")
    hub.content = {NAME: NEW[:-9]}  # Never complete
    refused("connection was lost")
    damaged = b"not a model" * 500
    hub.content = {NAME: damaged}
    _publish(monkeypatch, {NAME: damaged})
    refused("damaged")
    _publish(monkeypatch, {NAME: NEW})
    with monkeypatch.context() as small:
        small.setattr(health, "_SPARE", 1 << 60)
        refused("free on the disk")
    _publish(monkeypatch, {NAME: NEW}, sha256="")
    refused("cannot be updated from here")
    _publish(monkeypatch, {"other.gguf": NEW})
    refused("cannot be updated from here")
    _publish(monkeypatch, {NAME: NEW}, when="2026-01-01T00:00:00Z")  # Saved after it: maybe your own changes.
    refused("cannot be updated from here")


def test_stopping_removes_the_download(tmp_path, monkeypatch, hub) -> None:
    (path,) = _in_lmstudio(monkeypatch, tmp_path, {NAME: OLD})
    _publish(monkeypatch, {NAME: NEW})
    stop = _Now()
    stop.set()
    with pytest.raises(health.Stopped):
        health.update(_the_model(), cancelled=stop)
    assert path.read_bytes() == OLD and _left(path) == [NAME]


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows locks open files")
def test_a_model_in_use_is_refused_before_downloading(tmp_path, monkeypatch, hub) -> None:
    (path,) = _in_lmstudio(monkeypatch, tmp_path, {NAME: OLD})
    _publish(monkeypatch, {NAME: NEW})
    with path.open("rb"), pytest.raises(ValueError, match="is using this model"):
        health.update(_the_model(), cancelled=_Now())
    assert hub.ranges == [] and path.read_bytes() == OLD


def test_a_model_opened_meanwhile_keeps_the_download(tmp_path, monkeypatch, hub) -> None:
    (path,) = _in_lmstudio(monkeypatch, tmp_path, {NAME: OLD})
    _publish(monkeypatch, {NAME: NEW})

    def busy(pairs: Any) -> None:
        raise PermissionError("in use")

    with monkeypatch.context() as held:
        held.setattr(health, "_swap", busy)
        with pytest.raises(ValueError, match="Nothing will be downloaded twice"):
            health.update(_the_model(), cancelled=_Now())
    assert path.read_bytes() == OLD and _left(path) == [NAME, NAME + ".wtl-new"]
    health.update(_the_model(), cancelled=_Now())
    assert len(hub.ranges) == 1 and path.read_bytes() == NEW and _left(path) == [NAME]


def test_parts_change_together_or_not_at_all(tmp_path, monkeypatch, hub) -> None:
    names = [f"big-0000{i}-of-00002.gguf" for i in (1, 2)]
    header = _model(**{"split.count": 2})
    old, new = {names[0]: header, names[1]: b"b" * 900}, {names[0]: header + b"x", names[1]: b"c" * 950}
    paths = _in_lmstudio(monkeypatch, tmp_path, old)
    _publish(monkeypatch, new)
    hub.content = new
    real = health.os.replace

    def second_fails(source: Any, target: Any) -> None:
        if str(source).endswith(names[1] + ".wtl-new"):
            raise OSError("disk trouble")
        real(source, target)

    with monkeypatch.context() as broken:
        broken.setattr(health.os, "replace", second_fails)
        with pytest.raises(OSError, match="disk trouble"):
            health.update(_the_model(), cancelled=_Now())
    assert [p.read_bytes() for p in paths] == list(old.values()) and _left(paths[0]) == names
    health.update(_the_model(), cancelled=_Now())
    assert [p.read_bytes() for p in paths] == list(new.values()) and _left(paths[0]) == names


def test_the_hugging_face_cache_is_left_to_its_own_program(tmp_path, monkeypatch, hub) -> None:
    _cached(tmp_path, OLD)
    _publish(monkeypatch, {NAME: NEW})
    (entry,) = health.check(health.discover())["models"]
    assert entry["state"] == "update" and entry["update_bytes"] is None
    assert "hf download" in entry["findings"][0]["fix"]


def _wait(job: health.HealthJob, *keys: str) -> dict[str, Any]:
    for _ in range(400):
        state = job.status()
        if all((state if key == "check" else state["update"])["state"] != "running" for key in keys):
            return state
        time.sleep(0.02)
    raise AssertionError("still running")


def test_the_dashboard_checks_once_a_day_and_updates(tmp_path, monkeypatch, hub) -> None:
    (path,) = _in_lmstudio(monkeypatch, tmp_path, {NAME: OLD})
    _publish(monkeypatch, {NAME: NEW})
    checks: list[int] = []
    real = health.check
    monkeypatch.setattr(health, "check", lambda *a, **k: checks.append(1) or real(*a, **k))
    first = health.HealthJob()
    first.start(daily=True)
    assert _wait(first, "check")["result"]["counts"]["update"] == 1
    assert "1 of your downloaded models has a newer version" in health.reminder()
    first.start(daily=True)
    again = health.HealthJob()  # The dashboard was restarted.
    again.start(daily=True)
    assert _wait(again, "check")["result"]["counts"]["update"] == 1 and len(checks) == 1

    again.update("C:/somewhere/else.gguf")
    assert "no longer on this PC" in _wait(again, "update")["update"]["error"]
    again.update(str(path))
    assert _wait(again, "update")["update"]["state"] == "done" and path.read_bytes() == NEW
    assert _wait(again, "check")["result"]["counts"] == {"problem": 0, "update": 0, "unknown": 0, "ok": 1}
    assert health.reminder() == "" and len(checks) == 2


def test_the_daily_check_can_be_turned_off(tmp_path, monkeypatch, hub, capsys) -> None:
    for key in ("auto_check_models", "auto_sync_hf"):
        assert cli.main(["config", "set", key, "false"]) == 0
        assert health.HealthJob().start(daily=True)["state"] == "idle"
        assert cli.main(["config", "set", key, "true"]) == 0


def test_update_command(tmp_path, monkeypatch, hub, capsys) -> None:
    (path,) = _in_lmstudio(monkeypatch, tmp_path, {NAME: OLD})
    _publish(monkeypatch, {NAME: NEW})
    assert cli.main(["health"]) == 0
    assert 'wtl health --update "m-Q4_K_M"' in capsys.readouterr().out
    assert cli.main(["health", "--update", "m-q4", "--json"]) == 1  # Nobody to ask: it must be said.
    assert "--yes" in json.loads(capsys.readouterr().out)["error"] and path.read_bytes() == OLD
    assert cli.main(["health", "--update", "nothing", "--yes"]) == 1
    capsys.readouterr()
    assert cli.main(["health", "--update", "m-q4", "--yes", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["bytes"] == len(NEW) and path.read_bytes() == NEW
    capsys.readouterr()
    assert cli.main(["health", "--update", "m-q4", "--yes"]) == 1  # Already the published one.
    assert "no corrected version" in capsys.readouterr().out
    assert SAVED < path.stat().st_mtime
