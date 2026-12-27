"""The agent check, against a scripted OpenAI-compatible server."""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from local_ai_fit.agent_check import Server, ServerError, find_server, measure_speed, run_checks
from local_ai_fit.cli import main


def _call(name: str, **args: str) -> dict[str, Any]:
    return {"content": "", "tool_calls": [{"id": "1", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


def _good_model(messages: list[dict[str, Any]]) -> dict[str, Any]:
    """A model that does every task properly."""
    prompt = messages[1]["content"]
    results = [m["content"] for m in messages if m["role"] == "tool"]
    if "port" in prompt:
        if not results:
            return _call("read_file", path="./config.json")
        return {"content": "The port is " + re.search(r'"port": (\d+)', results[-1]).group(1)}
    if "Bonjour" in prompt:
        return _call("replace_in_file", path="app.py", old='"Hello, "', new='"Bonjour, "') if not results else {"content": "Done."}
    if "area" in prompt:
        steps = [
            _call("list_files"),
            _call("read_file", path="shapes.py"),
            _call("write_file", path="shapes.py", content="def area(width, height):\n    return width * height\n"),
        ]
        return steps[len(results)] if len(results) < len(steps) else {"content": "Fixed."}
    a, b = map(int, re.findall(r"\d+", prompt))
    return {"content": f"<think>adding</think>{a + b}"}


def _text_only_model(messages: list[dict[str, Any]]) -> dict[str, Any]:
    """A server that leaves tool calls in the text."""
    return {"content": '<tool_call>{"name": "read_file", "arguments": {"path": "config.json"}}</tool_call>'}


class _Handler(BaseHTTPRequestHandler):
    behaviour = staticmethod(_good_model)
    models = ["fake-7b", "nomic-embed-text"]

    def _send(self, status: int, body: Any) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path == "/v1/models":
            self._send(200, {"data": [{"id": m} for m in self.models]})
        elif self.path == "/props":
            self._send(200, {"default_generation_settings": {"n_ctx": 32768}})
        else:
            self._send(404, {})

    def do_POST(self) -> None:
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path != "/v1/chat/completions":
            return self._send(404, {})
        message = self.behaviour(request["messages"])
        self._send(200, {"choices": [{"message": message}], "timings": {"predicted_n": 20, "predicted_ms": 1000}})

    def log_message(self, *args: Any) -> None:
        pass


@pytest.fixture()
def server() -> Iterator[str]:
    _Handler.behaviour, _Handler.models = staticmethod(_good_model), ["fake-7b", "nomic-embed-text"]
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def test_a_capable_model_passes_every_check(server: str) -> None:
    found = find_server(server + "/v1")
    assert (found.model, found.context) == ("fake-7b", 32768)  # The embedding model is not a candidate.
    report = run_checks(found, seed=1)
    assert [c.passed for c in report.checks] == [True] * 4, [c.detail for c in report.checks]
    assert report.verdict == "passed" and report.tokens_per_second == 20.0


def test_speed_is_the_one_the_server_timed(monkeypatch: pytest.MonkeyPatch) -> None:
    replies = {
        "/api/v0/chat/completions": {"stats": {"tokens_per_second": 25.0, "time_to_first_token": 2.0},
                                     "usage": {"completion_tokens": 100, "prompt_tokens": 900}},
        "/v1/chat/completions": {"timings": {"predicted_n": 200, "predicted_ms": 4000, "prompt_n": 800, "prompt_ms": 1000}},
        "/api/generate": {"eval_count": 120, "eval_duration": 2_000_000_000, "prompt_eval_count": 20, "prompt_eval_duration": 10},
    }
    for path, speed in zip(replies, ((25.0, 450.0), (50.0, 800.0), (60.0, None))):

        def answer(url: str, payload: Any = None, timeout: float = 0, only: str = path) -> Any:
            if not url.endswith(only):
                raise OSError("no such route")
            return replies[only]

        monkeypatch.setattr("local_ai_fit.agent_check._request", answer)
        assert measure_speed(Server("http://127.0.0.1:1", "m")) == speed
    # A handful of tokens is not a measurement.
    monkeypatch.setattr("local_ai_fit.agent_check._request", lambda *a, **k: {"timings": {"predicted_n": 3, "predicted_ms": 10}})
    assert measure_speed(Server("http://127.0.0.1:1", "m")) == (None, None)


def test_tool_calls_left_in_the_text_are_explained(server: str) -> None:
    _Handler.behaviour = staticmethod(_text_only_model)
    report = run_checks(find_server(server), seed=1)
    assert report.verdict == "no_tools"
    assert "--jinja" in report.checks[0].detail


def test_several_models_need_a_choice(server: str) -> None:
    _Handler.models = ["one", "two"]
    with pytest.raises(ServerError, match="--model: one, two"):
        find_server(server)
    assert find_server(server, "two").model == "two"


def test_command_reports_in_json_and_flags_a_small_context(server: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["test", "--url", server, "--agent", "opencode", "--json"]) == 1  # 32k is too little for opencode.
    data = json.loads(capsys.readouterr().out)
    assert (data["verdict"], data["passed"], data["total"]) == ("passed", 4, 4)
    assert data["agent"]["context_ok"] is False
    assert main(["test", "--url", server, "--agent", "cline", "--json"]) == 0
