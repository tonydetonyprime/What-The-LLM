"""Trying several models on the same requests (a stub server stands in for the models)."""

from __future__ import annotations

import base64
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from test_calculator import _make_hw

from local_ai_fit import cli, trial
from local_ai_fit.runner import LocalModel

GOOD = {
    "apples": '```json\n{"apples": %(apples)s, "eggs": %(eggs)s, "milk": %(milk)s}\n```',
}


def test_checks_say_what_is_wrong() -> None:
    assert trial.says("red", ("three", "3"))("RED, 3 of them") == ""
    assert trial.says("blue")("red") == 'does not say "blue"'
    assert trial._number(42)("It costs 42.") == "" and trial._number(42)("420") and trial._number(42)("4.42") and trial._number(5)("14:5")
    assert trial._defines("slugify")("```python\ndef slugify(t):\n    return t\n```") == ""
    assert trial._defines("slugify")("def slugify(:") == "the code does not parse"
    assert trial._json_with(name="Maria", amount=5)('Here: {"name": "Maria Lopez", "amount": 5}') == ""
    assert "number" in trial._json_with(amount=5)('{"amount": "5"}') and trial._json_with(a=1)("no") == "did not return JSON"
    assert trial._bullets(3)("- a\n* b\n3. c") == "" and trial._bullets(3)("- a")
    assert trial._at_most(3)("one two three") == "" and trial._at_most(3)("one two three four") and trial._at_most(3)("")


def test_code_of_a_model_is_never_run() -> None:
    check = trial._defines("slugify")
    assert check("import os\nos.abort()\ndef slugify(x): pass") == ""  # Parsed only.


def test_our_examples_are_checkable_in_every_text_task() -> None:
    for task in trial.TASKS.values():
        if task.kind == "media":
            continue
        for lang in trial.LANGUAGES:
            found = trial.examples(task.id, lang, seed=1)
            assert found and all(e.prompt and e.title for e in found), task.id
    arithmetic = trial.examples("reason", seed=3)[0]
    words = arithmetic.prompt.split()
    a, total = int(words[words.index("for") + 1]), int(words[words.index("do") + 1])
    assert arithmetic.check(str(total // 3 * a)) == "" and arithmetic.check(str(total // 3 * a + 1))
    picture = trial.examples("vision")[0].image
    assert base64.b64decode(picture.split(",", 1)[1]).startswith(b"\x89PNG")


def test_own_requests_are_bounded() -> None:
    found = trial.own_examples([{"prompt": " Translate this \nplease", "expect": "bonjour"}, {"prompt": " "}] + [{"prompt": "x"}] * 20)
    assert found[0].title == "Translate this " and found[0].check("Bonjour !") == "" and found[0].check("salut")
    assert len(found) == trial.MAX_EXAMPLES - 1


def _candidate(key: str, gib: float, tps: int | None, name: str = "", fit: str = "hybrid", vision: bool = False) -> dict[str, Any]:
    return {"key": key, "name": name or key, "gib": gib, "tps": tps, "fit": fit, "vision": vision, "repo": None}


def test_default_models_are_the_largest_usable_ones() -> None:
    found = [_candidate("slow", 16, 1), _candidate("small", 3, 30), _candidate("big", 12, 20), _candidate("medium", 8, 5),
             _candidate("huge", 40, 9, fit="too_large"), _candidate("big-twin", 11, 20, name="big twin"),
             _candidate("coder", 5, 12, name="Gemma Coder"), _candidate("eyes", 4, 9, vision=True)]
    assert trial.pick_default(found, "chat") == ["big", "big-twin", "coder"]
    assert trial.pick_default(found, "code")[0] == "coder"
    assert trial.pick_default(found, "vision") == ["eyes"]
    twins = [_candidate("a", 12, 20, name="Qwen3.6 35B A3B"), _candidate("b", 11, 20, name="Qwen3.6 35B Uncensored")]
    assert trial.pick_default(twins, "chat") == ["a"]


class _Models(BaseHTTPRequestHandler):
    """Answers like llama-server; the "good" model returns what the check wants."""

    asked: list[dict[str, Any]] = []

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def do_POST(self) -> None:
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.asked.append(payload)
        good = self.path.startswith("/good/")
        pieces = ["<think>", "hm", "</think>", "y", "es"] if good else ["n", "o"]
        chunks = [{"choices": [{"delta": {"reasoning_content": "let me see"}}]}]
        chunks += [{"choices": [{"delta": {"content": piece}}]} for piece in pieces]
        chunks.append({"choices": [{"delta": {}, "finish_reason": "stop"}], "timings": {"predicted_per_second": 20 if good else 40}})
        raw = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks).encode() + b"data: [DONE]\n\n"
        self.send_response(200)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


class _Runner:
    def __init__(self, base: str, broken: tuple[str, ...] = ()) -> None:
        self.base, self.broken, self.state, self.stops = base, broken, {"state": "idle"}, 0

    def models(self) -> list[LocalModel]:
        return [LocalModel(k, k.title(), 1.0, "Q4", False, ["llama.cpp"]) for k in ("good", "bad", "crash")]

    def start(self, key: str) -> None:
        self.state = ({"state": "failed", "message": "Not enough memory"} if key in self.broken
                      else {"state": "ready", "engine": "llama.cpp", "url": f"{self.base}/{key}"})

    def status(self) -> dict[str, Any]:
        return self.state

    def stop(self) -> None:
        self.stops += 1


@pytest.fixture
def server() -> Iterator[str]:
    _Models.asked = []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Models)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def test_run_asks_every_model_and_ranks_them(server) -> None:
    runner = _Runner(server, broken=("crash",))
    asked = trial.own_examples([{"prompt": "Say yes", "expect": "yes"}, {"prompt": "Anything"}])
    said: list[str] = []
    result = trial.run(runner, "chat", asked, ["good", "bad", "crash", "unknown"], said.append)
    assert [m["key"] for m in result["models"]] == ["good", "bad", "crash"]
    assert result["models"][2]["error"] == "Not enough memory"
    first = result["examples"][0]["answers"]
    assert [(a["model"], a["text"], a["check"]) for a in first] == [("good", "yes", ""), ("bad", "no", 'does not say "yes"')]
    assert "check" not in result["examples"][1]["answers"][0] and runner.stops >= 3 and said[0] == "Model 1 of 3: loading"
    assert first[0]["tps"] == 20 and any(line.endswith("tokens written") for line in said)
    assert _Models.asked[0]["messages"] == [{"role": "user", "content": "Say yes"}]

    board = trial.rank(result, {})
    assert [m["key"] for m in board] == ["good", "bad", "crash"] and (board[0]["passed"], board[0]["checks"]) == (1, 1)
    assert "passed 1 of 1" in trial.verdict(board, 2)
    voted = trial.rank(result, {"0": "bad", "1": "bad"})
    assert voted[0]["key"] == "bad" and "preferred it 2 time(s)" in trial.verdict(voted, 2)


def test_a_slow_or_stopped_answer_is_given_up(server) -> None:
    example = trial.own_examples([{"prompt": "x"}])[0]
    slow = trial.ask(f"{server}/good", "m", example, {}, limit=-1)
    assert slow["text"] == "" and slow["error"].startswith("Too slow")
    stopped = threading.Event()
    stopped.set()
    assert trial.ask(f"{server}/good", "m", example, {}, cancelled=stopped)["error"] == "Stopped."


def test_verdict_says_when_the_winner_is_slow_or_incomplete() -> None:
    board = [{"name": "Big", "answered": 1, "picks": 1, "passed": 1, "checks": 2, "seconds": 237.0},
             {"name": "Small", "answered": 2, "picks": 0, "passed": 2, "checks": 2, "seconds": 4.0}]
    said = trial.verdict(board, 2)
    assert "only 1 of 2" in said and "237 s an answer against 4 s for Small" in said


def test_an_absurd_answer_fails_its_check_without_crashing() -> None:
    assert trial._defines("f")("-" * 100_000 + "1")
    assert trial._json_with(a=1)('{"a":' * 50_000 + "}")


def test_winner_is_kept_per_kind_of_work(server) -> None:
    result = trial.run(_Runner(server), "code", trial.own_examples([{"prompt": "x"}]), ["good", "bad"])
    trial.remember(result, trial.rank(result, {"0": "good"}))
    trial.remember(result, trial.rank(result, {"0": "bad"}))
    (kept,) = trial.history()
    assert kept["winner"] == "Bad" and kept["task"] == "code" and "prompt" not in json.dumps(kept)


def test_job_reports_the_result_and_takes_votes(server) -> None:
    job = trial.TrialJob(_Runner(server))
    with pytest.raises(ValueError):
        job.vote({})
    job.start("chat", trial.own_examples([{"prompt": "x"}]), ["good", "bad"])
    for _ in range(200):
        if job.status()["state"] != "running":
            break
        threading.Event().wait(0.02)
    assert job.status()["state"] == "done"
    assert job.vote({"0": "bad"})["board"][0]["key"] == "bad"


def test_closing_the_dashboard_ends_a_test_under_way() -> None:
    class _Loading(_Runner):  # Never ready until it is stopped, like a large model on a slow disk.
        def start(self, key: str) -> None:
            self.state = {"state": "starting"}

        def stop(self) -> None:
            super().stop()
            self.state = {"state": "idle"}

    runner = _Loading("http://127.0.0.1:1")
    job = trial.TrialJob(runner)
    job.close()
    assert runner.stops == 0  # Nothing was started: nothing to stop.
    job.start("chat", trial.own_examples([{"prompt": "x"}]), ["good", "bad"])
    job.close(timeout=10)
    assert not job.running and runner.stops >= 1


def test_nothing_to_try_is_an_error() -> None:
    runner = _Runner("http://127.0.0.1:1")
    with pytest.raises(ValueError):
        trial.run(runner, "chat", [], ["good"])
    with pytest.raises(ValueError):
        trial.run(runner, "chat", trial.own_examples([{"prompt": "x"}]), ["nope"])


def test_media_and_suggestions_fit_this_pc() -> None:
    hw = _make_hw()
    images = trial.media_models(hw, "images")
    assert images and all(m["fit"] != "too_large" for m in images)
    assert all("Whisper" in m["name"] for m in trial.media_models(hw, "transcribe"))
    ideas = trial.suggestions(hw, "code", [])
    assert ideas and all(i["repo"] and i["gib"] > 0 and i["why"] for i in ideas)
    assert ideas[0]["name"] not in [i["name"] for i in trial.suggestions(hw, "code", [ideas[0]["name"]])]


def test_an_older_release_of_an_owned_model_is_not_suggested() -> None:
    mine = ["unsloth/Qwen3.6-35B-A3B-GGUF", "gemma-3-12b-it"]
    assert trial._owned("Qwen3.5 35B-A3B (MoE)", mine) and trial._owned("Gemma 3 12B", mine)
    assert not trial._owned("Gemma 4 12B", mine) and not trial._owned("Qwen3.5 9B", mine)
    assert not trial._owned("Qwen2.5-Coder 3B Instruct", ["Qwen3.5 3B"])


def test_command_without_a_work_lists_them(capsys) -> None:
    assert cli.main(["best", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert {"code", "translate", "images"} <= {t["id"] for t in listed["tasks"]} and listed["history"] == []
    assert cli.main(["best", "nothing"]) != 0


def test_command_for_images_lists_models(monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "_resolve_hw", lambda args: _make_hw())
    assert cli.main(["best", "images", "--json"]) == 0
    found = json.loads(capsys.readouterr().out)
    assert found["tried"] is False and found["models"]
