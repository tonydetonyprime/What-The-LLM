"""Check that a running local model can really work as a coding agent.

Talks to an OpenAI-compatible server (llama.cpp, LM Studio, Ollama) and gives the
model a few small tasks that need tools. The tools only touch files held in memory:
nothing on disk is read or written, and nothing the model produces is executed.
"""

from __future__ import annotations

import json
import random
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from typing import Any

from .power import PowerSampler

DEFAULT_SERVERS = ("http://127.0.0.1:8080", "http://127.0.0.1:1234", "http://127.0.0.1:11434")
_MAX_STEPS = 6
_SPEED_PROMPT = "Count from 1 to 300 in digits, separated by spaces. Write nothing else."
_FILLER = "The warehouse keeps a list of parts, each with a number, a shelf and a count. "
_PREFILL_MIN_TOKENS = 200  # A shorter prompt, or a mostly cached one, says nothing about reading speed.
_SPEED_TOKENS = 200
_SPEED_MIN_TOKENS = 32  # Fewer than this says nothing about speed.
_MAX_TOKENS = 2048
_SYSTEM = "You are a coding agent. Use the tools to inspect and change files. Be brief."
# A tool call that ended up in the text: the server did not turn it into a real call.
_WRITTEN_CALL = re.compile(r"<tool_call>|<function=|\[TOOL_CALLS\]|\"name\"\s*:\s*\"(?:list_files|read_file|write_file|replace_in_file)\"")

VERDICTS = {
    "passed": "Passed every check",
    "partial": "Uses tools, but failed some checks",
    "no_tools": "Did not use tools correctly",
}


class ServerError(RuntimeError):
    """The model server could not be reached or refused the request."""


@dataclass(slots=True)
class Server:
    url: str
    model: str
    context: int | None = None  # Tokens the loaded model accepts, when the server says


@dataclass(slots=True)
class Check:
    id: str
    title: str
    passed: bool
    detail: str
    tool_calls: int
    seconds: float


@dataclass(slots=True)
class Report:
    server: str
    model: str
    context: int | None
    checks: list[Check] = field(default_factory=list)
    tokens_per_second: float | None = None
    speed_includes_prompt: bool = False
    prompt_tokens_per_second: float | None = None
    watts: float | None = None  # Average draw of the graphics card while the speed was timed.

    @property
    def passed(self) -> int:
        return sum(c.passed for c in self.checks)

    @property
    def verdict(self) -> str:
        if self.checks and self.passed == len(self.checks):
            return "passed"
        return "partial" if any(c.passed and c.tool_calls for c in self.checks) else "no_tools"

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "passed": self.passed, "total": len(self.checks), "verdict": self.verdict}


# --------------------------------------------------------------------------- HTTP


def _request(url: str, payload: dict[str, Any] | None = None, timeout: float = 3.0) -> Any:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def _optional(url: str) -> Any:
    try:
        return _request(url)
    except (OSError, ValueError):
        return None


def _loaded_context(base: str, model: str) -> tuple[str | None, int | None]:
    """What the server says is loaded: (model, context). Either can be unknown."""
    props = _optional(f"{base}/props")  # llama.cpp
    if isinstance(props, dict):
        context = (props.get("default_generation_settings") or {}).get("n_ctx")
        return None, int(context) if context else None
    listing = _optional(f"{base}/api/v0/models")  # LM Studio
    loaded = [m for m in (listing or {}).get("data", []) if m.get("state") == "loaded" and m.get("type") != "embeddings"]
    for item in loaded:
        if item.get("id") == model or (not model and len(loaded) == 1):
            context = item.get("loaded_context_length")
            return str(item["id"]), int(context) if context else None
    return None, None


def find_server(url: str | None = None, model: str | None = None) -> Server:
    """The first server that answers, and the model to test on it."""
    bases = [url.rstrip("/").removesuffix("/v1")] if url else list(DEFAULT_SERVERS)
    for base in bases:
        try:
            listing = _request(f"{base}/v1/models")
        except urllib.error.HTTPError as exc:
            if exc.code == 503:  # llama.cpp answers this while the model loads.
                raise ServerError(f"The server at {base} is still loading its model. Try again in a moment.") from exc
            continue
        except (OSError, ValueError):
            continue
        names = [str(m.get("id")) for m in listing.get("data") or [] if "embed" not in str(m.get("id")).lower()]
        loaded, context = _loaded_context(base, model or "")
        name = model or loaded or (names[0] if len(names) == 1 else "")
        if not name:
            if not names:
                raise ServerError(f"The server at {base} has no model. Load one, then run the test again.")
            raise ServerError(f"The server at {base} offers several models. Pick one with --model: {', '.join(names[:12])}")
        return Server(url=base, model=name, context=context)
    where = url or "ports 8080 (llama.cpp), 1234 (LM Studio) and 11434 (Ollama)"
    raise ServerError(f"No model server answered on {where}. Start one (for example with `wtl run <model>`) or pass --url.")


# --------------------------------------------------------------------------- tools


def _tool(name: str, description: str, *params: str) -> dict[str, Any]:
    return {"type": "function", "function": {
        "name": name,
        "description": description,
        "parameters": {"type": "object", "properties": {p: {"type": "string"} for p in params}, "required": list(params)},
    }}


TOOLS = [
    _tool("list_files", "List the files of the project."),
    _tool("read_file", "Return the content of a file.", "path"),
    _tool("write_file", "Replace the whole content of a file.", "path", "content"),
    _tool("replace_in_file", "Replace one exact piece of text in a file.", "path", "old", "new"),
]


def _run_tool(name: str, args: dict[str, Any], files: dict[str, str]) -> str:
    if name == "list_files":
        return "\n".join(sorted(files))
    path = str(args.get("path", "")).replace("\\", "/").removeprefix("./").lstrip("/")
    if name == "write_file" and path:
        files[path] = str(args.get("content", ""))
        return "Written."
    if path not in files:
        return f"Error: there is no file named {path!r}."
    if name == "read_file":
        return files[path]
    if name == "replace_in_file":
        old = str(args.get("old", ""))
        if not old or old not in files[path]:
            return "Error: the text to replace was not found."
        files[path] = files[path].replace(old, str(args.get("new", "")), 1)
        return "Replaced."
    return f"Error: there is no tool named {name!r}."


# --------------------------------------------------------------------------- tasks


@dataclass(slots=True)
class Task:
    id: str
    title: str
    prompt: str
    files: dict[str, str]
    # (final files, answer, names of the tools called) -> what is wrong, or "" when it passed
    judge: Callable[[dict[str, str], str, list[str]], str]


def _tasks(rng: random.Random) -> list[Task]:
    port = rng.randint(1100, 9899)  # Random, so the answer cannot be guessed.
    app = 'def greet(name):\n    return "Hello, " + name\n\ndef farewell(name):\n    return "Goodbye, " + name\n'
    main = "from shapes import area\n\nprint(area(3, 4))\n"
    a, b = rng.randint(11, 49), rng.randint(11, 49)

    def read(_files: dict[str, str], answer: str, called: list[str]) -> str:
        if "read_file" not in called:
            return "never read the file"
        return "" if str(port) in answer else "read the file but gave the wrong port"

    def edit(files: dict[str, str], _answer: str, _called: list[str]) -> str:
        def lines(text: str) -> list[str]:
            return [line.rstrip() for line in text.rstrip().split("\n")]

        if files["app.py"] == app:
            return "did not change the file"
        return "" if lines(files["app.py"]) == lines(app.replace("Hello", "Bonjour")) else "changed more, or other, text than asked"

    def fix(files: dict[str, str], _answer: str, _called: list[str]) -> str:
        if not re.search(r"return\s+\(?\s*(?:width\s*\*\s*height|height\s*\*\s*width)", files.get("shapes.py", "")):
            return "did not fix the area function"
        return "" if files.get("main.py") == main else "also changed a file that was right"

    def direct(_files: dict[str, str], answer: str, called: list[str]) -> str:
        if called:
            return "used a tool for a question that needs none"
        return "" if str(a + b) in answer else "gave a wrong answer"

    return [
        Task("tool_call", "Can look something up in a file", "Which port number is set in config.json? Answer with the number.",
             {"config.json": f'{{\n  "name": "demo",\n  "port": {port}\n}}\n'}, read),
        Task("edit_file", "Can change a file without breaking it", 'In app.py, make the greeting say "Bonjour" instead of "Hello". Change nothing else.',
             {"app.py": app}, edit),
        Task("multi_step", "Can find and fix a mistake", "The program prints the wrong area for a rectangle. Find the bug and fix it.",
             {"main.py": main, "shapes.py": "def area(width, height):\n    return width + height\n", "README.md": "A small geometry demo.\n"}, fix),
        Task("restraint", "Answers a simple question directly", f"What is {a} + {b}? Reply with the number only.",
             {"notes.txt": "Nothing relevant here.\n"}, direct),
    ]


def _run_task(server: Server, task: Task, timeout: float, usage: dict[str, float]) -> Check:
    files = dict(task.files)
    messages: list[dict[str, Any]] = [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": task.prompt}]
    called: list[str] = []
    bad_arguments = False
    started = time.perf_counter()

    def done(problem: str) -> Check:
        if problem and bad_arguments:
            problem += " (it also sent arguments that are not valid JSON)"
        return Check(task.id, task.title, not problem, problem or "ok", len(called), round(time.perf_counter() - started, 1))

    for _ in range(_MAX_STEPS):
        payload = {"model": server.model, "messages": messages, "tools": TOOLS, "temperature": 0, "max_tokens": _MAX_TOKENS, "stream": False}
        sent = time.perf_counter()
        try:
            reply = _request(f"{server.url}/v1/chat/completions", payload, timeout)
            message = reply["choices"][0]["message"]
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:400]
            hint = " Restart llama-server with --jinja." if "jinja" in body.lower() else ""
            raise ServerError(f"The server refused the request (HTTP {exc.code}): {body}{hint}") from exc
        except OSError as exc:
            raise ServerError(f"The server did not answer within {timeout:.0f} s: {getattr(exc, 'reason', exc)}") from exc
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ServerError("The server's answer is not in the OpenAI chat format.") from exc
        timings = reply.get("timings") or {}
        if timings.get("predicted_n") and timings.get("predicted_ms"):
            usage["tokens"] += timings["predicted_n"]
            usage["seconds"] += timings["predicted_ms"] / 1000
        else:
            usage["overall_tokens"] += (reply.get("usage") or {}).get("completion_tokens") or 0
            usage["overall_seconds"] += time.perf_counter() - sent

        content = message.get("content") or ""
        calls = message.get("tool_calls") or []
        if not calls:
            answer = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL)
            if task.id != "restraint" and not called and _WRITTEN_CALL.search(content):
                return done("wrote the tool call as plain text: the server is not handling tools (llama-server needs --jinja)")
            return done(task.judge(files, answer, called))
        messages.append({"role": "assistant", "content": content, "tool_calls": calls})
        for call in calls:
            function = call.get("function") or {}
            name = str(function.get("name"))
            called.append(name)
            try:
                raw = function.get("arguments") or {}
                args = json.loads(raw) if isinstance(raw, str) else raw
                if not isinstance(args, dict):
                    raise ValueError
                result = _run_tool(name, args, files)
            except ValueError:
                bad_arguments = True
                result = "Error: the arguments are not a JSON object."
            messages.append({"role": "tool", "tool_call_id": call.get("id") or name, "content": result})
    return done(f"still calling tools after {_MAX_STEPS} rounds")


def measure_speed(server: Server, timeout: float = 180.0) -> tuple[float | None, float | None]:
    """``(written, read)`` tokens per second, timed by the server itself; None without timing.

    Reading the prompt is not counted in the writing speed. llama.cpp reports both with every
    answer, LM Studio on its own route and Ollama on its own.
    """
    # A new number first, so that no cache answers for the reading.
    prompt = f"Note {random.randrange(10**9)}. {_FILLER * 45}Ignore the text above. {_SPEED_PROMPT}"
    messages = [{"role": "user", "content": prompt}]
    chat = {"model": server.model, "messages": messages, "temperature": 0, "max_tokens": _SPEED_TOKENS, "stream": False}

    def rate(tokens: Any, seconds: float, least: int = _SPEED_MIN_TOKENS) -> float | None:
        if not isinstance(tokens, (int, float)) or tokens < least or seconds <= 0:
            return None
        return round(tokens / seconds, 1)

    for path in ("/api/v0/chat/completions", "/v1/chat/completions", "/api/generate"):
        payload = chat
        if path == "/api/generate":
            payload = {"model": server.model, "prompt": prompt, "stream": False,
                       "options": {"temperature": 0, "num_predict": _SPEED_TOKENS}}
        try:
            reply = _request(f"{server.url}{path}", payload, timeout)
            stats, timings = reply.get("stats") or {}, reply.get("timings") or {}
            if stats.get("tokens_per_second"):  # LM Studio
                usage = reply.get("usage") or {}
                tokens = usage.get("completion_tokens") or 0
                first = float(stats.get("time_to_first_token") or 0)
                return (rate(tokens, tokens / float(stats["tokens_per_second"])),
                        rate(usage.get("prompt_tokens"), first, _PREFILL_MIN_TOKENS))
            if timings.get("predicted_n"):  # llama.cpp
                return (rate(timings["predicted_n"], float(timings.get("predicted_ms") or 0) / 1000),
                        rate(timings.get("prompt_n"), float(timings.get("prompt_ms") or 0) / 1000, _PREFILL_MIN_TOKENS))
            if reply.get("eval_duration"):  # Ollama, in nanoseconds
                return (rate(reply.get("eval_count"), float(reply["eval_duration"]) / 1e9),
                        rate(reply.get("prompt_eval_count"), float(reply.get("prompt_eval_duration") or 0) / 1e9, _PREFILL_MIN_TOKENS))
        except (OSError, ValueError, TypeError, AttributeError):
            continue
    return None, None


def run_checks(
    server: Server,
    timeout: float = 180.0,
    seed: int | None = None,
    on_check: Callable[[Check], None] | None = None,
    sampler: PowerSampler | None = None,
) -> Report:
    """Run every task on the server; ``on_check`` is told about each one as it finishes."""
    report = Report(server=server.url, model=server.model, context=server.context)
    usage = dict.fromkeys(("tokens", "seconds", "overall_tokens", "overall_seconds"), 0.0)
    for task in _tasks(random.Random(seed)):
        check = _run_task(server, task, timeout, usage)
        report.checks.append(check)
        if on_check:
            on_check(check)
    with sampler or nullcontext():
        measured, report.prompt_tokens_per_second = measure_speed(server, timeout)
    report.watts = sampler.watts if sampler else None
    if measured:
        report.tokens_per_second = measured
    elif usage["seconds"]:
        report.tokens_per_second = round(usage["tokens"] / usage["seconds"], 1)
    elif usage["overall_seconds"] and usage["overall_tokens"]:
        report.tokens_per_second = round(usage["overall_tokens"] / usage["overall_seconds"], 1)
        report.speed_includes_prompt = True
    return report
