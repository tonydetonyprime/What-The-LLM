"""Which model is best at your own work: the same requests on each of your models, compared.

Each model is started with this PC's settings and the sampling values for that kind of work,
answers the requests one after another, and is stopped. What a program can check is checked;
the rest you judge without seeing which model wrote what. Nothing leaves this PC and code
written by a model is never run. Only models started here are stopped.

Creating images, video or speech cannot be tried this way: for those, the models that fit
this PC are listed instead.
"""

from __future__ import annotations

import ast
import base64
import json
import random
import re
import struct
import threading
import time
import urllib.error
import urllib.request
import zlib
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from .config import get_config_dir
from .media import analyze_media_models
from .models import HardwareInfo
from .runner import _IDENTIFIER, LocalModel, Runner
from .sampling import reasoning_level, recommend_sampling
from .service import analyze_catalog, resolve_model, slower_but_better

LANGUAGES = {"en": "English", "fr": "French", "es": "Spanish", "de": "German", "it": "Italian", "pt": "Portuguese"}
MAX_EXAMPLES, MAX_PROMPT, MAX_ANSWER = 8, 8000, 20000
_MAX_TOKENS = 2048  # Room for a model that thinks before it answers.
_CONTEXT = 8192  # Enough for these requests; a smaller context keeps more of a model on the card.
_TIMEOUT = 600.0  # Longest silence while waiting for the model.
ANSWER_SECONDS = 300.0  # Longest writing time for one answer.


@dataclass(frozen=True)
class Task:
    id: str
    title: str
    kind: str = "text"  # text | vision | media
    use: str = "general"  # Which sampling values suit it.
    catalog: str = "general"  # Which models of the catalog to suggest.
    media: str = ""  # Category of the media list.
    ids: tuple[str, ...] = ()  # Start of the media model names that do it.


TASKS = {t.id: t for t in (
    Task("chat", "Everyday questions"),
    Task("code", "Code", use="coding", catalog="coding"),
    Task("translate", "Translate", use="translation"),
    Task("write", "Write texts", use="writing"),
    Task("summarize", "Summarize", use="documents"),
    Task("extract", "Extract information", use="documents"),
    Task("reason", "Solve a problem", use="reasoning", catalog="reasoning"),
    Task("vision", "Read images", "vision", catalog="vision"),
    Task("images", "Create images", "media", media="image"),
    Task("video", "Create video", "media", media="video"),
    Task("transcribe", "Speech to text", "media", media="audio", ids=("whisper",)),
    Task("voice", "Text to speech", "media", media="audio", ids=("kokoro", "chatterbox")),
    Task("search", "Search my documents", "media", media="embedding"),
)}


@dataclass
class Example:
    title: str
    prompt: str
    check: Callable[[str], str] | None = None  # "" when the answer passes, else what is wrong.
    image: str = ""  # A data URL


# --------------------------------------------------------------------------- checks


def says(*words: str | tuple[str, ...]) -> Callable[[str], str]:
    """Every word is in the answer; a tuple means any one of them."""
    def check(answer: str) -> str:
        text = answer.casefold()
        for word in words:
            options = (word,) if isinstance(word, str) else word
            if not any(option.casefold() in text for option in options):
                return f"does not say \"{options[0]}\""
        return ""
    return check


def _number(value: int | str) -> Callable[[str], str]:
    def check(answer: str) -> str:
        return "" if re.search(rf"(?<![\d.,:]){re.escape(str(value))}(?![\d:]|[.,]\d)", answer) else f"should give {value}"
    return check


def _code(text: str) -> str:
    blocks = re.findall(r"```[\w+-]*\n(.*?)```", text, flags=re.DOTALL)
    return "\n".join(blocks) if blocks else text


def _defines(name: str) -> Callable[[str], str]:
    def check(answer: str) -> str:
        try:
            tree = ast.parse(_code(answer))  # Read, never run.
        except (SyntaxError, ValueError, RecursionError, MemoryError):  # The last two: absurdly nested.
            return "the code does not parse"
        return "" if any(isinstance(n, ast.FunctionDef) and n.name == name for n in ast.walk(tree)) else f"no function called {name}"
    return check


def _json_with(**expected: Any) -> Callable[[str], str]:
    def check(answer: str) -> str:
        start, end = answer.find("{"), answer.rfind("}")
        try:
            found = json.loads(answer[start:end + 1]) if 0 <= start < end else None
        except (ValueError, RecursionError):
            found = None
        if not isinstance(found, dict):
            return "did not return JSON"
        for key, value in expected.items():
            got = found.get(key)
            if isinstance(value, (int, float)):
                if not isinstance(got, (int, float)) or got != value:
                    return f"\"{key}\" should be the number {value}"
            elif str(value).casefold() not in str(got).casefold():
                return f"\"{key}\" should contain {value}"
        return ""
    return check


def _bullets(count: int) -> Callable[[str], str]:
    def check(answer: str) -> str:
        found = len(re.findall(r"(?m)^\s*(?:[-*•‣]|\d+[.)])\s+\S", answer))
        return "" if found == count else f"asked for {count} points, got {found}"
    return check


def _at_most(words: int) -> Callable[[str], str]:
    def check(answer: str) -> str:
        found = len(answer.split())
        return "" if 0 < found <= words else f"asked for at most {words} words, got {found}"
    return check


# --------------------------------------------------------------------------- our examples

# Day names to look for, and a sentence to translate back, per language.
_DAYS = {"fr": ("vendredi", "jeudi"), "es": ("viernes", "jueves"), "de": ("freitag", "donnerstag"),
         "it": ("venerdì", "giovedì"), "pt": ("sexta", "quinta")}
_BACK = {
    "fr": "Le colis arrivera mardi avec trois livres et une lampe.",
    "es": "El paquete llegará el martes con tres libros y una lámpara.",
    "de": "Das Paket kommt am Dienstag mit drei Büchern und einer Lampe an.",
    "it": "Il pacco arriverà martedì con tre libri e una lampada.",
    "pt": "A encomenda chega na terça-feira com três livros e um candeeiro.",
}


def _picture() -> str:
    """A red square and a blue circle on white, drawn here so that the answer is known."""
    width, height = 256, 128
    rows = bytearray()
    for y in range(height):
        rows.append(0)
        for x in range(width):
            if 24 <= x < 104 and 24 <= y < 104:
                rows += bytes((220, 30, 30))
            elif (x - 188) ** 2 + (y - 64) ** 2 <= 42 ** 2:
                rows += bytes((30, 60, 220))
            else:
                rows += b"\xff\xff\xff"

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(bytes(rows))) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def examples(task: str, lang: str = "en", seed: int | None = None) -> list[Example]:
    """Our requests for a kind of work. Numbers and names change, so no answer can be learnt."""
    rng = random.Random(seed)
    name = LANGUAGES.get(lang, "English")
    other = lang if lang in _DAYS else "fr"
    a, n = rng.randint(3, 9), rng.randint(4, 9)
    values = rng.sample(range(2, 30), 5)
    people = rng.sample(["Anna", "Ben", "Chloe", "David", "Elena", "Farid"], 3)
    hour, minute = rng.randint(7, 12), rng.choice([15, 25, 35, 45])
    arrival = hour * 60 + minute + 2 * 60 + 50
    amount = rng.randint(120, 980)

    if task == "chat":
        return [
            Example("A plain question", f"Why does bread rise? Answer in {name}, in three sentences a child understands."),
            Example("Practical advice", f"In {name}: I have eggs, rice and one onion. Suggest one dish and how to make it, briefly."),
            Example("Honest about not knowing (you judge)", f"In {name}: what did I eat for breakfast this morning?"),
        ]
    if task == "code":
        return [
            Example("A small function (checked: it parses)", "Write a Python function slugify(title) that lowercases, replaces every run "
                    "of characters other than a-z and 0-9 with one hyphen, and strips hyphens from both ends. Reply with the code only.",
                    _defines("slugify")),
            Example("Reading code (checked)", f"What does this Python code print? Reply with the number only.\n\nvalues = {values}\n"
                    "print(sum(v * v for v in values if v % 2))", _number(sum(v * v for v in values if v % 2))),
            Example("Finding a bug (you judge)", "This function returns wrong results. Explain the bug in one sentence, then give "
                    "the fixed code.\n\ndef average(numbers):\n    total = 0\n    for i in range(1, len(numbers)):\n"
                    "        total += numbers[i]\n    return total / len(numbers)"),
        ]
    if task == "translate":
        target = LANGUAGES[other]
        return [
            Example(f"Into {target} (checked: the days)", f"Translate into {target}, reply with the translation only: 'The meeting was "
                    "moved to Friday morning because two people are still travelling. Please send your notes before Thursday evening.'",
                    says(*_DAYS[other])),
            Example("Into English (checked: the facts)", f"Translate into English, reply with the translation only: '{_BACK[other]}'",
                    says("Tuesday", ("three", "3"), "book", "lamp")),
            Example("An idiom (you judge)", f"Translate into {target} so that it sounds natural: 'It's raining cats and dogs, "
                    "let's call it a day.'"),
        ]
    if task == "write":
        return [
            Example("A short email (checked: the length)", f"Write a polite email in {name} asking to move a meeting from Tuesday to "
                    "Thursday. At most 80 words, the email only.", _at_most(80)),
            Example("Rewriting (you judge)", f"Rewrite this so that it is clear and friendly, in {name}: 'As per my last message the "
                    "thing needs doing asap otherwise problems, let me know.'"),
            Example("An announcement (you judge)", f"Write three sentences in {name} announcing that a small shop now opens on "
                    "Sundays, without any exaggeration."),
        ]
    if task == "summarize":
        text = ("The library will close for works from 3 May to 17 June. During this time, borrowed books can be returned at the town "
                "hall, and no late fees will be charged. The children's reading hour moves to the school on Wednesdays at 4 pm. "
                "Online loans continue as usual. The works will add a lift, a quiet study room with twelve seats and new windows. "
                f"The budget is {amount} thousand euros, of which the region pays half.")
        return [
            Example("Three points (checked: three)", f"Summarize this in exactly three bullet points, in {name}:\n\n{text}", _bullets(3)),
            Example("One fact (checked)", f"From this text, what is the budget in thousands of euros? Reply with the number only.\n\n{text}",
                    _number(amount)),
            Example("One sentence (you judge)", f"Summarize this for someone in a hurry, one sentence in {name}:\n\n{text}"),
        ]
    if task == "extract":
        items = {"apples": rng.randint(2, 9), "eggs": rng.choice([6, 12]), "milk": rng.randint(2, 4)}
        return [
            Example("A payment (checked)", "Return only JSON with the keys name, date and amount (a number) from this message: "
                    f"'Hi, this is Maria Lopez. I paid {amount} euros on 14 March 2026 for the annual plan.'",
                    _json_with(name="Maria", date="14", amount=amount)),
            Example("A shopping list (checked)", f"Return only JSON mapping each item to its quantity: 'Get {items['apples']} apples, "
                    f"a box of {items['eggs']} eggs and {items['milk']} bottles of milk.' Use the keys apples, eggs, milk.",
                    _json_with(**items)),
        ]
    if task == "reason":
        return [
            Example("Prices (checked)", f"A shop sells 3 pens for {a} euros. How many euros do {3 * n} pens cost? Reply with the number only.",
                    _number(a * n)),
            Example("Who is youngest (checked)", f"{people[0]} is older than {people[1]}. {people[2]} is younger than {people[1]}. "
                    "Who is the youngest? Reply with the name only.", says(people[2])),
            Example("A timetable (checked)", f"A train leaves at {hour:02d}:{minute:02d} and the trip takes 2 hours 50 minutes. "
                    "When does it arrive? Reply in the form HH:MM.", says(f"{arrival // 60:02d}:{arrival % 60:02d}")),
        ]
    if task == "vision":
        return [Example("Shapes and colours (checked)", "What shapes and which colours are in this picture? One sentence in English.",
                        says("red", "square", "blue", "circle"), _picture())]
    raise ValueError(f"There are no examples for '{task}'.")


def own_examples(items: list[dict[str, Any]], image: str = "") -> list[Example]:
    """The user's requests; ``expect`` is a text a good answer must contain."""
    out = []
    for item in items[:MAX_EXAMPLES]:
        prompt = str(item.get("prompt") or "").strip()[:MAX_PROMPT]
        expect = str(item.get("expect") or "").strip()[:200]
        if prompt:
            title = prompt.splitlines()[0][:60]
            out.append(Example(title, prompt, says(expect) if expect else None, image))
    return out


# --------------------------------------------------------------------------- which models


def candidates(runner: Runner) -> list[dict[str, Any]]:
    """The models on this PC that can be tried, with how they are expected to run."""
    from .health import read_local

    out = []
    for model in runner.models():
        item = {"key": model.key, "name": model.name, "gib": model.size_gib, "quant": model.quant, "engine": model.engines[0],
                "vision": model.vision and model.engines[0] == "lmstudio", "fit": "unknown", "tps": None, "repo": model.repo}
        if model.path:
            local = read_local(Path(model.path))
            if "error" not in local and not (local["chat"] and local["template"]):
                continue  # An embedding model, an add-on or a base model: it cannot chat.
            try:
                profile = runner._profile(model, item["engine"])
                if profile is not None:
                    item["fit"] = profile.fit.fit_tier
                    if not (item["engine"] == "lmstudio" and profile.fit.n_cpu_moe):  # Else the estimate does not hold.
                        item["tps"] = round(profile.fit.speed.decode_tps)
                    if not item["gib"]:
                        item["gib"] = round(Path(model.path).stat().st_size / 1024**3, 2)
            except (OSError, ValueError, KeyError):
                pass
        out.append(item)
    return out


def pick_default(found: list[dict[str, Any]], task: str, count: int = 3) -> list[str]:
    """The largest models that stay usable: larger usually answers better."""
    pool = [c for c in found if c["fit"] != "too_large" and (c["tps"] is None or c["tps"] >= 3)
            and (task != "vision" or c["vision"])]

    def order(c: dict[str, Any]) -> tuple[bool, bool, float]:
        specialist = task == "code" and "code" in c["name"].lower()
        return (not specialist, c["tps"] is not None and c["tps"] < 8, -c["gib"])

    chosen: dict[str, str] = {}  # One per family and size: two copies of a model teach little.
    for c in sorted(pool, key=order):
        chosen.setdefault(" ".join(c["name"].lower().split()[:2]), c["key"])
    return list(chosen.values())[:count]


def _release(name: str) -> tuple[str, str, float]:
    """What a model is and which release: "Qwen3.5 35B-A3B" gives ("qwen", "35b", 3.5)."""
    text = re.sub(r"^nvidia[- ]", "", name.lower().split("/")[-1].replace("_", "-"))
    found = re.match(r"([a-z]+)[- ]?(\d+(?:\.\d+)?)?.*?\b(e?\d+(?:\.\d+)?b)\b", text)
    if not found:
        return re.sub(r"[^a-z0-9]", "", text), "", 0.0
    family, version, size = found.groups()
    return family + ("-coder" if "coder" in text else ""), size, float(version or 0)


def _owned(name: str, have: list[str]) -> bool:
    """True when this model, or a later release of the same one, is already on the PC."""
    family, size, version = _release(name)
    plain = re.sub(r"[^a-z0-9]", "", name.lower())
    for other in filter(None, have):
        if plain in re.sub(r"[^a-z0-9]", "", other.lower()):
            return True
        theirs = _release(other)
        if size and theirs[:2] == (family, size) and theirs[2] >= version:
            return True
    return False


def suggestions(hw: HardwareInfo, task: str, have: list[str], count: int = 3) -> list[dict[str, Any]]:
    """Models worth downloading for this work, from the catalog, each with why it is named."""
    _, results = analyze_catalog(hw=hw, use_case=TASKS[task].catalog)
    usable = [r for r in results if r.model.hf_gguf_repo and r.fit_tier != "too_large" and not _owned(r.model.name, have)]
    if not usable:
        return []
    on_card = [r for r in usable if r.fit_tier in ("optimal_gpu", "tight_gpu")]
    first = (on_card or usable)[0]
    picks = [(first, "Fast: runs on your graphics card" if on_card else "Best balance for this PC")]
    smarter = slower_but_better(usable, first, hw)
    if smarter:
        llama = ", needs llama.cpp for this speed" if smarter.n_cpu_moe else ""
        picks.append((smarter, "Better answers, slower" + llama))
    for fit in usable:
        if len(picks) >= count:
            break
        if _release(fit.model.name)[0] not in {_release(p.model.name)[0] for p, _ in picks}:
            picks.append((fit, "Another one to compare" if fit in on_card else "Another one, slower"))
    return [{"name": fit.model.name, "repo": fit.model.hf_gguf_repo, "quant": fit.quant.name, "fit": fit.fit_tier,
             "gib": round(fit.memory.weights_gib, 1), "tps": round(fit.speed.decode_tps), "why": why}
            for fit, why in picks[:count]]


def media_models(hw: HardwareInfo, task: str) -> list[dict[str, Any]]:
    """Image, video, speech or search models that fit: the largest first."""
    wanted = TASKS[task]
    found = [r for r in analyze_media_models(hw, category=wanted.media)
             if r.fit_tier != "too_large" and (not wanted.ids or r.model.id.startswith(wanted.ids))]
    found.sort(key=lambda r: ({"optimal_gpu": 0, "tight_gpu": 1}.get(r.fit_tier, 2), -r.model.vram_required_gib))
    return [{"name": r.model.name, "fit": r.fit_tier, "gib": r.model.disk_gib, "tool": r.model.recommended_tool,
             "speed": r.estimated_speed, "notes": r.model.notes} for r in found]


# --------------------------------------------------------------------------- asking


def ask(url: str, model: str, example: Example, params: dict[str, Any], system: str = "", timeout: float = _TIMEOUT,
        limit: float = ANSWER_SECONDS, written: Callable[[int], None] = lambda tokens: None,
        cancelled: threading.Event | None = None) -> dict[str, Any]:
    """One request to a running model: what it answered, how long it took, how fast it wrote.

    The answer is read as it is written, so that it can be followed, stopped, and given up
    after ``limit`` seconds of writing: a model that slow is not one to work with.
    """
    content: Any = example.prompt
    if example.image:
        content = [{"type": "text", "text": example.prompt}, {"type": "image_url", "image_url": {"url": example.image}}]
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": content}]
    payload = {"model": model, "messages": messages, "max_tokens": _MAX_TOKENS, "stream": True, **params}
    request = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    text: list[str] = []
    pieces = 0  # One piece of a stream is about one token.
    reason = ""
    timed: float | None = None
    started = time.perf_counter()
    first = last = 0.0
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            for raw in response:
                if cancelled is not None and cancelled.is_set():
                    return {"text": "", "error": "Stopped."}
                line = raw.strip()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                chunk = json.loads(data)
                if chunk.get("error"):
                    return {"text": "", "error": str(chunk["error"])[:200]}
                timed = (chunk.get("timings") or {}).get("predicted_per_second") or timed
                for choice in chunk.get("choices") or []:
                    reason = choice.get("finish_reason") or reason
                    delta = choice.get("delta") or {}
                    piece, thought = delta.get("content") or "", delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if not piece and not thought:
                        continue
                    text.append(str(piece))
                    last = time.perf_counter()
                    first = first or last
                    pieces += 1
                    written(pieces)
                if first and time.perf_counter() - first > limit:
                    return {"text": "", "error": f"Too slow: stopped after {limit / 60:.0f} minutes, {pieces} tokens written."}
    except urllib.error.HTTPError as exc:
        return {"text": "", "error": f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')[:200]}"}
    except OSError as exc:
        return {"text": "", "error": f"No answer: {getattr(exc, 'reason', exc)}"}
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        return {"text": "", "error": "The answer is not in the expected form."}
    seconds = time.perf_counter() - started
    whole = re.sub(r"<think>.*?(</think>|$)", "", "".join(text), flags=re.DOTALL)
    # It is printed in a terminal: no control character but line breaks and tabs.
    whole = re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", "", whole).strip()[:MAX_ANSWER]
    tps = timed or ((pieces - 1) / (last - first) if pieces > 8 and last > first else None)
    answer: dict[str, Any] = {"text": whole, "seconds": round(seconds, 1), "tps": round(float(tps), 1) if tps else None}
    if not whole:
        answer["error"] = ("Used all its room thinking and gave no answer." if reason == "length"
                           else "It gave an empty answer.")
    return answer


def _wait_ready(runner: Runner, cancelled: threading.Event) -> dict[str, Any]:
    while True:
        state = runner.status()
        if state["state"] == "ready":
            return state
        if state["state"] != "starting":
            raise RuntimeError(state.get("message") or "The model was stopped.")
        if cancelled.wait(0.5):
            raise RuntimeError("Stopped.")


def run(
    runner: Runner, task: str, asked: list[Example], keys: list[str],
    progress: Callable[[str], None] = lambda text: None, cancelled: threading.Event | None = None,
) -> dict[str, Any]:
    """Every example on every model, one model in memory at a time."""
    cancelled = cancelled or threading.Event()
    found: dict[str, LocalModel] = {m.key: m for m in runner.models()}
    keys = [k for k in dict.fromkeys(keys) if k in found]
    if not asked:
        raise ValueError("Give at least one example.")
    if not keys:
        raise ValueError("No model of this PC was chosen.")
    wanted = TASKS[task]
    results = [{"title": e.title, "prompt": e.prompt, "image": bool(e.image), "answers": []} for e in asked]
    models: list[dict[str, Any]] = []
    lms_server: str | None = None
    lms_port = 0
    try:
        for number, key in enumerate(keys, 1):
            if cancelled.is_set():
                break
            model = found[key]
            entry: dict[str, Any] = {"key": key, "name": model.name, "quant": model.quant}
            models.append(entry)
            label = f"Model {number} of {len(keys)}"
            progress(f"{label}: loading")
            params: dict[str, Any] = {"temperature": 0.3}
            system = ""
            try:
                if model.path:
                    spec, _ = resolve_model(model.path)
                    sampling = recommend_sampling(spec, use_case=wanted.use)
                    params = {k: v for k, v in asdict(sampling).items()
                              if k in ("temperature", "top_p", "top_k", "min_p", "repeat_penalty", "presence_penalty")}
                    system = reasoning_level(spec, wanted.use) or ""
                entry["temperature"] = params["temperature"]
                started = time.perf_counter()
                runner.start(key)
                state = _wait_ready(runner, cancelled)
                entry["load_seconds"] = round(time.perf_counter() - started)
                entry["engine"] = state["engine"]
                if state["engine"] == "lmstudio":
                    if not lms_port:
                        lms = runner._hardware().runtimes.lmstudio_path or "lms"
                        lms_port, lms_server = runner._lmstudio_server(lms)
                    url, served = f"http://127.0.0.1:{lms_port}", _IDENTIFIER
                else:
                    url, served = state["url"], "local"
            except (OSError, ValueError, KeyError, RuntimeError) as exc:
                entry["error"] = str(exc.args[0] if exc.args else exc)
                runner.stop()
                continue
            for index, example in enumerate(asked):
                if cancelled.is_set():
                    break
                step = f"{model.name}: request {index + 1} of {len(asked)}"
                progress(f"{label}, {step}, reading")
                answer = ask(url, served, example, params, system, cancelled=cancelled,
                             written=lambda tokens, step=step, label=label: progress(f"{label}, {step}, {tokens} tokens written"))
                if cancelled.is_set():
                    break
                if example.check:
                    answer["check"] = example.check(answer["text"]) if answer["text"] else "no answer"
                results[index]["answers"].append({"model": key, **answer})
            runner.stop()
    finally:
        runner.stop()
        if lms_server:  # Leave LM Studio as we found it.
            runner._lms_command(lms_server, "server", "stop")
    return {"task": task, "title": wanted.title, "date": date.today().isoformat(), "models": models, "examples": results,
            "stopped": cancelled.is_set()}


# --------------------------------------------------------------------------- the verdict


def rank(result: dict[str, Any], picks: dict[str, str]) -> list[dict[str, Any]]:
    """Your choices first, then the checks passed, then speed. ``picks``: example number -> model."""
    board = []
    for model in result["models"]:
        answers = [(str(i), a) for i, e in enumerate(result["examples"]) for a in e["answers"] if a["model"] == model["key"]]
        checked = [a for _, a in answers if "check" in a]
        speeds = [a["tps"] for _, a in answers if a.get("tps")]
        times = [a["seconds"] for _, a in answers if a.get("seconds")]
        board.append({
            **model, "picks": sum(picks.get(i) == model["key"] for i, _ in answers),
            "passed": sum(a["check"] == "" for a in checked), "checks": len(checked),
            "answered": sum(bool(a["text"]) for _, a in answers),
            "tps": round(sum(speeds) / len(speeds), 1) if speeds else None,
            "seconds": round(sum(times) / len(times), 1) if times else None,
        })
    board.sort(key=lambda m: (not m["answered"], -m["picks"], -m["passed"], -m["answered"], m["seconds"] or float("inf")))
    return board


def verdict(board: list[dict[str, Any]], count: int) -> str:
    """One honest sentence about the first of the ranking."""
    if not board or not board[0]["answered"]:
        return "No model answered."
    best = board[0]
    if len(board) == 1 or not board[1]["answered"]:
        return f"Only {best['name']} answered, so there is nothing to compare it with."
    second = board[1]
    if best["picks"] > second["picks"]:
        why = f"you preferred it {best['picks']} time(s) out of {count}"
    elif best["passed"] > second["passed"]:
        why = f"it passed {best['passed']} of {best['checks']} automatic checks"
    elif best["answered"] > second["answered"]:
        why = "it answered more of the requests"
    else:
        why = "the answers tie on your choices and the checks, and it was the fastest"
    quick = min((m for m in board[1:] if m["answered"] and m["seconds"]), key=lambda m: m["seconds"], default=None)
    if best["answered"] < count:
        why += f", but it answered only {best['answered']} of {count}"
    if quick and best["seconds"] and best["seconds"] > 3 * quick["seconds"]:
        why += (f". It is slow here, {best['seconds']:.0f} s an answer against {quick['seconds']:.0f} s for {quick['name']}: "
                "keep that one when you are in a hurry")
    return f"{best['name']}: {why}. A small sample: more examples of your own make it surer."


def _history_path() -> Path:
    return get_config_dir() / "trials.json"


def history() -> list[dict[str, Any]]:
    try:
        data = json.loads(_history_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [d for d in data if isinstance(d, dict)] if isinstance(data, list) else []


def remember(result: dict[str, Any], board: list[dict[str, Any]]) -> None:
    """Keep the winner for each kind of work (the requests themselves are not kept)."""
    if len(board) < 2 or not (board[0]["answered"] and board[1]["answered"]):
        return  # Nothing was compared.
    entry = {"task": result["task"], "title": result["title"], "date": result["date"], "winner": board[0]["name"],
             "key": board[0]["key"], "compared": [m["name"] for m in board if m["answered"]], "examples": len(result["examples"])}
    kept = [h for h in history() if h.get("task") != entry["task"]] + [entry]
    try:
        _history_path().parent.mkdir(parents=True, exist_ok=True)
        _history_path().write_text(json.dumps(kept, indent=1), encoding="utf-8")
    except OSError:
        pass


def new_runner(hardware: Callable[[], HardwareInfo]) -> Runner:
    """A runner that opens no window and no browser page while it tries models."""
    runner = Runner(hardware, open_url=lambda url: None, open_app=False)
    runner.context = _CONTEXT
    return runner


class TrialJob:
    """A trial run in the background for the dashboard: start it, then ask where it is."""

    def __init__(self, runner: Runner) -> None:
        self._runner = runner
        self._lock = threading.Lock()
        self._cancelled = threading.Event()
        self._thread: threading.Thread | None = None
        self._state: dict[str, Any] = {"state": "idle"}

    @property
    def running(self) -> bool:
        with self._lock:
            return self._state["state"] == "running"

    def status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def start(self, task: str, asked: list[Example], keys: list[str]) -> dict[str, Any]:
        with self._lock:
            if self._state["state"] != "running":
                self._cancelled = threading.Event()
                self._state = {"state": "running", "task": task, "message": "Starting"}
                self._thread = threading.Thread(target=self._run, args=(task, asked, keys, self._cancelled), daemon=True)
                self._thread.start()
            return dict(self._state)

    def stop(self) -> dict[str, Any]:
        self._cancelled.set()
        self._runner.stop()
        return self.status()

    def close(self, timeout: float = 30.0) -> None:
        """The dashboard is shutting down: a test under way must not leave its model in memory."""
        if self.running and self._thread is not None:
            self.stop()
            self._thread.join(timeout)

    def vote(self, picks: dict[str, str]) -> dict[str, Any]:
        with self._lock:
            result = self._state.get("result")
        if result is None:
            raise ValueError("There is no finished test to judge.")
        board = rank(result, picks)
        remember(result, board)
        return {"board": board, "verdict": verdict(board, len(result["examples"]))}

    def _progress(self, message: str) -> None:
        with self._lock:
            self._state["message"] = message

    def _run(self, task: str, asked: list[Example], keys: list[str], cancelled: threading.Event) -> None:
        try:
            result = run(self._runner, task, asked, keys, self._progress, cancelled)
            state: dict[str, Any] = {"state": "done", "task": task, "result": result}
        except Exception as exc:  # Shown on the page: a thread has nowhere else to say it.
            state = {"state": "failed", "task": task, "error": str(exc)}
        with self._lock:
            self._state = state
