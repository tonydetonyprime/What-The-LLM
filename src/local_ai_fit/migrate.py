"""Move a model's settings from one program to another and say what each line became.

Reads an Ollama Modelfile (also the output of ``ollama show --modelfile NAME``) or a
llama-server command or start script. Every line ends up translated, approximated, lost or
to check by hand; nothing is dropped silently. Programs do not share their defaults, so the
sampling values that would change are written out explicitly.
"""

from __future__ import annotations

import re
import shlex
from dataclasses import asdict, dataclass
from typing import Any

from .agent_check import Server, _request

TARGETS = ("llama.cpp", "ollama", "lmstudio")

# Read on 2026-12-27: ollama/api/types.go (DefaultOptions) and docs/context-length.mdx;
# llama-server --help, build 11963.
_NAMES = {"ollama": "Ollama", "llama.cpp": "llama-server"}
DEFAULTS = {
    "ollama": {"temperature": "0.8", "top_k": "40", "top_p": "0.9", "min_p": "0.0", "repeat_penalty": "1.0"},
    "llama.cpp": {"temperature": "0.8", "top_k": "40", "top_p": "0.95", "min_p": "0.05", "repeat_penalty": "1.0"},
}

# name used here: (Ollama Modelfile parameter, llama-server flag)
_SHARED: dict[str, tuple[str, str]] = {
    "context": ("num_ctx", "-c"), "temperature": ("temperature", "--temp"), "top_k": ("top_k", "--top-k"),
    "top_p": ("top_p", "--top-p"), "min_p": ("min_p", "--min-p"), "repeat_penalty": ("repeat_penalty", "--repeat-penalty"),
    "repeat_last_n": ("repeat_last_n", "--repeat-last-n"), "seed": ("seed", "--seed"), "max_tokens": ("num_predict", "-n"),
    "gpu_layers": ("num_gpu", "-ngl"), "threads": ("num_thread", "-t"), "batch": ("num_batch", "-b"),
    "presence_penalty": ("presence_penalty", "--presence-penalty"), "mirostat": ("mirostat", "--mirostat"),
    "mirostat_eta": ("mirostat_eta", "--mirostat-lr"), "mirostat_tau": ("mirostat_tau", "--mirostat-ent"),
}
_UNLISTED = {"num_gpu", "num_thread", "num_batch", "presence_penalty"}  # Accepted by Ollama, not in its Modelfile table.
_REMOVED = {"mirostat", "mirostat_eta", "mirostat_tau", "tfs_z"}  # No longer in Ollama's Modelfile table.

_ALIASES = {
    "--ctx-size": "-c", "--temperature": "--temp", "--n-predict": "-n", "--predict": "-n", "-s": "--seed",
    "--gpu-layers": "-ngl", "--n-gpu-layers": "-ngl", "--threads": "-t", "--batch-size": "-b", "--model": "-m",
    "-a": "--alias", "-np": "--parallel", "-ctk": "--cache-type-k", "-ctv": "--cache-type-v", "-fa": "--flash-attn",
    "--hf-repo": "-hf", "-ub": "--ubatch-size", "-r": "--reverse-prompt", "--embedding": "--embeddings",
}


@dataclass(slots=True)
class Line:
    source: str
    status: str  # translated | approximated | lost | check | added
    target: str
    note: str = ""

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


Item = tuple[str, str, str]  # (name, value, the line it comes from)


def detect(text: str) -> str:
    if re.search(r"^\s*FROM\s+\S", text, flags=re.MULTILINE):
        return "ollama"
    if "llama-server" in text:
        return "llama.cpp"
    raise ValueError("This is neither an Ollama Modelfile (FROM ...) nor a llama-server command.")


def parse_modelfile(text: str) -> list[Item]:
    items: list[Item] = []
    lines = iter(text.splitlines())
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        word, _, rest = line.partition(" ")
        word, rest = word.upper(), rest.strip()
        if rest.startswith('"""'):  # A block: keep reading until it closes.
            body = [rest[3:]]
            if '"""' not in rest[3:]:
                for more in lines:
                    body.append(more)
                    if '"""' in more:
                        break
            rest = "\n".join(body).rsplit('"""', 1)[0]
        if word == "LICENSE":
            continue
        if word == "PARAMETER":
            key, _, value = rest.partition(" ")
            items.append((key.lower(), value.strip().strip('"'), f"PARAMETER {key} {value.strip()}"))
        else:
            first = rest.splitlines()[0] if rest else ""
            items.append((word, rest, f"{word} {first[:60]}{' ...' if rest != first or len(first) > 60 else ''}"))
    return items


def parse_llama_command(text: str) -> list[Item]:
    joined = re.sub(r"\s[`\\]\r?\n", " ", text)
    command = next((c for c in joined.splitlines() if "llama-server" in c and not c.lstrip().startswith("#")), "")
    lexer = shlex.shlex(command, posix=False)
    lexer.whitespace_split, lexer.commenters = True, ""
    tokens = [t.strip("\"'") for t in lexer]
    start = next((i for i, t in enumerate(tokens) if "llama-server" in t), None)
    if start is None:
        raise ValueError("No llama-server command found.")
    items: list[Item] = []
    i = start + 1
    while i < len(tokens):
        flag = tokens[i]
        i += 1
        if not flag.startswith("-"):
            continue
        value = ""
        if i < len(tokens) and (not tokens[i].startswith("-") or re.fullmatch(r"-\d+(\.\d+)?", tokens[i])):
            value = tokens[i]
            i += 1
        items.append((_ALIASES.get(flag, flag), value, f"{flag} {value}".strip()))
    return items


def _ollama_context(vram_gib: float) -> int:
    return 4096 if vram_gib < 24 else 32768 if vram_gib < 48 else 262144


def _quote(value: str) -> str:
    return f'"{value}"' if " " in value else value


def _to_llama(items: list[Item], vram_gib: float) -> tuple[list[str], list[Line]]:
    flags: list[str] = []
    report: list[Line] = []
    given = set()

    def put(source: str, status: str, target: str, note: str = "") -> None:
        if target:
            flags.append(target)
        report.append(Line(source, status, target, note))

    by_parameter = {ollama: (name, flag) for name, (ollama, flag) in _SHARED.items()}
    for key, value, source in items:
        if key == "FROM":
            if value.startswith("hf.co/"):
                put(source, "translated", f"-hf {value[len('hf.co/'):]}")
            elif value.lower().endswith(".gguf"):
                put(source, "translated", f"-m {_quote(value)}")
            elif re.search(r"blobs[/\\]sha256-[0-9a-f]+$", value):
                put(source, "translated", f"-m {_quote(value)}", "Ollama's own copy of the model, which is a GGUF file.")
            else:
                put(source, "check", "", f"'{value}' is a name in Ollama's library: run `ollama show --modelfile {value}` and use that file.")
        elif key in by_parameter:
            name, flag = by_parameter[key]
            given.add(name)
            put(source, "translated", f"{flag} {value}")
        elif key == "stop":
            put(source, "lost", "", "llama-server has no start option for stop words: send `stop` with each request.")
        elif key == "SYSTEM":
            put(source, "lost", "", "Send this text as the system message from the app that calls the server.")
        elif key == "TEMPLATE":
            put(source, "approximated", "--jinja", "llama-server uses the template inside the GGUF. A template you wrote must be "
                                                   "rewritten in Jinja and given with --chat-template-file.")
        elif key == "ADAPTER":
            put(source, "approximated", f"--lora {_quote(value)}", "Only an adapter in GGUF form is read.")
        elif key == "MESSAGE":
            put(source, "lost", "", "Example messages must be sent with each request.")
        else:
            put(source, "check", "", "Not a setting this tool knows.")
    if "context" not in given:
        context = _ollama_context(vram_gib)
        put("(no num_ctx)", "added", f"-c {context}", f"Ollama gives {context:,} tokens on a card with this much memory; "
                                                      "llama-server would take the model's maximum.")
    return flags, report


def _to_ollama(items: list[Item]) -> tuple[list[str], list[Line], dict[str, str]]:
    out: list[str] = []
    report: list[Line] = []
    env: dict[str, str] = {}
    by_flag = {flag: (name, ollama) for name, (ollama, flag) in _SHARED.items()}
    host, port = "127.0.0.1", ""

    def put(source: str, status: str, target: str, note: str = "") -> None:
        if target and not target.startswith("OLLAMA_"):
            out.append(target)
        report.append(Line(source, status, target, note))

    def variable(source: str, name: str, value: str, note: str) -> None:
        env[name] = value
        put(source, "approximated", f"{name}={value}", note)

    server_wide = "Set on the Ollama server: it applies to every model it runs."
    for flag, value, source in items:
        if flag == "-m":
            put(source, "translated", f"FROM {value}")
        elif flag == "-hf":
            put(source, "translated", f"FROM hf.co/{value}", "Ollama downloads it from Hugging Face.")
        elif flag in by_flag:
            name, parameter = by_flag[flag]
            if parameter in _REMOVED:
                put(source, "lost", "", "Not among Ollama's Modelfile parameters.")
            elif parameter in _UNLISTED:
                put(source, "check", f"PARAMETER {parameter} {value}", "Accepted by Ollama but not in its Modelfile table: check it took effect.")
            else:
                put(source, "translated", f"PARAMETER {parameter} {value}")
        elif flag == "--reverse-prompt":
            put(source, "approximated", f'PARAMETER stop "{value}"')
        elif flag == "--cache-type-k":
            variable(source, "OLLAMA_KV_CACHE_TYPE", value, server_wide)
        elif flag == "--cache-type-v":
            put(source, "approximated", "", "Covered by OLLAMA_KV_CACHE_TYPE, one type for both.")
        elif flag == "--flash-attn":
            if value == "auto":
                put(source, "translated", "", "Ollama turns it on by itself when the card supports it.")
            else:
                variable(source, "OLLAMA_FLASH_ATTENTION", "0" if value in ("off", "0") else "1", server_wide)
        elif flag == "--parallel":
            variable(source, "OLLAMA_NUM_PARALLEL", value, server_wide)
        elif flag == "--host":
            host = value
            report.append(Line(source, "translated", "OLLAMA_HOST", "Joined with the port below."))
        elif flag == "--port":
            port = value
            report.append(Line(source, "translated", "OLLAMA_HOST", "Ollama's own default port is 11434."))
        elif flag == "--alias":
            put(source, "translated", "", f"Use it as the name: ollama create {value} -f Modelfile")
        elif flag == "--jinja":
            put(source, "approximated", "", "Ollama applies its own template: test that tool calls still work.")
        elif flag == "--embeddings":
            put(source, "approximated", "", "Ollama serves embedding models through its own route, without an option.")
        else:
            put(source, "lost", "", "No Modelfile equivalent.")
    if port:
        env["OLLAMA_HOST"] = f"{host}:{port}"
    return out, report, env


def _to_lmstudio(items: list[Item], source_app: str) -> tuple[list[str], list[Line]]:
    load: list[str] = []
    report: list[Line] = []
    model, imports = "<model>", []
    for key, value, source in items:
        flag = key if source_app == "llama.cpp" else (_SHARED_BY_PARAMETER.get(key) or key)
        if flag in ("-m", "FROM") and value.lower().endswith(".gguf"):
            imports.append(f"lms import {_quote(value)}")
            report.append(Line(source, "translated", imports[-1]))
        elif flag in ("-hf", "FROM") and (flag == "-hf" or value.startswith("hf.co/")):
            repo, _, quant = value.removeprefix("hf.co/").partition(":")
            imports.append(f"lms get https://huggingface.co/{repo}{'@' + quant.lower() if quant else ''}")
            report.append(Line(source, "translated", imports[-1]))
        elif flag == "-c":
            load.append(f"--context-length {value}")
            report.append(Line(source, "translated", load[-1]))
        elif flag == "-ngl":
            ratio = "off" if value == "0" else "max"
            load.append(f"--gpu {ratio}")
            report.append(Line(source, "approximated", load[-1], "lms takes off, max or a share, not a number of layers."))
        elif flag == "--parallel":
            load.append(f"--parallel {value}")
            report.append(Line(source, "translated", load[-1]))
        elif flag == "--alias":
            load.append(f"--identifier {value}")
            report.append(Line(source, "translated", load[-1]))
        elif flag in ("--temp", "--top-k", "--top-p", "--min-p", "--repeat-penalty", "SYSTEM", "stop", "--reverse-prompt"):
            report.append(Line(source, "check", "", "No load option: set it in the model's settings in LM Studio, or send it with each request."))
        else:
            report.append(Line(source, "check", "", "No matching `lms load` option: look for it in LM Studio's model settings."))
    return [*imports, " ".join(["lms load", model, *load])], report


_SHARED_BY_PARAMETER = {ollama: flag for ollama, flag in _SHARED.values()}


def migrate(text: str, target: str, vram_gib: float = 0.0) -> dict[str, Any]:
    """``{"from", "to", "output": [lines], "env", "report": [...], "counts"}``."""
    source = detect(text)
    if target not in TARGETS:
        raise ValueError(f"Target must be one of: {', '.join(TARGETS)}.")
    if source == target:
        raise ValueError(f"This already is a {source} setup.")
    items = parse_modelfile(text) if source == "ollama" else parse_llama_command(text)
    env: dict[str, str] = {}
    if target == "llama.cpp":
        flags, report = _to_llama(items, vram_gib)
    elif target == "ollama":
        flags, report, env = _to_ollama(items)
    else:
        flags, report = _to_lmstudio(items, source)

    if target in ("llama.cpp", "ollama"):  # Keep the old behaviour where the two programs' defaults differ.
        names = {k for k, _, _ in items}
        for name, (parameter, flag) in _SHARED.items():
            before, after = DEFAULTS[source].get(name), DEFAULTS[target].get(name)
            if before is None or before == after or (parameter if source == "ollama" else flag) in names:
                continue
            line = f"{flag} {before}" if target == "llama.cpp" else f"PARAMETER {parameter} {before}"
            flags.append(line)
            report.append(Line(f"({name} not set)", "added", line,
                               f"{_NAMES[source]} uses {before} by default, {_NAMES[target]} uses {after}."))
    if target == "llama.cpp":
        output = [" ".join(["llama-server", *flags])]
    else:
        output = flags
    counts = {status: sum(r.status == status for r in report) for status in ("translated", "approximated", "lost", "check", "added")}
    return {"from": source, "to": target, "output": output, "env": env, "report": [r.to_dict() for r in report], "counts": counts}


PROBES = (
    "Reply with one word: what is the capital of France?",
    "Write a Python function that returns the n-th Fibonacci number. Only code.",
    'Give a JSON object with the keys "name" and "age" for: Marie is 31. Only JSON.',
)


def probe(server: Server, timeout: float = 120.0) -> list[str]:
    """What the server answers to three fixed questions, to compare before and after a move."""
    out = []
    for prompt in PROBES:
        body = {"model": server.model, "messages": [{"role": "user", "content": prompt}], "temperature": 0, "seed": 1, "max_tokens": 400}
        try:
            answer = _request(f"{server.url}/v1/chat/completions", body, timeout)
            out.append(str(answer["choices"][0]["message"].get("content") or "").strip() or "(empty answer)")
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            out.append(f"(no answer: {exc})")
    return out
