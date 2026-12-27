"""Where the AI programs on this PC can send data: host names, and whether a key is set.

Secrets are never read into the result: from a value that looks like a key only its
presence is kept, from an address only the host and port (no user, password, path or
query), and the arguments of programs are not read at all. Nothing is changed.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import urllib.parse
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

from .config import get_config_dir

# Ports these programs use by default; 8080, 8000 and 3000 are shared by several.
PORTS = {11434: "Ollama", 1234: "LM Studio", 1337: "Jan", 5001: "KoboldCpp", 8188: "ComfyUI", 7860: "a Gradio web interface",
         8080: "llama-server or Open WebUI", 8000: "vLLM or another server", 3001: "AnythingLLM", 8321: "What The LLM"}
_SECRET = re.compile(r"(API_?KEY|_KEY$|TOKEN|SECRET|PASSWORD|CREDENTIAL)", re.IGNORECASE)
_ADDRESS = re.compile(r"(URL|URI|ENDPOINT|BASE_PATH|BASE$|HOST$|PROXY$|ENDPOINT)", re.IGNORECASE)
_WATCHED = re.compile(
    r"^(OPENAI|ANTHROPIC|HF|HUGGING_?FACE|OLLAMA|OPENROUTER|GEMINI|GOOGLE_API|GROQ|MISTRAL|COHERE|DEEPSEEK|TOGETHER|XAI|AZURE_OPENAI|"
    r"REPLICATE|PERPLEXITY|WANDB|LANGCHAIN|LANGSMITH|LMSTUDIO)_|^(HTTPS?|ALL)_PROXY$", re.IGNORECASE)
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0", "host.docker.internal"}


@dataclass(slots=True, frozen=True)
class Entry:
    where: str  # Program or file the line comes from
    name: str  # Variable, server or provider name
    kind: str  # key | address | program | setting
    detail: str  # Host and port, program name, or "set"
    leaves: bool | None  # True: points outside this PC. None: cannot be told.

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def host_of(value: str) -> str:
    """``host[:port]`` of an address, or "" — never the user, password, path or query."""
    text = value.strip()
    if not text:
        return ""
    try:
        parts = urllib.parse.urlsplit(text if "://" in text else "//" + text)
        host, port = parts.hostname or "", parts.port
    except ValueError:
        return ""
    if not re.fullmatch(r"[A-Za-z0-9._:\-]{1,200}", host):
        return ""
    return f"{host}:{port}" if port else host


def _outside(host: str) -> bool:
    name = host.rsplit(":", 1)[0] if host.count(":") == 1 else host
    return name not in _LOCAL_HOSTS and not name.endswith(".localhost")


def variable(where: str, name: str, value: str) -> Entry | None:
    if not value:
        return None
    if _SECRET.search(name):
        return Entry(where, name, "key", "set", True)
    if _ADDRESS.search(name):
        host = host_of(value)
        return Entry(where, name, "address", host or "set", _outside(host) if host else None)
    return Entry(where, name, "setting", "set", None)


def environment(env: Mapping[str, str]) -> list[Entry]:
    found = (variable("this terminal", name, env[name]) for name in sorted(env) if _WATCHED.search(name))
    return [e for e in found if e]


def _read_json(path: Path) -> Any:
    try:
        text = path.read_text(encoding="utf-8-sig")
        try:
            return json.loads(text)
        except ValueError:  # Some programs write comments and trailing commas.
            text = re.sub(r"^\s*//.*$", "", text, flags=re.MULTILINE)
            return json.loads(re.sub(r",(\s*[}\]])", r"\1", text))
    except (OSError, ValueError):
        return None


def mcp_servers(where: str, data: Any) -> list[Entry]:
    """The connectors of a ``mcpServers`` / ``servers`` / ``mcp`` block: what they reach, which keys they hold."""
    if not isinstance(data, dict):
        return []
    block = data.get("mcpServers") or data.get("servers") or data.get("mcp") or {}
    out: list[Entry] = []
    for name, spec in block.items() if isinstance(block, dict) else []:
        if not isinstance(spec, dict):
            continue
        name = str(name)[:60]
        url = str(spec.get("url") or spec.get("serverUrl") or "")
        if url:
            host = host_of(url)
            out.append(Entry(where, name, "address", host or "set", _outside(host) if host else None))
        else:
            command = spec.get("command")
            command = command[0] if isinstance(command, list) and command else command
            program = re.split(r"[\\/]", str(command or "?"))[-1][:60]
            out.append(Entry(where, name, "program", program, None))
        for block_name in ("env", "environment", "headers"):
            values = spec.get(block_name)
            for key in values if isinstance(values, dict) else []:
                if _SECRET.search(str(key)) or str(key).lower() == "authorization":
                    out.append(Entry(where, f"{name}: {str(key)[:60]}", "key", "set", True))
                elif _ADDRESS.search(str(key)) and (host := host_of(str(values[key]))):
                    out.append(Entry(where, f"{name}: {str(key)[:60]}", "address", host, _outside(host)))
    return out


def providers(where: str, data: Any) -> list[Entry]:
    """opencode-style ``provider.<name>.options.baseURL``."""
    block = data.get("provider") if isinstance(data, dict) else None
    out: list[Entry] = []
    for name, spec in block.items() if isinstance(block, dict) else []:
        options = spec.get("options") if isinstance(spec, dict) else None
        if not isinstance(options, dict):
            continue
        if host := host_of(str(options.get("baseURL") or "")):
            out.append(Entry(where, str(name)[:60], "address", host, _outside(host)))
        if options.get("apiKey"):
            out.append(Entry(where, f"{str(name)[:60]}: apiKey", "key", "set", True))
    return out


def addresses_in_text(where: str, text: str) -> list[Entry]:
    """``apiBase`` / ``base_url`` lines of YAML and TOML files, read without a parser."""
    out: dict[str, Entry] = {}
    for key, value in re.findall(r"^\s*-?\s*(apiBase|api_base|base_url|baseUrl|url)\s*[:=]\s*[\"']?([^\"'\s#]+)", text, re.MULTILINE):
        if host := host_of(value):
            out[host] = Entry(where, key, "address", host, _outside(host))
    for key in re.findall(r"^\s*-?\s*(apiKey|api_key)\s*[:=]\s*\S", text, re.MULTILINE):
        out["key:" + key] = Entry(where, key, "key", "set", True)
    return list(out.values())


def env_file(where: str, text: str) -> list[Entry]:
    out = []
    for name, value in re.findall(r"^\s*([A-Z0-9_]+)\s*=\s*[\"']?([^\"'\r\n]*)", text, re.MULTILINE):
        if (_SECRET.search(name) or _ADDRESS.search(name)) and (entry := variable(where, name, value)):
            out.append(entry)
    return out


def config_files(home: Path | None = None, appdata: Path | None = None) -> list[tuple[str, Path, str]]:
    """``(program, file, kind)`` for the files looked at."""
    home = home or Path.home()
    if appdata is None:
        appdata = Path(os.environ.get("APPDATA") or home / "AppData" / "Roaming") if sys.platform == "win32" \
            else home / "Library" / "Application Support" if sys.platform == "darwin" else home / ".config"
    return [
        ("Claude Desktop", appdata / "Claude" / "claude_desktop_config.json", "mcp"),
        ("Claude Code", home / ".claude.json", "mcp"),
        ("Cursor", home / ".cursor" / "mcp.json", "mcp"),
        ("LM Studio", home / ".lmstudio" / "mcp.json", "mcp"),
        ("VS Code", appdata / "Code" / "User" / "mcp.json", "mcp"),
        ("Windsurf", home / ".codeium" / "windsurf" / "mcp_config.json", "mcp"),
        ("opencode", home / ".config" / "opencode" / "opencode.json", "opencode"),
        ("Continue", home / ".continue" / "config.yaml", "text"),
        ("Codex", home / ".codex" / "config.toml", "text"),
        ("AnythingLLM", appdata / "anythingllm-desktop" / "storage" / ".env", "env"),
    ]


def scan(home: Path | None = None, appdata: Path | None = None, env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """``{"entries": [...], "looked_at": [files found], "lm_studio_on_network": bool | None}``."""
    home = home or Path.home()
    entries = environment(os.environ if env is None else env)
    looked: list[str] = []
    for program, path, kind in config_files(home, appdata):
        if not path.is_file() or path.stat().st_size > 5_000_000:
            continue
        looked.append(f"{program}: {path}")
        if kind in ("mcp", "opencode"):
            data = _read_json(path)
            entries += mcp_servers(program, data)
            if kind == "opencode":
                entries += providers(program, data)
        else:
            text = path.read_text(encoding="utf-8", errors="replace")
            entries += env_file(program, text) if kind == "env" else addresses_in_text(program, text)
    server = _read_json(home / ".lmstudio" / ".internal" / "http-server-config.json")
    exposed = None
    if isinstance(server, dict) and server.get("networkInterface"):
        exposed = str(server["networkInterface"]) not in ("127.0.0.1", "localhost", "::1")
    cloud = _read_json(home / ".ollama" / "server.json")
    return {
        "entries": [e.to_dict() for e in dict.fromkeys(entries)], "looked_at": looked, "lm_studio_on_network": exposed,
        "ollama_cloud_off": bool(isinstance(cloud, dict) and cloud.get("disable_ollama_cloud") is True)
        or (os.environ if env is None else env).get("OLLAMA_NO_CLOUD") == "1",
    }


def parse_listening(text: str, system: str) -> list[tuple[str, int]]:
    """``(address, port)`` of listening TCP sockets, from ``netstat -ano``, ``ss -ltnH`` or ``lsof`` (macOS)."""
    out = []
    for line in text.splitlines():
        parts = line.split()
        if system == "win32":
            if len(parts) < 4 or parts[0] != "TCP" or parts[2] not in ("0.0.0.0:0", "[::]:0"):
                continue
            local = parts[1]
        elif system == "darwin":
            if len(parts) < 2 or parts[-1] != "(LISTEN)":
                continue
            local = parts[-2]
        else:
            if len(parts) < 4:
                continue
            local = parts[3]
        address, _, port = local.rpartition(":")
        if port.isdigit():
            out.append((address.strip("[]"), int(port)))
    return out


def listening() -> list[dict[str, Any]] | None:
    """AI server ports open on this PC, and whether other machines can reach them; None when unknown."""
    command = {"win32": ["netstat", "-ano", "-p", "TCP"], "darwin": ["lsof", "-nP", "-iTCP", "-sTCP:LISTEN"]}.get(sys.platform, ["ss", "-ltnH"])
    try:
        out = subprocess.run(command, capture_output=True, text=True, errors="replace", timeout=30, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    found: dict[int, bool] = {}
    for address, port in parse_listening(out, sys.platform if sys.platform in ("win32", "darwin") else "linux"):
        if port in PORTS:
            found[port] = found.get(port, False) or address not in ("::1", "localhost") and not address.startswith("127.")
    return [{"port": p, "program": PORTS[p], "from_network": open_} for p, open_ in sorted(found.items())]


def checklist(result: dict[str, Any], ports: list[dict[str, Any]] | None, auto_sync: bool) -> list[tuple[bool | None, str]]:
    """What still lets data out before working without a network. None: you have to check it."""
    entries = result["entries"]
    keys = [e for e in entries if e["kind"] == "key"]
    remote = [e for e in entries if e["kind"] == "address" and e["leaves"]]
    programs = [e for e in entries if e["kind"] == "program"]
    exposed = [str(p["port"]) for p in ports or [] if p["from_network"]]
    out: list[tuple[bool | None, str]] = [
        (not keys, f"No online service key set ({len(keys)} found)" if keys else "No online service key found"),
        (not remote, f"{len(remote)} address(es) outside this PC are configured" if remote else "No address outside this PC configured"),
        (None if programs else True, f"{len(programs)} connector(s) run a program here: what they reach cannot be read from the settings"
         if programs else "No connector runs a program"),
        (None if ports is None else not exposed, "Open AI ports could not be listed" if ports is None else
         f"Ports reachable from your network: {', '.join(exposed)}" if exposed else "No AI server is reachable from your network"),
        (not auto_sync, "What The LLM refreshes its lists, and checks your models once a day, online (wtl config set auto_sync_hf false to stop)"
         if auto_sync else "What The LLM does not refresh its lists online"),
        (None, "Last test, which only you can do: cut the network and run your usual task"),
    ]
    return out


def diff_since(result: dict[str, Any], ports: list[dict[str, Any]] | None) -> tuple[str | None, list[str]]:
    """``(date of the last scan, what appeared or disappeared)``, then remember this one."""
    path = get_config_dir() / "egress.json"
    now = sorted(f"{e['where']}: {e['name']} ({e['kind']} {e['detail']})" for e in result["entries"])
    now += [f"port {p['port']} ({'network' if p['from_network'] else 'this PC only'})" for p in ports or []]
    try:
        before = json.loads(path.read_text(encoding="utf-8"))
        seen, lines = str(before["date"]), list(before["lines"])
    except (OSError, ValueError, KeyError, TypeError):
        seen, lines = None, []
    changes = [f"new: {x}" for x in now if x not in lines] + [f"gone: {x}" for x in lines if x not in now] if seen else []
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"date": date.today().isoformat(), "lines": now}, indent=1) + "\n", encoding="utf-8")
    return seen, changes
