"""``wtl.lock``: the exact models, programs and settings of a working setup, to rebuild or check it.

Each model is pinned by repository, commit and the SHA-256 that Hugging Face publishes for the
file (the chat template is inside that file). ``sync`` checks this PC against the lock and writes
back missing configuration files; ``upgrade`` shows what changed upstream and waits for a yes.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import urllib.parse
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

from .doctor import model_files
from .hf_hub import fetch_json
from .runner import llama_cpp_version, lmstudio_home, lmstudio_runtime

SCHEMA = 1
_REPO = re.compile(r"[\w.-]+/[\w.-]+")


def _run(command: list[str]) -> str:
    try:
        proc = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=30, check=False)
    except (OSError, subprocess.SubprocessError):
        return ""
    return proc.stdout + proc.stderr


def app_version(app: str, llama_server: str | None = None) -> str:
    """The version of what runs the model, or "" when it cannot be asked."""
    if app == "llama.cpp":
        return llama_cpp_version(llama_server or "llama-server")
    if app == "lmstudio":  # The inference engine matters more than the app around it.
        bundled = lmstudio_home() / "bin" / ("lms.exe" if sys.platform == "win32" else "lms")
        exe = shutil.which("lms") or (str(bundled) if bundled.is_file() else None)
        return lmstudio_runtime(_run([exe, "runtime", "ls"])) if exe else ""
    if app == "ollama" and shutil.which("ollama"):
        found = re.search(r"version is (\S+)", _run(["ollama", "--version"]))
        return f"Ollama {found.group(1)}" if found else ""
    return ""


def local_models() -> list[Path]:
    """The model files on this PC, Ollama's and the Hugging Face cache included."""
    out: list[Path] = []
    for location, _ in model_files():
        path = Path(location)
        if path.is_dir():
            out += [f for f in path.rglob("*") if (f.suffix.lower() == ".gguf" or f.name.startswith("sha256-")) and f.is_file()]
        else:
            out.append(path)
    return out


def upstream(repo: str, file: str, offline: bool = False) -> dict[str, Any]:
    """``{"revision", "sha256", "bytes"}`` of the file as published now; empty values when it cannot be read."""
    out: dict[str, Any] = {"revision": "", "sha256": "", "bytes": None}
    if offline or not _REPO.fullmatch(repo):
        return out
    quoted = urllib.parse.quote(repo, safe="/")
    try:
        out["revision"] = str(fetch_json(f"https://huggingface.co/api/models/{quoted}")["sha"])
        tree = fetch_json(f"https://huggingface.co/api/models/{quoted}/tree/{out['revision']}?recursive=true")
        entry = next(e for e in tree if e.get("path") == file)
        out["sha256"] = str((entry.get("lfs") or {}).get("oid") or "")
        out["bytes"] = int(entry.get("size"))
    except (OSError, ValueError, KeyError, TypeError, StopIteration):
        pass
    return out


def entry_from_blueprint(resolved: dict[str, Any], llama_server: str | None = None, offline: bool = False) -> dict[str, Any]:
    model = resolved["model"]
    return {
        "name": resolved["blueprint"], "app": resolved["app"], "app_version": app_version(resolved["app"], llama_server),
        "repo": model["repo"], "file": model["file"], **upstream(model["repo"] or "", model["file"] or "", offline),
        "context": resolved["context"], "kv": resolved["kv"], "sampling": resolved["sampling"],
        "env": resolved["env"], "commands": resolved["commands"],
        "files": [{"name": Path(f["name"]).name, "content": f["content"]}
                  for f in [*resolved["files"], {"name": "start.ps1", "content": "\n".join(resolved["commands"]) + "\n"}]],
    }


def load(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != SCHEMA or not isinstance(data.get("entries"), list):
        raise ValueError(f"{path} is not a wtl.lock file (schema {SCHEMA}).")
    return data


def save(path: Path, entries: list[dict[str, Any]], wtl: str) -> None:
    data = {"schema": SCHEMA, "made": date.today().isoformat(), "wtl": wtl, "entries": entries}
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def find_file(entry: dict[str, Any], known: list[Path]) -> Path | None:
    """The copy of the entry's model among the model files of this PC."""
    name = Path(str(entry.get("file") or "")).name.lower()
    blob = f"sha256-{entry.get('sha256')}"  # Ollama names its files by their content.
    matches = [p for p in known if p.name.lower() == name or p.name == blob]
    sized = [p for p in matches if entry.get("bytes") and p.is_file() and p.stat().st_size == entry["bytes"]]
    return (sized or matches or [None])[0]


def file_hash(path: Path, progress: Callable[[int], None] | None = None) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
            if progress:
                progress(len(block))
    return digest.hexdigest()


def check_entry(
    entry: dict[str, Any], known: list[Path], folder: Path, verify_hash: bool = False, llama_server: str | None = None,
) -> list[dict[str, str]]:
    """``[{"what", "state": "same" | "differs" | "missing" | "unknown", "detail"}]``."""
    out: list[dict[str, str]] = []

    def add(what: str, state: str, detail: str = "") -> None:
        out.append({"what": what, "state": state, "detail": detail})

    path = find_file(entry, known)
    if path is None:
        add("model file", "missing", f"{entry.get('file')} from https://huggingface.co/{entry.get('repo')} at {str(entry.get('revision'))[:12]}")
    elif not entry.get("bytes"):
        add("model file", "unknown", "the lock holds no size for it")
    elif path.stat().st_size != entry["bytes"]:
        add("model file", "differs", f"{path} is {path.stat().st_size:,} bytes, locked {entry['bytes']:,}")
    elif verify_hash and entry.get("sha256"):
        same = file_hash(path) == entry["sha256"]
        add("model file", "same" if same else "differs", f"SHA-256 {'matches' if same else 'does not match'} ({path})")
    else:
        add("model file", "same", f"same size ({path}); add --hash to compare the content")
    version = app_version(entry.get("app", ""), llama_server)
    locked = entry.get("app_version") or ""
    if not version or not locked:
        add(f"{entry.get('app')} engine", "unknown", "cannot be read on this PC or was not recorded")
    else:
        add(f"{entry.get('app')} engine", "same" if version == locked else "differs", f"here {version}, locked {locked}")
    for item in entry.get("files") or []:
        target = folder / Path(str(item.get("name"))).name
        if not target.is_file():
            add(target.name, "missing", "sync writes it back")
        else:
            same = target.read_text(encoding="utf-8", errors="replace") == item.get("content")
            add(target.name, "same" if same else "differs", "" if same else "changed by hand since the lock")
    return out


def restore(entry: dict[str, Any], folder: Path, force: bool = False) -> list[str]:
    """Write the locked configuration files that are missing (all of them with ``force``)."""
    written = []
    for item in entry.get("files") or []:
        target = folder / Path(str(item.get("name"))).name
        if target.exists() and not force:
            continue
        folder.mkdir(parents=True, exist_ok=True)
        target.write_text(str(item.get("content") or ""), encoding="utf-8")
        written.append(str(target))
    return written


def upgrades(lock: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    """The entries with today's published files, and a line per change."""
    entries, changes = [], []
    for entry in lock["entries"]:
        new = dict(entry)
        now = upstream(str(entry.get("repo") or ""), str(entry.get("file") or ""))
        if not now["revision"]:
            changes.append(f"{entry['name']}: Hugging Face could not be read, left as it is.")
        elif not now["sha256"]:
            changes.append(f"{entry['name']}: {entry.get('file')} is no longer in {entry.get('repo')}, left as it is.")
        elif now["sha256"] != entry.get("sha256"):
            new.update(now)
            changes.append(f"{entry['name']}: {entry.get('file')} changed, {str(entry.get('revision'))[:12]} -> {now['revision'][:12]}, "
                           f"{(entry.get('bytes') or 0) / 1024**3:.2f} -> {now['bytes'] / 1024**3:.2f} GiB.")
        entries.append(new)
    return entries, changes
