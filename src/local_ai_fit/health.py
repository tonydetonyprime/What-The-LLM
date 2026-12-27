"""Health check of the model files already on this PC.

For each model: was a corrected version published since it was downloaded, will tool calls
work with its chat template, is the file cut short or missing a part, and is it stored twice.
It reads the files and, unless offline, asks Hugging Face and the Ollama library about the
repositories they came from. It changes and deletes nothing.
"""

from __future__ import annotations

import json
import os
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

from .config import get_config_dir
from .gguf_reader import read_gguf_stream, template_capabilities
from .hf_hub import HUB, _fetch_paged, _request, fetch_json
from .lockfile import file_hash
from .runner import _file_paths, hf_cache_dir, lmstudio_home
from .setups import model_source

MIN_BYTES = 50 * 1024**2  # Vocabulary and test files are not models one uses.
_SHARD = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
_HEX64 = re.compile(r"[0-9a-f]{64}")
_MAX_TEMPLATE = 500_000
OLLAMA_REGISTRY = "https://registry.ollama.ai"


@dataclass
class ModelFile:
    """One model on this PC: a file, or the parts of a split one."""

    name: str
    app: str
    paths: list[Path]
    repo: str | None = None
    file: str | None = None  # Path of the first part inside the repository
    missing_parts: int = 0
    ollama: tuple[str, str, str] | None = None  # (host, name, tag) of an Ollama library model
    digests: list[str] = field(default_factory=list)  # Layer digests Ollama holds for it

    @property
    def bytes(self) -> int:
        return sum(p.stat().st_size for p in self.paths if p.is_file())


# --------------------------------------------------------------------------- finding the files


def _ollama_dir() -> Path:
    return Path(os.environ.get("OLLAMA_MODELS") or Path.home() / ".ollama" / "models")


def _ollama_models(root: Path) -> list[ModelFile]:
    """Ollama keeps files under their checksum; its manifests say which model each one is."""
    out = []
    for manifest in sorted((root / "manifests").glob("*/*/*/*")):
        try:
            layers = json.loads(manifest.read_text(encoding="utf-8"))["layers"]
            digests = [str(layer["digest"]).removeprefix("sha256:") for layer in layers]
            weights = next(str(layer["digest"]) for layer in layers if layer.get("mediaType") == "application/vnd.ollama.image.model")
            if not _HEX64.fullmatch(weights.removeprefix("sha256:")):
                continue  # It becomes a file name: only a checksum will do.
        except (OSError, ValueError, KeyError, TypeError, StopIteration):
            continue
        blob = root / "blobs" / weights.replace(":", "-")
        host, namespace, name, tag = manifest.parts[-4:]
        model = ModelFile(name=f"{name}:{tag}", app="Ollama", paths=[blob], digests=digests)
        if host in ("hf.co", "huggingface.co"):
            model.repo, model.name = f"{namespace}/{name}", f"{name}:{tag}"
        elif host == "registry.ollama.ai":
            model.ollama = (host, f"{namespace}/{name}", tag)
        out.append(model)
    return out


def _grouped(files: list[tuple[Path, str, tuple[str, str] | None]]) -> list[ModelFile]:
    """Join the parts of split files, and keep each file on disk once."""
    seen: set[tuple[int, int] | str] = set()
    groups: dict[tuple[str, str], ModelFile] = {}
    totals: dict[tuple[str, str], int] = {}
    for path, app, source in sorted(files, key=lambda item: str(item[0])):
        try:
            stat = path.stat()
        except OSError:
            continue
        identity = (stat.st_dev, stat.st_ino) if stat.st_ino else str(path.resolve())  # A link is the same file.
        if identity in seen:
            continue
        seen.add(identity)
        shard = _SHARD.match(path.name)
        stem = shard.group(1) if shard else path.stem
        key = (str(path.parent), stem)
        if key not in groups:
            groups[key] = ModelFile(name=stem, app=app, paths=[], repo=source[0] if source else None,
                                    file=source[1] if source else None)
        groups[key].paths.append(path)
        if shard:
            totals[key] = int(shard.group(3))
    for key, model in groups.items():
        if key in totals:
            model.missing_parts = max(0, totals[key] - len(model.paths))
    return list(groups.values())


def discover(folders: list[Path] | None = None) -> list[ModelFile]:
    """The model files of LM Studio, the Hugging Face cache, Ollama and any extra folder."""
    files: list[tuple[Path, str, tuple[str, str] | None]] = []

    def add(path: Path, app: str, source: tuple[str, str] | None) -> None:
        if "bundled-models" in path.parts or path.suffix.lower() != ".gguf":
            return
        try:
            if path.stat().st_size < MIN_BYTES and not _SHARD.match(path.name):
                return
        except OSError:
            return
        files.append((path, app, source))

    known_folders: set[Path] = set()
    for location, relative in _file_paths(lmstudio_home()).values():
        path = Path(location)
        add(path, "LM Studio", model_source(location if "models--" in location else relative))
        if path.parent not in known_folders:  # Its index lists one file per model: take the parts and add-ons too.
            known_folders.add(path.parent)
            prefix = relative.replace("\\", "/").rsplit("/", 1)[0]
            for sibling in path.parent.glob("*.gguf"):
                add(sibling, "LM Studio", model_source(str(sibling) if "models--" in str(sibling) else f"{prefix}/{sibling.name}"))
    for path in hf_cache_dir().glob("models--*/snapshots/*/**/*.gguf"):
        add(path, "Hugging Face cache", model_source(str(path)))
    for folder in folders or []:
        if not folder.is_dir():
            raise ValueError(f"{folder} is not a folder.")
        for path in folder.rglob("*.gguf"):
            add(path, "folder", model_source(str(path)) if "models--" in str(path) else None)
    return _grouped(files) + [m for m in _ollama_models(_ollama_dir()) if m.paths[0].is_file()]


# --------------------------------------------------------------------------- reading one file


def read_local(path: Path) -> dict[str, Any]:
    """What the file says about itself, and whether all of it is there."""
    size = path.stat().st_size
    try:
        with path.open("rb") as handle:
            meta = read_gguf_stream(handle, size, read_tensors=True)
    except (OSError, ValueError, UnicodeError, OverflowError) as exc:
        return {"error": str(exc)}
    arch = str(meta.get("general.architecture") or "")
    name = path.name.lower()
    embedding = f"{arch}.pooling_type" in meta or "embed" in name or arch.endswith("bert")
    helper = "mmproj" in name or arch == "clip" or "assistant" in arch or bool(re.search(r"(^|[-_.])(mtp|draft)([-_.]|$)", name))
    return {
        "architecture": arch,
        "chat": f"{arch}.block_count" in meta and not embedding and not helper,
        "template": str(meta.get("tokenizer.chat_template") or "")[:_MAX_TEMPLATE],
        "cut": bool(meta.get("_data_needed") and meta["_data_needed"] > size),
        "parts": int(meta.get("split.count") or 0),
    }


class _Hashes:
    """Checksums already computed, so that a large file is read only once."""

    def __init__(self) -> None:
        self.path = get_config_dir() / "hashes.json"
        try:
            self.known: dict[str, list[Any]] = dict(json.loads(self.path.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError):
            self.known = {}

    def find(self, path: Path) -> str:
        """A checksum that needs no reading: kept from before, or written in the file's own name."""
        target = path.resolve()
        name = target.name.removeprefix("sha256-")
        if _HEX64.fullmatch(name) and target.parent.name == "blobs":
            return name
        stat = path.stat()
        entry = self.known.get(str(path))
        return str(entry[2]) if entry and entry[:2] == [stat.st_size, stat.st_mtime_ns] else ""

    def compute(self, path: Path, progress: Callable[[int], None] | None = None) -> str:
        found = self.find(path)
        if found:
            if progress:
                progress(path.stat().st_size)
            return found
        digest = file_hash(path, progress)
        stat = path.stat()
        self.known[str(path)] = [stat.st_size, stat.st_mtime_ns, digest]
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.known), encoding="utf-8")
        except OSError:
            pass
        return digest


# --------------------------------------------------------------------------- what is published


def _plain(text: str) -> str:
    """Words written by someone else, without the control characters a terminal would obey."""
    return "".join(c for c in text if c.isprintable())


def published(repo: str, timeout: float = 10.0) -> dict[str, Any]:
    """The files and chat template of a Hugging Face repository today."""
    quoted = urllib.parse.quote(repo, safe="/")
    info = fetch_json(f"{HUB}/api/models/{quoted}", timeout)
    tree = _fetch_paged(f"{HUB}/api/models/{quoted}/tree/{info['sha']}?recursive=true&expand=true", timeout)
    files = {}
    for entry in tree:
        if entry.get("type") != "file" or not str(entry.get("path", "")).lower().endswith(".gguf"):
            continue
        commit = entry.get("lastCommit") or {}
        files[str(entry["path"])] = {
            "bytes": int(entry.get("size") or 0), "sha256": str((entry.get("lfs") or {}).get("oid") or ""),
            "when": str(commit.get("date") or ""), "title": _plain(str(commit.get("title") or ""))[:120],
        }
    base = (info.get("cardData") or {}).get("base_model")
    base = base[0] if isinstance(base, list) and base else base
    return {
        "files": files,
        "template": str((info.get("gguf") or {}).get("chat_template") or "")[:_MAX_TEMPLATE],
        "base": str(base) if base and re.fullmatch(r"[\w.-]+/[\w.-]+", str(base)) else "",
    }


def maker_template(base: str, timeout: float = 10.0) -> str:
    """The chat template of the model's maker, or "" when it cannot be read (gated models)."""
    root = f"{HUB}/{urllib.parse.quote(base, safe='/')}/resolve/main"
    for name in ("chat_template.jinja", "tokenizer_config.json"):
        try:
            with urllib.request.urlopen(_request(f"{root}/{name}"), timeout=timeout) as response:
                text = response.read(5_000_000).decode("utf-8", errors="replace")
            if name.endswith(".jinja"):
                return text[:_MAX_TEMPLATE]
            template = json.loads(text).get("chat_template")
            if isinstance(template, list):  # Several named templates, one of them for tools.
                template = "\n".join(str(t.get("template", "")) for t in template)
            return str(template or "")[:_MAX_TEMPLATE]
        except (OSError, ValueError, AttributeError):
            continue
    return ""


def ollama_published(name: str, tag: str, timeout: float = 10.0) -> list[str]:
    """Layer checksums the Ollama library serves today for this model."""
    url = f"{OLLAMA_REGISTRY}/v2/{urllib.parse.quote(name, safe='/')}/manifests/{urllib.parse.quote(tag)}"
    request = urllib.request.Request(url, headers={"Accept": "application/vnd.docker.distribution.manifest.v2+json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        manifest = json.load(response)
    return [str(layer["digest"]).removeprefix("sha256:") for layer in manifest["layers"]]


def _part_names(file: str, count: int) -> list[str]:
    shard = _SHARD.match(Path(file).name)
    if not shard:
        return [file]
    stem = file.rsplit("-", 3)[0]
    return [f"{stem}-{i:05d}-of-{shard.group(3)}.gguf" for i in range(1, int(shard.group(3)) + 1)][:count]


def _published_file(files: dict[str, dict[str, Any]], name: str, digest: str, size: int) -> dict[str, Any] | None:
    """The published file that ``name`` stands for: publishers move and rename files."""
    base = name.rsplit("/", 1)[-1].lower()
    for match in (
        lambda path, _: path == name,
        lambda path, _: path.lower() == name.lower(),
        lambda _, item: bool(digest) and item["sha256"] == digest,
        lambda path, _: path.rsplit("/", 1)[-1].lower() == base,
        lambda _, item: item["bytes"] == size,
    ):
        for path, item in files.items():
            if match(path, item):
                return {**item, "path": path}
    return None


# --------------------------------------------------------------------------- the check


def _finding(level: str, what: str, fix: str = "") -> dict[str, str]:
    return {"level": level, "what": what, "fix": fix}


def _published_after(item: dict[str, Any], saved: float) -> bool:
    """Whether the publisher changed this file after the copy on this PC was written."""
    try:
        return datetime.fromisoformat(item["when"].replace("Z", "+00:00")).timestamp() > saved
    except (KeyError, ValueError):
        return False


def _publisher_note(item: dict[str, Any]) -> str:
    said = f": \"{item['title']}\"" if item.get("title") else ""
    return f"{str(item.get('when') or '')[:10]}{said}"


def _again(model: ModelFile) -> str:
    """How to get the published file again, in the words of the program that holds it."""
    if model.app == "Ollama":
        return f"Run: ollama pull {'hf.co/' + model.repo + ':' + model.name.split(':')[-1] if model.repo else model.name}"
    link = f"{HUB}/{model.repo}/blob/main/{urllib.parse.quote(model.file or '')}"
    if model.app == "LM Studio":
        return f"Delete it in LM Studio, then download it again: {link}"
    return f'Run: hf download {model.repo} "{model.file}" --force-download'


def check(
    models: list[ModelFile], online: bool = True, deep: bool = False,
    progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Look at every model. ``deep`` reads each file whole to compare its content."""
    hashes = _Hashes()
    repos: dict[str, dict[str, Any] | str] = {}
    makers: dict[str, str] = {}
    total_bytes = sum(m.bytes for m in models)
    done = 0
    reached = failed = False
    entries: list[dict[str, Any]] = []
    checksums: dict[str, list[str]] = {}

    def advance(count: int, name: str) -> None:
        nonlocal done
        done += count
        if progress:
            progress(done, total_bytes, name)

    for model in models:
        findings: list[dict[str, str]] = []
        compared = False
        advance(0, model.name)
        local = read_local(model.paths[0])
        if "error" in local:
            findings.append(_finding("problem", "This is not a readable model file: it is damaged or unfinished.",
                                     "Download it again."))
            local = {"chat": False, "template": "", "cut": False, "parts": 0}
        if model.missing_parts or (local["parts"] > len(model.paths)):
            missing = model.missing_parts or local["parts"] - len(model.paths)
            findings.append(_finding("problem", f"{missing} of its parts are missing: it cannot load.", "Download the missing parts."))
        if local["cut"]:
            findings.append(_finding("problem", "The file is cut short: the download did not finish.", "Download it again."))

        digests: list[str] = []
        if deep:
            digests = [hashes.compute(path, lambda n: advance(n, model.name)) for path in model.paths]
        else:
            digests = [hashes.find(path) for path in model.paths]
            advance(model.bytes, model.name)
        first = digests[0] if digests else ""
        checksums.setdefault(first or f"{model.paths[0].name}:{model.bytes}", []).append(str(model.paths[0]))

        upstream: dict[str, Any] | None = None
        if online and model.repo:
            if model.repo not in repos:
                try:
                    repos[model.repo] = published(model.repo)
                    reached = True
                except urllib.error.HTTPError as exc:
                    repos[model.repo] = f"{model.repo} is not public on Hugging Face (HTTP {exc.code})."
                    reached = True
                except (OSError, ValueError, KeyError, TypeError):
                    repos[model.repo] = "Hugging Face could not be reached."
                    failed = True
            found = repos[model.repo]
            if isinstance(found, str):
                findings.append(_finding("unknown", found))
            else:
                upstream = found

        # ``verified``: the content is the published one. ``compared``: something could be compared.
        changed = verified = False
        if upstream and model.app == "Ollama":
            compared = True
            verified = first in {f["sha256"] for f in upstream["files"].values()}
            if first and not verified:
                changed = True
                findings.append(_finding("update", "The publisher changed this file since you pulled it.", _again(model)))
        elif upstream and model.file:
            sizes = [path.stat().st_size for path in model.paths]
            saved = max(path.stat().st_mtime for path in model.paths)
            now = [_published_file(upstream["files"], name, digest, size)
                   for name, digest, size in zip(_part_names(model.file, len(model.paths)), digests, sizes)]
            if any(item is None for item in now):
                later = sorted((i for i in upstream["files"].values() if _published_after(i, saved)), key=lambda i: i["when"])
                if later:  # Renamed or replaced: the date and the publisher's words are all that can be said.
                    changed = compared = True
                    findings.append(_finding(
                        "update", f"It is no longer published under this name, and the publisher changed files after your download "
                        f"({_publisher_note(later[-1])}).", f"Look for its new version: {HUB}/{model.repo}/tree/main"))
                else:
                    findings.append(_finding("unknown", f"{model.file} is not published in {model.repo}."))
            else:
                items = [item for item in now if item]
                size_differs = any(item["bytes"] != size for item, size in zip(items, sizes))
                content_differs = any(d and item["sha256"] and d != item["sha256"] for d, item in zip(digests, items))
                compared = True
                if size_differs or content_differs:
                    changed = True
                    newer = [item for item in items if _published_after(item, saved)]
                    if newer:
                        findings.append(_finding(
                            "update", f"A corrected version was published after your download ({_publisher_note(newer[-1])}).",
                            _again(model)))
                    elif any(size < item["bytes"] for item, size in zip(items, sizes)):
                        findings.append(_finding(
                            "problem", "It is smaller than the published file: the download did not finish.", _again(model)))
                    else:
                        findings.append(_finding(
                            "unknown", "It is not the published file, which has not changed since your download: "
                            "your copy was modified or comes from somewhere else.", _again(model)))
                else:
                    verified = all(d and d == item["sha256"] for d, item in zip(digests, items))
                    if not verified:
                        findings.append(_finding("info", "Same size as the published file. A deep check compares the content."))
                if items[0]["path"].lower() != model.file.lower():
                    findings.append(_finding("info", f"It is now published as {items[0]['path']}."))

        if local["chat"]:
            template = local["template"].strip()
            if not template:
                findings.append(_finding("problem", "It has no chat template: the app has to guess how to talk to it.",
                                         "Prefer a file from the model's maker or a well-known converter."))
            elif upstream:
                if upstream["template"] and upstream["template"].strip() != template and not verified and not changed:
                    findings.append(_finding("update", "The publisher's chat template differs from the one in your file.", _again(model)))
                if upstream["base"] and not template_capabilities(template)["supports_tools"]:
                    if upstream["base"] not in makers:
                        makers[upstream["base"]] = maker_template(upstream["base"])
                    if template_capabilities(makers[upstream["base"]] or None)["supports_tools"]:
                        findings.append(_finding(
                            "problem", f"Tool calls will not work: the maker's template ({upstream['base']}) handles them, this file's does not.",
                            "Use a file whose template handles tools, or give your app the maker's template."))

        if model.ollama and online:
            try:
                latest_layers = ollama_published(model.ollama[1], model.ollama[2])
                reached, compared = True, True
                if set(latest_layers) != set(model.digests):
                    findings.append(_finding("update", "The Ollama library has a newer version of this model.",
                                             f"Run: ollama pull {model.name}"))
            except (OSError, ValueError, KeyError, TypeError):
                findings.append(_finding("unknown", "The Ollama library could not be asked about this model."))

        if not compared and not any(f["level"] == "unknown" for f in findings):
            why = ("checked offline" if not online
                   else "where it was downloaded from is not known" if not (model.repo or model.ollama)
                   else "it could not be read on Hugging Face")
            findings.append(_finding("unknown", f"Not compared with the published file: {why}."))
        levels = {f["level"] for f in findings}
        state = next((level for level in ("problem", "update", "unknown") if level in levels), "ok")
        entries.append({
            "name": model.name, "app": model.app, "repo": model.repo, "file": model.file, "path": str(model.paths[0]),
            "gib": round(model.bytes / 1024**3, 2), "state": state, "findings": findings,
        })

    duplicates = [paths for paths in checksums.values() if len(paths) > 1]
    by_path = {e["path"]: e for e in entries}
    wasted = 0.0
    for paths in duplicates:
        wasted += by_path[paths[0]]["gib"] * (len(paths) - 1)
    order = {"problem": 0, "update": 1, "unknown": 2, "ok": 3}
    entries.sort(key=lambda e: (order[e["state"]], e["name"].lower()))
    return {
        "date": date.today().isoformat(), "online": online and (reached or not failed), "deep": deep, "models": entries,
        "counts": {state: sum(e["state"] == state for e in entries) for state in order},
        "total_gib": round(sum(e["gib"] for e in entries), 2), "duplicates": duplicates, "reclaimable_gib": round(wasted, 2),
    }


class HealthJob:
    """The check run in the background for the dashboard: start it, then ask where it is."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state: dict[str, Any] = {"state": "idle"}

    def status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def start(self, deep: bool = False) -> dict[str, Any]:
        with self._lock:
            if self._state["state"] != "running":
                self._state = {"state": "running", "deep": deep, "done": 0, "total": 0, "name": ""}
                threading.Thread(target=self._run, args=(deep,), daemon=True).start()
            return dict(self._state)

    def _progress(self, done: int, total: int, name: str) -> None:
        with self._lock:
            self._state.update(done=done, total=total, name=name)

    def _run(self, deep: bool) -> None:
        try:
            state: dict[str, Any] = {"state": "done", "result": check(discover(), deep=deep, progress=self._progress)}
        except Exception as exc:  # Shown on the page: a thread has nowhere else to say it.
            state = {"state": "failed", "error": str(exc)}
        with self._lock:
            self._state = state
