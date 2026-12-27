"""Health check of the model files already on this PC.

For each model: was a corrected version published since it was downloaded, will tool calls
work with its chat template, is the file cut short or missing a part, and is it stored twice.
It reads the files and, unless offline, asks Hugging Face and the Ollama library about the
repositories they came from. The check changes and deletes nothing.

:func:`update` is the only part that writes, and only when asked to: it downloads the corrected
file next to the old one, compares its checksum with the published one, then swaps them.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

from .config import get_config_dir, load_config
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
DAY = 24 * 3600.0
_NEW, _OLD = ".wtl-new", ".wtl-old"  # Neither ends in .gguf: no app takes them for models.
_SPARE = 1024**3  # Left free on the disk after an update
_TRIES = 8  # In a row without receiving anything: about four minutes of a dead connection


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
        return self.keep(path, file_hash(path, progress))

    def keep(self, path: Path, digest: str) -> str:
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
        "sha": str(info["sha"]), "files": files,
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


def _to_replace(model: ModelFile, upstream: dict[str, Any], digests: list[str]) -> list[tuple[Path, dict[str, Any]]]:
    """The parts whose published version can take the place of the copy on this PC.

    Empty when that would not be safe: Ollama and the Hugging Face cache keep files under their
    checksum, a link belongs to someone else, a file without a checksum cannot be verified, and
    a copy saved after the last publication may hold changes of your own.
    """
    if model.app == "Ollama" or not (model.repo and model.file) or model.missing_parts:
        return []
    names = _part_names(model.file, len(model.paths))
    saved = max(path.stat().st_mtime for path in model.paths)
    out = []
    for path, name, digest in zip(model.paths, names, digests):
        item = _published_file(upstream["files"], name, digest, -1)
        if (item is None or not _HEX64.fullmatch(item["sha256"]) or item["bytes"] <= 0 or path.is_symlink()
                or any(part.startswith("models--") for part in path.parts)
                or item["path"].rsplit("/", 1)[-1].lower() != path.name.lower()):
            return []
        if digest != item["sha256"]:
            out.append((path, item))
    newer = any(_published_after(item, saved) for _, item in out)
    return out if newer and len(names) == len(model.paths) else []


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
        replace_bytes = 0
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
                        replace_bytes = sum(item["bytes"] for _, item in _to_replace(model, upstream, digests))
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
            # What `wtl health --update` would download, or None when it cannot replace this one.
            "update_gib": round(replace_bytes / 1024**3, 2) if replace_bytes else None,
            "update_bytes": replace_bytes or None,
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


# --------------------------------------------------------------------------- the update


class Stopped(Exception):
    """The person asked to stop the download."""


def _in_use(path: Path) -> bool:
    """Whether a program holds the file: Windows then refuses to move it, even onto itself."""
    try:
        os.replace(path, path)
    except OSError:
        return True
    return False


def _download(url: str, target: Path, item: dict[str, Any], progress: Callable[[int], None], cancelled: threading.Event) -> None:
    """Write one published file, resuming when the connection drops, and compare its checksum."""
    size, digest, done, failures = item["bytes"], hashlib.sha256(), 0, 0
    with target.open("wb") as out:
        while done < size:
            block = b""
            try:
                with urllib.request.urlopen(_request(url, {"Range": f"bytes={done}-"} if done else None), timeout=30) as response:
                    if done and response.status != 206:  # It starts over: so do we.
                        progress(-done)
                        digest, done = hashlib.sha256(), 0
                        out.seek(0)
                        out.truncate()
                    while done < size:
                        if cancelled.is_set():
                            raise Stopped
                        block = response.read(min(1024**2, size - done))
                        if not block:
                            break
                        try:
                            out.write(block)
                        except OSError as exc:  # Not the network: trying again would not help.
                            raise ValueError(f"The new version could not be written: {exc.strerror or exc}.") from exc
                        digest.update(block)
                        done += len(block)
                        failures = 0
                        progress(len(block))
            except urllib.error.HTTPError as exc:
                if exc.code < 500 and exc.code != 429:
                    raise ValueError(f"Hugging Face refused the download (HTTP {exc.code}).") from exc
            except (OSError, http.client.HTTPException):
                pass  # A dropped connection: go on from where it was.
            if done < size:
                failures += 1
                if failures >= _TRIES:
                    raise ValueError("The connection was lost. Your copy was not touched: try again later.")
                if cancelled.wait(min(60, 2**failures)):
                    raise Stopped
    if digest.hexdigest() != item["sha256"]:
        raise ValueError("What was received is not the published file. Your copy was not touched.")


def _swap(pairs: list[tuple[Path, Path]]) -> None:
    """Put the new files in place of the old ones: all of them, or none."""
    if len(pairs) == 1:
        os.replace(pairs[0][1], pairs[0][0])
        return
    moved: list[tuple[Path, Path, Path]] = []
    try:
        for old, new in pairs:
            backup = old.with_name(old.name + _OLD)
            os.replace(old, backup)
            moved.append((old, new, backup))
            os.replace(new, old)
    except OSError:
        for old, new, backup in reversed(moved):
            if old.exists():
                os.replace(old, new)
            os.replace(backup, old)
        raise
    for _, _, backup in moved:
        backup.unlink(missing_ok=True)


def update(
    model: ModelFile, progress: Callable[[int, int], None] | None = None, cancelled: threading.Event | None = None,
) -> dict[str, Any]:
    """Replace a model by its corrected version. The old copy stays until the new one is verified."""
    cancelled = cancelled or threading.Event()
    hashes = _Hashes()
    if not model.repo:
        raise ValueError("Where this model was downloaded from is not known.")
    try:
        upstream = published(model.repo)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError("Hugging Face could not be reached. Nothing was changed.") from exc
    parts = _to_replace(model, upstream, [hashes.find(path) for path in model.paths])
    if not parts:
        raise ValueError(f"This one cannot be updated from here. {_again(model)}")
    busy = "A program is using this model. Eject it or close that app, then update again."
    if any(_in_use(path) for path, _ in parts):
        raise ValueError(busy)

    total, done = sum(item["bytes"] for _, item in parts), 0

    def advance(count: int) -> None:
        nonlocal done
        done += count
        if progress:
            progress(done, total)

    pairs = [(path, path.with_name(path.name + _NEW)) for path, _ in parts]
    keep = False
    try:
        # A finished download may wait for its turn: the model was in use when it ended.
        ready = {new for (_, new), (_, item) in zip(pairs, parts)
                 if new.is_file() and new.stat().st_size == item["bytes"] and file_hash(new) == item["sha256"]}
        needed = sum(item["bytes"] for (_, new), (_, item) in zip(pairs, parts) if new not in ready)
        for _, new in pairs:
            if new not in ready:
                new.unlink(missing_ok=True)
        free = shutil.disk_usage(pairs[0][0].parent).free
        if needed and free < needed + _SPARE:
            raise ValueError(f"The new version needs {(needed + _SPARE) / 1024**3:.1f} GiB free on the disk of this model, "
                             f"which has {free / 1024**3:.1f} GiB. Your copy is only replaced once the new one is complete.")
        advance(total - needed)
        for (_, new), (_, item) in zip(pairs, parts):
            if new not in ready:
                url = f"{HUB}/{urllib.parse.quote(model.repo, safe='/')}/resolve/{upstream['sha']}/{urllib.parse.quote(item['path'])}"
                _download(url, new, item, advance, cancelled)
        if parts[0][0] == model.paths[0]:
            local = read_local(pairs[0][1])
            if "error" in local or local["cut"]:
                raise ValueError("The published file itself is damaged. Your copy was not touched.")
        if cancelled.is_set():
            raise Stopped
        try:
            _swap(pairs)
        except PermissionError as exc:
            keep = True
            raise ValueError(f"The new version is downloaded. {busy} Nothing will be downloaded twice.") from exc
    finally:
        if not keep:
            for _, new in pairs:
                try:
                    new.unlink(missing_ok=True)
                except OSError:
                    pass
    for path, item in parts:
        hashes.keep(path, item["sha256"])
    return {"name": model.name, "path": str(model.paths[0]), "bytes": total, "repo": model.repo, "sha": upstream["sha"]}


# --------------------------------------------------------------------------- the last check, kept


def _saved_path() -> Path:
    return get_config_dir() / "health.json"


def _state_of(models: list[ModelFile]) -> str:
    """Changes as soon as a model is added, removed or replaced."""
    lines = []
    for path in sorted(path for model in models for path in model.paths):
        try:
            stat = path.stat()
        except OSError:
            continue
        lines.append(f"{path}|{stat.st_size}|{stat.st_mtime_ns}")
    return hashlib.sha256("\n".join(lines).encode("utf-8", "surrogatepass")).hexdigest()


def _saved() -> dict[str, Any]:
    try:
        saved = json.loads(_saved_path().read_text(encoding="utf-8"))
        saved["result"]["counts"]["update"], saved["result"]["models"], float(saved["at"])
        return saved
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def remember(models: list[ModelFile], result: dict[str, Any]) -> None:
    """Keep a check of every model, so that the next day's reminder needs no new one."""
    if not result["online"]:
        return
    try:
        _saved_path().parent.mkdir(parents=True, exist_ok=True)
        _saved_path().write_text(json.dumps({"at": time.time(), "files": _state_of(models), "result": result}), encoding="utf-8")
    except OSError:
        pass


def recent(models: list[ModelFile]) -> dict[str, Any] | None:
    """The kept check, when it is of today and of these very files."""
    saved = _saved()
    if saved and 0 <= time.time() - saved["at"] < DAY and saved.get("files") == _state_of(models):
        return saved
    return None


def reminder() -> str:
    """One line for the terminal, from the last check: nothing is read or asked again."""
    saved = _saved()
    names = [m["name"] for m in saved.get("result", {}).get("models", [])
             if m.get("state") == "update" and Path(m["path"]).is_file() and Path(m["path"]).stat().st_mtime < saved["at"]]
    if not names:
        return ""
    return f"{len(names)} of your downloaded models {'has' if len(names) == 1 else 'have'} a newer version: wtl health"


class HealthJob:
    """The check and the updates, run in the background for the dashboard."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state: dict[str, Any] = {"state": "idle"}
        self._update: dict[str, Any] = {"state": "idle"}
        self._cancelled = threading.Event()
        self._thread: threading.Thread | None = None

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {**self._state, "update": dict(self._update)}

    def start(self, deep: bool = False, daily: bool = False) -> dict[str, Any]:
        """``daily``: only when the last check is older than a day or the files changed."""
        with self._lock:
            cfg = load_config()  # Turning off the automatic list update turns this off too.
            if not daily or (cfg.auto_check_models and cfg.auto_sync_hf):
                self._launch(deep, daily)
        return self.status()

    def _launch(self, deep: bool = False, daily: bool = False) -> None:
        """Start a check unless one is under way. The lock is held by the caller."""
        if self._state["state"] != "running":
            self._state = {"state": "running", "deep": deep, "done": 0, "total": 0, "name": ""}
            threading.Thread(target=self._run, args=(deep, daily), daemon=True).start()

    def _progress(self, done: int, total: int, name: str) -> None:
        with self._lock:
            self._state.update(done=done, total=total, name=name)

    def _run(self, deep: bool, daily: bool = False) -> None:
        try:
            models = discover()
            kept = recent(models) if daily else None
            if kept:
                state: dict[str, Any] = {"state": "done", "at": kept["at"], "result": kept["result"]}
            else:
                state = {"state": "done", "at": time.time(), "result": check(models, deep=deep, progress=self._progress)}
                remember(models, state["result"])
        except Exception as exc:  # Shown on the page: a thread has nowhere else to say it.
            state = {"state": "failed", "error": str(exc)}
        with self._lock:
            self._state = state

    def update(self, path: str) -> dict[str, Any]:
        """Replace the model at ``path`` by its corrected version. Only a model found here can be named."""
        with self._lock:
            if self._update["state"] == "running":
                raise ValueError("Another model is being updated: wait for it, or stop it.")
            if self._state["state"] == "running":
                raise ValueError("Your models are being checked: wait for the end.")
            self._cancelled = threading.Event()
            self._update = {"state": "running", "path": path, "done": 0, "total": 0}
            self._thread = threading.Thread(target=self._run_update, args=(path, self._cancelled), daemon=True)
            self._thread.start()
        return self.status()

    def stop_update(self) -> dict[str, Any]:
        self._cancelled.set()
        return self.status()

    def close(self, timeout: float = 10.0) -> None:
        """The dashboard is shutting down: a half-written download is removed."""
        if self._thread is not None and self._thread.is_alive():
            self._cancelled.set()
            self._thread.join(timeout)

    def _downloaded(self, done: int, total: int) -> None:
        with self._lock:
            self._update.update(done=done, total=total)

    def _run_update(self, path: str, cancelled: threading.Event) -> None:
        try:
            model = next((m for m in discover() if str(m.paths[0]) == path), None)
            if model is None:
                raise ValueError("This model is no longer on this PC. Check again.")
            state: dict[str, Any] = {"state": "done", "path": path, "result": update(model, self._downloaded, cancelled)}
        except Stopped:
            state = {"state": "stopped", "path": path}
        except Exception as exc:
            state = {"state": "failed", "path": path, "error": str(exc)}
        with self._lock:  # Both at once: whoever asks never sees the old result as the last word.
            self._update = state
            if state["state"] == "done":
                self._launch()
