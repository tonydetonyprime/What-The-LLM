"""Look at a folder before indexing it for "chat with your documents": nothing is sent or changed.

What it can say from the files alone: types, PDFs that are only pictures, duplicates, language,
size in tokens, chunks, index size and questions to try. Indexing time needs a running
embedding server: it is measured on a sample, never guessed.
"""

from __future__ import annotations

import hashlib
import os
import re
import time
import zipfile
import zlib
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from . import language
from .agent_check import _request
from .planner import EMBEDDERS

CHUNK_TOKENS = 512  # A common starting point; the test questions say whether it suits these files.
OVERLAP_TOKENS = 64
MAX_FILES = 20_000
_PLAIN = {".txt", ".md", ".markdown", ".rst", ".csv", ".tsv", ".json", ".yaml", ".yml", ".html", ".htm", ".xml", ".log", ".tex",
          ".py", ".js", ".ts", ".java", ".c", ".h", ".cpp", ".cs", ".go", ".rs", ".php", ".rb", ".sql", ".sh", ".ps1"}
_ZIPPED = {".docx": r"word/(document|footnotes)\.xml", ".pptx": r"ppt/slides/slide\d+\.xml", ".xlsx": r"xl/sharedStrings\.xml",
           ".odt": r"content\.xml", ".odp": r"content\.xml", ".ods": r"content\.xml", ".epub": r".*\.x?html?"}
_PROSE = {".txt", ".md", ".markdown", ".rst", ".html", ".htm", ".docx", ".odt", ".epub", ".tex"}
_SKIP_DIRS = {"node_modules", "__pycache__", "venv", ".venv", "$RECYCLE.BIN", "System Volume Information"}
_STOPWORDS = {
    "en": "the and of to is in that for with this are was be it not",
    "fr": "le la les et des est que pour dans une un du qui pas au",
    "es": "el los que y en para una por con del las es no un se",
    "de": "der die und das ist nicht mit ein den zu von für auf im",
    "it": "il che di per una sono della non gli nel con un è le",
    "pt": "que não uma para com os dos em do da um é por se",
    "nl": "de het een van en dat niet voor met is op zijn te",
    "pl": "w nie się na że do jest to z i jak ale czy po",
}


def walk(folder: Path) -> Iterator[Path]:
    count = 0
    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS and not d.startswith(".")]
        for name in files:
            if name.startswith((".", "~$")):
                continue
            count += 1
            if count > MAX_FILES:
                return
            yield Path(root) / name


def _untag(xml: str) -> str:
    text = re.sub(r"<[^>]+>", " ", re.sub(r"</(w:p|a:p|text:p|p|si|div|h\d)>", "\n", xml))
    return re.sub(r"\s*\n\s*", "\n", re.sub(r"[ \t\r]+", " ", text)).strip()


def pdf_text(data: bytes) -> tuple[int, str, int]:
    """``(pages, text that could be read, characters drawn)`` of a PDF, without a PDF library.

    The count of characters drawn says whether there is a text layer even when the font
    encoding makes the letters unreadable.
    """
    parts = [data]
    for found in re.finditer(rb"stream\r?\n(.*?)endstream", data, re.DOTALL):
        try:
            parts.append(zlib.decompressobj().decompress(found.group(1), 4_000_000))
        except zlib.error:
            continue
    pages = sum(len(re.findall(rb"/Type\s*/Page(?![A-Za-z])", p)) for p in parts)
    words: list[str] = []
    drawn = 0
    for part in parts:
        for block in re.findall(rb"\bBT\b(.*?)\bET\b", part, re.DOTALL):
            if b"Tj" not in block and b"TJ" not in block:
                continue
            for literal in re.findall(rb"\(((?:\\.|[^\\)])*)\)", block):
                text = re.sub(rb"\\([nrtbf]|[0-7]{1,3})", b" ", literal).replace(b"\\", b"")
                drawn += len(text)
                words.append(text.decode("latin-1", "replace"))
            drawn += sum(len(h) // 4 for h in re.findall(rb"(?<!<)<([0-9A-Fa-f\s]+)>(?!>)", block))
            words.append(" ")
    return pages, "".join(words), drawn


def read_document(path: Path, limit: int = 20_000_000) -> tuple[str, str, int]:
    """``(state, text, characters)``; state is "text", "scanned", "locked", "unreadable" or "other"."""
    suffix = path.suffix.lower()
    try:
        if suffix in _PLAIN:
            data = path.read_bytes()[:limit]
            if b"\x00" in data[:4096]:
                return "unreadable", "", 0
            text = data.decode("utf-8", "replace")
            if suffix in (".html", ".htm", ".xml"):
                text = _untag(re.sub(r"(?is)<(script|style).*?</\1>", " ", text))
            return "text", text, len(text)
        if suffix in _ZIPPED:
            with zipfile.ZipFile(path) as archive:
                names = [n for n in archive.namelist() if re.fullmatch(_ZIPPED[suffix], n) and archive.getinfo(n).file_size < limit]
                text = "\n".join(_untag(archive.read(n).decode("utf-8", "replace")) for n in sorted(names))
            return "text", text, len(text)
        if suffix == ".pdf":
            if path.stat().st_size > 200_000_000:
                return "unreadable", "", 0
            data = path.read_bytes()
            if b"/Encrypt" in data[-4096:]:
                return "locked", "", 0
            pages, text, drawn = pdf_text(data)
            if drawn < 50 * max(1, pages):
                return "scanned", "", 0
            return "text", text, drawn
    except (OSError, zipfile.BadZipFile, KeyError, RuntimeError, MemoryError):
        return "unreadable", "", 0
    return "other", "", 0


def guess_language(text: str) -> str:
    """The language whose everyday words show up most, or "" when none stands out."""
    words = re.findall(r"[^\W\d_]+", text.lower())[:5000]
    if len(words) < 20:
        return ""
    counts = Counter(words)
    scores = {code: sum(counts[w] for w in common.split()) for code, common in _STOPWORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] >= 0.06 * len(words) else ""


def questions(headings: list[tuple[str, str]], count: int = 5) -> list[str]:
    """Questions to try, one per file first, built from the titles found in the documents."""
    by_file: dict[str, list[str]] = {}
    for file, title in headings:
        by_file.setdefault(file, []).append(title)
    picked: list[str] = []
    depth = 0
    while len(picked) < count and any(len(t) > depth for t in by_file.values()):
        for file, titles in by_file.items():
            if len(picked) < count and len(titles) > depth:
                picked.append(f"What does {file} say about \"{titles[depth]}\"?")
        depth += 1
    return picked


def _titles(text: str) -> list[str]:
    found = re.findall(r"^\s{0,3}#{1,3}\s+(.{4,80}?)\s*#*$", text, re.MULTILINE)
    if not found:
        found = [line.strip() for line in text.splitlines() if 8 <= len(line.strip()) <= 70 and line.strip()[0].isupper()
                 and not line.strip().endswith((".", ",", ";", ":", ")", "}"))]
    return list(dict.fromkeys(found))[:5]


def preflight(folder: Path, context: int = 8192) -> dict[str, Any]:
    if not folder.is_dir():
        raise ValueError(f"{folder} is not a folder.")
    types: Counter[str] = Counter()
    states: Counter[str] = Counter()
    languages: Counter[str] = Counter()
    seen: dict[str, str] = {}
    duplicates: list[tuple[str, str]] = []
    scanned: list[str] = []
    headings: list[tuple[str, str]] = []
    chunks_text: list[str] = []
    characters = bytes_total = 0
    for path in walk(folder):
        relative = str(path.relative_to(folder))
        types[path.suffix.lower() or "(none)"] += 1
        try:
            size = path.stat().st_size
            if size and size < 200_000_000:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if digest in seen:
                    duplicates.append((relative, seen[digest]))
                    continue
                seen[digest] = relative
        except OSError:
            states["unreadable"] += 1
            continue
        state, text, count = read_document(path)
        states[state] += 1
        if state == "scanned":
            scanned.append(relative)
        if state != "text" or not text.strip():
            continue
        characters += count
        bytes_total += size
        if code := guess_language(text):
            languages[code] += count
        if path.suffix.lower() in _PROSE:  # Questions are asked about documents, not about code or data.
            headings += [(path.name, title) for title in _titles(text)]
        if len(chunks_text) < 16:
            chunks_text.append(text[:CHUNK_TOKENS * 3])

    main = languages.most_common(1)[0][0] if languages else ""
    per_word = language.PUBLISHED.get(main or "en", (1.3,))[0]
    words = characters / 6  # About six characters a word, space included.
    tokens = int(words * per_word)
    chunks = -(-tokens // (CHUNK_TOKENS - OVERLAP_TOKENS)) if tokens else 0
    embedder = EMBEDDERS["en" if main == "en" else "multi"]
    index_mib = (chunks * (embedder["dim"] * 4) + characters * (1 + OVERLAP_TOKENS / CHUNK_TOKENS)) / 1024**2
    room = max(0, context - 2000)  # 1,000 tokens of instructions and 1,000 for the answer.
    return {
        "files": sum(types.values()), "types": dict(types.most_common()), "readable": states["text"],
        "scanned_pdfs": scanned, "locked": states["locked"], "unreadable": states["unreadable"], "other": states["other"],
        "duplicates": [{"file": a, "same_as": b} for a, b in duplicates],
        "language": main, "languages": {k: round(v / sum(languages.values()), 2) for k, v in languages.most_common()} if languages else {},
        "tokens": tokens, "chunks": chunks, "chunk_tokens": CHUNK_TOKENS, "overlap_tokens": OVERLAP_TOKENS,
        "context": context, "top_k": max(1, min(20, room // CHUNK_TOKENS)),
        "embedder": {"name": embedder["name"], "repo": embedder["repo"], "file": embedder["file"], "dim": embedder["dim"],
                     "download_mib": round(embedder["bytes"] / 1024**2)},
        "index_mib": round(index_mib, 1), "questions": questions(headings),
        "sample": chunks_text, "truncated": sum(types.values()) >= MAX_FILES,
    }


def measure_embedding(url: str, sample: list[str], chunks: int, timeout: float = 120.0) -> dict[str, float] | None:
    """Time the server on the sample and scale to all the chunks; None when it cannot be done."""
    if not sample:
        return None
    base = url.rstrip("/").removesuffix("/v1")
    try:
        _request(f"{base}/v1/embeddings", {"input": sample[:1], "model": "x"}, timeout)  # Loads the model first.
        start = time.perf_counter()
        _request(f"{base}/v1/embeddings", {"input": sample, "model": "x"}, timeout)
        seconds = time.perf_counter() - start
    except (OSError, ValueError):
        return None
    if seconds <= 0:
        return None
    rate = len(sample) / seconds
    return {"chunks_per_second": round(rate, 1), "seconds_for_all": round(chunks / rate)}
