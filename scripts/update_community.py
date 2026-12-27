#!/usr/bin/env python3
"""Rebuild the community lists from what people share as GitHub issues.

``registry/community.json`` holds shared models, ``registry/setups.json`` tested setups and
``registry/traps.json`` how many people with each computer found each silent loss.
Every submission is checked against Hugging Face: a repository or file that does not
exist is left out, and a setup keeps only known, bounded values. Votes are the thumbs
up and down on the issue. Issue text is only ever read as data, never executed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.request
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from local_ai_fit.doctor import clean_trap  # noqa: E402
from local_ai_fit.language import clean_report as clean_words  # noqa: E402
from local_ai_fit import wanted  # noqa: E402
from local_ai_fit.blueprints import BUILTIN, clean_blueprint  # noqa: E402
from local_ai_fit.hf_hub import HUB, HubError, fetch_json, parse_repo_ref, resolve_hf_model  # noqa: E402
from local_ai_fit.provenance import badge  # noqa: E402
from local_ai_fit.reports import TIER_RULES, agent_matrix, hardware_class, regressions, summarize, tier  # noqa: E402
from local_ai_fit.setups import clean_setup  # noqa: E402

API = "https://api.github.com"
DEFAULT_REPO = "tonydetonyprime/What-The-LLM"
MARKER = "<!-- wtl-community-check -->"
GOOD_AT = (
    "Chat", "Coding", "Reasoning", "Translation", "Small and fast", "Vision",
    "Image to text", "Image generation", "Video", "Speech and sound", "Search and memory",
)
_KIND_OF_CHOICE = {
    "Vision": "vision", "Image to text": "vision", "Image generation": "image",
    "Video": "video", "Speech and sound": "audio", "Search and memory": "search",
}
# What Hugging Face says a model does wins over the choice made in the form.
_KIND_OF_PIPELINE = {
    "text-to-image": "image", "image-to-image": "image",
    "text-to-video": "video", "image-to-video": "video", "video-to-video": "video",
    "automatic-speech-recognition": "audio", "text-to-speech": "audio",
    "text-to-audio": "audio", "audio-to-audio": "audio",
    "feature-extraction": "search", "sentence-similarity": "search", "text-ranking": "search",
}
_WEIGHTS = (".gguf", ".safetensors", ".onnx", ".bin", ".pt", ".pth", ".ckpt")
_HEADINGS = {
    "Hugging Face repository": "repo",
    "Good at": "good_at",
    "Why try it": "why",
    "Your hardware": "hardware",
    "Speed you measured": "speed",
}
_CHECKED = ("asked", "repo", "name", "params_b", "max_ctx", "min_gib", "files", "vision")
_EXTRA = ("kind", "size", "license", "gated")  # Absent from entries listed before sections existed.


def parse_body(body: str) -> dict[str, str]:
    """Read the answers of the "Share a model" issue form."""
    fields: dict[str, str] = {}
    for block in re.split(r"^###[ \t]+", body or "", flags=re.MULTILINE)[1:]:
        heading, _, value = block.partition("\n")
        key, value = _HEADINGS.get(heading.strip()), value.strip()
        if key and value and value != "_No response_":
            fields.setdefault(key, value)
    return fields


def _clean(text: str, limit: int) -> str:
    text = " ".join("".join(c if c.isprintable() else " " for c in text).split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def repository_info(repo: str) -> dict[str, Any]:
    try:
        return fetch_json(f"{HUB}/api/models/{repo}?blobs=true", timeout=20)
    except (OSError, ValueError) as exc:
        raise HubError(f"{repo} was not found on Hugging Face, or Hugging Face is unreachable ({exc}).") from exc


def _media_facts(repo: str, info: dict[str, Any], kind: str) -> dict[str, Any]:
    """Published facts about an image, video, audio or search model. No memory claim is made."""
    weights = {
        str(f.get("rfilename", "")): int(f.get("size") or 0)
        for f in info.get("siblings") or []
        if str(f.get("rfilename", "")).lower().endswith(_WEIGHTS)
    }
    if not weights:
        raise HubError(f"{repo} publishes no model file.")
    gguf = [n for n, size in weights.items() if n.lower().endswith(".gguf") and size]
    # GGUF files are usually versions of one model: the smallest counts. Otherwise the biggest file is the model.
    size_bytes = min((weights[n] for n in gguf), default=0) or max(weights.values())
    return {
        "repo": repo,
        "name": repo.split("/")[-1],
        "params_b": 0,
        "max_ctx": 0,
        "min_gib": round(size_bytes / 1024**3, 2),
        "files": len(weights),
        "vision": False,
        "kind": kind,
        "size": "smallest" if gguf else "largest",
    }


def inspect_repository(reference: str, choice: str = "") -> dict[str, Any]:
    """The facts Hugging Face publishes about a shared model."""
    ref = parse_repo_ref(reference)
    if ref is None:
        raise HubError(f"'{reference}' is not a Hugging Face repository (expected org/name).")
    info = repository_info(ref.repo_id)
    tags = [t for t in info.get("tags") or [] if str(t).startswith("license:")]
    shared = {"license": tags[0].split(":", 1)[1] if tags else "", "gated": bool(info.get("gated"))}
    pipeline = info.get("pipeline_tag")
    kind = _KIND_OF_PIPELINE.get(pipeline) or (_KIND_OF_CHOICE.get(choice) if not pipeline else None)
    if kind and kind != "vision":
        return {**_media_facts(ref.repo_id, info, kind), **shared}
    spec = resolve_hf_model(ref)
    if not spec.files or not spec.hf_gguf_repo:
        raise HubError(f"{ref.repo_id} has no GGUF file to run locally.")
    return {
        "repo": spec.hf_gguf_repo,
        "name": spec.name,
        "params_b": round(spec.params_b, 2),
        "max_ctx": spec.max_ctx,
        "min_gib": round(min(f["size_gib"] for f in spec.files), 2),
        "files": len(spec.files),
        "vision": spec.mmproj_gib > 0,
        "kind": "vision" if _KIND_OF_CHOICE.get(choice) == "vision" else "text",
        "size": "smallest",
        **shared,
    }


def build(
    issues: list[dict[str, Any]],
    previous: list[dict[str, Any]],
    inspect: Callable[[str, str], dict[str, Any]] = inspect_repository,
) -> tuple[list[dict[str, Any]], list[tuple[dict[str, Any], str]]]:
    """Turn issues into ``(listed models, [(issue, why it was left out)])``."""
    known = {m["asked"].lower(): m for m in previous}
    models: dict[str, dict[str, Any]] = {}
    rejected: list[tuple[dict[str, Any], str]] = []
    # Oldest first: the first person to share a repository keeps the entry and its votes.
    for issue in sorted(issues, key=lambda i: i["number"]):
        if "pull_request" in issue:
            continue
        fields = parse_body(issue.get("body") or "")
        asked = _clean(fields.get("repo", ""), 200)
        if not asked:
            continue
        good_at = fields.get("good_at", "")
        good_at = good_at if good_at in GOOD_AT else "Chat"
        entry = known.get(asked.lower())  # Already checked: no need to read the files again.
        if entry is None:
            try:
                entry = {"asked": asked, **inspect(asked, good_at)}
            except Exception as exc:  # One broken submission must not block the others.
                rejected.append((issue, str(exc)))
                continue
        key = entry["repo"].lower()
        if key in models:
            continue
        reactions = issue.get("reactions") or {}
        models[key] = {
            **{name: entry[name] for name in _CHECKED},
            **{name: entry[name] for name in _EXTRA if name in entry},
            "provenance": badge(entry["repo"], entry.get("license"), entry.get("gated")),
            "good_at": good_at,
            "why": _clean(fields.get("why", ""), 280),
            "hardware": _clean(fields.get("hardware", ""), 60),
            "speed": _clean(fields.get("speed", ""), 60),
            "author": str((issue.get("user") or {}).get("login") or ""),
            "issue": int(issue["number"]),
            "created_at": str(issue.get("created_at") or ""),
            "up": int(reactions.get("+1") or 0),
            "down": int(reactions.get("-1") or 0),
        }
    return list(models.values()), rejected


def parse_setup(body: str) -> dict[str, Any] | None:
    """The setup in a "Share a tested setup" issue; None for any other issue."""
    match = re.search(r"^###[ \t]+Setup[ \t]*\r?\n\s*```(?:json)?[ \t]*\r?\n(.*?)^```", body or "", flags=re.MULTILINE | re.DOTALL)
    if not match:
        return None
    if len(match.group(1)) > 5000:
        raise ValueError("The setup is too long.")
    return clean_setup(json.loads(match.group(1)))


def published_files(repo: str) -> set[str]:
    ref = parse_repo_ref(repo)
    if ref is None:
        raise HubError(f"'{repo}' is not a Hugging Face repository.")
    return {str(f["file"]) for f in resolve_hf_model(ref).files}


def build_setups(
    issues: list[dict[str, Any]],
    previous: list[dict[str, Any]],
    files_of: Callable[[str], set[str]] = published_files,
) -> tuple[list[dict[str, Any]], list[tuple[dict[str, Any], str]]]:
    """Turn issues into ``(listed setups, [(issue, why it was left out)])``."""
    checked = {(s["repo"], s["file"]) for s in previous}  # Already seen on Hugging Face.
    setups: dict[tuple[str, ...], dict[str, Any]] = {}
    rejected: list[tuple[dict[str, Any], str]] = []
    # Oldest first: a newer report of the same person, card, file and engine replaces theirs.
    for issue in sorted(issues, key=lambda i: i["number"]):
        if "pull_request" in issue:
            continue
        try:
            setup = parse_setup(issue.get("body") or "")
            if setup is None:
                continue
            if (setup["repo"], setup["file"]) not in checked:
                if setup["file"] not in files_of(setup["repo"]):
                    raise HubError(f"{setup['repo']} does not publish {setup['file']}.")
        except Exception as exc:  # One broken submission must not block the others.
            rejected.append((issue, str(exc)))
            continue
        author = str((issue.get("user") or {}).get("login") or "")
        reactions = issue.get("reactions") or {}
        setups[(author, setup["gpu"], setup["repo"], setup["file"], setup["engine"])] = {
            **setup,
            "author": author,
            "issue": int(issue["number"]),
            "created_at": str(issue.get("created_at") or ""),
            "up": int(reactions.get("+1") or 0),
            "down": int(reactions.get("-1") or 0),
        }
    return list(setups.values()), rejected


def parse_traps(body: str) -> dict[str, Any] | None:
    """The report in a "Share what the doctor found" issue; None for any other issue."""
    match = re.search(r"^###[ \t]+Traps report[ \t]*\r?\n\s*```(?:json)?[ \t]*\r?\n(.*?)^```", body or "", flags=re.MULTILINE | re.DOTALL)
    if not match:
        return None
    if len(match.group(1)) > 2000:
        raise ValueError("The report is too long.")
    return clean_trap(json.loads(match.group(1)))


def build_traps(issues: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[tuple[dict[str, Any], str]]]:
    """Turn issues into ``(counts per computer and system, [(issue, why it was left out)])``."""
    latest: dict[tuple[str, str, str], dict[str, Any]] = {}  # One report per person and computer: the newest.
    rejected: list[tuple[dict[str, Any], str]] = []
    for issue in sorted(issues, key=lambda i: i["number"]):
        if "pull_request" in issue:
            continue
        try:
            report = parse_traps(issue.get("body") or "")
        except Exception as exc:  # One broken submission must not block the others.
            rejected.append((issue, str(exc)))
            continue
        if report is None:
            continue
        author = str((issue.get("user") or {}).get("login") or "")
        latest[(author, report["board"].lower(), report["os"])] = report
    boards: dict[tuple[str, str], dict[str, Any]] = {}
    for (_, board, system), report in latest.items():
        entry = boards.setdefault((board, system), {"board": report["board"], "os": system, "people": 0, "losses": {}})
        entry["people"] += 1
        for loss in report["losses"]:
            entry["losses"][loss] = entry["losses"].get(loss, 0) + 1
    return sorted(boards.values(), key=lambda b: (-b["people"], b["board"].lower(), b["os"])), rejected


def parse_report(body: str, heading: str, clean: Callable[[Any], dict[str, Any]], limit: int = 4000) -> dict[str, Any] | None:
    """The JSON under ``### <heading>`` of an issue form; None for any other issue."""
    match = re.search(rf"^###[ \t]+{heading}[ \t]*\r?\n\s*```(?:json)?[ \t]*\r?\n(.*?)^```", body or "", flags=re.MULTILINE | re.DOTALL)
    if not match:
        return None
    if len(match.group(1)) > limit:
        raise ValueError("The report is too long.")
    return clean(json.loads(match.group(1)))


def latest_reports(
    issues: list[dict[str, Any]], heading: str, clean: Callable[[Any], dict[str, Any]], key: Callable[[dict[str, Any]], str],
) -> tuple[list[tuple[str, dict[str, Any], dict[str, Any]]], list[tuple[dict[str, Any], str]]]:
    """``([(author, report, issue)], rejected)``: the newest report of each person for each ``key``."""
    latest: dict[tuple[str, str], tuple[str, dict[str, Any], dict[str, Any]]] = {}
    rejected: list[tuple[dict[str, Any], str]] = []
    for issue in sorted(issues, key=lambda i: i["number"]):
        if "pull_request" in issue:
            continue
        try:
            report = parse_report(issue.get("body") or "", heading, clean)
        except Exception as exc:  # One broken submission must not block the others.
            rejected.append((issue, str(exc)))
            continue
        if report is None:
            continue
        author = str((issue.get("user") or {}).get("login") or "")
        latest[(author, key(report))] = (author, report, issue)
    return list(latest.values()), rejected


def build_words(issues: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[tuple[dict[str, Any], str]]]:
    """Per model: the median tokens per word of each language, and how many people counted."""
    reports, rejected = latest_reports(issues, "Words report", clean_words, lambda r: r["model"])
    models: dict[str, dict[str, list[float]]] = {}
    people: dict[str, int] = {}
    for _, report, _ in reports:
        people[report["model"]] = people.get(report["model"], 0) + 1
        for code, ratio in report["tokens_per_word"].items():
            models.setdefault(report["model"], {}).setdefault(code, []).append(ratio)
    return [{"model": model, "people": people[model],
             "tokens_per_word": {code: round(median(values), 2) for code, values in sorted(ratios.items())}}
            for model, ratios in sorted(models.items())], rejected


def build_blueprints(issues: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[tuple[dict[str, Any], str]]]:
    """Shared blueprints, one per name: the best voted, then the oldest, keeps the name."""
    reports, rejected = latest_reports(issues, "Blueprint", clean_blueprint, lambda r: r["name"])
    by_name: dict[str, dict[str, Any]] = {}
    for author, blueprint, issue in sorted(reports, key=lambda r: (-int((r[2].get("reactions") or {}).get("+1") or 0), r[2]["number"])):
        if blueprint["name"] in BUILTIN:
            rejected.append((issue, f"'{blueprint['name']}' is the name of a built-in blueprint."))
            continue
        reactions = issue.get("reactions") or {}
        by_name.setdefault(blueprint["name"], {"blueprint": blueprint, "author": author, "issue": int(issue["number"]),
                                               "up": int(reactions.get("+1") or 0), "down": int(reactions.get("-1") or 0)})
    return [by_name[name] for name in sorted(by_name)], rejected


def read_seeds(path: Path) -> list[dict[str, Any]]:
    """Setups the maintainers measured and committed themselves, checked like any other."""
    seeds = []
    for raw in _read(path, "setups"):
        try:
            seeds.append({**clean_setup(raw), "author": str(raw.get("author") or ""), "issue": 0,
                          "created_at": str(raw.get("date") or ""), "up": 0, "down": 0})
        except ValueError as exc:
            print(f"seed left out: {exc}")
    return seeds


def rate(setups: list[dict[str, Any]], maintainer: str) -> list[dict[str, Any]]:
    """Each setup with its tier, its kind of computer and who it comes from."""
    return [{**s, "tier": tier(s), "class": hardware_class(s), "maintainer": s["author"].lower() == maintainer.lower(),
             "provenance": badge(s["repo"])} for s in setups]


def _github(path: str, token: str | None, payload: dict[str, Any] | None = None) -> Any:
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "wtl-community"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    with urllib.request.urlopen(urllib.request.Request(API + path, data=data, headers=headers), timeout=20) as res:
        return json.load(res)


def build_wanted(issues: list[dict[str, Any]], comments: Callable[[int], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """The wanted board from every request issue, closed ones included."""
    entries = []
    for issue in issues:
        if not str(issue.get("title") or "").startswith("[Wanted]"):
            continue
        try:
            entry = wanted.from_issue(issue, comments(issue["number"]) if issue.get("comments") else [])
        except (ValueError, TypeError, KeyError):
            continue
        if entry:
            entries.append(entry)
    return wanted.order(entries)


def fetch_issues(repo: str, token: str | None, state: str = "open") -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    for page in range(1, 11):
        batch = _github(f"/repos/{repo}/issues?state={state}&per_page=100&page={page}", token)
        issues += batch
        if len(batch) < 100:
            break
    return issues


def _temporary(reason: str) -> bool:
    return any(s in reason for s in ("unreachable", "rate limit", "HTTP 5"))


def explain(repo: str, number: int, reason: str, token: str) -> None:
    """Tell the author, once, why their model is not listed."""
    path = f"/repos/{repo}/issues/{number}/comments"
    if any(MARKER in (c.get("body") or "") for c in _github(path + "?per_page=100", token)):
        return
    reason = reason.replace("@", "(at)")  # Never let submitted text mention people.
    _github(path, token, {"body": f"{MARKER}\nThis is not on the Community page: {reason}\n\nEdit the issue to have it checked again."})


def _write(path: Path, key: str, entries: list[dict[str, Any]], previous: list[dict[str, Any]], extra: dict[str, Any] | None = None) -> None:
    extra = extra or {}
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if entries == previous and path.exists() and all(old.get(k) == v for k, v in extra.items()):
        print(f"{path.name} unchanged")
        return
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    path.write_text(json.dumps({"updated_at_iso": now, key: entries, **extra}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(entries)} {key} written to {path}")


def _read(path: Path, key: str) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))[key] if path.exists() else []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Rebuild the community lists from GitHub issues.")
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY") or DEFAULT_REPO)
    parser.add_argument("--out", type=Path, default=ROOT / "registry" / "community.json")
    parser.add_argument("--setups-out", type=Path, default=ROOT / "registry" / "setups.json")
    parser.add_argument("--seeds", type=Path, default=ROOT / "registry" / "seed_setups.json")
    parser.add_argument("--traps-out", type=Path, default=ROOT / "registry" / "traps.json")
    parser.add_argument("--words-out", type=Path, default=ROOT / "registry" / "words.json")
    parser.add_argument("--blueprints-out", type=Path, default=ROOT / "registry" / "blueprints.json")
    parser.add_argument("--wanted-out", type=Path, default=ROOT / "registry" / "wanted.json")
    args = parser.parse_args(argv)
    token = os.environ.get("GITHUB_TOKEN")

    issues = fetch_issues(args.repo, token)
    previous, old_setups = _read(args.out, "models"), _read(args.setups_out, "setups")
    models, rejected = build(issues, previous)
    setups, bad_setups = build_setups(issues, old_setups)
    traps, bad_traps = build_traps(issues)
    words, bad_words = build_words(issues)
    shared, bad_blueprints = build_blueprints(issues)
    requests = build_wanted(fetch_issues(args.repo, token, "all"),
                            lambda number: _github(f"/repos/{args.repo}/issues/{number}/comments?per_page=100", token))
    for issue, reason in rejected + bad_setups + bad_traps + bad_words + bad_blueprints:
        print(f"#{issue['number']} left out: {reason}")
        if token and not _temporary(reason):
            explain(args.repo, issue["number"], reason, token)
    _write(args.out, "models", models, previous)
    _write(args.traps_out, "boards", traps, _read(args.traps_out, "boards"))
    _write(args.words_out, "models", words, _read(args.words_out, "models"))
    _write(args.blueprints_out, "blueprints", shared, _read(args.blueprints_out, "blueprints"))
    _write(args.wanted_out, "requests", requests, _read(args.wanted_out, "requests"))
    setups = rate(read_seeds(args.seeds) + setups, args.repo.split("/")[0])
    _write(args.setups_out, "setups", setups, old_setups, {
        "summaries": [{**x, "provenance": badge(x["repo"])} for x in summarize(setups)], "matrix": agent_matrix(setups), "regressions": regressions(setups), "rules": TIER_RULES,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
