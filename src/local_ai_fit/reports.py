"""What people measured, summed up per model and kind of computer.

Works only on cleaned setups (:func:`local_ai_fit.setups.clean_setup`) plus the date GitHub
gives each one. The rules below are our own and are shown to the people who read the result.
"""

from __future__ import annotations

import re
import statistics
from datetime import date
from typing import Any

from .quant import QUANTS

TIERS = ("borked", "bronze", "silver", "gold", "platinum")
TIER_RULES = {
    "platinum": "every tool check passed, 20 tokens a second or more on the graphics card",
    "gold": "every tool check passed, 8 tokens a second or more",
    "silver": "3 checks in 4 or better, 4 tokens a second or more (or speed not measured)",
    "bronze": "runs, but fails checks or writes under 4 tokens a second",
    "borked": "could not use tools at all",
}
HALF_LIFE_DAYS = 90  # A report counts half as much after three months.
OLD_RUNTIME_WEIGHT = 0.7  # Made with an older version of the program than others used.
_VRAM_CLASSES = ((4.5, "4 GB"), (7, "6 GB"), (9, "8 GB"), (13, "10 to 12 GB"), (17, "16 GB"), (25, "20 to 24 GB"))


def tool_verdict(setup: dict[str, Any]) -> str:
    """``broken``, ``native``, ``generic``, or ``works`` when the server does not say how."""
    if setup.get("passed", 0) == 0 or setup.get("tool_mode") == "broken":
        return "broken"
    return setup.get("tool_mode") or "works"


def tier(setup: dict[str, Any]) -> str:
    if tool_verdict(setup) == "broken":
        return "borked"
    share = setup["passed"] / max(1, setup["total"])
    speed = setup.get("tps")
    if share >= 1 and speed is not None and speed >= 20 and setup.get("uses_gpu"):
        return "platinum"
    if share >= 1 and speed is not None and speed >= 8:
        return "gold"
    if share >= 0.75 and (speed is None or speed >= 4):
        return "silver"
    return "bronze"


def hardware_class(setup: dict[str, Any]) -> str:
    """Computers that can be expected to behave alike."""
    name = str(setup.get("gpu") or "")
    if "apple" in name.lower():
        return f"Apple, {round(setup.get('ram_gib') or 0)} GB"
    vram = float(setup.get("vram_gib") or 0)
    if not setup.get("uses_gpu", True) or vram <= 0 or name == "CPU only":
        return "processor only"
    size = next((label for limit, label in _VRAM_CLASSES if vram <= limit), "32 GB or more")
    return f"{size} graphics card"


def class_of(hw: Any) -> str:
    """:func:`hardware_class` of a detected computer."""
    gpus = hw.gpus
    return hardware_class({
        "gpu": gpus[0].name if gpus else "CPU only", "uses_gpu": bool(gpus),
        "vram_gib": sum(g.vram_total_gib for g in gpus), "ram_gib": hw.ram.total_gib,
    })


def _version(runtime: str) -> tuple[int, ...]:
    return tuple(int(n) for n in re.findall(r"\d+", runtime.split(" ")[-1]))[:4] if runtime else ()


def _age_days(setup: dict[str, Any], today: date) -> int:
    text = str(setup.get("created_at") or setup.get("date") or "")[:10]
    try:
        return max(0, (today - date.fromisoformat(text)).days)
    except ValueError:
        return HALF_LIFE_DAYS  # Undated: trust it like a three-month-old report.


def weight(setup: dict[str, Any], today: date, newest: dict[str, tuple[int, ...]]) -> float:
    value = 0.5 ** (_age_days(setup, today) / HALF_LIFE_DAYS)
    version = _version(str(setup.get("runtime") or ""))
    if version and version < newest.get(setup["engine"], version):
        value *= OLD_RUNTIME_WEIGHT
    return value


def _weighted_median(pairs: list[tuple[float, float]]) -> float:
    ordered = sorted(pairs)
    half, seen = sum(w for _, w in ordered) / 2, 0.0
    for value, w in ordered:
        seen += w
        if seen >= half:
            return value
    return ordered[-1][0]


def regressions(setups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Where a newer version of the program does clearly worse than an older one, on the same file and kind of computer."""
    groups: dict[tuple[str, str, str, str], dict[tuple[int, ...], list[dict[str, Any]]]] = {}
    for s in setups:
        if version := _version(str(s.get("runtime") or "")):
            key = (s["repo"], s["file"], s["engine"], hardware_class(s))
            groups.setdefault(key, {}).setdefault(version, []).append(s)
    out = []
    for (repo, file, engine, kind), versions in groups.items():
        if len(versions) < 2:
            continue
        newest = max(versions)
        new = versions[newest]
        old = [s for version, group in versions.items() if version != newest for s in group]
        before = [s["tps"] for s in old if s.get("tps") and not s.get("tps_includes_prompt")]
        after = [s["tps"] for s in new if s.get("tps") and not s.get("tps_includes_prompt")]
        broke = all(tool_verdict(s) == "broken" for s in new) and any(tool_verdict(s) != "broken" for s in old)
        slower = bool(before and after) and statistics.median(after) <= 0.8 * statistics.median(before)
        if broke or slower:
            out.append({
                "repo": repo, "file": file, "engine": engine, "class": kind,
                "version": max(new, key=lambda s: str(s.get("date") or ""))["runtime"],
                "what": "tools" if broke else "speed",
                "before": statistics.median(before) if before else None,
                "after": statistics.median(after) if after else None,
                "n_before": len(old), "n_after": len(new),
            })
    return out


def news(
    summaries: list[dict[str, Any]],
    slower: list[dict[str, Any]],
    gpu: str,
    kind: str,
    followed: list[str] = (),  # type: ignore[assignment]
    since: str = "",
) -> list[dict[str, Any]]:
    """What changed for one computer: only what reports show, nothing general."""
    mine = [x for x in summaries if x["class"] == kind or any(g.lower() == gpu.lower() for g in x["gpus"])]
    keys = {model_key(name) for name in followed}
    out: list[dict[str, Any]] = []

    def rank(x: dict[str, Any]) -> tuple[int, float]:
        return TIERS.index(x["tier"]), x["tps"] or 0.0

    def say(x: dict[str, Any]) -> str:
        speed = f", {x['tps']:g} tok/s measured" if x["tps"] is not None else ""
        return f"{x['file'].rsplit('/', 1)[-1]} ({x['tier']}{speed}, n={x['n']})"

    used = [x for x in mine if model_key(x["repo"]) in keys]
    best = max(used, key=rank, default=None)
    for x in sorted(mine, key=rank, reverse=True):
        is_used = model_key(x["repo"]) in keys
        if best and not is_used and x["tier"] != "borked" and (
            TIERS.index(x["tier"]) > TIERS.index(best["tier"])
            or (x["tier"] == best["tier"] and x["tps"] and best["tps"] and x["tps"] >= 1.2 * best["tps"])
        ):
            out.append({"kind": "better", "repo": x["repo"], "text": f"Measured better than what you follow: {say(x)}, against {say(best)}."})
        elif since and x["latest"] > since:
            out.append({"kind": "report", "repo": x["repo"], "text": f"New report for computers like yours: {say(x)}."})
    for r in slower:
        if r["class"] != kind:
            continue
        name = r["file"].rsplit("/", 1)[-1]
        change = ("tool calling stopped working" if r["what"] == "tools"
                  else f"{r['after']:g} tok/s instead of {r['before']:g}")
        out.append({"kind": "slower", "repo": r["repo"],
                    "text": f"Reported with {r['version']}: {name} got worse, {change} (n={r['n_after']} against {r['n_before']})."})
    for x in used:
        if x["best_settings"]:
            settings = ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in x["best_settings"].items())
            out.append({"kind": "tuning", "repo": x["repo"],
                        "text": f"Fastest reported settings for {x['file'].rsplit('/', 1)[-1]} here: {settings} ({x['tps_max']:g} tok/s)."})
    return out


def model_key(name: str) -> str:
    """The same for one model whoever converted it: ``org/NVIDIA-Model-GGUF`` and ``model``."""
    stem = name.rsplit("/", 1)[-1].lower()
    stem = re.sub(r"(-\d{5}-of-\d{5})?\.gguf$", "", stem)
    stem = re.sub(r"[-_.](i?q\d\w*|bf16|f16)$", "", stem)
    stem = re.sub(r"[-_.]gguf$", "", stem)
    stem = re.sub(r"^(nvidia|google|meta|qwen|microsoft|mistralai)[-_](?=[a-z])", "", stem)
    return re.sub(r"[^a-z0-9]", "", stem)


def quant_of(file: str) -> str:
    found = re.search(r"(?i)[-_.](I?Q\d\w*|BF16|F16)(-\d{5}-of-\d{5})?\.gguf$", file)
    return found.group(1).upper() if found else ""


def agent_matrix(setups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per model and program: how tool calling went, and the least it was shown to work with."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for s in setups:
        groups.setdefault((s["repo"], s["engine"]), []).append(s)
    out = []
    for (repo, engine), group in sorted(groups.items()):
        latest = max(group, key=lambda s: str(s.get("created_at") or s.get("date") or ""))
        passed = [s for s in group if s["passed"] == s["total"] and tool_verdict(s) != "broken"]
        quants = {quant_of(s["file"]) for s in passed} & QUANTS.keys()
        out.append({
            "repo": repo, "model": model_key(repo), "engine": engine, "n": len(group),
            "verdict": tool_verdict(latest),  # The newest report wins: templates and programs get fixed.
            "min_context": min((s["settings"]["context"] for s in passed), default=None),
            "min_quant": min(quants, key=lambda q: QUANTS[q].bpw) if quants else None,
            "harnesses": {s["harness"]: tool_verdict(s) for s in group if s.get("harness")},
            "latest": str(latest.get("created_at") or latest.get("date") or "")[:10],
        })
    return out


_VERDICT_WORDS = {
    "native": "tool calling works, with the model's own format",
    "generic": "tool calling works through the program's generic format",
    "works": "tool calling works",
    "broken": "tool calling is broken",
}


def advice(matrix: list[dict[str, Any]], repo: str, engine: str, context: int) -> tuple[list[str], list[str]]:
    """``(warnings, notes)`` for settings about to be proposed, from what people reported."""
    warnings, notes = [], []
    wanted = model_key(repo)
    for row in matrix:
        if row["model"] != wanted or row["engine"] != engine:
            continue
        program = "LM Studio" if engine == "lmstudio" else "llama.cpp"
        line = f"Reported for {row['repo']} in {program}: {_VERDICT_WORDS[row['verdict']]} ({row['n']} report(s), last {row['latest']})"
        if row["verdict"] == "broken":
            warnings.append(line + ". Pick another model or program for agent work.")
            continue
        if row["min_context"]:
            line += f"; every check passed with {row['min_context']:,} tokens of context or more"
            if context < row["min_context"]:
                warnings.append(f"The context proposed here ({context:,}) is smaller than any that was shown to work ({row['min_context']:,}).")
        notes.append(line + ".")
    return warnings, notes


def summarize(setups: list[dict[str, Any]], today: date | None = None) -> list[dict[str, Any]]:
    """One line per (file, program, kind of computer), best tier first."""
    today = today or date.today()
    newest: dict[str, tuple[int, ...]] = {}
    for s in setups:
        newest[s["engine"]] = max(newest.get(s["engine"], ()), _version(str(s.get("runtime") or "")))
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for s in setups:
        groups.setdefault((s["repo"], s["file"], s["engine"], hardware_class(s)), []).append(s)

    out = []
    for (repo, file, engine, kind), group in groups.items():
        weights = [weight(s, today, newest) for s in group]
        level = _weighted_median([(TIERS.index(tier(s)), w) for s, w in zip(group, weights)])
        speeds = [(s["tps"], w) for s, w in zip(group, weights) if s.get("tps") and not s.get("tps_includes_prompt")]
        verdicts: dict[str, float] = {}
        for s, w in zip(group, weights):
            verdicts[tool_verdict(s)] = verdicts.get(tool_verdict(s), 0.0) + w
        working = [s for s in group if tool_verdict(s) != "broken"]
        timed = [s for s in working if s.get("tps") and not s.get("tps_includes_prompt")]
        fastest = max(timed, key=lambda s: s["tps"], default=None)
        out.append({
            "repo": repo, "file": file, "engine": engine, "class": kind, "n": len(group),
            "tier": TIERS[int(level)],
            "tps": _weighted_median(speeds) if speeds else None,
            "tps_min": min(v for v, _ in speeds) if speeds else None,
            "tps_max": max(v for v, _ in speeds) if speeds else None,
            "speed_reports": len(speeds),
            "tools": max(verdicts, key=verdicts.__getitem__),
            # What the successful reports used at least: a smaller context was never shown to work.
            "min_context": min((s["settings"]["context"] for s in working), default=None),
            "context": int(statistics.median(s["settings"]["context"] for s in group)),
            "harnesses": sorted({s["harness"] for s in group if s.get("harness")}),
            "gpus": sorted({s["gpu"] for s in group}),
            "latest": max(str(s.get("created_at") or s.get("date") or "")[:10] for s in group),
            "best_settings": fastest["settings"] if fastest else None,
        })
    out.sort(key=lambda x: (-TIERS.index(x["tier"]), -x["n"], -(x["tps"] or 0), x["file"]))
    return out
