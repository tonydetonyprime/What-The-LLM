"""The weekly page: what people reported, what got worse and what is new, from the registry files.

Written by ``scripts/build_site.py`` next to the dashboard. It says only what those files show.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from html import escape
from pathlib import Path
from typing import Any
from urllib.parse import quote

from local_ai_fit.provenance import badge, describe
from local_ai_fit.reports import regressions, summarize
from local_ai_fit.setups import clean_setup

ROOT = Path(__file__).resolve().parents[1]
DAYS = 7

_STYLE = """
:root { color-scheme: light dark; --bg: #fdf3f6; --text: #2b1a22; --dim: #7d5a68; --card: #fff; --link: #b3305f; }
@media (prefers-color-scheme: dark) { :root { --bg: #170c16; --text: #f6e9ee; --dim: #c3a2b1; --card: #24141f; --link: #ff9ab9; } }
body { margin: 0; background: var(--bg); color: var(--text); font: 16px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 40rem; margin: 0 auto; padding: 32px 18px 64px; }
h1 { margin: 0 0 4px; font-size: 1.7rem; }
h2 { margin: 32px 0 10px; font-size: 1.1rem; }
p { margin: 0; } a { color: var(--link); }
ul { list-style: none; margin: 0; padding: 0; }
li { background: var(--card); border-radius: 14px; padding: 12px 16px; margin-bottom: 8px; overflow-wrap: anywhere; }
.sub { display: block; color: var(--dim); font-size: .86rem; }
"""


def _load(name: str, key: str) -> list[dict[str, Any]]:
    try:
        entries = json.loads((ROOT / "registry" / name).read_text(encoding="utf-8"))[key]
    except (OSError, ValueError, KeyError, TypeError):
        return []
    return [e for e in entries if isinstance(e, dict)]


def _reports() -> list[dict[str, Any]]:
    out = []
    for raw in _load("setups.json", "setups") or _load("seed_setups.json", "setups"):
        try:
            out.append({**clean_setup(raw), "created_at": str(raw.get("created_at") or "")[:10]})
        except (ValueError, TypeError):
            continue
    return out


def _link(repo: str, label: str) -> str:
    return f'<a href="https://huggingface.co/{quote(repo)}" rel="noopener">{escape(label)}</a>'


def _item(title: str, *lines: str) -> str:
    return f"<li>{title}" + "".join(f'<span class="sub">{escape(line)}</span>' for line in lines if line) + "</li>"


def _section(title: str, items: list[str], empty: str) -> str:
    body = f"<ul>{''.join(items)}</ul>" if items else f"<p>{escape(empty)}</p>"
    return f"<h2>{escape(title)}</h2>{body}"


def render(today: date | None = None) -> str:
    today = today or date.today()
    since = (today - timedelta(days=DAYS)).isoformat()
    reports = _reports()

    fresh = [x for x in summarize(reports, today=today) if x["latest"] > since]
    def speed(x: dict[str, Any]) -> str:
        return "speed not measured" if x["tps"] is None else f"{x['tps']:g} tok/s measured"

    reported = [
        _item(
            f"{_link(x['repo'], x['file'].rsplit('/', 1)[-1])}: {escape(x['tier'].title())}",
            f"{x['class']}, {speed(x)}, n={x['n']}",
            describe(badge(x["repo"])),
        )
        for x in fresh[:25]
    ]
    worse = [
        _item(
            f"{_link(r['repo'], r['file'].rsplit('/', 1)[-1])} with {escape(r['version'])}",
            "Tool calling stopped working" if r["what"] == "tools" else f"{r['after']:g} tok/s instead of {r['before']:g}",
            f"{r['class']}, {r['n_after']} report(s) against {r['n_before']}",
        )
        for r in regressions(reports)
    ]
    shared = [
        _item(_link(m["repo"], str(m.get("name") or m["repo"])),
              "In the words of who shared it: " + str(m.get("why") or "no reason given")[:300], describe(badge(m["repo"])))
        for m in _load("community.json", "models")
        if m.get("repo") and str(m.get("created_at") or "")[:10] > since
    ]
    released = [
        _item(_link(m["hf_gguf_repo"], str(m.get("name") or m["id"])), describe(badge(m["hf_gguf_repo"])))
        for m in _load("models.json", "models")
        if m.get("hf_gguf_repo") and str(m.get("release_date") or "") >= today.isoformat()[:7]
    ][:12]
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>This week in What The LLM</title>
<style>{_STYLE}</style>
</head>
<body>
<main>
<h1>This week</h1>
<p>Local models, as of {today.isoformat()}. Speeds were measured on real PCs and sent by their owners; we do not verify them.</p>
<p><a href="./">Open What The LLM to see what runs on your card</a></p>
{_section("Reported this week", reported, "No new report this week. Run wtl verify on your PC to add one.")}
{_section("Got worse with a new version", worse, "No report shows a newer program doing worse.")}
{_section("Shared by people this week", shared, "Nothing was shared this week.")}
{_section("Released this month", released, "Nothing new in our list this month.")}
</main>
</body>
</html>
"""
