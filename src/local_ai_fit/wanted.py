"""The wanted board: what people need, who pledged to help, and what was really delivered. No money.

A request is a GitHub issue. Anyone pledges with a comment starting with ``/pledge``; whoever
delivers answers ``/done <link>``. It counts as delivered only when the issue is closed and
such a link to GitHub or Hugging Face is there.
"""

from __future__ import annotations

import re
import urllib.parse
from typing import Any

from .setups import REPO_URL

STATES = ("open", "delivered", "closed without a deliverable")


def _text(value: Any, limit: int) -> str:
    return " ".join(str(value or "").replace("<", "").replace(">", "").split())[:limit]


def link(value: str) -> str:
    """The address when it points to something that can be checked, else ""."""
    text = value.strip()[:300]
    parts = urllib.parse.urlsplit(text)
    if parts.scheme != "https" or parts.hostname not in ("github.com", "huggingface.co") or parts.username or len(parts.path) < 2:
        return ""
    return text if re.fullmatch(r"https://[\w./#?=&%+-]+", text) else ""


def clean_entry(raw: Any) -> dict[str, Any]:
    """One request with only its known fields. Raises ``ValueError`` when it has no subject."""
    if not isinstance(raw, dict) or not _text(raw.get("what"), 300):
        raise ValueError("A request needs to say what is wanted.")
    pledges = [{"author": _text(p.get("author"), 40), "text": _text(p.get("text"), 200)}
               for p in raw.get("pledges") or [] if isinstance(p, dict) and _text(p.get("text"), 200)]
    state = raw.get("state") if raw.get("state") in STATES else "open"
    deliverable = link(str(raw.get("deliverable") or ""))
    if state == "delivered" and not deliverable:
        state = "closed without a deliverable"
    return {
        "issue": int(raw.get("issue") or 0), "author": _text(raw.get("author"), 40), "what": _text(raw.get("what"), 300),
        "done_when": _text(raw.get("done_when"), 300), "votes": max(0, int(raw.get("votes") or 0)),
        "pledges": pledges[:20], "state": state, "deliverable": deliverable,
        "url": f"{REPO_URL}/issues/{int(raw.get('issue') or 0)}",
    }


def from_issue(issue: dict[str, Any], comments: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The request in a GitHub issue made with the form; None for any other issue."""
    body = issue.get("body") or ""
    fields = dict(re.findall(r"^### (What is wanted|How to check it is done)[ \t]*\r?\n(.*?)(?=^### |\Z)", body, re.MULTILINE | re.DOTALL))
    if "pull_request" in issue or not str(issue.get("title") or "").startswith("[Wanted]") or "What is wanted" not in fields:
        return None
    pledges, delivered = [], ""
    for comment in comments:
        text = str(comment.get("body") or "").strip()
        who = (comment.get("user") or {}).get("login") or ""
        if text.startswith("/pledge "):
            pledges.append({"author": who, "text": text[len("/pledge "):].splitlines()[0]})
        elif text.startswith("/done "):
            delivered = link(text.split()[1]) or delivered
    state = "open"
    if issue.get("state") == "closed":
        state = "delivered" if delivered and issue.get("state_reason") != "not_planned" else "closed without a deliverable"
    return clean_entry({
        "issue": issue["number"], "author": (issue.get("user") or {}).get("login"), "what": fields["What is wanted"],
        "done_when": fields.get("How to check it is done", ""), "votes": (issue.get("reactions") or {}).get("+1") or 0,
        "pledges": pledges, "state": state, "deliverable": delivered,
    })


def ask_url(what: str, done_when: str = "") -> str:
    query = {"template": "wanted.yml", "title": f"[Wanted] {_text(what, 80)}", "what": _text(what, 300), "done": _text(done_when, 300)}
    return f"{REPO_URL}/issues/new?{urllib.parse.urlencode(query)}"


def order(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Open requests first, by votes then pledges; then the delivered ones."""
    return sorted(entries, key=lambda e: (STATES.index(e["state"]), -e["votes"], -len(e["pledges"]), -e["issue"]))
