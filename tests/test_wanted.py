"""A request counts as delivered only when closed with a link that can be checked."""

from __future__ import annotations

import sys
import urllib.parse
from pathlib import Path

from local_ai_fit import wanted

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import update_community  # noqa: E402


def issue(number, state="open", up=0, reason=None, title="[Wanted] Benchmarks"):
    return {"number": number, "title": title, "state": state, "state_reason": reason, "comments": 1, "user": {"login": "asker"},
            "reactions": {"+1": up},
            "body": "### What is wanted\n\nNumbers on an <RTX 4070>\n\n### How to check it is done\n\nA link to the report\n"}


COMMENTS = [{"body": "/pledge I will run it Sunday", "user": {"login": "helper"}},
            {"body": "/done https://github.com/a/b/pull/3", "user": {"login": "helper"}}]


def test_pledges_and_delivery_are_read_from_comments():
    entry = wanted.from_issue(issue(1, "closed"), COMMENTS)
    assert entry["state"] == "delivered" and entry["deliverable"].endswith("/pull/3")
    assert entry["pledges"] == [{"author": "helper", "text": "I will run it Sunday"}] and entry["what"] == "Numbers on an RTX 4070"
    assert wanted.from_issue(issue(2, "closed"), COMMENTS[:1])["state"] == "closed without a deliverable"
    assert wanted.from_issue(issue(3, "closed", reason="not_planned"), COMMENTS)["state"] == "closed without a deliverable"
    assert wanted.from_issue(issue(4, title="[Model] x"), COMMENTS) is None


def test_only_checkable_links_count():
    assert wanted.link("https://huggingface.co/a/b") and wanted.link("https://github.com/a/b/releases/tag/v1")
    for bad in ("http://github.com/a/b", "https://evil.example/x", "https://user:x@github.com/a/b", "javascript:alert(1)"):
        assert wanted.link(bad) == ""


def test_the_board_lists_open_requests_by_votes_first():
    board = update_community.build_wanted([issue(1, up=1), issue(2, up=5), issue(3, "closed")], lambda number: COMMENTS)
    assert [e["issue"] for e in board] == [2, 1, 3]


def test_asking_fills_in_the_form():
    url = wanted.ask_url("A French embedder test", "A table of results")
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
    assert query["template"] == ["wanted.yml"] and query["what"] == ["A French embedder test"] and query["done"] == ["A table of results"]
