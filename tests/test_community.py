"""Models shared through GitHub issues: parsing, checking and ranking data."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from local_ai_fit.hf_hub import HubError
from local_ai_fit.web import render_page

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("update_community", ROOT / "scripts" / "update_community.py")
community = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(community)


def _issue(number: int, repo: str, *, up: int = 0, down: int = 0, why: str = "Good at code.") -> dict[str, Any]:
    body = f"### Hugging Face repository\n\n{repo}\n\n### Good at\n\nCoding\n\n### Why try it\n\n{why}\n\n### Speed you measured\n\n_No response_\n"
    return {"number": number, "body": body, "user": {"login": "someone"}, "reactions": {"+1": up, "-1": down}, "created_at": "2026-12-27T00:00:00Z"}


def _inspect(reference: str) -> dict[str, Any]:
    if reference == "nobody/nothing":
        raise HubError("nobody/nothing was not found on Hugging Face.")
    return {"repo": reference, "name": reference.split("/")[1], "params_b": 8.0, "max_ctx": 32768, "min_gib": 4.2, "files": 3, "vision": False}


def test_form_answers_are_read_and_empty_ones_skipped() -> None:
    fields = community.parse_body(_issue(1, "org/model-GGUF")["body"])
    assert fields == {"repo": "org/model-GGUF", "good_at": "Coding", "why": "Good at code."}
    assert community.parse_body("Just a bug report") == {}


def test_only_real_models_are_listed_with_their_votes() -> None:
    issues = [
        _issue(3, "ORG/model-GGUF", up=9),  # A later duplicate is ignored.
        _issue(1, "org/model-GGUF", up=4, down=1, why="x " * 400),
        _issue(2, "nobody/nothing"),
        {"number": 4, "body": "The scan crashes"},
        {**_issue(5, "org/other-GGUF"), "pull_request": {}},
    ]
    models, rejected = community.build(issues, [], _inspect)
    assert [(m["repo"], m["up"], m["down"], m["issue"]) for m in models] == [("org/model-GGUF", 4, 1, 1)]
    assert len(models[0]["why"]) <= 280
    assert [issue["number"] for issue, _ in rejected] == [2]


def test_checked_models_are_not_read_again() -> None:
    listed, _ = community.build([_issue(1, "org/model-GGUF")], [], _inspect)

    def fail(reference: str) -> dict[str, Any]:
        raise AssertionError("already checked")

    again, rejected = community.build([_issue(1, "org/model-GGUF", up=2)], listed, fail)
    assert again[0]["up"] == 2 and not rejected


def test_page_has_the_community_button() -> None:
    page = render_page({"apps": [], "harnesses": [], "installedApp": "llama.cpp", "models": []})
    assert 'data-go="community"' in page and "issues/new?template=share-model.yml" in page
