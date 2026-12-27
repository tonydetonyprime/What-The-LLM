"""Models shared through GitHub issues: parsing, checking and ranking data."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest

from local_ai_fit.hf_hub import HubError
from local_ai_fit.web import render_page

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("update_community", ROOT / "scripts" / "update_community.py")
community = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(community)


def _issue(number: int, repo: str, *, up: int = 0, down: int = 0, why: str = "Good at code.") -> dict[str, Any]:
    body = f"### Hugging Face repository\n\n{repo}\n\n### Good at\n\nCoding\n\n### Why try it\n\n{why}\n\n### Speed you measured\n\n_No response_\n"
    return {"number": number, "body": body, "user": {"login": "someone"}, "reactions": {"+1": up, "-1": down}, "created_at": "2026-12-27T00:00:00Z"}


def _inspect(reference: str, choice: str = "") -> dict[str, Any]:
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

    def fail(reference: str, choice: str) -> dict[str, Any]:
        raise AssertionError("already checked")

    again, rejected = community.build([_issue(1, "org/model-GGUF", up=2)], listed, fail)
    assert again[0]["up"] == 2 and not rejected


def _hub(pipeline: str | None, *files: tuple[str, float], gated: bool = False):
    siblings = [{"rfilename": name, "size": int(gib * 1024**3)} for name, gib in files]
    return lambda repo: {"pipeline_tag": pipeline, "siblings": siblings, "gated": gated, "tags": ["license:apache-2.0"]}


def test_media_models_get_published_file_facts(monkeypatch) -> None:
    monkeypatch.setattr(community, "repository_info", _hub("text-to-video", ("a-Q4.gguf", 3.0), ("a-Q8.gguf", 6.0), ("vae.safetensors", 0.2)))
    video = community.inspect_repository("org/video-GGUF", "Chat")  # Hugging Face wins over the form.
    assert (video["kind"], video["size"], video["min_gib"], video["license"], video["params_b"]) == ("video", "smallest", 3.0, "apache-2.0", 0)

    monkeypatch.setattr(community, "repository_info", _hub("text-to-image", ("unet.safetensors", 12.0), ("vae.safetensors", 0.3), gated=True))
    image = community.inspect_repository("org/image", "Image generation")
    assert (image["kind"], image["size"], image["min_gib"], image["gated"]) == ("image", "largest", 12.0, True)

    monkeypatch.setattr(community, "repository_info", _hub(None, ("model.safetensors", 1.0)))
    assert community.inspect_repository("org/voice", "Speech and sound")["kind"] == "audio"

    monkeypatch.setattr(community, "repository_info", _hub("text-to-speech", ("README.md", 0.0)))
    with pytest.raises(HubError, match="no model file"):
        community.inspect_repository("org/empty", "Speech and sound")


def test_a_listed_model_keeps_its_section() -> None:
    def inspect(reference: str, choice: str) -> dict[str, Any]:
        return {**_inspect(reference), "kind": "audio", "size": "largest", "license": "mit", "gated": False}

    models, _ = community.build([_issue(1, "org/voice")], [], inspect)
    assert (models[0]["kind"], models[0]["license"]) == ("audio", "mit")


def test_page_has_the_community_sections() -> None:
    page = render_page({"apps": [], "harnesses": [], "installedApp": "llama.cpp", "models": []})
    assert all(f'data-v="{kind}"' in page for kind in ("vision", "image", "video", "audio", "search"))


def test_page_has_the_community_button() -> None:
    page = render_page({"apps": [], "harnesses": [], "installedApp": "llama.cpp", "models": []})
    assert 'data-go="community"' in page and "issues/new?template=share-model.yml" in page
