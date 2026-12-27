"""Sampling values are only attributed to a maker who published them."""

from __future__ import annotations

from dataclasses import replace

from local_ai_fit.catalog import get_model
from local_ai_fit.maker_sampling import MAKER_SAMPLING
from local_ai_fit.sampling import reasoning_level, recommend_sampling
from local_ai_fit.tuning import USE_CONTEXT


def _unknown(name: str, repo: str | None = None, **changes):
    return replace(get_model("qwen3.5-4b"), id=name.lower(), name=name, hf_gguf_repo=repo, author_sampling=None, **changes)


def test_card_advice_follows_the_use_and_the_version() -> None:
    qwen35 = get_model("qwen3.5-4b")
    assert recommend_sampling(qwen35, "coding").temperature == 0.6
    assert recommend_sampling(qwen35, "general").presence_penalty == 1.5
    assert recommend_sampling(qwen35, "coding").basis == "card"
    # Qwen3.8 has one thinking setting: the 3.5 coding values are not its own.
    qwen38 = _unknown("Qwen3.8 27B", "unsloth/Qwen3.8-27B-GGUF")
    code = recommend_sampling(qwen38, "coding")
    assert (code.temperature, code.presence_penalty) == (1.0, 0.0)
    assert code.source == "https://huggingface.co/Qwen/Qwen3.8-27B"


def test_a_model_built_on_another_is_not_given_its_card() -> None:
    for name in ("Qwen3.5 9B Uncensored", "Someone Qwen3.5 9B", "Qwen3 VL 4B", "Nemotron 3.5 Bolt E2B"):
        assert recommend_sampling(_unknown(name)).basis != "card", name
    # This fine-tune publishes its own temperature, far from the base model's.
    own = recommend_sampling(_unknown("OpenZeka Bilge 9B", "bartowski/OPENZEKA_OpenZeka-Bilge-9B-V1.0-GGUF"))
    assert (own.basis, own.temperature) == ("maker", 0.2)
    assert own.source.endswith("generation_config.json")


def test_a_value_nobody_published_says_so() -> None:
    found = recommend_sampling(_unknown("Mystery 7B"), "translation")
    assert found.basis == "usual" and not found.source
    assert "publishes no setting" in found.note and "translation" in found.note
    stored = replace(_unknown("Mystery 7B"), author_sampling={"temperature": 0.4})
    assert (recommend_sampling(stored).basis, recommend_sampling(stored).temperature) == ("file", 0.4)


def test_gpt_oss_is_told_how_long_to_think() -> None:
    gpt = get_model("gpt-oss-20b")
    assert reasoning_level(gpt, "general") == "Reasoning: low"
    assert reasoning_level(gpt, "reasoning") == "Reasoning: high"
    assert reasoning_level(get_model("qwen3.5-4b"), "reasoning") is None
    assert recommend_sampling(gpt).basis == "usual"


def test_every_copied_value_can_be_checked() -> None:
    published = [v for v in MAKER_SAMPLING.values() if "temperature" in v]
    assert published
    assert all(v["source"].startswith("https://huggingface.co/") for v in published)


def test_long_documents_ask_for_more_room_than_translation() -> None:
    assert USE_CONTEXT["documents"][0] > USE_CONTEXT["translation"][0]
    assert all(least <= most for least, most in USE_CONTEXT.values())
