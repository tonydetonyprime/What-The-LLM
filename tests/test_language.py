"""Tokens per word: published figures, the measurement with a server, and what gets shared."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from local_ai_fit import cli, language
from local_ai_fit.agent_check import Server

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import update_community  # noqa: E402


def test_budget_counts_words_after_instructions_and_answer():
    french = language.budget("fr", 1.52, 8192, tokens_per_second=15.2)
    assert (french.text_tokens, french.words, french.pages, french.reply_words, french.words_per_second) == (6192, 4073, 10, 657, 10.0)
    assert language.budget("fr", 1.52, 1000).words == 0


def test_tokens_are_counted_by_the_server_and_an_unusable_answer_is_left_out(monkeypatch):
    def fake(url, payload, timeout):
        text = payload["messages"][0]["content"]
        if text == "a":
            return {"usage": {"prompt_tokens": 10}}
        if text == "cached":
            return {"usage": {"prompt_tokens": 1}}
        return {"usage": {"prompt_tokens": 9 + len(text.split()) * 2}}

    monkeypatch.setattr(language, "_request", fake)
    found = language.tokens_per_word(Server(url="http://x", model="m", context=None), {"en": "one two three", "fr": "cached"})
    assert found == {"en": 2.0}


def test_every_sample_has_a_name_and_published_means_stay_inside_their_range():
    assert set(language.SAMPLES) <= set(language.NAMES)
    assert all(low <= mean <= high for mean, low, high in language.PUBLISHED.values())


def test_words_command_uses_published_means_and_says_so(capsys):
    assert cli.main(["words", "--lang", "de", "--published", "--context", "4096", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["languages"] == [{"language": "de", "tokens_per_word": 1.76, "measured": False, "text_tokens": 2096, "words": 1190,
                                  "pages": 2, "reply_words": 568, "words_per_second": None}]
    assert data["published_source"].startswith("https://arxiv.org/") and data["share_url"] is None


def test_shared_counts_keep_only_plausible_values_and_take_the_median():
    with pytest.raises(ValueError):
        language.clean_report({"model": "a@b", "tokens_per_word": {"fr": 1.4}})
    with pytest.raises(ValueError):
        language.clean_report({"model": "m", "tokens_per_word": {"fr": 40, "zz": 1.0}})

    def issue(number, login, ratio):
        report = {"model": "m", "tokens_per_word": {"fr": ratio}}
        return {"number": number, "user": {"login": login}, "body": f"### Words report\n\n```json\n{json.dumps(report)}\n```\n"}

    models, rejected = update_community.build_words([issue(1, "a", 1.2), issue(2, "a", 1.3), issue(3, "b", 1.5), issue(4, "c", 1.4)])
    assert models == [{"model": "m", "people": 3, "tokens_per_word": {"fr": 1.4}}] and rejected == []
