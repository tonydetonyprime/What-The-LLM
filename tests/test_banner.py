from __future__ import annotations

import io

import pytest
from rich.console import Console

from local_ai_fit.banner import print_banner


def _greet(monkeypatch: pytest.MonkeyPatch, *, width: int = 100, terminal: bool = True, quiet: bool = False) -> tuple[bool, str]:
    monkeypatch.delenv("WTL_NO_BANNER", raising=False)
    monkeypatch.setenv("WT_SESSION", "1")
    buffer = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
    console = Console(file=buffer, width=width, force_terminal=terminal, quiet=quiet, legacy_windows=False)
    printed = print_banner(console, "9.9.9")
    buffer.flush()
    return printed, buffer.buffer.getvalue().decode("utf-8")


def _braille(text: str) -> bool:
    return any("\u2800" <= char <= "\u28ff" for char in text)


def test_wide_terminal_gets_the_artwork(monkeypatch: pytest.MonkeyPatch) -> None:
    printed, out = _greet(monkeypatch)
    assert printed and _braille(out) and "v9.9.9" in out


def test_narrow_terminal_gets_one_line(monkeypatch: pytest.MonkeyPatch) -> None:
    printed, out = _greet(monkeypatch, width=60)
    assert printed and not _braille(out) and "What The LLM" in out


def test_nothing_when_piped_quiet_or_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _greet(monkeypatch, terminal=False) == (False, "")
    assert _greet(monkeypatch, quiet=True) == (False, "")
    monkeypatch.setenv("WTL_NO_BANNER", "1")
    console = Console(file=io.StringIO(), force_terminal=True)
    assert print_banner(console, "9.9.9") is False
