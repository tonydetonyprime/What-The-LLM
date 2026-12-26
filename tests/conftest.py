"""Isolate the test suite from the developer's own profile and from the network."""

from __future__ import annotations

import urllib.error
import urllib.parse
import urllib.request

import pytest


@pytest.fixture(autouse=True)
def _isolated_profile(tmp_path_factory, monkeypatch):
    profile = tmp_path_factory.mktemp("profile")
    monkeypatch.setenv("APPDATA", str(profile))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(profile))
    monkeypatch.delenv("HF_TOKEN", raising=False)


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    real = urllib.request.urlopen

    def guarded(req, *args, **kwargs):
        url = req.full_url if hasattr(req, "full_url") else req
        if urllib.parse.urlsplit(url).hostname not in ("127.0.0.1", "localhost"):
            raise urllib.error.URLError("network access is disabled in tests")
        return real(req, *args, **kwargs)

    monkeypatch.setattr(urllib.request, "urlopen", guarded)
