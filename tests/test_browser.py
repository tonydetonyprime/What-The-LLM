"""The public website: hardware read from a browser, and the same API without a server."""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

from local_ai_fit import browser

ROOT = Path(__file__).resolve().parents[1]
CHROME = "ANGLE (NVIDIA, NVIDIA GeForce {} (0x00002184) Direct3D11 vs_5_0 ps_5_0, D3D11)"


def test_graphics_card_names_from_browsers() -> None:
    assert browser.gpu_name(CHROME.format("GTX 1660")) == "NVIDIA GeForce GTX 1660"
    assert browser.gpu_name("ANGLE (Apple, ANGLE Metal Renderer: Apple M2 Pro, Unspecified Version)") == "Apple M2 Pro"
    assert browser.gpu_name("ANGLE (Intel, Intel(R) Arc(TM) A770 Graphics (0x000056A0) Direct3D11, D3D11)") == "Intel Arc A770 Graphics"
    assert browser.gpu_name("ANGLE (AMD, AMD Radeon RX 7800 XT (radeonsi navi32 (LLVM 17) DRM 3.54), OpenGL 4.6)") == "AMD Radeon RX 7800 XT"


def test_profile_says_what_is_assumed() -> None:
    known = browser.describe({"renderer": CHROME.format("RTX 3060 Laptop GPU"), "memory": 32, "cores": 16, "agent": "Windows"})
    assert (known["vram"], known["ram"], known["cores"], known["os"]) == (6.0, 32.0, 16, "Windows")

    apple = browser.describe({"renderer": "ANGLE (Apple, ANGLE Metal Renderer: Apple M4 Pro, Unspecified Version)"})
    assert apple["kind"] == "apple" and any("assumed" in n for n in apple["notes"])
    assert browser.build_hardware({**apple, "ram": 24}).gpus[0].vram_total_gib == 18.0

    integrated = browser.describe({"renderer": "ANGLE (Intel, Intel(R) UHD Graphics 620 Direct3D11, D3D11)"})
    assert integrated["gpu"] == "" and not browser.build_hardware(integrated).gpus
    hidden = browser.describe({"renderer": ""})
    assert hidden["kind"] == "unknown" and hidden["ram"] == 16.0 and len(hidden["notes"]) == 3


def test_api_answers_without_a_server() -> None:
    profile = browser.describe({"renderer": CHROME.format("RTX 4090"), "memory": 32, "cores": 24})
    choices = json.loads(browser.configure(json.dumps(profile)))
    assert choices["models"] and {"name": "RTX 4090", "vram": 24} in choices["gpus"]

    data = json.loads(browser.api("/api/recommend?use_case=all&priority=balanced"))
    assert data["hardware"]["gpus"][0]["name"] == "NVIDIA GeForce RTX 4090" and data["proposals"]
    # The page labels untested models from this field.
    assert {f["model"]["score_source"] for f in data["recommendations"]} <= {"curated", "estimated"}
    assert "error" in json.loads(browser.api("/api/nothing"))
    assert "Local files" in json.loads(browser.api("/api/tune?model=C:%5Cmodels%5Ca.gguf"))["error"]


def test_a_phone_is_not_taken_for_a_computer() -> None:
    android = "Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 Chrome/130 Mobile Safari/537.36"
    phone = browser.describe({"renderer": "Adreno (TM) 740", "memory": 8, "cores": 8, "agent": android, "touch": 5})
    assert (phone["kind"], phone["os"], phone["gpu"], phone["vram"]) == ("phone", "Android", "", 0.0)
    assert browser.describe({"agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X)", "touch": 5})["kind"] == "phone"
    # An iPad calls itself a Mac; a real Mac has no touch screen.
    mac = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"
    assert browser.describe({"agent": mac, "touch": 5})["kind"] == "phone"
    assert browser.describe({"renderer": "ANGLE (Apple, ANGLE Metal Renderer: Apple M2, Unspecified Version)", "agent": mac})["kind"] == "apple"


def test_phone_models_fit_in_half_the_memory(monkeypatch) -> None:
    # The website reads the published list: only it says which files exist.
    published = json.loads((ROOT / "registry" / "models.json").read_text(encoding="utf-8"))
    monkeypatch.setattr("local_ai_fit.hf_sync._fetch_json", lambda *args, **kwargs: published)
    assert browser.load_models("registry")
    small, large = browser.phone_models(6), browser.phone_models(12)
    for answer in (small, large):
        assert answer["models"] and all(m["memory_gib"] <= answer["budget_gib"] for m in answer["models"])
        assert not any("tps" in key for m in answer["models"] for key in m)  # no speed is claimed
    assert max(m["memory_gib"] for m in large["models"]) > max(m["memory_gib"] for m in small["models"])
    profile = browser.describe({"agent": "Android", "memory": 8})
    browser.configure(json.dumps(profile))
    assert json.loads(browser.api("/api/phone?ram=8"))["budget_gib"] == 4.0


def test_site_build(tmp_path: Path) -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        from build_site import build
    finally:
        sys.path.pop(0)
    out = build(tmp_path / "site")
    page = (out / "index.html").read_text(encoding="utf-8")
    assert '<script src="bridge.js"></script>' in page and '"static": true' in page
    assert (out / "worker.js").is_file() and (out / "models.json").is_file()
    with zipfile.ZipFile(out / "wtl.zip") as archive:
        assert {"local_ai_fit/browser.py", "local_ai_fit/web_api.py"} <= set(archive.namelist())
