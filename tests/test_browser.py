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
    assert {f["model"]["score_source"] for f in data["recommendations"]} <= {"benchmark", "estimated"}
    assert "error" in json.loads(browser.api("/api/nothing"))
    assert "Local files" in json.loads(browser.api("/api/tune?model=C:%5Cmodels%5Ca.gguf"))["error"]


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
