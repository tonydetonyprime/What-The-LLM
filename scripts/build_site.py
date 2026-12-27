#!/usr/bin/env python3
"""Build the public website: the dashboard with its Python running in the visitor's browser.

Usage:
    python scripts/build_site.py              # writes _site/
    python -m http.server --directory _site   # to try it locally
"""

from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

sys.path.insert(0, str(ROOT / "scripts"))

import build_digest  # noqa: E402
from local_ai_fit.tuning import APPS  # noqa: E402
from local_ai_fit.web_page import render_page  # noqa: E402
from local_ai_fit.wiring import HARNESS_NEEDS  # noqa: E402

_PAGE_SCRIPT = '<script>\n"use strict";\nconst O = '


def build(out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    page = render_page({
        "static": True,
        "apps": [{"id": a.id, "name": a.name} for a in APPS.values()],
        "harnesses": list(HARNESS_NEEDS),
        "installedApp": "llama.cpp",
        "models": [],  # Sent by the engine once it has loaded.
    })
    if _PAGE_SCRIPT not in page:
        raise RuntimeError("The page script was not found; update scripts/build_site.py.")
    page = page.replace(_PAGE_SCRIPT, f'<script src="bridge.js"></script>\n{_PAGE_SCRIPT}', 1)
    (out / "index.html").write_bytes(page.encode("utf-8"))
    for name in ("bridge.js", "worker.js"):
        shutil.copyfile(ROOT / "site" / name, out / name)
    shutil.copyfile(ROOT / "registry" / "models.json", out / "models.json")
    (out / "digest.html").write_bytes(build_digest.render().encode("utf-8"))
    with zipfile.ZipFile(out / "wtl.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted((ROOT / "src" / "local_ai_fit").glob("*.py")):
            archive.write(path, f"local_ai_fit/{path.name}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "_site")
    print(f"Website written to {build(parser.parse_args().out)}")


if __name__ == "__main__":
    main()
