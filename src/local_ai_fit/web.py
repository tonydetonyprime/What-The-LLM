"""Zero-dependency interactive Sakura Web Dashboard for What The LLM (`wtl web`).

Serves the page of :mod:`local_ai_fit.web_page` over Python's standard-library
HTTP server with the JSON API of :mod:`local_ai_fit.web_api`:
- GET /api/recommend, /api/compare, /api/vs, /api/media, /api/apps
- GET /api/tune   (settings for one model, app and harness, like ``wtl tune``)
- GET /api/hf     (every published file of a repository, like ``wtl hf``)
- GET /api/research, /api/sync
- GET /api/scan-stream   (live hardware probes, handled here)
"""

from __future__ import annotations

import json
import platform
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from .config import load_config
from .hardware import detect_hardware_steps
from .hf_sync import get_hf_cache_status, maybe_auto_sync
from .models import HardwareInfo
from .service import detect_hardware
from .web_api import dispatch, options
from .web_page import render_page


def create_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """Create the local dashboard HTTP server (cached base hardware scan)."""
    cfg0 = load_config()
    maybe_auto_sync(cfg0.auto_sync_hf, cfg0.hf_cache_ttl_hours, cfg0.registry_url)
    base_hw = detect_hardware()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return  # Keep terminal clean

        def _send(self, raw: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_json(self, payload: Any, status: int = 200) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send(raw, "application/json; charset=utf-8", status)

        def _event(self, payload: dict[str, Any]) -> None:
            self.wfile.write(f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8"))
            self.wfile.flush()

        def _scan_stream(self) -> None:
            """Send each hardware probe as it finishes and keep the result for later requests."""
            nonlocal base_hw
            cfg = load_config()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            probed: dict[str, Any] = {}
            for key, detail, ms, value in detect_hardware_steps(disk_path=cfg.disk_path):
                probed[key] = value
                self._event({"step": key, "detail": detail, "ms": ms})
            base_hw = HardwareInfo(
                os_name=platform.system(), os_version=platform.release(), cpu=probed["cpu"], ram=probed["ram"],
                gpus=probed["gpu"], disk=probed["disk"], runtimes=probed["runtimes"],
            )
            hf_stat = get_hf_cache_status(cfg.hf_cache_ttl_hours)
            self._event({"step": "registry", "detail": f"{hf_stat['count']} synced models ({hf_stat.get('source') or 'cache'})", "ms": 1})
            self._event({"done": True})

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            try:
                if parsed.path in ("/", "/index.html"):
                    self._send(render_page(options(base_hw)).encode("utf-8"), "text/html; charset=utf-8")
                elif parsed.path == "/api/scan-stream":
                    self._scan_stream()
                else:
                    status, payload = dispatch(parsed.path, parse_qs(parsed.query), base_hw)
                    self._send_json(payload, status)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)

    return ThreadingHTTPServer((host, port), Handler)


def serve_web(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    """Start the local dashboard server and optionally open the default browser."""
    server = create_server(host=host, port=port)
    url = f"http://{host}:{port}"
    print(f"What The LLM dashboard running at {url}  (Press Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard.")
    finally:
        server.server_close()
