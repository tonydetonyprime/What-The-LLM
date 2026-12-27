"""Zero-dependency interactive Sakura Web Dashboard for What The LLM (`wtl web`).

Serves the page of :mod:`local_ai_fit.web_page` over Python's standard-library
HTTP server with the JSON API of :mod:`local_ai_fit.web_api`:
- GET /api/recommend, /api/compare, /api/vs, /api/media, /api/apps
- GET /api/tune   (settings for one model, app and harness, like ``wtl tune``)
- GET /api/hf     (every published file of a repository, like ``wtl hf``)
- GET /api/research, /api/sync
- GET /api/scan-stream   (live hardware probes, handled here)

When the server only listens on this PC, the page can also start a model
(:mod:`local_ai_fit.runner`): GET /api/run, GET /api/run/models, POST /api/run,
POST /api/test (agent check of the running model) and POST /api/stop, GET /api/trial/models and GET or POST
/api/trial (the same requests tried on several models, ``wtl best``), GET or POST /api/health (the check of the
downloaded models), and GET or POST /api/doctor (what holds this
PC back; POST also measures). These only answer to the dashboard's own page.
"""

from __future__ import annotations

import hmac
import json
import platform
import secrets
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from . import trial
from .config import load_config
from .doctor import page_report
from .hardware import detect_hardware_steps
from .health import HealthJob
from .hf_sync import get_hf_cache_status, maybe_auto_sync
from .models import HardwareInfo
from .runner import ENGINES, Runner
from .service import detect_hardware
from .web_api import dispatch, options
from .web_page import render_page


LOOPBACK = ("127.0.0.1", "localhost", "::1")


def create_server(host: str = "127.0.0.1", port: int = 8765, runner: Runner | None = None) -> ThreadingHTTPServer:
    """Create the local dashboard HTTP server (cached base hardware scan)."""
    cfg0 = load_config()
    maybe_auto_sync(cfg0.auto_sync_hf, cfg0.hf_cache_ttl_hours, cfg0.registry_url)
    base_hw = detect_hardware()
    # Starting programs is only offered to the person at this PC, never to the network.
    if host in LOOPBACK:
        runner = runner or Runner(lambda: base_hw)
    else:
        runner = None
    token = secrets.token_urlsafe(32)  # Known only to the page this server renders.
    health = HealthJob()
    trials = trial.TrialJob(trial.new_runner(lambda: base_hw)) if runner is not None else None

    def trial_request(body: dict[str, Any]) -> dict[str, Any]:
        """Start, stop or judge a test of several models."""
        assert trials is not None and runner is not None
        action = body.get("action")
        if action == "stop":
            return trials.stop()
        if action == "vote":
            picks = body.get("picks") if isinstance(body.get("picks"), dict) else {}
            return trials.vote({str(k): str(v) for k, v in picks.items()})
        work = trial.TASKS.get(str(body.get("task")))
        if action != "start" or work is None or work.kind == "media":
            raise ValueError("That cannot be tested.")
        if runner.status()["state"] not in ("idle", "failed"):
            raise ValueError("Stop the model running in the Chat tab first: a test loads models one after another.")
        image = str(body.get("image") or "") if work.kind == "vision" else ""
        if image and not image.startswith(("data:image/png;base64,", "data:image/jpeg;base64,", "data:image/webp;base64,")):
            raise ValueError("Use a .png, .jpg or .webp picture.")
        given = [e for e in body.get("examples") or [] if isinstance(e, dict)]
        asked = trial.own_examples(given, image)
        if image and not asked:
            raise ValueError("Say what to ask about your picture.")
        if not asked or body.get("ours"):
            asked += trial.examples(work.id, str(body.get("lang") or "en"))
        models = [str(k) for k in body.get("models") or []][:4]
        if not models:
            raise ValueError("Choose at least one model.")
        return trials.start(work.id, asked, models)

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

        def _from_own_page(self) -> bool:
            """Refuse other websites (no token) and DNS rebinding (wrong host name)."""
            names = {f"{name}:{self.server.server_address[1]}" for name in ("127.0.0.1", "localhost", "[::1]")}
            origin = self.headers.get("Origin")
            return (
                self.headers.get("Host") in names
                and (origin is None or origin.removeprefix("http://") in names)
                and hmac.compare_digest(self.headers.get("X-WTL-Token", "").encode(), token.encode())
            )

        def _run_api(self, path: str, body: dict[str, Any] | None = None) -> None:
            if runner is None or not self._from_own_page():
                self._send_json({"error": "Models can only be started from the dashboard on this PC. Reload the page."}, 403)
                return
            try:
                if body is None and path == "/api/run/models":
                    payload: Any = {
                        "gpu": runner.card(),
                        "engines": [{"id": e, "name": ENGINES[e]} for e in runner.engines()],
                        "models": [m.to_dict() for m in runner.models()],
                    }
                elif body is None and path == "/api/trial/models":
                    found = trial.candidates(trials._runner)
                    payload = {"models": found, "history": trial.history(),
                               "defaults": {t.id: trial.pick_default(found, t.id) for t in trial.TASKS.values() if t.kind != "media"}}
                elif path == "/api/trial":
                    payload = trials.status() if body is None else trial_request(body)
                elif path == "/api/health":  # A POST starts the check, a GET says where it is.
                    payload = health.status() if body is None else health.start(deep=bool(body.get("deep")))
                elif path == "/api/doctor":  # A POST also measures, to compare before and after a fix.
                    payload = page_report(base_hw, measure=body is not None)
                elif body is None and path == "/api/run":
                    payload = runner.status()
                elif body is not None and path == "/api/run":
                    if trials.running:
                        raise ValueError("A test of models is running: wait for it, or stop it under My work.")
                    settings = body.get("settings") if isinstance(body.get("settings"), dict) else None
                    payload = runner.start(str(body.get("key", "")), str(body.get("engine") or "auto"), settings)
                elif body is not None and path == "/api/test":
                    payload = runner.test()
                elif body is not None and path == "/api/stop":
                    payload = runner.stop()
                else:
                    self._send_json({"error": "Not found"}, 404)
                    return
            except ValueError as exc:
                self._send_json({"error": str(exc)}, 400)
                return
            self._send_json(payload)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            # A test can carry long requests and a picture; only our own page may send that much.
            limit = 8_000_000 if path == "/api/trial" and self._from_own_page() else 4096
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if not 0 <= length <= limit:
                    raise ValueError
                body = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError
            except ValueError:
                self._send_json({"error": "The request is not valid JSON."}, 400)
                return
            try:
                self._run_api(path, body)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)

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
                    page = options(base_hw) if runner is None else {**options(base_hw), "runToken": token}
                    self._send(render_page(page).encode("utf-8"), "text/html; charset=utf-8")
                elif parsed.path in ("/api/run", "/api/run/models", "/api/doctor", "/api/health", "/api/trial", "/api/trial/models"):
                    self._run_api(parsed.path)
                elif parsed.path == "/api/scan-stream":
                    self._scan_stream()
                else:
                    status, payload = dispatch(parsed.path, parse_qs(parsed.query), base_hw)
                    self._send_json(payload, status)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)

    server = ThreadingHTTPServer((host, port), Handler)
    server.runner = runner  # type: ignore[attr-defined]
    return server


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
        if server.runner is not None:  # type: ignore[attr-defined]
            server.runner.close()  # type: ignore[attr-defined]
        server.server_close()
