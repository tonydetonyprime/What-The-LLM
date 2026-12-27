"""Zero-dependency interactive Sakura Web Dashboard for What The LLM (`wtl web`).

Serves the page of :mod:`local_ai_fit.web_page` over Python's standard-library
HTTP server with a small JSON API:
- GET /api/recommend, /api/compare, /api/vs, /api/media, /api/apps
- GET /api/tune   (settings for one model, app and harness, like ``wtl tune``)
- GET /api/hf     (every published file of a repository, like ``wtl hf``)
- GET /api/research, /api/scan-stream, /api/sync
"""

from __future__ import annotations

import json
import platform
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from .apps import recommend_apps
from .catalog import get_all_models
from .config import load_config
from .harness import recommend_harnesses
from .hardware import detect_hardware_steps
from .media import analyze_media_models
from .hf_sync import (
    get_hf_cache_status,
    maybe_auto_sync,
    search_huggingface_models,
    sync_from_registry,
    sync_huggingface_models,
)
from .hf_hub import HubError, parse_repo_ref, suggest_repositories
from .models import HardwareInfo, KvCacheType
from .service import (
    analyze_catalog,
    analyze_repository,
    apply_hardware_overrides,
    build_proposals,
    compare_matrix,
    detect_hardware,
    research_model,
    resolve_model,
)
from .tuning import APPS, build_tuning, env_script, installed_app
from .web_page import render_page
from .wiring import HARNESS_NEEDS

def _qstr(qs: dict[str, list[str]], key: str, default: str | None = None) -> str | None:
    vals = qs.get(key)
    return vals[0] if vals and vals[0] != "" else default


def _qfloat(qs: dict[str, list[str]], key: str, default: float | None = None) -> float | None:
    raw = _qstr(qs, key)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _qint(qs: dict[str, list[str]], key: str, default: int | None = None) -> int | None:
    raw = _qstr(qs, key)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _qbool(qs: dict[str, list[str]], key: str, default: bool = False) -> bool:
    raw = _qstr(qs, key)
    if raw is None:
        return default
    return raw.lower() in ("1", "true", "yes", "on")


def _build_hw_from_query(base_hw: HardwareInfo, qs: dict[str, list[str]]) -> HardwareInfo:
    gpu_name = _qstr(qs, "gpu_name")
    gpu_vram = _qfloat(qs, "gpu_vram")
    gpu_bw = _qfloat(qs, "gpu_bw")
    ram_gib = _qfloat(qs, "ram")
    ram_bw = _qfloat(qs, "ram_bw")
    cpu_cores = _qint(qs, "cpu_cores")
    cpu_only = _qbool(qs, "cpu_only", False)
    if any(x is not None for x in (gpu_name, gpu_vram, gpu_bw, ram_gib, ram_bw, cpu_cores)) or cpu_only:
        return apply_hardware_overrides(
            base_hw,
            gpu_vram_gib=gpu_vram,
            gpu_bw_gbps=gpu_bw,
            gpu_name=gpu_name,
            ram_gib=ram_gib,
            ram_bw_gbps=ram_bw,
            cpu_cores=cpu_cores,
            cpu_only=cpu_only,
        )
    return base_hw


def _web_reference(text: str) -> str:
    """The web API takes catalog names and Hugging Face references, never paths on this disk."""
    ref = text.strip().strip('"')
    is_url = ref.lower().startswith(("http://", "https://", "hf.co/", "huggingface.co/"))
    if not ref:
        raise ValueError("Type a model name or a Hugging Face repository.")
    if not is_url and (ref.startswith((".", "/", "~")) or "\\" in ref or ":/" in ref or ref.lower().endswith(".gguf")):
        raise ValueError("Local files are not read from the browser. Run `wtl tune <file.gguf>` in a terminal.")
    return ref


def _options(hw: HardwareInfo) -> dict[str, Any]:
    """Choices offered by the page, taken from the same tables as the CLI."""
    return {
        "apps": [{"id": a.id, "name": a.name} for a in APPS.values()],
        "harnesses": list(HARNESS_NEEDS),
        "installedApp": installed_app(hw),
        "models": [{"id": m.id, "name": m.name} for m in get_all_models()],
    }


def create_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """Create the local dashboard HTTP server (cached base hardware scan)."""
    cfg0 = load_config()
    maybe_auto_sync(cfg0.auto_sync_hf, cfg0.hf_cache_ttl_hours, cfg0.registry_url)
    base_hw = detect_hardware()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return  # Keep terminal clean

        def _send_json(self, payload: Any, status: int = 200) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            nonlocal base_hw
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            cfg = load_config()
            try:
                if parsed.path in ("/", "/index.html"):
                    html_bytes = render_page(_options(base_hw)).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html_bytes)))
                    self.end_headers()
                    self.wfile.write(html_bytes)
                    return

                hw = _build_hw_from_query(base_hw, qs)
                use_total_vram = _qbool(qs, "total_vram", cfg.use_total_vram)
                vram_reserve = _qfloat(qs, "vram_reserve", cfg.vram_reserve_gib)
                n_parallel = _qint(qs, "parallel", cfg.n_parallel) or 1
                ctx_size = _qint(qs, "ctx")
                kv_raw = _qstr(qs, "kv")
                kv_type: KvCacheType | None = kv_raw if kv_raw in ("f16", "q8_0", "q4_0") else None  # type: ignore[assignment]

                if parsed.path == "/api/scan-stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    probed: dict[str, Any] = {}
                    for key, detail, ms, value in detect_hardware_steps(disk_path=cfg.disk_path):
                        probed[key] = value
                        ev = json.dumps({"step": key, "detail": detail, "ms": ms}, ensure_ascii=False)
                        self.wfile.write(f"data: {ev}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    base_hw = HardwareInfo(
                        os_name=platform.system(), os_version=platform.release(), cpu=probed["cpu"], ram=probed["ram"],
                        gpus=probed["gpu"], disk=probed["disk"], runtimes=probed["runtimes"],
                    )
                    hf_stat = get_hf_cache_status(cfg.hf_cache_ttl_hours)
                    reg_ev = json.dumps({"step": "registry", "detail": f"{hf_stat['count']} synced models ({hf_stat.get('source') or 'cache'})", "ms": 1}, ensure_ascii=False)
                    self.wfile.write(f"data: {reg_ev}\n\n".encode("utf-8"))
                    self.wfile.write(b'data: {"done": true}\n\n')
                    self.wfile.flush()
                    return
                if parsed.path == "/api/scan":
                    self._send_json(hw.to_dict())
                    return
                if parsed.path == "/api/config":
                    self._send_json({**cfg.to_dict(), "hf_cache": get_hf_cache_status(cfg.hf_cache_ttl_hours)})
                    return
                if parsed.path == "/api/sync":
                    limit = _qint(qs, "limit", 25) or 25
                    live = _qbool(qs, "live", False)
                    src_used = "github_registry"
                    if not live:
                        try:
                            models, path = sync_from_registry(registry_url=cfg.registry_url, timeout=5.0)
                        except Exception:
                            src_used = "huggingface_live"
                            models, path = sync_huggingface_models(limit=limit, fetch_config=True)
                    else:
                        src_used = "huggingface_live"
                        models, path = sync_huggingface_models(limit=limit, fetch_config=True)
                    self._send_json({
                        "source": src_used,
                        "count": len(models),
                        "cache_path": str(path),
                        "models": [m.to_dict() for m in models],
                    })
                    return
                if parsed.path == "/api/search-hf":
                    query = _qstr(qs, "q", "") or ""
                    limit = _qint(qs, "limit", 10) or 10
                    models = search_huggingface_models(query, limit=limit, fetch_config=True) if query else []
                    self._send_json({"query": query, "models": [m.to_dict() for m in models]})
                    return
                if parsed.path == "/api/research":
                    query = _qstr(qs, "q", "") or ""
                    use_case = _qstr(qs, "use_case")
                    priority = _qstr(qs, "priority", "balanced") or "balanced"
                    online = _qbool(qs, "online", True)
                    report = research_model(
                        query=query,
                        hw=hw,
                        ctx_size=ctx_size,
                        use_case=use_case,
                        priority=priority,  # type: ignore[arg-type]
                        use_total_vram=use_total_vram,
                        vram_reserve_gib=vram_reserve,
                        n_parallel=n_parallel,
                        online=online,
                        limit=5,
                        config=cfg,
                    )
                    self._send_json(report)
                    return
                if parsed.path == "/api/recommend":
                    use_case = _qstr(qs, "use_case", "all") or "all"
                    priority = _qstr(qs, "priority", "balanced") or "balanced"
                    include_all = _qbool(qs, "all", False)
                    hw_out, results = analyze_catalog(
                        hw=hw,
                        use_case=use_case,
                        ctx_size=ctx_size,
                        kv_cache_type=kv_type,
                        priority=priority,  # type: ignore[arg-type]
                        use_total_vram=use_total_vram,
                        vram_reserve_gib=vram_reserve,
                        n_parallel=n_parallel,
                        include_too_large=include_all,
                        config=cfg,
                    )
                    proposals = build_proposals(
                        hw=hw_out,
                        results=results,
                        ctx_size=ctx_size,
                        use_total_vram=use_total_vram,
                        vram_reserve_gib=vram_reserve if vram_reserve is not None else 0.0,
                        ram_reserve_gib=cfg.ram_reserve_gib,
                        n_parallel=n_parallel,
                        calibration_factor=cfg.calibration_factor,
                    )
                    self._send_json({
                        "hardware": hw_out.to_dict(),
                        "config": cfg.to_dict(),
                        "proposals": proposals,
                        "recommendations": [r.to_dict() for r in results],
                    })
                    return
                if parsed.path == "/api/compare":
                    model_id = _qstr(qs, "model", "qwen3-4b") or "qwen3-4b"
                    data = compare_matrix(
                        model_id=model_id,
                        hw=hw,
                        ctx_size=ctx_size,
                        use_total_vram=use_total_vram,
                        vram_reserve_gib=vram_reserve if vram_reserve is not None else 0.0,
                        ram_reserve_gib=cfg.ram_reserve_gib,
                        n_parallel=n_parallel,
                        calibration_factor=cfg.calibration_factor,
                    )
                    self._send_json(data)
                    return
                if parsed.path == "/api/tune":
                    harness = _qstr(qs, "harness")
                    online = not _qbool(qs, "offline", False)
                    model, named_quant = resolve_model(_web_reference(_qstr(qs, "model", "") or ""), online=online)
                    profile = build_tuning(
                        hw=hw,
                        model=model,
                        app=_qstr(qs, "app", "auto") or "auto",
                        harness=None if harness in (None, "none") else harness,
                        ctx_size=ctx_size,
                        quant_name=_qstr(qs, "quant") or named_quant,
                        kv_cache_type=kv_type,
                        priority=_qstr(qs, "priority", cfg.default_priority),  # type: ignore[arg-type]
                        thinking={"on": True, "off": False}.get(_qstr(qs, "thinking", "auto") or "auto"),
                        n_parallel=n_parallel,
                        use_total_vram=use_total_vram,
                        use_total_ram=cfg.use_total_ram,
                        vram_reserve_gib=vram_reserve if vram_reserve is not None else 0.0,
                        ram_reserve_gib=cfg.ram_reserve_gib,
                        calibration_factor=cfg.calibration_factor,
                        ollama_host=cfg.ollama_host,
                    )
                    self._send_json({
                        **profile.to_dict(),
                        "model_name": model.name,
                        "app_name": profile.app.name,
                        "env_script": env_script(profile.env) if profile.env else "",
                        "harness_env_script": env_script(profile.wiring.env) if profile.wiring and profile.wiring.env else "",
                    })
                    return
                if parsed.path == "/api/hf":
                    text = _web_reference(_qstr(qs, "repo", "") or "")
                    online = not _qbool(qs, "offline", False)
                    if parse_repo_ref(text) is None:
                        self._send_json({"repositories": suggest_repositories(text, limit=8) if online else []})
                        return
                    model, fits, best = analyze_repository(
                        text, hw=hw, ctx_size=ctx_size, kv_cache_type=kv_type, use_total_vram=use_total_vram,
                        vram_reserve_gib=vram_reserve, n_parallel=n_parallel, config=cfg, online=online,
                    )
                    self._send_json({
                        "model": model.to_dict(),
                        "recommended": best.quant.name if best else None,
                        "files": [f.to_dict() for f in fits],
                    })
                    return
                if parsed.path == "/api/apps":
                    use_case = _qstr(qs, "use_case", cfg.default_use_case) or "all"
                    selected_app = _qstr(qs, "app", cfg.default_app)
                    recs = recommend_apps(hw=hw, use_case=use_case, selected_app=selected_app)
                    self._send_json({"apps": [r.to_dict() for r in recs]})
                    return
                if parsed.path == "/api/media":
                    cat = _qstr(qs, "category", "all") or "all"
                    recs = analyze_media_models(
                        hw=hw,
                        category=cat,
                        use_total_vram=use_total_vram,
                        vram_reserve_gib=vram_reserve if vram_reserve is not None else 0.25,
                        ram_reserve_gib=cfg.ram_reserve_gib,
                    )
                    self._send_json({"media": [r.to_dict() for r in recs]})
                    return
                if parsed.path == "/api/vs":
                    from .service import analyze_model
                    ma = _qstr(qs, "a", "qwen3.5-4b") or "qwen3.5-4b"
                    mb = _qstr(qs, "b", "gemma4-e2b") or "gemma4-e2b"
                    _, fa = analyze_model(ma, hw=hw, ctx_size=ctx_size, use_total_vram=use_total_vram, vram_reserve_gib=vram_reserve, n_parallel=n_parallel, config=cfg)
                    _, fb = analyze_model(mb, hw=hw, ctx_size=ctx_size, use_total_vram=use_total_vram, vram_reserve_gib=vram_reserve, n_parallel=n_parallel, config=cfg)
                    self._send_json({"model_a": fa.to_dict(), "model_b": fb.to_dict()})
                    return
                if parsed.path == "/api/harnesses":
                    engine = _qstr(qs, "engine", cfg.default_engine) or "all"
                    use_case = _qstr(qs, "use_case", cfg.default_use_case) or "all"
                    selected = _qstr(qs, "harness", cfg.default_harness)
                    model_id = _qstr(qs, "model")
                    fit = None
                    if model_id:
                        from .service import analyze_model
                        _, fit = analyze_model(model_id, hw=hw, ctx_size=ctx_size, use_total_vram=use_total_vram, config=cfg)
                    recs = recommend_harnesses(
                        hw=hw,
                        use_case=use_case,
                        engine=engine,
                        fit=fit,
                        selected_harness=selected,
                        ollama_host=cfg.ollama_host,
                    )
                    self._send_json({"harnesses": [r.to_dict() for r in recs]})
                    return
                self._send_json({"error": "Not found"}, status=404)
            except (HubError, KeyError, ValueError, FileNotFoundError) as exc:
                message = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
                self._send_json({"error": str(message)}, status=400)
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
