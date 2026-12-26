"""Zero-dependency interactive Sakura Web Dashboard for What The LLM (`wtl web`).

Serves a sleek local dashboard over Python's standard-library HTTP server with
a clean REST API:
- GET /api/scan
- GET /api/recommend
- GET /api/compare
- GET /api/harnesses
- GET /api/config
"""

from __future__ import annotations

import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .apps import recommend_apps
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
from .models import HardwareInfo, KvCacheType
from .service import (
    analyze_catalog,
    apply_hardware_overrides,
    build_proposals,
    compare_matrix,
    detect_hardware,
    research_model,
)

_LOGO_SVG_FALLBACK = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="40" height="40">'
    '<circle cx="32" cy="32" r="24" fill="#FFAEC9" stroke="#111" stroke-width="4"/></svg>'
)


def _load_logo_svg() -> str:
    # Check repo assets/ folder relative to package
    candidates = [
        Path(__file__).resolve().parents[2] / "assets" / "sakura-logo.svg",
        Path.cwd() / "assets" / "sakura-logo.svg",
    ]
    for path in candidates:
        if path.exists():
            try:
                return path.read_text(encoding="utf-8")
            except OSError:
                pass
    return _LOGO_SVG_FALLBACK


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


def _render_html(logo_svg: str) -> str:
    # Keep logo compact inside header
    inline_logo = logo_svg.replace('width="256" height="256"', 'width="44" height="44"')
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>What The LLM — Local AI Optimizer</title>
<style>
  :root {{
    --bg: #0d1117;
    --bg2: #131823;
    --card: #161b26;
    --card-hi: #1d2433;
    --border: #2a3245;
    --text: #eef2f7;
    --muted: #93a0b8;
    --sakura: #ff7fa8;
    --sakura-soft: #ffaec9;
    --sakura-bg: rgba(255, 127, 168, 0.12);
    --green: #22c55e;
    --yellow: #f59e0b;
    --cyan: #38bdf8;
    --purple: #a78bfa;
    --red: #f43f5e;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: radial-gradient(circle at 12% -10%, rgba(255,127,168,.16), transparent 40%),
                radial-gradient(circle at 90% 5%, rgba(56,189,248,.09), transparent 36%),
                var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
    line-height: 1.45;
    min-height: 100vh;
  }}
  .container {{ max-width: 1380px; margin: 0 auto; padding: 20px 24px 56px; }}
  header {{
    display: flex; align-items: center; justify-content: space-between;
    gap: 16px; flex-wrap: wrap; padding-bottom: 18px;
    border-bottom: 1px solid var(--border); margin-bottom: 20px;
  }}
  .brand {{ display: flex; align-items: center; gap: 14px; }}
  .brand h1 {{ margin: 0; font-size: 1.65rem; font-weight: 800; letter-spacing: -0.02em; }}
  .brand h1 span {{ color: var(--sakura-soft); }}
  .brand p {{ margin: 2px 0 0; font-size: 0.86rem; color: var(--muted); }}
  .pill {{
    display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px;
    border-radius: 999px; font-size: 0.76rem; font-weight: 600;
    border: 1px solid var(--border); background: var(--card); color: var(--muted);
  }}
  .pill.sakura {{ border-color: rgba(255,127,168,.45); background: var(--sakura-bg); color: var(--sakura-soft); }}
  .pill.green {{ border-color: rgba(34,197,94,.4); background: rgba(34,197,94,.12); color: #86efac; }}
  .pill.yellow {{ border-color: rgba(245,158,11,.45); background: rgba(245,158,11,.12); color: #fcd34d; }}
  .pill.cyan {{ border-color: rgba(56,189,248,.4); background: rgba(56,189,248,.12); color: #7dd3fc; }}
  .pill.red {{ border-color: rgba(244,63,94,.45); background: rgba(244,63,94,.12); color: #fda4af; }}

  .hw-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 12px; margin-bottom: 18px;
  }}
  .hw-card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 14px 16px;
  }}
  .hw-card .k {{ font-size: 0.72rem; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); }}
  .hw-card .v {{ font-size: 1.05rem; font-weight: 700; margin-top: 4px; }}
  .hw-card .sub {{ font-size: 0.78rem; color: var(--muted); margin-top: 3px; }}
  .bar {{ height: 7px; background: #0a0e14; border-radius: 999px; overflow: hidden; margin-top: 8px; border: 1px solid #222938; }}
  .bar > i {{ display: block; height: 100%; border-radius: 999px; }}

  .layout {{ display: grid; grid-template-columns: 295px 1fr; gap: 18px; align-items: start; }}
  @media (max-width: 980px) {{ .layout {{ grid-template-columns: 1fr; }} }}

  .panel {{
    background: var(--card); border: 1px solid var(--border); border-radius: 16px; padding: 16px;
  }}
  .panel h2 {{
    margin: 0 0 12px; font-size: 0.92rem; text-transform: uppercase;
    letter-spacing: .06em; color: var(--sakura-soft); display: flex; justify-content: space-between; align-items: center;
  }}
  .ctrl {{ margin-bottom: 12px; }}
  .ctrl label {{ display: flex; justify-content: space-between; font-size: 0.8rem; color: var(--muted); margin-bottom: 5px; }}
  .ctrl select, .ctrl input[type="number"], .ctrl input[type="text"] {{
    width: 100%; background: #0c1018; color: var(--text); border: 1px solid var(--border);
    border-radius: 9px; padding: 8px 10px; font-size: 0.86rem; outline: none;
  }}
  .ctrl select:focus, .ctrl input:focus {{ border-color: var(--sakura); }}
  .ctrl input[type="range"] {{ width: 100%; accent-color: var(--sakura); }}
  .row2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }}
  .toggle {{ display: flex; align-items: center; gap: 8px; font-size: 0.82rem; color: var(--text); cursor: pointer; }}
  .toggle input {{ accent-color: var(--sakura); width: 16px; height: 16px; }}
  .btn {{
    width: 100%; padding: 9px 12px; border-radius: 10px; border: 1px solid rgba(255,127,168,.45);
    background: linear-gradient(135deg, rgba(255,127,168,.24), rgba(167,139,250,.18));
    color: #fff; font-weight: 700; cursor: pointer; font-size: 0.86rem;
  }}
  .btn:hover {{ filter: brightness(1.12); }}
  .btn.ghost {{ background: #0c1018; border-color: var(--border); color: var(--muted); font-weight: 600; padding: 5px 10px; width: auto; font-size: 0.76rem; }}
  .btn.ghost:hover {{ color: #fff; border-color: var(--sakura); }}

  .proposals {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 12px; margin-bottom: 16px;
  }}
  .prop-card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 15px; padding: 14px;
    cursor: pointer; transition: border-color .15s, transform .15s, background .15s;
  }}
  .prop-card:hover {{ border-color: var(--sakura); transform: translateY(-1px); background: var(--card-hi); }}
  .prop-card.active {{ border-color: var(--sakura); box-shadow: 0 0 0 1px var(--sakura) inset; background: #1d1b29; }}
  .prop-top {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }}
  .prop-title {{ font-size: 1rem; font-weight: 800; }}
  .prop-metrics {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin-top: 10px; }}
  .metric {{ background: #0c1018; border: 1px solid #202636; border-radius: 9px; padding: 6px 8px; text-align: center; }}
  .metric b {{ display: block; font-size: 0.9rem; }}
  .metric span {{ font-size: 0.68rem; color: var(--muted); text-transform: uppercase; }}
  .prop-reason {{ font-size: 0.76rem; color: var(--muted); margin-top: 8px; }}

  .section-gap {{ margin-bottom: 16px; }}
  .mem-stack {{
    display: flex; height: 22px; border-radius: 10px; overflow: hidden;
    background: #0a0e14; border: 1px solid var(--border); margin: 10px 0;
  }}
  .mem-seg {{ height: 100%; transition: width .25s ease; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 12px; font-size: 0.78rem; color: var(--muted); }}
  .legend i {{ display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 5px; vertical-align: middle; }}

  .param-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
    gap: 8px; margin-top: 12px;
  }}
  .param-chip {{
    background: #0c1018; border: 1px solid #212838; border-radius: 10px; padding: 8px 10px;
  }}
  .param-chip .k {{ font-size: 0.68rem; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; }}
  .param-chip .v {{ font-size: 0.9rem; font-weight: 700; margin-top: 2px; }}

  .tabs {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 10px; }}
  .tab {{
    padding: 6px 12px; border-radius: 9px; border: 1px solid var(--border);
    background: #0c1018; color: var(--muted); font-size: 0.8rem; font-weight: 600; cursor: pointer;
  }}
  .tab.active {{ border-color: var(--sakura); color: #fff; background: var(--sakura-bg); }}
  pre.codebox {{
    margin: 0; background: #090d14; border: 1px solid var(--border); border-radius: 12px;
    padding: 12px 14px; font-family: "JetBrains Mono", Consolas, monospace; font-size: 0.8rem;
    color: #d7e3f4; overflow-x: auto; white-space: pre-wrap; word-break: break-word;
  }}
  .copy-row {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; gap: 8px; }}

  table {{ width: 100%; border-collapse: collapse; font-size: 0.82rem; }}
  th, td {{ padding: 8px 9px; border-bottom: 1px solid #1f2636; text-align: left; }}
  th {{ font-size: 0.72rem; text-transform: uppercase; color: var(--muted); letter-spacing: .05em; }}
  tbody tr {{ cursor: pointer; transition: background .12s; }}
  tbody tr:hover {{ background: rgba(255,127,168,.07); }}
  tbody tr.selected {{ background: rgba(255,127,168,.13); }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .tps-bar {{ display: inline-block; height: 7px; border-radius: 99px; background: linear-gradient(90deg, var(--sakura), var(--purple)); vertical-align: middle; margin-right: 6px; }}

  .heatmap {{ width: 100%; border-collapse: separate; border-spacing: 5px; font-size: 0.76rem; }}
  .hm-cell {{
    border-radius: 8px; padding: 8px 6px; text-align: center; cursor: pointer;
    border: 1px solid rgba(255,255,255,.06); transition: transform .1s, border-color .1s;
  }}
  .hm-cell:hover {{ transform: scale(1.03); border-color: #fff; }}
  .hm-optimal_gpu {{ background: rgba(34,197,94,.2); color: #bbf7d0; }}
  .hm-tight_gpu {{ background: rgba(245,158,11,.22); color: #fde68a; }}
  .hm-hybrid {{ background: rgba(56,189,248,.18); color: #bae6fd; }}
  .hm-cpu_only {{ background: rgba(167,139,250,.18); color: #ddd6fe; }}
  .hm-too_large {{ background: rgba(244,63,94,.16); color: #fecdd3; opacity: .72; }}
  .warn-banner {{
    background: rgba(245,158,11,.1); border: 1px solid rgba(245,158,11,.35);
    color: #fde68a; border-radius: 12px; padding: 10px 14px; font-size: 0.82rem; margin-bottom: 14px;
  }}
  .muted {{ color: var(--muted); font-size: 0.8rem; }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  @media (max-width: 1120px) {{ .two-col {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
<div class="container">
  <header>
    <div class="brand">
      {inline_logo}
      <div>
        <h1>What The <span>LLM</span></h1>
        <p>Physics-based local LLM sizing, KV-cache math, AI harness picker &amp; exact engine tuning</p>
      </div>
    </div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center">
      <span class="pill sakura" id="modeBadge">Real Hardware</span>
      <span class="pill" id="calBadge">Calibration ×1.00</span>
      <button class="btn ghost" id="syncBtn" onclick="syncHf()">Sync Hugging Face</button>
      <button class="btn ghost" onclick="exportJson()">Export JSON</button>
    </div>
  </header>

  <div id="scanFeed" class="panel section-gap" style="padding:12px 16px;font-family:'JetBrains Mono',Consolas,monospace;font-size:0.78rem">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px">
      <b style="color:var(--sakura-soft)">Live Hardware &amp; Data Discovery</b>
      <button class="btn ghost" onclick="runLiveScan()">Rescan Live</button>
    </div>
    <div id="scanSteps" class="muted">Connecting to local sensors...</div>
  </div>
  <div id="warnBox"></div>
  <div class="hw-grid" id="hwGrid"></div>

  <div class="layout">
    <aside class="panel">
      <h2>Parameters <button class="btn ghost" onclick="resetFilters()">Reset</button></h2>

      <div class="ctrl">
        <label>Hardware Preset</label>
        <select id="presetSelect" onchange="applyPreset()">
          <option value="real">My Real PC (auto-detected)</option>
          <option value="rtx3060">RTX 3060 (12 GB) • 32 GB RAM</option>
          <option value="rtx4060ti">RTX 4060 Ti (16 GB) • 32 GB RAM</option>
          <option value="rtx3090">RTX 3090 (24 GB) • 64 GB RAM</option>
          <option value="rtx4090">RTX 4090 (24 GB) • 64 GB RAM</option>
          <option value="rtx5090">RTX 5090 (32 GB) • 128 GB RAM</option>
          <option value="m4pro">Apple M4 Pro (24 GB unified)</option>
          <option value="cpu32">CPU Only • 32 GB RAM</option>
          <option value="custom">Custom Override...</option>
        </select>
      </div>

      <div id="customHwBox" style="display:none;padding:10px;border:1px dashed var(--border);border-radius:10px;margin-bottom:12px;">
        <div class="row2">
          <div class="ctrl"><label>GPU VRAM (GiB)</label><input id="simVram" type="number" step="1" min="0" placeholder="12" oninput="refresh()"/></div>
          <div class="ctrl"><label>GPU BW (GB/s)</label><input id="simBw" type="number" step="10" min="0" placeholder="360" oninput="refresh()"/></div>
        </div>
        <div class="row2">
          <div class="ctrl"><label>RAM (GiB)</label><input id="simRam" type="number" step="4" min="4" placeholder="32" oninput="refresh()"/></div>
          <div class="ctrl"><label>CPU Cores</label><input id="simCores" type="number" step="1" min="1" placeholder="8" oninput="refresh()"/></div>
        </div>
        <label class="toggle"><input type="checkbox" id="simCpuOnly" onchange="refresh()"/> CPU Only (no GPU)</label>
      </div>

      <div class="row2">
        <div class="ctrl">
          <label>Use Case</label>
          <select id="useCase" onchange="refresh()">
            <option value="all">All</option>
            <option value="coding">Coding</option>
            <option value="reasoning">Reasoning</option>
            <option value="general">General</option>
            <option value="vision">Vision</option>
            <option value="fast">Fast</option>
          </select>
        </div>
        <div class="ctrl">
          <label>Priority</label>
          <select id="priority" onchange="refresh()">
            <option value="balanced">Balanced</option>
            <option value="speed">Max Speed</option>
            <option value="quality">Max Quality</option>
            <option value="context">Max Context</option>
          </select>
        </div>
      </div>

      <div class="row2">
        <div class="ctrl">
          <label>Context</label>
          <select id="ctxSize" onchange="refresh()">
            <option value="">Auto (recommended)</option>
            <option value="2048">2k tokens</option>
            <option value="4096">4k tokens</option>
            <option value="8192">8k tokens</option>
            <option value="16384">16k tokens</option>
            <option value="32768">32k tokens</option>
            <option value="65536">64k tokens</option>
            <option value="131072">128k tokens</option>
          </select>
        </div>
        <div class="ctrl">
          <label>KV Cache</label>
          <select id="kvType" onchange="refresh()">
            <option value="">Auto</option>
            <option value="f16">f16 (exact)</option>
            <option value="q8_0">q8_0 (~50% less)</option>
            <option value="q4_0">q4_0 (~72% less)</option>
          </select>
        </div>
      </div>

      <div class="row2">
        <div class="ctrl">
          <label>Engine</label>
          <select id="engine" onchange="renderDetail()">
            <option value="llama.cpp">llama.cpp</option>
            <option value="ollama">Ollama</option>
            <option value="lmstudio">LM Studio</option>
          </select>
        </div>
        <div class="ctrl">
          <label>AI Harness</label>
          <select id="harness" onchange="refreshHarnesses()">
            <option value="auto">Auto (best fit)</option>
            <option value="opencode">OpenCode</option>
            <option value="aider">Aider</option>
            <option value="cline">Cline / Roo Code</option>
            <option value="continue">Continue.dev</option>
            <option value="open-webui">Open WebUI</option>
            <option value="anythingllm">AnythingLLM</option>
            <option value="lmstudio-chat">LM Studio UI</option>
            <option value="goose">Goose</option>
            <option value="cherry-studio">Cherry Studio</option>
            <option value="sillytavern">SillyTavern</option>
          </select>
        </div>
      </div>

      <div class="ctrl">
        <label>VRAM Safety Reserve <span id="vramResVal">0.25 GiB</span></label>
        <input id="vramReserve" type="range" min="0" max="4" step="0.25" value="0.25"
               oninput="document.getElementById('vramResVal').textContent=this.value+' GiB'" onchange="refresh()"/>
      </div>

      <div class="ctrl">
        <label>Parallel Slots (multiplies KV) <span id="parVal">1</span></label>
        <input id="parallel" type="range" min="1" max="8" step="1" value="1"
               oninput="document.getElementById('parVal').textContent=this.value" onchange="refresh()"/>
      </div>

      <div class="ctrl">
        <label class="toggle"><input type="checkbox" id="totalVram" checked onchange="refresh()"/> Use Total VRAM (apps closed)</label>
      </div>
      <div class="ctrl">
        <label class="toggle"><input type="checkbox" id="includeTooLarge" onchange="refresh()"/> Show models that don't fit</label>
      </div>

      <button class="btn" onclick="refresh()">Recalculate</button>
    </aside>

    <main>
      <div class="panel section-gap" style="padding:12px 14px">
        <form onsubmit="runResearch(event)" style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
          <input id="researchInput" type="text" placeholder="Research any model (e.g. gemma 4 12b, qwen4, gpt-oss-20b, deepseek r1)..."
                 style="flex:1;min-width:220px;background:#0c1018;color:var(--text);border:1px solid var(--border);border-radius:10px;padding:9px 12px;font-size:0.88rem;outline:none"/>
          <button class="btn" style="width:auto;padding:9px 16px" type="submit">Check Compatibility</button>
          <button class="btn ghost" id="clearResearchBtn" type="button" style="display:none" onclick="clearResearch()">Clear</button>
        </form>
        <div id="researchResults" style="margin-top:10px;display:none"></div>
      </div>

      <div class="proposals" id="proposals"></div>

      <div class="panel section-gap" id="detailPanel" style="display:none">
        <h2 id="detailTitle">Selected Configuration</h2>
        <div class="mem-stack" id="memStack"></div>
        <div class="legend" id="memLegend"></div>
        <div class="param-grid" id="paramGrid"></div>

        <div style="margin-top:16px">
          <div class="tabs" id="engineTabs">
            <button class="tab active" data-tab="llama.cpp" onclick="switchTab('llama.cpp')">llama.cpp</button>
            <button class="tab" data-tab="ollama" onclick="switchTab('ollama')">Ollama</button>
            <button class="tab" data-tab="lmstudio" onclick="switchTab('lmstudio')">LM Studio</button>
            <button class="tab" data-tab="harness" onclick="switchTab('harness')">AI Harness</button>
          </div>
          <div class="copy-row">
            <span class="muted" id="cmdHint">Ready-to-run command tailored to your exact hardware</span>
            <button class="btn ghost" id="copyBtn" onclick="copyCmd()">Copy</button>
          </div>
          <pre class="codebox" id="cmdBox"></pre>
        </div>
      </div>

      <div class="two-col section-gap">
        <div class="panel">
          <h2>Quant × KV Cache Heatmap <span class="muted" id="hmModel"></span></h2>
          <div id="heatmapBox" style="overflow-x:auto"></div>
        </div>
        <div class="panel">
          <h2>All Compatible Models <span class="muted" id="countLabel"></span></h2>
          <div style="overflow-x:auto;max-height:420px">
            <table>
              <thead>
                <tr>
                  <th>Model</th><th>Quant</th><th>Ctx/KV</th><th>GPU</th><th class="num">VRAM</th><th class="num">Tok/s</th><th>Mode</th><th class="num">Score</th>
                </tr>
              </thead>
              <tbody id="modelRows"></tbody>
            </table>
          </div>
        </div>
      </div>

      <div class="panel section-gap">
        <h2>Recommended Launcher Apps &amp; Orchestrators <span class="muted">matched to your hardware</span></h2>
        <div class="proposals" id="appsBox" style="margin-bottom:0"></div>
      </div>

      <div class="panel section-gap">
        <h2>Side-by-Side Compare &amp; Media AI (Image / Video / Audio / Embeddings)</h2>
        <div class="two-col">
          <div>
            <div style="display:flex;gap:8px;margin-bottom:10px;flex-wrap:wrap">
              <input id="vsA" type="text" value="qwen3.5-4b" style="flex:1;min-width:110px;background:#0c1018;color:var(--text);border:1px solid var(--border);border-radius:8px;padding:7px 9px"/>
              <span class="muted" style="align-self:center">vs</span>
              <input id="vsB" type="text" value="gemma4-e2b" style="flex:1;min-width:110px;background:#0c1018;color:var(--text);border:1px solid var(--border);border-radius:8px;padding:7px 9px"/>
              <button class="btn ghost" onclick="runVs()">Compare</button>
            </div>
            <div id="vsBox" class="muted">Click Compare to pit any two models side by side.</div>
          </div>
          <div style="overflow-x:auto;max-height:260px">
            <table>
              <thead><tr><th>Media Model</th><th>Type</th><th class="num">VRAM</th><th>Status</th><th>Speed</th></tr></thead>
              <tbody id="mediaRows"></tbody>
            </table>
          </div>
        </div>
      </div>
    </main>
  </div>
</div>

<script>
const TIER_LABEL = {{
  optimal_gpu: ['100% GPU', 'green'],
  tight_gpu: ['GPU (tight)', 'yellow'],
  hybrid: ['Hybrid', 'cyan'],
  cpu_only: ['CPU Only', 'sakura'],
  too_large: ['Too Large', 'red'],
}};
const PRESETS = {{
  rtx3060: {{ gpu_name: 'RTX 3060', gpu_vram: 12, gpu_bw: 360, ram: 32, cpu_cores: 6 }},
  rtx4060ti: {{ gpu_name: 'RTX 4060 Ti', gpu_vram: 16, gpu_bw: 288, ram: 32, cpu_cores: 8 }},
  rtx3090: {{ gpu_name: 'RTX 3090', gpu_vram: 24, gpu_bw: 936, ram: 64, cpu_cores: 12 }},
  rtx4090: {{ gpu_name: 'RTX 4090', gpu_vram: 24, gpu_bw: 1008, ram: 64, cpu_cores: 16 }},
  rtx5090: {{ gpu_name: 'RTX 5090', gpu_vram: 32, gpu_bw: 1792, ram: 128, cpu_cores: 16 }},
  m4pro: {{ gpu_name: 'M4 Pro', gpu_vram: 18, gpu_bw: 273, ram: 24, cpu_cores: 12 }},
  cpu32: {{ cpu_only: true, ram: 32, cpu_cores: 8 }},
}};

let state = {{ data: null, selected: null, activeTab: 'llama.cpp', harnesses: [], matrix: null }};

function buildParams() {{
  const p = new URLSearchParams();
  const preset = document.getElementById('presetSelect').value;
  if (preset !== 'real' && preset !== 'custom' && PRESETS[preset]) {{
    Object.entries(PRESETS[preset]).forEach(([k, v]) => p.set(k, v));
  }} else if (preset === 'custom') {{
    const map = [['simVram','gpu_vram'],['simBw','gpu_bw'],['simRam','ram'],['simCores','cpu_cores']];
    map.forEach(([id, key]) => {{ const v = document.getElementById(id).value; if (v) p.set(key, v); }});
    if (document.getElementById('simCpuOnly').checked) p.set('cpu_only', '1');
  }}
  p.set('use_case', document.getElementById('useCase').value);
  p.set('priority', document.getElementById('priority').value);
  const ctx = document.getElementById('ctxSize').value; if (ctx) p.set('ctx', ctx);
  const kv = document.getElementById('kvType').value; if (kv) p.set('kv', kv);
  p.set('vram_reserve', document.getElementById('vramReserve').value);
  p.set('parallel', document.getElementById('parallel').value);
  p.set('total_vram', document.getElementById('totalVram').checked ? '1' : '0');
  if (document.getElementById('includeTooLarge').checked) p.set('all', '1');
  return p;
}}

function applyPreset() {{
  const preset = document.getElementById('presetSelect').value;
  document.getElementById('customHwBox').style.display = preset === 'custom' ? 'block' : 'none';
  document.getElementById('modeBadge').textContent = preset === 'real' ? 'Real Hardware' : 'Simulated Profile';
  refresh();
}}

function resetFilters() {{
  document.getElementById('presetSelect').value = 'real';
  document.getElementById('customHwBox').style.display = 'none';
  document.getElementById('useCase').value = 'all';
  document.getElementById('priority').value = 'balanced';
  document.getElementById('ctxSize').value = '';
  document.getElementById('kvType').value = '';
  document.getElementById('vramReserve').value = '0.25';
  document.getElementById('vramResVal').textContent = '0.25 GiB';
  document.getElementById('parallel').value = '1';
  document.getElementById('parVal').textContent = '1';
  document.getElementById('totalVram').checked = true;
  document.getElementById('includeTooLarge').checked = false;
  document.getElementById('modeBadge').textContent = 'Real Hardware';
  refresh();
}}

async function refresh() {{
  const p = buildParams();
  const res = await fetch('/api/recommend?' + p.toString());
  state.data = await res.json();
  renderHardware(state.data.hardware, state.data.config);
  renderProposals(state.data.proposals);
  renderTable(state.data.recommendations);
  const next = state.selected
    ? (state.data.recommendations.find(r => r.model.id === state.selected.model.id) || state.data.recommendations[0])
    : (state.data.proposals[0]?.fit || state.data.recommendations[0]);
  if (next) selectFit(next);
  refreshApps();
  refreshMedia();
}}

async function refreshMedia() {{
  const p = buildParams();
  const res = await fetch('/api/media?' + p.toString());
  const d = await res.json();
  const el = document.getElementById('mediaRows');
  if (!el) return;
  el.innerHTML = (d.media || []).map(r => {{
    const [lbl, cls] = TIER_LABEL[r.fit_tier] || [r.fit_tier, ''];
    return `<tr><td><b>${{r.model.name}}</b><br><span class="muted">${{r.model.recommended_tool}}</span></td><td>${{r.model.category}}</td><td class="num">${{r.model.vram_required_gib.toFixed(1)}}G</td><td><span class="pill ${{cls}}">${{lbl}}</span></td><td class="muted">${{r.estimated_speed}}</td></tr>`;
  }}).join('');
}}

async function runVs() {{
  const p = buildParams();
  p.set('a', document.getElementById('vsA').value.trim());
  p.set('b', document.getElementById('vsB').value.trim());
  const box = document.getElementById('vsBox');
  box.textContent = 'Comparing...';
  const res = await fetch('/api/vs?' + p.toString());
  const d = await res.json();
  if (d.error) {{ box.textContent = 'Error: ' + d.error; return; }}
  const a = d.model_a, b = d.model_b;
  box.innerHTML = `<table><thead><tr><th>Metric</th><th class="num">${{a.model.name}}</th><th class="num">${{b.model.name}}</th></tr></thead><tbody>
    <tr><td>Quant</td><td class="num">${{a.quant.name}}</td><td class="num">${{b.quant.name}}</td></tr>
    <tr><td>GPU / VRAM</td><td class="num">${{a.n_gpu_layers}}/${{a.total_layers}} • ${{a.memory.gpu_total_gib.toFixed(1)}}G</td><td class="num">${{b.n_gpu_layers}}/${{b.total_layers}} • ${{b.memory.gpu_total_gib.toFixed(1)}}G</td></tr>
    <tr><td>Decode Speed</td><td class="num"><b>${{a.speed.decode_tps.toFixed(1)}} t/s</b></td><td class="num"><b>${{b.speed.decode_tps.toFixed(1)}} t/s</b></td></tr>
    <tr><td>Temp / MaxGPU Ctx</td><td class="num">${{a.sampling?.temperature ?? '—'}} / ${{Math.round((a.max_gpu_ctx||0)/1024)}}k</td><td class="num">${{b.sampling?.temperature ?? '—'}} / ${{Math.round((b.max_gpu_ctx||0)/1024)}}k</td></tr>
    <tr><td>Score</td><td class="num"><b>${{a.score.toFixed(0)}}</b></td><td class="num"><b>${{b.score.toFixed(0)}}</b></td></tr>
  </tbody></table>`;
}}

async function refreshApps() {{
  const p = buildParams();
  const res = await fetch('/api/apps?' + p.toString());
  const d = await res.json();
  const box = document.getElementById('appsBox');
  if (!box) return;
  box.innerHTML = (d.apps || []).slice(0, 6).map(r => {{
    const a = r.app;
    const badge = r.installed ? '<span class="pill green">Installed</span>' : `<span class="pill">${{a.category}}</span>`;
    return `<div class="prop-card" style="cursor:default">
      <div class="prop-top">${{badge}}<span class="muted">★ ${{r.score.toFixed(0)}}</span></div>
      <div class="prop-title">${{a.name}}</div>
      <div class="prop-reason">${{a.best_for}}</div>
      <div class="muted" style="margin-top:8px">${{r.fit_note}}</div>
      <div class="muted" style="margin-top:6px;font-family:monospace;font-size:.74rem">${{a.local_api || a.install_cmd}}</div>
    </div>`;
  }}).join('');
}}

function renderHardware(hw, cfg) {{
  document.getElementById('calBadge').textContent = 'Calibration ×' + (cfg?.calibration_factor ?? 1).toFixed(2);
  const warns = [];
  if (hw.ram.layout_note) {{
    warns.push(hw.ram.layout_note);
  }}
  if (hw.ram.ddr_generation === 'DDR4' && hw.ram.speed_mt_s && hw.ram.speed_mt_s <= 2400) {{
    warns.push(`RAM is running at DDR4 ${{hw.ram.speed_mt_s}} MT/s — enable XMP/DOCP in BIOS to boost hybrid/CPU offload.`);
  }}
  if (hw.disk.free_gib > 0 && hw.disk.free_gib < 25) {{
    warns.push(`Low free disk space on ${{hw.disk.path}} (${{hw.disk.free_gib.toFixed(1)}} GiB free).`);
  }}
  document.getElementById('warnBox').innerHTML = warns.length
    ? `<div class="warn-banner">⚠️ ${{warns.join(' &nbsp;•&nbsp; ')}}</div>` : '';

  const gpu = hw.gpus?.[0];
  const gpuPct = gpu && gpu.vram_total_gib > 0 ? Math.min(100, (gpu.vram_used_gib / gpu.vram_total_gib) * 100) : 0;
  const ramPct = hw.ram.total_gib > 0 ? Math.min(100, ((hw.ram.total_gib - hw.ram.available_gib) / hw.ram.total_gib) * 100) : 0;
  const rt = Object.entries(hw.runtimes || {{}}).filter(([,v]) => v).map(([k]) => k.replace('_path','')).join(', ') || 'None detected';
  const gpuLive = gpu ? `${{gpu.vram_free_gib.toFixed(2)}} / ${{gpu.vram_total_gib.toFixed(2)}} GiB free • ${{gpu.bandwidth_gbps.toFixed(0)}} GB/s${{gpu.temp_c!=null ? ' • '+gpu.temp_c+'°C' : ''}}${{gpu.utilization_pct!=null ? ' • '+gpu.utilization_pct+'% util' : ''}} • ${{gpu.source_tool || 'gpu'}}` : 'No dedicated GPU';
  document.getElementById('hwGrid').innerHTML = `
    <div class="hw-card">
      <div class="k">GPU &amp; VRAM</div>
      <div class="v">${{gpu ? gpu.name : 'CPU Only'}}</div>
      <div class="sub">${{gpuLive}}</div>
      <div class="bar"><i style="width:${{gpuPct.toFixed(0)}}%;background:linear-gradient(90deg,var(--sakura),var(--purple))"></i></div>
    </div>
    <div class="hw-card">
      <div class="k">System RAM</div>
      <div class="v">${{hw.ram.total_gib.toFixed(1)}} GiB ${{hw.ram.ddr_generation || ''}}</div>
      <div class="sub">${{hw.ram.available_gib.toFixed(1)}} GiB free • ${{hw.ram.speed_mt_s || '?'}} MT/s • ~${{hw.ram.bandwidth_gbps.toFixed(1)}} GB/s</div>
      <div class="bar"><i style="width:${{ramPct.toFixed(0)}}%;background:linear-gradient(90deg,var(--cyan),#818cf8)"></i></div>
    </div>
    <div class="hw-card">
      <div class="k">CPU &amp; SIMD</div>
      <div class="v">${{hw.cpu.physical_cores}} cores / ${{hw.cpu.logical_cores}} threads</div>
      <div class="sub">${{hw.cpu.name}} • ${{[hw.cpu.avx2?'AVX2':'', hw.cpu.avx512?'AVX-512':''].filter(Boolean).join(', ') || 'std'}}</div>
    </div>
    <div class="hw-card">
      <div class="k">Storage &amp; Runtimes</div>
      <div class="v">${{hw.disk.free_gib.toFixed(1)}} GiB free</div>
      <div class="sub">${{hw.disk.path}} • Detected: ${{rt}}</div>
    </div>`;
}}

function renderProposals(props) {{
  const box = document.getElementById('proposals');
  if (!props.length) {{ box.innerHTML = ''; return; }}
  box.innerHTML = props.map((pr, idx) => {{
    const f = pr.fit;
    const [lbl, cls] = TIER_LABEL[f.fit_tier] || [f.fit_tier, ''];
    const ctxK = f.ctx_size >= 1024 ? Math.round(f.ctx_size/1024)+'k' : f.ctx_size;
    return `
      <div class="prop-card" data-idx="${{idx}}" onclick="selectFit(state.data.proposals[${{idx}}].fit)">
        <div class="prop-top">
          <span class="pill sakura">${{pr.label}}</span>
          <span class="pill ${{cls}}">${{lbl}}</span>
        </div>
        <div class="prop-title">${{f.model.name}}</div>
        <div class="muted">${{f.quant.name}} • ${{ctxK}} ctx • KV ${{f.kv_cache_type}}</div>
        <div class="prop-metrics">
          <div class="metric"><b>${{f.speed.decode_tps.toFixed(1)}}</b><span>tok/s</span></div>
          <div class="metric"><b>${{f.memory.gpu_total_gib.toFixed(1)}}G</b><span>VRAM</span></div>
          <div class="metric"><b>${{f.score.toFixed(0)}}</b><span>score</span></div>
        </div>
        <div class="prop-reason">${{pr.reason}}</div>
      </div>`;
  }}).join('');
}}

function renderTable(list) {{
  document.getElementById('countLabel').textContent = `${{list.length}} models`;
  const maxTps = Math.max(10, ...list.map(r => r.speed.decode_tps));
  document.getElementById('modelRows').innerHTML = list.map((r, i) => {{
    const [lbl, cls] = TIER_LABEL[r.fit_tier] || [r.fit_tier, ''];
    const ctxK = r.ctx_size >= 1024 ? Math.round(r.ctx_size/1024)+'k' : r.ctx_size;
    const w = Math.min(72, Math.max(6, (r.speed.decode_tps / maxTps) * 72));
    const sel = state.selected && state.selected.model.id === r.model.id ? 'selected' : '';
    return `<tr class="${{sel}}" onclick="selectFit(state.data.recommendations[${{i}}])">
      <td><b>${{r.model.name}}</b><br><span class="muted">${{r.model.params_b.toFixed(1)}}B${{r.model.is_moe ? ' MoE' : ''}}</span></td>
      <td>${{r.quant.name}}</td>
      <td>${{ctxK}}/${{r.kv_cache_type}}</td>
      <td>${{r.n_gpu_layers}}/${{r.total_layers}}</td>
      <td class="num">${{r.n_gpu_layers>0 ? r.memory.gpu_total_gib.toFixed(1)+'G' : '—'}}</td>
      <td class="num"><span class="tps-bar" style="width:${{w.toFixed(0)}}px"></span>${{r.speed.decode_tps.toFixed(1)}}</td>
      <td><span class="pill ${{cls}}">${{lbl}}</span></td>
      <td class="num"><b>${{r.score.toFixed(0)}}</b></td>
    </tr>`;
  }}).join('');
}}

async function selectFit(fit) {{
  state.selected = fit;
  document.getElementById('detailPanel').style.display = 'block';
  renderDetail();
  await Promise.all([refreshMatrix(fit.model.id), refreshHarnesses()]);
}}

function renderDetail() {{
  const f = state.selected;
  if (!f) return;
  const m = f.memory, s = f.speed;
  const [lbl, cls] = TIER_LABEL[f.fit_tier] || [f.fit_tier, ''];
  document.getElementById('detailTitle').innerHTML =
    `<span>${{f.model.name}} — ${{f.quant.name}} (${{f.ctx_size}} ctx)</span> <span class="pill ${{cls}}">${{lbl}} • ${{f.score.toFixed(0)}}/100</span>`;

  const budget = Math.max(f.vram_budget_gib, m.gpu_total_gib, 0.1);
  const seg = (val, color) => val > 0 ? `<div class="mem-seg" style="width:${{(val/budget*100).toFixed(2)}}%;background:${{color}}"></div>` : '';
  const free = Math.max(0, f.vram_budget_gib - m.gpu_total_gib);
  const mm = m.mmproj_gib || 0;
  document.getElementById('memStack').innerHTML =
    seg(m.gpu_weights_gib, '#ff7fa8') +
    seg(m.gpu_kv_gib, '#38bdf8') +
    seg(f.n_gpu_layers > 0 ? mm : 0, '#f472b6') +
    seg(f.n_gpu_layers > 0 ? m.compute_buffer_gib : 0, '#a78bfa') +
    seg(m.runtime_overhead_gib, '#f59e0b') +
    seg(free, 'rgba(34,197,94,.22)');

  document.getElementById('memLegend').innerHTML = `
    <span><i style="background:#ff7fa8"></i>Weights ${{m.weights_gib.toFixed(2)}} GiB</span>
    <span><i style="background:#38bdf8"></i>KV Cache ${{m.kv_cache_gib.toFixed(2)}} GiB</span>
    ${{mm > 0 ? `<span><i style="background:#f472b6"></i>MMProj ${{mm.toFixed(2)}} GiB</span>` : ''}}
    <span><i style="background:#a78bfa"></i>Compute ${{m.compute_buffer_gib.toFixed(2)}} GiB</span>
    <span><i style="background:#f59e0b"></i>Overhead ${{m.runtime_overhead_gib.toFixed(2)}} GiB</span>
    <span><i style="background:rgba(34,197,94,.5)"></i>Free VRAM ${{free.toFixed(2)}} GiB</span>`;

  const sm = f.sampling || {{}};
  const mgCtx = f.max_gpu_ctx ? (f.max_gpu_ctx >= 1024 ? Math.round(f.max_gpu_ctx/1024)+'k' : f.max_gpu_ctx) : '—';
  const params = [
    ['Real BPW', `${{f.quant.bpw.toFixed(2)}} bits/wt`],
    ['Attention', `${{f.model.attention_type.toUpperCase()}} (${{f.model.n_layers}}L × ${{f.model.n_kv_heads}}kv)`],
    ['KV / Token', `${{(m.bytes_per_token_kv/1024).toFixed(1)}} KiB (${{f.kv_cache_type}})`],
    ['Max 100%-GPU Ctx', mgCtx],
    ['Flash Attention', f.flash_attn ? 'ON' : 'OFF'],
    ['GPU Offload', `${{f.n_gpu_layers}} / ${{f.total_layers}} layers`],
    ['Decode Speed', `${{s.decode_tps.toFixed(1)}} t/s (${{s.decode_tps_low.toFixed(0)}}–${{s.decode_tps_high.toFixed(0)}})`],
    ['Prefill Speed', `~${{s.prefill_tps.toFixed(0)}} tok/s`],
    ['Bottleneck', s.bottleneck.replace('_',' ')],
    ['Eff. GPU BW', `${{s.effective_gpu_bw_gbps.toFixed(0)}} GB/s`],
    ['Temperature', sm.temperature ?? '—'],
    ['Top-P / Top-K', sm.top_p != null ? `${{sm.top_p}} / ${{sm.top_k}}` : '—'],
    ['Min-P / Rep Pen', sm.min_p != null ? `${{sm.min_p}} / ${{sm.repeat_penalty}}` : '—'],
    ['VRAM Budget', `${{f.vram_budget_gib.toFixed(2)}} GiB (${{f.vram_utilization_pct.toFixed(0)}}% used)`],
    ['RAM Offload', `${{m.ram_total_gib.toFixed(2)}} / ${{f.ram_budget_gib.toFixed(1)}} GiB`],
  ];
  document.getElementById('paramGrid').innerHTML = params.map(([k,v]) =>
    `<div class="param-chip"><div class="k">${{k}}</div><div class="v">${{v}}</div></div>`).join('') +
    (sm.note ? `<div class="muted" style="grid-column:1/-1;margin-top:4px">💡 <b>Sampling tip:</b> ${{sm.note}}</div>` : '');

  switchTab(state.activeTab);
}}

function switchTab(tab) {{
  state.activeTab = tab;
  document.querySelectorAll('#engineTabs .tab').forEach(el => el.classList.toggle('active', el.dataset.tab === tab));
  const f = state.selected;
  if (!f) return;
  const box = document.getElementById('cmdBox');
  const hint = document.getElementById('cmdHint');
  if (tab === 'harness') {{
    const top = state.harnesses[0];
    if (!top) {{ box.textContent = 'Loading harness...'; return; }}
    hint.textContent = `${{top.harness.name}} (${{top.harness.category}}) — ${{top.installed ? 'Detected on your PC' : 'Install command included'}}`;
    box.textContent = `# Install\\n${{top.harness.install_cmd}}\\n\\n# Run / Wire\\n${{top.setup_cmd}}${{top.env_hint ? '\\n' + top.env_hint : ''}}\\n\\n` +
      top.notes.map(n => `# ${{n}}`).join('\\n');
  }} else {{
    const rec = f.recommendations?.[tab];
    if (!rec) {{ box.textContent = 'No config available.'; return; }}
    hint.textContent = `Exact tuned config for ${{rec.engine}}`;
    box.textContent = rec.command + (rec.extra_config ? '\\n\\n' + rec.extra_config : '') +
      (rec.notes?.length ? '\\n\\n' + rec.notes.map(n => '# ' + n).join('\\n') : '');
  }}
}}

async function refreshHarnesses() {{
  const p = buildParams();
  p.set('engine', document.getElementById('engine').value);
  p.set('harness', document.getElementById('harness').value);
  if (state.selected) p.set('model', state.selected.model.id);
  const res = await fetch('/api/harnesses?' + p.toString());
  const d = await res.json();
  state.harnesses = d.harnesses || [];
  if (state.activeTab === 'harness') switchTab('harness');
}}

async function refreshMatrix(modelId) {{
  const p = buildParams();
  p.set('model', modelId);
  const res = await fetch('/api/compare?' + p.toString());
  state.matrix = await res.json();
  document.getElementById('hmModel').textContent = `${{state.matrix.model.name}} @ ${{state.matrix.ctx_size}} ctx`;
  const cells = state.matrix.cells;
  const quants = state.matrix.quants;
  const kvs = state.matrix.kv_types;
  let html = '<table class="heatmap"><thead><tr><th>Quant</th>' + kvs.map(k => `<th style="text-align:center">KV ${{k}}</th>`).join('') + '</tr></thead><tbody>';
  quants.forEach(q => {{
    html += `<tr><td><b>${{q}}</b></td>`;
    kvs.forEach(kv => {{
      const c = cells.find(x => x.quant.name === q && x.kv_cache_type === kv);
      if (!c) {{ html += '<td></td>'; return; }}
      const idx = cells.indexOf(c);
      html += `<td class="hm-cell hm-${{c.fit_tier}}" onclick="pickCell(${{idx}})"><b>${{c.speed.decode_tps.toFixed(1)}} t/s</b><br>${{c.n_gpu_layers}}/${{c.total_layers}} GPU • ${{c.memory.total_gib.toFixed(1)}}G</td>`;
    }});
    html += '</tr>';
  }});
  html += '</tbody></table>';
  document.getElementById('heatmapBox').innerHTML = html;
}}

function pickCell(idx) {{
  const cell = state.matrix?.cells?.[idx];
  if (cell) selectFit(cell);
}}

function copyCmd() {{
  navigator.clipboard.writeText(document.getElementById('cmdBox').textContent);
  const b = document.getElementById('copyBtn');
  b.textContent = 'Copied!';
  setTimeout(() => b.textContent = 'Copy', 1200);
}}

function exportJson() {{
  if (!state.data) return;
  const blob = new Blob([JSON.stringify(state.data, null, 2)], {{ type: 'application/json' }});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'what-the-llm-report.json';
  a.click();
}}

async function syncHf() {{
  const btn = document.getElementById('syncBtn');
  btn.textContent = 'Syncing HF...';
  btn.disabled = true;
  try {{
    const res = await fetch('/api/sync');
    const data = await res.json();
    if (data.error) throw new Error(data.error);
    btn.textContent = `Synced ${{data.count}} HF!`;
    await refresh();
  }} catch (e) {{
    btn.textContent = 'Sync failed';
    alert('Hugging Face sync failed: ' + e.message);
  }} finally {{
    btn.disabled = false;
    setTimeout(() => btn.textContent = 'Sync Hugging Face', 2500);
  }}
}}

async function runResearch(ev) {{
  ev.preventDefault();
  const q = document.getElementById('researchInput').value.trim();
  if (!q) return;
  const box = document.getElementById('researchResults');
  box.style.display = 'block';
  box.innerHTML = '<div class="muted">Searching local catalog &amp; Hugging Face Hub...</div>';
  document.getElementById('clearResearchBtn').style.display = 'inline-flex';
  const p = buildParams();
  p.set('q', q);
  try {{
    const res = await fetch('/api/research?' + p.toString());
    const data = await res.json();
    state.researchVerdicts = data.verdicts || [];
    if (!state.researchVerdicts.length) {{
      box.innerHTML = `<div class="muted">No matching models found for "<b>${{q}}</b>".</div>`;
      return;
    }}
    box.innerHTML = '<div class="proposals" style="margin-bottom:0">' + state.researchVerdicts.map((v, i) => {{
      const f = v.fit;
      const [, cls] = TIER_LABEL[f.fit_tier] || ['', ''];
      const mg = f.max_gpu_ctx ? Math.round(f.max_gpu_ctx/1024)+'k' : '—';
      const temp = f.sampling?.temperature ?? '—';
      return `<div class="prop-card" onclick="selectFit(state.researchVerdicts[${{i}}].fit)">
        <div class="prop-top">
          <span class="pill ${{cls}}">${{v.verdict}}</span>
          <span class="pill">${{v.origin === 'huggingface' ? 'HF Live' : 'Catalog'}}</span>
        </div>
        <div class="prop-title">${{f.model.name}}</div>
        <div class="muted">${{f.quant.name}} • Max GPU ctx: ${{mg}} • Temp: ${{temp}}</div>
        <div class="prop-metrics">
          <div class="metric"><b>${{f.speed.decode_tps.toFixed(1)}}</b><span>tok/s</span></div>
          <div class="metric"><b>${{f.n_gpu_layers}}/${{f.total_layers}}</b><span>GPU</span></div>
          <div class="metric"><b>${{f.memory.gpu_total_gib.toFixed(1)}}G</b><span>VRAM</span></div>
        </div>
        <div class="prop-reason">${{v.summary}}</div>
      </div>`;
    }}).join('') + '</div>';
    selectFit(state.researchVerdicts[0].fit);
  }} catch (e) {{
    box.innerHTML = `<div class="warn-banner">Research failed: ${{e.message}}</div>`;
  }}
}}

function clearResearch() {{
  document.getElementById('researchInput').value = '';
  document.getElementById('researchResults').style.display = 'none';
  document.getElementById('clearResearchBtn').style.display = 'none';
}}

function runLiveScan() {{
  const box = document.getElementById('scanSteps');
  box.innerHTML = '';
  const es = new EventSource('/api/scan-stream');
  es.onmessage = (ev) => {{
    const d = JSON.parse(ev.data);
    if (d.done) {{
      es.close();
      box.innerHTML += `<div style="color:#86efac;margin-top:4px">✓ Live scan complete — all telemetry verified directly from OS sensors.</div>`;
      refresh();
      return;
    }}
    box.innerHTML += `<div><span style="color:#86efac">✓</span> <b>${{d.step.toUpperCase()}}</b>: ${{d.detail}} <span class="muted">(${{d.ms}} ms)</span></div>`;
  }};
  es.onerror = () => {{ es.close(); refresh(); }};
}}

runLiveScan();
</script>
</body>
</html>"""


def create_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """Create the local dashboard HTTP server (cached base hardware scan)."""
    cfg0 = load_config()
    maybe_auto_sync(cfg0.auto_sync_hf, cfg0.hf_cache_ttl_hours, cfg0.registry_url)
    base_hw = detect_hardware()
    html_bytes = _render_html(_load_logo_svg()).encode("utf-8")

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
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            cfg = load_config()
            try:
                if parsed.path in ("/", "/index.html"):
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
                    for key, detail, ms, _ in detect_hardware_steps(disk_path=cfg.disk_path):
                        ev = json.dumps({"step": key, "detail": detail, "ms": ms}, ensure_ascii=False)
                        self.wfile.write(f"data: {ev}\n\n".encode("utf-8"))
                        self.wfile.flush()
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
