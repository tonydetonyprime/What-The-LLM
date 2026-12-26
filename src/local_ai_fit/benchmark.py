"""Optional real-world micro-benchmark integration.

Uses locally installed `llama-bench` or `ollama` (if present) to measure
actual prompt-processing (pp) and token-generation (tg) speeds so estimates
can be calibrated to the exact machine.
"""

from __future__ import annotations

import json
import re
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any

from .models import HardwareInfo


@dataclass(slots=True)
class BenchmarkResult:
    engine: str
    model: str
    prefill_tps: float | None
    decode_tps: float | None
    duration_s: float
    raw_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_llama_bench(hw: HardwareInfo, gguf_path: str, ctx_tokens: int = 512, gen_tokens: int = 128) -> BenchmarkResult:
    """Run llama-bench on a local GGUF file."""
    bench_bin = hw.runtimes.llama_bench_path
    if not bench_bin:
        raise RuntimeError("llama-bench was not found in PATH. Install llama.cpp to run GGUF benchmarks.")
    t0 = time.perf_counter()
    cmd = [
        bench_bin,
        "-m", gguf_path,
        "-p", str(ctx_tokens),
        "-n", str(gen_tokens),
        "-t", str(max(1, hw.cpu.physical_cores)),
        "-ngl", "99",
        "-o", "json",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
    elapsed = time.perf_counter() - t0
    if res.returncode != 0:
        raise RuntimeError(f"llama-bench failed (exit {res.returncode}): {res.stderr.strip()}")

    prefill_tps: float | None = None
    decode_tps: float | None = None
    try:
        rows = json.loads(res.stdout)
        for row in rows:
            if row.get("n_prompt", 0) > 0 and row.get("n_gen", 0) == 0:
                prefill_tps = round(float(row.get("avg_ts", 0.0)), 2)
            elif row.get("n_gen", 0) > 0 and row.get("n_prompt", 0) == 0:
                decode_tps = round(float(row.get("avg_ts", 0.0)), 2)
    except (json.JSONDecodeError, ValueError, TypeError):
        # Fallback regex for older llama-bench output
        m_pp = re.search(r"pp\d+\s*\|\s*([\d.]+)", res.stdout)
        m_tg = re.search(r"tg\d+\s*\|\s*([\d.]+)", res.stdout)
        if m_pp:
            prefill_tps = float(m_pp.group(1))
        if m_tg:
            decode_tps = float(m_tg.group(1))

    return BenchmarkResult(
        engine="llama.cpp",
        model=gguf_path,
        prefill_tps=prefill_tps,
        decode_tps=decode_tps,
        duration_s=round(elapsed, 2),
        raw_note=f"p={ctx_tokens}, n={gen_tokens}, t={hw.cpu.physical_cores}",
    )


def run_ollama_bench(model_tag: str, host: str = "http://127.0.0.1:11434") -> BenchmarkResult:
    """Measure real prefill and decode TPS against a running local Ollama server."""
    payload = {
        "model": model_tag,
        "prompt": (
            "Write a clear, concise technical explanation of how memory bandwidth "
            "affects autoregressive large language model token generation speed."
        ),
        "stream": False,
        "options": {"num_predict": 128, "temperature": 0.0},
    }
    req = urllib.request.Request(
        url=f"{host.rstrip('/')}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Could not reach Ollama at {host}. Make sure Ollama is running (`ollama serve`). ({exc})"
        ) from exc
    elapsed = time.perf_counter() - t0

    eval_count = float(data.get("eval_count") or 0.0)
    eval_ns = float(data.get("eval_duration") or 0.0)
    prompt_count = float(data.get("prompt_eval_count") or 0.0)
    prompt_ns = float(data.get("prompt_eval_duration") or 0.0)

    decode_tps = round(eval_count / (eval_ns / 1e9), 2) if eval_ns > 0 else None
    prefill_tps = round(prompt_count / (prompt_ns / 1e9), 2) if prompt_ns > 0 else None

    return BenchmarkResult(
        engine="ollama",
        model=model_tag,
        prefill_tps=prefill_tps,
        decode_tps=decode_tps,
        duration_s=round(elapsed, 2),
        raw_note=f"prompt_tokens={int(prompt_count)}, gen_tokens={int(eval_count)}",
    )
