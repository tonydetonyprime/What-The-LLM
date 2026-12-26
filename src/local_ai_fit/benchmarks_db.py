"""Benchmark quality-score lookup (LiveBench / Arena / coding reference tiers).

Provides transparent `score_source` tagging (`benchmark` vs `estimated`) so
users can distinguish curated benchmark anchors from parameter-scaled estimates.
"""

from __future__ import annotations

import re

# Normalized substring -> approximate composite quality score (0..100).
# Anchored on relative 2025-2026 open-weight public evaluation tiers (LiveBench / Arena / SWE).
_BENCHMARK_ANCHORS: tuple[tuple[str, float], ...] = (
    ("deepseek-r1-671b", 99.0),
    ("deepseek-v4", 99.0),
    ("qwen4-35b-a3b", 97.0),
    ("qwen3.8-27b", 96.5),
    ("qwen3.5-35b-a3b", 96.0),
    ("qwen3.5-27b", 95.0),
    ("qwen3-235b", 98.0),
    ("gpt-oss-120b", 97.5),
    ("gpt-oss-20b", 92.0),
    ("gemma-4-31b", 95.0),
    ("gemma-4-26b-a4b", 94.0),
    ("gemma-4-12b", 90.0),
    ("gemma-4-e4b", 84.0),
    ("gemma-4-e2b", 79.0),
    ("medgemma-2-26b", 91.0),
    ("muse-glimmer-1.5-30b", 95.0),
    ("llama-4-scout", 95.5),
    ("llama-3.3-70b", 94.5),
    ("qwen3-coder-next", 95.0),
    ("qwen3-32b", 93.5),
    ("qwen3-30b-a3b", 92.0),
    ("qwen2.5-coder-32b", 91.5),
    ("devstral", 90.0),
    ("qwen3.5-9b", 89.0),
    ("qwen3.5-4b", 82.0),
    ("qwen3.5-2b", 64.0),
    ("nemotron-labs-dory2.0-4b", 80.0),
    ("nemotron-3.5-bolt-e4b", 82.0),
    ("nemotron-3.5-bolt-e2b", 76.0),
    ("qwen3-14b", 87.5),
    ("phi-4", 84.5),
    ("qwen3-8b", 81.0),
    ("qwen2.5-coder-7b", 76.5),
    ("qwen3-4b", 73.0),
    ("llama-3.1-8b", 74.0),
    ("gemma-3-27b", 90.5),
    ("gemma-3-12b", 83.5),
    ("gemma-3-4b", 70.0),
    ("gemma-3-1b", 48.0),
)


def lookup_benchmark_score(identifier: str) -> tuple[float | None, str]:
    """Return (score_0_to_100, source_label)."""
    norm = re.sub(r"[^a-z0-9.]+", "-", identifier.lower()).strip("-")
    for pattern, score in _BENCHMARK_ANCHORS:
        if pattern in norm:
            return score, "benchmark"
    return None, "estimated"
