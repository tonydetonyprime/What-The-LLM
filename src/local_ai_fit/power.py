"""What the graphics card draws while a model works, read from ``nvidia-smi``."""

from __future__ import annotations

import shutil
import subprocess
import threading


def card_watts() -> float | None:
    """The power all NVIDIA cards draw right now; None when it cannot be read."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             timeout=5, check=False, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        values = [float(line) for line in out.split("\n") if line.strip()]
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return sum(values) if values else None


class PowerSampler:
    """Averages :func:`card_watts` while the ``with`` block runs."""

    def __init__(self, interval: float = 0.4) -> None:
        self.interval = interval
        self.samples: list[float] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _run(self) -> None:
        while not self._stop.is_set():
            value = card_watts()
            if value is None:
                return
            self.samples.append(value)
            self._stop.wait(self.interval)

    def __enter__(self) -> PowerSampler:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=8)

    @property
    def watts(self) -> float | None:
        return round(sum(self.samples) / len(self.samples), 1) if self.samples else None
