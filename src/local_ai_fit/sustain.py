"""How fast a running model stays after minutes of work: cold, hot, on battery, at night.

The same request is repeated on a server you already run; speed, temperature and power are
recorded. No power limit is ever applied.
"""

from __future__ import annotations

import ctypes
import json
import statistics
import sys
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from .agent_check import Server, measure_speed
from .config import get_config_dir
from .doctor import _run

SETTLED = 0.05  # A rolling speed this close to the final one counts as the plateau.


def on_battery() -> bool | None:
    if sys.platform == "win32":
        status = (ctypes.c_byte * 12)()
        if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
            return None
        return {0: True, 1: False}.get(status[0])
    if sys.platform == "darwin":
        source = _run(["pmset", "-g", "batt"], timeout=5)
        return True if "'Battery Power'" in source else False if "'AC Power'" in source else None
    supplies = Path("/sys/class/power_supply")
    for supply in supplies.iterdir() if supplies.is_dir() else []:
        try:
            if (supply / "type").read_text(encoding="utf-8").strip() == "Mains":
                return (supply / "online").read_text(encoding="utf-8").strip() == "0"
        except OSError:
            continue
    return None


def card_state() -> dict[str, float] | None:
    """Temperature (°C), clock (MHz) and power (W) of the first NVIDIA card."""
    out = _run(["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm,power.draw", "--format=csv,noheader,nounits"], timeout=5)
    try:
        temperature, clock, power = (float(x) for x in out.splitlines()[0].split(","))
    except (IndexError, ValueError):
        return None
    return {"temperature": temperature, "clock": clock, "power": power}


def run(
    server: Server, minutes: float, on_sample: Callable[[dict[str, Any]], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> list[dict[str, Any]]:
    start = clock()
    samples: list[dict[str, Any]] = []
    while clock() - start < minutes * 60:
        written, _ = measure_speed(server, timeout=300)
        if not written:
            raise ValueError("The server gave no speed: check that a model is loaded.")
        sample = {"seconds": round(clock() - start), "tps": written, **(card_state() or {})}
        samples.append(sample)
        if on_sample:
            on_sample(sample)
    return samples


def summarize(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Speed at the start and at the end, what is kept, and when it stopped moving."""
    speeds = [s["tps"] for s in samples]
    edge = max(1, min(3, len(speeds) // 3))
    first, last = statistics.median(speeds[:edge]), statistics.median(speeds[-edge:])
    plateau = None
    for i in range(len(speeds)):
        if all(abs(s - last) <= SETTLED * last for s in speeds[i:]):
            plateau = samples[i]["seconds"]
            break
    out: dict[str, Any] = {
        "runs": len(speeds), "seconds": samples[-1]["seconds"], "start_tps": round(first, 1), "end_tps": round(last, 1),
        "kept": round(last / first, 2) if first else None, "plateau_after_seconds": plateau,
    }
    for key in ("temperature", "clock", "power"):
        values = [s[key] for s in samples if key in s]
        if values:
            out[f"{key}_start"], out[f"{key}_max"] = values[0], max(values)
    return out


def history_path() -> Path:
    return get_config_dir() / "sustain.json"


def history() -> list[dict[str, Any]]:
    try:
        data = json.loads(history_path().read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, ValueError):
        return []


def record(label: str, model: str, summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Keep this run; return the earlier ones of the same model."""
    earlier = history()
    entry = {"date": datetime.now().isoformat(timespec="minutes"), "label": label, "model": model, **summary}
    history_path().parent.mkdir(parents=True, exist_ok=True)
    history_path().write_text(json.dumps([*earlier, entry][-100:], indent=1) + "\n", encoding="utf-8")
    return [e for e in earlier if e.get("model") == model]
