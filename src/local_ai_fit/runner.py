"""Start a model that is already on this PC with its tuned settings, then open the chat.

Behind the dashboard's "Run" tab. llama.cpp gets every setting of ``wtl tune`` and serves
its own chat page; LM Studio gets the context length and GPU offload, and the chat happens
in its window. Only programs and models started here are ever stopped.
"""

from __future__ import annotations

import atexit
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

from . import __version__
from .agent_check import Check, find_server, run_checks
from .config import get_config_path, load_config
from .models import HardwareInfo
from .service import resolve_model
from .setups import SCHEMA, apply_to_command, clean_settings, clean_setup, model_source, settings_from_command, share_url
from .tuning import TuningProfile, build_tuning, llama_server_flags, llama_server_sees_gpu

ENGINES = {"llama.cpp": "Web browser", "lmstudio": "LM Studio"}
_IDENTIFIER = "wtl-chat"  # The only LM Studio model this module ever unloads.
_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_SHARD = re.compile(r"-(\d{5})-of-\d{5}$")


@dataclass(slots=True)
class LocalModel:
    key: str
    name: str
    size_gib: float
    quant: str
    tools: bool  # Trained for tool use, when LM Studio says so
    engines: list[str]
    path: str | None = None  # The GGUF file, when it is known
    repo: str | None = None  # Where it comes from on Hugging Face, when that is known
    file: str | None = None
    vision: bool = False  # Reads images, when LM Studio says so

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if k != "path"}


# --------------------------------------------------------------------------- what is on this PC


def lmstudio_home() -> Path:
    return Path.home() / ".lmstudio"


def hf_cache_dir() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    return Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface") / "hub"


def _file_paths(home: Path) -> dict[str, tuple[str, str]]:
    """``(GGUF file, path inside the models folder)`` of each LM Studio model key.

    The index is internal to LM Studio, so anything unexpected in it is ignored.
    """
    try:
        entries = list(json.loads((home / ".internal" / "model-index-cache.json").read_text(encoding="utf-8"))["models"])
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    paths: dict[str, tuple[str, str]] = {}
    for entry in entries:
        try:
            file = str(entry["entryPoint"]["absPath"])
            relative = str(entry["entryPoint"].get("relPath") or "")
            keys = [entry.get("indexedModelIdentifier"), entry.get("defaultIdentifier")]
        except (KeyError, TypeError, AttributeError):
            continue
        if file.lower().endswith(".gguf") and Path(file).is_file():
            for key in filter(None, keys):
                paths.setdefault(str(key), (file, relative))
    return paths


def lmstudio_models(lms: str, home: Path | None = None) -> list[LocalModel]:
    """The language models in LM Studio's library (none when LM Studio cannot be asked)."""
    try:
        proc = subprocess.run([lms, "ls", "--json"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60, check=False)
        entries = json.loads(proc.stdout)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return []
    paths = _file_paths(home or lmstudio_home())
    models = []
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict) or entry.get("type") != "llm" or not entry.get("modelKey"):
            continue
        key = str(entry["modelKey"])
        path, relative = paths.get(key, (None, ""))
        repo, file = model_source(relative) or (None, None)
        models.append(LocalModel(
            key=key,
            name=str(entry.get("displayName") or key),
            size_gib=round((entry.get("sizeBytes") or 0) / 1024**3, 2),
            quant=str((entry.get("quantization") or {}).get("name") or ""),
            tools=bool(entry.get("trainedForToolUse")),
            engines=["lmstudio", "llama.cpp"] if key in paths else ["lmstudio"],
            path=path,
            repo=repo,
            file=file,
            vision=bool(entry.get("vision")),
        ))
    return models


def cached_gguf_models(cache: Path | None = None) -> list[LocalModel]:
    """GGUF files that llama.cpp or a download tool left in the Hugging Face cache."""
    models = []
    for file in (cache or hf_cache_dir()).glob("models--*/snapshots/*/**/*.gguf"):
        stem = file.stem
        shard = _SHARD.search(stem)
        if "mmproj" in stem.lower() or (shard and shard.group(1) != "00001"):
            continue
        try:
            first = file.stat().st_size
            size = sum(p.stat().st_size for p in file.parent.glob(f"{_SHARD.sub('', stem)}-*-of-*.gguf")) if shard else first
        except OSError:
            continue
        if size < 200 * 1024**2:  # Vocabulary and test files are not chat models.
            continue
        name = _SHARD.sub("", stem)
        quant = re.search(r"(?i)(I?Q\d\w*|BF16|F16)$", name)
        repo, published = model_source(str(file)) or (None, None)
        models.append(LocalModel(
            f"file:{file}", name, round(size / 1024**3, 2), quant.group(1).upper() if quant else "", False,
            ["llama.cpp"], str(file), repo, published,
        ))
    return models


def lmstudio_app(home: Path | None = None) -> list[str] | None:
    """Command that opens the LM Studio window, when it can be found."""
    if sys.platform == "darwin":
        return ["open", "-a", "LM Studio"]
    try:
        info = json.loads(((home or lmstudio_home()) / ".internal" / "app-install-location.json").read_text(encoding="utf-8"))
        path = Path(info["path"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return [str(path)] if path.is_file() else None


def vram_used_gib() -> float | None:
    """Graphics memory in use right now on NVIDIA cards; None elsewhere."""
    try:
        proc = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=10, check=False)
        values = [float(line) for line in proc.stdout.split() if line]
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None
    return sum(values) / 1024 if values else None


def llama_cpp_version(exe: str) -> str:
    try:
        proc = subprocess.run([exe, "--version"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    found = re.search(r"version:\s*(\d+)", proc.stdout + proc.stderr)
    return f"llama.cpp b{found.group(1)}" if found else ""


def lmstudio_runtime(listing: str) -> str:
    """The engine ``lms runtime ls`` marks as selected, as ``LM Studio llama.cpp 2.90.0``."""
    for line in listing.splitlines():
        found = re.match(r"\s*llama\.cpp\S*@([\d.]+)", line)
        if found and ("\u2713" in line or "selected" in line.lower()):
            return f"LM Studio llama.cpp {found.group(1)}"
    return ""


# --------------------------------------------------------------------------- starting and stopping


def _free_port(preferred: int = 8080) -> int:
    with socket.socket() as probe:
        probe.settimeout(0.3)
        taken = probe.connect_ex(("127.0.0.1", preferred)) == 0
    if not taken:
        return preferred
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _healthy(url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=2) as response:
            return response.status == 200
    except OSError:  # 503 while the model loads, or not listening yet.
        return False


def _tail(path: Path, lines: int = 8) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-lines:])
    except OSError:
        return ""


def server_command(exe: str, profile: TuningProfile, port: int) -> list[str]:
    """The llama-server arguments of a tuned profile, ready for ``subprocess``."""
    args = [exe]
    for setting in profile.settings:
        if setting.emit:
            args.append(setting.name)
            if setting.value:
                args.append(str(port) if setting.name == "--port" else setting.value.strip('"'))
    return args


class Runner:
    """One running model at a time."""

    def __init__(
        self,
        hardware: Callable[[], HardwareInfo],
        open_url: Callable[[str], Any] = webbrowser.open,
        load_timeout: float = 900.0,
        open_app: bool = True,
    ) -> None:
        self._hardware = hardware
        self._open_url = open_url
        self._load_timeout = load_timeout
        self._open_app = open_app  # Whether to bring up the LM Studio window after loading.
        self.context: int | None = None  # Tokens to load with; None lets the settings choose.
        self._testing: threading.Thread | None = None
        self._vram_before: float | None = None
        self._lock = threading.Lock()
        self._state: dict[str, Any] = {"state": "idle"}
        self._process: subprocess.Popen[Any] | None = None
        self._lms: str | None = None  # Set while LM Studio holds a model loaded by us.
        self._model: LocalModel | None = None
        self._generation = 0  # Raised by every start and stop, so late threads know they are stale.
        atexit.register(self.close)  # Also when the dashboard ends on an error.

    def engines(self) -> list[str]:
        """Installed engines, best first."""
        hw = self._hardware()
        server = hw.runtimes.llama_server_path
        found = [name for name, path in (("llama.cpp", server), ("lmstudio", hw.runtimes.lmstudio_path)) if path]
        # A llama-server that cannot reach the GPU goes after LM Studio.
        if len(found) == 2 and hw.gpus and llama_server_sees_gpu(server or "") is False:
            found.reverse()
        return found

    def card(self) -> str:
        """The name of this PC's graphics card, as shared setups record it."""
        gpus = self._hardware().gpus
        return gpus[0].name if gpus else "CPU only"

    def models(self) -> list[LocalModel]:
        """Models on this PC that an installed engine can run."""
        engines = self.engines()
        hw = self._hardware()
        found = lmstudio_models(hw.runtimes.lmstudio_path) if hw.runtimes.lmstudio_path else []
        known = {Path(m.path).resolve() for m in found if m.path}
        if "llama.cpp" in engines:
            found += [m for m in cached_gguf_models() if Path(m.path or "").resolve() not in known]
        for model in found:
            model.engines = [e for e in engines if e in model.engines]
        return sorted((m for m in found if m.engines), key=lambda m: m.name.lower())

    def status(self) -> dict[str, Any]:
        with self._lock:
            process, state = self._process, self._state
            # LM Studio's "process" is the load command, which is expected to have ended.
            if state.get("state") == "ready" and state.get("engine") == "llama.cpp" and process is not None and process.poll() is not None:
                state.update(state="failed", message="llama-server stopped. Its last messages are in llama-server.log, next to the settings file.")
            return dict(state)

    def start(self, key: str, engine: str = "auto", settings: dict[str, Any] | None = None) -> dict[str, Any]:
        """Start a model; ``settings`` are a shared setup's values, applied over this PC's own."""
        model = next((m for m in self.models() if m.key == key), None)
        if model is None:
            raise ValueError("That model is not on this PC any more. Reload the page.")
        chosen = model.engines[0] if engine == "auto" else engine
        if chosen not in model.engines:
            raise ValueError(f"{model.name} cannot be run with {ENGINES.get(chosen, chosen)} here.")
        self.stop()
        self._vram_before = self._card_memory_used()
        with self._lock:
            self._generation += 1
            generation = self._generation
            self._state = {"state": "starting", "key": key, "name": model.name, "engine": chosen, "message": "Reading the model file"}
            self._model = model
        threading.Thread(target=self._launch, args=(generation, model, chosen, clean_settings(settings)), daemon=True).start()
        return self.status()

    def stop(self, keep_lmstudio: bool = False) -> dict[str, Any]:
        with self._lock:
            self._generation += 1
            process, self._process = self._process, None
            lms, self._lms = self._lms, None
            self._state = {"state": "idle"}
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
        if lms and not keep_lmstudio:
            self._unload(lms)
        return self.status()

    def close(self) -> None:
        """The dashboard is shutting down. A model loaded in LM Studio stays: you may be chatting."""
        self.stop(keep_lmstudio=True)

    # ------------------------------------------------------------------ the launch thread

    def _update(self, generation: int, **changes: Any) -> bool:
        with self._lock:
            if generation != self._generation:
                return False
            self._state.update(changes)
            return True

    def _adopt(self, generation: int, process: subprocess.Popen[Any]) -> bool:
        """Keep the process to stop it later; kill it at once if a newer request replaced us."""
        with self._lock:
            if generation == self._generation:
                self._process = process
                return True
        process.terminate()
        return False

    def _profile(self, model: LocalModel, engine: str) -> TuningProfile | None:
        if not model.path:
            return None
        cfg = load_config()
        spec, _ = resolve_model(model.path)
        return build_tuning(
            self._hardware(), spec, app=engine, ctx_size=self.context,
            kv_cache_type="f16" if engine == "lmstudio" else None,  # LM Studio's own default.
            use_total_vram=cfg.use_total_vram, use_total_ram=cfg.use_total_ram,
            vram_reserve_gib=cfg.vram_reserve_gib, ram_reserve_gib=cfg.ram_reserve_gib,
            calibration_factor=cfg.calibration_factor,
        )

    def _launch(self, generation: int, model: LocalModel, engine: str, settings: dict[str, Any]) -> None:
        try:
            profile = self._profile(model, engine)
            if profile is not None:
                fit = profile.fit
                # The estimate counts on experts staying in RAM, which `lms load` cannot ask for.
                tps = None if engine == "lmstudio" and fit.n_cpu_moe else round(fit.speed.decode_tps)
                self._update(generation, context=fit.ctx_size, gpu_layers=fit.n_gpu_layers, total_layers=fit.total_layers, tps=tps)
            if settings:  # The estimate above was for our own settings, not these.
                shown = {k: settings[k] for k in ("context", "gpu_layers", "total_layers") if k in settings}
                self._update(generation, tps=None, shared=True, **shown)
            if engine == "llama.cpp":
                assert profile is not None  # Only models with a known file offer llama.cpp.
                self._start_server(generation, profile, settings)
            else:
                self._start_lmstudio(generation, model, profile, settings)
        except Exception as exc:  # Shown on the page: there is nowhere else to report it.
            self._update(generation, state="failed", message=str(exc))

    def _start_server(self, generation: int, profile: TuningProfile, settings: dict[str, Any]) -> None:
        hw = self._hardware()
        exe = hw.runtimes.llama_server_path or "llama-server"
        if hw.gpus and llama_server_sees_gpu(exe) is False:
            self._update(generation, warning="This version of llama.cpp cannot use your graphics card, so it runs much slower than it could.", tps=None)
        port = _free_port()
        url = f"http://127.0.0.1:{port}"
        log = get_config_path().with_name("llama-server.log")
        log.parent.mkdir(parents=True, exist_ok=True)
        command = server_command(exe, profile, port)
        if settings:
            command = apply_to_command(command, settings, llama_server_flags(exe))
        total = profile.fit.total_layers
        self._update(generation, applied={**settings_from_command(command), "total_layers": total})
        with log.open("w", encoding="utf-8") as output:
            # It stays attached to our console on purpose: closing the window then stops it too.
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT)
        if not self._adopt(generation, process):
            return
        self._update(generation, message="Loading the model into memory", url=url)
        deadline = time.monotonic() + self._load_timeout
        while not _healthy(url):
            if generation != self._generation:
                return
            if process.poll() is not None:
                raise RuntimeError(f"llama-server could not start:\n{_tail(log)}")
            if time.monotonic() > deadline:
                process.terminate()
                raise RuntimeError("The model did not finish loading in time.")
            time.sleep(0.5)
        if self._update(generation, state="ready", message=""):
            self._open_url(url)

    def _start_lmstudio(self, generation: int, model: LocalModel, profile: TuningProfile | None, settings: dict[str, Any]) -> None:
        lms = self._hardware().runtimes.lmstudio_path or "lms"
        args = [lms, "load", model.key, "--identifier", _IDENTIFIER, "--parallel", "1", "-y"]
        applied: dict[str, Any] = {}
        if profile is not None:
            fit = profile.fit
            applied = {"context": fit.ctx_size}
            # `lms load` cannot keep experts in RAM: asking for every layer on the card would
            # overflow it, so LM Studio then splits the model itself.
            if not fit.n_cpu_moe:
                applied.update(gpu_layers=fit.n_gpu_layers, total_layers=fit.total_layers)
        applied.update({k: settings[k] for k in ("context", "gpu_layers", "total_layers") if k in settings})
        if "context" in applied:
            args += ["--context-length", str(applied["context"])]
        if "gpu_layers" in applied:
            share = applied["gpu_layers"] / max(1, applied.get("total_layers", 1))
            args += ["--gpu", "max" if share >= 1 else "off" if share <= 0 else f"{share:.2f}"]
        self._update(generation, applied=applied)
        self._unload(lms)  # One of ours may be left from an earlier session.
        process = subprocess.Popen(
            args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if not self._adopt(generation, process):
            return
        with self._lock:
            self._lms = lms  # From now on, stopping must unload even a half-loaded model.
        self._update(generation, message="LM Studio is loading the model")
        try:
            output, _ = process.communicate(timeout=self._load_timeout)
        except subprocess.TimeoutExpired as exc:
            process.kill()
            raise RuntimeError("The model did not finish loading in time.") from exc
        if generation != self._generation:
            return
        if process.returncode:
            raise RuntimeError(f"LM Studio could not load the model:\n{_ANSI.sub('', output or '').strip()[-600:]}")
        app = lmstudio_app() if self._open_app else None
        if app:
            subprocess.Popen(app, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
        message = "Chat in the LM Studio window." if app else "Open LM Studio to chat."
        self._update(generation, state="ready", message=message)

    # ------------------------------------------------------------------ test and share

    def test(self, harness: str = "") -> dict[str, Any]:
        """Run the agent check on the running model, in the background."""
        with self._lock:
            if self._state.get("state") != "ready":
                raise ValueError("Run a model first, then test it.")
            if self._state.get("test", {}).get("running"):
                return dict(self._state)
            generation = self._generation
            self._state["test"] = {"running": True, "checks": []}
            self._state.pop("share", None)
        self._testing = threading.Thread(target=self._test, args=(generation, harness), daemon=True)
        self._testing.start()
        return self.status()

    def wait_test(self) -> None:
        """Block until the check is over and anything it started has been stopped."""
        if self._testing:
            self._testing.join()

    def _test(self, generation: int, harness: str = "") -> None:
        checks: list[dict[str, Any]] = []

        def done(check: Check) -> None:
            checks.append({"title": check.title, "passed": check.passed, "detail": check.detail})
            self._update(generation, test={"running": True, "checks": list(checks)})

        started_server: str | None = None
        try:
            state = self.status()
            if state["engine"] == "lmstudio":
                lms = self._hardware().runtimes.lmstudio_path or "lms"
                port, started_server = self._lmstudio_server(lms)
                server = find_server(f"http://127.0.0.1:{port}", _IDENTIFIER)
            else:
                server = find_server(state["url"])
            report = run_checks(server, on_check=done, sampler=PowerSampler() if self._card_memory_used() is not None else None)
            used, before = self._card_memory_used(), self._vram_before
            result = {
                "running": False, "checks": checks, "passed": report.passed, "total": len(report.checks),
                "tps": report.tokens_per_second, "tps_includes_prompt": report.speed_includes_prompt,
                "prefill_tps": report.prompt_tokens_per_second, "harness": harness, "gpu_watts": report.watts,
                # What the model added, measured on the card while it was loaded.
                "vram_used_gib": round(used - before, 2) if used is not None and before is not None and used > before else None,
                "tool_mode": "broken" if report.verdict == "no_tools" else self._tool_mode(state["engine"]),
                "runtime": self._runtime(state["engine"]),
            }
            self._update(generation, test=result, share=self._share(state, result))
        except Exception as exc:  # Shown on the page.
            self._update(generation, test={"running": False, "checks": checks, "error": str(exc)})
        finally:
            if started_server:  # Leave LM Studio as we found it.
                self._lms_command(started_server, "server", "stop")

    def _card_memory_used(self) -> float | None:
        return vram_used_gib() if any(g.vendor == "nvidia" for g in self._hardware().gpus) else None

    def _tool_mode(self, engine: str) -> str:
        """``native`` when the program knows this model's own tool format, ``generic`` when it improvises."""
        if engine == "lmstudio":
            return "native" if self._model and self._model.tools else "generic"
        try:
            log = get_config_path().with_name("llama-server.log").read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        formats = re.findall(r"Chat format:\s*([^\r\n]+)", log)
        if not formats:
            return ""
        return "generic" if formats[-1].strip().lower().startswith("generic") else "native"

    def _runtime(self, engine: str) -> str:
        runtimes = self._hardware().runtimes
        if engine == "lmstudio":
            return lmstudio_runtime(self._lms_command(runtimes.lmstudio_path or "lms", "runtime", "ls"))
        return llama_cpp_version(runtimes.llama_server_path or "llama-server")

    def _lmstudio_server(self, lms: str) -> tuple[int, str | None]:
        """``(port, lms path when we had to start the server)`` of LM Studio's local server."""
        def status() -> dict[str, Any]:
            out = self._lms_command(lms, "server", "status", "--json", "--quiet")
            try:
                return dict(json.loads(out))
            except (ValueError, TypeError):
                return {}

        before = status()
        if before.get("running"):
            return int(before.get("port") or 1234), None
        self._lms_command(lms, "server", "start")
        after = status()
        if not after.get("running"):
            raise RuntimeError("LM Studio's local server did not start. Start it in LM Studio, then test again.")
        return int(after.get("port") or 1234), lms

    @staticmethod
    def _lms_command(lms: str, *args: str) -> str:
        try:
            proc = subprocess.run([lms, *args], stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90, check=False)
        except (OSError, subprocess.TimeoutExpired):
            return ""
        return proc.stdout

    def _share(self, state: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
        """What would be published about this run: shown in full before anything is sent."""
        model = self._model
        if model is None or not (model.repo and model.file):
            return {"why_not": "The Hugging Face repository of this file is unknown, so others could not get it."}
        hw = self._hardware()
        applied = state.get("applied") or {}
        uses_gpu = bool(hw.gpus) and applied.get("gpu_layers", 1) > 0
        if uses_gpu and state["engine"] == "llama.cpp":
            uses_gpu = llama_server_sees_gpu(hw.runtimes.llama_server_path or "") is not False
        try:
            setup = clean_setup({
                "schema": SCHEMA, "gpu": hw.gpus[0].name if hw.gpus else "", "gpus": len(hw.gpus),
                "vram_gib": round(sum(g.vram_total_gib for g in hw.gpus), 1), "ram_gib": round(hw.ram.total_gib),
                "os": hw.os_name, "engine": state["engine"], "uses_gpu": uses_gpu, "repo": model.repo, "file": model.file,
                "settings": applied, "passed": result["passed"], "total": result["total"],
                "tps": result["tps"], "tps_includes_prompt": result["tps_includes_prompt"], "wtl": __version__,
                **{k: result.get(k) for k in ("prefill_tps", "vram_used_gib", "tool_mode", "harness", "runtime", "gpu_watts")},
                "date": date.today().isoformat(),
                # llama.cpp only guesses ahead when asked to; what LM Studio did cannot be read.
                "speculative": False if state["engine"] == "llama.cpp" else None,
            })
        except ValueError as exc:
            return {"why_not": str(exc)}
        return {"setup": setup, "url": share_url(setup, model.name)}

    @staticmethod
    def _unload(lms: str) -> None:
        try:
            subprocess.run([lms, "unload", _IDENTIFIER], stdin=subprocess.DEVNULL, capture_output=True, timeout=60, check=False)
        except (OSError, subprocess.TimeoutExpired):
            pass
