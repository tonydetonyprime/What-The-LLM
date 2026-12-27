"""Which processor for which task, from documented limits rather than advertised TOPS."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

from .doctor import _listed, _powershell
from .models import HardwareInfo

CHECKED_ON = "2026-12-27"
SOURCES = {
    "openvino": "https://docs.openvino.ai/2026/openvino-workflow-generative/inference-with-genai/inference-with-genai-on-npu.html",
    "llama_openvino": "https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/OPENVINO.md",
    "fastflowlm": "https://github.com/FastFlowLM/FastFlowLM",
    "ryzen_ai": "https://ryzenai.docs.amd.com/en/latest/llm/overview.html",
}


def detect_npus() -> list[dict[str, str]]:
    """``[{"vendor", "name", "driver"}]`` of the neural processors the system lists."""
    out = []
    if sys.platform == "win32":
        found = _powershell("Get-CimInstance Win32_PnPSignedDriver -Filter \"DeviceClass='COMPUTEACCELERATOR'\" "
                            "| Select-Object DeviceName,DriverVersion,Manufacturer")
        for item in _listed(found):
            name = str(item.get("DeviceName") or "")
            maker = f"{item.get('Manufacturer')} {name}".lower()
            vendor = next((v for v, words in (("intel", ("intel",)), ("amd", ("amd", "advanced micro")), ("qualcomm", ("qualcomm", "snapdragon")))
                           if any(w in maker for w in words)), "unknown")
            out.append({"vendor": vendor, "name": name, "driver": str(item.get("DriverVersion") or "")})
    elif sys.platform.startswith("linux"):
        for device in sorted(Path("/sys/class/accel").glob("accel*/device/vendor")):
            try:
                code = device.read_text(encoding="utf-8").strip()
            except OSError:
                continue
            vendor = {"0x8086": "intel", "0x1022": "amd"}.get(code, "unknown")
            out.append({"vendor": vendor, "name": f"{vendor} accelerator", "driver": ""})
    return out


def amd_generation(cpu_name: str) -> str:
    """"xdna2", "xdna1" or "" when the processor name does not settle it."""
    name = cpu_name.lower()
    if re.search(r"ryzen\s+ai\s+(max|z2\s+extreme|[3579]\b)", name):
        return "xdna2"
    if re.search(r"ryzen\s+[3579]\s+(pro\s+)?[78]\d4[05]", name):
        return "xdna1"
    return ""


def advise(hw: HardwareInfo, npus: list[dict[str, str]]) -> dict[str, Any]:
    """``{"npus", "card", "tasks": [{"task", "use", "why"}], "avoid": [{"text", "source"}]}``."""
    card = next((g for g in hw.gpus if g.vram_total_gib >= 4 and not g.unified_memory), None)
    npu = npus[0] if npus else None
    main = "processor" if not hw.gpus else hw.gpus[0].name
    if card:
        many = sum(g.vram_total_gib >= 4 for g in hw.gpus)
        main = f"{many} cards ({hw.total_vram_gib:g} GiB)" if many > 1 else f"{card.name} ({card.vram_total_gib:g} GiB)"
    why = "dedicated memory and the widest choice of programs" if card else "the choice every program supports"
    tasks = [{"task": task, "use": main, "why": why} for task in ("chat", "code assistant", "long documents")]
    tasks.append({"task": "document search (embeddings)", "use": main if card else "processor",
                  "why": "small model: the processor is enough if the card is full" if card else "small model"})
    avoid: list[dict[str, str]] = []

    def warn(text: str, source: str) -> None:
        avoid.append({"text": text, "source": SOURCES[source]})

    if npu and npu["vendor"] == "intel":
        if not card:
            tasks[0] = {"task": "chat", "use": "NPU or integrated graphics",
                        "why": "short questions suit the NPU; try both and keep the faster one on your files"}
        warn("Do not give an assistant or long documents to the NPU as set up by default: OpenVINO GenAI accepts prompts of "
             "1,024 tokens unless MAX_PROMPT_LEN is raised.", "openvino")
        warn("llama.cpp on the NPU: image input fails and the compressed cache (-ctk q8_0) is not available.", "llama_openvino")
        warn("On the NPU llama.cpp turns Q5_K, Q6_K and IQ files into 4 bits: take a Q4 file, or you pay for bits that are dropped.",
             "llama_openvino")
    elif npu and npu["vendor"] == "amd":
        generation = amd_generation(hw.cpu.name)
        if generation == "xdna1":
            warn("This NPU is the first generation (XDNA): FastFlowLM needs XDNA2, so it cannot use it.", "fastflowlm")
        else:
            warn("llama.cpp does not use this NPU (AMD documents it for the graphics part only): use FastFlowLM, or ONNX Runtime GenAI.",
                 "ryzen_ai")
            warn("FastFlowLM needs XDNA2 and NPU driver 32.0.203.311 or newer"
                 + (f" (yours: {npu['driver']})." if npu.get("driver") else "."), "fastflowlm")
            if not card:
                tasks[0] = {"task": "chat", "use": "NPU (FastFlowLM)" if generation == "xdna2" else "integrated graphics",
                            "why": "made for this NPU" if generation == "xdna2" else "NPU generation not recognised"}
    elif npu:
        warn(f"'{npu['name']}' is not covered yet: nothing is advised for it.", "llama_openvino")
        avoid[-1]["source"] = ""
    return {"npus": npus, "card": main, "tasks": tasks, "avoid": avoid, "checked_on": CHECKED_ON}


