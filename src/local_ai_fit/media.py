"""Non-LLM local AI sizing catalog (Image, Video, Audio, Embeddings & Rerankers)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .calculator import effective_ram_budget, effective_vram_budget
from .models import HardwareInfo


@dataclass(slots=True)
class MediaModelSpec:
    id: str
    name: str
    category: str  # image | video | audio | embedding
    precision: str  # FP16 | FP8 | Q4 | NF4 | INT8
    vram_required_gib: float
    ram_fallback_gib: float
    disk_gib: float
    recommended_tool: str
    speed_ref_bw_gbps: float  # Reference GPU BW for speed_label
    speed_note: str
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class MediaFitResult:
    model: MediaModelSpec
    fit_tier: str  # optimal_gpu | tight_gpu | cpu_only | too_large
    vram_budget_gib: float
    ram_budget_gib: float
    estimated_speed: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model.to_dict(),
            "fit_tier": self.fit_tier,
            "vram_budget_gib": round(self.vram_budget_gib, 2),
            "ram_budget_gib": round(self.ram_budget_gib, 2),
            "estimated_speed": self.estimated_speed,
        }


MEDIA_MODELS: list[MediaModelSpec] = [
    # --- Image Generation ---
    MediaModelSpec("sdxl-1.0", "SDXL 1.0 Base", "image", "FP16", 6.5, 10.0, 6.9, "ComfyUI / Forge", 360.0, "~6-12s / 1024px image (25 steps)", "Best classic ecosystem (LoRAs, ControlNet)"),
    MediaModelSpec("sdxl-turbo", "SDXL Turbo / Lightning", "image", "FP16", 5.5, 8.0, 6.9, "ComfyUI / Forge", 192.0, "~2-5s / 1024px image (4 steps)", "Great on 6 GB GPUs!"),
    MediaModelSpec("flux-schnell-q4", "FLUX.1-schnell (GGUF Q4)", "image", "Q4", 7.8, 12.0, 7.2, "ComfyUI (GGUF)", 360.0, "~10-20s / 1024px image (4 steps)", "Best fast modern image gen under 12 GB"),
    MediaModelSpec("flux-dev-fp8", "FLUX.1-dev (FP8)", "image", "FP8", 13.5, 20.0, 12.0, "ComfyUI", 504.0, "~15-30s / 1024px image (20 steps)", "High quality text-to-image sweet spot"),
    MediaModelSpec("sd3.5-medium", "SD 3.5 Medium", "image", "FP8", 7.0, 12.0, 5.5, "ComfyUI", 360.0, "~8-16s / 1024px image", "Strong typography & prompt adherence"),
    # --- Video Generation ---
    MediaModelSpec("wan2.2-5b-q4", "Wan 2.2 TI2V 5B (Q4/FP8)", "video", "Q4", 8.5, 16.0, 6.0, "ComfyUI", 504.0, "~60-150s / 5s clip", "Compact local video model"),
    MediaModelSpec("wan2.2-14b-fp8", "Wan 2.2 14B (FP8)", "video", "FP8", 18.0, 32.0, 15.0, "ComfyUI", 936.0, "~90-240s / 5s clip", "High quality video gen (24 GB ideal)"),
    # --- Audio / STT / TTS ---
    MediaModelSpec("whisper-turbo", "Whisper Large v3 Turbo", "audio", "FP16", 1.8, 3.0, 1.6, "whisper.cpp / faster-whisper", 192.0, "~15-40x real-time", "Best fast speech-to-text on almost any PC"),
    MediaModelSpec("whisper-v3", "Whisper Large v3", "audio", "FP16", 3.4, 5.0, 3.1, "whisper.cpp / faster-whisper", 192.0, "~8-20x real-time", "Maximum multilingual transcription accuracy"),
    MediaModelSpec("kokoro-82m", "Kokoro TTS 82M", "audio", "FP16", 0.5, 1.0, 0.35, "kokoro-onnx / FastAPI", 100.0, "~30-80x real-time (CPU OK)", "Tiny, natural local voice synthesis"),
    MediaModelSpec("chatterbox-tts", "Chatterbox TTS", "audio", "FP16", 3.2, 5.0, 2.2, "Python / ComfyUI", 192.0, "~3-10x real-time", "Expressive zero-shot voice cloning"),
    # --- Embeddings & RAG ---
    MediaModelSpec("nomic-embed-v2", "nomic-embed-text v2", "embedding", "F16", 0.9, 1.5, 0.6, "Ollama / llama.cpp", 100.0, "Thousands of chunks/sec", "Top lightweight RAG embedder"),
    MediaModelSpec("bge-m3", "BGE-M3 (multilingual)", "embedding", "FP16", 1.5, 2.5, 1.2, "Ollama / sentence-transformers", 100.0, "High throughput multilingual", "Hybrid dense+sparse retrieval"),
    MediaModelSpec("qwen3-embed-4b", "Qwen3-Embedding 4B", "embedding", "Q4", 2.8, 4.5, 2.6, "Ollama / llama.cpp", 192.0, "Fast RAG indexing on 6 GB+", "High-accuracy multilingual retrieval"),
    MediaModelSpec("qwen3-embed-8b", "Qwen3-Embedding 8B", "embedding", "Q4", 5.2, 8.0, 4.9, "Ollama / llama.cpp", 288.0, "High-accuracy RAG on 8 GB+", "Top local embedding quality"),
]


def analyze_media_models(
    hw: HardwareInfo,
    category: str = "all",
    use_total_vram: bool = False,
    vram_reserve_gib: float = 0.25,
    ram_reserve_gib: float = 2.0,
) -> list[MediaFitResult]:
    vram_b = effective_vram_budget(hw, use_total_vram=use_total_vram, vram_reserve_gib=vram_reserve_gib)
    ram_b = effective_ram_budget(hw, use_total_ram=False, ram_reserve_gib=ram_reserve_gib)
    gpu = hw.primary_gpu
    cat = category.lower()

    results: list[MediaFitResult] = []
    for m in MEDIA_MODELS:
        if cat != "all" and m.category != cat:
            continue
        if gpu and vram_b >= m.vram_required_gib * 1.12:
            tier = "optimal_gpu"
            # The note was written for a reference card; say how this one compares.
            slower = m.speed_ref_bw_gbps / max(1.0, gpu.bandwidth_gbps)
            est = f"{m.speed_note} on a faster card, up to {slower:.1f}× longer on yours" if slower > 1.15 else m.speed_note
        elif gpu and vram_b >= m.vram_required_gib * 0.96:
            tier = "tight_gpu"
            est = f"{m.speed_note} (low VRAM margin)"
        elif ram_b >= m.ram_fallback_gib:
            tier = "cpu_only"
            est = "CPU / RAM offload (significantly slower)"
        else:
            tier = "too_large"
            est = "Exceeds available memory"
        results.append(MediaFitResult(m, tier, vram_b, ram_b, est))
    return results
