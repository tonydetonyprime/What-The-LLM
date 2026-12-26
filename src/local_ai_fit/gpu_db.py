"""Lookup database for real GPU memory bandwidth (GB/s) and compute traits.

LLM token generation (decode) is overwhelmingly memory-bandwidth bound, so
accurate GB/s numbers are critical for realistic tokens/sec estimates.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class GpuSpecs:
    bandwidth_gbps: float
    fp16_tflops: float
    has_tensor_cores: bool
    supports_flash_attn: bool = True
    note: str = ""


# Ordered with more specific model names BEFORE shorter prefixes.
_GPU_TABLE: tuple[tuple[str, GpuSpecs], ...] = (
    # NVIDIA Blackwell (RTX 50)
    ("rtx 5090", GpuSpecs(1792.0, 209.5, True, True, "Blackwell native FP4/FP8 Tensor Cores")),
    ("rtx 5080", GpuSpecs(960.0, 112.6, True, True, "Blackwell native FP4/FP8 Tensor Cores")),
    ("rtx 5070 ti", GpuSpecs(896.0, 87.9, True, True, "Blackwell")),
    ("rtx 5070", GpuSpecs(672.0, 61.7, True, True, "Blackwell")),
    ("rtx 5060 ti", GpuSpecs(448.0, 47.4, True, True, "Blackwell")),
    ("rtx 5060", GpuSpecs(448.0, 38.4, True, True, "Blackwell")),
    # NVIDIA Ada (RTX 40)
    ("rtx 4090 d", GpuSpecs(1008.0, 146.9, True, True, "Ada Lovelace")),
    ("rtx 4090 laptop", GpuSpecs(576.0, 67.6, True, True, "Ada mobile")),
    ("rtx 4090", GpuSpecs(1008.0, 165.2, True, True, "Ada Lovelace flagship")),
    ("rtx 4080 super", GpuSpecs(736.0, 104.4, True, True, "Ada Lovelace")),
    ("rtx 4080 laptop", GpuSpecs(432.0, 48.0, True, True, "Ada mobile")),
    ("rtx 4080", GpuSpecs(717.0, 97.5, True, True, "Ada Lovelace")),
    ("rtx 4070 ti super", GpuSpecs(672.0, 88.2, True, True, "Ada Lovelace")),
    ("rtx 4070 ti", GpuSpecs(504.0, 80.2, True, True, "Ada Lovelace")),
    ("rtx 4070 super", GpuSpecs(504.0, 71.0, True, True, "Ada Lovelace")),
    ("rtx 4070 laptop", GpuSpecs(256.0, 31.2, True, True, "Ada mobile")),
    ("rtx 4070", GpuSpecs(504.0, 58.3, True, True, "Ada Lovelace")),
    ("rtx 4060 ti", GpuSpecs(288.0, 44.1, True, True, "Ada Lovelace (128-bit bus)")),
    ("rtx 4060 laptop", GpuSpecs(256.0, 23.2, True, True, "Ada mobile")),
    ("rtx 4060", GpuSpecs(272.0, 30.2, True, True, "Ada Lovelace")),
    ("rtx 4050 laptop", GpuSpecs(192.0, 17.6, True, True, "Ada mobile")),
    # NVIDIA Ampere (RTX 30)
    ("rtx 3090 ti", GpuSpecs(1008.0, 80.0, True, True, "Ampere")),
    ("rtx 3090", GpuSpecs(936.0, 71.2, True, True, "Ampere 24GB sweet spot")),
    ("rtx 3080 ti", GpuSpecs(912.0, 68.2, True, True, "Ampere")),
    ("rtx 3080 laptop", GpuSpecs(448.0, 37.9, True, True, "Ampere mobile")),
    ("rtx 3080", GpuSpecs(760.0, 59.5, True, True, "Ampere")),
    ("rtx 3070 ti", GpuSpecs(608.0, 43.5, True, True, "Ampere")),
    ("rtx 3070 laptop", GpuSpecs(448.0, 32.0, True, True, "Ampere mobile")),
    ("rtx 3070", GpuSpecs(448.0, 40.6, True, True, "Ampere")),
    ("rtx 3060 ti", GpuSpecs(448.0, 32.4, True, True, "Ampere")),
    ("rtx 3060 laptop", GpuSpecs(336.0, 22.0, True, True, "Ampere mobile")),
    ("rtx 3060", GpuSpecs(360.0, 25.5, True, True, "Ampere 12GB budget king")),
    ("rtx 3050", GpuSpecs(224.0, 18.2, True, True, "Ampere")),
    # NVIDIA Turing (RTX 20 / GTX 16)
    ("rtx 2080 ti", GpuSpecs(616.0, 53.8, True, True, "Turing Tensor Cores (cc 7.5)")),
    ("rtx 2080 super", GpuSpecs(496.0, 44.6, True, True, "Turing")),
    ("rtx 2080", GpuSpecs(448.0, 40.3, True, True, "Turing")),
    ("rtx 2070 super", GpuSpecs(448.0, 36.2, True, True, "Turing")),
    ("rtx 2070", GpuSpecs(448.0, 29.9, True, True, "Turing")),
    ("rtx 2060 super", GpuSpecs(448.0, 28.7, True, True, "Turing")),
    ("rtx 2060", GpuSpecs(336.0, 25.8, True, True, "Turing")),
    ("gtx 1660 ti", GpuSpecs(288.0, 10.9, False, True, "Turing TU116 (no Tensor Cores, cc 7.5)")),
    ("gtx 1660 super", GpuSpecs(336.0, 10.1, False, True, "Turing TU116 GDDR6 (no Tensor Cores, cc 7.5)")),
    ("gtx 1660", GpuSpecs(192.0, 10.1, False, True, "Turing TU116 GDDR5 (no Tensor Cores, cc 7.5)")),
    ("gtx 1650 super", GpuSpecs(192.0, 8.8, False, True, "Turing (no Tensor Cores)")),
    ("gtx 1650", GpuSpecs(128.0, 5.9, False, True, "Turing (no Tensor Cores)")),
    # NVIDIA Pascal (GTX 10)
    ("gtx 1080 ti", GpuSpecs(484.0, 0.35, False, False, "Pascal (no Tensor/fast FP16, cc 6.1)")),
    ("gtx 1080", GpuSpecs(320.0, 0.28, False, False, "Pascal (cc 6.1)")),
    ("gtx 1070 ti", GpuSpecs(256.0, 0.25, False, False, "Pascal (cc 6.1)")),
    ("gtx 1070", GpuSpecs(256.0, 0.20, False, False, "Pascal (cc 6.1)")),
    ("gtx 1060", GpuSpecs(192.0, 0.14, False, False, "Pascal (cc 6.1)")),
    # NVIDIA Workstation / Datacenter
    ("rtx a6000", GpuSpecs(768.0, 77.4, True, True, "Ampere workstation 48GB")),
    ("rtx 6000 ada", GpuSpecs(960.0, 182.1, True, True, "Ada workstation 48GB")),
    ("rtx a5000", GpuSpecs(768.0, 55.6, True, True, "Ampere workstation 24GB")),
    ("rtx a4500", GpuSpecs(640.0, 47.4, True, True, "Ampere workstation 20GB")),
    ("rtx a4000", GpuSpecs(448.0, 38.4, True, True, "Ampere workstation 16GB")),
    ("p40", GpuSpecs(347.0, 0.37, False, False, "Tesla P40 Pascal 24GB (no fast FP16)")),
    ("t4", GpuSpecs(320.0, 65.0, True, True, "Tesla T4 Turing 16GB")),
    ("l40s", GpuSpecs(864.0, 362.0, True, True, "Ada datacenter 48GB")),
    ("l4", GpuSpecs(300.0, 121.0, True, True, "Ada datacenter 24GB")),
    ("a100", GpuSpecs(1935.0, 312.0, True, True, "Ampere HBM2e")),
    ("h100", GpuSpecs(3350.0, 989.0, True, True, "Hopper HBM3")),
    ("h200", GpuSpecs(4800.0, 989.0, True, True, "Hopper HBM3e")),
    # AMD Radeon
    ("rx 7900 xtx", GpuSpecs(960.0, 122.8, True, True, "RDNA 3 24GB")),
    ("rx 7900 xt", GpuSpecs(800.0, 103.2, True, True, "RDNA 3 20GB")),
    ("rx 7900 gre", GpuSpecs(576.0, 92.2, True, True, "RDNA 3 16GB")),
    ("rx 7800 xt", GpuSpecs(624.0, 74.6, True, True, "RDNA 3 16GB")),
    ("rx 7700 xt", GpuSpecs(432.0, 70.4, True, True, "RDNA 3 12GB")),
    ("rx 7600 xt", GpuSpecs(288.0, 45.1, True, True, "RDNA 3 16GB")),
    ("rx 7600", GpuSpecs(288.0, 43.5, True, True, "RDNA 3 8GB")),
    ("rx 9070 xt", GpuSpecs(640.0, 97.0, True, True, "RDNA 4 16GB")),
    ("rx 9070", GpuSpecs(640.0, 72.0, True, True, "RDNA 4 16GB")),
    ("rx 6950 xt", GpuSpecs(576.0, 47.3, False, True, "RDNA 2 16GB")),
    ("rx 6900 xt", GpuSpecs(512.0, 46.1, False, True, "RDNA 2 16GB")),
    ("rx 6800 xt", GpuSpecs(512.0, 41.5, False, True, "RDNA 2 16GB")),
    ("rx 6800", GpuSpecs(512.0, 32.3, False, True, "RDNA 2 16GB")),
    ("rx 6700 xt", GpuSpecs(384.0, 26.4, False, True, "RDNA 2 12GB")),
    ("rx 6600 xt", GpuSpecs(256.0, 21.2, False, True, "RDNA 2 8GB")),
    ("rx 6600", GpuSpecs(224.0, 17.9, False, True, "RDNA 2 8GB")),
    # Intel Arc
    ("arc b580", GpuSpecs(456.0, 45.0, True, True, "Battlemage 12GB")),
    ("arc b570", GpuSpecs(380.0, 36.0, True, True, "Battlemage 10GB")),
    ("arc a770", GpuSpecs(560.0, 39.3, True, True, "Alchemist 16GB")),
    ("arc a750", GpuSpecs(512.0, 34.4, True, True, "Alchemist 8GB")),
    # Apple Silicon (unified memory)
    ("m4 max", GpuSpecs(546.0, 18.0, True, True, "Apple Silicon unified memory")),
    ("m4 pro", GpuSpecs(273.0, 9.2, True, True, "Apple Silicon unified memory")),
    ("m4", GpuSpecs(120.0, 4.5, True, True, "Apple Silicon unified memory")),
    ("m3 ultra", GpuSpecs(800.0, 27.0, True, True, "Apple Silicon unified memory")),
    ("m3 max", GpuSpecs(400.0, 16.0, True, True, "Apple Silicon unified memory")),
    ("m3 pro", GpuSpecs(150.0, 7.4, True, True, "Apple Silicon unified memory")),
    ("m3", GpuSpecs(100.0, 4.1, True, True, "Apple Silicon unified memory")),
    ("m2 ultra", GpuSpecs(800.0, 27.2, True, True, "Apple Silicon unified memory")),
    ("m2 max", GpuSpecs(400.0, 13.6, True, True, "Apple Silicon unified memory")),
    ("m2 pro", GpuSpecs(200.0, 6.8, True, True, "Apple Silicon unified memory")),
    ("m2", GpuSpecs(100.0, 3.6, True, True, "Apple Silicon unified memory")),
    ("m1 ultra", GpuSpecs(800.0, 21.2, True, True, "Apple Silicon unified memory")),
    ("m1 max", GpuSpecs(400.0, 10.6, True, True, "Apple Silicon unified memory")),
    ("m1 pro", GpuSpecs(200.0, 5.3, True, True, "Apple Silicon unified memory")),
    ("m1", GpuSpecs(68.0, 2.6, True, True, "Apple Silicon unified memory")),
)


def lookup_gpu_specs(name: str, vram_total_gib: float) -> tuple[GpuSpecs, bool]:
    """Return (GpuSpecs, is_estimated)."""
    lowered = name.lower()
    # Handle GTX 1660 Super/Ti carefully vs plain GTX 1660 (different VRAM BW)
    for pattern, specs in _GPU_TABLE:
        if pattern in lowered:
            return specs, False

    # Fallback heuristic scaled by VRAM tier
    if vram_total_gib >= 24:
        bw, tf = 768.0, 60.0
    elif vram_total_gib >= 16:
        bw, tf = 448.0, 35.0
    elif vram_total_gib >= 12:
        bw, tf = 360.0, 25.0
    elif vram_total_gib >= 8:
        bw, tf = 272.0, 18.0
    elif vram_total_gib >= 6:
        bw, tf = 192.0, 10.0
    else:
        bw, tf = 112.0, 5.0
    return GpuSpecs(bw, tf, False, True, "Estimated from VRAM tier"), True


def estimate_ram_bandwidth_gbps(speed_mt_s: int | None, channels: int = 2) -> tuple[float, bool]:
    """Theoretical peak DDR bandwidth = (MT/s * 8 bytes/channel * channels) / 1000."""
    if speed_mt_s and speed_mt_s > 0:
        return round((speed_mt_s * 8.0 * channels) / 1000.0, 1), False
    # Conservative modern dual-channel DDR4-3200 fallback
    return 51.2, True
