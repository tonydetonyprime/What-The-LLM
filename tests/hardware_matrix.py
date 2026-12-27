"""Very different PCs, so that no recommendation is tuned to one machine only."""

from __future__ import annotations

from local_ai_fit.gpu_db import lookup_gpu_specs
from local_ai_fit.models import CpuInfo, DiskInfo, GpuInfo, HardwareInfo, RamInfo


def machine(os_name: str, ram: float, gpus: tuple[tuple[str, str, float], ...] = (), cores: int = 8, ram_bw: float = 51.2) -> HardwareInfo:
    """``gpus`` are ``(vendor, name, memory GiB)``; an Apple chip shares three quarters of the RAM."""
    cards = []
    for index, (vendor, name, vram) in enumerate(gpus):
        specs, estimated = lookup_gpu_specs(name, vram)
        cards.append(GpuInfo(
            index=index, name=name, vendor=vendor, vram_total_gib=vram, vram_free_gib=vram, vram_used_gib=0.0,
            bandwidth_gbps=specs.bandwidth_gbps, bandwidth_estimated=estimated, has_tensor_cores=specs.has_tensor_cores,
            supports_flash_attn=specs.supports_flash_attn, unified_memory=vendor == "apple",
        ))
    return HardwareInfo(
        os_name=os_name, os_version="", cpu=CpuInfo("Processor", cores, cores * 2, avx2=os_name != "Darwin"),
        ram=RamInfo(total_gib=ram, available_gib=round(ram * 0.8, 1), bandwidth_gbps=ram_bw), gpus=cards,
        disk=DiskInfo(path="", total_gib=1000.0, free_gib=300.0),
    )


PROFILES = {
    "old office PC": machine("Windows", 8, cores=4, ram_bw=25.6),
    "processor only": machine("Linux", 32),
    "small laptop": machine("Windows", 16, (("nvidia", "GeForce RTX 3050 Laptop GPU", 4),), cores=6),
    "gaming card 2019": machine("Windows", 32, (("nvidia", "GeForce GTX 1660", 6),)),
    "mid range": machine("Windows", 32, (("nvidia", "GeForce RTX 3060", 12),)),
    "high end": machine("Linux", 64, (("nvidia", "GeForce RTX 4090", 24),), cores=16, ram_bw=89.6),
    "two cards": machine("Linux", 128, (("nvidia", "GeForce RTX 3090", 24), ("nvidia", "GeForce RTX 3090", 24)), cores=16),
    "AMD 12 GB": machine("Linux", 32, (("amd", "AMD Radeon RX 6700 XT", 12),)),
    "AMD 24 GB": machine("Windows", 64, (("amd", "AMD Radeon RX 7900 XTX", 24),), cores=12),
    "Intel Arc": machine("Windows", 32, (("intel", "Intel Arc B580", 12),)),
    "Mac 8 GB": machine("Darwin", 8, (("apple", "Apple M1", 6),), ram_bw=68),
    "Mac 64 GB": machine("Darwin", 64, (("apple", "Apple M3 Max", 48),), cores=12, ram_bw=400),
}
