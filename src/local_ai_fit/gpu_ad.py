"""Read a used graphics card advert before paying: what it would run here, and what to ask.

The advert is text you paste (French or English). No price database is used, so the price is
never called good or bad: only your own dated reference can be compared with it.
"""

from __future__ import annotations

import re
from typing import Any

from .gpu_db import _GPU_TABLE
from .models import HardwareInfo
from .service import analyze_catalog, apply_hardware_overrides

_FLAGS: tuple[tuple[str, str, str], ...] = (
    ("stop", r"pour\s+pi[eè]ces|for\s+parts|\bhs\b|ne\s+fonctionne|not\s+working|d[eé]fectueu|artefact|artifact",
     "Sold as broken or with display faults."),
    ("stop", r"western\s*union|mandat\s+cash|paypal\s+(amis|proche)|friends?\s*(and|&)\s*family|virement\s+(avant|d'abord)|"
             r"coupon|pcs\s+mastercard|transcash|paiement\s+hors", "Asks for a payment with no protection for the buyer."),
    ("ask", r"\bmin(ing|age|[eé]e?\b)|\brig\b|ferme\s+de\s+min", "Mentions mining: fans and heat paste may be worn."),
    ("ask", r"bios\s+(modifi|flash)|modded\s+bios|flashed", "Changed firmware: ask for the original one."),
    ("ask", r"r[eé]par[eé]|repaired|reball|reflow|soud", "Has been repaired."),
    ("ask", r"non\s+test[eé]|untested|en\s+l'[eé]tat|as[- ]is|sans\s+garantie\s+de\s+fonctionnement", "Not tested by the seller."),
    ("ask", r"envoi\s+uniquement|shipping\s+only|pas\s+de\s+main\s+propre", "You cannot see it running before paying."),
    ("ask", r"sans\s+facture|no\s+(receipt|invoice)", "No invoice: the maker's warranty may not apply."),
    ("note", r"blower|turbine", "Blower cooler: louder, meant for cases with several cards."),
    ("note", r"sans\s+bo[iî]te|no\s+box", "No original box."),
)

QUESTIONS = (
    "How long have you had it, and what did it do (games, rendering, mining)?",
    "Do you have the invoice, and is the maker's warranty still running?",
    "Has it been opened, repasted, repaired or had its firmware changed?",
    "Can I see it run under load before paying?",
    "Which exact model is it (maker and reference on the label), and how much memory?",
)

TESTS = (
    "nvidia-smi (or GPU-Z): the name and memory match the advert.",
    "Run a demanding game or benchmark 15 minutes: no crash, no coloured squares or lines.",
    "Watch temperature and slowdowns meanwhile: nvidia-smi --query-gpu=temperature.gpu,clocks_throttle_reasons.active --format=csv -l 5",
    "Listen to the fans: no grinding or rattling.",
    "Run a model that fills the card: wtl doctor --measure, then wtl test.",
)


def read_advert(text: str, vram_gib: float | None = None) -> dict[str, Any]:
    low = " ".join(text.lower().replace("\u00a0", " ").split())
    low = re.sub(r"\b(rtx|gtx|rx)\s*(\d)", r"\1 \2", low)
    pattern = next((p for p, _ in _GPU_TABLE if re.search(rf"(?<![a-z0-9]){re.escape(p)}(?![0-9])", low)), None)
    sizes = sorted({int(n) for n in re.findall(r"(?<![\d.])(\d{1,3})\s*(?:gib|gb|go|g)\b(?!\s*(?:de\s+)?(?:ram|ddr|ssd))", low)
                    if int(n) in (4, 6, 8, 10, 11, 12, 16, 20, 24, 32, 48)})
    stated = vram_gib or (sizes[0] if len(sizes) == 1 else None)
    flags = [{"level": level, "found": found.group(0), "why": why}
             for level, expression, why in _FLAGS if (found := re.search(expression, low))]
    return {"gpu": pattern, "vram_gib": stated, "vram_choices": sizes, "flags": flags}


def _best(hw: HardwareInfo) -> dict[str, Any] | None:
    _, results = analyze_catalog(hw, use_case="general", ctx_size=8192, use_total_vram=True)
    if not results:
        return None
    fit = results[0]
    return {"model": f"{fit.model.name} {fit.quant.name}", "where": "graphics card" if fit.fit_tier in ("optimal_gpu", "tight_gpu")
            else "partly in RAM", "speed": fit.speed.range_text() + " tokens a second (estimate)"}


def audit(text: str, hw: HardwareInfo, price: float | None = None, vram_gib: float | None = None) -> dict[str, Any]:
    advert = read_advert(text, vram_gib)
    current = hw.gpus[0] if hw.gpus else None
    after = None
    if advert["gpu"] and advert["vram_gib"]:
        name = advert["gpu"].upper().replace(" TI", " Ti").replace(" SUPER", " SUPER")
        after = _best(apply_hardware_overrides(hw, gpu_name=name, gpu_vram_gib=float(advert["vram_gib"])))
    levels = {f["level"] for f in advert["flags"]}
    if "stop" in levels:
        verdict, why = "walk away", "A sign that costs the money or the card."
    elif not advert["gpu"] or not advert["vram_gib"]:
        verdict, why = "ask first", "The exact card or its memory is not clear from the advert."
    elif "ask" in levels:
        verdict, why = "ask first", "Get answers to the points found before going further."
    else:
        verdict, why = "worth a test", "Nothing alarming in the text, which proves nothing about the card: test it."
    checks = [
        "Length, thickness and number of slots against your case.",
        "Power connectors and wattage: compare the maker's figure for this exact card with your power supply.",
        "A free PCIe x16 slot on your motherboard, and the drivers for this maker on your system.",
    ]
    return {
        **advert, "current": None if current is None else {"name": current.name, "vram_gib": current.vram_total_gib},
        "now": _best(hw), "after": after,
        "price": price, "price_per_gib": round(price / advert["vram_gib"], 1) if price and advert["vram_gib"] else None,
        "price_note": "price not sourced: compare with sold listings of the same week yourself",
        "compatibility": checks, "questions": list(QUESTIONS), "tests": list(TESTS), "verdict": verdict, "why": why,
    }
