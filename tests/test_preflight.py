"""Documents are read for what they are, and an advert's warnings are not missed."""

from __future__ import annotations

import zipfile
import zlib

from test_blueprints import pc

from local_ai_fit import docs_preflight, gpu_ad

FRENCH = "# Contrat de location\n" + "Le locataire paie le loyer et les charges pour la durée du bail dans les délais. " * 30


def pdf(body: bytes) -> bytes:
    stream = zlib.compress(body)
    return b"%PDF-1.7\n1 0 obj<< /Type /Page >>endobj\n2 0 obj<< /Length 9 >>stream\n" + stream + b"\nendstream endobj\n%%EOF"


def test_a_folder_report_finds_scans_duplicates_and_the_language(tmp_path):
    (tmp_path / "bail.md").write_text(FRENCH, encoding="utf-8")
    (tmp_path / "copie.md").write_text(FRENCH, encoding="utf-8")
    (tmp_path / "scan.pdf").write_bytes(pdf(b"q 100 0 0 100 0 0 cm /Im0 Do Q"))
    (tmp_path / "texte.pdf").write_bytes(pdf(b"BT /F1 12 Tf (" + b"Le loyer est dans le bail. " * 10 + b") Tj ET"))
    with zipfile.ZipFile(tmp_path / "note.docx", "w") as archive:
        archive.writestr("word/document.xml", "<w:p><w:t>Note pour le locataire et le bailleur</w:t></w:p>")
    (tmp_path / "photo.jpg").write_bytes(b"\xff\xd8\x00binary")
    report = docs_preflight.preflight(tmp_path, context=8192)
    assert report["files"] == 6 and report["readable"] == 3 and report["scanned_pdfs"] == ["scan.pdf"]
    assert len(report["duplicates"]) == 1 and report["other"] == 1
    assert report["language"] == "fr" and report["embedder"]["name"] == "BGE-M3" and report["top_k"] == 12
    assert report["chunks"] > 0 and any("Contrat de location" in q for q in report["questions"])


def test_an_advert_is_read_and_its_warnings_are_kept():
    ad = gpu_ad.read_advert("Vends RTX3060 12 Go, utilisée pour le minage, envoi uniquement. PC 16 go de RAM non inclus.")
    assert ad["gpu"] == "rtx 3060" and ad["vram_gib"] == 12
    assert {f["level"] for f in ad["flags"]} == {"ask"} and len(ad["flags"]) == 2
    assert gpu_ad.read_advert("RTX 4060 Ti 8GB or 16GB")["vram_gib"] is None


def test_the_verdict_compares_with_this_pc_and_never_judges_the_price():
    hw = pc(6, 32)
    good = gpu_ad.audit("RTX 3090 24GB, facture, très bon état", hw, price=600)
    assert good["verdict"] == "worth a test" and good["after"] and good["price_per_gib"] == 25.0
    assert "not sourced" in good["price_note"]
    assert gpu_ad.audit("RTX 3090 24GB pour pièces, artefacts", hw)["verdict"] == "walk away"
    assert gpu_ad.audit("Carte graphique puissante", hw)["verdict"] == "ask first"
