"""OCR, PDF handling and chunking."""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from app.chunking import chunk_pages, load_pages, Page
from app.config import Settings
from app.ocr import build_ocr, group_lines

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def test_group_lines_reading_order_and_blocks():
    boxes = [(120, 10, 200, 30, "world"), (10, 12, 100, 30, "Hello"),
             (10, 40, 90, 58, "second"), (10, 120, 90, 138, "new block")]
    assert group_lines(boxes) == "Hello world\nsecond\n\nnew block"


def test_rapidocr_reads_a_screenshot(tmp_path):
    img = Image.new("RGB", (900, 200), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype(FONT, 34)
    except OSError:
        font = ImageFont.load_default()
    draw.text((30, 40), "Invoice total 1,240 EUR", fill="black", font=font)
    draw.text((30, 110), "Due on 30 November", fill="black", font=font)
    ocr = build_ocr(Settings(_env_file=None, ocr_provider="rapidocr"))
    text = ocr.image_to_text(img)
    assert "1,240" in text and "November" in text


def test_scanned_pdf_pages_are_ocred(brain):
    docs = {d["name"]: d for d in brain.vaults.get("product-team").documents()}
    scan = docs["support-agreement-scan.pdf"]
    assert scan["kind"] == "pdf" and scan["ocr"] and scan["chunks"] >= 1
    assert docs["q4-roadmap.pdf"]["ocr"] is False  # text PDF: read directly, no OCR
    assert docs["pricing-page.png"]["ocr"] is True


def test_chunks_carry_page_and_section(brain):
    chunks = brain.vaults.get("product-team").chunks
    roadmap = [c for c in chunks if c.document == "q4-roadmap.pdf"]
    assert {c.page for c in roadmap} == {1, 2}
    notes = [c for c in chunks if c.document.endswith(".md")]
    assert any(c.section for c in notes)


def test_chunking_respects_size_and_overlap():
    text = "# Title\n\n" + " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = chunk_pages("long.md", [Page(text=text, kind="text", page=None, method="text")], size=300, overlap=50)
    assert len(chunks) > 5
    assert all(len(c.text) <= 300 + 60 for c in chunks)
    assert all(c.section == "Title" for c in chunks)


def test_ocr_cache_skips_repeat_work(brain, settings):
    vault = brain.vaults.get("travel")
    cache = (settings.index_dir / "travel" / "ocr_cache.json")
    assert cache.exists() and cache.stat().st_size > 100
    assert vault.ingest()["chunks"] == len(vault.chunks)
