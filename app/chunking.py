"""Load files (text, PDF, images) and split them into overlapping, heading-aware chunks."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from .ocr import OCRCache, OCREngine

TEXT_EXTENSIONS = {".md", ".txt"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS | IMAGE_EXTENSIONS | {".pdf"}
# A PDF page with less extractable text than this is treated as scanned and sent to OCR.
MIN_PDF_TEXT_CHARS = 40


@dataclass
class Chunk:
    id: str
    document: str
    section: str
    text: str
    kind: str = "text"  # text | pdf | image | memory
    page: int | None = None
    method: str = "text"  # text | ocr
    metadata: dict = field(default_factory=dict)


@dataclass
class Page:
    """One unit of a source file: a whole text file, one PDF page, or one image."""

    text: str
    kind: str
    page: int | None
    method: str


def kind_of(path: Path) -> str:
    ext = path.suffix.lower()
    return "image" if ext in IMAGE_EXTENSIONS else "pdf" if ext == ".pdf" else "text"


def load_pages(path: Path, ocr: OCREngine | None, cache: OCRCache | None = None) -> list[Page]:
    ext = path.suffix.lower()
    run = (lambda img: cache.get_or_run(ocr, img)) if cache else (lambda img: ocr.image_to_text(img))

    if ext in TEXT_EXTENSIONS:
        return [Page(path.read_text(encoding="utf-8", errors="ignore"), "text", None, "text")]

    if ext in IMAGE_EXTENSIONS:
        if ocr is None:
            return []
        with Image.open(path) as img:
            return [Page(run(img), "image", None, "ocr")]

    if ext == ".pdf":
        from pypdf import PdfReader

        pages: list[Page] = []
        reader = PdfReader(str(path))
        for i, pdf_page in enumerate(reader.pages, start=1):
            text = (pdf_page.extract_text() or "").strip()
            if len(text) >= MIN_PDF_TEXT_CHARS or ocr is None:
                pages.append(Page(text, "pdf", i, "text"))
            else:  # scanned page: render it and OCR the picture
                pages.append(Page(run(_render_pdf_page(path, i - 1)), "pdf", i, "ocr"))
        return pages
    return []


def _render_pdf_page(path: Path, index: int, scale: float = 2.0) -> Image.Image:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(path))
    try:
        return pdf[index].render(scale=scale).to_pil()
    finally:
        pdf.close()


def _split_sections(text: str) -> list[tuple[str, str]]:
    """Split markdown into (heading, body) pairs. Plain text becomes one section."""
    sections: list[tuple[str, str]] = []
    heading, buf = "", []
    for line in text.splitlines():
        m = re.match(r"^#{1,6}\s+(.*)", line)
        if m:
            if "".join(buf).strip():
                sections.append((heading, "\n".join(buf).strip()))
            heading, buf = m.group(1).strip(), []
        else:
            buf.append(line)
    if "".join(buf).strip():
        sections.append((heading, "\n".join(buf).strip()))
    return sections


def _window(text: str, size: int, overlap: int) -> list[str]:
    """Pack paragraphs into windows of at most `size` chars, with `overlap` chars carried over."""
    paragraphs: list[str] = []
    for block in re.split(r"\n\s*\n", text):
        lines = [ln for ln in block.strip().splitlines() if ln.strip()]
        if lines and all(re.match(r"\s*([-*•]|\d+[.)])\s+", ln) for ln in lines):
            paragraphs.extend(ln.strip() for ln in lines)  # one list item = one paragraph
        elif lines:
            paragraphs.append("\n".join(lines))
    pieces: list[str] = []
    for p in paragraphs:  # hard-split very long paragraphs
        while len(p) > size:
            cut = max(p.rfind(". ", 0, size), p.rfind(".\n", 0, size))  # prefer a sentence boundary
            cut = cut + 1 if cut > size // 2 else p.rfind(" ", 0, size)
            cut = cut if cut > size // 2 else size
            pieces.append(p[:cut].strip())
            p = p[cut:].strip()
        if p:
            pieces.append(p)

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + len(piece) + 2 > size:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            if tail and " " in tail:
                tail = tail[tail.find(" ") + 1:]  # start overlap on a word boundary
            current = f"{tail}\n\n{piece}".strip() if tail else piece
        else:
            current = f"{current}\n\n{piece}" if current else piece
    if current:
        chunks.append(current)
    return chunks


def chunk_pages(name: str, pages: list[Page], size: int = 500, overlap: int = 80) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page in pages:
        for heading, body in _split_sections(page.text):
            for piece in _window(body, size, overlap):
                embed_text = f"{heading}\n{piece}" if heading else piece
                chunks.append(Chunk(id=f"{name}#{len(chunks)}", document=name, section=heading, text=embed_text,
                                    kind=page.kind, page=page.page, method=page.method))
    return chunks
