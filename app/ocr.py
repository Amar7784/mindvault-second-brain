"""OCR backends for screenshots, photos and scanned PDF pages.

Every backend takes a PIL image and returns plain text with one line per visual line and a
blank line between visual blocks (chat bubbles, table rows far apart, paragraphs), so the
chunker can keep related lines together.
"""
from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Protocol

from PIL import Image


class OCREngine(Protocol):
    name: str

    def image_to_text(self, image: Image.Image) -> str: ...


def group_lines(boxes: list[tuple[float, float, float, float, str]]) -> str:
    """Turn word/phrase boxes (x0, y0, x1, y1, text) into reading-order lines.

    Boxes whose vertical centres are within half a line height of each other share a line.
    A vertical gap bigger than ~0.9 of a line height starts a new block (blank line)."""
    items = sorted((b for b in boxes if b[4].strip()), key=lambda b: ((b[1] + b[3]) / 2, b[0]))
    lines: list[dict] = []
    for x0, y0, x1, y1, text in items:
        yc, h = (y0 + y1) / 2, max(1.0, y1 - y0)
        if lines and abs(yc - lines[-1]["yc"]) < 0.5 * max(h, lines[-1]["h"]):
            line = lines[-1]
            line["parts"].append((x0, text.strip()))
            line["y1"] = max(line["y1"], y1)
        else:
            lines.append({"yc": yc, "h": h, "y0": y0, "y1": y1, "parts": [(x0, text.strip())]})
    out: list[str] = []
    prev = None
    for line in lines:
        if prev is not None and line["y0"] - prev["y1"] > 0.9 * prev["h"]:
            out.append("")
        out.append(" ".join(t for _, t in sorted(line["parts"])))
        prev = line
    return "\n".join(out).strip()


class RapidOCREngine:
    """Offline OCR: PaddleOCR (PP-OCR) models exported to ONNX and bundled with the `rapidocr` pip package."""

    name = "rapidocr"

    def __init__(self, max_side: int = 0, threads: int = 0, rec_batch: int = 0) -> None:
        import logging

        from rapidocr import RapidOCR

        logging.getLogger("RapidOCR").setLevel(logging.WARNING)
        params: dict = {}
        if max_side:
            params["Global.max_side_len"] = max_side
            # never upscale for detection (the default grows the short side to 736 px, costly on tall screenshots)
            params["Det.limit_type"] = "max"
            params["Det.limit_side_len"] = max_side
        if threads:
            params["EngineConfig.onnxruntime.intra_op_num_threads"] = threads
            params["EngineConfig.onnxruntime.inter_op_num_threads"] = threads
        if rec_batch:
            params["Rec.rec_batch_num"] = rec_batch
        self.engine = RapidOCR(params=params) if params else RapidOCR()
        self.max_side = max_side
        self._lock = threading.Lock()

    def image_to_text(self, image: Image.Image) -> str:
        import numpy as np

        image = image.convert("RGB")
        if self.max_side and max(image.size) > self.max_side:
            image.thumbnail((self.max_side, self.max_side))  # big images cost a lot of memory to OCR
        with self._lock:
            result = self.engine(np.array(image))
        if result.boxes is None or result.txts is None:
            return ""
        boxes = []
        for points, text in zip(result.boxes, result.txts):
            xs, ys = [float(p[0]) for p in points], [float(p[1]) for p in points]
            boxes.append((min(xs), min(ys), max(xs), max(ys), text))
        return group_lines(boxes)


class TesseractEngine:
    name = "tesseract"

    def image_to_text(self, image: Image.Image) -> str:
        import pytesseract

        data = pytesseract.image_to_data(image.convert("RGB"), output_type=pytesseract.Output.DICT)
        boxes = [
            (data["left"][i], data["top"][i], data["left"][i] + data["width"][i], data["top"][i] + data["height"][i],
             data["text"][i])
            for i in range(len(data["text"]))
            if str(data["text"][i]).strip() and float(data["conf"][i]) >= 0
        ]
        return group_lines(boxes)


class GeminiVisionEngine:
    """Uses a Gemini model to transcribe the image. Handles messy screenshots and handwriting best."""

    name = "gemini"
    PROMPT = ("Transcribe all text in this image exactly as written, in reading order. "
              "Put each visual line on its own line and a blank line between separate blocks "
              "(messages, cards, paragraphs). Output only the text.")

    def __init__(self, settings) -> None:
        from .google_ai import gemini_client

        self.client = gemini_client(settings)
        self.model = settings.gemini_ocr_model

    def image_to_text(self, image: Image.Image) -> str:
        resp = self.client.models.generate_content(model=self.model, contents=[self.PROMPT, image.convert("RGB")])
        return (resp.text or "").strip()


def build_ocr(settings) -> OCREngine | None:
    p = settings.ocr_provider
    if p == "none":
        return None
    if p == "rapidocr":
        return RapidOCREngine(settings.ocr_max_side, settings.ocr_threads, settings.ocr_rec_batch)
    if p == "tesseract":
        return TesseractEngine()
    if p == "gemini":
        return GeminiVisionEngine(settings)
    raise ValueError(f"Unknown OCR_PROVIDER: {p}")


class OCRCache:
    """OCR is the slow step, so results are cached by engine + a hash of the source file (and page).
    Re-indexing is then instant, and a cached image is never even decoded again."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        try:
            self.data: dict[str, str] = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.data = {}

    @staticmethod
    def key(engine: str, image: Image.Image) -> str:
        img = image.convert("RGB")
        digest = hashlib.sha256(img.tobytes() + str(img.size).encode()).hexdigest()
        return f"{engine}:{digest}"

    def get_or_run(self, engine: OCREngine, image: Image.Image) -> str:
        return self.get_or_make(engine, self.key(engine.name, image), lambda: image)

    def get_or_make(self, engine: OCREngine, key: str, make_image) -> str:
        """Look up `key`; only on a miss build the image (decode or render it) and run OCR."""
        k = key if key.startswith(f"{engine.name}:") else f"{engine.name}:{key}"
        with self._lock:
            if k in self.data:
                return self.data[k]
        text = engine.image_to_text(make_image())
        with self._lock:
            self.data[k] = text
        return text

    @staticmethod
    def file_key(path: Path, page: int | None = None) -> str:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        return f"file:{digest}" + (f":p{page}" if page is not None else "")

    def save(self) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data, indent=1), encoding="utf-8")
