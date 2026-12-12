"""
ocr_pipeline.py
---------------
Extracts clean text from government forms (PDF or image).
Handles three input types automatically:
  1. Text-based PDF  → pdfplumber (fast, no OCR needed)
  2. Image-based PDF → convert pages to images → EasyOCR
  3. Raw image file  → EasyOCR directly

EasyOCR restriction: Arabic is only compatible with English and a few
other RTL scripts — French (Latin) cannot share the same reader instance.
We work around this by running TWO readers on every image and merging
results: the Arabic+English reader and the French+English reader each
score every text block, and the higher-confidence reading wins.

Output: a plain .txt file next to the input, one line per detected text block.

Install:
    pip install pdfplumber easyocr pdf2image pillow
    # poppler is also required for pdf2image:
    # Ubuntu/Debian: sudo apt install poppler-utils
    # macOS:         brew install poppler
"""

import os
import numpy as np
import sys
import json
import pdfplumber
import easyocr
from pdf2image import convert_from_path
from pathlib import Path
from PIL import Image

# ── Configuration ─────────────────────────────────────────────────────────────

# Two reader configs — cannot be merged into one (EasyOCR restriction).
# LANGS_AR  : Arabic script + English (numbers, dates)
# LANGS_LAT : French/Latin script + English
LANGS_AR  = ["ar", "en"]
LANGS_LAT = ["fr", "en"]

# Minimum confidence to keep any OCR block (0.0–1.0).
# 0.3 is permissive. Raise to 0.5 if you see a lot of noise.
MIN_CONFIDENCE = 0.3

# DPI for rasterising PDF pages. 200 = fast, 300 = more accurate on small text.
RASTER_DPI = 300

# ── Reader factory (lazy, cached) ─────────────────────────────────────────────

_readers: dict = {}

def get_readers(gpu: bool = False) -> tuple:
    """
    Return (reader_ar, reader_lat), initialising them once and caching.
    EasyOCR downloads ~300 MB of model weights per reader on first run.
    """
    if "ar" not in _readers:
        print("[OCR] Loading Arabic+English reader…")
        _readers["ar"] = easyocr.Reader(LANGS_AR, gpu=gpu)
    if "lat" not in _readers:
        print("[OCR] Loading French+English reader…")
        _readers["lat"] = easyocr.Reader(LANGS_LAT, gpu=gpu)
    return _readers["ar"], _readers["lat"]

# ── Helpers ───────────────────────────────────────────────────────────────────

def is_image_pdf(pdf_path: str) -> bool:
    """
    Return True when the PDF has no usable text layer (i.e. it is a scan).
    Strategy: extract text from the first three pages with pdfplumber.
    Fewer than 20 characters total → treat as image-only.
    """
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages[:3]:
            text = page.extract_text() or ""
            if len(text.strip()) > 20:
                return False
    return True


def extract_text_pdf(pdf_path: str) -> str:
    """Extract text from a text-based PDF. Preserves page boundaries."""
    lines = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, 1):
            text = page.dedupe_chars().extract_text() or ""
            lines.append(f"── Page {i} ──────────────────────────────")
            lines.append(text.strip())
    return "\n".join(lines)


def _sort_blocks(blocks: list[dict]) -> list[dict]:
    """Sort OCR blocks top-to-bottom, then left-to-right."""
    return sorted(blocks, key=lambda r: (
        (r["bbox"][0][1] + r["bbox"][2][1]) / 2,
        (r["bbox"][0][0] + r["bbox"][2][0]) / 2,
    ))


def _iou(bbox_a, bbox_b) -> float:
    """
    Intersection-over-Union for two EasyOCR bounding boxes.
    Each bbox is [[x0,y0],[x1,y0],[x1,y1],[x0,y1]].
    Used to decide whether two blocks from different readers cover the same region.
    """
    ax0 = min(p[0] for p in bbox_a); ax1 = max(p[0] for p in bbox_a)
    ay0 = min(p[1] for p in bbox_a); ay1 = max(p[1] for p in bbox_a)
    bx0 = min(p[0] for p in bbox_b); bx1 = max(p[0] for p in bbox_b)
    by0 = min(p[1] for p in bbox_b); by1 = max(p[1] for p in bbox_b)

    ix0 = max(ax0, bx0); ix1 = min(ax1, bx1)
    iy0 = max(ay0, by0); iy1 = min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0

    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = (ax1 - ax0) * (ay1 - ay0)
    area_b = (bx1 - bx0) * (by1 - by0)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _merge_readers(results_ar: list, results_lat: list) -> list[dict]:
    """
    Merge blocks from the Arabic reader and the French reader.
    For overlapping regions (IoU > 0.5) the block with higher confidence wins.
    Non-overlapping blocks from either reader are kept as-is.
    """
    def to_dicts(raw):
        return [
            {"text": text, "confidence": conf, "bbox": bbox}
            for bbox, text, conf in raw
            if conf >= MIN_CONFIDENCE and text.strip()
        ]

    blocks_ar  = to_dicts(results_ar)
    blocks_lat = to_dicts(results_lat)
    used_lat = set()
    merged = []

    for ba in blocks_ar:
        best_lat = None
        best_iou = 0.0
        for j, bl in enumerate(blocks_lat):
            iou = _iou(ba["bbox"], bl["bbox"])
            if iou > best_iou:
                best_iou = iou
                best_lat = (j, bl)

        if best_lat and best_iou > 0.5:
            j, bl = best_lat
            # Keep whichever reading has higher confidence
            merged.append(ba if ba["confidence"] >= bl["confidence"] else bl)
            used_lat.add(j)
        else:
            merged.append(ba)

    # Add Latin blocks that had no Arabic counterpart
    for j, bl in enumerate(blocks_lat):
        if j not in used_lat:
            merged.append(bl)

    return _sort_blocks(merged)


def ocr_image(image: Image.Image) -> list[dict]:
    """
    Run both readers on a PIL image and return merged, sorted blocks.
    """
    reader_ar, reader_lat = get_readers()

    # EasyOCR requires a NumPy array, not a PIL Image.
    img_array = np.array(image.convert("RGB"))

    raw_ar  = reader_ar.readtext(img_array, detail=1, paragraph=False)
    raw_lat = reader_lat.readtext(img_array, detail=1, paragraph=False)
    return _merge_readers(raw_ar, raw_lat)

def ocr_pdf(pdf_path: str) -> str:
    """Rasterise every PDF page and OCR it. Returns combined plain text."""
    images = convert_from_path(pdf_path, dpi=RASTER_DPI)
    lines = []
    for i, img in enumerate(images, 1):
        lines.append(f"── Page {i} ──────────────────────────────")
        blocks = ocr_image(img)
        lines.extend(b["text"] for b in blocks)
    return "\n".join(lines)


def ocr_image_file(image_path: str) -> str:
    """OCR a raw image file (PNG, JPG, TIFF, …)."""
    img = Image.open(image_path).convert("RGB")
    blocks = ocr_image(img)
    return "\n".join(b["text"] for b in blocks)

# ── Main pipeline ─────────────────────────────────────────────────────────────

def process_form(input_path: str, output_dir: str = None) -> str:
    """
    Full pipeline for one form file.
    Writes extracted text to <output_dir>/<stem>.txt and returns the text.
    """
    path = Path(input_path)
    out_path = Path(output_dir or path.parent) / (path.stem + ".txt")
    ext = path.suffix.lower()

    if ext == ".pdf":
        if is_image_pdf(input_path):
            print(f"[OCR]  {path.name} → image-based PDF ({RASTER_DPI} DPI)")
            text = ocr_pdf(input_path)
        else:
            print(f"[TEXT] {path.name} → text-based PDF")
            text = extract_text_pdf(input_path)
    elif ext in {".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".webp"}:
        print(f"[OCR]  {path.name} → image file")
        text = ocr_image_file(input_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    out_path.write_text(text, encoding="utf-8")
    
    print(f"[DONE] → {out_path}")
    return text


def process_folder(folder: str, output_dir: str = None) -> dict[str, str]:
    """
    Process every PDF and image in a folder. Returns filename → text dict.
    Initialises EasyOCR readers once and reuses them for all files.
    """
    folder = Path(folder)
    supported = {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".webp"}
    files = sorted(f for f in folder.iterdir() if f.suffix.lower() in supported)

    if not files:
        print(f"No supported files in {folder}")
        return {}

    # Pre-load readers if any file will need OCR
    needs_ocr = any(
        f.suffix.lower() != ".pdf" or is_image_pdf(str(f))
        for f in files
    )
    if needs_ocr:
        get_readers()   # warm up both readers now, once

    results = {}
    for f in files:
        print(f"\n{'─'*50}")
        try:
            text = process_form(str(f), output_dir)
            results[f.name] = text
        except Exception as e:
            print(f"[ERROR] {f.name}: {e}")
            results[f.name] = ""
    return results

# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    """
    Usage:
        python ocr_pipeline.py <file_or_folder> [output_dir]

    Examples:
        python ocr_pipeline.py forms/form_01.pdf
        python ocr_pipeline.py forms/ extracted/
    """
    if len(sys.argv) < 2:
        print("Usage: python ocr_pipeline.py <file_or_folder> [output_dir]")
        sys.exit(1)

    target  = sys.argv[1]
    out_dir = sys.argv[2] if len(sys.argv) > 2 else None

    if os.path.isdir(target):
        results = process_folder(target, out_dir)
        print(f"\n✓ Processed {len(results)} files.")
    elif os.path.isfile(target):
        process_form(target, out_dir)
    else:
        print(f"Path not found: {target}")
        sys.exit(1)