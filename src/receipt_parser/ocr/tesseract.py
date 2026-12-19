"""OCR step: image bytes -> text, with Tesseract (deu+eng).

Receipts are thin, low-contrast prints, so the image is first scaled up and
binarised. Several preprocessing variants exist because no single one is best
for both scanned PDFs and phone photos; the pipeline can try more than one and
keep the extraction that validates best.
"""
from __future__ import annotations

import io
import shutil

import cv2
import numpy as np
import pytesseract
from PIL import Image, ImageOps

try:  # iPhone photos
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:  # pragma: no cover
    pass

LANG = "deu+eng"
TARGET_WIDTH = 1800

# (name, preprocessing, tesseract page segmentation mode)
VARIANTS = [
    ("adaptive_psm4", "adaptive", 4),
    ("gray_psm6", "gray", 6),
]


def tesseract_available() -> bool:
    return shutil.which("tesseract") is not None


def load_gray(image_bytes: bytes) -> np.ndarray:
    """Decode any Pillow-readable image (JPEG, PNG, HEIC), apply EXIF rotation."""
    image = Image.open(io.BytesIO(image_bytes))
    image = ImageOps.exif_transpose(image).convert("L")
    return np.array(image)


def preprocess(gray: np.ndarray, mode: str) -> np.ndarray:
    if mode == "gray":
        return gray
    h, w = gray.shape
    if w < TARGET_WIDTH:
        scale = TARGET_WIDTH / w
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    if mode == "adaptive":
        return cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 41, 15
        )
    return gray


def ocr_variant(gray: np.ndarray, mode: str, psm: int) -> str:
    image = preprocess(gray, mode)
    return pytesseract.image_to_string(image, lang=LANG, config=f"--psm {psm}")


def ocr_image(image_bytes: bytes, variants=None) -> dict[str, str]:
    """Return {variant_name: text} for each requested variant."""
    gray = load_gray(image_bytes)
    return {
        name: ocr_variant(gray, mode, psm)
        for name, mode, psm in (variants or VARIANTS)
    }
