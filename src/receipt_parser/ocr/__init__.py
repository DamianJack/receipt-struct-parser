"""OCR: image bytes -> text (Tesseract)."""
from receipt_parser.ocr.tesseract import VARIANTS, ocr_image, tesseract_available

__all__ = ["VARIANTS", "ocr_image", "tesseract_available"]
