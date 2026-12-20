"""The whole pipeline in one place:

photo -> OCR (several preprocessing variants) -> extractor -> build_response()

For each OCR variant the extractor runs once; the response that validates best
is returned (ok > flagged with few problems > failed). This "self-consistency"
trick uses the business rules (items sum to the total) as a free signal of
which OCR text was readable.
"""
from __future__ import annotations

import time
from datetime import date

from receipt_parser import ocr
from receipt_parser.pipeline.registry import get_extractor
from receipt_parser.core.redact import redact
from receipt_parser.core.schemas import ExtractResponse
from receipt_parser.core.validation import build_response

STATUS_RANK = {"ok": 0, "flagged": 1, "failed": 2}


def _rank(resp: ExtractResponse) -> tuple:
    n_items = len(resp.data.items) if resp.data else 0
    return (STATUS_RANK[resp.status], len(resp.errors), -n_items)


def extract_text(text: str, extractor: str = "rules", input_type: str = "text",
                 today: date | None = None, timings: dict | None = None) -> ExtractResponse:
    module = get_extractor(extractor)
    t0 = time.perf_counter()
    try:
        raw = module.extract(text, today=today)
    except Exception as e:  # an extractor bug must never crash the API
        raw = {"_error": f"{type(e).__name__}: {e}"}
    timings = dict(timings or {})
    timings["extract"] = round((time.perf_counter() - t0) * 1000, 1)
    return build_response(raw, extractor=module.NAME, input_type=input_type,
                          source_text=redact(text), timings_ms=timings, today=today)


def extract_image(image_bytes: bytes, extractor: str = "rules",
                  today: date | None = None, variants=None) -> ExtractResponse:
    t0 = time.perf_counter()
    module = get_extractor(extractor)
    if variants is None and getattr(module, "MAX_OCR_VARIANTS", None):
        variants = ocr.VARIANTS[: module.MAX_OCR_VARIANTS]
    try:
        texts = ocr.ocr_image(image_bytes, variants)
    except Exception as e:
        return ExtractResponse(status="failed", errors=[f"could not read image: {e}"],
                               extractor=extractor, input_type="image")
    ocr_ms = round((time.perf_counter() - t0) * 1000, 1)
    return extract_from_texts(texts, extractor, today, ocr_ms)


def extract_from_texts(texts: dict[str, str], extractor: str = "rules",
                       today: date | None = None, ocr_ms: float = 0.0) -> ExtractResponse:
    """Run the extractor on every OCR variant and keep the best-validating result."""
    limit = getattr(get_extractor(extractor), "MAX_OCR_VARIANTS", None)
    if limit:
        texts = dict(list(texts.items())[:limit])
    best = None
    for name, text in texts.items():
        resp = extract_text(text, extractor, "image", today, {"ocr": ocr_ms})
        resp.timings_ms["ocr_variant_" + name] = 1.0
        if best is None or _rank(resp) < _rank(best):
            best = resp
    return best
