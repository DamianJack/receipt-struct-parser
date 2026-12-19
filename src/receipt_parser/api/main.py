"""FastAPI service.

    uvicorn receipt_parser.api.main:app --reload            # http://localhost:8000

POST /extract           image (or text) in, validated ExtractResponse out
GET  /receipts          saved receipts
GET  /receipts/{id}     one receipt
PUT  /receipts/{id}     save user corrections (re-validated)
DELETE /receipts/{id}
GET  /spending/monthly  monthly totals per category
GET  /extractors        which extractors can run here
GET  /health
GET  /docs              Swagger UI (try every endpoint in the browser); / redirects here
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path

from receipt_parser import ocr
from receipt_parser.api import db
from receipt_parser.pipeline.registry import AVAILABLE, get_extractor
from receipt_parser.pipeline import extract_image, extract_text
from typing import Literal

from receipt_parser.core.schemas import ExtractResponse, Receipt

ExtractorName = Literal["rules", "bilstm_crf", "llm", "naive"]


class ExtractResult(ExtractResponse):
    id: int | None = None   # row id in the database (null when save=false)
from receipt_parser.core.validation import build_response

MAX_BYTES = 10 * 1024 * 1024



@asynccontextmanager
async def lifespan(_app):
    db.init()
    yield


DESCRIPTION = """
Photo of a German supermarket receipt -> validated JSON (items, categories, total) -> monthly spending.

1. **POST /extract**: upload a receipt photo (or paste OCR text), pick an extractor.
2. Check `status`: `ok`, `flagged` (with reasons in `errors`) or `failed`.
3. **PUT /receipts/{id}**: send corrected data; it is validated again.
4. **GET /spending/monthly**: totals per month and category.
"""

# Swagger UI files are vendored in api/swagger_ui, so /docs also works offline.
app = FastAPI(title="Receipt Struct Parser", version="0.2.0", description=DESCRIPTION,
              lifespan=lifespan, docs_url=None)
app.mount("/swagger", StaticFiles(directory=Path(__file__).parent / "swagger_ui"), name="swagger")


@app.get("/docs", include_in_schema=False)
def docs():
    return get_swagger_ui_html(
        openapi_url=app.openapi_url, title="Receipt Struct Parser · API",
        swagger_js_url="/swagger/swagger-ui-bundle.js", swagger_css_url="/swagger/swagger-ui.css",
        swagger_favicon_url="/swagger/favicon-32x32.png",
    )


@app.get("/", include_in_schema=False)
def index():
    return RedirectResponse("/docs")


@app.get("/health", tags=["service"])
def health():
    return {"status": "ok", "tesseract": ocr.tesseract_available()}


@app.get("/extractors", tags=["service"])
def extractors():
    out = {}
    for name in AVAILABLE:
        try:
            module = get_extractor(name)
            ready = getattr(module, "is_ready", lambda: True)()
            out[name] = {"ready": bool(ready), "note": getattr(module, "NOTE", "")}
        except Exception as e:  # missing optional dependency
            out[name] = {"ready": False, "note": f"{type(e).__name__}: {e}"}
    return out


@app.post("/extract", tags=["extract"], response_model=ExtractResult)
async def extract(
    file: UploadFile | None = File(default=None, description="receipt photo (JPG, PNG, HEIC)"),
    text: str | None = Form(default=None, description="or: OCR text, if you have no photo"),
    extractor: ExtractorName = Query("rules"),
    save: bool = Query(True, description="store the result in the database"),
):
    """Receipt photo (or text) in, validated JSON out. Never returns invalid data:
    the status is ok, flagged (reasons in `errors`) or failed."""
    if file is not None:
        content = await file.read()
        if len(content) > MAX_BYTES:
            raise HTTPException(413, "image larger than 10 MB")
        resp = extract_image(content, extractor)
    elif text:
        resp = extract_text(text, extractor)
    else:
        raise HTTPException(400, "send an image file or text")
    result = resp.model_dump(mode="json")
    result["id"] = db.save(resp) if save else None
    return result


@app.get("/receipts", tags=["receipts"])
def receipts():
    return db.list_receipts()


@app.get("/receipts/{receipt_id}", tags=["receipts"])
def receipt(receipt_id: int):
    row = db.get(receipt_id)
    if not row:
        raise HTTPException(404, "not found")
    return row


@app.put("/receipts/{receipt_id}", tags=["receipts"], response_model=ExtractResult)
def correct_receipt(receipt_id: int, corrected: dict):
    """The user fixed fields in the web page. Corrections are validated with
    the same rules as extractor output, so the database stays consistent."""
    row = db.get(receipt_id)
    if not row:
        raise HTTPException(404, "not found")
    old = row["response"]
    for item in corrected.get("items", []):
        item["confidence"] = {}           # a person checked it
    corrected["confidence"] = {}
    resp = build_response(corrected, extractor=old.get("extractor", "unknown") + "+user",
                          input_type=old.get("input_type", "image"),
                          source_text=old.get("source_text"), timings_ms=old.get("timings_ms"))
    db.update(receipt_id, resp)
    result = resp.model_dump(mode="json")
    result["id"] = receipt_id
    return result


@app.delete("/receipts/{receipt_id}", tags=["receipts"])
def delete_receipt(receipt_id: int):
    if not db.delete(receipt_id):
        raise HTTPException(404, "not found")
    return {"deleted": receipt_id}


@app.get("/spending/monthly", tags=["spending"])
def spending():
    return db.monthly_spending()


@app.get("/schema", include_in_schema=False)
def schema():
    return Receipt.model_json_schema()
