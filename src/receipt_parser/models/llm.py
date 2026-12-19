"""Extractor 3: LLM with constrained decoding (OCR text -> JSON that must fit the schema).

"Constrained decoding" means the model is not *asked* to produce valid JSON,
it is *forced* to: at every generation step, tokens that would break the JSON
schema are masked out (a grammar built from the schema). So the output always
parses, money is always an integer, and category is always one of the 9
allowed values.

We use Ollama (runs locally, e.g. `ollama pull qwen2.5:3b`). Its `format`
parameter takes a JSON schema and turns it into such a grammar (llama.cpp).

    OLLAMA_URL=http://localhost:11434  OLLAMA_MODEL=qwen2.5:3b

Per-field confidence: the LLM gives no calibrated scores, so we compare its
answer with the rule baseline: where both agree, confidence is high; where
they disagree, low, and the web page asks the user to check that field.
"""
from __future__ import annotations

import json
import os
from datetime import date

import httpx

from receipt_parser.baselines import rules
from receipt_parser.core.schemas import Category

NAME = "llm"
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:3b")
NOTE = f"Ollama {MODEL}, JSON-schema constrained decoding"
# one LLM call per receipt: use only the first OCR variant
MAX_OCR_VARIANTS = 1
TIMEOUT = float(os.environ.get("OLLAMA_TIMEOUT", "120"))

CATEGORIES = list(Category.__args__)

# Smaller than the API schema on purpose: only what the model must decide.
EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "store": {"type": ["string", "null"]},
        "date": {"type": ["string", "null"], "pattern": r"^\d{4}-\d{2}-\d{2}$"},
        "items": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "kind": {"enum": ["product", "discount", "deposit"]},
                    "quantity": {"type": "number"},
                    "unit_price_cents": {"type": ["integer", "null"]},
                    "amount_cents": {"type": "integer"},
                    "category": {"enum": CATEGORIES + [None]},
                },
                "required": ["name", "kind", "quantity", "unit_price_cents", "amount_cents", "category"],
            },
        },
        "total_cents": {"type": ["integer", "null"]},
    },
    "required": ["store", "date", "items", "total_cents"],
}

PROMPT = """You extract data from the OCR text of a German supermarket receipt.
Rules:
- Money is in integer cents: "2,76" -> 276, "-0,25" -> -25.
- One item per purchased line, in receipt order. Merge quantity lines ("4 Stk x 0,69",
  "1,146 kg x 1,15 EUR/kg") into the item they belong to (quantity, unit_price_cents).
- kind: "product"; "discount" for Rabatt/Preisvorteil/Coupon (negative);
  "deposit" for Pfand (positive) or Leergut/Pfandrückgabe (negative).
- Not items: SUMME, Zwischensumme, payment, change, tax table, PAYBACK, cancelled lines (Storno).
- name: as printed, without article numbers and the tax letter at the end.
- category only for products, one of: {cats}. Otherwise null.
- store: brand only (REWE, Aldi, Lidl, Penny, Netto, Edeka, Kaufland, HIT, dm, Rossmann).
- date: purchase date as YYYY-MM-DD. total_cents: the SUMME / zu zahlen amount.

OCR text:
\"\"\"
{text}
\"\"\"
"""


def is_ready() -> bool:
    try:
        tags = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=2).json()
    except Exception:
        return False
    names = {m.get("name", "") for m in tags.get("models", [])}
    return MODEL in names or f"{MODEL}:latest" in names


def call_ollama(text: str) -> dict:
    payload = {
        "model": MODEL,
        "prompt": PROMPT.format(text=text, cats=", ".join(CATEGORIES)),
        "format": EXTRACTION_SCHEMA,          # <- the constraint
        "stream": False,
        "options": {"temperature": 0},
    }
    r = httpx.post(f"{OLLAMA_URL}/api/generate", json=payload, timeout=TIMEOUT)
    r.raise_for_status()
    return json.loads(r.json()["response"])


def add_confidence(raw: dict, reference: dict) -> dict:
    """Agreement with the rule baseline as a cheap confidence signal."""
    raw["confidence"] = {
        k: (0.9 if raw.get(k) == reference.get(k) else 0.5) for k in ("store", "date", "total_cents")
    }
    ref_amounts = [i["amount_cents"] for i in reference.get("items", [])]
    for item in raw.get("items", []):
        found = item.get("amount_cents") in ref_amounts
        if found:
            ref_amounts.remove(item["amount_cents"])
        item["confidence"] = {"amount_cents": 0.9 if found else 0.5, "name": 0.8, "category": 0.7}
        if item.get("kind") != "product":
            item["category"] = None
        elif item.get("category") is None:
            item["category"] = "Sonstiges"
    return raw


def extract(text: str, today: date | None = None) -> dict:
    raw = call_ollama(text)
    return add_confidence(raw, rules.extract(text, today))
