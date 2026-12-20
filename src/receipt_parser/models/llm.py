"""Extractor 3: LLM with constrained decoding (OCR text -> JSON that must fit the schema).

"Constrained decoding" means the model is not *asked* to produce valid JSON,
it is *forced* to: at every generation step, tokens that would break the JSON
schema are masked out (a grammar built from the schema).

We use Ollama (runs locally, e.g. `ollama pull qwen2.5:3b`, Ollama >= 0.12.11
for log-probs). Its `format` parameter turns a JSON schema into such a grammar.

    OLLAMA_URL=http://localhost:11434  OLLAMA_MODEL=qwen2.5:3b

Generation schema
    As strict as the Pydantic `Receipt` model, so that grammar-valid output is
    also Pydantic-valid (checked in tests/test_llm.py). Two Pydantic rules have
    no direct JSON-schema form in the llama.cpp grammar converter, which only
    supports minimum/maximum for integers:
    - quantity > 0  -> generated as a string with a positive-decimal pattern,
                       converted to float afterwards
    - valid date    -> pattern with month 01-12 and day 01-31; an impossible
                       day (e.g. 2021-02-30) is set to null instead of failing
                       the whole receipt

Per-field confidence
    From the model's own token log-probabilities: for every field we take the
    tokens that produced its value and use exp(mean log-prob), i.e. the
    geometric mean of the token probabilities. If the server returns no
    log-probs, no confidence is reported (rather than made-up numbers).
"""
from __future__ import annotations

import json
import math
import os
import re
from datetime import date

import httpx

from receipt_parser.core.schemas import Category, ItemKind

NAME = "llm"
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:3b")
NOTE = f"Ollama {MODEL}, JSON-schema constrained decoding, log-prob confidence"
# one LLM call per receipt: use only the first OCR variant
MAX_OCR_VARIANTS = 1
TIMEOUT = float(os.environ.get("OLLAMA_TIMEOUT", "120"))

CATEGORIES = list(Category.__args__)
KINDS = list(ItemKind.__args__)

# Pydantic: name is stripped and must not be empty -> must contain a non-space.
NAME_PATTERN = r"^\s*\S.*$"
# Pydantic: quantity > 0. Positive decimal without exponent: 1, 2.5, 0.512
QUANTITY_PATTERN = r"^([1-9][0-9]{0,5}(\.[0-9]{1,3})?|0\.[0-9]{0,2}[1-9])$"
# Pydantic: a real date. Month and day ranges are enforced here; day-in-month
# (e.g. 02-30) is checked after generation.
DATE_PATTERN = r"^(19|20)[0-9]{2}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])$"


def _nullable(schema: dict) -> dict:
    return {"anyOf": [schema, {"type": "null"}]}


ITEM_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "minLength": 1, "pattern": NAME_PATTERN},
        "kind": {"type": "string", "enum": KINDS},
        "quantity": {"type": "string", "pattern": QUANTITY_PATTERN},
        "unit_price_cents": _nullable({"type": "integer"}),
        "amount_cents": {"type": "integer"},
        "category": _nullable({"type": "string", "enum": CATEGORIES}),
    },
    "required": ["name", "kind", "quantity", "unit_price_cents", "amount_cents", "category"],
    "additionalProperties": False,
}

EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "store": _nullable({"type": "string"}),
        "date": _nullable({"type": "string", "pattern": DATE_PATTERN}),
        "items": {"type": "array", "minItems": 1, "items": ITEM_SCHEMA},
        "total_cents": _nullable({"type": "integer"}),
    },
    "required": ["store", "date", "items", "total_cents"],
    "additionalProperties": False,
}

PROMPT = """You extract data from the OCR text of a German supermarket receipt.
Rules:
- Money is in integer cents: "2,76" -> 276, "-0,25" -> -25.
- One item per purchased line, in receipt order. Merge quantity lines ("4 Stk x 0,69",
  "1,146 kg x 1,15 EUR/kg") into the item they belong to (quantity, unit_price_cents).
- quantity is a decimal number as a string: "1", "4", "1.146".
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


def call_ollama(text: str) -> tuple[str, list[dict]]:
    """Return the generated JSON text and the per-token log-probs ([] if not supported)."""
    payload = {
        "model": MODEL,
        "prompt": PROMPT.format(text=text, cats=", ".join(CATEGORIES)),
        "format": EXTRACTION_SCHEMA,          # <- the constraint
        "stream": False,
        "logprobs": True,
        # prompt + long OCR text + ~40 items of JSON exceed Ollama's default context
        "options": {"temperature": 0, "num_ctx": 8192},
    }
    r = httpx.post(f"{OLLAMA_URL}/api/generate", json=payload, timeout=TIMEOUT)
    r.raise_for_status()
    body = r.json()
    return body["response"], body.get("logprobs") or []


# --- log-probs -> per-field confidence -------------------------------------------
def value_spans(text: str) -> dict[tuple, tuple[int, int]]:
    """Character span of every leaf value in a JSON text, keyed by its path,
    e.g. ("items", 0, "name") -> (start, end). String spans exclude the quotes."""
    spans: dict[tuple, tuple[int, int]] = {}
    i = 0

    def ws():
        nonlocal i
        while i < len(text) and text[i] in " \t\r\n":
            i += 1

    def string() -> tuple[int, int]:
        nonlocal i
        i += 1                      # opening quote
        start = i
        while text[i] != '"':
            i += 2 if text[i] == "\\" else 1
        end = i
        i += 1
        return start, end

    def value(path: tuple):
        nonlocal i
        ws()
        ch = text[i]
        if ch == "{":
            i += 1
            ws()
            if text[i] == "}":
                i += 1
                return
            while True:
                ws()
                ks, ke = string()
                key = json.loads(f'"{text[ks:ke]}"')
                ws()
                i += 1              # colon
                value(path + (key,))
                ws()
                if text[i] == ",":
                    i += 1
                    continue
                i += 1              # closing brace
                return
        if ch == "[":
            i += 1
            ws()
            if text[i] == "]":
                i += 1
                return
            k = 0
            while True:
                value(path + (k,))
                k += 1
                ws()
                if text[i] == ",":
                    i += 1
                    continue
                i += 1              # closing bracket
                return
        if ch == '"':
            spans[path] = string()
            return
        m = re.compile(r"-?\d+(\.\d+)?([eE][-+]?\d+)?|true|false|null").match(text, i)
        spans[path] = (m.start(), m.end())
        i = m.end()

    value(())
    return spans


def token_offsets(logprobs: list[dict]) -> list[tuple[int, int, float]]:
    out, pos = [], 0
    for t in logprobs:
        tok = t.get("token", "")
        out.append((pos, pos + len(tok), float(t.get("logprob", 0.0))))
        pos += len(tok)
    return out


def span_confidence(span: tuple[int, int], tokens: list[tuple[int, int, float]]) -> float | None:
    """exp(mean log-prob) of the tokens overlapping the span (geometric mean probability)."""
    start, end = span
    if end == start:                # empty string: use the token holding the quotes
        start, end = start - 1, end + 1
    lps = [lp for s, e, lp in tokens if s < end and e > start]
    if not lps:
        return None
    return round(math.exp(sum(lps) / len(lps)), 3)


def field_confidences(text: str, logprobs: list[dict]) -> dict[tuple, float]:
    tokens = token_offsets(logprobs)
    if not tokens or "".join(t.get("token", "") for t in logprobs) != text:
        return {}                   # tokens do not line up with the text: no confidence
    out = {}
    for path, span in value_spans(text).items():
        conf = span_confidence(span, tokens)
        if conf is not None:
            out[path] = conf
    return out


# --- generated JSON -> raw receipt dict ----------------------------------------------
def to_raw(text: str, logprobs: list[dict]) -> dict:
    data = json.loads(text)
    conf = field_confidences(text, logprobs)
    raw = {k: data.get(k) for k in ("store", "date", "total_cents")}
    raw["confidence"] = {k: conf[(k,)] for k in ("store", "date", "total_cents") if (k,) in conf}
    if raw["date"]:
        try:
            date.fromisoformat(raw["date"])
        except ValueError:           # e.g. 2021-02-30: lose the date, keep the receipt
            raw["date"] = None
            raw["confidence"].pop("date", None)
    raw["items"] = []
    for n, item in enumerate(data.get("items", [])):
        item = dict(item)
        item["quantity"] = float(item["quantity"])
        item["confidence"] = {
            f: conf[("items", n, f)] for f in ITEM_SCHEMA["properties"] if ("items", n, f) in conf
        }
        raw["items"].append(item)
    return raw


def extract(text: str, today: date | None = None) -> dict:
    return to_raw(*call_ollama(text))
