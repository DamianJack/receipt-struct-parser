"""Baseline 0 ("floor"): what you get with no knowledge about receipts.

- every line that ends in a price is an item (also SUMME, payment and tax lines)
- the total is the largest amount anywhere in the text
- the date is the first date-like string, the store is the first text line
- every product gets the most frequent category of the dev set ("Getränke")

Any real extractor has to beat this clearly; otherwise it adds nothing.
"""
from __future__ import annotations

import re
from datetime import date

from receipt_parser.baselines import rules

NAME = "naive"
NOTE = "floor baseline: every price line is an item, majority category"
MAJORITY_CATEGORY = "Getränke"   # most frequent product category in data/dev


def extract(text: str, today: date | None = None) -> dict:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    items, amounts = [], []
    for ln in lines:
        amounts += [rules.to_cents(m) for m in rules.ANY_PRICE.finditer(ln)]
        m = rules.PRICE_AT_END.search(ln)
        if not m:
            continue
        name = ln[: m.start()].strip() or "?"
        amount = rules.to_cents(m)
        items.append({"name": name, "kind": "product", "quantity": 1.0, "unit_price_cents": None,
                      "amount_cents": amount, "category": MAJORITY_CATEGORY})
    first_date = None
    for pattern in rules.DATE_PATTERNS:
        m = pattern.search(text)
        if m:
            first_date, _ = rules.find_date(m.group(0), today)
            break
    store = re.sub(r"[^\w &.-]", "", lines[0]).strip() if lines else None
    return {"store": store or None, "date": first_date, "items": items,
            "total_cents": max(amounts) if amounts else None}
