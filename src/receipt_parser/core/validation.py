"""Two validation layers.

Layer 1 (structure): Pydantic. If the raw extractor output does not fit the
Receipt schema, the result is status "failed" with no data.

Layer 2 (business rules): plain checks that never raise. Problems are returned
as readable strings; the result is then status "flagged", data is kept.

build_response() never raises and always returns a valid ExtractResponse.
"""
from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import ValidationError

from receipt_parser.core.schemas import ExtractResponse, Receipt

TIMEZONE = ZoneInfo("Europe/Berlin")
DEFAULT_TOLERANCE_CENTS = 0


def today_berlin() -> date:
    return datetime.now(TIMEZONE).date()


def line_amount(quantity: float, unit_price_cents: int) -> int:
    """quantity * unit price, rounded half up to whole cents (not banker's rounding)."""
    value = Decimal(str(quantity)) * unit_price_cents
    return int(value.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def check_business_rules(
    receipt: Receipt,
    tolerance_cents: int = DEFAULT_TOLERANCE_CENTS,
    today: date | None = None,
) -> list[str]:
    """Return a list of problems; an empty list means the receipt is consistent."""
    today = today or today_berlin()
    problems: list[str] = []

    # Rule 4: required receipt-level fields.
    if not receipt.store:
        problems.append("store missing")
    if receipt.total_cents is None:
        problems.append("total missing")

    # Rule 1: items add up to the total (discounts and deposits included).
    if receipt.total_cents is not None:
        items_sum = sum(item.amount_cents for item in receipt.items)
        if abs(items_sum - receipt.total_cents) > tolerance_cents:
            problems.append(
                f"sum of items {items_sum} != total {receipt.total_cents} (cents)"
            )

    # Rule 2: quantity * unit price matches the line amount.
    for item in receipt.items:
        if item.unit_price_cents is None:
            continue
        expected = line_amount(item.quantity, item.unit_price_cents)
        if expected != item.amount_cents:
            problems.append(
                f"item '{item.name}': {item.quantity} x {item.unit_price_cents} "
                f"= {expected} != amount {item.amount_cents} (cents)"
            )

    # Rule 3: date present and not in the future.
    if receipt.date is None:
        problems.append("date missing")
    elif receipt.date > today:
        problems.append(f"date {receipt.date.isoformat()} is in the future")

    return problems


def format_validation_error(error: ValidationError) -> list[str]:
    """Turn a Pydantic error into short strings like 'items.0.name: ...'."""
    messages = []
    for e in error.errors():
        location = ".".join(str(part) for part in e["loc"]) or "receipt"
        messages.append(f"{location}: {e['msg']}")
    return messages


def build_response(
    raw: Any,
    *,
    extractor: str = "unknown",
    input_type: str = "image",
    source_text: str | None = None,
    timings_ms: dict[str, float] | None = None,
    tolerance_cents: int = DEFAULT_TOLERANCE_CENTS,
    today: date | None = None,
) -> ExtractResponse:
    """Validate raw extractor output and wrap it in an ExtractResponse."""
    meta = {
        "extractor": extractor,
        "input_type": input_type,
        "source_text": source_text,
        "timings_ms": timings_ms or {},
    }

    # Layer 1: structure.
    try:
        receipt = Receipt.model_validate(raw)
    except ValidationError as e:
        return ExtractResponse(status="failed", errors=format_validation_error(e), **meta)

    # Layer 2: business rules.
    problems = check_business_rules(receipt, tolerance_cents, today)
    status = "flagged" if problems else "ok"
    return ExtractResponse(status=status, data=receipt, errors=problems, **meta)
