from datetime import date

import pytest

from receipt_parser.core.schemas import ExtractResponse
from receipt_parser.core.validation import build_response, line_amount

TODAY = date(2026, 12, 19)


def make_receipt(**overrides):
    receipt = {
        "store": "REWE",
        "date": "2026-12-18",
        "items": [
            {"name": "Bananen", "quantity": 0.512, "unit_price_cents": 199, "amount_cents": 102},
            {"name": "Vollmilch 3,5%", "quantity": 2, "unit_price_cents": 99, "amount_cents": 198},
            {"name": "Brot", "amount_cents": 249},
        ],
        "total_cents": 549,
    }
    receipt.update(overrides)
    return receipt


def run(raw, **kwargs):
    response = build_response(raw, today=TODAY, **kwargs)
    # Whatever happens, the response must survive a JSON round trip through the schema.
    ExtractResponse.model_validate_json(response.model_dump_json())
    return response


def test_valid_receipt_is_ok():
    response = run(make_receipt())
    assert response.status == "ok"
    assert response.errors == []
    assert response.data.total_cents == 549


def test_wrong_sum_is_flagged():
    response = run(make_receipt(total_cents=550))
    assert response.status == "flagged"
    assert response.data is not None
    assert any("sum of items" in e for e in response.errors)


def test_sum_tolerance():
    assert run(make_receipt(total_cents=550), tolerance_cents=1).status == "ok"


def test_future_date_is_flagged():
    response = run(make_receipt(date="2026-12-20"))
    assert response.status == "flagged"
    assert any("in the future" in e for e in response.errors)


def test_quantity_times_price_mismatch_is_flagged():
    raw = make_receipt()
    raw["items"][1]["amount_cents"] = 200  # 2 x 99 = 198
    raw["total_cents"] = 551
    response = run(raw)
    assert response.status == "flagged"
    assert any("Vollmilch" in e for e in response.errors)


def test_discount_and_deposit_are_ok():
    raw = make_receipt()
    raw["items"] += [
        {"name": "Rabatt", "kind": "discount", "amount_cents": -30},
        {"name": "Pfand", "kind": "deposit", "amount_cents": 25},
        {"name": "Leergut", "kind": "deposit", "amount_cents": -75},
    ]
    raw["total_cents"] = 549 - 30 + 25 - 75
    assert run(raw).status == "ok"


def test_missing_date_is_flagged():
    response = run(make_receipt(date=None))
    assert response.status == "flagged"
    assert "date missing" in response.errors


def test_missing_store_and_total_are_flagged():
    response = run(make_receipt(store=None, total_cents=None))
    assert response.status == "flagged"
    assert "store missing" in response.errors
    assert "total missing" in response.errors


def test_empty_item_name_fails():
    raw = make_receipt()
    raw["items"][0]["name"] = "   "
    response = run(raw)
    assert response.status == "failed"
    assert response.data is None
    assert any(e.startswith("items.0.name") for e in response.errors)


def test_euro_float_instead_of_cents_fails():
    raw = make_receipt()
    raw["items"][2]["amount_cents"] = 2.49
    assert run(raw).status == "failed"


def test_invalid_date_string_fails():
    assert run(make_receipt(date="2026-02-30")).status == "failed"


@pytest.mark.parametrize(
    "raw",
    [
        None,
        {},
        "not a dict",
        [],
        {"items": []},
        {"items": [{"name": "x"}]},
        {"items": "abc", "total_cents": "lots"},
        {"items": [{"name": "x", "amount_cents": 1, "confidence": {"name": 7}}]},
    ],
)
def test_garbage_never_gives_invalid_output(raw):
    response = run(raw)
    assert response.status == "failed"
    assert response.errors


def test_line_amount_rounds_half_up():
    assert line_amount(0.5, 1) == 1  # banker's rounding would give 0
    assert line_amount(0.512, 199) == 102
    assert line_amount(3, 99) == 297


def test_response_rejects_inconsistent_status():
    with pytest.raises(ValueError):
        ExtractResponse(status="ok")  # ok without data
    with pytest.raises(ValueError):
        ExtractResponse(status="failed")  # failed without errors
