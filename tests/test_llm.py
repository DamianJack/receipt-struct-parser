"""LLM extractor: generation schema vs. Pydantic, log-prob confidence, mocked Ollama."""
import json
import math
from datetime import date

import pytest
from jsonschema import Draft202012Validator

from receipt_parser.core.schemas import Category, Item, ItemKind, Receipt
from receipt_parser.models import llm
from receipt_parser.pipeline import extract_text

VALIDATOR = Draft202012Validator(llm.EXTRACTION_SCHEMA)
TODAY = date(2026, 12, 19)


def item(**kw):
    base = {"name": "Milch", "kind": "product", "quantity": "1", "unit_price_cents": None,
            "amount_cents": 119, "category": "Milchprodukte"}
    base.update(kw)
    return base


def receipt(**kw):
    base = {"store": "REWE", "date": "2021-03-12", "items": [item()], "total_cents": 119}
    base.update(kw)
    return base


# --- the generation schema matches Pydantic ------------------------------------------
def test_schema_has_exactly_the_pydantic_fields():
    gen_item = set(llm.ITEM_SCHEMA["properties"])
    gen_receipt = set(llm.EXTRACTION_SCHEMA["properties"])
    assert gen_item == set(Item.model_fields) - {"confidence"}
    assert gen_receipt == set(Receipt.model_fields) - {"confidence"}
    assert llm.CATEGORIES == list(Category.__args__)
    assert llm.KINDS == list(ItemKind.__args__)


@pytest.mark.parametrize("bad", [
    receipt(items=[]),                                   # Pydantic: min 1 item
    receipt(items=[item(name="")]),                      # Pydantic: name not empty
    receipt(items=[item(name="   ")]),                   # ... also after strip
    receipt(items=[item(quantity="0")]),                 # Pydantic: quantity > 0
    receipt(items=[item(quantity="-1")]),
    receipt(items=[item(quantity="0.000")]),
    receipt(items=[item(kind="coupon")]),
    receipt(items=[item(category="Food")]),
    receipt(items=[item(amount_cents=1.5)]),
    receipt(date="2021-13-01"),
    receipt(date="12.03.2021"),
    receipt(extra="x"),                                  # no extra keys
    receipt(items=[{**item(), "note": "x"}]),
])
def test_schema_rejects_what_pydantic_rejects(bad):
    assert not VALIDATOR.is_valid(bad)


@pytest.mark.parametrize("good", [
    receipt(),
    receipt(store=None, date=None, total_cents=None),
    receipt(items=[item(quantity="1.146", unit_price_cents=115, amount_cents=132)]),
    receipt(items=[item(quantity="0.5")]),
    receipt(items=[item(kind="discount", category=None, amount_cents=-30)]),
    receipt(items=[item(kind="deposit", category=None, amount_cents=25)]),
    receipt(items=[item(name=" Milch ")]),
    receipt(date="2021-02-30"),                          # pattern-valid, impossible day
])
def test_everything_the_schema_allows_passes_pydantic(good):
    assert VALIDATOR.is_valid(good)
    raw = llm.to_raw(json.dumps(good), [])
    Receipt.model_validate(raw)                          # must not raise


def test_impossible_day_loses_only_the_date():
    raw = llm.to_raw(json.dumps(receipt(date="2021-02-30")), [])
    assert raw["date"] is None and len(raw["items"]) == 1


# --- log-probs -> confidence -------------------------------------------------------------
def tokens_for(text, chunks_with_lp):
    """Build an Ollama-style logprobs list; chunks must concatenate to text."""
    assert "".join(c for c, _ in chunks_with_lp) == text
    return [{"token": c, "logprob": lp} for c, lp in chunks_with_lp]


def test_value_spans_point_at_the_values():
    text = json.dumps(receipt(items=[item(), item(name="Brot", amount_cents=-5)]))
    spans = llm.value_spans(text)
    data = json.loads(text)
    assert text[slice(*spans[("store",)])] == data["store"]
    assert text[slice(*spans[("items", 1, "name")])] == "Brot"
    assert text[slice(*spans[("items", 1, "amount_cents")])] == "-5"
    assert text[slice(*spans[("items", 0, "category")])] == "Milchprodukte"


def test_confidence_is_geometric_mean_of_the_field_tokens():
    text = '{"store": "REWE", "date": null, "items": [{"name": "Mi lch", "kind": "product", ' \
           '"quantity": "1", "unit_price_cents": null, "amount_cents": 119, ' \
           '"category": "Milchprodukte"}], "total_cents": 119}'
    sure, unsure = -0.01, math.log(0.4)
    chunks = [('{"store": "', 0.0), ("REWE", sure), ('", "date": ', 0.0), ("null", sure),
              (', "items": [{"name": "', 0.0), ("Mi", unsure), (" lch", sure),
              ('", "kind": "', 0.0), ("product", sure), ('", "quantity": "', 0.0), ("1", sure),
              ('", "unit_price_cents": ', 0.0), ("null", sure), (', "amount_cents": ', 0.0),
              ("1", sure), ("19", unsure), (', "category": "', 0.0), ("Milchprodukte", sure),
              ('"}], "total_cents": ', 0.0), ("119", sure), ("}", 0.0)]
    raw = llm.to_raw(text, tokens_for(text, chunks))
    assert raw["confidence"]["store"] == pytest.approx(math.exp(sure), abs=1e-3)
    it = raw["items"][0]["confidence"]
    assert it["name"] == pytest.approx(math.exp((unsure + sure) / 2), abs=1e-3)
    assert it["amount_cents"] < it["category"]           # the unsure digit lowers it
    assert set(it) == set(llm.ITEM_SCHEMA["properties"])


def test_no_logprobs_means_no_confidence():
    raw = llm.to_raw(json.dumps(receipt()), [])
    assert raw["confidence"] == {} and raw["items"][0]["confidence"] == {}


# --- end to end with a mocked Ollama ----------------------------------------------------------
def test_extract_with_mocked_ollama(monkeypatch):
    answer = json.dumps(receipt(date="2020-06-25", store="Penny",
                                items=[item(name="Zitrone", quantity="4", unit_price_cents=69,
                                            amount_cents=276, category="Obst & Gemüse")],
                                total_cents=276))
    logprobs = [{"token": ch, "logprob": -0.05} for ch in answer]
    sent = {}

    class Resp:
        def raise_for_status(self): pass
        def json(self): return {"response": answer, "logprobs": logprobs}

    def fake_post(url, json, timeout):
        sent.update(json)
        return Resp()

    monkeypatch.setattr(llm.httpx, "post", fake_post)
    resp = extract_text("PENNY\nZitrone 2,76 A\n4 Stk x 0,69\nSUMME 2,76\n25.06.2020", "llm", today=TODAY)
    assert sent["logprobs"] is True and sent["format"] is llm.EXTRACTION_SCHEMA
    assert resp.status == "ok", resp.errors
    assert resp.data.items[0].quantity == 4.0
    assert resp.data.items[0].confidence["amount_cents"] == pytest.approx(math.exp(-0.05), abs=1e-3)
