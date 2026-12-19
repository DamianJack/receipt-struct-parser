"""Rule extractor, categorizer, LLM extractor (Ollama mocked) and pipeline."""
import json
from datetime import date

import pytest

from receipt_parser.categorization import categorize
from receipt_parser.baselines import rules
from receipt_parser.models import llm
from receipt_parser.pipeline import extract_text

TODAY = date(2026, 12, 19)

PENNY = """PENNY
PENNY-MARKT GmbH
Hauptstraße 12
Lindenhof Käse 1,99 A
Zitrone 2,76 A
4 Stk x 0,69
Bananen
1,146 kg x 1,15 EUR/kg 1,32 A
Pfand 0,25 B
Rabatt -0,30 A
SUMME 6,02
Geg. BAR EUR 10,00
Rückgeld BAR EUR 3,98
25.06.2020 10:32
"""


def test_rules_penny_layout():
    r = rules.extract(PENNY, TODAY)
    assert r["store"] == "Penny"
    assert r["date"] == "2020-06-25"
    assert r["total_cents"] == 602
    got = [(i["name"], i["kind"], i["quantity"], i["unit_price_cents"], i["amount_cents"]) for i in r["items"]]
    assert got == [
        ("Lindenhof Käse", "product", 1.0, None, 199),
        ("Zitrone", "product", 4.0, 69, 276),
        ("Bananen", "product", 1.146, 115, 132),
        ("Pfand", "deposit", 1.0, None, 25),
        ("Rabatt", "discount", 1.0, None, -30),
    ]
    assert r["items"][0]["category"] == "Milchprodukte"
    assert r["items"][3]["category"] is None


def test_rules_output_validates_ok():
    resp = extract_text(PENNY, "rules", today=TODAY)
    assert resp.status == "ok", resp.errors


def test_aldi_count_line_before_item():
    text = "ALDI SÜD\n2 x 0,59\nMiwa nat. 6x1,5l 1,18 A\nSumme 1,18\n01.10.21"
    r = rules.extract(text, TODAY)
    assert r["items"][0]["quantity"] == 2 and r["items"][0]["unit_price_cents"] == 59


def test_storno_removes_pair():
    text = "REWE\nCOLA 1,29 B\nCHIPS 1,99 B\nZEILENSTORNO -1,99 B\nSUMME EUR 1,29\n12.03.2018"
    r = rules.extract(text, TODAY)
    assert [i["name"] for i in r["items"]] == ["COLA"]


def test_garbage_text_fails_cleanly():
    resp = extract_text("~~~ ### \n ...", "rules", today=TODAY)
    assert resp.status == "failed"


@pytest.mark.parametrize("name,cat", [
    ("BIO MILCH 1,5%", "Milchprodukte"),
    ("Zwiebelbrot", "Brot & Backwaren"),       # compound head decides
    ("Zitronentee", "Getränke"),
    ("Erdnusscreme", "Vorrat & Konserven"),
    ("Spülmittel", "Haushalt"),
])
def test_categorize(name, cat):
    assert categorize(name)[0] == cat


def test_llm_extractor_with_mocked_ollama(monkeypatch):
    answer = {"store": "Penny", "date": "2020-06-25", "total_cents": 475,
              "items": [{"name": "Lindenhof Käse", "kind": "product", "quantity": 1, "unit_price_cents": None,
                         "amount_cents": 199, "category": "Milchprodukte"},
                        {"name": "Zitrone", "kind": "product", "quantity": 4, "unit_price_cents": 69,
                         "amount_cents": 276, "category": "Obst & Gemüse"}]}
    sent = {}

    class Resp:
        def raise_for_status(self): pass
        def json(self): return {"response": json.dumps(answer)}

    def fake_post(url, json, timeout):
        sent.update(json)
        return Resp()

    monkeypatch.setattr(llm.httpx, "post", fake_post)
    resp = extract_text("PENNY\nLindenhof Käse 1,99 A\nZitrone 2,76 A\n4 Stk x 0,69\nSUMME 4,75\n25.06.2020", "llm", today=TODAY)
    assert sent["format"]["properties"]["items"]["items"]["properties"]["category"]["enum"][0] == "Obst & Gemüse"
    assert resp.status == "ok", resp.errors
    assert resp.data.confidence["total_cents"] == 0.9      # agrees with rules


def test_naive_floor_baseline_takes_every_price_line():
    from receipt_parser.baselines import naive
    r = naive.extract(PENNY, TODAY)
    assert r["total_cents"] == 1000            # largest number (paid amount), not the real total
    assert any("SUMME" in i["name"] for i in r["items"])
    assert {i["category"] for i in r["items"]} == {"Getränke"}


def test_ece():
    from receipt_parser.evaluation.metrics import ece
    assert ece([(0.9, True)] * 9 + [(0.9, False)]) < 1e-9
    assert abs(ece([(1.0, False)] * 4) - 1.0) < 1e-9
    assert ece([]) is None
