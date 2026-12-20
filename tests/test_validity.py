"""The 200-input set and the validity check (fast parts only, no OCR)."""
import json

import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from receipt_parser.core.schemas import ExtractResponse
from receipt_parser.evaluation.validity import MANIFEST, check
from receipt_parser.paths import ROOT

ROWS = [json.loads(line) for line in MANIFEST.read_text().splitlines() if line.strip()]


def test_manifest_has_200_inputs_and_all_files_exist():
    assert len(ROWS) == 200
    assert len({r["id"] for r in ROWS}) == 200
    groups = {g: sum(r["group"] == g for r in ROWS) for g in ("real", "augmented", "text", "edge")}
    assert groups == {"real": 117, "augmented": 60, "text": 15, "edge": 8}
    for r in ROWS:
        if r["type"] == "image":
            assert (ROOT / r["path"]).exists(), r["path"]


@pytest.fixture()
def client(tmp_path, monkeypatch):
    from receipt_parser.api import db
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "t.db"))
    from receipt_parser.api.main import app
    with TestClient(app) as c:
        yield c


@pytest.mark.parametrize("note", ["whitespace only", "gibberish", "not a receipt (e-mail)",
                                  "corrupted file"])
def test_hard_inputs_still_give_valid_output(client, note):
    row = next(r for r in ROWS if r["note"] == note)
    result = check(client, row, "rules", Draft202012Validator(ExtractResponse.model_json_schema()))
    assert result["valid"], result["problems"]
    assert result["status"] == "failed"
