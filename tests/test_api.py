"""API end to end with a temporary database (text input, so no Tesseract needed)."""
import pytest
from fastapi.testclient import TestClient

from tests.test_extractors import PENNY


@pytest.fixture()
def client(tmp_path, monkeypatch):
    from receipt_parser.api import db
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "t.db"))
    from receipt_parser.api.main import app
    with TestClient(app) as c:
        yield c


def test_extract_save_correct_and_monthly(client):
    r = client.post("/extract?extractor=rules", data={"text": PENNY})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["id"] == 1
    assert len(client.get("/receipts").json()) == 1

    months = client.get("/spending/monthly").json()
    assert months[0]["month"] == "2020-06" and months[0]["total_cents"] == 602
    assert months[0]["by_category"]["Pfand"] == 25

    data = body["data"]
    data["items"][0]["amount_cents"] = 299          # user "fixes" a price -> sum no longer matches
    r = client.put("/receipts/1", json=data)
    assert r.json()["status"] == "flagged"
    assert r.json()["extractor"] == "rules+user"


def test_bad_requests(client):
    assert client.post("/extract").status_code == 400
    assert client.post("/extract?extractor=nope", data={"text": "x"}).status_code == 422
    assert client.get("/receipts/99").status_code == 404


def test_docs_and_health(client):
    assert "swagger-ui" in client.get("/docs").text
    assert client.get("/", follow_redirects=False).headers["location"] == "/docs"
    assert client.get("/swagger/swagger-ui-bundle.js").status_code == 200
    assert client.get("/health").json()["status"] == "ok"
    ex = client.get("/extractors").json()
    assert ex["rules"]["ready"] is True
