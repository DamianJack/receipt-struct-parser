"""Must-show check of the brief: zero invalid outputs on 200 inputs.

Every input of data/inputs_200/manifest.jsonl goes through the real HTTP
endpoint POST /extract (FastAPI test client, temporary database). An output is
valid when
  1. the HTTP status is 200 and the body is JSON,
  2. the body passes the ExtractResponse schema (Pydantic, strict about the
     status rules: failed <=> no data, flagged/failed need a reason),
  3. the body also passes the JSON schema exported from that model.
Anything else counts as invalid. The status (ok / flagged / failed) is
reported too, but a "failed" answer with a reason is a *valid* output.

    python -m receipt_parser.evaluation.validity --extractor rules
    python -m receipt_parser.evaluation.validity --extractor bilstm_crf

Writes results/validity_200_<extractor>.json and prints a summary.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from jsonschema import Draft202012Validator
from pydantic import ValidationError

from receipt_parser.core.schemas import ExtractResponse
from receipt_parser.paths import DATA, RESULTS, ROOT

MANIFEST = DATA / "inputs_200" / "manifest.jsonl"


def check(client, row: dict, extractor: str, validator) -> dict:
    t0 = time.perf_counter()
    if row["type"] == "image":
        path = ROOT / row["path"]
        files = {"file": (path.name, path.read_bytes(), "application/octet-stream")}
        r = client.post(f"/extract?extractor={extractor}", files=files)
    else:
        r = client.post(f"/extract?extractor={extractor}", data={"text": row["text"]})
    seconds = time.perf_counter() - t0
    problems = []
    status = None
    if r.status_code != 200:
        problems.append(f"HTTP {r.status_code}")
    try:
        body = r.json()
    except ValueError:
        body = None
        problems.append("body is not JSON")
    if isinstance(body, dict):
        body.pop("id", None)                         # database row id, not part of the schema
        try:
            status = ExtractResponse.model_validate(body).status
        except ValidationError as e:
            problems.append(f"schema: {e.errors()[0]['msg']}")
        problems += [f"json-schema: {e.message}" for e in validator.iter_errors(body)][:3]
    return {"id": row["id"], "group": row["group"], "note": row["note"], "valid": not problems,
            "status": status, "problems": problems, "seconds": round(seconds, 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extractor", default="rules")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    os.environ["RECEIPTS_DB"] = os.path.join(tempfile.mkdtemp(), "validity.db")
    from fastapi.testclient import TestClient

    from receipt_parser.api import db
    from receipt_parser.api.main import app
    db.DB_PATH = os.environ["RECEIPTS_DB"]

    validator = Draft202012Validator(ExtractResponse.model_json_schema())
    rows = [json.loads(line) for line in MANIFEST.read_text().splitlines() if line.strip()]
    with TestClient(app) as client, ThreadPoolExecutor(args.workers) as ex:
        results = list(ex.map(lambda row: check(client, row, args.extractor, validator), rows))

    invalid = [r for r in results if not r["valid"]]
    by_group = Counter(r["group"] for r in results)
    status = Counter(r["status"] for r in results if r["valid"])
    summary = {
        "extractor": args.extractor,
        "inputs": len(results),
        "valid": len(results) - len(invalid),
        "invalid": len(invalid),
        "inputs_per_group": dict(by_group),
        "status": dict(status),
        "seconds_total": round(sum(r["seconds"] for r in results), 1),
    }
    out = RESULTS / f"validity_200_{args.extractor}.json"
    out.write_text(json.dumps({"summary": summary, "inputs": results}, indent=2, ensure_ascii=False))

    print(f"\n### Validity check: {args.extractor} on {len(results)} inputs\n")
    print(f"valid outputs:   {summary['valid']} / {summary['inputs']}")
    print(f"invalid outputs: {summary['invalid']}")
    print(f"inputs:          {dict(by_group)}")
    print(f"status:          {dict(status)}")
    for r in invalid:
        print(f"  INVALID {r['id']} ({r['note']}): {r['problems']}")
    print(f"\ndetails: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
