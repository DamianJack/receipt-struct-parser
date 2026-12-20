"""Score an extractor against the hand-labeled gold receipts.

    python -m receipt_parser.evaluation.run --split dev  --extractor rules   # while developing
    python -m receipt_parser.evaluation.run --split test --extractor rules   # final numbers only

Extractors: naive (floor baseline), rules (baseline), bilstm_crf, llm.
Metric definitions: receipt_parser/evaluation/metrics.py.

OCR output is cached in results/ocr_cache/<split>/, so comparing extractors
does not re-run Tesseract. Results go to results/<split>_<extractor>.json
and a Markdown table to stdout.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

from receipt_parser import ocr
from receipt_parser.baselines.rules import ANY_PRICE, to_cents
from receipt_parser.evaluation.metrics import HEADER_FIELDS, ITEM_FIELDS, match_items, summarise
from receipt_parser.paths import DATA, RESULTS, ROOT
from receipt_parser.pipeline import extract_from_texts


def cached_ocr(case: Path, split: str) -> tuple[dict, float]:
    cache = RESULTS / "ocr_cache" / split / f"{case.name}.json"
    if cache.exists():
        c = json.loads(cache.read_text())
        return c["texts"], c["seconds"]
    t0 = time.perf_counter()
    texts = ocr.ocr_image((case / "input.jpg").read_bytes())
    seconds = time.perf_counter() - t0
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"texts": texts, "seconds": seconds}, ensure_ascii=False))
    return texts, seconds


def score_case(case_dir: str, extractor: str, split: str) -> dict:
    case = Path(case_dir)
    gold = json.loads((case / "gold.json").read_text())
    today = date(2026, 12, 31)
    texts, ocr_seconds = cached_ocr(case, split)
    t0 = time.perf_counter()
    resp = extract_from_texts(texts, extractor, today=today)
    extract_ms = (time.perf_counter() - t0) * 1000
    data = resp.data.model_dump(mode="json") if resp.data else {"items": []}
    pred_items = data.get("items") or []
    matches = match_items(pred_items, gold["items"])
    n_m = len(matches)
    all_found = n_m == len(gold["items"]) == len(pred_items)
    exact = (
        resp.data is not None
        and data.get("store") == gold["store"]
        and data.get("date") == gold["date"]
        and data.get("total_cents") == gold["total_cents"]
        and all_found
        and all(p["name"] == g["name"] and p["quantity"] == g["quantity"] for p, g, _ in matches)
    )
    products = [(p, g) for p, g, _ in matches if g["kind"] == "product"]

    # key-value field F1
    header = HEADER_FIELDS
    kv_pred = sum(data.get(k) is not None for k in header) + len(ITEM_FIELDS) * len(pred_items)
    kv_gold = sum(gold.get(k) is not None for k in header) + len(ITEM_FIELDS) * len(gold["items"])
    kv_tp = sum(data.get(k) is not None and data.get(k) == gold.get(k) for k in header)
    for p, g, _ in matches:
        kv_tp += sum(p.get(f) == g.get(f) for f in ITEM_FIELDS)

    # OCR ceiling: gold amounts visible in any OCR variant
    seen = {abs(to_cents(m)) for t in texts.values() for m in ANY_PRICE.finditer(t)}
    gold_amounts = [abs(i["amount_cents"]) for i in gold["items"]] + [gold["total_cents"] or 0]
    in_ocr = sum(a in seen for a in gold_amounts)

    # calibration pairs: (confidence, item was correct)
    matched_ids = {id(p) for p, _, _ in matches}
    conf_pairs = [
        (p["confidence"].get("amount_cents"), id(p) in matched_ids)
        for p in pred_items if p.get("confidence", {}).get("amount_cents") is not None
    ]
    return {
        "id": case.name,
        "status": resp.status,
        "store": data.get("store") == gold["store"],
        "date": data.get("date") == gold["date"],
        "total": data.get("total_cents") == gold["total_cents"],
        "n_pred": len(pred_items),
        "n_gold": len(gold["items"]),
        "n_match": n_m,
        "name_sim": [s for _, _, s in matches],
        "qty_ok": sum(p["quantity"] == g["quantity"] for p, g, _ in matches),
        "cat_ok": sum(p.get("category") == g["category"] for p, g in products),
        "n_products": len(products),
        "kv_tp": kv_tp, "kv_pred": kv_pred, "kv_gold": kv_gold,
        "in_ocr": in_ocr, "n_amounts": len(gold_amounts),
        "really_right": data.get("total_cents") == gold["total_cents"] and all_found,
        "conf_pairs": conf_pairs,
        "exact": exact,
        "ocr_seconds": ocr_seconds,
        "extract_ms": extract_ms,
        "errors": resp.errors,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--extractor", default="rules")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    folder = DATA / ("tests" if args.split == "test" else "dev")
    cases = sorted(str(d) for d in folder.iterdir() if (d / "gold.json").exists())
    if args.limit:
        cases = cases[: args.limit]
    with ProcessPoolExecutor(args.workers) as ex:
        rows = list(ex.map(score_case, cases, [args.extractor] * len(cases), [args.split] * len(cases)))

    summary = summarise(rows)
    out = RESULTS / f"{args.split}_{args.extractor}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "cases": rows}, indent=2, ensure_ascii=False))

    print(f"\n### {args.extractor} on {args.split} ({summary['receipts']} receipts)\n")
    print("| metric | value |\n|---|---|")
    for k, v in summary.items():
        print(f"| {k} | {v:.3f} |" if isinstance(v, float) else f"| {k} | {v} |")
    print(f"\nper-case details: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
