"""Evaluation metrics (shared by every extractor).

Metrics (all per receipt, then averaged):
- status:           how many responses are ok / flagged / failed
- store/date/total: exact-match accuracy of the receipt-level fields
- items P/R/F1:     an item counts as found if a predicted item has the same
                    amount_cents and a similar name (fuzzy ratio >= 60);
                    matching is one-to-one
- name similarity:  average fuzzy ratio of matched names (0-100)
- quantity / category accuracy: over matched items (category: products only)
- exact receipts:   every field and every item right
- field F1:         key-value F1 in the style of CORD/SROIE: every header field
                    (store, date, total) and every field of every item (name,
                    kind, quantity, amount, category) is one key-value pair
- ok precision:     of the receipts marked "ok", how many are really right
                    (total right and every item found) -> can we trust "ok"?
- OCR ceiling:      share of gold amounts that appear anywhere in the OCR text;
                    no text-based extractor can beat this (separates OCR errors
                    from extraction errors)
- calibration:      ECE of the per-item amount confidence (0 = confidence
                    matches the real hit rate) and how many wrong items the
                    "confidence < 0.6 -> user review" rule catches
- latency:          OCR seconds (once per receipt) and extractor milliseconds
"""
from __future__ import annotations

import statistics

from rapidfuzz import fuzz

FUZZY_NAME = 60          # minimum name similarity (0-100) for an item match
LOW_CONF = 0.6           # below this, a field goes to user review
ITEM_FIELDS = ("name", "kind", "quantity", "amount_cents", "category")
HEADER_FIELDS = ("store", "date", "total_cents")


def match_items(pred: list[dict], gold: list[dict]) -> list[tuple[dict, dict, float]]:
    """Greedy one-to-one matching on equal amount, best name similarity first."""
    pairs = []
    for i, p in enumerate(pred):
        for j, g in enumerate(gold):
            if p["amount_cents"] == g["amount_cents"]:
                sim = fuzz.ratio(p["name"].lower(), g["name"].lower())
                if sim >= FUZZY_NAME or len(gold) == 1:
                    pairs.append((sim, i, j))
    pairs.sort(reverse=True)
    used_p, used_g, out = set(), set(), []
    for sim, i, j in pairs:
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        out.append((pred[i], gold[j], sim))
    return out


def ece(pairs: list[tuple[float, bool]], bins: int = 5) -> float | None:
    if not pairs:
        return None
    total = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        sel = [(c, ok) for c, ok in pairs if lo <= c < hi or (b == bins - 1 and c == 1.0)]
        if sel:
            conf = sum(c for c, _ in sel) / len(sel)
            acc = sum(ok for _, ok in sel) / len(sel)
            total += len(sel) / len(pairs) * abs(conf - acc)
    return total


def summarise(rows: list[dict]) -> dict:
    n = len(rows)
    tp = sum(r["n_match"] for r in rows)
    pred = sum(r["n_pred"] for r in rows)
    gold = sum(r["n_gold"] for r in rows)
    p = tp / pred if pred else 0.0
    rec = tp / gold if gold else 0.0
    f1 = 2 * p * rec / (p + rec) if p + rec else 0.0
    sims = [s for r in rows for s in r["name_sim"]]
    secs = sorted(r["ocr_seconds"] for r in rows)
    kv_tp, kv_p, kv_g = (sum(r[k] for r in rows) for k in ("kv_tp", "kv_pred", "kv_gold"))
    fp_, fr_ = kv_tp / max(1, kv_p), kv_tp / max(1, kv_g)
    oks = [r for r in rows if r["status"] == "ok"]
    pairs = [tuple(p) for r in rows for p in r["conf_pairs"]]
    wrong = [c for c, ok in pairs if not ok]
    low = [ok for c, ok in pairs if c < LOW_CONF]
    return {
        "receipts": n,
        "status_ok": sum(r["status"] == "ok" for r in rows),
        "status_flagged": sum(r["status"] == "flagged" for r in rows),
        "status_failed": sum(r["status"] == "failed" for r in rows),
        "store_acc": sum(r["store"] for r in rows) / n,
        "date_acc": sum(r["date"] for r in rows) / n,
        "total_acc": sum(r["total"] for r in rows) / n,
        "item_precision": p,
        "item_recall": rec,
        "item_f1": f1,
        "name_similarity": statistics.mean(sims) if sims else 0.0,
        "quantity_acc": sum(r["qty_ok"] for r in rows) / tp if tp else 0.0,
        "category_acc": sum(r["cat_ok"] for r in rows) / max(1, sum(r["n_products"] for r in rows)),
        "field_precision": fp_,
        "field_recall": fr_,
        "field_f1": 2 * fp_ * fr_ / (fp_ + fr_) if fp_ + fr_ else 0.0,
        "exact_receipts": sum(r["exact"] for r in rows) / n,
        "ok_precision": sum(r["really_right"] for r in oks) / len(oks) if oks else 0.0,
        "ocr_ceiling": sum(r["in_ocr"] for r in rows) / sum(r["n_amounts"] for r in rows),
        "confidence_ece": ece(pairs),
        "review_share": len(low) / len(pairs) if pairs else 0.0,
        "wrong_items_caught_by_review": sum(c < LOW_CONF for c in wrong) / len(wrong) if wrong else 0.0,
        "ocr_p50_s": secs[n // 2],
        "ocr_p95_s": secs[min(n - 1, int(0.95 * n))],
        "extract_ms_mean": statistics.mean(r["extract_ms"] for r in rows),
    }
