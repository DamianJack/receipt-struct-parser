# Results

Scored with `python -m receipt_parser.evaluation.run` (metric definitions in `src/receipt_parser/evaluation/metrics.py`). Test = 97 hand-labeled receipts, final numbers only. Dev = 20 receipts used while building. All extractors get the same cached OCR text, so only the extractor differs.

## Zero invalid outputs on 200 inputs (must-show)

`python -m receipt_parser.evaluation.validity`: every input in `data/inputs_200/` (117 real photos,
60 augmented photos, 15 typed receipt texts, 8 edge cases) goes through `POST /extract`; an output is
valid if it is HTTP 200 JSON that passes the `ExtractResponse` schema.

| Extractor | valid | invalid | ok / flagged / failed |
|---|---|---|---|
| rules | 200 / 200 | **0** | 96 / 95 / 9 |
| bilstm_crf | 200 / 200 | **0** | 103 / 87 / 10 |

"failed" is a valid output: it comes with a reason (e.g. the corrupted file, the blank image or the
non-receipt text), never with broken JSON.

## Test set (97 receipts)

| Metric | naive (floor) | rules | bilstm_crf |
|---|---|---|---|
| Item F1 | 0.510 | 0.790 | 0.850 |
| Item precision | 0.409 | 0.856 | 0.894 |
| Item recall | 0.675 | 0.734 | 0.809 |
| Field F1 (CORD/SROIE-style key-value) | 0.358 | 0.678 | 0.714 |
| Store accuracy | 0.021 | 0.928 | 0.876 |
| Date accuracy | 0.907 | 0.887 | 0.897 |
| Total accuracy | 0.557 | 0.866 | 0.845 |
| Category accuracy (matched products) | 0.116 | 0.616 | 0.603 |
| Exact receipts | 0.000 | 0.103 | 0.072 |
| ok precision | – | 0.889 | 0.900 |
| Confidence ECE (lower is better) | – | 0.132 | 0.096 |
| Status ok / flagged / failed | 0 / 97 / 0 | 45 / 51 / 1 | 50 / 46 / 1 |
| Extractor time per receipt (ms) | 1 | 21 | 116 |

OCR ceiling (gold amounts visible in OCR text): 0.919. OCR p50 / p95: 3.1 / 10.3 s per receipt.

## Dev set (20 receipts)

| Metric | naive | rules | bilstm_crf |
|---|---|---|---|
| Item F1 | 0.489 | 0.936 | 0.944 |
| Item precision | 0.354 | 0.971 | 0.958 |
| Item recall | 0.795 | 0.904 | 0.932 |
| Field F1 (CORD/SROIE-style key-value) | 0.363 | 0.845 | 0.832 |
| Store accuracy | 0.050 | 1.000 | 1.000 |
| Date accuracy | 0.900 | 0.950 | 0.900 |
| Total accuracy | 0.200 | 1.000 | 0.950 |
| Category accuracy (matched products) | 0.404 | 0.908 | 0.896 |

## Takeaways

- Both real extractors clearly beat the naive floor (item F1 0.51 → 0.79 → 0.85).
- The BiLSTM-CRF (synthetic training data only) wins on recall; store/date/total are similar because both share the same helpers there.
- "ok" is trustworthy (~90 % of ok receipts are really right): the sum check is a free quality signal.
- OCR is the bottleneck: best recall 0.81 vs OCR ceiling 0.92.
- Categories are the weakest part (~0.6 on test vs ~0.9 on dev) → hybrid-search categorizer is the next step.
- Confidence scores are rarely below 0.6, so the review rule catches almost no wrong items → calibration is the next step.
- The `llm` extractor is not scored yet (needs Ollama).
