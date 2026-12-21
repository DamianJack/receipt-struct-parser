# receipt-struct-parser
Schema-constrained extraction of German supermarket receipts.

Photo of a receipt → OCR → extractor → schema validation → categories → monthly spending.

```
image ──► OCR (Tesseract deu+eng, 2 preprocessing variants)
            │
            ▼
        extractor  ── naive       (floor baseline)
            │      ── rules       (regex baseline)
            │      ── bilstm_crf  (token tagger trained on synthetic receipts)
            │      ── llm         (Ollama, JSON-schema constrained decoding)
            ▼
     build_response()  ── Pydantic schema (layer 1) + business rules (layer 2)
            │              → status ok / flagged / failed, never invalid JSON
            ▼
   FastAPI  /extract  ──► SQLite ──► /spending/monthly      (Swagger UI at /docs)
```

## Project structure

```
src/receipt_parser/
├── core/             schemas.py (Pydantic), validation.py (business rules), redact.py
├── ocr/              tesseract.py: image preprocessing + Tesseract
├── categorization/   keywords.py: product name → one of 9 categories
├── baselines/        naive.py (floor), rules.py (regex baseline)
├── models/           bilstm_crf.py, llm.py (constrained decoding)
├── pipeline/         pipeline.py (OCR → extractor → validation), registry.py
├── training/         make_synthetic.py, train_bilstm_crf.py
├── evaluation/       metrics.py (metric definitions), run.py (evaluation runner)
├── api/              main.py (FastAPI), db.py (SQLite), swagger_ui/ (offline Swagger files)
└── paths.py          project folders in one place
models/               trained weights (bilstm_crf.pt)
results/              evaluation results (JSON per split/extractor), RESULTS.md, Word summary
data/                 dev (20) and test (97) receipts, inputs_200/ (validity check), schema.json, data README
scripts/              dataset tools: import, split, labeling tool, check_gold, schema export
tests/                unit and API tests
docs/                 ANNOTATION.md (labeling rules)
```

## Run it

```bash
pip install -e ".[dev]"                  # package + test tools (one dependency list: pyproject.toml)
                                         # + Tesseract: brew install tesseract tesseract-lang
                                         # dataset tools in scripts/: pip install -e ".[data]"
uvicorn receipt_parser.api.main:app --reload    # open http://localhost:8000/docs (Swagger)
pytest
```

Docker (Tesseract included):

```bash
docker build -t receipt-parser .
docker run -p 8000:8000 -v "$(pwd)/storage:/data" receipt-parser
```

The image runs on any container host that sets `$PORT` (Render, Railway, Fly.io,
Hugging Face Spaces with Docker). The SQLite file lives in `/data`; mount a volume
there so receipts survive restarts.

## API

| Method | Path | What it does |
|---|---|---|
| POST | `/extract?extractor=rules` | form field `file` (image) or `text` → `ExtractResponse` (+ `id` of the saved row) |
| GET | `/receipts`, `/receipts/{id}` | saved receipts |
| PUT | `/receipts/{id}` | user corrections, validated again (`extractor` becomes e.g. `rules+user`) |
| DELETE | `/receipts/{id}` | delete |
| GET | `/spending/monthly` | per month: total and sum per category (plus `Pfand`, `Rabatte`) |
| GET | `/extractors` | which extractors are ready on this machine |
| GET | `/health` | service and Tesseract status |
| GET | `/docs` | Swagger UI: try every endpoint in the browser (`/` redirects here) |

## Extractors

| Name | File | Idea |
|---|---|---|
| `naive` | `baselines/naive.py` | floor baseline: every price line is an item, largest number is the total, majority category |
| `rules` | `baselines/rules.py` | line ends in a price → item; quantity lines merged; keywords for total, store, date |
| `bilstm_crf` | `models/bilstm_crf.py` | word + char-CNN + shape features → BiLSTM → CRF; BIO tags → items |
| `llm` | `models/llm.py` | local LLM via Ollama, output forced to the JSON schema (`format=`) |

Categories come from `categorization/keywords.py` (keyword stems, German compound head wins:
"Zwiebel**brot**" → Brot & Backwaren). The LLM picks the category itself, constrained to the 9 values.

**BiLSTM-CRF training** (only synthetic data, never the test set):

```bash
python -m receipt_parser.training.make_synthetic --n 5000      # data/synthetic/train.jsonl (gitignored)
python -m receipt_parser.training.train_bilstm_crf --epochs 6  # models/bilstm_crf.pt, ~5 min on CPU
```

**LLM**: Ollama ≥ 0.12.11, `ollama pull qwen2.5:3b`, then `OLLAMA_MODEL=qwen2.5:3b uvicorn receipt_parser.api.main:app`.
The generation schema is as strict as the Pydantic model (tested in `tests/test_llm.py`), and per-field
confidence comes from the model's token log-probs (geometric mean over each field's tokens).

## Evaluation

```bash
python -m receipt_parser.evaluation.run --split dev  --extractor rules   # while developing
python -m receipt_parser.evaluation.run --split test --extractor rules   # final numbers only
```

Metrics: item P/R/F1, field F1 (CORD/SROIE-style key-value), store/date/total accuracy,
category accuracy, exact receipts, ok precision, OCR ceiling, calibration (ECE), latency.
Definitions in `src/receipt_parser/evaluation/metrics.py`.

**Zero invalid outputs on 200 inputs** (the brief's must-show): `data/inputs_200/` holds 200 inputs
(117 real photos, 60 augmented photos, 15 typed receipt texts, 8 edge cases such as a corrupted file
or a non-receipt text). Each one goes through `POST /extract` and is checked against the response schema:

```bash
python scripts/build_inputs_200.py                                  # rebuild the set (fixed seed)
python -m receipt_parser.evaluation.validity --extractor rules      # -> results/validity_200_rules.json
python -m receipt_parser.evaluation.validity --extractor bilstm_crf
```

Results: [results/RESULTS.md](results/RESULTS.md) (also as a Word file for the presentation in `results/`).
