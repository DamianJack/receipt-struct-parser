# Receipt dataset

Hand-labeled German supermarket receipts for evaluating `POST /extract`.
Each receipt is a photo or rendered scan plus a gold JSON that follows
[`schema.json`](schema.json).

| Split | Folder | Receipts | Item lines | Used for |
|---|---|---|---|---|
| test | [`tests/`](tests/) | 97 | 670 | final scores only; never used for tuning |
| dev | [`dev/`](dev/) | 20 | 73 | developing and debugging the extractor |
| train | – | – | – | planned: synthetic receipts (stage 5) |

**All gold labels were written by hand by a group member**, following
[`docs/ANNOTATION.md`](../docs/ANNOTATION.md). No model produced or
pre-filled any label. The labeling tool (`scripts/label_tool.py`) only
helps with typing: it parses inputs like `4x0,69`, sums the items and
runs the checks below.

## Layout

```
data/
  schema.json            JSON Schema of Receipt and ExtractResponse (generated)
  openpdf_selected.csv   receipts picked from Openpdf-MultiReceipt-1K (id, store)
  tests/r001/            one folder per receipt
    input.jpg            the image (EXIF and GPS removed)
    gold.json            hand-labeled answer
    meta.json            source, store, license, annotator
  dev/d001/ ...          same structure
```

Case ids have gaps (r048, r093, r094). Those receipts were removed
because they came from stores outside Germany. The ids were not
renumbered, so existing references stay valid.

## Gold format

`gold.json` is a `Receipt` from [`src/receipt_parser/core/schemas.py`](../src/receipt_parser/core/schemas.py):

```json
{
  "store": "dm",
  "date": "2021-10-01",
  "items": [
    {"name": "dmBio Grüner Tee Chun Mee", "kind": "product", "quantity": 1,
     "unit_price_cents": null, "amount_cents": 245, "category": "Getränke"}
  ],
  "total_cents": 540
}
```

- **Money is in integer cents** (`2,45 €` → `245`). There are no floats, so no rounding errors.
- **`kind`** is `product`, `discount` (negative amount) or `deposit` (Pfand/Leergut).
  Only products have a category.
- **`category`** is one of 9 values: Obst & Gemüse, Milchprodukte,
  Fleisch & Fisch, Brot & Backwaren, Getränke, Snacks & Süßes, Haushalt,
  Vorrat & Konserven, Sonstiges.
- **Names are copied as printed**, abbreviations included (`Walnußkerne extr`).
  Article numbers, tax letters and quantity lines are not part of the name.
- **Unreadable or missing values are `null`**. They are never guessed.
  Seven test receipts have no printed date.

Edge cases (cancelled lines, weighed goods, deposits, ready meals, ...) and
every decision taken while labeling are listed in
[`docs/ANNOTATION.md`](../docs/ANNOTATION.md), section 9.

## Statistics

Test set by store:

| REWE | HIT | dm | Aldi | Penny | Lidl | Kaufland | Rossmann | Edeka | Netto | go asia |
|---|---|---|---|---|---|---|---|---|---|---|
| 26 | 19 | 16 | 16 | 7 | 5 | 3 | 2 | 1 | 1 | 1 |

Test items by kind: 624 product, 40 deposit, 6 discount.

Test products by category:

| Category | Items |
|---|---|
| Obst & Gemüse | 128 |
| Milchprodukte | 115 |
| Vorrat & Konserven | 106 |
| Getränke | 73 |
| Brot & Backwaren | 73 |
| Fleisch & Fisch | 65 |
| Haushalt | 34 |
| Snacks & Süßes | 25 |
| Sonstiges | 5 |

Dates in the test set run from 2002 to 2026. Most receipts are from 2020–2022.
The dev set is 16 dm, 2 REWE and 2 HIT receipts.

## Sources and licenses

| Source | Test | Dev | License |
|---|---|---|---|
| [Openpdf-MultiReceipt-1K](https://huggingface.co/datasets/prithivMLmods/Openpdf-MultiReceipt-1K) (scanned PDFs, rendered at 200 dpi) | 77 | 20 | Apache-2.0 |
| Photos and screenshots taken by the group | 20 | – | own |

The Openpdf dataset has no labels. We picked German supermarket and
drugstore receipts from it by hand (`openpdf_selected.csv`), removed
exact duplicates, and labeled them ourselves. `meta.json` keeps the
original file name and `openpdf_id` of every receipt.

## How the split was made

- `scripts/split_openpdf.py`, random seed 42.
- dm was over-represented in the selection, so part of the dm receipts
  went to dev. Dev took 16 dm, 2 REWE and 2 HIT receipts. Everything
  else went to test.
- All own photos went to test.
- Duplicates are blocked across splits by `(source, original_file)` and by
  the SHA-256 of the image.

## The 200-input validity check

The course requires *zero invalid outputs on 200 inputs*. Validity means
that the response matches the schema. It needs no gold labels, so the check will use (planned for stage 3):

- the 97 labeled test receipts, plus
- about 103 unlabeled Openpdf receipts that are in neither `openpdf_selected.csv`
  nor dev.

Accuracy is reported on the 97 labeled test receipts only.

## Reproducing and extending

```bash
pip install -r requirements.txt

python scripts/openpdf_gallery.py     # download Openpdf and build a picking gallery (~750 MB, git-ignored)
python scripts/split_openpdf.py       # import openpdf_selected.csv into tests/ and dev/
python scripts/import_inbox.py        # import own photos from data/inbox/<Store>/
python scripts/label_tool.py          # label in the browser (http://127.0.0.1:8765)
python scripts/check_gold.py          # validate all gold files (exit 1 on errors)
python scripts/export_schema.py       # regenerate schema.json after schema changes
```

`check_gold.py` reports `ERROR` (invalid gold, must be fixed) and `WARN`
(business-rule problems that are true on the receipt itself, e.g. a missing
date). Current state: 0 errors. There are 8 warnings, all `date missing`.

## Privacy

- EXIF and GPS data are removed when images are imported.
- The extractor will redact digit runs of 9 or more digits from OCR text (planned for stage 3, `src/receipt_parser/core/redact.py`).

## Known limitations

- 97 test receipts is small. Edeka, Netto, Rossmann and Kaufland have very few.
- REWE, HIT, dm and Aldi make up 80 % of the test set, so scores mostly reflect these layouts.
- There is one annotator and no inter-annotator agreement measurement.
- Dev is dominated by dm and does not represent the test distribution.
