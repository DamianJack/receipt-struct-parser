import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from new_test_case import add_case, existing_sources  # noqa: E402

SELECTED = ROOT / "data" / "openpdf_selected.csv"
OPENPDF = ROOT / "data" / "raw" / "openpdf"
SEED = 42
# How many receipts of each store go to dev; all other receipts go to test.
DEV_PER_STORE = {"dm": 16, "REWE": 2, "HIT": 2}


def main() -> None:
    with SELECTED.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    index = {e["id"]: e for e in json.loads((OPENPDF / "index.json").read_text(encoding="utf-8"))}

    by_store = defaultdict(list)
    for row in rows:
        by_store[row["store"]].append(row["id"])

    rng = random.Random(SEED)
    split_of = {}
    for store, ids in sorted(by_store.items()):
        ids = sorted(ids)
        dev = set(rng.sample(ids, DEV_PER_STORE.get(store, 0)))
        for rid in ids:
            split_of[rid] = "dev" if rid in dev else "test"

    seen = existing_sources()
    counts = Counter()
    for row in rows:
        rid, store = row["id"], row["store"]
        entry = index[rid]
        meta = {
            "source": "openpdf",
            "original_file": entry["file"],
            "openpdf_id": rid,
            "store": store,
            "dataset": "prithivMLmods/Openpdf-MultiReceipt-1K",
            "license": "Apache-2.0",
        }
        add_case(OPENPDF / entry["img"], meta, seen, split_of[rid])
        counts[(split_of[rid], store)] += 1

    for split in ("test", "dev"):
        per_store = {s: n for (sp, s), n in sorted(counts.items()) if sp == split}
        print(f"{split}: {sum(per_store.values())}  {per_store}")


if __name__ == "__main__":
    main()
