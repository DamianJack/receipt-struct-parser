import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from pydantic import ValidationError  # noqa: E402

from receipt_parser.core.schemas import Receipt  # noqa: E402
from receipt_parser.core.validation import check_business_rules, format_validation_error  # noqa: E402
from new_test_case import SPLITS, TEMPLATE  # noqa: E402


def check_case(case: Path) -> tuple[str, list[str]]:
    meta = json.loads((case / "meta.json").read_text(encoding="utf-8"))
    if meta.get("exclude"):
        return "EXCLUDED", [meta.get("notes", "no reason given")]

    try:
        raw = json.loads((case / "gold.json").read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        return "ERROR", [f"gold.json is not valid JSON: {e}"]
    if raw == TEMPLATE:
        return "UNLABELED", []

    try:
        receipt = Receipt.model_validate(raw)
    except ValidationError as e:
        return "ERROR", format_validation_error(e)

    errors, warnings = [], []

    # Annotation rules the schema itself does not enforce.
    for i, item in enumerate(receipt.items):
        where = f"items.{i} '{item.name}'"
        if item.kind == "product" and item.category is None:
            errors.append(f"{where}: product needs a category")
        if item.kind != "product" and item.category is not None:
            errors.append(f"{where}: {item.kind} must have category null")
        if item.kind == "discount" and item.amount_cents > 0:
            errors.append(f"{where}: discount must not be positive")
        if item.amount_cents == 0:
            errors.append(f"{where}: lines with amount 0 are not items")
        if item.kind == "product" and item.amount_cents < 0:
            warnings.append(f"{where}: negative product (discount or deposit return?)")

    # Same checks the system's output gets: sum, qty x price, date, missing fields.
    # On a correct gold label these only fire if the receipt itself is unusual.
    warnings += check_business_rules(receipt)

    if meta.get("store") and receipt.store and meta["store"] != receipt.store:
        warnings.append(f"store '{receipt.store}' differs from meta.json store '{meta['store']}'")
    if not meta.get("annotator"):
        warnings.append('meta.json has no "annotator"')

    if errors:
        return "ERROR", errors + warnings
    return ("WARN", warnings) if warnings else ("OK", [])


def all_cases() -> list[Path]:
    cases = []
    for folder, _ in SPLITS.values():
        cases += sorted(p for p in folder.iterdir() if (p / "meta.json").exists()) if folder.exists() else []
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cases", nargs="*", help="case ids such as r001 or d005")
    parser.add_argument("--todo", action="store_true", help="list unlabeled cases too")
    args = parser.parse_args()

    cases = all_cases()
    if args.cases:
        wanted = set(args.cases)
        cases = [c for c in cases if c.name in wanted]
        missing = wanted - {c.name for c in cases}
        if missing:
            print(f"unknown case(s): {', '.join(sorted(missing))}")

    counts = Counter()
    todo = []
    for case in cases:
        status, messages = check_case(case)
        counts[(case.parent.name, status)] += 1
        if status == "UNLABELED":
            todo.append(case.name)
            continue
        if status != "OK" or args.cases:
            print(f"{status:9} {case.parent.name}/{case.name}")
            for m in messages:
                print(f"          - {m}")

    if args.todo and todo:
        print(f"\nunlabeled: {' '.join(todo)}")
    print()
    for split in sorted({s for s, _ in counts}):
        per_status = {st: n for (s, st), n in sorted(counts.items()) if s == split}
        print(f"{split:6} {sum(per_status.values()):4} cases  {per_status}")
    sys.exit(1 if any(st == "ERROR" for _, st in counts) else 0)


if __name__ == "__main__":
    main()
