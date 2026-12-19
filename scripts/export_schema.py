import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from receipt_parser.core.schemas import ExtractResponse, Receipt  # noqa: E402

schemas = {
    "Receipt": Receipt.model_json_schema(),
    "ExtractResponse": ExtractResponse.model_json_schema(),
}
out = ROOT / "data" / "schema.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(schemas, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"wrote {out}")
