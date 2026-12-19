"""Project folders, in one place. Set RECEIPT_PARSER_ROOT to run from elsewhere."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("RECEIPT_PARSER_ROOT", Path(__file__).resolve().parents[2]))
DATA = ROOT / "data"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
