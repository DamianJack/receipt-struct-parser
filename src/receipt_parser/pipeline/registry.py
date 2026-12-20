"""Extractor registry. Extractors turn OCR text into a raw receipt dict.

Each extractor module has NAME and extract(text, today=None) -> dict.
They are looked up by name, so the API and the evaluation runner can switch with a flag.
"""
from __future__ import annotations

import importlib

AVAILABLE = {
    "naive": "receipt_parser.baselines.naive",
    "rules": "receipt_parser.baselines.rules",
    "bilstm_crf": "receipt_parser.models.bilstm_crf",
    "llm": "receipt_parser.models.llm",
}


def get_extractor(name: str):
    if name not in AVAILABLE:
        raise ValueError(f"unknown extractor '{name}', choose from {sorted(AVAILABLE)}")
    return importlib.import_module(AVAILABLE[name])
