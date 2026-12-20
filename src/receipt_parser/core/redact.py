"""Remove card, member and account numbers from OCR text before it is stored."""
import re

# 9 or more digits, single spaces allowed between them (e.g. "DE89 3704 0044 0532 0130 00").
# Prices ("1,29"), dates ("19.12.2026") and times ("10:32") are broken up by
# punctuation, so they never reach 9 digits.
LONG_NUMBER = re.compile(r"\d(?: ?\d){8,}")
PLACEHOLDER = "[REDACTED]"


def redact(text: str) -> str:
    return LONG_NUMBER.sub(PLACEHOLDER, text)
