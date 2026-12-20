from receipt_parser.core.redact import PLACEHOLDER, redact


def test_long_numbers_are_redacted():
    assert redact("Kartennr. 4111111111111111") == f"Kartennr. {PLACEHOLDER}"
    assert redact("Payback 3086 1234 5678 90") == f"Payback {PLACEHOLDER}"
    assert redact("IBAN DE89 3704 0044 0532 0130 00") == f"IBAN DE{PLACEHOLDER}"


def test_prices_dates_and_short_numbers_are_kept():
    text = "19.12.2026 10:32\nVollmilch 2 x 0,99 1,98\nSUMME 12,49\nBon-Nr. 12345678"
    assert redact(text) == text
