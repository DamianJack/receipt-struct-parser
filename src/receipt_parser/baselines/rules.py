"""Baseline 1: regex / rule-based extractor (OCR text -> raw receipt dict).

Idea, line by line:
- A line that ends in a price ("BUTTERTOAST 0,99 B") is an item, until we
  reach the total line ("SUMME", "zu zahlen", ...).
- A quantity line ("4 Stk x 0,69", "0,222 kg x 4,99 EUR/kg") is merged into
  the item it belongs to, it is never an item on its own.
- Lines about tax, payment, change, PAYBACK etc. are skipped.
- Store, date and total are found with keyword and pattern searches over the
  whole text.

The output is a plain dict; receipt_parser.core.validation.build_response() decides whether
it is ok / flagged / failed. Every field gets a heuristic confidence.
"""
from __future__ import annotations

import re
from collections import Counter
from datetime import date

from rapidfuzz import fuzz

from receipt_parser.categorization import categorize

NAME = "rules"

# --- money ---------------------------------------------------------------
# "1,29", "1.29", "-0,25", "1,00-", "20, 00" (OCR space). Not part of a date.
_PRICE = r"(?<![\d.,])(-\s?)?(\d{1,4})\s?[,.]\s?(\d{2})(-)?(?![\d.,])"
PRICE_AT_END = re.compile(_PRICE + r"(?:\s+\S{1,3}){0,2}\s*$")
ANY_PRICE = re.compile(_PRICE)


def to_cents(match: re.Match) -> int:
    sign = -1 if (match.group(1) or match.group(4)) else 1
    return sign * (int(match.group(2)) * 100 + int(match.group(3)))


# --- quantity lines --------------------------------------------------------
NUM = r"\d+(?:[,.]\d{1,3})?"
WEIGHT_LINE = re.compile(
    rf"({NUM})\s*kg\s*[xX×*]\s*(\d+[,.]\d{{2}})\s*(?:EUR|€)?\s*/?\s*kg", re.I
)
COUNT_LINE = re.compile(rf"^\s*(\d{{1,3}})\s*(?:stk|st\.?|stück)?\s*[xX×*]\s*(\d+[,.]\d{{2}})", re.I)
# "Romana Salat 1,59 x 2 3,18"
INLINE_COUNT = re.compile(r"(\d+[,.]\d{2})\s*[xX×*]\s*(\d{1,3})\s+(?=-?\d+[,.]\d{2})")

# --- keywords ----------------------------------------------------------------
TOTAL_WORDS = ["summe", "zu zahlen", "total", "gesamtsumme", "endsumme", "aldi preis", "gesamt"]
SKIP_WORDS = [
    "zwischensumme", "mwst", "netto", "brutto", "steuer", "geg.", "gegeben", "rückgeld",
    "ruckgeld", "rueckgeld", "kartenzahlung", "bar ", "payback", "punkte", "visa",
    "mastercard", "girocard", "ec-karte", "betrag", "anzahl", "artikel", "posten",
    "uhr", "kasse", "bon-nr", "beleg", "datum", "terminal", "trace", "tse", "%",
    "kunden", "genehmigt", "zahlung", "ust", "id-nr", "tel", "eur/kg",
]
SKIP_RE = re.compile(
    "|".join(rf"(?<![a-zäöü]){re.escape(w.strip())}(?![a-zäöü])" if w.strip().isalpha() and len(w.strip()) <= 5
             else re.escape(w) for w in SKIP_WORDS)
)
# a skipped-looking line that is really a discount ("MwSt. Vorteil -0,18")
DISCOUNT_IN_SKIP = re.compile(r"vorteil|senkung|rabatt|coupon")

DISCOUNT_WORDS = ["rabatt", "preisvorteil", "coupon", "gutschein", "nachlass", "aktion", "sonderpreis", "senkung", "free"]
DEPOSIT_WORDS = ["pfand", "leergut", "einweg", "mehrweg"]

STORES = [
    ("dm", r"\bdm[- ]?drog|drogerie\s*markt|\bdm\.de"),
    ("Rossmann", r"rossmann"),
    ("REWE", r"\brewe\b"),
    ("Aldi", r"\baldi\b"),
    ("Penny", r"\bpenny\b"),
    ("Netto", r"\bnetto\s*marken|\bnetto\s*-?\s*discount|netto-online"),
    ("Edeka", r"\bedeka\b|marktkauf"),
    ("Lidl", r"\blidl\b"),
    ("Kaufland", r"kaufland"),
    ("HIT", r"\bhit\b(?!\w)|hit\s*handelsgruppe"),
    ("go asia", r"go\s*asia"),
]

DATE_PATTERNS = [
    re.compile(r"(?<!\d)(\d{1,2})\s?\.\s?(\d{1,2})\s?\.\s?(\d{4}|\d{2})(?!\d)"),
    re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)"),
]


# ---------------------------------------------------------------------------
def find_store(text: str) -> tuple[str | None, float]:
    low = text.lower()
    counts = {name: len(re.findall(pattern, low)) for name, pattern in STORES}
    counts = {k: v for k, v in counts.items() if v}
    if counts:
        best = max(counts, key=counts.get)
        return best, 0.95 if counts[best] > 1 else 0.8
    # fuzzy: first lines often hold a garbled logo ("REWF", "R El N")
    head = " ".join(text.splitlines()[:8]).lower()
    best, score = None, 0
    for name, _ in STORES:
        s = fuzz.partial_ratio(name.lower(), head) if len(name) > 2 else 0
        if s > score:
            best, score = name, s
    if score >= 80:
        return best, 0.5
    return None, 0.0


def find_date(text: str, today: date | None = None) -> tuple[str | None, float]:
    today = today or date.today()
    found: list[date] = []
    for pattern in DATE_PATTERNS:
        for m in pattern.finditer(text):
            a, b, c = m.groups()
            try:
                if len(a) == 4:
                    d = date(int(a), int(b), int(c))
                else:
                    year = int(c) + 2000 if len(c) == 2 else int(c)
                    d = date(year, int(b), int(a))
            except ValueError:
                continue
            if date(2000, 1, 1) <= d <= today:
                found.append(d)
    if not found:
        return None, 0.0
    counts = Counter(found)
    best, n = counts.most_common(1)[0]
    return best.isoformat(), 0.95 if n > 1 else 0.75


def is_total_line(line: str) -> bool:
    low = line.lower()
    if "zwischensumme" in low or "gesamtbetrag" in low:
        return False
    if any(re.search(rf"\b{re.escape(w)}\b", low) for w in TOTAL_WORDS):
        return True
    compact = low.replace(" ", "")
    if "zwischen" not in compact and re.match(r"^\W*s\W*u\W*m\W*m\W*e", low):
        return True             # "5 U MM E", "S U M M E"
    if re.match(r"^\W*5\s?u\s?mm\s?e", low):
        return True
    first = re.split(r"\s+", low.strip())[0] if low.strip() else ""
    return len(first) >= 4 and fuzz.ratio(first, "summe") >= 72


def clean_name(text: str) -> str:
    name = re.sub(r"\d{6,}", " ", text)                 # EAN / article numbers
    name = re.sub(r"^\s*\d{3,}\s+", "", name)            # leading article no.
    name = re.sub(r"(\s+(\d|[A-Z]{1,2}|\*|[|=~_]))+\s*$", "", name)  # tax codes
    name = re.sub(r"(\s+\d{1,5})+\s*$", "", name)            # trailing codes
    name = re.sub(r"\s+[xX×*]\s*$", "", name)
    name = re.sub(r"^[^\wÄÖÜäöü]+|[^\w.%)ÄÖÜäöü]+$", "", name)
    return re.sub(r"\s+", " ", name).strip()


def kind_of(name: str, amount: int) -> str:
    low = name.lower()
    if any(w in low for w in DEPOSIT_WORDS):
        return "deposit"
    if amount < 0 or any(w in low for w in DISCOUNT_WORDS):
        return "discount"
    return "product"


def parse_qty(line: str):
    """Return (quantity, unit_price_cents, amount_or_None) for a quantity line."""
    m = WEIGHT_LINE.search(line)
    if m:
        q = float(m.group(1).replace(",", "."))
        unit = int(round(float(m.group(2).replace(",", ".")) * 100))
    else:
        m = COUNT_LINE.search(line)
        if not m:
            return None
        q = float(m.group(1))
        unit = int(round(float(m.group(2).replace(",", ".")) * 100))
    rest = line[m.end():]
    pm = PRICE_AT_END.search(rest)
    return q, unit, (to_cents(pm) if pm else None)


def close(a: int, b: int) -> bool:
    return abs(a - b) <= 1


# ---------------------------------------------------------------------------
def extract(text: str, today: date | None = None) -> dict:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    store, store_conf = find_store(text)
    date_str, date_conf = find_date(text, today)

    items: list[dict] = []
    pending_name: str | None = None       # name line without price (HIT, REWE weight)
    pending_qty: tuple | None = None      # "2 x 0,59" printed before its item (Aldi)
    total_idx = None

    for idx, line in enumerate(lines):
        low = line.lower()
        if is_total_line(line):
            total_idx = idx
            break

        qty = parse_qty(line)
        if qty:
            q, unit, amount = qty
            if amount is not None and pending_name:            # name above, amount here
                items.append(_item(pending_name, amount, q, unit, 0.7))
                pending_name = None
            elif items and close(int(round(q * unit)), items[-1]["amount_cents"]):
                items[-1].update(quantity=q, unit_price_cents=unit)
                items[-1]["confidence"]["quantity"] = 0.9
            elif amount is not None:
                items.append(_item(pending_name or "?", amount, q, unit, 0.5))
                pending_name = None
            else:
                pending_qty = (q, unit)
            continue

        pm = PRICE_AT_END.search(line)
        compact = low.replace(" ", "")
        skipped = SKIP_RE.search(low) or "zwischensumme" in compact or low.startswith("eur")
        if skipped and not (pm and to_cents(pm) < 0 and DISCOUNT_IN_SKIP.search(low)):
            pending_name = None
            continue

        if not pm:
            # a text-only line may be the name of a weighed item below it
            name = clean_name(line)
            pending_name = name if re.search(r"[A-Za-zÄÖÜäöü]{3,}", name) else None
            continue

        amount = to_cents(pm)
        head = line[: pm.start()]
        q, unit = 1.0, None
        im = INLINE_COUNT.search(line)
        if im:
            unit = int(im.group(1).replace(",", "").replace(".", ""))
            q = float(im.group(2))
            head = line[: im.start()]
        name = clean_name(head)
        if not re.search(r"[A-Za-zÄÖÜäöü]{2,}", name):
            if not pending_name:          # "2311023021780 3 F 21,78" under its name
                continue
            name = pending_name
        if pending_qty and close(int(round(pending_qty[0] * pending_qty[1])), amount):
            q, unit = pending_qty
        pending_qty = None
        pending_name = None
        if amount == 0:
            continue
        items.append(_item(name, amount, q, unit, 0.8))

    # ZEILENSTORNO: drop an item and its exact negative copy
    items = _drop_storno(items)

    total, total_conf = find_total(lines, total_idx, items)

    for it in items:
        it["kind"] = kind_of(it["name"], it["amount_cents"])
        if it["kind"] == "product":
            cat, conf = categorize(it["name"], store)
            it["category"] = cat
            it["confidence"]["category"] = conf
        else:
            it["category"] = None
        if it["kind"] == "product" and it["amount_cents"] < 0:
            it["kind"] = "discount"

    # receipt-level consistency raises / lowers item confidence
    consistent = total is not None and sum(i["amount_cents"] for i in items) == total
    for it in items:
        bump = 0.15 if consistent else -0.2
        it["confidence"]["amount_cents"] = round(min(0.99, max(0.05, it["confidence"]["amount_cents"] + bump)), 2)

    return {
        "store": store,
        "date": date_str,
        "items": items,
        "total_cents": total,
        "confidence": {
            "store": store_conf,
            "date": date_conf,
            "total_cents": total_conf,
        },
    }


def _item(name: str, amount: int, q: float, unit: int | None, conf: float) -> dict:
    return {
        "name": name or "?",
        "kind": "product",
        "quantity": q if q > 0 else 1.0,
        "unit_price_cents": unit,
        "amount_cents": amount,
        "category": None,
        "confidence": {"name": round(conf, 2), "amount_cents": round(conf, 2)},
    }


def _drop_storno(items: list[dict]) -> list[dict]:
    out: list[dict] = []
    for it in items:
        if "storno" in it["name"].lower():
            for j in range(len(out) - 1, -1, -1):
                if out[j]["amount_cents"] == -it["amount_cents"]:
                    out.pop(j)
                    break
            continue
        out.append(it)
    return out


def find_total(lines: list[str], total_idx: int | None, items: list[dict]) -> tuple[int | None, float]:
    items_sum = sum(i["amount_cents"] for i in items)
    if total_idx is not None:
        m = PRICE_AT_END.search(lines[total_idx]) or ANY_PRICE.search(lines[total_idx])
        if m:
            value = to_cents(m)
            return value, 0.95 if value == items_sum else 0.7
        # "SUMME EUR 661": comma lost by OCR
        digits = re.findall(r"\b(\d{3,6})\b", lines[total_idx])
        if digits:
            value = int(digits[-1])
            return value, 0.8 if value == items_sum else 0.4
    # tax table: "Gesamtbetrag 6,18 0,43 6,61" -> brutto is the last amount
    for ln in lines:
        low = ln.lower().replace(" ", "")
        if fuzz.partial_ratio("gesamtbetrag", low) >= 85 or "betrageur" in low:
            amounts = [to_cents(m) for m in ANY_PRICE.finditer(ln)]
            if amounts and amounts[-1] == items_sum:
                return items_sum, 0.8
    # no total keyword: an amount after the items that equals the item sum
    start = (total_idx or 0)
    candidates = [to_cents(m) for ln in lines[start:] for m in ANY_PRICE.finditer(ln)]
    if items and items_sum in candidates:
        return items_sum, 0.75
    if candidates:
        return Counter(candidates).most_common(1)[0][0], 0.3
    return None, 0.0
