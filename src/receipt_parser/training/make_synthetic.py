"""Generate synthetic German receipt texts with token-level BIO tags.

Why: we have no training data (the 97 test receipts must never be trained on,
and 20 dev receipts are far too few). So we print fake receipts that look like
OCR output of real ones: store-specific layouts, quantity/weight lines, Pfand,
discounts, tax tables, payment blocks, and OCR noise (O/0, l/1, lost umlauts,
comma->dot, broken spacing, junk lines).

Each receipt is a list of lines; each line is a list of (token, tag). Tags:
    B-STORE I-STORE   B-DATE   B-NAME I-NAME   B-PRICE (item line amount)
    B-QTY B-UNIT (quantity / unit price on a quantity line)   B-TOTAL   O

    python -m receipt_parser.training.make_synthetic --n 5000
"""
from __future__ import annotations

import argparse
import json
import random
from datetime import date, timedelta
from pathlib import Path

from receipt_parser.paths import DATA

PRODUCTS = {
    "Obst & Gemüse": ["Bananen", "Äpfel Elstar", "Zitronen", "Bio Karotten", "Gurke", "Tomaten Rispe", "Paprika Mix",
                       "Zwiebeln 1kg", "Kartoffeln festk.", "Eisbergsalat", "Champignons 400g", "Brokkoli", "Avocado",
                       "Kiwi gold", "Trauben hell", "Erdbeeren 500g", "Lauchzwiebeln", "Ingwer", "Knoblauch", "Zucchini",
                       "Blumenkohl", "Mandarinen", "Heidelbeeren", "Rucola 125g", "Feldsalat", "Petersilie Bund"],
    "Milchprodukte": ["Frische Vollmilch 3,5%", "H-Milch 1,5%", "Bio Joghurt Natur", "Gouda jung Scheiben", "Butter 250g",
                      "Schlagsahne 30%", "Speisequark 20%", "Mozzarella 125g", "Feta Natur", "Eier Freiland 10er",
                      "Skyr Vanille", "Frischkäse Kräuter", "Emmentaler gerieben", "Camembert", "Kefir mild",
                      "Haferdrink", "Milchreis Zimt", "Bergkäse", "Creme Fraiche"],
    "Fleisch & Fisch": ["Hähnchenbrustfilet", "Hackfleisch gemischt", "Schweineschnitzel", "Salami Scheiben",
                        "Kochschinken", "Lachsfilet TK", "Thunfisch Natur", "Bratwurst grob", "Wiener Würstchen",
                        "Putenbrust Aufschnitt", "Rinderhack", "Leberwurst fein", "Fleischwurst", "Garnelen gekocht",
                        "Räucherlachs", "Veggie Burger", "Tofu Natur", "Matjesfilet", "Bacon Würfel"],
    "Brot & Backwaren": ["Vollkornbrot", "Roggenmischbrot", "Toastbrot", "Butter Toast", "Laugenbrezel", "Croissant",
                         "Brötchen 6er", "Baguette hell", "Dinkelbrötchen", "Ciabatta", "Bauernbrot", "Apfelkuchen",
                         "Berliner", "Mehrkornbrötchen", "Knäckebrot", "Sandwich Toast"],
    "Getränke": ["Mineralwasser 1,5l", "Apfelschorle", "Orangensaft 1l", "Cola 1,25l", "Pils 0,5l", "Weißwein trocken",
                 "Kaffee Crema 1kg", "Espresso Bohnen", "Grüner Tee", "Pfefferminztee", "Eistee Pfirsich",
                 "Energy Drink", "Radler 0,5l", "Multivitaminsaft", "Club Mate", "Hafer Barista", "Rotwein",
                 "Früchtetee", "Kakao Pulver Drink", "Sprudel 12x0,7l"],
    "Snacks & Süßes": ["Vollmilch Schokolade", "Gummibärchen", "Kartoffelchips Paprika", "Butterkekse", "Erdnüsse geröstet",
                       "Studentenfutter", "Müsliriegel", "Salzstangen", "Waffeln Haselnuss", "Popcorn süß",
                       "Zartbitter Schokolade", "Eiscreme Vanille", "Cashewkerne", "Lakritz", "Nuss Nougat Creme",
                       "Kekse Doppelkeks", "Pralinen"],
    "Haushalt": ["Spülmittel", "Toilettenpapier 8x", "Küchenrolle 4x", "Waschmittel Color", "Müllbeutel 35l",
                 "Zahncreme", "Zahnbürste mittel", "Duschgel Sport", "Shampoo Repair", "Deo Spray", "Handseife",
                 "Taschentücher", "Allzweckreiniger", "Wattepads", "Bodylotion", "Rasierer 4er", "Tragetasche",
                 "Spülmaschinentabs", "Sonnencreme LSF30", "Gesichtscreme", "Haarspülung", "Damenbinden",
                 "Mundspülung", "Zahnseide", "Babytücher"],
    "Vorrat & Konserven": ["Spaghetti 500g", "Penne Rigate", "Basmati Reis", "Weizenmehl 405", "Zucker 1kg",
                           "Olivenöl extra", "Sonnenblumenöl", "Tomaten passiert", "Kidneybohnen", "Mais Dose",
                           "Haferflocken", "Müsli Früchte", "Cornflakes", "Honig flüssig", "Erdbeer Konfitüre",
                           "Erdnussbutter", "Senf mittelscharf", "Ketchup", "Mayonnaise", "Pesto Genovese",
                           "Gemüsebrühe", "Pizza Salami TK", "Ravioli Dose", "Linsen", "Meersalz", "Pfeffer schwarz",
                           "Tomatenmark", "Kichererbsen", "Essig hell", "Pommes TK"],
    "Sonstiges": ["Blumenstrauß", "Zeitschrift", "Batterien AA", "Grußkarte", "Katzenfutter", "Hundesnack", "Kerzen"],
}

STORES = {
    "REWE": {"header": ["REWE", "REWE Markt GmbH", "{street}", "{city}", "UID Nr.: DE{uid}"], "total": "SUMME EUR",
             "code": ["A", "B"], "card": "Bezahlung", "weight_first": True},
    "Aldi": {"header": ["ALDI SÜD", "Markt {n}", "{street}", "{city}"], "total": "Summe",
             "code": ["A", "B", "1", "2"], "card": "Kartenzahlung", "count_before": True},
    "Lidl": {"header": ["LIDL", "Lidl Dienstleistung", "{street}", "{city}"], "total": "zu zahlen",
             "code": ["A", "B"], "card": "Kartenzahlung"},
    "Penny": {"header": ["PENNY", "PENNY-MARKT GmbH", "{street}", "{city}"], "total": "SUMME",
              "code": ["A", "B"], "card": "EC-Cash"},
    "Netto": {"header": ["Netto Marken-Discount", "{street}", "{city}"], "total": "Summe",
              "code": ["A", "B"], "card": "Kartenzahlung"},
    "Edeka": {"header": ["EDEKA", "E center", "{street}", "{city}"], "total": "SUMME",
              "code": ["A", "B", "*"], "card": "girocard"},
    "Kaufland": {"header": ["Kaufland", "{street}", "{city}"], "total": "Summe",
                 "code": ["A", "B"], "card": "Kartenzahlung"},
    "HIT": {"header": ["HIT", "HIT Handelsgruppe GmbH & Co. KG", "{street}", "{city}"], "total": "SUMME EUR",
            "code": ["1", "3", "3 F"], "card": "Kartenzahlung", "ean": True, "weight_first": True},
    "dm": {"header": ["dm-drogerie markt", "{street}", "{city}", "Tel. {phone}"], "total": "SUMME",
           "code": ["1", "2"], "card": "MasterCard EUR", "drugstore": True},
    "Rossmann": {"header": ["ROSSMANN", "Dirk Rossmann GmbH", "{street}", "{city}"], "total": "SUMME EUR",
                 "code": ["1", "2"], "card": "Kartenzahlung", "drugstore": True},
}
STREETS = ["Hauptstraße 12", "Bahnhofstr. 4", "Sanderstraße 56", "Juliuspromenade 7", "Am Markt 3", "Ringstraße 101"]
CITIES = ["97070 Würzburg", "20459 Hamburg", "04103 Leipzig", "53111 Bonn", "80331 München", "10115 Berlin"]
FOOTER = ["Mo-Sa 08.00 20:00 Uhr", "Montag-Samstag 09.00-20.00 Uhr", "Punktestand entspricht: 1,50 EUR",
          "AS-Proc-Code = 00 075 00", "Capt.-Ref.= 0000", "Pos-Info 00 075 00", "TA-Nr 661193 BNr 7398",
          "VU-Nr. 4556540984", "gültig bis 10/21", "Kontaktlos", "Debit MasterCard", "Zahlung erfolgt",
          "Vielen Dank für Ihren Einkauf", "Bitte Bon aufbewahren", "Öffnungszeiten Mo-Sa 7-22 Uhr",
          "www.example.de", "Für diesen Einkauf hätten Sie", "3 PAYBACK Punkte erhalten", "*" * 30,
          "Steuer-Nr.: 123/456/7890", "Kundenbeleg", "GENEHMIGT", "Terminal-ID 61208966"]

OCR_SWAP = {"0": "O", "O": "0", "1": "l", "l": "1", "ü": "u", "ö": "o", "ä": "a", "ß": "B", "5": "S", "S": "5",
            "e": "c", "m": "rn", "i": "l", ",": "."}


def euro(cents: int, sep: str = ",") -> str:
    sign = "-" if cents < 0 else ""
    return f"{sign}{abs(cents) // 100}{sep}{abs(cents) % 100:02d}"


def noisy(tok: str, rng: random.Random, p: float) -> str:
    if rng.random() > p or len(tok) < 2:
        return tok
    i = rng.randrange(len(tok))
    ch = tok[i]
    if ch in OCR_SWAP and not (ch == "," and rng.random() < 0.7):
        return tok[:i] + OCR_SWAP[ch] + tok[i + 1:]
    if rng.random() < 0.3:
        return tok[:i] + tok[i + 1:] or tok
    return tok


def tokens(text: str, tag: str | None, rng, p) -> list[tuple[str, str]]:
    out = []
    for k, t in enumerate(text.split()):
        t = noisy(t, rng, p)
        if tag is None:
            out.append((t, "O"))
        elif tag in ("PRICE", "TOTAL", "QTY", "UNIT", "DATE"):
            out.append((t, f"B-{tag}"))
        else:
            out.append((t, f"{'B' if k == 0 else 'I'}-{tag}"))
    return out


SYL = ["ba", "ker", "mi", "lo", "sch", "tra", "ne", "ul", "gro", "fri", "sa", "wen", "dor", "ki", "pe", "rus", "al", "ten", "bu", "ho"]


def pseudo_name(rng) -> str:
    """Made-up product names, so the model learns *where* names are, not *which* names exist."""
    words = []
    for _ in range(rng.randint(1, 3)):
        w = "".join(rng.choice(SYL) for _ in range(rng.randint(1, 4)))
        w = w.upper() if rng.random() < 0.4 else w.capitalize()
        if rng.random() < 0.25:
            w = w[: rng.randint(3, max(3, len(w)))] + "."
        words.append(w)
    if rng.random() < 0.2:
        words.append(rng.choice(["200g", "1,5l", "500ml", "6x1,5l", "10er", "BIO"]))
    return " ".join(words)


def junk_token(rng) -> str:
    return "".join(rng.choice("|il!.,:;-=~mEeHrn") for _ in range(rng.randint(1, 3)))


def make_receipt(rng: random.Random, noise: float) -> dict:
    store = rng.choice(list(STORES))
    st = STORES[store]
    cats = list(PRODUCTS)
    weights = [0.3 if st.get("drugstore") and c != "Haushalt" else (4 if st.get("drugstore") else 1) for c in cats]
    lines: list[list[tuple[str, str]]] = []
    items = []
    sep = "." if rng.random() < 0.15 else ","

    def line(*parts):
        toks = []
        for text, tag in parts:
            toks += tokens(text, tag, rng, noise)
        if toks:
            lines.append(toks)

    for _ in range(rng.randint(0, 4)):                    # garbled logo lines
        line(("".join(rng.choice("abcdefghiklmnoprstuERNHIT |.,'") for _ in range(rng.randint(2, 18))), None))
    # header (store name tagged on its first appearance)
    for k, h in enumerate(st["header"]):
        h = h.format(street=rng.choice(STREETS), city=rng.choice(CITIES), uid=rng.randint(10**8, 10**9 - 1),
                     n=rng.randint(1, 99), phone=f"0{rng.randint(200, 999)}/{rng.randint(100000, 999999)}")
        line((h, "STORE" if k == 0 else None))
    d = date(2017, 1, 1) + timedelta(days=rng.randint(0, 3400))
    dstr = d.strftime(rng.choice(["%d.%m.%Y", "%d.%m.%y"]))
    if rng.random() < 0.5:
        line((dstr, "DATE"), (f"{rng.randint(7, 21)}:{rng.randint(0, 59):02d}", None),
             (f"{rng.randint(1000, 9999)}/{rng.randint(1, 9)}", None))
        date_written = True
    else:
        date_written = False
    if rng.random() < 0.5:
        line(("EUR", None))

    for _ in range(rng.randint(1, 18)):
        cat = rng.choices(cats, weights)[0]
        name = rng.choice(PRODUCTS[cat]) if rng.random() < 0.6 else pseudo_name(rng)
        if rng.random() < 0.35:
            name = name.upper()
        if rng.random() < 0.25 and len(name) > 16:
            name = name[:16]
        code = rng.choice(st["code"])
        ean = f"{rng.randint(10**12, 10**13 - 1)} " if st.get("ean") and rng.random() < 0.7 else ""
        r = rng.random()
        if r < 0.12:                                       # weighed item
            q = round(rng.uniform(0.1, 2.0), 3)
            unit = rng.randint(99, 1999)
            amount = int(round(q * unit))
            qtext, utext = f"{q:.3f}".replace(".", ","), euro(unit, sep)
            if st.get("ean"):                                 # HIT weighed: 3 lines
                line((name, "NAME"), (ean, None), (code, None))
                line(("Kg EUR/kg EUR", None))
                line((qtext, "QTY"), (utext, "UNIT"), (euro(amount, sep), "PRICE"))
            elif st.get("weight_first"):
                line((ean, None), (name, "NAME"), (euro(amount, sep), "PRICE"), (code, None))
                line((qtext, "QTY"), ("kg x", None), (utext, "UNIT"), ("EUR/kg", None))
            else:
                line((name, "NAME"))
                line((qtext, "QTY"), ("kg x", None), (utext, "UNIT"), ("EUR/kg", None), (euro(amount, sep), "PRICE"), (code, None))
            items.append({"name": name, "kind": "product", "quantity": q, "unit_price_cents": unit, "amount_cents": amount, "category": cat})
        elif r < 0.25:                                     # count line
            q = rng.randint(2, 6)
            unit = rng.randint(19, 599)
            amount = q * unit
            if st.get("count_before"):
                line((str(q), "QTY"), ("x", None), (euro(unit, sep), "UNIT"))
                line((name, "NAME"), (euro(amount, sep), "PRICE"), (code, None))
            else:
                line((ean, None), (name, "NAME"), (euro(amount, sep), "PRICE"), (code, None))
                line((str(q), "QTY"), (rng.choice(["Stk x", "x", "St x"]), None), (euro(unit, sep), "UNIT"))
            items.append({"name": name, "kind": "product", "quantity": float(q), "unit_price_cents": unit, "amount_cents": amount, "category": cat})
        else:
            amount = rng.randint(19, 1499)
            price = euro(amount, sep)
            if st.get("ean"):                                 # HIT: name EAN code price
                line((name, "NAME"), (ean, None), (code, None), (price, "PRICE"))
            elif rng.random() < 0.15:                         # "1,11B" glued tax code
                line((name, "NAME"), (price + code, "PRICE"))
            elif rng.random() < 0.15:                         # OCR junk inside the line
                line((name, "NAME"), (junk_token(rng), None), (price, "PRICE"), (code, None))
            else:
                line((ean, None), (name, "NAME"), (price, "PRICE"), (code, None))
            items.append({"name": name, "kind": "product", "quantity": 1.0, "unit_price_cents": None, "amount_cents": amount, "category": cat})
        if cat == "Getränke" and rng.random() < 0.4 and not st.get("drugstore"):
            dep = rng.choice([8, 15, 25, 150, 330])
            line((rng.choice(["Pfand", "PFAND", "Einweg Pfand"]), "NAME"), (euro(dep, sep), "PRICE"), (code, None))
            items.append({"name": "Pfand", "kind": "deposit", "quantity": 1.0, "unit_price_cents": None, "amount_cents": dep, "category": None})
        if rng.random() < 0.06:
            disc = -rng.randint(10, 150)
            line((rng.choice(["Rabatt", "Preisvorteil", "Coupon Rabatt", "Aktionsrabatt"]), "NAME"), (euro(disc, sep), "PRICE"), (code, None))
            items.append({"name": "Rabatt", "kind": "discount", "quantity": 1.0, "unit_price_cents": None, "amount_cents": disc, "category": None})
    if rng.random() < 0.15 and not st.get("drugstore"):
        ret = -rng.choice([25, 75, 150, 300])
        line((rng.choice(["Leergut", "Pfandrückgabe"]), "NAME"), (euro(ret, sep), "PRICE"), (rng.choice(st["code"]), None))
        items.append({"name": "Leergut", "kind": "deposit", "quantity": 1.0, "unit_price_cents": None, "amount_cents": ret, "category": None})

    total = sum(i["amount_cents"] for i in items)
    if rng.random() < 0.3:
        line(("-" * rng.randint(10, 30), None))
    line((st["total"], None), (euro(total, sep), "TOTAL"))
    paid = total + rng.choice([0, 0, rng.randint(1, 2000)])
    if rng.random() < 0.5:
        line(("Geg. BAR EUR", None), (euro(paid, sep), None))
        line(("Rückgeld BAR EUR", None), (euro(paid - total, sep), None))
    else:
        line((st["card"], None), (euro(total, sep), None))
    net = int(total / 1.07)
    line(("MwSt % Netto Steuer Brutto", None))
    line(("A= 7,0%", None), (euro(net), None), (euro(total - net), None), (euro(total), None))
    if not date_written or rng.random() < 0.5:
        line((rng.choice(["Datum:", ""]), None), (dstr, "DATE"), (f"{rng.randint(7, 21)}:{rng.randint(0, 59):02d} Uhr", None))
    for f in rng.sample(FOOTER, rng.randint(1, 5)):
        line((f, None))
    for _ in range(rng.randint(0, 3)):                    # OCR junk lines
        junk = "".join(rng.choice("KXOR*~=.,|/ ") for _ in range(rng.randint(3, 25))).strip()
        if junk:
            line((junk, None))

    gold = {"store": store, "date": d.isoformat(), "items": items, "total_cents": total}
    return {"lines": [[list(t) for t in ln] for ln in lines], "gold": gold}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--noise", type=float, default=0.06)
    ap.add_argument("--out", default=str(DATA / "synthetic" / "train.jsonl"))
    args = ap.parse_args()
    rng = random.Random(args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for _ in range(args.n):
            noise = rng.choice([0.0, args.noise, args.noise * 2])
            f.write(json.dumps(make_receipt(rng, noise), ensure_ascii=False) + "\n")
    print(f"wrote {args.n} receipts to {out}")


if __name__ == "__main__":
    main()
