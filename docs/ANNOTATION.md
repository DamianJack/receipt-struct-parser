# Annotation guide: gold labels for receipts


## 1. Format

```json
{
  "store": "Penny",
  "date": "2020-06-25",
  "items": [
    {"name": "Zitrone", "kind": "product", "quantity": 4, "unit_price_cents": 69,
     "amount_cents": 276, "category": "Obst & Gemüse"}
  ],
  "total_cents": 2848
}
```

All money is in **integer cents**: `2,76` → `276`, `-0,25` → `-25`.

## 2. `store`

The brand name from this table, not the company name or the branch:

| On the receipt | `store` |
|---|---|
| REWE Markt GmbH, REWE City, REWE Patrick Vorig oHG | `REWE` |
| Aldi Süd, ALDI Nord | `Aldi` |
| PENNY-MARKT GmbH | `Penny` |
| Netto Marken-Discount | `Netto` |
| EDEKA, Marktkauf | `Edeka` |
| Lidl | `Lidl` |
| Kaufland | `Kaufland` |
| HIT Handelsgruppe | `HIT` |
| dm-drogerie markt | `dm` |
| Rossmann | `Rossmann` |
| go asia Supermarkt | `go asia` |



## 3. `date`

- The purchase date as `YYYY-MM-DD`. Two-digit years are 20xx: `01.10.21` → `2021-10-01`.
- If several dates are printed (header, card payment, TSE), they are normally the
  same; if not, use the one next to the time of purchase in the header or at `Datum:`.
- Not readable or not printed: `null`.

## 4. `items`

One item per **purchased line**, in the order of the receipt.

### What is an item

| Line | Item? | `kind` |
|---|---|---|
| A product with a price | yes | `product` |
| Discount, coupon, `Rabatt`, `Preisvorteil`, `Free Bakery Item -1.99`, `MwSt.-Senkung 7->5% -0,11` | yes | `discount` (amount ≤ 0) |
| `Pfand 0,25` (deposit paid) | yes | `deposit` (positive) |
| `Leergut`, `Pfandrückgabe`, `Eigenmarke: Pfand -1,00` (deposit returned) | yes | `deposit` (negative) |
| A line with amount `0,00` | **no** | |
| `ZEILENSTORNO` / `Storno` and the line it cancels (the item and its negative copy) | **no**: label only what was really bought | |
| `SUMME`, `Zwischensumme`, `Anzahl Artikel`, `zu zahlen` | **no** | |
| Payment, `Gegeben`, `Bar`, `Kartenzahlung`, `Rückgeld` | **no** | |
| Tax table (`MwSt`, `Netto`, `Brutto`), PAYBACK points, TSE data | **no** | |

### `name`

- Exactly as printed, including abbreviations, capitals and umlauts:
  `SCHINKENFL.WURST`, `Bio Cupper Good Morn`.
- **Leave out**: article numbers and barcodes (`203660 Miwa nat. 6x1,5l` → `Miwa nat. 6x1,5l`),
  the tax letter or code at the end (`A`, `B`, `2`, `*`), and the quantity/weight line.
- Size or weight that is part of the product name stays: `Knoblauch 200g`.
- A name printed over two lines is joined with a space.

### `quantity`, `unit_price_cents`, `amount_cents`

`amount_cents` is always the line total the receipt prints for this item.

| Printed | `quantity` | `unit_price_cents` | `amount_cents` |
|---|---|---|---|
| `Lindenhof Käse    1,99` | `1` | `null` | `199` |
| `Zitrone  2,76` + next line `4 Stk x 0,69` | `4` | `69` | `276` |
| `2 x 0,59` + next line `Miwa nat.  1,18` | `2` | `59` | `118` |
| `Bananen` + next line `1,146 kg x 1,15 EUR/kg  1,32` | `1.146` | `115` | `132` |
| `Romana Salat  1,59 x 2  3,18` | `2` | `159` | `318` |

- The quantity line belongs to the product it is printed with; merge them into
  **one** item. Do not create an item for the quantity line itself.
- Weight in kg goes into `quantity` with a decimal point: `1,146 kg` → `1.146`.
- `unit_price_cents` only if the receipt prints the unit price, otherwise `null`.

### `category`

For `kind: "product"` exactly one of the categories below. For `discount` and
`deposit`: `null`. Judge from the product, not from the store.

| Category | Includes | Examples |
|---|---|---|
| `Obst & Gemüse` | fresh fruit, vegetables, herbs, potatoes, mushrooms, salads | Bananen, Zitrone, Ingwer, Knoblauch, Champignons, Romana Salat |
| `Milchprodukte` | milk, yoghurt, cheese, butter, cream, quark, eggs | Vollmilch, Joghurt, Lindenhof Käse, Butter, Eier |
| `Fleisch & Fisch` | meat, sausage, ham, fish, seafood, also plant-based substitutes | Schnitzel, Schinkenwurst, Heringsröllchen, Garnelen |
| `Brot & Backwaren` | bread, rolls, toast, pastries, cakes from the bakery | Roggenmischbrot, Toastbrötchen, Croissant, Brezel |
| `Getränke` | water, juice, soft drinks, beer, wine, coffee, tea | Miwa nat., Coca-Cola, Grüner Tee, Kaffee |
| `Snacks & Süßes` | chocolate, sweets, chips, nuts, biscuits, ice cream | Schokolade, Chips, Walnusskerne, Kekse |
| `Haushalt` | cleaning, paper, bags, drugstore and body care | Spülmittel, Toilettenpapier, Zahncreme, Duschgel, Tragetasche |
| `Vorrat & Konserven` | dry and long-life food: pasta, rice, flour, sugar, oil, vinegar, spices, salt, sauces, spreads (jam, honey, peanut butter), cereals, canned and jarred food, frozen food, ready meals | Nudeln, Reis, Mehl, Olivenöl, Meersalz, Peanutbutter, Blütenhonig, Passata, Pizza Margherita (frozen) |
| `Sonstiges` | everything else: non-food that is not household or body care (flowers, magazines, toys, batteries), and products you cannot identify | Blumen, Zeitschrift, Batterien |

If you cannot tell what a product is even after searching the name, use `Sonstiges`.
Food that fits no other food category goes to `Vorrat & Konserven`, not to `Sonstiges`.

## 5. `total_cents`

The amount of the purchase: the line `SUMME`, `zu zahlen`, `ALDI PREIS`, `Total`,
`TOTAL COMPRA`. It already includes discounts and deposits.

- Not the paid amount (`Gegeben`, `Bar 50,00`) and not the change (`Rückgeld`).
- Not a charity donation or tip added on top.
- A coupon applied after a `Zwischensumme` is a `discount` item, and the total is
  the final amount after the coupon.

## 6. Special cases

- **Several receipts in one photo**: label only the receipt in front.
- **Only German stores** are in the dataset (all amounts in EUR). Do not import
  receipts from other countries.
- **Something you cannot read**, even zoomed in:
  - `store`, `date` or `total_cents` → `null`;
  - an item → do not guess. Set `"exclude": true` and `"notes": "<why>"` in
    `meta.json`; the case will be replaced.

## 7. Worked examples

Read these against the images, then label the cases yourself (the examples are
not filled into the gold files: every gold file is filled in by a person).

### `r001` (dm)

Trailing `2` after the price is the tax code, not a quantity.

```json
{
  "store": "dm",
  "date": "2021-10-01",
  "items": [
    {"name": "dmBio Grüner Tee Chun Mee", "kind": "product", "quantity": 1,
     "unit_price_cents": null, "amount_cents": 245, "category": "Getränke"},
    {"name": "Bio Cupper Good Morn", "kind": "product", "quantity": 1,
     "unit_price_cents": null, "amount_cents": 295, "category": "Getränke"}
  ],
  "total_cents": 540
}
```

### `r070` (Penny): quantities and weights

Quantity and weight lines are merged into the product above them.

```json
{
  "store": "Penny",
  "date": "2020-06-25",
  "items": [
    {"name": "HÄ-Min.-Schnit.", "kind": "product", "quantity": 1, "unit_price_cents": null, "amount_cents": 299, "category": "Fleisch & Fisch"},
    {"name": "SCHINKENFL.WURST", "kind": "product", "quantity": 1, "unit_price_cents": null, "amount_cents": 299, "category": "Fleisch & Fisch"},
    {"name": "Lindenhof Käse", "kind": "product", "quantity": 1, "unit_price_cents": null, "amount_cents": 199, "category": "Milchprodukte"},
    {"name": "GRUENLAENDER SCH", "kind": "product", "quantity": 1, "unit_price_cents": null, "amount_cents": 129, "category": "Milchprodukte"},
    {"name": "RUST.ROGGENMISCH", "kind": "product", "quantity": 1, "unit_price_cents": null, "amount_cents": 129, "category": "Brot & Backwaren"},
    {"name": "Weizen Sandwich", "kind": "product", "quantity": 1, "unit_price_cents": null, "amount_cents": 89, "category": "Brot & Backwaren"},
    {"name": "BK Toastbrötchen", "kind": "product", "quantity": 1, "unit_price_cents": null, "amount_cents": 89, "category": "Brot & Backwaren"},
    {"name": "HERINGSROELLCHEN", "kind": "product", "quantity": 1, "unit_price_cents": null, "amount_cents": 169, "category": "Fleisch & Fisch"},
    {"name": "Zitrone", "kind": "product", "quantity": 4, "unit_price_cents": 69, "amount_cents": 276, "category": "Obst & Gemüse"},
    {"name": "Bananen", "kind": "product", "quantity": 1.146, "unit_price_cents": 115, "amount_cents": 132, "category": "Obst & Gemüse"},
    {"name": "Ingwer", "kind": "product", "quantity": 0.24, "unit_price_cents": 690, "amount_cents": 166, "category": "Obst & Gemüse"},
    {"name": "Knoblauch 200g", "kind": "product", "quantity": 1, "unit_price_cents": null, "amount_cents": 129, "category": "Obst & Gemüse"},
    {"name": "SPAN. MEERSALZ", "kind": "product", "quantity": 1, "unit_price_cents": null, "amount_cents": 149, "category": "Vorrat & Konserven"},
    {"name": "Peanutbutter cru", "kind": "product", "quantity": 1, "unit_price_cents": null, "amount_cents": 199, "category": "Vorrat & Konserven"},
    {"name": "ZAHN-U.ZAHNFLEI.", "kind": "product", "quantity": 1, "unit_price_cents": null, "amount_cents": 395, "category": "Haushalt"}
  ],
  "total_cents": 2848
}
```
