"""Rule-based categorizer: product name -> one of the 9 categories.

How it works, in order:
1. Normalise the name (lower case, umlauts folded, punctuation removed).
2. Look for keyword stems from KEYWORDS. The longest matching stem wins, so
   "erdnusscreme" (spread) beats "creme" and "schokomilch" beats "milch".
3. No keyword: fall back to a store prior (drugstores -> Haushalt),
   otherwise "Sonstiges".

The confidence is a simple heuristic: long, unambiguous matches score high,
store-prior guesses score low. This is the baseline the hybrid-search
categorizer (BM25 + embeddings against a product catalog) should beat.
"""
from __future__ import annotations

import re
import unicodedata

from receipt_parser.core.schemas import Category

# Keyword stems per category. Stems match anywhere in the normalised name.
KEYWORDS: dict[str, list[str]] = {
    "Obst & Gemüse": [
        "apfel", "aepfel", "banane", "birne", "zitrone", "limette", "orange", "mandarine",
        "clementine", "traube", "erdbeer", "himbeer", "heidelbeer", "blaubeer", "kiwi",
        "mango", "ananas", "melone", "avocado", "pfirsich", "nektarine", "pflaume",
        "kirsche", "tomate", "gurke", "paprika", "zwiebel", "knoblauch", "ingwer",
        "kartoffel", "karotte", "moehre", "moehren", "salat", "rucola", "spinat",
        "brokkoli", "broccoli", "blumenkohl", "kohl", "zucchini", "aubergine", "lauch",
        "porree", "champignon", "pilz", "radieschen", "rettich", "sellerie", "fenchel",
        "kuerbis", "spargel", "petersilie", "basilikum", "schnittlauch", "dill",
        "koriander", "minze", "zuckermais", "maiskolben", "suesskartoffel", "bohne",
        "erbse", "obst", "gemuese", "fruit", "rispentom", "cherrytom", "datteltom",
    ],
    "Milchprodukte": [
        "milch", "vollmilch", "joghurt", "jogurt", "yoghurt", "kaese", "kase", "gouda",
        "emmentaler", "mozzarella", "feta", "parmesan", "camembert", "brie", "frischkaese",
        "quark", "butter", "sahne", "schmand", "creme fraiche", "kefir", "skyr", "buttermilch",
        "eier", "ei ", "milbona", "gruenlaender", "cheddar", "ched ", "reibekaese",
        "skyr", "pudding", "milchreis", "ayran", "hafermilch", "haferdrink", "sojadrink",
        "mascarpone", "ricotta", "petrella", "bauernrebell", "halloumi", "hirtenkaese", "schlagsahne",
    ],
    "Fleisch & Fisch": [
        "fleisch", "wurst", "schinken", "salami", "schnitzel", "hack", "steak", "filet",
        "huhn", "haehnchen", "hahnchen", "pute", "chicken", "rind", "schwein", "lachs",
        "thunfisch", "hering", "forelle", "garnele", "shrimp", "fisch", "speck", "bacon",
        "frikadelle", "bratwurst", "wiener", "lyoner", "leberkaese", "metzgerei",
        "aufschnitt", "kassler", "gyros", "doener", "chorizo", "mortadella",
        "bierschinken", "lotsenwurst", "schinkenfl", "schnit", "veggie", "vegan burger",
        "tofu", "seelachs", "matjes", "makrele", "surimi", "geflugel", "gefluegel", "kotelett",
    ],
    "Brot & Backwaren": [
        "brot", "broetchen", "brotchen", "toast", "baguette", "ciabatta", "croissant",
        "brezel", "breze", "laugen", "semmel", "kuchen", "torte", "berliner", "krapfen",
        "muffin", "donut", "zopf", "roggen", "vollkorn", "das volle korn", "dinkel",
        "weizen", "bauernbrot", "pain ", "batzen", "fladen", "wrap",
        "tortilla", "knaecke", "zwieback", "sandwich", "bagel", "schnecke", "plunder",
        "baeckerei", "bakery",
    ],
    "Getränke": [
        "wasser", "mineral", "sprudel", "saft", "nektar", "schorle", "limo", "cola",
        "fanta", "sprite", "pepsi", "mate", "bier", "pils", "radler", "weizenbier",
        "wein", "sekt", "prosecco", "vodka", "wodka", "whisky", "rum ", "gin ", "likoer",
        "kaffee", "coffee", "espresso", "cappuccino", "tee ", " tee", "tea", "chai",
        "kakao", "eistee", "energy", "red bull", "smoothie", "drink", "getraenk",
        "miwa", "gerolsteiner", "volvic", "apollinaris", "capri", "club mate", "oatly",
        "cupper", "chun mee", "teebeutel", "kraeutertee", "gruener tee", "tee", "matcha",
    ],
    "Snacks & Süßes": [
        "schoko", "schokolade", "choco", "milka", "ritter sport", "lindt", "haribo",
        "gummi", "bonbon", "praline", "keks", "kekse", "cookie", "waffel", "riegel",
        "chips", "crisps", "flips", "erdnussflips", "nuss", "nuesse", "mandel",
        "cashew", "pistazie", "walnuss", "studentenfutter", "popcorn", "salzstangen",
        "cracker", "eis ", "eiscreme", "magnum", "lakritz", "marzipan", "nutella",
        "kinder", "twix", "snickers", "mars ", "duplo", "oreo", "leibniz", "toffifee",
        "suess", "snack", "kaugummi", "mentos", "tic tac", "brownie",
    ],
    "Haushalt": [
        "spuel", "spul", "reiniger", "waschmittel", "weichspueler", "toilettenpapier",
        "klopapier", "kuechenrolle", "kuchenrolle", "taschentuch", "tempo", "zewa",
        "muellbeutel", "mullbeutel", "tragetasche", "tasche", "tuete", "beutel",
        "zahnpasta", "zahncreme", "zahnb", "zahnbuerste", "zahnseide", "zahn",
        "interdent", "mundspuel", "shampoo", "duschgel", "dusche", "seife", "deo",
        "creme", "lotion", "bodylotion", "rasier", "damenbinde", "tampon", "slipeinl",
        "windel", "pampers", "wattepad", "watte", "wattestaebchen", "sonnencreme",
        "haarspray", "haargel", "spuelung", "conditioner", "nagel", "make up", "makeup",
        "mascara", "lippen", "parfum", "nivea", "balea", "sensodyne", "elmex", "dentagard",
        "colgate", "oral b", "oral-b", "listerine", "kontaktlinse", "visiomax", "hyal",
        "pflaster", "aluminium", "alufolie", "frischhaltefolie", "backpapier", "schwamm",
        "kerze", "glas reiniger", "geschirr", "tabs", "entkalker", "sagrotan", "frosch",
        "denkmit", "dmbio pflege", "alverde", "isana", "duschbad", "handseife", "pflege",
        "gesichts", "maske", "kosmetik", "abschmink", "rasierer", "klinge",
    ],
    "Vorrat & Konserven": [
        "nudel", "pasta", "spaghetti", "penne", "fusilli", "tagliatelle", "lasagne",
        "reis", "basmati", "mehl", "zucker", "salz", "meersalz", "pfeffer", "gewuerz",
        "oel", "olivenoel", "essig", "senf", "ketchup", "mayo", "sauce", "sosse",
        "pesto", "bruehe", "bouillon", "honig", "marmelade", "konfituere", "aufstrich",
        "erdnusscreme", "erdnussbutter", "peanutbutter", "peanut", "muesli", "musli",
        "cornflakes", "haferflocken", "flocken", "konserve", "dose", "passata",
        "tomatenmark", "linsen", "kichererbse", "kidney", "mais ", "oliven", "gurken glas",
        "pizza", "tiefkuehl", "tk ", "fertig", "suppe", "ravioli", "maultasche",
        "couscous", "bulgur", "quinoa", "hefe", "backpulver", "vanille", "kakaopulver",
        "chili", "curry", "paprikapulver", "sojasauce", "nudelsauce", "gnocchi",
        "kartoffelpuree", "pommes", "fischstaebchen", "sushi", "eiersalat",
        "fleischsalat", "nudelsalat", "kartoffelsalat",
    ],
    "Sonstiges": [
        "blume", "strauss", "pflanze", "zeitschr", "zeitung", "magazin", "buecher",
        "buch", "batterie", "spielzeug", "karte", "gutschein", "geschenk", "tierfutter",
        "katzenfutter", "hundefutter", "passbild", "foto",
    ],
}

DRUGSTORES = {"dm", "Rossmann"}

_UMLAUTS = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss", "Ä": "ae", "Ö": "oe", "Ü": "ue"})


def normalise(name: str) -> str:
    text = name.translate(_UMLAUTS).lower()
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return " " + re.sub(r"\s+", " ", text).strip() + " "


# Flatten to (stem, category), longest stems first.
_STEMS = sorted(
    ((normalise(stem).strip() if stem.strip() == stem else stem.translate(_UMLAUTS).lower(), cat)
     for cat, stems in KEYWORDS.items() for stem in stems),
    key=lambda pair: -len(pair[0].strip()),
)


def _match_score(text: str, stem: str) -> tuple[int, int] | None:
    """Score a stem hit. German compounds put the head noun last
    ("Zwiebelbrot" is bread, "Zitronentee" is tea), so a stem that ends a
    word beats one inside a word; among those, the longer stem wins."""
    core = stem.strip()
    best = None
    for m in re.finditer(re.escape(stem), text):
        end = m.start() + len(stem.rstrip())
        word_end = end >= len(text) or text[end] == " "
        score = (int(word_end), len(core))
        best = score if best is None or score > best else best
    return best


def categorize(name: str, store: str | None = None) -> tuple[Category, float]:
    """Return (category, confidence)."""
    text = normalise(name)
    hits = []
    for stem, category in _STEMS:
        score = _match_score(text, stem)
        if score:
            hits.append((score, stem, category))
    if hits:
        (word_end, length), stem, category = max(hits, key=lambda h: h[0])
        agree = len({c for _, _, c in hits}) == 1
        confidence = 0.5 + 0.04 * length + 0.1 * word_end + (0.1 if agree else 0)
        return category, round(min(confidence, 0.95), 2)  # type: ignore[return-value]
    if store in DRUGSTORES:
        return "Haushalt", 0.4
    return "Sonstiges", 0.2
