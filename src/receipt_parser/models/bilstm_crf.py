"""Baseline 2: BiLSTM-CRF token tagger (OCR text -> BIO tags -> receipt dict).

Each token of the OCR text gets a tag (B-NAME, I-NAME, B-PRICE, B-QTY, B-UNIT,
B-TOTAL, B-STORE, I-STORE, B-DATE, O). Lines are separated by a special <NL>
token so the model sees the layout.

Token representation = word embedding + character CNN + 8 hand-made shape
features (looks like a price? last token of the line? ...). A BiLSTM reads the
whole receipt in both directions; a CRF on top picks the best *sequence* of
tags (e.g. I-NAME may only follow B-/I-NAME).

Trained only on synthetic receipts (receipt_parser.training.make_synthetic,
receipt_parser.training.train_bilstm_crf). Decoding the tags into items reuses the helpers
of the rule extractor (money parsing, store names, categorizer).
"""
from __future__ import annotations

import re
from datetime import date
from functools import lru_cache

import torch
from torch import nn

from receipt_parser.categorization import categorize
from receipt_parser.paths import MODELS
from receipt_parser.baselines import rules

NAME = "bilstm_crf"
NOTE = "BiLSTM-CRF trained on synthetic receipts"
MODEL_PATH = MODELS / "bilstm_crf.pt"

TAGS = ["O", "B-STORE", "I-STORE", "B-DATE", "B-NAME", "I-NAME", "B-PRICE", "B-QTY", "B-UNIT", "B-TOTAL"]
NL = "<NL>"
PRICE_TOKEN = re.compile(r"^-?\d{1,4}[,.]\d{2}-?$")
N_FEATS = 8


# --- features ----------------------------------------------------------------
def text_to_lines(text: str) -> list[list[str]]:
    return [ln.split() for ln in text.splitlines() if ln.split()]


def flatten(lines: list[list[str]]) -> list[str]:
    out = []
    for ln in lines:
        out += ln + [NL]
    return out


def word_key(tok: str) -> str:
    return re.sub(r"\d", "0", tok.lower())


def shape_features(lines: list[list[str]]) -> list[list[float]]:
    feats = []
    n_lines = max(1, len(lines))
    for li, ln in enumerate(lines):
        ends_in_price = any(PRICE_TOKEN.match(t) for t in ln[-3:])
        for k, t in enumerate(ln):
            feats.append([
                float(bool(PRICE_TOKEN.match(t))),
                float(t.isdigit()),
                float(any(c.isalpha() for c in t)),
                float(t.isupper()),
                float(k == 0),
                float(k == len(ln) - 1),
                float(ends_in_price),
                li / n_lines,
            ])
        feats.append([0, 0, 0, 0, 0, 0, 0, li / n_lines])   # <NL>
    return feats


# --- model -------------------------------------------------------------------
class CRF(nn.Module):
    def __init__(self, n_tags: int):
        super().__init__()
        self.trans = nn.Parameter(torch.zeros(n_tags, n_tags))   # trans[i, j]: i -> j
        self.start = nn.Parameter(torch.zeros(n_tags))
        self.end = nn.Parameter(torch.zeros(n_tags))

    def nll(self, emissions, tags, mask):
        """Negative log-likelihood, averaged over the batch. emissions: B x T x K."""
        B, T, K = emissions.shape
        mask = mask.float()
        # score of the gold path
        score = self.start[tags[:, 0]] + emissions[:, 0].gather(1, tags[:, :1]).squeeze(1)
        for t in range(1, T):
            s = self.trans[tags[:, t - 1], tags[:, t]] + emissions[:, t].gather(1, tags[:, t:t + 1]).squeeze(1)
            score = score + s * mask[:, t]
        last = tags.gather(1, (mask.sum(1).long() - 1).unsqueeze(1)).squeeze(1)
        score = score + self.end[last]
        # log partition function (forward algorithm)
        alpha = self.start + emissions[:, 0]
        for t in range(1, T):
            nxt = torch.logsumexp(alpha.unsqueeze(2) + self.trans + emissions[:, t].unsqueeze(1), dim=1)
            m = mask[:, t].unsqueeze(1)
            alpha = nxt * m + alpha * (1 - m)
        log_z = torch.logsumexp(alpha + self.end, dim=1)
        return (log_z - score).mean()

    def viterbi(self, emissions):
        """Best tag path for one sequence. emissions: T x K."""
        score = self.start + emissions[0]
        back = []
        for t in range(1, emissions.shape[0]):
            total = score.unsqueeze(1) + self.trans
            best, idx = total.max(0)
            score = best + emissions[t]
            back.append(idx)
        score = score + self.end
        tag = int(score.argmax())
        path = [tag]
        for idx in reversed(back):
            tag = int(idx[tag])
            path.append(tag)
        path.reverse()
        # per-token confidence: softmax of the emission at the chosen tag
        probs = torch.softmax(emissions, dim=-1)
        conf = [float(probs[i, p]) for i, p in enumerate(path)]
        return path, conf


class BiLSTMCRF(nn.Module):
    def __init__(self, n_words, n_chars, n_tags=len(TAGS), wdim=64, cdim=24, cfilters=48, hidden=128):
        super().__init__()
        self.wemb = nn.Embedding(n_words, wdim, padding_idx=0)
        self.cemb = nn.Embedding(n_chars, cdim, padding_idx=0)
        self.cconv = nn.Conv1d(cdim, cfilters, kernel_size=3, padding=1)
        self.lstm = nn.LSTM(wdim + cfilters + N_FEATS, hidden, batch_first=True, bidirectional=True, num_layers=2, dropout=0.25)
        self.drop = nn.Dropout(0.25)
        self.out = nn.Linear(2 * hidden, n_tags)
        self.crf = CRF(n_tags)

    def emissions(self, words, chars, feats):
        B, T, C = chars.shape
        c = self.cemb(chars.view(B * T, C)).transpose(1, 2)        # (B*T) x cdim x C
        c = torch.relu(self.cconv(c)).max(dim=2).values.view(B, T, -1)
        x = torch.cat([self.wemb(words), c, feats], dim=-1)
        h, _ = self.lstm(self.drop(x))
        return self.out(self.drop(h))


# --- encoding ------------------------------------------------------------------
MAX_CHARS = 16


def encode(tokens, feats, wvocab, cvocab):
    words = torch.tensor([wvocab.get(word_key(t), 1) for t in tokens])
    chars = torch.zeros(len(tokens), MAX_CHARS, dtype=torch.long)
    for i, t in enumerate(tokens):
        for j, ch in enumerate(t[:MAX_CHARS]):
            chars[i, j] = cvocab.get(ch, 1)
    return words, chars, torch.tensor(feats, dtype=torch.float)


@lru_cache(maxsize=1)
def load():
    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    model = BiLSTMCRF(len(ckpt["wvocab"]), len(ckpt["cvocab"]), **ckpt.get("hparams", {}))
    model.load_state_dict(ckpt["state"])
    model.eval()
    return model, ckpt["wvocab"], ckpt["cvocab"]


def is_ready() -> bool:
    return MODEL_PATH.exists()


def tag_text(text: str):
    model, wv, cv = load()
    lines = text_to_lines(text)
    tokens = flatten(lines)
    if not tokens:
        return lines, []
    w, c, f = encode(tokens, shape_features(lines), wv, cv)
    with torch.no_grad():
        em = model.emissions(w.unsqueeze(0), c.unsqueeze(0), f.unsqueeze(0))[0]
        path, conf = model.crf.viterbi(em)
    tagged = [(t, TAGS[p], cf) for t, p, cf in zip(tokens, path, conf)]
    return lines, tagged


# --- tags -> receipt ---------------------------------------------------------------
def money(tok: str) -> int | None:
    m = rules.ANY_PRICE.search(tok)
    return rules.to_cents(m) if m else None


def number(tok: str) -> float | None:
    try:
        return float(tok.replace(",", "."))
    except ValueError:
        return None


def extract(text: str, today: date | None = None) -> dict:
    lines, tagged = tag_text(text)
    # split tagged stream back into lines
    tlines, cur = [], []
    for t in tagged:
        if t[0] == NL:
            tlines.append(cur)
            cur = []
        else:
            cur.append(t)

    store_toks = [t for t, tag, _ in tagged if tag.endswith("STORE")]
    store, store_conf = rules.find_store(" ".join(store_toks)) if store_toks else (None, 0.0)
    if not store:
        store, store_conf = rules.find_store(text)
    date_toks = [t for t, tag, _ in tagged if tag == "B-DATE"]
    date_str, date_conf = rules.find_date(" ".join(date_toks), today)
    if not date_str:
        date_str, date_conf = rules.find_date(text, today)

    items: list[dict] = []
    total, total_conf = None, 0.0
    pending_name, pending_qty = None, None
    for ln in tlines:
        name = " ".join(t for t, tag, _ in ln if tag.endswith("NAME"))
        name_conf = min([c for _, tag, c in ln if tag.endswith("NAME")] or [0.0])
        price = next(((money(t), c) for t, tag, c in ln if tag == "B-PRICE" and money(t) is not None), None)
        qty = next((number(t) for t, tag, _ in ln if tag == "B-QTY" and number(t)), None)
        unit = next((money(t) for t, tag, _ in ln if tag == "B-UNIT" and money(t) is not None), None)
        tot = next(((money(t), c) for t, tag, c in ln if tag == "B-TOTAL" and money(t) is not None), None)
        if tot and total is None:
            total, total_conf = tot
            continue
        if price and (name or pending_name):
            item = {
                "name": rules.clean_name(name) or pending_name or "?",
                "kind": "product", "quantity": 1.0, "unit_price_cents": None,
                "amount_cents": price[0], "category": None,
                "confidence": {"name": round(name_conf or 0.5, 2), "amount_cents": round(price[1], 2)},
            }
            if qty and unit is not None:
                item.update(quantity=qty, unit_price_cents=unit)
            elif pending_qty and rules.close(int(round(pending_qty[0] * pending_qty[1])), price[0]):
                item.update(quantity=pending_qty[0], unit_price_cents=pending_qty[1])
            items.append(item)
            pending_name, pending_qty = None, None
        elif qty and unit is not None:
            if items and rules.close(int(round(qty * unit)), items[-1]["amount_cents"]):
                items[-1].update(quantity=qty, unit_price_cents=unit)
            else:
                pending_qty = (qty, unit)
        elif name:
            pending_name = rules.clean_name(name)

    if total is None:
        total, total_conf = rules.find_total(text_to_plain(lines), None, items)

    for it in items:
        it["kind"] = rules.kind_of(it["name"], it["amount_cents"])
        if it["kind"] == "product":
            it["category"], it["confidence"]["category"] = categorize(it["name"], store)
    return {
        "store": store, "date": date_str, "items": items, "total_cents": total,
        "confidence": {"store": store_conf, "date": date_conf, "total_cents": round(total_conf, 2)},
    }


def text_to_plain(lines):
    return [" ".join(ln) for ln in lines]
