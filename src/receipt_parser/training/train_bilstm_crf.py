"""Train the BiLSTM-CRF tagger on synthetic receipts.

    python -m receipt_parser.training.make_synthetic --n 5000
    python -m receipt_parser.training.train_bilstm_crf --epochs 6        # ~10 min on a laptop CPU

Saves models/bilstm_crf.pt and prints token-level F1 on a held-out synthetic split.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

import torch

from receipt_parser.paths import ROOT
from receipt_parser.models.bilstm_crf import (
    MODEL_PATH, NL, TAGS, BiLSTMCRF, encode, shape_features, word_key,
)


def load(path):
    data = []
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        lines = [[t for t, _ in ln] for ln in r["lines"]]
        tags = []
        for ln in r["lines"]:
            tags += [g for _, g in ln] + ["O"]
        data.append((lines, tags))
    return data


def batchify(examples, wv, cv):
    enc = []
    for lines, tags in examples:
        toks = [t for ln in lines for t in ln + [NL]]
        w, c, f = encode(toks, shape_features(lines), wv, cv)
        enc.append((w, c, f, torch.tensor([TAGS.index(t) for t in tags])))
    T = max(len(e[0]) for e in enc)
    B = len(enc)
    W = torch.zeros(B, T, dtype=torch.long)
    C = torch.zeros(B, T, enc[0][1].shape[1], dtype=torch.long)
    F = torch.zeros(B, T, enc[0][2].shape[1])
    Y = torch.zeros(B, T, dtype=torch.long)
    M = torch.zeros(B, T, dtype=torch.bool)
    for i, (w, c, f, y) in enumerate(enc):
        n = len(w)
        W[i, :n], C[i, :n], F[i, :n], Y[i, :n], M[i, :n] = w, c, f, y, True
    return W, C, F, Y, M


def token_f1(model, data, wv, cv):
    tp = Counter(); fp = Counter(); fn = Counter()
    model.eval()
    with torch.no_grad():
        for lines, tags in data:
            W, C, F, Y, M = batchify([(lines, tags)], wv, cv)
            path, _ = model.crf.viterbi(model.emissions(W, C, F)[0])
            for p, g in zip(path, Y[0].tolist()):
                if p == g and p:
                    tp[TAGS[p]] += 1
                else:
                    if p: fp[TAGS[p]] += 1
                    if g: fn[TAGS[g]] += 1
    model.train()
    out = {}
    for t in TAGS[1:]:
        p = tp[t] / max(1, tp[t] + fp[t]); r = tp[t] / max(1, tp[t] + fn[t])
        out[t] = round(2 * p * r / max(1e-9, p + r), 3)
    a = sum(tp.values()); p = a / max(1, a + sum(fp.values())); r = a / max(1, a + sum(fn.values()))
    out["micro"] = round(2 * p * r / max(1e-9, p + r), 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic/train.jsonl")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed); random.seed(args.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    data = load(ROOT / args.data)
    random.shuffle(data)
    n_val = max(50, len(data) // 20)
    val, train = data[:n_val], data[n_val:]

    wc = Counter(word_key(t) for lines, _ in train for ln in lines for t in ln)
    wv = {"<pad>": 0, "<unk>": 1, word_key(NL): 2}
    for w, n in wc.items():
        if n >= 2 and w not in wv:
            wv[w] = len(wv)
    cc = Counter(ch for lines, _ in train for ln in lines for t in ln for ch in t)
    cv = {"<pad>": 0, "<unk>": 1}
    for ch in cc:
        cv[ch] = len(cv)

    model = BiLSTMCRF(len(wv), len(cv))
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"train {len(train)}  val {len(val)}  vocab {len(wv)}  chars {len(cv)}  params {sum(p.numel() for p in model.parameters()):,}")
    for epoch in range(args.epochs):
        random.shuffle(train)
        t0, total = time.time(), 0.0
        for i in range(0, len(train), args.batch):
            W, C, F, Y, M = batchify(train[i:i + args.batch], wv, cv)
            # word dropout: unknown words at test time are common (OCR noise)
            W = W.masked_fill((torch.rand(W.shape) < 0.1) & (W > 2), 1)
            loss = model.crf.nll(model.emissions(W, C, F), Y, M)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += float(loss)
        f1 = token_f1(model, val[:200], wv, cv)
        print(f"epoch {epoch + 1}: loss {total / (len(train) / args.batch):.3f}  val micro-F1 {f1['micro']}  ({time.time() - t0:.0f}s)", flush=True)

    print("per-tag F1 (synthetic val):", token_f1(model, val, wv, cv))
    MODEL_PATH.parent.mkdir(exist_ok=True)
    torch.save({"state": model.state_dict(), "wvocab": wv, "cvocab": cv, "hparams": {}}, MODEL_PATH)
    print("saved", MODEL_PATH)


if __name__ == "__main__":
    main()
