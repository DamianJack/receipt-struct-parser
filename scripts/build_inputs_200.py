"""Build the 200-input test set for the "zero invalid outputs" check.

These inputs need no labels: the check is only that POST /extract returns a
valid response (the ExtractResponse schema) for every one of them, whatever
the quality of the input. So the set mixes normal and hard cases:

    117  real receipt photos      data/tests (97) + data/dev (20), referenced, not copied
     60  augmented photos         rotated, blurred, low resolution, dark, cropped,
                                  heavy JPEG compression (made from the real photos)
     15  typed receipt texts      synthetic German receipt texts (text input)
      8  edge cases               whitespace, gibberish, a non-receipt e-mail, a very
                                  long text, a blank image, a noise image, a tiny
                                  image and a corrupted file
    ---
    200

Output: data/inputs_200/manifest.jsonl (+ images/ and files for the new
inputs). The set is fixed by the seed, so it can be rebuilt exactly:

    python scripts/build_inputs_200.py
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from receipt_parser.training.make_synthetic import make_receipt  # noqa: E402

OUT = ROOT / "data" / "inputs_200"
SEED = 200
N_AUGMENTED = 60
N_TEXT = 15


def augment(img: Image.Image, kind: str, rng: random.Random) -> Image.Image:
    img = img.convert("L")
    if kind == "rotate":
        return img.rotate(rng.choice([-8, -5, -3, 3, 5, 8]), expand=True, fillcolor=255)
    if kind == "blur":
        return img.filter(ImageFilter.GaussianBlur(rng.uniform(1.0, 2.0)))
    if kind == "low_res":
        w, h = img.size
        s = rng.uniform(0.35, 0.5)
        return img.resize((int(w * s), int(h * s))).resize((w, h))
    if kind == "dark":
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.45, 0.65))
        return ImageEnhance.Contrast(img).enhance(rng.uniform(0.6, 0.8))
    if kind == "crop":
        w, h = img.size
        top, bottom = rng.uniform(0, 0.15), rng.uniform(0, 0.15)
        return img.crop((0, int(h * top), w, int(h * (1 - bottom))))
    if kind == "jpeg":
        return img                                     # quality is lowered on save
    raise ValueError(kind)


def main() -> None:
    rng = random.Random(SEED)
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    (OUT / "files").mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    # 1. real photos
    real = sorted((ROOT / "data").glob("tests/*/input.jpg")) + sorted((ROOT / "data").glob("dev/*/input.jpg"))
    for p in real:
        rows.append({"type": "image", "group": "real", "path": str(p.relative_to(ROOT)),
                     "note": p.parent.parent.name + "/" + p.parent.name})

    # 2. augmented photos
    kinds = ["rotate", "blur", "low_res", "dark", "crop", "jpeg"]
    for n, src in enumerate(rng.sample(real, N_AUGMENTED)):
        kind = kinds[n % len(kinds)]
        img = augment(Image.open(src), kind, rng)
        img.thumbnail((1100, 4000))                    # keep the repo small
        out = OUT / "images" / f"aug_{n:03d}_{kind}.jpg"
        img.save(out, quality=12 if kind == "jpeg" else 70)
        rows.append({"type": "image", "group": "augmented", "path": str(out.relative_to(ROOT)),
                     "note": f"{kind} of {src.parent.parent.name}/{src.parent.name}"})

    # 3. typed receipt texts (synthetic)
    for n in range(N_TEXT):
        r = make_receipt(rng, noise=rng.choice([0.0, 0.05]))
        text = "\n".join(" ".join(tok for tok, _ in line) for line in r["lines"])
        rows.append({"type": "text", "group": "text", "text": text, "note": f"synthetic {r['gold']['store']} receipt"})

    # 4. edge cases
    noise = (np.random.default_rng(SEED).random((600, 400)) * 255).astype("uint8")
    edge_files = {
        "blank.png": Image.new("L", (400, 800), 255),
        "noise.png": Image.fromarray(noise),
        "tiny.png": Image.new("L", (10, 10), 200),
    }
    for name, img in edge_files.items():
        img.save(OUT / "files" / name)
    (OUT / "files" / "corrupted.jpg").write_bytes(b"\xff\xd8\xff\xe0 this is not really a jpeg " * 20)
    edge = [
        {"type": "text", "text": "   ", "note": "whitespace only"},
        {"type": "text", "text": "asdf qwer 12,,3 ### ?? äöü ~~~", "note": "gibberish"},
        {"type": "text", "text": "Hallo zusammen,\nwir treffen uns morgen um 10 Uhr in der Bibliothek.\nViele Grüße",
         "note": "not a receipt (e-mail)"},
        {"type": "text", "text": ("BUTTER 1,99 A\n" * 3000) + "SUMME 5970,00", "note": "very long text (3000 lines)"},
        {"type": "image", "path": "data/inputs_200/files/blank.png", "note": "blank white image"},
        {"type": "image", "path": "data/inputs_200/files/noise.png", "note": "random noise image"},
        {"type": "image", "path": "data/inputs_200/files/tiny.png", "note": "10x10 image"},
        {"type": "image", "path": "data/inputs_200/files/corrupted.jpg", "note": "corrupted file"},
    ]
    for e in edge:
        rows.append({"group": "edge", **e})

    assert len(rows) == 200, len(rows)
    with (OUT / "manifest.jsonl").open("w") as f:
        for i, row in enumerate(rows, 1):
            f.write(json.dumps({"id": f"in{i:03d}", **row}, ensure_ascii=False) + "\n")
    groups = {g: sum(r["group"] == g for r in rows) for g in ("real", "augmented", "text", "edge")}
    print(f"wrote {len(rows)} inputs to {OUT.relative_to(ROOT)}/manifest.jsonl  {groups}")


if __name__ == "__main__":
    main()
