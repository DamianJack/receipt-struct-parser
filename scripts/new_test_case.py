import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

register_heif_opener()  # lets Pillow open .heic files

ROOT = Path(__file__).resolve().parents[1]
SPLITS = {"test": (ROOT / "data" / "tests", "r"), "dev": (ROOT / "data" / "dev", "d")}

TEMPLATE = {
    "store": "",
    "date": "YYYY-MM-DD",
    "items": [
        {
            "name": "",
            "kind": "product",
            "quantity": 1,
            "unit_price_cents": None,
            "amount_cents": 0,
            "category": "",
        }
    ],
    "total_cents": 0,
}


def existing_sources() -> set[tuple[str, str]]:
    """Keys of every case in the test and dev sets: (source, original file)
    and ("sha256", hash of the original file) when it was recorded."""
    seen = set()
    for folder, _ in SPLITS.values():
        for meta_file in folder.glob("*/meta.json"):
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            seen.add((meta["source"], meta["original_file"]))
            if "sha256" in meta:
                seen.add(("sha256", meta["sha256"]))
    return seen


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def next_case_dir(split: str) -> Path:
    folder, prefix = SPLITS[split]
    numbers = [int(p.name[1:]) for p in folder.glob(f"{prefix}*") if p.is_dir() and p.name[1:].isdigit()]
    return folder / f"{prefix}{max(numbers, default=0) + 1:03d}"


def load_clean_image(src: Path) -> Image.Image:
    """Load the photo without its metadata.

    Phone photos carry EXIF data, often including the GPS position, which must
    not end up in the repo. The EXIF rotation is applied first so the image
    stays upright; saving the returned image as JPEG then writes no metadata.
    HEIC (iPhone) photos are read via pillow-heif.
    Raises an error for files that are not readable images.
    """
    with Image.open(src) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def add_case(image: Path, meta: dict, seen: set, split: str = "test") -> Path | None:
    if not image.is_file():
        print(f"skip, not a file: {image}")
        return None
    meta = {**meta, "sha256": file_hash(image)}
    keys = {(meta["source"], meta["original_file"]), ("sha256", meta["sha256"])}
    if keys & seen:
        print(f"skip, already imported: {meta['original_file']}")
        return None
    clean = load_clean_image(image)  # fails before any folder is created
    case = next_case_dir(split)
    case.mkdir(parents=True)
    clean.save(case / "input.jpg", "JPEG", quality=92)
    (case / "gold.json").write_text(json.dumps(TEMPLATE, indent=2, ensure_ascii=False), encoding="utf-8")
    (case / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    seen.update(keys)
    print(f"{meta['original_file']} -> {case.relative_to(ROOT)}")
    return case


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photos", nargs="+", help="own receipt photos")
    parser.add_argument("--split", choices=SPLITS, default="test")
    parser.add_argument("--store", default="", help="store name, e.g. Lidl (optional)")
    args = parser.parse_args()

    seen = existing_sources()
    for photo in map(Path, args.photos):
        meta = {"source": "own", "original_file": photo.name, "store": args.store, "license": "own"}
        add_case(photo, meta, seen, args.split)


if __name__ == "__main__":
    main()
