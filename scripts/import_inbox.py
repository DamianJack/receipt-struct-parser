import argparse
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from new_test_case import ROOT, SPLITS, add_case, existing_sources  # noqa: E402

INBOX = ROOT / "data" / "inbox"
DONE = INBOX / "_done"
IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".heic", ".webp", ".bmp"}
SETTLE_SECONDS = 2  # wait until a file is this old, so we never read a half-written file


def pending_images() -> list[Path]:
    files = [
        p for p in INBOX.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_TYPES and not p.relative_to(INBOX).parts[0].startswith("_")
    ]
    now = time.time()
    return sorted(p for p in files if now - p.stat().st_mtime > SETTLE_SECONDS)


def store_of(path: Path) -> str:
    """The subfolder name below the inbox, or '' for files directly in it."""
    relative = path.relative_to(INBOX)
    return relative.parts[0] if len(relative.parts) > 1 else ""


def move_to_done(path: Path) -> None:
    target_dir = DONE / store_of(path)
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / path.name
    if target.exists():  # same name used twice: keep both
        target = target_dir / f"{path.stem}_{int(time.time())}{path.suffix}"
    shutil.move(str(path), target)


def import_once(split: str) -> int:
    seen = existing_sources()
    imported = 0
    for path in pending_images():
        # The path below the inbox ("Aldi/1.jpeg"): phone exports often reuse
        # the same file name for different photos in different store folders.
        original = path.relative_to(INBOX).as_posix()
        meta = {"source": "own", "original_file": original, "store": store_of(path), "license": "own"}
        try:
            case = add_case(path, meta, seen, split)
        except Exception as e:  # e.g. an image Pillow cannot read; leave it in the inbox
            print(f"error, could not import {path.name}: {e}")
            continue
        move_to_done(path)
        imported += case is not None
    return imported


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=SPLITS, default="test")
    parser.add_argument("--watch", action="store_true", help="keep running and import new files")
    args = parser.parse_args()

    INBOX.mkdir(parents=True, exist_ok=True)
    if not args.watch:
        print(f"imported {import_once(args.split)} new receipt(s)")
        return

    print(f"watching {INBOX} (Ctrl+C to stop)")
    try:
        while True:
            import_once(args.split)
            time.sleep(2)
    except KeyboardInterrupt:
        print("stopped")


if __name__ == "__main__":
    main()
