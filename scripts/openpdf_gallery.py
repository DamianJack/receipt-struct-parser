import json
import re
from pathlib import Path

import pymupdf
from huggingface_hub import snapshot_download
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "openpdf"
PDF_DIR = OUT / "pdf"
IMG_DIR = OUT / "img"
THUMB_DIR = OUT / "thumb"

REPO_ID = "prithivMLmods/Openpdf-MultiReceipt-1K"
RENDER_DPI = 200       # good enough for OCR
MAX_PAGES = 3          # longer PDFs are rarely single receipts; render the first 3
THUMB_WIDTH = 260


def receipt_id(pdf: Path) -> str:
    """'receipt (100).pdf' -> 'openpdf_0100'."""
    number = re.search(r"\((\d+)\)", pdf.name)
    return f"openpdf_{int(number.group(1)):04d}" if number else f"openpdf_{pdf.stem}"


def download() -> list[Path]:
    snapshot_download(
        REPO_ID,
        repo_type="dataset",
        allow_patterns=["datasets/*.pdf"],
        local_dir=OUT / "hf",
    )
    # Flatten into pdf/ so the rest of the script does not depend on the repo layout.
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    for pdf in (OUT / "hf" / "datasets").glob("*.pdf"):
        target = PDF_DIR / pdf.name
        if not target.exists():
            pdf.replace(target)
    return sorted(PDF_DIR.glob("*.pdf"), key=receipt_id)


def render(pdf: Path) -> dict:
    """Render one PDF; return its gallery entry (or an entry with an error)."""
    rid = receipt_id(pdf)
    img_path = IMG_DIR / f"{rid}.jpg"
    thumb_path = THUMB_DIR / f"{rid}.jpg"
    entry = {"id": rid, "file": pdf.name, "img": f"img/{rid}.jpg", "thumb": f"thumb/{rid}.jpg"}

    try:
        with pymupdf.open(pdf) as doc:
            entry["pages"] = doc.page_count
            if not img_path.exists():
                pages = []
                for page in list(doc)[:MAX_PAGES]:
                    pix = page.get_pixmap(dpi=RENDER_DPI)
                    pages.append(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
                # Stack the pages vertically into one tall image.
                width = max(p.width for p in pages)
                image = Image.new("RGB", (width, sum(p.height for p in pages)), "white")
                y = 0
                for p in pages:
                    image.paste(p, (0, y))
                    y += p.height
                image.save(img_path, quality=90)
        if not thumb_path.exists():
            with Image.open(img_path) as image:
                height = round(image.height * THUMB_WIDTH / image.width)
                image.resize((THUMB_WIDTH, height)).save(thumb_path, quality=80)
    except Exception as e:  # a broken PDF must not stop the whole run
        entry["error"] = str(e)
    return entry


GALLERY_HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Openpdf receipts: pick supermarket receipts</title>
<style>
  body { font-family: system-ui, sans-serif; margin: 0; background: #f4f4f4; }
  header { position: sticky; top: 0; background: #fff; padding: 10px 16px; border-bottom: 1px solid #ccc;
           display: flex; gap: 12px; align-items: center; flex-wrap: wrap; z-index: 1; }
  #count { font-weight: bold; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: 10px; padding: 16px; }
  .card { background: #fff; border: 3px solid transparent; border-radius: 6px; padding: 6px; cursor: pointer; }
  .card.selected { border-color: #1a7f37; background: #e6f4ea; }
  .card img { width: 100%; height: 320px; object-fit: cover; object-position: top; display: block; }
  .meta { display: flex; justify-content: space-between; font-size: 12px; margin-top: 4px; }
  .error { color: #b00; font-size: 12px; }
  .hidden { display: none; }
</style></head>
<body>
<header>
  <span>Click a card to select a <b>supermarket receipt</b>. Selection is saved in this browser.</span>
  <span id="count"></span>
  <label>Show <select id="filter">
    <option value="all">all</option><option value="selected">selected</option><option value="open">not selected</option>
  </select></label>
  <button id="export">Export selected list</button>
  <button id="clear">Clear selection</button>
</header>
<div class="grid" id="grid"></div>
<script>
const ITEMS = __ITEMS__;
const KEY = "openpdf-selection";
const selected = new Set(JSON.parse(localStorage.getItem(KEY) || "[]"));
const grid = document.getElementById("grid");

function save() {
  localStorage.setItem(KEY, JSON.stringify([...selected]));
  document.getElementById("count").textContent = `${selected.size} selected / ${ITEMS.length}`;
}

function applyFilter() {
  const mode = document.getElementById("filter").value;
  for (const card of grid.children) {
    const isSel = selected.has(card.dataset.id);
    card.classList.toggle("hidden", (mode === "selected" && !isSel) || (mode === "open" && isSel));
  }
}

for (const item of ITEMS) {
  const card = document.createElement("div");
  card.className = "card" + (selected.has(item.id) ? " selected" : "");
  card.dataset.id = item.id;
  card.innerHTML = item.error
    ? `<div class="error">${item.id}: ${item.error}</div>`
    : `<img loading="lazy" src="${item.thumb}" alt="${item.id}">
       <div class="meta"><span>${item.id} · ${item.pages}p</span>
       <a href="${item.img}" target="_blank" onclick="event.stopPropagation()">open full</a></div>`;
  card.addEventListener("click", () => {
    selected.has(item.id) ? selected.delete(item.id) : selected.add(item.id);
    card.classList.toggle("selected");
    save();
  });
  grid.appendChild(card);
}

document.getElementById("filter").addEventListener("change", applyFilter);
document.getElementById("clear").addEventListener("click", () => {
  if (!confirm("Clear the whole selection?")) return;
  selected.clear();
  for (const card of grid.children) card.classList.remove("selected");
  save(); applyFilter();
});
document.getElementById("export").addEventListener("click", () => {
  const ids = ITEMS.map(i => i.id).filter(id => selected.has(id));
  const blob = new Blob([ids.join("\\n") + "\\n"], { type: "text/plain" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "openpdf_selected.txt";
  a.click();
});
save();
</script>
</body></html>
"""


def write_gallery(entries: list[dict]) -> Path:
    page = GALLERY_HTML.replace("__ITEMS__", json.dumps(entries))
    path = OUT / "gallery.html"
    path.write_text(page, encoding="utf-8")
    (OUT / "index.json").write_text(json.dumps(entries, indent=1), encoding="utf-8")
    return path


def main() -> None:
    print("1/3 downloading PDFs ...")
    pdfs = download()
    print(f"    {len(pdfs)} PDFs in {PDF_DIR.relative_to(ROOT)}")

    print("2/3 rendering ...")
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    THUMB_DIR.mkdir(parents=True, exist_ok=True)
    entries = []
    for i, pdf in enumerate(pdfs, 1):
        entries.append(render(pdf))
        if i % 100 == 0:
            print(f"    {i}/{len(pdfs)}")
    failed = [e for e in entries if "error" in e]
    print(f"    rendered {len(entries) - len(failed)}, failed {len(failed)}")

    print("3/3 writing gallery ...")
    path = write_gallery(entries)
    print(f"    open {path}")


if __name__ == "__main__":
    main()
