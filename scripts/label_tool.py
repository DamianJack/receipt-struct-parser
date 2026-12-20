import argparse
import json
import re
import sys
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS.parent / "src"))

from check_gold import all_cases, check_case  # noqa: E402
from new_test_case import SPLITS, TEMPLATE  # noqa: E402

from receipt_parser.core.schemas import Category  # noqa: E402

PAGE = SCRIPTS / "label_tool.html"
CASE_ID = re.compile(r"^[rd]\d{3,}$")
CATEGORIES = list(Category.__args__)


def case_dir(split: str, case_id: str) -> Path | None:
    """The case folder, or None if split/id are not valid (no path tricks)."""
    if split not in SPLITS or not CASE_ID.match(case_id):
        return None
    path = SPLITS[split][0] / case_id
    return path if (path / "meta.json").exists() else None


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def case_summary(case: Path) -> dict:
    status, messages = check_case(case)
    meta = read_json(case / "meta.json")
    split = next(name for name, (folder, _) in SPLITS.items() if folder == case.parent)
    return {"id": case.name, "split": split, "status": status, "store": meta.get("store", "")}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # keep the console quiet
        pass

    def send_json(self, data, status=HTTPStatus.OK):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_error_json(self, message, status=HTTPStatus.BAD_REQUEST):
        self.send_json({"error": message}, status)

    def do_GET(self):
        parts = self.path.split("?")[0].strip("/").split("/")
        if parts == [""]:
            body = PAGE.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif parts == ["api", "cases"]:
            self.send_json({
                "cases": [case_summary(c) for c in all_cases()],
                "categories": CATEGORIES,
            })
        elif len(parts) == 4 and parts[:2] == ["api", "case"]:
            case = case_dir(parts[2], parts[3])
            if case is None:
                return self.send_error_json("unknown case", HTTPStatus.NOT_FOUND)
            status, messages = check_case(case)
            try:
                gold = read_json(case / "gold.json")
            except json.JSONDecodeError as e:
                gold, messages = None, [f"gold.json is not valid JSON: {e}"]
            self.send_json({
                "gold": gold,
                "unlabeled": gold == TEMPLATE,
                "meta": read_json(case / "meta.json"),
                "status": status,
                "messages": messages,
            })
        elif len(parts) == 3 and parts[0] == "img":
            case = case_dir(parts[1], parts[2])
            image = case / "input.jpg" if case else None
            if image is None or not image.exists():
                return self.send_error_json("no image", HTTPStatus.NOT_FOUND)
            body = image.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error_json("not found", HTTPStatus.NOT_FOUND)

    def do_POST(self):
        parts = self.path.strip("/").split("/")
        if not (len(parts) == 4 and parts[:2] == ["api", "case"]):
            return self.send_error_json("not found", HTTPStatus.NOT_FOUND)
        case = case_dir(parts[2], parts[3])
        if case is None:
            return self.send_error_json("unknown case", HTTPStatus.NOT_FOUND)
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            gold = body["gold"]
        except (ValueError, KeyError) as e:
            return self.send_error_json(f"bad request: {e}")

        write_json(case / "gold.json", gold)

        # Annotation bookkeeping lives in meta.json, not in the gold label.
        meta = read_json(case / "meta.json")
        if body.get("annotator"):
            meta["annotator"] = body["annotator"]
        if body.get("exclude"):
            meta["exclude"] = True
        else:
            meta.pop("exclude", None)
        if body.get("notes"):
            meta["notes"] = body["notes"]
        else:
            meta.pop("notes", None)
        write_json(case / "meta.json", meta)

        status, messages = check_case(case)
        self.send_json({"status": status, "messages": messages})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{args.port}"
    print(f"label tool running at {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopped")


if __name__ == "__main__":
    main()
