"""SQLite storage for extracted receipts (stdlib sqlite3, one file).

The full ExtractResponse is stored as JSON; store/date/total and the items are
also stored in columns so monthly spending is one SQL query.
"""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

from receipt_parser.core.schemas import ExtractResponse

DB_PATH = os.environ.get("RECEIPTS_DB", "receipts.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS receipts (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  TEXT NOT NULL,
    status      TEXT NOT NULL,
    extractor   TEXT NOT NULL,
    store       TEXT,
    date        TEXT,
    total_cents INTEGER,
    response    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS items (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    receipt_id   INTEGER NOT NULL REFERENCES receipts(id) ON DELETE CASCADE,
    name         TEXT NOT NULL,
    kind         TEXT NOT NULL,
    amount_cents INTEGER NOT NULL,
    category     TEXT
);
"""


@contextmanager
def connect(path: str | None = None):
    conn = sqlite3.connect(path or DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init(path: str | None = None) -> None:
    with connect(path) as conn:
        conn.executescript(SCHEMA)


def _write_items(conn, receipt_id: int, resp: ExtractResponse) -> None:
    conn.execute("DELETE FROM items WHERE receipt_id = ?", (receipt_id,))
    if resp.data:
        conn.executemany(
            "INSERT INTO items (receipt_id, name, kind, amount_cents, category) VALUES (?,?,?,?,?)",
            [(receipt_id, i.name, i.kind, i.amount_cents, i.category) for i in resp.data.items],
        )


def save(resp: ExtractResponse, path: str | None = None) -> int:
    d = resp.data
    with connect(path) as conn:
        cur = conn.execute(
            "INSERT INTO receipts (created_at, status, extractor, store, date, total_cents, response)"
            " VALUES (?,?,?,?,?,?,?)",
            (
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                resp.status,
                resp.extractor,
                d.store if d else None,
                d.date.isoformat() if d and d.date else None,
                d.total_cents if d else None,
                resp.model_dump_json(),
            ),
        )
        rid = cur.lastrowid
        _write_items(conn, rid, resp)
        return rid


def update(receipt_id: int, resp: ExtractResponse, path: str | None = None) -> bool:
    d = resp.data
    with connect(path) as conn:
        cur = conn.execute(
            "UPDATE receipts SET status=?, store=?, date=?, total_cents=?, response=? WHERE id=?",
            (
                resp.status,
                d.store if d else None,
                d.date.isoformat() if d and d.date else None,
                d.total_cents if d else None,
                resp.model_dump_json(),
                receipt_id,
            ),
        )
        if not cur.rowcount:
            return False
        _write_items(conn, receipt_id, resp)
        return True


def get(receipt_id: int, path: str | None = None) -> dict | None:
    with connect(path) as conn:
        row = conn.execute("SELECT * FROM receipts WHERE id = ?", (receipt_id,)).fetchone()
    if not row:
        return None
    return {"id": row["id"], "created_at": row["created_at"], "response": json.loads(row["response"])}


def list_receipts(path: str | None = None) -> list[dict]:
    with connect(path) as conn:
        rows = conn.execute(
            "SELECT id, created_at, status, extractor, store, date, total_cents FROM receipts ORDER BY id DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def delete(receipt_id: int, path: str | None = None) -> bool:
    with connect(path) as conn:
        return conn.execute("DELETE FROM receipts WHERE id = ?", (receipt_id,)).rowcount > 0


def monthly_spending(path: str | None = None) -> list[dict]:
    """Per month (receipt date, else upload date): total and per-category sums.
    Discounts and deposits are their own buckets so the categories add up."""
    sql = """
    SELECT substr(COALESCE(r.date, r.created_at), 1, 7) AS month,
           CASE WHEN i.kind = 'product' THEN COALESCE(i.category, 'Sonstiges')
                WHEN i.kind = 'discount' THEN 'Rabatte'
                ELSE 'Pfand' END AS bucket,
           SUM(i.amount_cents) AS cents
    FROM items i JOIN receipts r ON r.id = i.receipt_id
    WHERE r.status != 'failed'
    GROUP BY month, bucket
    ORDER BY month
    """
    with connect(path) as conn:
        rows = conn.execute(sql).fetchall()
        counts = dict(conn.execute(
            "SELECT substr(COALESCE(date, created_at), 1, 7), COUNT(*) FROM receipts "
            "WHERE status != 'failed' GROUP BY 1"
        ).fetchall())
    months: dict[str, dict] = {}
    for r in rows:
        m = months.setdefault(r["month"], {"month": r["month"], "total_cents": 0, "receipts": counts.get(r["month"], 0), "by_category": {}})
        m["by_category"][r["bucket"]] = r["cents"]
        m["total_cents"] += r["cents"]
    return list(months.values())
