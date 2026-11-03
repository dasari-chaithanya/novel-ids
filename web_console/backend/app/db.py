import json
import sqlite3
from contextlib import closing
from .config import DB_PATH


def _c():
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    return c


def init():
    with closing(_c()) as c:
        c.execute("""CREATE TABLE IF NOT EXISTS scans(
            id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT DEFAULT CURRENT_TIMESTAMP,
            kind TEXT, name TEXT, model_id TEXT, n_rows INTEGER, n_attack INTEGER,
            calibrated INTEGER, summary TEXT, preview TEXT)""")
        c.commit()


def add(kind, name, model_id, n_rows, n_attack, calibrated, summary, preview) -> int:
    with closing(_c()) as c:
        cur = c.execute(
            "INSERT INTO scans(kind,name,model_id,n_rows,n_attack,calibrated,summary,preview) VALUES(?,?,?,?,?,?,?,?)",
            (kind, name, model_id, n_rows, n_attack, int(calibrated), json.dumps(summary), json.dumps(preview)))
        c.commit()
        return cur.lastrowid


def list_scans(limit=100):
    with closing(_c()) as c:
        rows = c.execute("SELECT id,ts,kind,name,model_id,n_rows,n_attack,calibrated,summary FROM scans ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [{**dict(r), "summary": json.loads(r["summary"])} for r in rows]


def get_scan(i):
    with closing(_c()) as c:
        r = c.execute("SELECT * FROM scans WHERE id=?", (i,)).fetchone()
    if not r:
        return None
    d = dict(r)
    d["summary"], d["preview"] = json.loads(d["summary"]), json.loads(d["preview"])
    return d


def delete_all():
    with closing(_c()) as c:
        c.execute("DELETE FROM scans")
        c.commit()
