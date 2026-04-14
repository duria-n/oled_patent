"""
db.py — 数据库层
=================
用户认证数据库 (users.db) + 分析历史数据库 (history.db)
"""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

_WEB_DIR = Path(__file__).resolve().parent
_USERS_DB = _WEB_DIR / "users.db"
_HISTORY_DB = _WEB_DIR / "history.db"


# ── 连接 ──

def users_conn():
    conn = sqlite3.connect(_USERS_DB)
    conn.row_factory = sqlite3.Row
    return conn


def history_conn():
    conn = sqlite3.connect(_HISTORY_DB)
    conn.row_factory = sqlite3.Row
    return conn


# ── 初始化 ──

def init_users_db():
    _USERS_DB.parent.mkdir(parents=True, exist_ok=True)
    with users_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                is_admin INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'pending',
                created_at TEXT NOT NULL
            )
        """)
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(users)").fetchall()}
        if "status" not in cols:
            conn.execute("ALTER TABLE users ADD COLUMN status TEXT NOT NULL DEFAULT 'approved'")
        conn.execute("UPDATE users SET status='approved' WHERE status IS NULL OR status=''")


def init_history_db():
    _HISTORY_DB.parent.mkdir(parents=True, exist_ok=True)
    with history_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS history_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                input_mode TEXT NOT NULL,
                input_payload TEXT NOT NULL,
                result_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)


def init_all():
    init_users_db()
    init_history_db()


# ── 用户操作 ──

def get_user_by_id(uid: int):
    with users_conn() as conn:
        row = conn.execute(
            "SELECT id, username, is_admin, status FROM users WHERE id=?", (uid,)
        ).fetchone()
    if not row:
        return None
    return {"id": row["id"], "username": row["username"],
            "is_admin": bool(row["is_admin"]), "status": row["status"]}


def get_user_by_username(username: str):
    with users_conn() as conn:
        return conn.execute(
            "SELECT id, username, password_hash, is_admin, status FROM users WHERE username=?",
            (username,)
        ).fetchone()


def create_user(username: str, password_hash: str, is_admin: bool = False, status: str = "pending") -> int:
    now = datetime.now(timezone.utc).isoformat()
    with users_conn() as conn:
        cur = conn.execute(
            "INSERT INTO users(username, password_hash, is_admin, status, created_at) VALUES(?,?,?,?,?)",
            (username, password_hash, 1 if is_admin else 0, status, now),
        )
        return int(cur.lastrowid)


def count_users() -> int:
    with users_conn() as conn:
        return conn.execute("SELECT COUNT(*) AS c FROM users").fetchone()["c"]


def count_admins() -> int:
    with users_conn() as conn:
        return conn.execute("SELECT COUNT(*) AS c FROM users WHERE is_admin=1").fetchone()["c"]


def list_users():
    with users_conn() as conn:
        rows = conn.execute(
            "SELECT id, username, is_admin, status, created_at FROM users ORDER BY id ASC"
        ).fetchall()
    return [{"id": r["id"], "username": r["username"], "is_admin": bool(r["is_admin"]),
             "status": r["status"], "created_at": r["created_at"]} for r in rows]


def approve_user(uid: int):
    with users_conn() as conn:
        conn.execute("UPDATE users SET status='approved' WHERE id=?", (uid,))


def set_user_admin(uid: int, is_admin: bool):
    with users_conn() as conn:
        conn.execute("UPDATE users SET is_admin=? WHERE id=?", (1 if is_admin else 0, uid))


def delete_user(uid: int):
    with users_conn() as conn:
        conn.execute("DELETE FROM users WHERE id=?", (uid,))
    with history_conn() as hconn:
        hconn.execute("DELETE FROM history_records WHERE user_id=?", (uid,))


# ── 历史记录操作 ──

def insert_history(user_id: int, title: str, input_mode: str,
                   input_payload: dict, results: list) -> int:
    now = datetime.now(timezone.utc).isoformat()
    payload_text = json.dumps(input_payload or {}, ensure_ascii=False)
    result_text = json.dumps(results or [], ensure_ascii=False)
    with history_conn() as conn:
        cur = conn.execute(
            "INSERT INTO history_records(user_id, title, input_mode, input_payload, result_json, created_at, updated_at) VALUES(?,?,?,?,?,?,?)",
            (user_id, title, input_mode, payload_text, result_text, now, now),
        )
        return int(cur.lastrowid)


def _parse_history_stats(result_json_text: str) -> dict:
    case_count = 0
    dedup_duplicate_count = 0

    try:
        results = json.loads(result_json_text or "[]")
    except Exception:
        results = []

    if not isinstance(results, list):
        return {"case_count": 0, "dedup_duplicate_count": 0}

    for c in results:
        if not isinstance(c, dict):
            continue
        case_count += 1
        meta = c.get("meta", {}) or {}
        dedup = meta.get("dedup", {}) or {}
        try:
            dup = int(dedup.get("duplicate_count", 0) or 0)
        except (TypeError, ValueError):
            dup = 0
        if dup > 0:
            dedup_duplicate_count += dup

    return {"case_count": case_count, "dedup_duplicate_count": dedup_duplicate_count}


def list_history(user_id: int) -> list:
    with history_conn() as conn:
        rows = conn.execute(
            "SELECT id, title, input_mode, result_json, created_at, updated_at FROM history_records WHERE user_id=? ORDER BY id DESC",
            (user_id,),
        ).fetchall()
    out = []
    for r in rows:
        stats = _parse_history_stats(r["result_json"])
        out.append({
            "id": r["id"],
            "title": r["title"],
            "input_mode": r["input_mode"],
            "created_at": r["created_at"],
            "updated_at": r["updated_at"],
            "case_count": stats["case_count"],
            "dedup_duplicate_count": stats["dedup_duplicate_count"],
        })
    return out


def get_history(user_id: int, record_id: int):
    with history_conn() as conn:
        return conn.execute(
            "SELECT id, user_id, title, input_mode, input_payload, result_json, created_at, updated_at FROM history_records WHERE id=? AND user_id=?",
            (record_id, user_id),
        ).fetchone()


def rename_history(user_id: int, record_id: int, title: str) -> bool:
    now = datetime.now(timezone.utc).isoformat()
    with history_conn() as conn:
        cur = conn.execute(
            "UPDATE history_records SET title=?, updated_at=? WHERE id=? AND user_id=?",
            (title, now, record_id, user_id),
        )
    return cur.rowcount > 0


def delete_history(user_id: int, record_id: int) -> bool:
    with history_conn() as conn:
        cur = conn.execute("DELETE FROM history_records WHERE id=? AND user_id=?", (record_id, user_id))
    return cur.rowcount > 0


def next_history_seq(user_id: int, day_key: str) -> int:
    with history_conn() as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS c FROM history_records WHERE user_id=? AND substr(created_at,1,10)=?",
            (user_id, day_key),
        ).fetchone()
    return int((row or {"c": 0})["c"]) + 1


def make_history_title(user_id: int, input_mode: str, day_key: str) -> str:
    seq = next_history_seq(user_id, day_key)
    mode_map = {"single": "单分子", "batch_text": "批量文本", "batch_file": "批量文件"}
    return f"{day_key} · {mode_map.get(input_mode, '分析')} #{seq:02d}"
