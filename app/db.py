"""
SQLite 存储层。

为什么用 SQLite 而不是 PostgreSQL：
  单机训练工作台的并发量极低（一人/一团队），SQLite + WAL 足够，
  零运维、零外部依赖、可直接打包携带数据集迁移。

约定：
  * 每线程一个连接（threading.local），避免跨线程复用导致 "SQLite objects created in a thread"；
  * isolation_level=None 走手动事务，写操作统一用 tx() 上下文；
  * 外键 ON DELETE CASCADE，删数据集/图片时标注自动清理。
"""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterable

from config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT    NOT NULL UNIQUE,
    description TEXT    NOT NULL DEFAULT '',
    created_at  TEXT    NOT NULL,
    updated_at  TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS classes (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id  INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    name        TEXT    NOT NULL,
    color       TEXT    NOT NULL DEFAULT '#0091ff',
    created_at  TEXT    NOT NULL,
    UNIQUE(dataset_id, name)
);

CREATE TABLE IF NOT EXISTS images (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id  INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    filename    TEXT    NOT NULL,
    rel_path    TEXT    NOT NULL,
    width       INTEGER NOT NULL,
    height      INTEGER NOT NULL,
    file_size   INTEGER NOT NULL DEFAULT 0,
    md5         TEXT    NOT NULL,
    split       TEXT    NOT NULL DEFAULT 'unassigned',
    status      TEXT    NOT NULL DEFAULT 'unlabeled',
    sort_index  INTEGER NOT NULL DEFAULT 0,
    imported_at TEXT    NOT NULL,
    UNIQUE(dataset_id, md5)
);

CREATE TABLE IF NOT EXISTS annotations (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id    INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    class_id    INTEGER NOT NULL REFERENCES classes(id) ON DELETE CASCADE,
    xc          REAL    NOT NULL,
    yc          REAL    NOT NULL,
    w           REAL    NOT NULL,
    h           REAL    NOT NULL,
    created_at  TEXT    NOT NULL,
    updated_at  TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id    INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    name          TEXT    NOT NULL,
    model         TEXT    NOT NULL,
    status        TEXT    NOT NULL DEFAULT 'pending',
    params        TEXT    NOT NULL DEFAULT '{}',
    progress      REAL    NOT NULL DEFAULT 0,
    current_epoch INTEGER NOT NULL DEFAULT 0,
    total_epochs  INTEGER NOT NULL DEFAULT 0,
    metrics       TEXT,
    best_map      REAL,
    log_path      TEXT,
    output_dir    TEXT,
    model_path    TEXT,
    pid           INTEGER,
    error         TEXT,
    created_at    TEXT    NOT NULL,
    started_at    TEXT,
    finished_at   TEXT
);

CREATE INDEX IF NOT EXISTS idx_images_dataset ON images(dataset_id, split, status);
CREATE INDEX IF NOT EXISTS idx_ann_image      ON annotations(image_id);
CREATE INDEX IF NOT EXISTS idx_ann_class      ON annotations(class_id);
CREATE INDEX IF NOT EXISTS idx_jobs_dataset   ON jobs(dataset_id, created_at DESC);

-- 模型运行（推理）记录：每次在平台上跑一次模型就落一条，便于回溯与下载
CREATE TABLE IF NOT EXISTS runs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id      INTEGER NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    kind        TEXT    NOT NULL,              -- images / upload / video
    label       TEXT    NOT NULL DEFAULT '',
    params      TEXT    NOT NULL DEFAULT '{}',
    summary     TEXT,
    out_dir     TEXT    NOT NULL,
    image_count INTEGER NOT NULL DEFAULT 0,
    det_count   INTEGER NOT NULL DEFAULT 0,
    created_at  TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_runs_job ON runs(job_id, created_at DESC);
"""

_local = threading.local()


def now_iso() -> str:
    """统一时间格式（本地时间，秒级），便于数据库排序与前端展示。"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def utc_iso() -> str:
    return datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")


def get_conn() -> sqlite3.Connection:
    conn = getattr(_local, "conn", None)
    if conn is None:
        conn = sqlite3.connect(
            settings.DB_PATH, timeout=30, isolation_level=None, check_same_thread=False
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA synchronous=NORMAL")
        _local.conn = conn
    return conn


@contextmanager
def tx():
    conn = get_conn()
    conn.execute("BEGIN")
    try:
        yield conn
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise


def init_db() -> None:
    conn = get_conn()
    conn.executescript(SCHEMA)


def query_all(sql: str, params: Iterable[Any] = ()) -> list[dict]:
    cur = get_conn().execute(sql, tuple(params))
    return [dict(r) for r in cur.fetchall()]


def query_one(sql: str, params: Iterable[Any] = ()) -> dict | None:
    cur = get_conn().execute(sql, tuple(params))
    row = cur.fetchone()
    return dict(row) if row else None


def scalar(sql: str, params: Iterable[Any] = (), default: Any = 0) -> Any:
    cur = get_conn().execute(sql, tuple(params))
    row = cur.fetchone()
    return row[0] if row and row[0] is not None else default


def insert(sql: str, params: Iterable[Any] = ()) -> int:
    cur = get_conn().execute(sql, tuple(params))
    return int(cur.lastrowid)


def update(sql: str, params: Iterable[Any] = ()) -> int:
    return get_conn().execute(sql, tuple(params)).rowcount


def dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


def loads(text: str | None, default: Any = None) -> Any:
    if not text:
        return default
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return default
