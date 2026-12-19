from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, AsyncIterator
from zoneinfo import ZoneInfo

import aiosqlite

from app import config

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS quick_translation_cache (
    hash TEXT PRIMARY KEY,
    source_lang TEXT NOT NULL,
    target_lang TEXT NOT NULL,
    mode TEXT NOT NULL,
    provider TEXT NOT NULL,
    response_json TEXT NOT NULL,
    created_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_quick_cache_created ON quick_translation_cache(created_at);

CREATE TABLE IF NOT EXISTS chunk_translation_cache (
    cache_key TEXT PRIMARY KEY,
    translated_text TEXT NOT NULL,
    model_id TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_chunk_cache_created ON chunk_translation_cache(created_at);

CREATE TABLE IF NOT EXISTS projects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    author TEXT,
    source_type TEXT NOT NULL,
    source_lang TEXT NOT NULL DEFAULT 'de',
    target_lang TEXT NOT NULL DEFAULT 'uk',
    genre TEXT NOT NULL DEFAULT 'nonfiction',
    style_prompt TEXT,
    model_profile TEXT NOT NULL DEFAULT 'default',
    status TEXT NOT NULL DEFAULT 'draft',
    source_file_path TEXT,
    external_ref TEXT,
    meta_json TEXT,
    warning_message TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_projects_external_ref
    ON projects(external_ref) WHERE external_ref IS NOT NULL;

CREATE TABLE IF NOT EXISTS chapters (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL,
    title_orig TEXT NOT NULL,
    title_trans TEXT,
    summary TEXT,
    source_fingerprint TEXT,
    enabled INTEGER NOT NULL DEFAULT 1,
    meta_json TEXT,
    status TEXT NOT NULL DEFAULT 'pending'
);
CREATE INDEX IF NOT EXISTS idx_chapters_project ON chapters(project_id, idx);
CREATE INDEX IF NOT EXISTS idx_chapters_fingerprint ON chapters(project_id, source_fingerprint);
CREATE INDEX IF NOT EXISTS idx_chapters_project_enabled ON chapters(project_id, enabled, idx);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    chapter_id INTEGER NOT NULL REFERENCES chapters(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL,
    source_text TEXT NOT NULL,
    structure_meta_json TEXT,
    draft_translation TEXT,
    final_translation TEXT,
    editor_note TEXT,
    qa_flags_json TEXT,
    tokens_in INTEGER DEFAULT 0,
    tokens_out INTEGER DEFAULT 0,
    duration_ms INTEGER DEFAULT 0,
    model_id TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    error_message TEXT,
    retry_count INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_chunks_project_status ON chunks(project_id, status, idx);
CREATE INDEX IF NOT EXISTS idx_chunks_project_queue ON chunks(project_id, status, chapter_id, idx);
CREATE INDEX IF NOT EXISTS idx_chunks_chapter ON chunks(chapter_id, idx);

CREATE TABLE IF NOT EXISTS glossary_terms (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    term_orig TEXT NOT NULL,
    term_trans TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'term',
    notes TEXT,
    locked INTEGER NOT NULL DEFAULT 0,
    first_chapter_idx INTEGER DEFAULT 0,
    UNIQUE(project_id, term_orig)
);

CREATE TABLE IF NOT EXISTS provider_endpoints (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,
    base_url TEXT,
    model TEXT,
    api_key_env TEXT,
    capabilities_json TEXT NOT NULL DEFAULT '[]',
    limits_json TEXT NOT NULL DEFAULT '{}',
    enabled INTEGER NOT NULL DEFAULT 1,
    is_local_gpu INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS routing_chains (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_tier TEXT NOT NULL,
    step_order INTEGER NOT NULL,
    provider_id TEXT NOT NULL REFERENCES provider_endpoints(id) ON DELETE CASCADE,
    model_override TEXT,
    params_json TEXT NOT NULL DEFAULT '{}',
    enabled INTEGER NOT NULL DEFAULT 1,
    UNIQUE(task_tier, step_order)
);
CREATE INDEX IF NOT EXISTS idx_routing_chains_tier ON routing_chains(task_tier, enabled, step_order);

CREATE TABLE IF NOT EXISTS llm_daily_usage (
    usage_date TEXT NOT NULL,
    model_id TEXT NOT NULL,
    requests_count INTEGER NOT NULL DEFAULT 0,
    tokens_in INTEGER NOT NULL DEFAULT 0,
    tokens_out INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (usage_date, model_id)
);

CREATE TABLE IF NOT EXISTS usage_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts INTEGER NOT NULL,
    task_tier TEXT NOT NULL,
    provider_id TEXT NOT NULL,
    model_id TEXT,
    cached INTEGER NOT NULL DEFAULT 0,
    fallback INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'ok',
    tokens_in INTEGER NOT NULL DEFAULT 0,
    tokens_out INTEGER NOT NULL DEFAULT 0,
    latency_ms INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_usage_events_ts ON usage_events(ts);

CREATE TABLE IF NOT EXISTS api_keys (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    key_prefix TEXT NOT NULL,
    key_hash TEXT NOT NULL UNIQUE,
    scopes_json TEXT NOT NULL DEFAULT '["translate"]',
    enabled INTEGER NOT NULL DEFAULT 1,
    last_used_at TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS app_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def pacific_today() -> str:
    try:
        tz = ZoneInfo("America/Los_Angeles")
    except Exception:
        tz = timezone(timedelta(hours=-8))
    return datetime.now(tz).strftime("%Y-%m-%d")


async def configure_connection(conn: aiosqlite.Connection) -> None:
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA journal_mode=WAL;")
    await conn.execute("PRAGMA synchronous=NORMAL;")
    await conn.execute("PRAGMA busy_timeout=10000;")
    await conn.execute("PRAGMA foreign_keys=ON;")


@asynccontextmanager
async def get_db() -> AsyncIterator[aiosqlite.Connection]:
    conn = await aiosqlite.connect(config.DB_PATH)
    try:
        await configure_connection(conn)
        yield conn
    finally:
        await conn.close()


async def init_db() -> None:
    import shutil

    for d in (config.DATA_DIR, config.UPLOAD_DIR, config.SOURCE_PDF_DIR, config.ASSETS_DIR, config.EXPORTS_DIR, config.DB_PATH.parent):
        d.mkdir(parents=True, exist_ok=True)
    # Clean orphaned temporary extraction directories from crashed uploads
    for tmp_dir in config.ASSETS_DIR.glob(".tmp_*"):
        if tmp_dir.is_dir():
            shutil.rmtree(tmp_dir, ignore_errors=True)
    async with get_db() as conn:
        await conn.executescript(SCHEMA_SQL)
        await conn.execute("UPDATE chunks SET status = 'pending' WHERE status = 'in_progress'")
        await conn.execute("UPDATE projects SET status = 'paused', updated_at = datetime('now') WHERE status = 'running'")
        await prune_caches(conn)
        await conn.commit()


async def check_db_health() -> bool:
    try:
        async with get_db() as conn:
            cur = await conn.execute("SELECT 1")
            row = await cur.fetchone()
            return row is not None
    except Exception:
        return False


async def get_app_setting(key: str, default: str = "") -> str:
    async with get_db() as conn:
        cur = await conn.execute("SELECT value FROM app_settings WHERE key = ?", (key,))
        row = await cur.fetchone()
        return str(row["value"]) if row else default


async def set_app_setting(key: str, value: str) -> None:
    async with get_db() as conn:
        await conn.execute(
            "INSERT INTO app_settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )
        await conn.commit()


_CACHE_PRUNE_INTERVAL = 50
_quick_cache_writes = 0
_chunk_cache_writes = 0


def _quick_ttl_cutoff_ms() -> int:
    return int((time.time() - config.QUICK_CACHE_TTL_DAYS * 86400) * 1000)


async def prune_quick_cache(conn: aiosqlite.Connection | None = None) -> int:
    """Remove expired entries and trim oldest entries beyond QUICK_CACHE_MAX_ENTRIES."""
    deleted = 0

    async def _run(db: aiosqlite.Connection) -> int:
        total_deleted = 0
        if config.QUICK_CACHE_TTL_DAYS > 0:
            cur = await db.execute(
                "DELETE FROM quick_translation_cache WHERE created_at < ?",
                (_quick_ttl_cutoff_ms(),),
            )
            total_deleted += int(cur.rowcount or 0)
        if config.QUICK_CACHE_MAX_ENTRIES > 0:
            cur = await db.execute(
                """
                DELETE FROM quick_translation_cache
                WHERE hash IN (
                    SELECT hash FROM quick_translation_cache
                    ORDER BY created_at DESC
                    LIMIT -1 OFFSET ?
                )
                """,
                (config.QUICK_CACHE_MAX_ENTRIES,),
            )
            total_deleted += int(cur.rowcount or 0)
        return total_deleted

    if conn is not None:
        return await _run(conn)
    async with get_db() as own_conn:
        deleted = await _run(own_conn)
        await own_conn.commit()
    return deleted


async def prune_chunk_cache(conn: aiosqlite.Connection | None = None) -> int:
    """Remove expired entries and trim oldest entries beyond CHUNK_CACHE_MAX_ENTRIES."""
    deleted = 0

    async def _run(db: aiosqlite.Connection) -> int:
        total_deleted = 0
        if config.CHUNK_CACHE_TTL_DAYS > 0:
            cur = await db.execute(
                "DELETE FROM chunk_translation_cache WHERE created_at < datetime('now', ?)",
                (f"-{config.CHUNK_CACHE_TTL_DAYS} days",),
            )
            total_deleted += int(cur.rowcount or 0)
        if config.CHUNK_CACHE_MAX_ENTRIES > 0:
            cur = await db.execute(
                """
                DELETE FROM chunk_translation_cache
                WHERE cache_key IN (
                    SELECT cache_key FROM chunk_translation_cache
                    ORDER BY created_at DESC
                    LIMIT -1 OFFSET ?
                )
                """,
                (config.CHUNK_CACHE_MAX_ENTRIES,),
            )
            total_deleted += int(cur.rowcount or 0)
        return total_deleted

    if conn is not None:
        return await _run(conn)
    async with get_db() as own_conn:
        deleted = await _run(own_conn)
        await own_conn.commit()
    return deleted


async def prune_caches(conn: aiosqlite.Connection | None = None) -> dict[str, int]:
    """Prune both quick and chunk translation caches according to configured retention limits."""
    q_del = await prune_quick_cache(conn)
    c_del = await prune_chunk_cache(conn)
    return {"deleted_quick": q_del, "deleted_chunk": c_del}


async def get_quick_cache(cache_hash: str) -> dict[str, Any] | None:
    now_ms = int(time.time() * 1000)
    async with get_db() as conn:
        cur = await conn.execute("SELECT response_json, created_at FROM quick_translation_cache WHERE hash = ?", (cache_hash,))
        row = await cur.fetchone()
        if not row:
            return None
        if config.QUICK_CACHE_TTL_DAYS > 0 and int(row["created_at"] or 0) < _quick_ttl_cutoff_ms():
            await conn.execute("DELETE FROM quick_translation_cache WHERE hash = ?", (cache_hash,))
            await conn.commit()
            return None
        try:
            parsed = json.loads(row["response_json"])
            if isinstance(parsed, dict):
                # Touch timestamp for LRU retention
                await conn.execute("UPDATE quick_translation_cache SET created_at = ? WHERE hash = ?", (now_ms, cache_hash))
                await conn.commit()
                parsed["cached"] = True
                return parsed
        except Exception:
            return None
        return None


async def set_quick_cache(
    cache_hash: str,
    source_lang: str,
    target_lang: str,
    mode: str,
    provider: str,
    response_dict: dict[str, Any],
) -> None:
    global _quick_cache_writes
    payload = json.dumps({**response_dict, "cached": False}, ensure_ascii=False)
    async with get_db() as conn:
        await conn.execute(
            """
            INSERT OR REPLACE INTO quick_translation_cache
            (hash, source_lang, target_lang, mode, provider, response_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (cache_hash, source_lang, target_lang, mode, provider, payload, int(time.time() * 1000)),
        )
        _quick_cache_writes += 1
        if _quick_cache_writes >= _CACHE_PRUNE_INTERVAL:
            _quick_cache_writes = 0
            await prune_quick_cache(conn)
        await conn.commit()


async def get_chunk_cache(cache_key: str, *, conn: aiosqlite.Connection | None = None) -> str | None:
    """Fetch cached chunk draft respecting TTL and refreshing LRU timestamp on hit."""

    async def _run(db: aiosqlite.Connection) -> tuple[str | None, bool]:
        cur = await db.execute(
            "SELECT translated_text, created_at FROM chunk_translation_cache WHERE cache_key = ?",
            (cache_key,),
        )
        row = await cur.fetchone()
        if not row:
            return None, False
        if config.CHUNK_CACHE_TTL_DAYS > 0:
            exp = await db.execute(
                "SELECT 1 FROM chunk_translation_cache WHERE cache_key = ? AND created_at < datetime('now', ?)",
                (cache_key, f"-{config.CHUNK_CACHE_TTL_DAYS} days"),
            )
            if await exp.fetchone():
                await db.execute("DELETE FROM chunk_translation_cache WHERE cache_key = ?", (cache_key,))
                return None, True
        text = str(row["translated_text"] or "").strip()
        if not text:
            return None, False
        await db.execute("UPDATE chunk_translation_cache SET created_at = datetime('now') WHERE cache_key = ?", (cache_key,))
        return str(row["translated_text"]), True

    if conn is not None:
        text, _ = await _run(conn)
        return text
    async with get_db() as own_conn:
        text, dirty = await _run(own_conn)
        if dirty:
            await own_conn.commit()
        return text


async def set_chunk_cache(
    cache_key: str,
    translated_text: str,
    model_id: str | None,
    *,
    conn: aiosqlite.Connection | None = None,
) -> None:
    """Store translated chunk draft with automatic periodic LRU/TTL pruning."""
    global _chunk_cache_writes

    async def _run(db: aiosqlite.Connection) -> None:
        global _chunk_cache_writes
        await db.execute(
            """
            INSERT OR REPLACE INTO chunk_translation_cache (cache_key, translated_text, model_id, created_at)
            VALUES (?, ?, ?, datetime('now'))
            """,
            (cache_key, translated_text, model_id),
        )
        _chunk_cache_writes += 1
        if _chunk_cache_writes >= _CACHE_PRUNE_INTERVAL:
            _chunk_cache_writes = 0
            await prune_chunk_cache(db)

    if conn is not None:
        await _run(conn)
        return
    async with get_db() as own_conn:
        await _run(own_conn)
        await own_conn.commit()


async def get_quick_cache_count() -> int:
    async with get_db() as conn:
        cur = await conn.execute("SELECT COUNT(*) AS cnt FROM quick_translation_cache")
        row = await cur.fetchone()
        return int(row["cnt"]) if row else 0


async def get_chunk_cache_count() -> int:
    async with get_db() as conn:
        cur = await conn.execute("SELECT COUNT(*) AS cnt FROM chunk_translation_cache")
        row = await cur.fetchone()
        return int(row["cnt"]) if row else 0


async def get_model_requests_today(model_id: str) -> int:
    day = pacific_today()
    async with get_db() as conn:
        cur = await conn.execute(
            "SELECT requests_count FROM llm_daily_usage WHERE usage_date = ? AND model_id = ?",
            (day, model_id),
        )
        row = await cur.fetchone()
        return int(row["requests_count"]) if row else 0


async def record_daily_usage(model_id: str, tokens_in: int, tokens_out: int) -> None:
    if not model_id:
        return
    day = pacific_today()
    async with get_db() as conn:
        await conn.execute(
            """
            INSERT INTO llm_daily_usage (usage_date, model_id, requests_count, tokens_in, tokens_out)
            VALUES (?, ?, 1, ?, ?)
            ON CONFLICT(usage_date, model_id) DO UPDATE SET
                requests_count = requests_count + 1,
                tokens_in = tokens_in + excluded.tokens_in,
                tokens_out = tokens_out + excluded.tokens_out
            """,
            (day, model_id, max(0, tokens_in), max(0, tokens_out)),
        )
        await conn.commit()


async def get_daily_usage(usage_date: str | None = None) -> dict[str, dict[str, int]]:
    day = usage_date or pacific_today()
    async with get_db() as conn:
        cur = await conn.execute(
            "SELECT model_id, requests_count, tokens_in, tokens_out FROM llm_daily_usage WHERE usage_date = ?",
            (day,),
        )
        rows = await cur.fetchall()
        return {
            str(r["model_id"]): {
                "requests": int(r["requests_count"]),
                "tokens_in": int(r["tokens_in"]),
                "tokens_out": int(r["tokens_out"]),
            }
            for r in rows
        }


async def record_usage_event(
    *,
    task_tier: str,
    provider_id: str,
    model_id: str | None = None,
    cached: bool = False,
    fallback: bool = False,
    status: str = "ok",
    tokens_in: int = 0,
    tokens_out: int = 0,
    latency_ms: int = 0,
) -> None:
    try:
        async with get_db() as conn:
            await conn.execute(
                """
                INSERT INTO usage_events
                (ts, task_tier, provider_id, model_id, cached, fallback, status, tokens_in, tokens_out, latency_ms)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(time.time() * 1000),
                    task_tier,
                    provider_id,
                    model_id,
                    1 if cached else 0,
                    1 if fallback else 0,
                    status,
                    max(0, tokens_in),
                    max(0, tokens_out),
                    max(0, latency_ms),
                ),
            )
            await conn.commit()
    except Exception:
        pass
