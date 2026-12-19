from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path
from typing import Any

from app import config

DICTIONARY_TABLES_SQL = """
CREATE TABLE IF NOT EXISTS dict_sources (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    format TEXT NOT NULL,
    source_lang TEXT NOT NULL,
    target_lang TEXT NOT NULL,
    priority INTEGER NOT NULL DEFAULT 100,
    entries_count INTEGER NOT NULL DEFAULT 0,
    forms_count INTEGER NOT NULL DEFAULT 0,
    file_size_bytes INTEGER NOT NULL DEFAULT 0,
    notes TEXT,
    imported_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_dict_sources_pair ON dict_sources(source_lang, target_lang, priority);

CREATE TABLE IF NOT EXISTS dict_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id TEXT NOT NULL REFERENCES dict_sources(id) ON DELETE CASCADE,
    source_lang TEXT NOT NULL,
    target_lang TEXT NOT NULL,
    lemma TEXT NOT NULL,
    lemma_norm TEXT NOT NULL,
    pos TEXT,
    article TEXT,
    plural TEXT,
    translations_json TEXT NOT NULL,
    glosses_json TEXT,
    gloss_lang TEXT,
    grammar_note TEXT,
    ipa TEXT,
    enrichment_level INTEGER NOT NULL DEFAULT 1,
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_dict_entries_lookup ON dict_entries(source_lang, target_lang, lemma_norm);
CREATE INDEX IF NOT EXISTS idx_dict_entries_src ON dict_entries(source_id);

CREATE TABLE IF NOT EXISTS dict_forms (
    form_norm TEXT NOT NULL,
    source_lang TEXT NOT NULL,
    target_lang TEXT NOT NULL,
    entry_id INTEGER NOT NULL REFERENCES dict_entries(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_dict_forms_lookup ON dict_forms(source_lang, target_lang, form_norm);
CREATE INDEX IF NOT EXISTS idx_dict_forms_entry ON dict_forms(entry_id);

CREATE TABLE IF NOT EXISTS dict_batch_jobs (
    id TEXT PRIMARY KEY,
    source_lang TEXT NOT NULL,
    target_lang TEXT NOT NULL,
    name TEXT,
    total_items INTEGER NOT NULL DEFAULT 0,
    processed_items INTEGER NOT NULL DEFAULT 0,
    skipped_items INTEGER NOT NULL DEFAULT 0,
    failed_items INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'queued',
    cursor_offset INTEGER NOT NULL DEFAULT 0,
    items_json TEXT,
    error_message TEXT,
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS vocab_decks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    description TEXT,
    kind TEXT NOT NULL DEFAULT 'custom',
    source_lang TEXT NOT NULL,
    target_lang TEXT NOT NULL,
    is_default INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(name, source_lang, target_lang)
);
CREATE INDEX IF NOT EXISTS idx_vocab_decks_pair ON vocab_decks(source_lang, target_lang);

CREATE TABLE IF NOT EXISTS vocab_cards (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    deck_id INTEGER NOT NULL REFERENCES vocab_decks(id) ON DELETE CASCADE,
    word TEXT NOT NULL,
    normalized_word TEXT NOT NULL,
    lemma TEXT,
    article TEXT,
    plural TEXT,
    translation TEXT NOT NULL,
    grammar_note TEXT,
    explanation TEXT,
    context TEXT,
    examples_json TEXT,
    source_lang TEXT NOT NULL,
    target_lang TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'new',
    learning_step INTEGER NOT NULL DEFAULT 0,
    ease_factor REAL NOT NULL DEFAULT 2.5,
    interval_days REAL NOT NULL DEFAULT 0.0,
    repetitions INTEGER NOT NULL DEFAULT 0,
    lapses INTEGER NOT NULL DEFAULT 0,
    stability REAL NOT NULL DEFAULT 0.0,
    difficulty REAL NOT NULL DEFAULT 0.0,
    is_suspended INTEGER NOT NULL DEFAULT 0,
    next_review_at TEXT,
    last_reviewed_at TEXT,
    version INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(deck_id, normalized_word, target_lang)
);
CREATE INDEX IF NOT EXISTS idx_vocab_cards_deck_state ON vocab_cards(deck_id, state);
CREATE INDEX IF NOT EXISTS idx_vocab_cards_due ON vocab_cards(deck_id, is_suspended, next_review_at);
CREATE INDEX IF NOT EXISTS idx_vocab_cards_norm ON vocab_cards(source_lang, target_lang, normalized_word);

CREATE TABLE IF NOT EXISTS vocab_review_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    card_id INTEGER NOT NULL REFERENCES vocab_cards(id) ON DELETE CASCADE,
    grade TEXT NOT NULL,
    prev_state TEXT NOT NULL,
    new_state TEXT NOT NULL,
    prev_interval_days REAL NOT NULL DEFAULT 0.0,
    new_interval_days REAL NOT NULL DEFAULT 0.0,
    prev_ease_factor REAL NOT NULL DEFAULT 2.5,
    new_ease_factor REAL NOT NULL DEFAULT 2.5,
    prev_repetitions INTEGER NOT NULL DEFAULT 0,
    prev_learning_step INTEGER NOT NULL DEFAULT 0,
    prev_lapses INTEGER NOT NULL DEFAULT 0,
    prev_next_review_at TEXT,
    prev_last_reviewed_at TEXT,
    duration_ms INTEGER,
    reviewed_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_vocab_review_logs_card ON vocab_review_logs(card_id, reviewed_at);

CREATE TABLE IF NOT EXISTS vocab_settings (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    new_cards_per_day INTEGER NOT NULL DEFAULT 20,
    max_reviews_per_day INTEGER NOT NULL DEFAULT 200,
    learning_steps_json TEXT NOT NULL DEFAULT '[1, 10]',
    relearning_steps_json TEXT NOT NULL DEFAULT '[10]',
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""

_EDGE_PUNCT = " \t\r\n.,;:!?„“\"'«»`()[]{}<>—–-"
_DE_ARTICLES = ("der ", "die ", "das ", "ein ", "eine ", "einen ", "einem ", "einer ", "den ", "dem ", "des ")


def normalize_term(text: str) -> str:
    cleaned = " ".join(text.strip(_EDGE_PUNCT).split())
    return cleaned.casefold()


def open_dict_conn(db_path: Path | None = None, *, fast_import: bool = False) -> sqlite3.Connection:
    path = db_path or config.DICTIONARIES_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute("PRAGMA journal_mode=WAL;")
    if fast_import:
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        conn.execute("PRAGMA cache_size=-32000;")
    return conn


def ensure_dict_schema_sync(conn: sqlite3.Connection) -> None:
    """Create tables and run idempotent column migrations for v2+ dictionaries.db."""
    conn.executescript(DICTIONARY_TABLES_SQL)

    src_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(dict_sources)").fetchall()}
    if "priority" not in src_cols:
        conn.execute("ALTER TABLE dict_sources ADD COLUMN priority INTEGER NOT NULL DEFAULT 100")
        conn.execute("UPDATE dict_sources SET priority = 10 WHERE format = 'personal'")
        conn.execute("UPDATE dict_sources SET priority = 50 WHERE format IN ('stardict', 'dictcc_tsv', 'tsv', 'json')")
        conn.execute("UPDATE dict_sources SET priority = 80 WHERE format = 'kaikki_jsonl'")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_dict_sources_pair ON dict_sources(source_lang, target_lang, priority)")

    ent_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(dict_entries)").fetchall()}
    if "gloss_lang" not in ent_cols:
        conn.execute("ALTER TABLE dict_entries ADD COLUMN gloss_lang TEXT")
        # Clear untagged foreign-language Wiktionary glosses from prior Kaikki imports where target_lang != 'en'
        conn.execute(
            """
            UPDATE dict_entries
            SET glosses_json = NULL
            WHERE source_id LIKE 'kaikki-%' AND gloss_lang IS NULL AND target_lang != 'en'
            """
        )
    if "enrichment_level" not in ent_cols:
        conn.execute("ALTER TABLE dict_entries ADD COLUMN enrichment_level INTEGER NOT NULL DEFAULT 1")
    if "updated_at" not in ent_cols:
        conn.execute("ALTER TABLE dict_entries ADD COLUMN updated_at TEXT NOT NULL DEFAULT ''")
        conn.execute("UPDATE dict_entries SET updated_at = datetime('now') WHERE updated_at = ''")


def init_dictionary_db_sync(db_path: Path | None = None) -> None:
    config.DICTIONARIES_DIR.mkdir(parents=True, exist_ok=True)
    conn = open_dict_conn(db_path)
    try:
        ensure_dict_schema_sync(conn)
        conn.commit()
    finally:
        conn.close()


async def init_dictionary_db() -> None:
    await asyncio.to_thread(init_dictionary_db_sync)


def has_dictionary_sources_sync(db_path: Path | None = None) -> bool:
    path = db_path or config.DICTIONARIES_DB_PATH
    if not path.exists():
        return False
    try:
        conn = open_dict_conn(path)
        try:
            row = conn.execute("SELECT 1 FROM dict_sources LIMIT 1").fetchone()
            return row is not None
        finally:
            conn.close()
    except Exception:
        return False


async def has_dictionary_sources() -> bool:
    return await asyncio.to_thread(has_dictionary_sources_sync)


def list_dictionary_sources_sync(db_path: Path | None = None) -> list[dict[str, Any]]:
    path = db_path or config.DICTIONARIES_DB_PATH
    if not path.exists():
        return []
    conn = open_dict_conn(path)
    try:
        ensure_dict_schema_sync(conn)
        rows = conn.execute(
            """
            SELECT id, name, format, source_lang, target_lang, priority,
                   entries_count, forms_count, file_size_bytes, notes, imported_at
            FROM dict_sources
            ORDER BY priority ASC, source_lang, target_lang, imported_at DESC
            """
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


async def list_dictionary_sources() -> list[dict[str, Any]]:
    return await asyncio.to_thread(list_dictionary_sources_sync)


def get_dictionary_stats_sync(db_path: Path | None = None) -> dict[str, Any]:
    path = db_path or config.DICTIONARIES_DB_PATH
    sources = list_dictionary_sources_sync(path)
    personal_entries = sum(int(s.get("entries_count") or 0) for s in sources if s.get("format") == "personal")
    return {
        "sources_count": len(sources),
        "total_entries": sum(int(s.get("entries_count") or 0) for s in sources),
        "personal_entries": personal_entries,
        "total_forms": sum(int(s.get("forms_count") or 0) for s in sources),
        "db_size_bytes": path.stat().st_size if path.exists() else 0,
    }


async def get_dictionary_stats() -> dict[str, Any]:
    return await asyncio.to_thread(get_dictionary_stats_sync)


def delete_dictionary_source_sync(source_id: str, db_path: Path | None = None) -> bool:
    path = db_path or config.DICTIONARIES_DB_PATH
    if not path.exists():
        return False
    conn = open_dict_conn(path)
    try:
        ensure_dict_schema_sync(conn)
        cur = conn.execute("DELETE FROM dict_sources WHERE id = ?", (source_id,))
        conn.commit()
        return (cur.rowcount or 0) > 0
    finally:
        conn.close()


async def delete_dictionary_source(source_id: str) -> bool:
    return await asyncio.to_thread(delete_dictionary_source_sync, source_id)


def parse_translations_field(raw_json: str | None) -> list[dict[str, Any]]:
    """Parse either legacy list[str] or structured list[{text, source, contextual, seen_count}]."""
    if not raw_json:
        return []
    try:
        raw = json.loads(raw_json)
    except Exception:
        return []
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    for item in raw:
        if isinstance(item, str):
            t = item.strip()
            if t:
                out.append({"text": t, "source": "dict", "contextual": False, "seen_count": 1})
        elif isinstance(item, dict):
            t = str(item.get("text") or "").strip()
            if t:
                out.append(
                    {
                        "text": t,
                        "source": str(item.get("source") or "dict"),
                        "contextual": bool(item.get("contextual", False)),
                        "seen_count": int(item.get("seen_count") or 1),
                    }
                )
    return out


def _extract_candidates(cleaned: str, source_lang: str) -> list[str]:
    norm = normalize_term(cleaned)
    if not norm:
        return []
    candidates = [norm]
    if source_lang == "de":
        for art in _DE_ARTICLES:
            if norm.startswith(art) and len(norm) > len(art) + 1:
                candidates.append(norm[len(art) :].strip())
                break
    elif source_lang == "en":
        if norm.startswith("to ") and len(norm) > 4:
            candidates.append(norm[3:].strip())
        elif norm.startswith(("a ", "an ", "the ")):
            rest = norm.split(" ", 1)[1].strip()
            if rest:
                candidates.append(rest)
    return candidates


def lookup_word_sync(
    text: str,
    source_lang: str,
    target_lang: str,
    *,
    db_path: Path | None = None,
) -> dict[str, Any] | None:
    path = db_path or config.DICTIONARIES_DB_PATH
    if not path.exists():
        return None
    src = source_lang.strip().lower()
    tgt = target_lang.strip().lower()
    if not src or src == "auto" or not tgt or tgt == "auto" or src == tgt:
        return None

    cleaned = " ".join(text.strip(_EDGE_PUNCT).split())
    if not cleaned or len(cleaned) > 80 or "\n" in text:
        return None
    if len(cleaned.split()) > 4:
        return None

    candidates = _extract_candidates(cleaned, src)
    if not candidates:
        return None

    conn = open_dict_conn(path)
    try:
        rows: list[sqlite3.Row] = []
        matched_via_form = False
        for cand in candidates:
            rows = conn.execute(
                """
                SELECT e.*, s.name AS source_name, s.priority AS source_priority, s.format AS source_format
                FROM dict_entries e
                JOIN dict_sources s ON s.id = e.source_id
                WHERE e.source_lang = ? AND e.target_lang = ? AND e.lemma_norm = ?
                ORDER BY s.priority ASC, e.enrichment_level DESC,
                         CASE WHEN e.lemma = ? THEN 0 ELSE 1 END, e.id ASC
                LIMIT 10
                """,
                (src, tgt, cand, cleaned),
            ).fetchall()
            if rows:
                break

        if not rows:
            for cand in candidates:
                rows = conn.execute(
                    """
                    SELECT DISTINCT e.*, s.name AS source_name, s.priority AS source_priority, s.format AS source_format
                    FROM dict_forms f
                    JOIN dict_entries e ON e.id = f.entry_id
                    JOIN dict_sources s ON s.id = e.source_id
                    WHERE f.source_lang = ? AND f.target_lang = ? AND f.form_norm = ?
                    ORDER BY s.priority ASC, e.enrichment_level DESC, e.id ASC
                    LIMIT 10
                    """,
                    (src, tgt, cand),
                ).fetchall()
                if rows:
                    matched_via_form = True
                    break

        if not rows:
            return None

        base_translations: list[str] = []
        ctx_translations: list[str] = []
        seen_tr: set[str] = set()
        glosses: list[str] = []
        seen_gl: set[str] = set()
        pos_list: list[str] = []

        primary = rows[0]
        for r in rows:
            pos = str(r["pos"] or "").strip()
            if pos and pos not in pos_list:
                pos_list.append(pos)

            for tr_obj in parse_translations_field(r["translations_json"]):
                t_clean = tr_obj["text"]
                t_low = t_clean.casefold()
                if t_clean and t_low not in seen_tr:
                    seen_tr.add(t_low)
                    if tr_obj.get("contextual"):
                        ctx_translations.append(t_clean)
                    else:
                        base_translations.append(t_clean)

            # Prevent foreign-language Wiktionary glosses (e.g. German definitions in Ukrainian output)
            row_gloss_lang = str(r["gloss_lang"] or "").strip().lower() if "gloss_lang" in r.keys() else ""
            src_fmt = str(r["source_format"] or "").strip().lower()
            allow_gloss = (row_gloss_lang == tgt) or (not row_gloss_lang and src_fmt != "kaikki_jsonl")
            if allow_gloss:
                try:
                    gl_items = json.loads(r["glosses_json"] or "[]")
                except Exception:
                    gl_items = []
                for gl in gl_items:
                    g_clean = str(gl).strip()
                    if g_clean and g_clean not in seen_gl and len(glosses) < 4:
                        seen_gl.add(g_clean)
                        glosses.append(g_clean)

        translations = (base_translations + ctx_translations)[:8]
        if not translations:
            return None

        lemma = str(primary["lemma"])
        article = str(primary["article"] or "").strip() or None
        plural = str(primary["plural"] or "").strip() or None
        ipa = str(primary["ipa"] or "").strip() or None
        raw_note = str(primary["grammar_note"] or "").strip() or None

        note_parts: list[str] = []
        if pos_list:
            note_parts.append(", ".join(pos_list[:2]))
        if matched_via_form and lemma.casefold() != cleaned.casefold():
            note_parts.append(f"lemma: {lemma}")
        if ipa:
            note_parts.append(ipa)
        if raw_note and raw_note not in note_parts:
            note_parts.append(raw_note)

        return {
            "translation": "; ".join(translations[:5]),
            "translations": translations,
            "lemma": lemma,
            "article": article,
            "plural": plural,
            "grammar_note": " · ".join(note_parts) if note_parts else None,
            "explanation": " | ".join(glosses) if glosses else None,
            "source_id": str(primary["source_id"]),
            "source_name": str(primary["source_name"]),
            "enrichment_level": int(primary["enrichment_level"] or 1) if "enrichment_level" in primary.keys() else 1,
        }
    except sqlite3.OperationalError:
        return None
    finally:
        conn.close()


async def lookup_word(text: str, source_lang: str, target_lang: str) -> dict[str, Any] | None:
    return await asyncio.to_thread(lookup_word_sync, text, source_lang, target_lang)
