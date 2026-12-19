from __future__ import annotations

import argparse
import shutil
import sqlite3
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.db import SCHEMA_SQL


def _table_exists(conn: sqlite3.Connection, schema_name: str, table_name: str) -> bool:
    cur = conn.execute(
        f"SELECT 1 FROM {schema_name}.sqlite_master WHERE type='table' AND name=?",
        (table_name,),
    )
    return cur.fetchone() is not None


def _table_columns(conn: sqlite3.Connection, schema_name: str, table_name: str) -> set[str]:
    cur = conn.execute(f"PRAGMA {schema_name}.table_info({table_name})")
    return {str(row[1]) for row in cur.fetchall()}


def _copy_tree_missing(src: Path, dst: Path, dry_run: bool) -> int:
    if not src.is_dir():
        return 0
    copied = 0
    for item in src.rglob("*"):
        if not item.is_file():
            continue
        rel = item.relative_to(src)
        target = dst / rel
        if target.exists():
            continue
        if not dry_run:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, target)
        copied += 1
    return copied


def migrate_v1_to_v2(
    *,
    target_db: Path,
    target_data_dir: Path,
    v1_cache_db: Path | None = None,
    studio_db: Path | None = None,
    studio_data_dir: Path | None = None,
    dry_run: bool = False,
) -> dict[str, int]:
    """Idempotently merge v1 cache.db, studio.db, and media files into v2 lingua_hub.db."""
    stats: dict[str, int] = {
        "quick_cache": 0,
        "chunk_cache": 0,
        "projects": 0,
        "chapters": 0,
        "chunks": 0,
        "glossary_terms": 0,
        "llm_daily_usage": 0,
        "app_settings": 0,
        "files_copied": 0,
    }
    if not dry_run:
        target_db.parent.mkdir(parents=True, exist_ok=True)
        target_data_dir.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(":memory:" if dry_run and not target_db.exists() else str(target_db))
    try:
        if not dry_run or not target_db.exists():
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.executescript(SCHEMA_SQL)
        conn.execute("PRAGMA foreign_keys=OFF;")

        if v1_cache_db and v1_cache_db.is_file():
            conn.execute("ATTACH DATABASE ? AS old_cache", (str(v1_cache_db),))
            if _table_exists(conn, "old_cache", "translation_cache"):
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO quick_translation_cache
                    (hash, source_lang, target_lang, mode, provider, response_json, created_at)
                    SELECT hash, source_lang, target_lang, mode, provider, response_json, created_at
                    FROM old_cache.translation_cache
                    """
                )
                stats["quick_cache"] = max(0, cur.rowcount)
            if dry_run:
                conn.rollback()
            else:
                conn.commit()
            conn.execute("DETACH DATABASE old_cache")

        if studio_db and studio_db.is_file():
            conn.execute("ATTACH DATABASE ? AS old_studio", (str(studio_db),))
            table_specs: list[tuple[str, str, list[str]]] = [
                (
                    "projects",
                    "projects",
                    [
                        "id", "title", "author", "source_type", "source_lang", "target_lang",
                        "genre", "style_prompt", "model_profile", "status", "source_file_path",
                        "external_ref", "meta_json", "warning_message", "created_at", "updated_at",
                    ],
                ),
                (
                    "chapters",
                    "chapters",
                    [
                        "id", "project_id", "idx", "title_orig", "title_trans", "summary",
                        "source_fingerprint", "enabled", "meta_json", "status",
                    ],
                ),
                (
                    "chunks",
                    "chunks",
                    [
                        "id", "project_id", "chapter_id", "idx", "source_text", "structure_meta_json",
                        "draft_translation", "final_translation", "editor_note", "qa_flags_json",
                        "tokens_in", "tokens_out", "duration_ms", "model_id", "status",
                        "error_message", "retry_count", "updated_at",
                    ],
                ),
                (
                    "glossary_terms",
                    "glossary_terms",
                    ["id", "project_id", "term_orig", "term_trans", "category", "notes", "locked", "first_chapter_idx"],
                ),
                (
                    "translation_cache",
                    "chunk_translation_cache",
                    ["cache_key", "translated_text", "model_id", "created_at"],
                ),
                (
                    "llm_daily_usage",
                    "llm_daily_usage",
                    ["usage_date", "model_id", "requests_count", "tokens_in", "tokens_out"],
                ),
                (
                    "app_settings",
                    "app_settings",
                    ["key", "value"],
                ),
            ]
            stat_key_map = {"translation_cache": "chunk_cache"}

            for src_tbl, dst_tbl, wanted_cols in table_specs:
                if not _table_exists(conn, "old_studio", src_tbl):
                    continue
                src_cols = _table_columns(conn, "old_studio", src_tbl)
                common = [c for c in wanted_cols if c in src_cols]
                if not common:
                    continue
                col_csv = ", ".join(common)
                cur = conn.execute(
                    f"INSERT OR IGNORE INTO {dst_tbl} ({col_csv}) SELECT {col_csv} FROM old_studio.{src_tbl}"
                )
                s_key = stat_key_map.get(src_tbl, dst_tbl)
                stats[s_key] = max(0, cur.rowcount)

            for tbl in ("projects", "chapters", "chunks", "glossary_terms"):
                max_id = conn.execute(f"SELECT COALESCE(MAX(id), 0) FROM {tbl}").fetchone()[0]
                if max_id > 0:
                    conn.execute("DELETE FROM sqlite_sequence WHERE name = ?", (tbl,))
                    conn.execute("INSERT INTO sqlite_sequence (name, seq) VALUES (?, ?)", (tbl, max_id))

            if dry_run:
                conn.rollback()
            else:
                conn.commit()
            conn.execute("DETACH DATABASE old_studio")

        if studio_data_dir and studio_data_dir.is_dir():
            for sub in ("uploads", "source_pdfs", "assets", "exports"):
                stats["files_copied"] += _copy_tree_missing(studio_data_dir / sub, target_data_dir / sub, dry_run)

        return stats
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Idempotent migrator from lingua-hub v1 + translation-studio to lingua-hub v2")
    parser.add_argument("--v1-cache-db", type=Path, default=None)
    parser.add_argument("--studio-db", type=Path, default=None)
    parser.add_argument("--studio-data-dir", type=Path, default=None)
    parser.add_argument("--target-db", type=Path, required=True)
    parser.add_argument("--target-data-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    result = migrate_v1_to_v2(
        target_db=args.target_db,
        target_data_dir=args.target_data_dir,
        v1_cache_db=args.v1_cache_db,
        studio_db=args.studio_db,
        studio_data_dir=args.studio_data_dir,
        dry_run=args.dry_run,
    )
    print(f"Migration {'(DRY RUN) ' if args.dry_run else ''}complete: {result}")


if __name__ == "__main__":
    main()
