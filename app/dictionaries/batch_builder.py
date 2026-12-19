from __future__ import annotations

import asyncio
import json
import re
import uuid
from pathlib import Path
from typing import Any

from app import config
from app.core.router import chain_router
from app.core.vram import VramPriority
from app.dictionaries.personal import is_lexical_candidate, upsert_personal_entry_sync
from app.dictionaries.store import ensure_dict_schema_sync, normalize_term, open_dict_conn
from app.providers.base import (
    LlmMessage,
    LlmRequest,
    clean_article,
    clean_field,
    clean_plural,
    resolve_language_name,
    strip_thought_blocks,
)

_BATCH_TASKS: dict[str, asyncio.Task[None]] = {}
_STOP_FLAGS: dict[str, bool] = {}
_JSON_ARRAY_RE = re.compile(r"\[[\s\S]*\]")


def extract_wordlist_terms(raw_text: str, source_lang: str, target_lang: str) -> list[str]:
    """Parse unique lexical terms from a user frequency list (.txt / .tsv, 1st column)."""
    seen: set[str] = set()
    terms: list[str] = []
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        col0 = line.split("\t")[0].strip()
        # Skip numeric-only rank columns (if rank<TAB>word format, take 2nd col)
        if col0.isdigit() and "\t" in line:
            parts = line.split("\t")
            col0 = parts[1].strip() if len(parts) > 1 else ""
        norm = normalize_term(col0)
        if not norm or norm in seen or not is_lexical_candidate(col0, source_lang, target_lang):
            continue
        seen.add(norm)
        terms.append(col0)
    return terms


def _filter_already_enriched(terms: list[str], src: str, tgt: str, db_path: Path | None = None) -> tuple[list[str], int]:
    """Skip terms that already exist with enrichment_level >= 2 in dictionaries.db."""
    path = db_path or config.DICTIONARIES_DB_PATH
    if not path.exists() or not terms:
        return terms, 0
    conn = open_dict_conn(path)
    try:
        ensure_dict_schema_sync(conn)
        norms = [normalize_term(t) for t in terms]
        known: set[str] = set()
        for i in range(0, len(norms), 400):
            chunk = norms[i : i + 400]
            ph = ",".join("?" * len(chunk))
            rows = conn.execute(
                f"""
                SELECT lemma_norm FROM dict_entries
                WHERE source_lang = ? AND target_lang = ? AND enrichment_level >= 2 AND lemma_norm IN ({ph})
                """,
                (src, tgt, *chunk),
            ).fetchall()
            known.update(str(r["lemma_norm"]) for r in rows)
        pending = [t for t in terms if normalize_term(t) not in known]
        return pending, len(terms) - len(pending)
    finally:
        conn.close()


def _parse_batch_array(raw: str) -> list[dict[str, Any]]:
    cleaned = strip_thought_blocks(raw)
    m = _JSON_ARRAY_RE.search(cleaned)
    candidate = m.group(0) if m else cleaned
    try:
        data = json.loads(candidate)
        return [item for item in data if isinstance(item, dict)] if isinstance(data, list) else []
    except Exception:
        return []


def _build_batch_messages(batch_terms: list[str], source_lang: str, target_lang: str) -> list[LlmMessage]:
    src_name = resolve_language_name(source_lang)
    tgt_name = resolve_language_name(target_lang)
    is_de = source_lang.strip().lower() == "de"
    article_rule = '"der"|"die"|"das" for nouns only, else null' if is_de else "null"
    sys_prompt = "\n".join(
        [
            f"You are an expert {src_name}-to-{tgt_name} lexicographer.",
            f"All translations, grammar_note, and explanation values MUST be written strictly in {tgt_name}.",
            "Return ONLY a valid JSON array (no markdown outside JSON) with one object per input word:",
            '[{"input":"...","lemma":"...","pos":"noun|verb|adj|adv|phrase","article":'
            + article_rule
            + ',"plural":"...|null","translation":"short comma/semicolon meanings","grammar_note":"...|null","explanation":"...|null"}]',
        ]
    )
    user_msg = json.dumps(batch_terms, ensure_ascii=False)
    return [LlmMessage(role="system", content=sys_prompt), LlmMessage(role="user", content=user_msg)]


def list_batch_jobs_sync(db_path: Path | None = None) -> list[dict[str, Any]]:
    path = db_path or config.DICTIONARIES_DB_PATH
    if not path.exists():
        return []
    conn = open_dict_conn(path)
    try:
        ensure_dict_schema_sync(conn)
        rows = conn.execute(
            """
            SELECT id, source_lang, target_lang, name, total_items, processed_items,
                   skipped_items, failed_items, status, cursor_offset, error_message, updated_at
            FROM dict_batch_jobs
            ORDER BY updated_at DESC
            LIMIT 20
            """
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


async def list_batch_jobs() -> list[dict[str, Any]]:
    return await asyncio.to_thread(list_batch_jobs_sync)


async def _run_batch_job(job_id: str, *, batch_size: int = 20, task_tier: str = "book_pass2") -> None:
    def _load_job() -> dict[str, Any] | None:
        conn = open_dict_conn()
        try:
            ensure_dict_schema_sync(conn)
            r = conn.execute("SELECT * FROM dict_batch_jobs WHERE id = ?", (job_id,)).fetchone()
            return dict(r) if r else None
        finally:
            conn.close()

    def _update_job(status: str, processed: int, failed: int, cursor: int, err: str | None = None) -> None:
        conn = open_dict_conn()
        try:
            conn.execute(
                """
                UPDATE dict_batch_jobs
                SET status = ?, processed_items = ?, failed_items = ?, cursor_offset = ?,
                    error_message = ?, updated_at = datetime('now')
                WHERE id = ?
                """,
                (status, processed, failed, cursor, err, job_id),
            )
            conn.commit()
        finally:
            conn.close()

    job = await asyncio.to_thread(_load_job)
    if not job:
        return

    src = str(job["source_lang"])
    tgt = str(job["target_lang"])
    is_de = src == "de"
    items: list[str] = json.loads(job["items_json"] or "[]")
    cursor = int(job["cursor_offset"] or 0)
    processed = int(job["processed_items"] or 0)
    failed = int(job["failed_items"] or 0)

    await asyncio.to_thread(_update_job, "running", processed, failed, cursor, None)

    try:
        while cursor < len(items):
            if _STOP_FLAGS.get(job_id):
                await asyncio.to_thread(_update_job, "paused", processed, failed, cursor, None)
                return

            chunk = items[cursor : cursor + batch_size]
            msgs = _build_batch_messages(chunk, src, tgt)
            resp = await chain_router.complete_chain(
                task_tier,
                LlmRequest(messages=msgs, temperature=0.1, max_tokens=2048, priority=VramPriority.P2, reasoning_effort="none"),
                required_capability="translate",
            )
            parsed = _parse_batch_array(resp.content)
            by_in = {normalize_term(str(obj.get("input") or obj.get("lemma") or "")): obj for obj in parsed}

            for raw_term in chunk:
                obj = by_in.get(normalize_term(raw_term))
                tr = clean_field((obj or {}).get("translation")) if obj else None
                if not tr:
                    failed += 1
                    continue
                upsert_personal_entry_sync(
                    input_text=raw_term,
                    source_lang=src,
                    target_lang=tgt,
                    translation=tr,
                    provider=f"batch:{resp.model}",
                    lemma=clean_field(obj.get("lemma")) if obj else None,
                    pos=clean_field(obj.get("pos")) if obj else None,
                    article=clean_article(obj.get("article")) if (obj and is_de) else None,
                    plural=clean_plural(obj.get("plural"), is_de) if obj else None,
                    grammar_note=clean_field(obj.get("grammar_note")) if obj else None,
                    explanation=clean_field(obj.get("explanation")) if obj else None,
                    enrichment_level=2,
                    has_context=False,
                )
                processed += 1

            cursor += len(chunk)
            await asyncio.to_thread(_update_job, "running", processed, failed, cursor, None)
            await asyncio.sleep(0.25)

        await asyncio.to_thread(_update_job, "done", processed, failed, cursor, None)
    except Exception as exc:
        await asyncio.to_thread(_update_job, "error", processed, failed, cursor, str(exc)[:300])
    finally:
        _BATCH_TASKS.pop(job_id, None)
        _STOP_FLAGS.pop(job_id, None)


async def start_batch_job(
    *,
    raw_wordlist: str,
    source_lang: str,
    target_lang: str,
    name: str | None = None,
    batch_size: int = 20,
    task_tier: str = "book_pass2",
) -> dict[str, Any]:
    src = source_lang.strip().lower()
    tgt = target_lang.strip().lower()
    terms = extract_wordlist_terms(raw_wordlist, src, tgt)
    pending, skipped = await asyncio.to_thread(_filter_already_enriched, terms, src, tgt)
    job_id = uuid.uuid4().hex[:12]

    def _insert() -> None:
        conn = open_dict_conn()
        try:
            ensure_dict_schema_sync(conn)
            conn.execute(
                """
                INSERT INTO dict_batch_jobs
                (id, source_lang, target_lang, name, total_items, processed_items, skipped_items, status, cursor_offset, items_json)
                VALUES (?, ?, ?, ?, ?, 0, ?, ?, 0, ?)
                """,
                (
                    job_id,
                    src,
                    tgt,
                    (name or f"Batch {src}->{tgt}").strip()[:120],
                    len(pending),
                    skipped,
                    "done" if not pending else "queued",
                    json.dumps(pending, ensure_ascii=False),
                ),
            )
            conn.commit()
        finally:
            conn.close()

    await asyncio.to_thread(_insert)
    if pending:
        _STOP_FLAGS[job_id] = False
        _BATCH_TASKS[job_id] = asyncio.create_task(_run_batch_job(job_id, batch_size=batch_size, task_tier=task_tier))
    return {
        "job_id": job_id,
        "total_terms": len(terms),
        "pending_items": len(pending),
        "skipped_existing": skipped,
        "status": "done" if not pending else "queued",
    }


def pause_batch_job(job_id: str) -> bool:
    if job_id in _BATCH_TASKS:
        _STOP_FLAGS[job_id] = True
        return True
    return False


async def resume_batch_job(job_id: str, *, batch_size: int = 20, task_tier: str = "book_pass2") -> bool:
    def _exists() -> bool:
        conn = open_dict_conn()
        try:
            ensure_dict_schema_sync(conn)
            r = conn.execute("SELECT status, cursor_offset, total_items FROM dict_batch_jobs WHERE id = ?", (job_id,)).fetchone()
            return bool(r and r["status"] in ("paused", "error", "queued") and int(r["cursor_offset"]) < int(r["total_items"]))
        finally:
            conn.close()

    if not await asyncio.to_thread(_exists):
        return False
    if job_id not in _BATCH_TASKS:
        _STOP_FLAGS[job_id] = False
        _BATCH_TASKS[job_id] = asyncio.create_task(_run_batch_job(job_id, batch_size=batch_size, task_tier=task_tier))
    return True
