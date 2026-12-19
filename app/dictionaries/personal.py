from __future__ import annotations

import asyncio
import csv
import io
import json
import re
from pathlib import Path
from typing import Any

from app import config
from app.dictionaries.store import (
    ensure_dict_schema_sync,
    normalize_term,
    open_dict_conn,
    parse_translations_field,
)
from app.providers.base import resolve_language_name

_SENTENCE_PUNCT_RE = re.compile(r"[.!?;:\n\r。！？]")
_URL_EMAIL_RE = re.compile(r"(https?://|www\.|\S+@\S+\.\S+)", re.IGNORECASE)
_LEADING_ARTICLES = (
    "der", "die", "das", "ein", "eine", "einen", "einem", "einer", "den", "dem", "des",
    "a", "an", "the", "to", "le", "la", "les", "un", "une", "el", "los", "las", "il", "lo",
)
_CJK_LANGS = {"zh", "ja", "ko"}


def _count_cjk_chars(s: str) -> int:
    return sum(1 for ch in s if "\u3040" <= ch <= "\u9fff" or "\uac00" <= ch <= "\ud7af")


def is_lexical_candidate(text: str, source_lang: str, target_lang: str) -> bool:
    """Strict language-agnostic filter: allow words & short collocations, reject sentences/paragraphs."""
    src = (source_lang or "").strip().lower()
    tgt = (target_lang or "").strip().lower()
    if not src or not tgt or src == "auto" or tgt == "auto" or src == tgt:
        return False

    cleaned = " ".join((text or "").strip().split())
    if not cleaned or len(cleaned) > 64:
        return False
    if _SENTENCE_PUNCT_RE.search(cleaned):
        return False
    if _URL_EMAIL_RE.search(cleaned):
        return False

    norm = normalize_term(cleaned)
    if not norm or len(norm) < 2:
        return False

    non_space = [c for c in norm if not c.isspace()]
    if not non_space:
        return False
    alpha_count = sum(1 for c in non_space if c.isalpha())
    if (len(non_space) - alpha_count) / len(non_space) > 0.30:
        return False

    if src in _CJK_LANGS:
        if _count_cjk_chars(norm) > 8 or len(norm) > 16:
            return False
    else:
        words = norm.split()
        max_words = 4 if (words and words[0] in _LEADING_ARTICLES) else 3
        if len(words) > max_words:
            return False
        if "," in norm and len(words) > 2:
            return False

    return True


def personal_source_id(source_lang: str, target_lang: str) -> str:
    return f"personal-{source_lang.strip().lower()}-{target_lang.strip().lower()}"


def _ensure_personal_source(conn: Any, source_lang: str, target_lang: str) -> str:
    src = source_lang.strip().lower()
    tgt = target_lang.strip().lower()
    sid = personal_source_id(src, tgt)
    cur = conn.execute("SELECT 1 FROM dict_sources WHERE id = ?", (sid,)).fetchone()
    if not cur:
        name = f"Personal Dictionary ({resolve_language_name(src)} → {resolve_language_name(tgt)})"
        conn.execute(
            """
            INSERT INTO dict_sources (id, name, format, source_lang, target_lang, priority, notes)
            VALUES (?, ?, 'personal', ?, ?, 10, 'Auto-growing studio & user dictionary')
            """,
            (sid, name, src, tgt),
        )
    return sid


def _refresh_source_counts(conn: Any, source_id: str) -> None:
    ecnt = int(conn.execute("SELECT COUNT(*) FROM dict_entries WHERE source_id = ?", (source_id,)).fetchone()[0])
    fcnt = int(
        conn.execute(
            "SELECT COUNT(*) FROM dict_forms WHERE entry_id IN (SELECT id FROM dict_entries WHERE source_id = ?)",
            (source_id,),
        ).fetchone()[0]
    )
    conn.execute("UPDATE dict_sources SET entries_count = ?, forms_count = ? WHERE id = ?", (ecnt, fcnt, source_id))


def _merge_translations(
    existing: list[dict[str, Any]],
    new_translations: list[str],
    *,
    provider: str,
    contextual: bool,
    limit: int = 8,
) -> list[dict[str, Any]]:
    by_norm: dict[str, dict[str, Any]] = {}
    ordered: list[dict[str, Any]] = []
    for item in existing:
        k = item["text"].casefold()
        if k not in by_norm:
            cp = dict(item)
            by_norm[k] = cp
            ordered.append(cp)

    for raw_t in new_translations:
        t = raw_t.strip()
        if not t:
            continue
        k = t.casefold()
        if k in by_norm:
            by_norm[k]["seen_count"] = int(by_norm[k].get("seen_count") or 1) + 1
            if not contextual:
                by_norm[k]["contextual"] = False
            if provider and provider not in ("dict", "mt_bare"):
                by_norm[k]["source"] = provider
        elif len(ordered) < limit:
            entry = {"text": t, "source": provider, "contextual": contextual, "seen_count": 1}
            by_norm[k] = entry
            ordered.append(entry)

    # Non-contextual core meanings precede contextual senses
    ordered.sort(key=lambda x: (1 if x.get("contextual") else 0, -int(x.get("seen_count") or 1)))
    return ordered[:limit]


def upsert_personal_entry_sync(
    *,
    input_text: str,
    source_lang: str,
    target_lang: str,
    translation: str,
    provider: str = "llm",
    lemma: str | None = None,
    pos: str | None = None,
    article: str | None = None,
    plural: str | None = None,
    grammar_note: str | None = None,
    explanation: str | None = None,
    enrichment_level: int = 2,
    has_context: bool = False,
    source_id: str | None = None,
    source_name: str | None = None,
    extra_translations: list[str] | None = None,
    db_path: Path | None = None,
) -> dict[str, Any] | None:
    """Safely insert/upgrade an entry in the permanent personal dictionary (never overwrites user_edited)."""
    src = source_lang.strip().lower()
    tgt = target_lang.strip().lower()
    if not is_lexical_candidate(input_text, src, tgt):
        return None

    trans_clean = (translation or "").strip()
    if not trans_clean or len(trans_clean) > 240:
        return None

    input_clean = " ".join(input_text.strip(" \t\r\n.,;:!?„“\"'«»`()[]{}<>—–-").split())
    input_norm = normalize_term(input_clean)
    if not input_norm or trans_clean.casefold() == input_norm:
        return None

    # Validate LLM-supplied lemma so multi-word idioms don't collapse to one sub-word mistakenly
    chosen_lemma = input_clean
    if lemma and lemma.strip():
        l_clean = " ".join(lemma.strip().split())
        if len(l_clean) <= 64 and not _SENTENCE_PUNCT_RE.search(l_clean):
            if len(input_norm.split()) == 1 or len(l_clean.split()) >= len(input_norm.split()):
                chosen_lemma = l_clean
    lemma_norm = normalize_term(chosen_lemma) or input_norm

    all_new_tr = [t.strip() for t in ([trans_clean] + (extra_translations or [])) if t and t.strip()]
    # If translation is "word1; word2", store cleanly as separate variants when concise
    expanded_tr: list[str] = []
    for item in all_new_tr:
        if ";" in item and len(item) <= 120:
            expanded_tr.extend([p.strip() for p in item.split(";") if p.strip()])
        else:
            expanded_tr.append(item)

    conn = open_dict_conn(db_path)
    try:
        ensure_dict_schema_sync(conn)
        if source_id:
            cur_s = conn.execute("SELECT 1 FROM dict_sources WHERE id = ?", (source_id,)).fetchone()
            if not cur_s:
                conn.execute(
                    "INSERT INTO dict_sources (id, name, format, source_lang, target_lang, priority) VALUES (?, ?, 'personal', ?, ?, 10)",
                    (source_id, source_name or source_id, src, tgt),
                )
            sid = source_id
        else:
            sid = _ensure_personal_source(conn, src, tgt)

        existing = conn.execute(
            """
            SELECT * FROM dict_entries
            WHERE source_id = ? AND source_lang = ? AND target_lang = ? AND lemma_norm = ?
            LIMIT 1
            """,
            (sid, src, tgt, lemma_norm),
        ).fetchone()

        if existing:
            entry_id = int(existing["id"])
            old_level = int(existing["enrichment_level"] or 1)
            if old_level < 3 or enrichment_level >= 3:
                old_trs = parse_translations_field(existing["translations_json"])
                merged_trs = _merge_translations(old_trs, expanded_tr, provider=provider, contextual=has_context)
                new_level = max(old_level, enrichment_level)
                should_upgrade_meta = enrichment_level > old_level or enrichment_level >= 3

                next_lemma = chosen_lemma if should_upgrade_meta and len(chosen_lemma) > 1 else existing["lemma"]
                next_pos = pos or existing["pos"]
                next_article = article if (should_upgrade_meta and article) else (existing["article"] or article)
                next_plural = plural if (should_upgrade_meta and plural) else (existing["plural"] or plural)
                next_note = grammar_note if (should_upgrade_meta and grammar_note) else (existing["grammar_note"] or grammar_note)
                next_expl = json.dumps([explanation], ensure_ascii=False) if (should_upgrade_meta and explanation) else (
                    existing["glosses_json"] or (json.dumps([explanation], ensure_ascii=False) if explanation else None)
                )

                conn.execute(
                    """
                    UPDATE dict_entries
                    SET lemma = ?, pos = ?, article = ?, plural = ?,
                        translations_json = ?, glosses_json = ?, gloss_lang = ?,
                        grammar_note = ?, enrichment_level = ?, updated_at = datetime('now')
                    WHERE id = ?
                    """,
                    (
                        next_lemma,
                        next_pos,
                        next_article,
                        next_plural,
                        json.dumps(merged_trs, ensure_ascii=False),
                        next_expl,
                        tgt if next_expl else existing["gloss_lang"],
                        next_note,
                        new_level,
                        entry_id,
                    ),
                )
        else:
            trs_payload = _merge_translations([], expanded_tr, provider=provider, contextual=has_context)
            expl_json = json.dumps([explanation], ensure_ascii=False) if explanation else None
            cur = conn.execute(
                """
                INSERT INTO dict_entries
                (source_id, source_lang, target_lang, lemma, lemma_norm, pos, article, plural,
                 translations_json, glosses_json, gloss_lang, grammar_note, enrichment_level, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
                """,
                (
                    sid,
                    src,
                    tgt,
                    chosen_lemma,
                    lemma_norm,
                    pos,
                    article,
                    plural,
                    json.dumps(trs_payload, ensure_ascii=False),
                    expl_json,
                    tgt if expl_json else None,
                    grammar_note,
                    enrichment_level,
                ),
            )
            entry_id = int(cur.lastrowid)

        if input_norm != lemma_norm:
            exists_f = conn.execute(
                "SELECT 1 FROM dict_forms WHERE source_lang = ? AND target_lang = ? AND form_norm = ? AND entry_id = ?",
                (src, tgt, input_norm, entry_id),
            ).fetchone()
            if not exists_f:
                conn.execute(
                    "INSERT INTO dict_forms (form_norm, source_lang, target_lang, entry_id) VALUES (?, ?, ?, ?)",
                    (input_norm, src, tgt, entry_id),
                )

        _refresh_source_counts(conn, sid)
        conn.commit()
        return {"entry_id": entry_id, "source_id": sid, "lemma": chosen_lemma, "lemma_norm": lemma_norm}
    finally:
        conn.close()


async def upsert_personal_entry(**kwargs: Any) -> dict[str, Any] | None:
    return await asyncio.to_thread(upsert_personal_entry_sync, **kwargs)


def list_dict_entries_sync(
    *,
    source_id: str | None = None,
    q: str = "",
    offset: int = 0,
    limit: int = 50,
    db_path: Path | None = None,
) -> dict[str, Any]:
    path = db_path or config.DICTIONARIES_DB_PATH
    if not path.exists():
        return {"items": [], "total": 0}
    conn = open_dict_conn(path)
    try:
        ensure_dict_schema_sync(conn)
        where = ["1=1"]
        params: list[Any] = []
        if source_id:
            where.append("e.source_id = ?")
            params.append(source_id)
        if q.strip():
            qn = f"%{normalize_term(q)}%"
            where.append("(e.lemma_norm LIKE ? OR e.translations_json LIKE ?)")
            params.extend([qn, f"%{q.strip()}%"])
        where_sql = " AND ".join(where)

        total = int(conn.execute(f"SELECT COUNT(*) FROM dict_entries e WHERE {where_sql}", params).fetchone()[0])
        rows = conn.execute(
            f"""
            SELECT e.*, s.name AS source_name, s.format AS source_format
            FROM dict_entries e
            JOIN dict_sources s ON s.id = e.source_id
            WHERE {where_sql}
            ORDER BY e.updated_at DESC, e.id DESC
            LIMIT ? OFFSET ?
            """,
            (*params, max(1, min(200, limit)), max(0, offset)),
        ).fetchall()
        items = []
        for r in rows:
            trs = [t["text"] for t in parse_translations_field(r["translations_json"])]
            try:
                gls = json.loads(r["glosses_json"] or "[]")
            except Exception:
                gls = []
            items.append(
                {
                    "id": int(r["id"]),
                    "source_id": r["source_id"],
                    "source_name": r["source_name"],
                    "source_lang": r["source_lang"],
                    "target_lang": r["target_lang"],
                    "lemma": r["lemma"],
                    "pos": r["pos"],
                    "article": r["article"],
                    "plural": r["plural"],
                    "translations": trs,
                    "explanation": " | ".join(gls) if gls else None,
                    "grammar_note": r["grammar_note"],
                    "enrichment_level": int(r["enrichment_level"] or 1),
                    "updated_at": r["updated_at"],
                }
            )
        return {"items": items, "total": total}
    finally:
        conn.close()


async def list_dict_entries(**kwargs: Any) -> dict[str, Any]:
    return await asyncio.to_thread(list_dict_entries_sync, **kwargs)


def update_dict_entry_sync(entry_id: int, patch: dict[str, Any], *, db_path: Path | None = None) -> bool:
    conn = open_dict_conn(db_path)
    try:
        ensure_dict_schema_sync(conn)
        row = conn.execute("SELECT * FROM dict_entries WHERE id = ?", (entry_id,)).fetchone()
        if not row:
            return False

        lemma = str(patch.get("lemma") or row["lemma"]).strip()
        lemma_norm = normalize_term(lemma) or str(row["lemma_norm"])
        article = patch["article"] if "article" in patch else row["article"]
        plural = patch["plural"] if "plural" in patch else row["plural"]
        pos = patch["pos"] if "pos" in patch else row["pos"]
        grammar_note = patch["grammar_note"] if "grammar_note" in patch else row["grammar_note"]

        trs_json = row["translations_json"]
        if "translations" in patch and isinstance(patch["translations"], list):
            clean_list = [
                {"text": str(t).strip(), "source": "user", "contextual": False, "seen_count": 1}
                for t in patch["translations"]
                if str(t).strip()
            ]
            if clean_list:
                trs_json = json.dumps(clean_list, ensure_ascii=False)
        elif "translation" in patch and isinstance(patch["translation"], str):
            parts = [p.strip() for p in patch["translation"].split(";") if p.strip()]
            if parts:
                trs_json = json.dumps(
                    [{"text": p, "source": "user", "contextual": False, "seen_count": 1} for p in parts],
                    ensure_ascii=False,
                )

        expl_json = row["glosses_json"]
        gloss_lang = row["gloss_lang"]
        if "explanation" in patch:
            e_val = (patch["explanation"] or "").strip()
            expl_json = json.dumps([e_val], ensure_ascii=False) if e_val else None
            gloss_lang = row["target_lang"] if expl_json else None

        conn.execute(
            """
            UPDATE dict_entries
            SET lemma = ?, lemma_norm = ?, pos = ?, article = ?, plural = ?,
                translations_json = ?, glosses_json = ?, gloss_lang = ?,
                grammar_note = ?, enrichment_level = 3, updated_at = datetime('now')
            WHERE id = ?
            """,
            (lemma, lemma_norm, pos, article, plural, trs_json, expl_json, gloss_lang, grammar_note, entry_id),
        )
        conn.commit()
        return True
    finally:
        conn.close()


async def update_dict_entry(entry_id: int, patch: dict[str, Any]) -> bool:
    return await asyncio.to_thread(update_dict_entry_sync, entry_id, patch)


def delete_dict_entry_sync(entry_id: int, *, db_path: Path | None = None) -> bool:
    conn = open_dict_conn(db_path)
    try:
        ensure_dict_schema_sync(conn)
        row = conn.execute("SELECT source_id FROM dict_entries WHERE id = ?", (entry_id,)).fetchone()
        if not row:
            return False
        sid = str(row["source_id"])
        conn.execute("DELETE FROM dict_entries WHERE id = ?", (entry_id,))
        _refresh_source_counts(conn, sid)
        conn.commit()
        return True
    finally:
        conn.close()


async def delete_dict_entry(entry_id: int) -> bool:
    return await asyncio.to_thread(delete_dict_entry_sync, entry_id)


def export_source_tsv_sync(source_id: str, *, db_path: Path | None = None) -> str:
    conn = open_dict_conn(db_path)
    try:
        ensure_dict_schema_sync(conn)
        rows = conn.execute(
            """
            SELECT lemma, pos, article, plural, translations_json, grammar_note, glosses_json
            FROM dict_entries
            WHERE source_id = ?
            ORDER BY lemma_norm ASC
            """,
            (source_id,),
        ).fetchall()
        buf = io.StringIO()
        writer = csv.writer(buf, delimiter="\t", lineterminator="\n")
        writer.writerow(["lemma", "translation", "pos", "article", "plural", "grammar_note", "explanation"])
        for r in rows:
            trs = "; ".join(t["text"] for t in parse_translations_field(r["translations_json"]))
            try:
                gls = " | ".join(json.loads(r["glosses_json"] or "[]"))
            except Exception:
                gls = ""
            writer.writerow([r["lemma"], trs, r["pos"] or "", r["article"] or "", r["plural"] or "", r["grammar_note"] or "", gls])
        return buf.getvalue()
    finally:
        conn.close()


async def export_source_tsv(source_id: str) -> str:
    return await asyncio.to_thread(export_source_tsv_sync, source_id)


def import_json_cards_sync(
    cards: list[dict[str, Any]],
    *,
    default_source_lang: str = "de",
    default_target_lang: str = "uk",
    source_id: str | None = None,
    source_name: str | None = None,
    db_path: Path | None = None,
) -> dict[str, int]:
    """Import structured vocabulary cards JSON array (open-standard export from readers like BookOrbit)."""
    imported = 0
    skipped = 0
    for c in cards:
        if not isinstance(c, dict):
            skipped += 1
            continue
        word = str(c.get("word") or c.get("lemma") or "").strip()
        translation = str(c.get("translation") or "").strip()
        src = str(c.get("source_lang") or c.get("from") or default_source_lang).strip().lower()
        tgt = str(c.get("target_lang") or c.get("to") or default_target_lang).strip().lower()
        if not word or not translation:
            skipped += 1
            continue
        res = upsert_personal_entry_sync(
            input_text=word,
            source_lang=src,
            target_lang=tgt,
            translation=translation,
            provider="imported_cards",
            lemma=c.get("lemma"),
            pos=c.get("pos"),
            article=c.get("article"),
            plural=c.get("plural"),
            grammar_note=c.get("grammar_note"),
            explanation=c.get("explanation"),
            enrichment_level=2 if (c.get("article") or c.get("plural") or c.get("grammar_note") or c.get("explanation")) else 1,
            has_context=False,
            source_id=source_id,
            source_name=source_name,
            db_path=db_path,
        )
        if res:
            imported += 1
        else:
            skipped += 1
    return {"imported": imported, "skipped": skipped}


async def import_json_cards(**kwargs: Any) -> dict[str, int]:
    return await asyncio.to_thread(import_json_cards_sync, **kwargs)
