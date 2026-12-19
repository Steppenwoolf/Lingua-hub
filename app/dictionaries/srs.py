from __future__ import annotations

import asyncio
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from app.dictionaries.personal import is_lexical_candidate, upsert_personal_entry_sync
from app.dictionaries.store import ensure_dict_schema_sync, normalize_term, open_dict_conn

VALID_STATES = ("new", "learning", "review", "relearning")
VALID_GRADES = ("again", "hard", "good", "easy")

_PAREN_ANNOTATION_RE = re.compile(r"\([^)]*\)")
_BRACKET_ANNOTATION_RE = re.compile(r"\[[^\]]*\]")
_PLURAL_SUFFIX_RE = re.compile(r",\s*-[A-Za-zÄÖÜäöüß\"¨]+(?:\s*/\s*-[A-Za-zÄÖÜäöüß]+)?\s*$")
_MULTI_ARTICLE_RE = re.compile(r"^(?:der|die|das)/(?:der|die|das)\s+", re.IGNORECASE)
_ELLIPSIS_RE = re.compile(r"…+|\.{2,}")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso_utc(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _normalize_timestamp(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    # Normalize Postgres ISO timestamps ("2026-12-01T10:20:30.123456+00:00" or "2026-12-01 10:20:30+00")
    s_clean = s.replace(" ", "T")
    if s_clean.endswith("Z"):
        s_clean = s_clean[:-1] + "+00:00"
    elif re.search(r"[+-]\d{2}$", s_clean):
        s_clean = s_clean + ":00"
    try:
        dt = datetime.fromisoformat(s_clean)
        return _iso_utc(dt)
    except ValueError:
        return s


def _normalize_examples(examples: Any) -> str | None:
    if examples is None:
        return None
    if isinstance(examples, str):
        s = examples.strip()
        if not s:
            return None
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                return json.dumps(parsed, ensure_ascii=False)
            return json.dumps([parsed], ensure_ascii=False)
        except json.JSONDecodeError:
            return json.dumps([{"text": s}], ensure_ascii=False)
    if isinstance(examples, list):
        return json.dumps(examples, ensure_ascii=False) if examples else None
    return json.dumps([examples], ensure_ascii=False)


def _parse_examples(examples_json: str | None) -> list[Any]:
    if not examples_json:
        return []
    try:
        data = json.loads(examples_json)
        return data if isinstance(data, list) else [data]
    except Exception:
        return []


def clean_textbook_headword(word: str, article: str | None = None) -> str:
    """Strip common textbook/exercise annotations so headwords can be indexed in personal dict.

    Examples:
        "Flexibilität (Sg.)" -> "Flexibilität"
        "das/der Start-up, -s" -> "Start-up"
        "sich kümmern (um + A.)" -> "sich kümmern"
        "den Überblick (über + A.) … verlieren/behalten" -> "den Überblick verlieren"
    """
    s = " ".join((word or "").strip().split())
    if not s:
        return ""
    s = _PAREN_ANNOTATION_RE.sub(" ", s)
    s = _BRACKET_ANNOTATION_RE.sub(" ", s)
    s = _PLURAL_SUFFIX_RE.sub("", s)
    s = _MULTI_ARTICLE_RE.sub("", s)
    s = _ELLIPSIS_RE.sub(" ", s)
    if "/" in s and " " in s:
        parts = [p.strip() for p in s.split("/") if p.strip()]
        if parts:
            s = parts[0]
    s = " ".join(s.replace("*", "").split()).strip(" ,;:–—-")
    # If word had leading article separated by slash/space already stripped, leave as is
    if article and s.casefold().startswith(f"{article.strip().casefold()} "):
        s = s[len(article.strip()) :].strip()
    return s


def _ensure_settings_row(conn: Any) -> dict[str, Any]:
    row = conn.execute("SELECT * FROM vocab_settings WHERE id = 1").fetchone()
    if not row:
        conn.execute(
            """
            INSERT INTO vocab_settings (id, new_cards_per_day, max_reviews_per_day, learning_steps_json, relearning_steps_json)
            VALUES (1, 20, 200, '[1, 10]', '[10]')
            """
        )
        row = conn.execute("SELECT * FROM vocab_settings WHERE id = 1").fetchone()
    return {
        "new_cards_per_day": int(row["new_cards_per_day"]),
        "max_reviews_per_day": int(row["max_reviews_per_day"]),
        "learning_steps": json.loads(row["learning_steps_json"] or "[1, 10]"),
        "relearning_steps": json.loads(row["relearning_steps_json"] or "[10]"),
        "updated_at": row["updated_at"],
    }


def _row_to_deck(row: Any) -> dict[str, Any]:
    keys = row.keys()
    return {
        "id": int(row["id"]),
        "name": row["name"],
        "description": row["description"],
        "kind": row["kind"],
        "source_lang": row["source_lang"],
        "target_lang": row["target_lang"],
        "is_default": bool(row["is_default"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "total_cards": int(row["total_cards"]) if "total_cards" in keys else 0,
        "new_cards": int(row["new_cards"]) if "new_cards" in keys else 0,
        "learning_cards": int(row["learning_cards"]) if "learning_cards" in keys else 0,
        "review_cards": int(row["review_cards"]) if "review_cards" in keys else 0,
        "due_cards": int(row["due_cards"]) if "due_cards" in keys else 0,
        "suspended_cards": int(row["suspended_cards"]) if "suspended_cards" in keys else 0,
    }


def _row_to_card(row: Any) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "deck_id": int(row["deck_id"]),
        "word": row["word"],
        "normalized_word": row["normalized_word"],
        "lemma": row["lemma"],
        "article": row["article"],
        "plural": row["plural"],
        "translation": row["translation"],
        "grammar_note": row["grammar_note"],
        "explanation": row["explanation"],
        "context": row["context"],
        "examples": _parse_examples(row["examples_json"]),
        "source_lang": row["source_lang"],
        "target_lang": row["target_lang"],
        "state": row["state"],
        "learning_step": int(row["learning_step"]),
        "ease_factor": float(row["ease_factor"]),
        "interval_days": float(row["interval_days"]),
        "repetitions": int(row["repetitions"]),
        "lapses": int(row["lapses"]),
        "stability": float(row["stability"]),
        "difficulty": float(row["difficulty"]),
        "is_suspended": bool(row["is_suspended"]),
        "next_review_at": row["next_review_at"],
        "last_reviewed_at": row["last_reviewed_at"],
        "version": int(row["version"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def get_vocab_settings_sync(db_path: Path | None = None) -> dict[str, Any]:
    conn = open_dict_conn(db_path)
    try:
        ensure_dict_schema_sync(conn)
        out = _ensure_settings_row(conn)
        conn.commit()
        return out
    finally:
        conn.close()


def update_vocab_settings_sync(
    *,
    new_cards_per_day: int | None = None,
    max_reviews_per_day: int | None = None,
    learning_steps: list[int] | None = None,
    relearning_steps: list[int] | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    conn = open_dict_conn(db_path)
    try:
        ensure_dict_schema_sync(conn)
        cur = _ensure_settings_row(conn)
        nc = max(0, min(1000, int(new_cards_per_day if new_cards_per_day is not None else cur["new_cards_per_day"])))
        mr = max(0, min(5000, int(max_reviews_per_day if max_reviews_per_day is not None else cur["max_reviews_per_day"])))
        ls = [max(1, int(x)) for x in (learning_steps if learning_steps is not None else cur["learning_steps"])] or [1, 10]
        rs = [max(1, int(x)) for x in (relearning_steps if relearning_steps is not None else cur["relearning_steps"])] or [10]
        conn.execute(
            """
            UPDATE vocab_settings
            SET new_cards_per_day = ?, max_reviews_per_day = ?,
                learning_steps_json = ?, relearning_steps_json = ?,
                updated_at = datetime('now')
            WHERE id = 1
            """,
            (nc, mr, json.dumps(ls), json.dumps(rs)),
        )
        conn.commit()
        return _ensure_settings_row(conn)
    finally:
        conn.close()


def list_decks_sync(
    *,
    source_lang: str | None = None,
    target_lang: str | None = None,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    now_iso = _iso_utc(_utc_now())
    conn = open_dict_conn(db_path)
    try:
        ensure_dict_schema_sync(conn)
        where = []
        params: list[Any] = [now_iso]
        if source_lang:
            where.append("d.source_lang = ?")
            params.append(source_lang.strip().lower())
        if target_lang:
            where.append("d.target_lang = ?")
            params.append(target_lang.strip().lower())
        where_sql = f"WHERE {' AND '.join(where)}" if where else ""
        rows = conn.execute(
            f"""
            SELECT
                d.*,
                COUNT(c.id) AS total_cards,
                SUM(CASE WHEN c.id IS NOT NULL AND c.is_suspended = 0 AND c.state = 'new' THEN 1 ELSE 0 END) AS new_cards,
                SUM(CASE WHEN c.id IS NOT NULL AND c.is_suspended = 0 AND c.state IN ('learning', 'relearning') THEN 1 ELSE 0 END) AS learning_cards,
                SUM(CASE WHEN c.id IS NOT NULL AND c.is_suspended = 0 AND c.state = 'review' THEN 1 ELSE 0 END) AS review_cards,
                SUM(CASE WHEN c.id IS NOT NULL AND c.is_suspended = 0 AND c.state != 'new' AND (c.next_review_at IS NULL OR c.next_review_at <= ?) THEN 1 ELSE 0 END) AS due_cards,
                SUM(CASE WHEN c.id IS NOT NULL AND c.is_suspended = 1 THEN 1 ELSE 0 END) AS suspended_cards
            FROM vocab_decks d
            LEFT JOIN vocab_cards c ON c.deck_id = d.id
            {where_sql}
            GROUP BY d.id
            ORDER BY d.is_default DESC, d.name COLLATE NOCASE ASC
            """,
            params,
        ).fetchall()
        return [_row_to_deck(r) for r in rows]
    finally:
        conn.close()


def create_deck_sync(
    *,
    name: str,
    source_lang: str,
    target_lang: str,
    description: str | None = None,
    kind: str = "custom",
    is_default: bool = False,
    db_path: Path | None = None,
) -> dict[str, Any]:
    clean_name = " ".join((name or "").strip().split())
    src = (source_lang or "").strip().lower()
    tgt = (target_lang or "").strip().lower()
    if not clean_name or not src or not tgt:
        raise ValueError("name, source_lang, and target_lang are required")
    conn = open_dict_conn(db_path)
    try:
        ensure_dict_schema_sync(conn)
        conn.execute(
            """
            INSERT INTO vocab_decks (name, description, kind, source_lang, target_lang, is_default)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (clean_name, description, kind, src, tgt, 1 if is_default else 0),
        )
        deck_id = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
        conn.commit()
        row = conn.execute("SELECT * FROM vocab_decks WHERE id = ?", (deck_id,)).fetchone()
        return _row_to_deck(row)
    finally:
        conn.close()


def update_deck_sync(
    deck_id: int,
    *,
    name: str | None = None,
    description: str | None = None,
    kind: str | None = None,
    db_path: Path | None = None,
) -> dict[str, Any] | None:
    conn = open_dict_conn(db_path)
    try:
        ensure_dict_schema_sync(conn)
        row = conn.execute("SELECT * FROM vocab_decks WHERE id = ?", (deck_id,)).fetchone()
        if not row:
            return None
        new_name = " ".join(name.strip().split()) if name is not None else row["name"]
        new_desc = description if description is not None else row["description"]
        new_kind = kind if kind is not None else row["kind"]
        conn.execute(
            """
            UPDATE vocab_decks
            SET name = ?, description = ?, kind = ?, updated_at = datetime('now')
            WHERE id = ?
            """,
            (new_name, new_desc, new_kind, deck_id),
        )
        conn.commit()
        updated = conn.execute("SELECT * FROM vocab_decks WHERE id = ?", (deck_id,)).fetchone()
        return _row_to_deck(updated)
    finally:
        conn.close()


def delete_deck_sync(deck_id: int, *, db_path: Path | None = None) -> bool:
    conn = open_dict_conn(db_path)
    try:
        ensure_dict_schema_sync(conn)
        cur = conn.execute("DELETE FROM vocab_decks WHERE id = ?", (deck_id,))
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def list_cards_sync(
    *,
    deck_id: int | None = None,
    state: str | None = None,
    due_only: bool = False,
    q: str | None = None,
    limit: int = 100,
    offset: int = 0,
    db_path: Path | None = None,
) -> dict[str, Any]:
    now_iso = _iso_utc(_utc_now())
    limit = max(1, min(500, int(limit)))
    offset = max(0, int(offset))
    where = []
    params: list[Any] = []
    if deck_id is not None:
        where.append("deck_id = ?")
        params.append(int(deck_id))
    if state and state in VALID_STATES:
        where.append("state = ?")
        params.append(state)
    if due_only:
        where.append("is_suspended = 0 AND state != 'new' AND (next_review_at IS NULL OR next_review_at <= ?)")
        params.append(now_iso)
    if q and q.strip():
        like = f"%{q.strip()}%"
        where.append("(word LIKE ? OR lemma LIKE ? OR translation LIKE ? OR explanation LIKE ?)")
        params.extend([like, like, like, like])
    where_sql = f"WHERE {' AND '.join(where)}" if where else ""
    conn = open_dict_conn(db_path)
    try:
        ensure_dict_schema_sync(conn)
        total = int(conn.execute(f"SELECT COUNT(*) FROM vocab_cards {where_sql}", params).fetchone()[0])
        rows = conn.execute(
            f"""
            SELECT * FROM vocab_cards
            {where_sql}
            ORDER BY id DESC
            LIMIT ? OFFSET ?
            """,
            [*params, limit, offset],
        ).fetchall()
        return {"total": total, "limit": limit, "offset": offset, "items": [_row_to_card(r) for r in rows]}
    finally:
        conn.close()


def create_card_sync(
    *,
    deck_id: int,
    word: str,
    translation: str,
    source_lang: str | None = None,
    target_lang: str | None = None,
    lemma: str | None = None,
    article: str | None = None,
    plural: str | None = None,
    grammar_note: str | None = None,
    explanation: str | None = None,
    context: str | None = None,
    examples: Any = None,
    index_personal_dict: bool = True,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Create a flashcard verbatim (NO is_lexical_candidate rejection for explicit user cards)."""
    clean_word = " ".join((word or "").strip().split())
    clean_trans = (translation or "").strip()
    if not clean_word or not clean_trans:
        raise ValueError("word and translation are required")

    conn = open_dict_conn(db_path)
    try:
        ensure_dict_schema_sync(conn)
        deck = conn.execute("SELECT * FROM vocab_decks WHERE id = ?", (int(deck_id),)).fetchone()
        if not deck:
            raise ValueError(f"Deck {deck_id} not found")
        src = (source_lang or deck["source_lang"]).strip().lower()
        tgt = (target_lang or deck["target_lang"]).strip().lower()
        norm = normalize_term(clean_word) or clean_word.casefold()
        examples_json = _normalize_examples(examples)
        now_iso = _iso_utc(_utc_now())

        conn.execute(
            """
            INSERT INTO vocab_cards (
                deck_id, word, normalized_word, lemma, article, plural, translation,
                grammar_note, explanation, context, examples_json,
                source_lang, target_lang, state, next_review_at, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'new', ?, ?, ?)
            ON CONFLICT(deck_id, normalized_word, target_lang) DO UPDATE SET
                word = excluded.word,
                lemma = COALESCE(excluded.lemma, vocab_cards.lemma),
                article = COALESCE(excluded.article, vocab_cards.article),
                plural = COALESCE(excluded.plural, vocab_cards.plural),
                translation = excluded.translation,
                grammar_note = COALESCE(excluded.grammar_note, vocab_cards.grammar_note),
                explanation = COALESCE(excluded.explanation, vocab_cards.explanation),
                context = COALESCE(excluded.context, vocab_cards.context),
                examples_json = COALESCE(excluded.examples_json, vocab_cards.examples_json),
                updated_at = excluded.updated_at
            """,
            (
                int(deck_id),
                clean_word,
                norm,
                lemma,
                article,
                plural,
                clean_trans,
                grammar_note,
                explanation,
                context,
                examples_json,
                src,
                tgt,
                now_iso,
                now_iso,
                now_iso,
            ),
        )
        row = conn.execute(
            "SELECT * FROM vocab_cards WHERE deck_id = ? AND normalized_word = ? AND target_lang = ?",
            (int(deck_id), norm, tgt),
        ).fetchone()
        conn.commit()
        card = _row_to_card(row)
    finally:
        conn.close()

    if index_personal_dict:
        head = lemma or clean_textbook_headword(clean_word, article)
        if head and is_lexical_candidate(head, src, tgt):
            upsert_personal_entry_sync(
                input_text=head,
                source_lang=src,
                target_lang=tgt,
                translation=clean_trans,
                provider="vocab_card",
                lemma=head,
                article=article,
                plural=plural,
                grammar_note=grammar_note,
                explanation=explanation,
                enrichment_level=3,
                has_context=bool(context),
                db_path=db_path,
            )
    return card


def update_card_sync(
    card_id: int,
    *,
    deck_id: int | None = None,
    word: str | None = None,
    translation: str | None = None,
    lemma: str | None = None,
    article: str | None = None,
    plural: str | None = None,
    grammar_note: str | None = None,
    explanation: str | None = None,
    context: str | None = None,
    examples: Any = None,
    is_suspended: bool | None = None,
    db_path: Path | None = None,
) -> dict[str, Any] | None:
    conn = open_dict_conn(db_path)
    try:
        ensure_dict_schema_sync(conn)
        row = conn.execute("SELECT * FROM vocab_cards WHERE id = ?", (int(card_id),)).fetchone()
        if not row:
            return None
        new_word = " ".join(word.strip().split()) if word is not None else row["word"]
        new_norm = normalize_term(new_word) or new_word.casefold()
        new_examples = _normalize_examples(examples) if examples is not None else row["examples_json"]
        now_iso = _iso_utc(_utc_now())
        conn.execute(
            """
            UPDATE vocab_cards
            SET deck_id = ?, word = ?, normalized_word = ?, lemma = ?, article = ?, plural = ?,
                translation = ?, grammar_note = ?, explanation = ?, context = ?, examples_json = ?,
                is_suspended = ?, version = version + 1, updated_at = ?
            WHERE id = ?
            """,
            (
                int(deck_id) if deck_id is not None else int(row["deck_id"]),
                new_word,
                new_norm,
                lemma if lemma is not None else row["lemma"],
                article if article is not None else row["article"],
                plural if plural is not None else row["plural"],
                translation.strip() if translation is not None else row["translation"],
                grammar_note if grammar_note is not None else row["grammar_note"],
                explanation if explanation is not None else row["explanation"],
                context if context is not None else row["context"],
                new_examples,
                (1 if is_suspended else 0) if is_suspended is not None else int(row["is_suspended"]),
                now_iso,
                int(card_id),
            ),
        )
        conn.commit()
        updated = conn.execute("SELECT * FROM vocab_cards WHERE id = ?", (int(card_id),)).fetchone()
        return _row_to_card(updated)
    finally:
        conn.close()


def delete_card_sync(card_id: int, *, db_path: Path | None = None) -> bool:
    conn = open_dict_conn(db_path)
    try:
        ensure_dict_schema_sync(conn)
        cur = conn.execute("DELETE FROM vocab_cards WHERE id = ?", (int(card_id),))
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def compute_next_schedule(
    *,
    state: str,
    learning_step: int,
    ease_factor: float,
    interval_days: float,
    repetitions: int,
    lapses: int,
    grade: str,
    learning_steps: list[int],
    relearning_steps: list[int],
    now: datetime | None = None,
) -> dict[str, Any]:
    """SM-2 / step-based SRS transition compatible with BookOrbit states."""
    if grade not in VALID_GRADES:
        raise ValueError(f"Invalid grade: {grade}. Must be one of {VALID_GRADES}")
    now = now or _utc_now()
    st = state if state in VALID_STATES else "new"
    ef = max(1.3, float(ease_factor or 2.5))
    iv = max(0.0, float(interval_days or 0.0))
    reps = max(0, int(repetitions or 0))
    step = max(0, int(learning_step or 0))
    laps = max(0, int(lapses or 0))
    l_steps = learning_steps or [1, 10]
    r_steps = relearning_steps or [10]

    if st in ("new", "learning"):
        if grade == "again":
            new_state = "learning"
            new_step = 0
            new_iv = 0.0
            next_due = now + timedelta(minutes=l_steps[0])
            new_reps = 0
        elif grade == "hard":
            new_state = "learning"
            new_step = step
            mins = l_steps[min(step, len(l_steps) - 1)]
            new_iv = 0.0
            next_due = now + timedelta(minutes=max(1, int(round(mins * 1.5))))
            new_reps = reps
        elif grade == "good":
            if step + 1 < len(l_steps):
                new_state = "learning"
                new_step = step + 1
                new_iv = 0.0
                next_due = now + timedelta(minutes=l_steps[new_step])
                new_reps = reps
            else:
                new_state = "review"
                new_step = 0
                new_iv = 1.0
                next_due = now + timedelta(days=1)
                new_reps = max(1, reps + 1)
        else:  # easy
            new_state = "review"
            new_step = 0
            new_iv = 4.0
            ef = min(3.5, ef + 0.15)
            next_due = now + timedelta(days=4)
            new_reps = max(1, reps + 1)
        return {
            "state": new_state,
            "learning_step": new_step,
            "ease_factor": round(ef, 4),
            "interval_days": round(new_iv, 4),
            "repetitions": new_reps,
            "lapses": laps,
            "next_review_at": _iso_utc(next_due),
        }

    if st == "relearning":
        if grade == "again":
            new_state = "relearning"
            new_step = 0
            next_due = now + timedelta(minutes=r_steps[0])
        elif grade == "hard":
            new_state = "relearning"
            new_step = step
            mins = r_steps[min(step, len(r_steps) - 1)]
            next_due = now + timedelta(minutes=max(1, int(round(mins * 1.5))))
        elif grade == "good":
            if step + 1 < len(r_steps):
                new_state = "relearning"
                new_step = step + 1
                next_due = now + timedelta(minutes=r_steps[new_step])
            else:
                new_state = "review"
                new_step = 0
                iv = max(1.0, iv)
                next_due = now + timedelta(days=iv)
        else:  # easy
            new_state = "review"
            new_step = 0
            iv = max(2.0, iv * 1.3)
            next_due = now + timedelta(days=iv)
        return {
            "state": new_state,
            "learning_step": new_step,
            "ease_factor": round(ef, 4),
            "interval_days": round(iv, 4),
            "repetitions": reps,
            "lapses": laps,
            "next_review_at": _iso_utc(next_due),
        }

    # st == "review"
    base_iv = max(1.0, iv)
    if grade == "again":
        new_state = "relearning"
        new_step = 0
        new_iv = max(1.0, round(base_iv * 0.2, 2))
        ef = max(1.3, ef - 0.2)
        laps += 1
        new_reps = 0
        next_due = now + timedelta(minutes=r_steps[0])
    elif grade == "hard":
        new_state = "review"
        new_step = 0
        new_iv = max(1.0, round(base_iv * 1.2, 2))
        ef = max(1.3, ef - 0.15)
        new_reps = reps + 1
        next_due = now + timedelta(days=new_iv)
    elif grade == "good":
        new_state = "review"
        new_step = 0
        new_iv = max(1.0, round(base_iv * ef, 2))
        new_reps = reps + 1
        next_due = now + timedelta(days=new_iv)
    else:  # easy
        new_state = "review"
        new_step = 0
        new_iv = max(2.0, round(base_iv * ef * 1.3, 2))
        ef = min(3.5, ef + 0.15)
        new_reps = reps + 1
        next_due = now + timedelta(days=new_iv)

    return {
        "state": new_state,
        "learning_step": new_step,
        "ease_factor": round(ef, 4),
        "interval_days": round(new_iv, 4),
        "repetitions": new_reps,
        "lapses": laps,
        "next_review_at": _iso_utc(next_due),
    }


def review_card_sync(
    card_id: int,
    grade: str,
    *,
    duration_ms: int | None = None,
    db_path: Path | None = None,
) -> dict[str, Any] | None:
    if grade not in VALID_GRADES:
        raise ValueError(f"Invalid grade: {grade}")
    now = _utc_now()
    now_iso = _iso_utc(now)
    conn = open_dict_conn(db_path)
    try:
        ensure_dict_schema_sync(conn)
        settings = _ensure_settings_row(conn)
        row = conn.execute("SELECT * FROM vocab_cards WHERE id = ?", (int(card_id),)).fetchone()
        if not row:
            return None
        nxt = compute_next_schedule(
            state=row["state"],
            learning_step=int(row["learning_step"]),
            ease_factor=float(row["ease_factor"]),
            interval_days=float(row["interval_days"]),
            repetitions=int(row["repetitions"]),
            lapses=int(row["lapses"]),
            grade=grade,
            learning_steps=settings["learning_steps"],
            relearning_steps=settings["relearning_steps"],
            now=now,
        )
        conn.execute(
            """
            UPDATE vocab_cards
            SET state = ?, learning_step = ?, ease_factor = ?, interval_days = ?,
                repetitions = ?, lapses = ?, next_review_at = ?, last_reviewed_at = ?,
                version = version + 1, updated_at = ?
            WHERE id = ?
            """,
            (
                nxt["state"],
                nxt["learning_step"],
                nxt["ease_factor"],
                nxt["interval_days"],
                nxt["repetitions"],
                nxt["lapses"],
                nxt["next_review_at"],
                now_iso,
                now_iso,
                int(card_id),
            ),
        )
        conn.execute(
            """
            INSERT INTO vocab_review_logs (
                card_id, grade, prev_state, new_state,
                prev_interval_days, new_interval_days,
                prev_ease_factor, new_ease_factor,
                prev_repetitions, prev_learning_step, prev_lapses,
                prev_next_review_at, prev_last_reviewed_at,
                duration_ms, reviewed_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                int(card_id),
                grade,
                row["state"],
                nxt["state"],
                float(row["interval_days"]),
                nxt["interval_days"],
                float(row["ease_factor"]),
                nxt["ease_factor"],
                int(row["repetitions"]),
                int(row["learning_step"]),
                int(row["lapses"]),
                row["next_review_at"],
                row["last_reviewed_at"],
                duration_ms,
                now_iso,
            ),
        )
        log_id = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
        updated = conn.execute("SELECT * FROM vocab_cards WHERE id = ?", (int(card_id),)).fetchone()
        conn.commit()
        return {"log_id": log_id, "card": _row_to_card(updated)}
    finally:
        conn.close()


def undo_review_sync(log_id: int, *, db_path: Path | None = None) -> dict[str, Any] | None:
    conn = open_dict_conn(db_path)
    try:
        ensure_dict_schema_sync(conn)
        log = conn.execute("SELECT * FROM vocab_review_logs WHERE id = ?", (int(log_id),)).fetchone()
        if not log:
            return None
        now_iso = _iso_utc(_utc_now())
        conn.execute(
            """
            UPDATE vocab_cards
            SET state = ?, learning_step = ?, ease_factor = ?, interval_days = ?,
                repetitions = ?, lapses = ?, next_review_at = ?, last_reviewed_at = ?,
                version = version + 1, updated_at = ?
            WHERE id = ?
            """,
            (
                log["prev_state"],
                int(log["prev_learning_step"]),
                float(log["prev_ease_factor"]),
                float(log["prev_interval_days"]),
                int(log["prev_repetitions"]),
                int(log["prev_lapses"]),
                log["prev_next_review_at"],
                log["prev_last_reviewed_at"],
                now_iso,
                int(log["card_id"]),
            ),
        )
        conn.execute("DELETE FROM vocab_review_logs WHERE id = ?", (int(log_id),))
        updated = conn.execute("SELECT * FROM vocab_cards WHERE id = ?", (int(log["card_id"]),)).fetchone()
        conn.commit()
        return {"undone_log_id": int(log_id), "card": _row_to_card(updated)} if updated else None
    finally:
        conn.close()


def get_study_queue_sync(
    *,
    deck_id: int | None = None,
    limit: int = 20,
    db_path: Path | None = None,
) -> dict[str, Any]:
    now_iso = _iso_utc(_utc_now())
    limit = max(1, min(200, int(limit)))
    conn = open_dict_conn(db_path)
    try:
        ensure_dict_schema_sync(conn)
        settings = _ensure_settings_row(conn)
        deck_filter = "AND deck_id = ?" if deck_id is not None else ""
        deck_params: list[Any] = [int(deck_id)] if deck_id is not None else []

        due_rows = conn.execute(
            f"""
            SELECT * FROM vocab_cards
            WHERE is_suspended = 0 AND state != 'new'
              AND (next_review_at IS NULL OR next_review_at <= ?)
              {deck_filter}
            ORDER BY
              CASE state WHEN 'relearning' THEN 0 WHEN 'learning' THEN 1 ELSE 2 END ASC,
              COALESCE(next_review_at, '') ASC
            LIMIT ?
            """,
            [now_iso, *deck_params, min(limit, settings["max_reviews_per_day"])],
        ).fetchall()

        remaining = max(0, limit - len(due_rows))
        new_cap = min(remaining, settings["new_cards_per_day"])
        new_rows: list[Any] = []
        if new_cap > 0:
            new_rows = conn.execute(
                f"""
                SELECT * FROM vocab_cards
                WHERE is_suspended = 0 AND state = 'new'
                  {deck_filter}
                ORDER BY id ASC
                LIMIT ?
                """,
                [*deck_params, new_cap],
            ).fetchall()

        due_total = int(
            conn.execute(
                f"""
                SELECT COUNT(*) FROM vocab_cards
                WHERE is_suspended = 0 AND state != 'new'
                  AND (next_review_at IS NULL OR next_review_at <= ?)
                  {deck_filter}
                """,
                [now_iso, *deck_params],
            ).fetchone()[0]
        )
        new_total = int(
            conn.execute(
                f"""
                SELECT COUNT(*) FROM vocab_cards
                WHERE is_suspended = 0 AND state = 'new'
                  {deck_filter}
                """,
                deck_params,
            ).fetchone()[0]
        )
        return {
            "due_total": due_total,
            "new_total": new_total,
            "items": [_row_to_card(r) for r in [*due_rows, *new_rows]],
        }
    finally:
        conn.close()


def import_srs_bundle_sync(
    *,
    decks: list[dict[str, Any]],
    cards: list[dict[str, Any]],
    review_logs: list[dict[str, Any]] | None = None,
    index_personal_dict: bool = True,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Idempotently import decks, ALL cards verbatim (with SRS states), and optional review logs."""
    conn = open_dict_conn(db_path, fast_import=True)
    deck_id_map: dict[Any, int] = {}
    card_id_map: dict[Any, int] = {}
    decks_imported = 0
    cards_imported = 0
    logs_imported = 0
    personal_candidates: list[dict[str, Any]] = []

    try:
        ensure_dict_schema_sync(conn)
        now_iso = _iso_utc(_utc_now())

        for d in decks:
            name = " ".join(str(d.get("name") or "").strip().split())
            src = str(d.get("source_lang") or "").strip().lower()
            tgt = str(d.get("target_lang") or "").strip().lower()
            if not name or not src or not tgt:
                continue
            conn.execute(
                """
                INSERT INTO vocab_decks (name, description, kind, source_lang, target_lang, is_default, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(name, source_lang, target_lang) DO UPDATE SET
                    description = COALESCE(excluded.description, vocab_decks.description),
                    kind = COALESCE(excluded.kind, vocab_decks.kind),
                    is_default = MAX(vocab_decks.is_default, excluded.is_default),
                    updated_at = excluded.updated_at
                """,
                (
                    name,
                    d.get("description"),
                    str(d.get("kind") or "custom"),
                    src,
                    tgt,
                    1 if d.get("is_default") else 0,
                    _normalize_timestamp(d.get("created_at")) or now_iso,
                    _normalize_timestamp(d.get("updated_at")) or now_iso,
                ),
            )
            row = conn.execute(
                "SELECT id FROM vocab_decks WHERE name = ? AND source_lang = ? AND target_lang = ?",
                (name, src, tgt),
            ).fetchone()
            local_deck_id = int(row["id"])
            if d.get("id") is not None:
                deck_id_map[str(d["id"])] = local_deck_id
            deck_id_map[name] = local_deck_id
            decks_imported += 1

        for c in cards:
            word = " ".join(str(c.get("word") or "").strip().split())
            translation = str(c.get("translation") or "").strip()
            if not word or not translation:
                continue
            src = str(c.get("source_lang") or "").strip().lower()
            tgt = str(c.get("target_lang") or "").strip().lower()
            raw_deck_key = c.get("deck_id")
            local_deck_id = deck_id_map.get(str(raw_deck_key)) if raw_deck_key is not None else None
            if local_deck_id is None and c.get("deck_name"):
                local_deck_id = deck_id_map.get(str(c["deck_name"]))
            if local_deck_id is None:
                fallback_name = "Imported"
                conn.execute(
                    """
                    INSERT OR IGNORE INTO vocab_decks (name, kind, source_lang, target_lang)
                    VALUES (?, 'imported', ?, ?)
                    """,
                    (fallback_name, src or "und", tgt or "und"),
                )
                row = conn.execute(
                    "SELECT id FROM vocab_decks WHERE name = ? AND source_lang = ? AND target_lang = ?",
                    (fallback_name, src or "und", tgt or "und"),
                ).fetchone()
                local_deck_id = int(row["id"])

            norm = normalize_term(str(c.get("normalized_word") or word)) or word.casefold()
            state = str(c.get("state") or "new").strip().lower()
            if state not in VALID_STATES:
                state = "new"
            examples_json = _normalize_examples(c.get("examples") or c.get("examples_json"))
            created_at = _normalize_timestamp(c.get("created_at")) or now_iso
            updated_at = _normalize_timestamp(c.get("updated_at")) or now_iso
            next_review_at = _normalize_timestamp(c.get("next_review_at"))
            last_reviewed_at = _normalize_timestamp(c.get("last_reviewed_at"))

            conn.execute(
                """
                INSERT INTO vocab_cards (
                    deck_id, word, normalized_word, lemma, article, plural, translation,
                    grammar_note, explanation, context, examples_json,
                    source_lang, target_lang, state, learning_step, ease_factor,
                    interval_days, repetitions, lapses, stability, difficulty,
                    is_suspended, next_review_at, last_reviewed_at, version,
                    created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(deck_id, normalized_word, target_lang) DO UPDATE SET
                    word = excluded.word,
                    lemma = COALESCE(excluded.lemma, vocab_cards.lemma),
                    article = COALESCE(excluded.article, vocab_cards.article),
                    plural = COALESCE(excluded.plural, vocab_cards.plural),
                    translation = excluded.translation,
                    grammar_note = COALESCE(excluded.grammar_note, vocab_cards.grammar_note),
                    explanation = COALESCE(excluded.explanation, vocab_cards.explanation),
                    context = COALESCE(excluded.context, vocab_cards.context),
                    examples_json = COALESCE(excluded.examples_json, vocab_cards.examples_json),
                    state = excluded.state,
                    learning_step = excluded.learning_step,
                    ease_factor = excluded.ease_factor,
                    interval_days = excluded.interval_days,
                    repetitions = excluded.repetitions,
                    lapses = excluded.lapses,
                    stability = excluded.stability,
                    difficulty = excluded.difficulty,
                    is_suspended = excluded.is_suspended,
                    next_review_at = excluded.next_review_at,
                    last_reviewed_at = excluded.last_reviewed_at,
                    updated_at = excluded.updated_at
                """,
                (
                    local_deck_id,
                    word,
                    norm,
                    c.get("lemma"),
                    c.get("article"),
                    c.get("plural"),
                    translation,
                    c.get("grammar_note"),
                    c.get("explanation"),
                    c.get("context"),
                    examples_json,
                    src,
                    tgt,
                    state,
                    int(c.get("learning_step") or 0),
                    float(c.get("ease_factor") or 2.5),
                    float(c.get("interval_days") or 0.0),
                    int(c.get("repetitions") or 0),
                    int(c.get("lapses") or 0),
                    float(c.get("stability") or 0.0),
                    float(c.get("difficulty") or 0.0),
                    1 if c.get("is_suspended") else 0,
                    next_review_at,
                    last_reviewed_at,
                    int(c.get("version") or 1),
                    created_at,
                    updated_at,
                ),
            )
            row = conn.execute(
                "SELECT id FROM vocab_cards WHERE deck_id = ? AND normalized_word = ? AND target_lang = ?",
                (local_deck_id, norm, tgt),
            ).fetchone()
            local_card_id = int(row["id"])
            if c.get("id") is not None:
                card_id_map[str(c["id"])] = local_card_id
            cards_imported += 1

            if index_personal_dict and src and tgt:
                head = clean_textbook_headword(str(c.get("lemma") or word), c.get("article"))
                if head and is_lexical_candidate(head, src, tgt):
                    personal_candidates.append(
                        {
                            "term": head,
                            "translation": translation,
                            "source_lang": src,
                            "target_lang": tgt,
                            "lemma": head,
                            "article": c.get("article"),
                            "plural": c.get("plural"),
                            "grammar_note": c.get("grammar_note"),
                            "explanation": c.get("explanation"),
                        }
                    )

        if review_logs:
            existing_logs = {
                (int(r["card_id"]), str(r["reviewed_at"]), str(r["grade"]))
                for r in conn.execute("SELECT card_id, reviewed_at, grade FROM vocab_review_logs").fetchall()
            }
            for lg in review_logs:
                raw_card_id = lg.get("card_id") or lg.get("entry_id")
                local_card_id = card_id_map.get(str(raw_card_id)) if raw_card_id is not None else None
                if local_card_id is None:
                    continue
                grade = str(lg.get("grade") or lg.get("rating") or "good").strip().lower()
                if grade not in VALID_GRADES:
                    grade = "good"
                reviewed_at = _normalize_timestamp(lg.get("reviewed_at") or lg.get("created_at")) or now_iso
                key = (local_card_id, reviewed_at, grade)
                if key in existing_logs:
                    continue
                conn.execute(
                    """
                    INSERT INTO vocab_review_logs (
                        card_id, grade, prev_state, new_state,
                        prev_interval_days, new_interval_days,
                        prev_ease_factor, new_ease_factor,
                        prev_repetitions, prev_learning_step, prev_lapses,
                        prev_next_review_at, prev_last_reviewed_at,
                        duration_ms, reviewed_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        local_card_id,
                        grade,
                        str(lg.get("prev_state") or lg.get("state_before") or "new"),
                        str(lg.get("new_state") or lg.get("state_after") or "review"),
                        float(lg.get("prev_interval_days") or lg.get("interval_before") or 0.0),
                        float(lg.get("new_interval_days") or lg.get("interval_after") or 0.0),
                        float(lg.get("prev_ease_factor") or lg.get("ease_before") or 2.5),
                        float(lg.get("new_ease_factor") or lg.get("ease_after") or 2.5),
                        int(lg.get("prev_repetitions") or 0),
                        int(lg.get("prev_learning_step") or 0),
                        int(lg.get("prev_lapses") or 0),
                        _normalize_timestamp(lg.get("prev_next_review_at")),
                        _normalize_timestamp(lg.get("prev_last_reviewed_at")),
                        lg.get("duration_ms"),
                        reviewed_at,
                    ),
                )
                existing_logs.add(key)
                logs_imported += 1

        conn.commit()
    finally:
        conn.close()

    personal_indexed = 0
    if index_personal_dict and personal_candidates:
        for item in personal_candidates:
            res = upsert_personal_entry_sync(
                input_text=item["term"],
                source_lang=item["source_lang"],
                target_lang=item["target_lang"],
                translation=item["translation"],
                provider="vocab_import",
                lemma=item["lemma"],
                article=item["article"],
                plural=item["plural"],
                grammar_note=item["grammar_note"],
                explanation=item["explanation"],
                enrichment_level=2,
                has_context=True,
                db_path=db_path,
            )
            if res is not None:
                personal_indexed += 1

    return {
        "decks_imported": decks_imported,
        "cards_imported": cards_imported,
        "logs_imported": logs_imported,
        "personal_indexed": personal_indexed,
    }


def get_vocab_stats_sync(db_path: Path | None = None) -> dict[str, Any]:
    now_iso = _iso_utc(_utc_now())
    conn = open_dict_conn(db_path)
    try:
        ensure_dict_schema_sync(conn)
        row = conn.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM vocab_decks) AS decks,
                COUNT(*) AS cards,
                SUM(CASE WHEN state = 'new' AND is_suspended = 0 THEN 1 ELSE 0 END) AS new_cards,
                SUM(CASE WHEN state IN ('learning', 'relearning') AND is_suspended = 0 THEN 1 ELSE 0 END) AS learning_cards,
                SUM(CASE WHEN state = 'review' AND is_suspended = 0 THEN 1 ELSE 0 END) AS review_cards,
                SUM(CASE WHEN is_suspended = 0 AND state != 'new' AND (next_review_at IS NULL OR next_review_at <= ?) THEN 1 ELSE 0 END) AS due_cards,
                (SELECT COUNT(*) FROM vocab_review_logs) AS review_logs
            FROM vocab_cards
            """,
            (now_iso,),
        ).fetchone()
        return {
            "decks": int(row["decks"] or 0),
            "cards": int(row["cards"] or 0),
            "new_cards": int(row["new_cards"] or 0),
            "learning_cards": int(row["learning_cards"] or 0),
            "review_cards": int(row["review_cards"] or 0),
            "due_cards": int(row["due_cards"] or 0),
            "review_logs": int(row["review_logs"] or 0),
        }
    finally:
        conn.close()


# Async wrappers for FastAPI
async def get_vocab_settings() -> dict[str, Any]:
    return await asyncio.to_thread(get_vocab_settings_sync)


async def update_vocab_settings(**kwargs: Any) -> dict[str, Any]:
    return await asyncio.to_thread(update_vocab_settings_sync, **kwargs)


async def list_decks(**kwargs: Any) -> list[dict[str, Any]]:
    return await asyncio.to_thread(list_decks_sync, **kwargs)


async def create_deck(**kwargs: Any) -> dict[str, Any]:
    return await asyncio.to_thread(create_deck_sync, **kwargs)


async def update_deck(deck_id: int, **kwargs: Any) -> dict[str, Any] | None:
    return await asyncio.to_thread(update_deck_sync, deck_id, **kwargs)


async def delete_deck(deck_id: int) -> bool:
    return await asyncio.to_thread(delete_deck_sync, deck_id)


async def list_cards(**kwargs: Any) -> dict[str, Any]:
    return await asyncio.to_thread(list_cards_sync, **kwargs)


async def create_card(**kwargs: Any) -> dict[str, Any]:
    return await asyncio.to_thread(create_card_sync, **kwargs)


async def update_card(card_id: int, **kwargs: Any) -> dict[str, Any] | None:
    return await asyncio.to_thread(update_card_sync, card_id, **kwargs)


async def delete_card(card_id: int) -> bool:
    return await asyncio.to_thread(delete_card_sync, card_id)


async def review_card(card_id: int, grade: str, duration_ms: int | None = None) -> dict[str, Any] | None:
    return await asyncio.to_thread(review_card_sync, card_id, grade, duration_ms=duration_ms)


async def undo_review(log_id: int) -> dict[str, Any] | None:
    return await asyncio.to_thread(undo_review_sync, log_id)


async def get_study_queue(**kwargs: Any) -> dict[str, Any]:
    return await asyncio.to_thread(get_study_queue_sync, **kwargs)


async def import_srs_bundle(**kwargs: Any) -> dict[str, Any]:
    return await asyncio.to_thread(import_srs_bundle_sync, **kwargs)


async def get_vocab_stats() -> dict[str, Any]:
    return await asyncio.to_thread(get_vocab_stats_sync)
