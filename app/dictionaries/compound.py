from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from app import config
from app.dictionaries.store import normalize_term, open_dict_conn, parse_translations_field

COMPOUND_LANGS = {"de", "nl", "sv", "da", "no", "fi"}
_GERMANIC_FUGEN = ("", "s", "es", "n", "en", "er", "e")
_MIN_WORD_LEN = 8
_MIN_PART_LEN = 3


def _fetch_matching_lemmas(conn: Any, src: str, tgt: str, candidates: set[str]) -> dict[str, dict[str, Any]]:
    """Fetch known dictionary rows for a batch of candidate component lemmas in one SQL query."""
    if not candidates:
        return {}
    cand_list = list(candidates)
    out: dict[str, dict[str, Any]] = {}
    # Chunk to stay safely below SQLite's bind parameter limit
    for idx in range(0, len(cand_list), 400):
        chunk = cand_list[idx : idx + 400]
        placeholders = ",".join("?" * len(chunk))
        rows = conn.execute(
            f"""
            SELECT e.lemma, e.lemma_norm, e.pos, e.article, e.plural, e.translations_json, s.priority
            FROM dict_entries e
            JOIN dict_sources s ON s.id = e.source_id
            WHERE e.source_lang = ? AND e.target_lang = ? AND e.lemma_norm IN ({placeholders})
            ORDER BY s.priority ASC, e.enrichment_level DESC, e.id ASC
            """,
            (src, tgt, *chunk),
        ).fetchall()
        for r in rows:
            ln = str(r["lemma_norm"])
            if ln in out:
                continue
            trs = [t["text"] for t in parse_translations_field(r["translations_json"])]
            if not trs:
                continue
            out[ln] = {
                "lemma": str(r["lemma"]),
                "lemma_norm": ln,
                "pos": r["pos"],
                "article": r["article"],
                "plural": r["plural"],
                "translation": trs[0],
                "translations": trs[:3],
            }
    return out


def _generate_candidate_splits(word_norm: str, fugen_list: tuple[str, ...]) -> list[tuple[str, str, str]]:
    """Return all valid (left, fugen, right) splits sorted by longest right head-component."""
    n = len(word_norm)
    splits: list[tuple[str, str, str]] = []
    # Iterate split point so longest right part comes first (German head noun is rightmost)
    for split_i in range(_MIN_PART_LEN, n - _MIN_PART_LEN + 1):
        left = word_norm[:split_i]
        rest = word_norm[split_i:]
        for fg in fugen_list:
            if fg:
                if not rest.startswith(fg):
                    continue
                right = rest[len(fg) :]
            else:
                right = rest
            if len(right) >= _MIN_PART_LEN:
                splits.append((left, fg, right))
    splits.sort(key=lambda item: len(item[2]), reverse=True)
    return splits


def split_compound_sync(
    word: str,
    source_lang: str,
    target_lang: str,
    *,
    db_path: Path | None = None,
    max_depth: int = 3,
) -> dict[str, Any] | None:
    """Offline fallback decompounder using local dictionaries.db (never overrides online LLM)."""
    src = source_lang.strip().lower()
    tgt = target_lang.strip().lower()
    if src not in COMPOUND_LANGS or not tgt or tgt == "auto" or src == tgt:
        return None
    if len(word.split()) != 1:
        return None
    word_norm = normalize_term(word)
    if len(word_norm) < _MIN_WORD_LEN or not word_norm.isalpha():
        return None

    path = db_path or config.DICTIONARIES_DB_PATH
    if not path.exists():
        return None

    fugen = _GERMANIC_FUGEN if src != "fi" else ("",)
    conn = open_dict_conn(path)
    try:
        memo: dict[str, list[dict[str, Any]] | None] = {}

        def _solve(token: str, depth: int) -> list[dict[str, Any]] | None:
            if token in memo:
                return memo[token]
            splits = _generate_candidate_splits(token, fugen)
            if not splits:
                memo[token] = None
                return None

            all_parts: set[str] = set()
            for left, _, right in splits:
                all_parts.add(left)
                all_parts.add(right)
            known = _fetch_matching_lemmas(conn, src, tgt, all_parts)

            # First pass: clean 2-part split where both left & right exist in dictionary
            for left, _, right in splits:
                if left in known and right in known:
                    res = [known[left], known[right]]
                    memo[token] = res
                    return res

            # Second pass (depth > 1): left is compound and right head noun is known
            if depth > 1:
                for left, _, right in splits:
                    if len(left) >= _MIN_WORD_LEN and right in known:
                        sub = _solve(left, depth - 1)
                        if sub:
                            res = [*sub, known[right]]
                            memo[token] = res
                            return res

            memo[token] = None
            return None

        parts = _solve(word_norm, max_depth)
        if not parts or len(parts) < 2:
            return None

        head = parts[-1]
        breakdown = " + ".join(f"{p['lemma']} ({p['translation']})" for p in parts)
        synth_trans = " + ".join(p["translation"] for p in parts)
        return {
            "translation": synth_trans,
            "lemma": word.strip(),
            "article": head.get("article"),
            "plural": head.get("plural"),
            "grammar_note": f"compound ({len(parts)} parts, offline fallback)",
            "explanation": breakdown,
            "components": parts,
            "is_compound_fallback": True,
        }
    finally:
        conn.close()


async def split_compound(word: str, source_lang: str, target_lang: str) -> dict[str, Any] | None:
    return await asyncio.to_thread(split_compound_sync, word, source_lang, target_lang)
