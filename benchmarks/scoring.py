from __future__ import annotations

import json
import re
from typing import Any

from app.providers.base import extract_json_object, strip_thought_blocks

_CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
_CYRILLIC_LANGS = frozenset({"uk", "ua", "ru", "bg", "sr", "be", "mk"})
_REQUIRED_WORD_KEYS = ("translation", "lemma", "article", "plural", "grammar_note", "explanation")


def score_word_deterministic(
    raw_output: str,
    expected: dict[str, Any],
    *,
    source_lang: str = "de",
    target_lang: str = "uk",
    source_term: str = "",
) -> dict[str, Any]:
    """Score a word_deep_analyze response deterministically (max 40 pts).

    Strictly tests raw json.loads() BEFORE any repair pass so syntax errors like
    `.` instead of `,` are penalized transparently.
    """
    cleaned = strip_thought_blocks(raw_output or "")

    # 1. Strict raw JSON validity (10 pts)
    raw_obj: dict[str, Any] | None = None
    raw_json_ok = False
    try:
        candidate = json.loads(cleaned)
        if isinstance(candidate, dict):
            raw_obj = candidate
            raw_json_ok = True
    except json.JSONDecodeError:
        raw_json_ok = False

    # 2. Repaired JSON validity (fallback to extract_json_object, 4 pts if only repaired succeeds)
    obj = raw_obj if raw_obj is not None else extract_json_object(raw_output or "")
    repaired_json_ok = obj is not None

    if raw_json_ok:
        json_pts = 10
    elif repaired_json_ok:
        json_pts = 4
    else:
        json_pts = 0

    if not obj:
        return {
            "raw_json_ok": False,
            "repaired_json_ok": False,
            "schema_ok": False,
            "target_lang_purity": False,
            "article_ok": False,
            "lemma_ok": False,
            "plural_ok": False,
            "has_explanation": False,
            "det_score_40": 0,
            "parsed": None,
        }

    # 3. Schema completeness (6 pts)
    present_keys = [k for k in _REQUIRED_WORD_KEYS if k in obj]
    schema_ok = len(present_keys) == len(_REQUIRED_WORD_KEYS)
    schema_pts = round(6 * len(present_keys) / len(_REQUIRED_WORD_KEYS))

    translation = str(obj.get("translation") or "").strip()
    lemma = str(obj.get("lemma") or "").strip() if obj.get("lemma") is not None else ""
    article = str(obj.get("article") or "").strip().lower() if obj.get("article") is not None else ""
    plural = str(obj.get("plural") or "").strip() if obj.get("plural") is not None else ""
    explanation = str(obj.get("explanation") or "").strip() if obj.get("explanation") is not None else ""

    # 4. Target/Source language purity (8 pts): script-aware for Cyrillic targets, non-empty otherwise
    src_l = (source_lang or "").strip().lower()
    tgt_l = (target_lang or "").strip().lower()
    src_is_cyr = src_l in _CYRILLIC_LANGS
    tgt_is_cyr = tgt_l in _CYRILLIC_LANGS
    if tgt_is_cyr and not src_is_cyr:
        tr_ok = bool(_CYRILLIC_RE.search(translation))
        lemma_clean = not bool(_CYRILLIC_RE.search(lemma))
        plural_clean = not bool(_CYRILLIC_RE.search(plural))
    else:
        term_cf = (source_term or "").strip().casefold()
        tr_ok = bool(translation) and (not term_cf or translation.casefold() != term_cf)
        lemma_clean = True
        plural_clean = True
    target_lang_purity = tr_ok and lemma_clean and plural_clean
    purity_pts = (4 if tr_ok else 0) + (2 if lemma_clean else 0) + (2 if plural_clean else 0)

    # 5. Morphological accuracy (12 pts: article 5, lemma 4, plural 3)
    exp_art = expected.get("article")
    if exp_art is None:
        article_ok = not article or article in ("null", "none")
    else:
        article_ok = article == exp_art.lower()
    art_pts = 5 if article_ok else 0

    exp_lemma = (expected.get("lemma") or "").strip().casefold()
    if not exp_lemma:
        lemma_ok = bool(lemma)
    else:
        lemma_ok = bool(lemma) and (exp_lemma in lemma.casefold() or lemma.casefold() in exp_lemma)
    lemma_pts = 4 if lemma_ok else 0

    exp_pl = expected.get("plural_contains")
    if exp_pl is None:
        plural_ok = True
        pl_pts = 3
    else:
        plural_ok = bool(plural) and (exp_pl.casefold() in plural.casefold() or plural.strip() == "-")
        pl_pts = 3 if plural_ok else 0

    # 6. Explanation present (4 pts)
    has_explanation = len(explanation) >= 8
    exp_pts = 4 if has_explanation else 0

    det_score = json_pts + schema_pts + purity_pts + art_pts + lemma_pts + pl_pts + exp_pts
    return {
        "raw_json_ok": raw_json_ok,
        "repaired_json_ok": repaired_json_ok,
        "schema_ok": schema_ok,
        "target_lang_purity": target_lang_purity,
        "article_ok": article_ok,
        "lemma_ok": lemma_ok,
        "plural_ok": plural_ok,
        "has_explanation": has_explanation,
        "det_score_40": min(40, det_score),
        "parsed": obj,
    }


def score_passage_deterministic(
    output_text: str,
    glossary: list[dict[str, str]],
    *,
    expected_paragraphs: int | None = None,
) -> dict[str, Any]:
    """Score a passage translation deterministically (max 20 pts)."""
    text = strip_thought_blocks(output_text or "").strip()
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    min_paras = expected_paragraphs if expected_paragraphs is not None else 2
    paragraph_ok = len(paras) >= min_paras if min_paras > 0 else bool(text)
    para_pts = 4 if paragraph_ok else (2 if text else 0)

    # Generic hyphen line-break check (word-hyphen-space or dangling lowercase hyphenation)
    hyphen_clean_ok = not bool(re.search(r"[a-zäöüß]-\s+[a-zäöüß]", text))
    hyphen_pts = 4 if hyphen_clean_ok else 0

    # Check glossary adherence (fuzzy substring / root match)
    lo = text.casefold()
    hits = 0
    details: list[dict[str, Any]] = []
    for item in glossary:
        tgt = item["target"].strip()
        tgt_lo = tgt.casefold()
        found = tgt_lo in lo
        if not found:
            # Check significant stems (>=5 chars)
            stems = [w[:5] for w in tgt_lo.split() if len(w) >= 5]
            found = bool(stems) and all(s in lo for s in stems)
        if found:
            hits += 1
        details.append({"source": item["source"], "target": tgt, "hit": found})
    glossary_pts = round(12 * hits / len(glossary)) if glossary else 12

    return {
        "paragraph_count": len(paras),
        "paragraph_ok": paragraph_ok,
        "hyphen_clean_ok": hyphen_clean_ok,
        "glossary_hits": hits,
        "glossary_total": len(glossary),
        "glossary_details": details,
        "det_score_20": min(20, para_pts + hyphen_pts + glossary_pts),
    }


def build_judge_prompt(
    *,
    kind: str,
    source_text: str,
    model_output: str,
    traps: list[str] | None = None,
) -> str:
    """Prompt template for optional independent LLM judge (e.g., Gemini Cloud)."""
    if kind == "word":
        return (
            "Grade this DE→UK morphological word analysis out of 60 points.\n"
            f"Source word: {source_text}\n"
            f"Model output:\n{model_output}\n\n"
            "Return ONLY valid JSON: "
            '{"accuracy_25": int, "grammar_note_quality_15": int, "explanation_quality_20": int, "total_60": int, "comment": str}'
        )
    traps_block = "\n".join(f"- {t}" for t in (traps or []))
    return (
        "Grade this DE→UK journalistic translation (FAZ) out of 80 points.\n"
        f"Source German:\n{source_text}\n\n"
        f"Ukrainian translation:\n{model_output}\n\n"
        f"Key linguistic traps to verify:\n{traps_block}\n\n"
        "Return ONLY valid JSON: "
        '{"konjunktiv_and_evidentiality_25": int, "legal_terminology_20": int, "fluency_style_20": int, "names_and_completeness_15": int, "total_80": int, "comment": str}'
    )
