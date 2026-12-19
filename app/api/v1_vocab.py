from __future__ import annotations

import sqlite3
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from app.core.auth import require_auth
from app.dictionaries.srs import (
    create_card,
    create_deck,
    delete_card,
    delete_deck,
    get_study_queue,
    get_vocab_settings,
    get_vocab_stats,
    import_srs_bundle,
    list_cards,
    list_decks,
    review_card,
    undo_review,
    update_card,
    update_deck,
    update_vocab_settings,
)

router = APIRouter(prefix="/v1/vocab", tags=["vocabulary"])


class DeckCreateBody(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    source_lang: str = Field(..., min_length=2, max_length=12)
    target_lang: str = Field(..., min_length=2, max_length=12)
    description: str | None = None
    kind: str = "custom"
    is_default: bool = False


class DeckUpdateBody(BaseModel):
    name: str | None = None
    description: str | None = None
    kind: str | None = None


class CardCreateBody(BaseModel):
    deck_id: int
    word: str = Field(..., min_length=1, max_length=500)
    translation: str = Field(..., min_length=1, max_length=2000)
    source_lang: str | None = None
    target_lang: str | None = None
    lemma: str | None = None
    article: str | None = None
    plural: str | None = None
    grammar_note: str | None = None
    explanation: str | None = None
    context: str | None = None
    examples: Any = None
    index_personal_dict: bool = True


class CardUpdateBody(BaseModel):
    deck_id: int | None = None
    word: str | None = None
    translation: str | None = None
    lemma: str | None = None
    article: str | None = None
    plural: str | None = None
    grammar_note: str | None = None
    explanation: str | None = None
    context: str | None = None
    examples: Any = None
    is_suspended: bool | None = None


class ReviewBody(BaseModel):
    grade: str = Field(..., pattern="^(again|hard|good|easy)$")
    duration_ms: int | None = Field(default=None, ge=0, le=3_600_000)


class SettingsUpdateBody(BaseModel):
    new_cards_per_day: int | None = Field(default=None, ge=0, le=1000)
    max_reviews_per_day: int | None = Field(default=None, ge=0, le=5000)
    learning_steps: list[int] | None = None
    relearning_steps: list[int] | None = None


class ImportBundleBody(BaseModel):
    decks: list[dict[str, Any]] = Field(default_factory=list)
    cards: list[dict[str, Any]] = Field(default_factory=list)
    review_logs: list[dict[str, Any]] | None = None
    index_personal_dict: bool = True


@router.get("/stats")
async def vocab_stats(_auth=Depends(require_auth("read"))):
    return await get_vocab_stats()


@router.get("/settings")
async def vocab_get_settings(_auth=Depends(require_auth("read"))):
    return await get_vocab_settings()


@router.put("/settings")
async def vocab_update_settings(
    body: SettingsUpdateBody,
    _auth=Depends(require_auth("admin", protected_in_split=True)),
):
    return await update_vocab_settings(
        new_cards_per_day=body.new_cards_per_day,
        max_reviews_per_day=body.max_reviews_per_day,
        learning_steps=body.learning_steps,
        relearning_steps=body.relearning_steps,
    )


@router.get("/decks")
async def vocab_list_decks(
    source_lang: str | None = Query(default=None),
    target_lang: str | None = Query(default=None),
    _auth=Depends(require_auth("read")),
):
    return {"decks": await list_decks(source_lang=source_lang, target_lang=target_lang)}


@router.post("/decks", status_code=201)
async def vocab_create_deck(
    body: DeckCreateBody,
    _auth=Depends(require_auth("admin", protected_in_split=True)),
):
    try:
        return await create_deck(
            name=body.name,
            source_lang=body.source_lang,
            target_lang=body.target_lang,
            description=body.description,
            kind=body.kind,
            is_default=body.is_default,
        )
    except sqlite3.IntegrityError as exc:
        raise HTTPException(status_code=409, detail="A deck with that name and language pair already exists") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.patch("/decks/{deck_id}")
async def vocab_update_deck(
    deck_id: int,
    body: DeckUpdateBody,
    _auth=Depends(require_auth("admin", protected_in_split=True)),
):
    updated = await update_deck(deck_id, name=body.name, description=body.description, kind=body.kind)
    if not updated:
        raise HTTPException(status_code=404, detail="Deck not found")
    return updated


@router.delete("/decks/{deck_id}")
async def vocab_delete_deck(
    deck_id: int,
    _auth=Depends(require_auth("admin", protected_in_split=True)),
):
    ok = await delete_deck(deck_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Deck not found")
    return {"deleted": True, "id": deck_id}


@router.get("/cards")
async def vocab_list_cards(
    deck_id: int | None = Query(default=None),
    state: str | None = Query(default=None),
    due_only: bool = Query(default=False),
    q: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    _auth=Depends(require_auth("read")),
):
    return await list_cards(
        deck_id=deck_id,
        state=state,
        due_only=due_only,
        q=q,
        limit=limit,
        offset=offset,
    )


@router.post("/cards", status_code=201)
async def vocab_create_card(
    body: CardCreateBody,
    _auth=Depends(require_auth("admin", protected_in_split=True)),
):
    try:
        return await create_card(
            deck_id=body.deck_id,
            word=body.word,
            translation=body.translation,
            source_lang=body.source_lang,
            target_lang=body.target_lang,
            lemma=body.lemma,
            article=body.article,
            plural=body.plural,
            grammar_note=body.grammar_note,
            explanation=body.explanation,
            context=body.context,
            examples=body.examples,
            index_personal_dict=body.index_personal_dict,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.patch("/cards/{card_id}")
async def vocab_update_card(
    card_id: int,
    body: CardUpdateBody,
    _auth=Depends(require_auth("admin", protected_in_split=True)),
):
    updated = await update_card(
        card_id,
        deck_id=body.deck_id,
        word=body.word,
        translation=body.translation,
        lemma=body.lemma,
        article=body.article,
        plural=body.plural,
        grammar_note=body.grammar_note,
        explanation=body.explanation,
        context=body.context,
        examples=body.examples,
        is_suspended=body.is_suspended,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Card not found")
    return updated


@router.delete("/cards/{card_id}")
async def vocab_delete_card(
    card_id: int,
    _auth=Depends(require_auth("admin", protected_in_split=True)),
):
    ok = await delete_card(card_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Card not found")
    return {"deleted": True, "id": card_id}


@router.get("/study-queue")
async def vocab_study_queue(
    deck_id: int | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=200),
    _auth=Depends(require_auth("read")),
):
    return await get_study_queue(deck_id=deck_id, limit=limit)


@router.post("/cards/{card_id}/review")
async def vocab_review_card(
    card_id: int,
    body: ReviewBody,
    _auth=Depends(require_auth("admin", protected_in_split=True)),
):
    try:
        res = await review_card(card_id, body.grade, duration_ms=body.duration_ms)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not res:
        raise HTTPException(status_code=404, detail="Card not found")
    return res


@router.post("/reviews/{log_id}/undo")
async def vocab_undo_review(
    log_id: int,
    _auth=Depends(require_auth("admin", protected_in_split=True)),
):
    res = await undo_review(log_id)
    if not res:
        raise HTTPException(status_code=404, detail="Review log not found")
    return res


@router.post("/import")
async def vocab_import_bundle(
    body: ImportBundleBody,
    _auth=Depends(require_auth("admin", protected_in_split=True)),
):
    return await import_srs_bundle(
        decks=body.decks,
        cards=body.cards,
        review_logs=body.review_logs,
        index_personal_dict=body.index_personal_dict,
    )
