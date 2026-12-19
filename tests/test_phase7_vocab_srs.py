from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from app.dictionaries.srs import (
    clean_textbook_headword,
    compute_next_schedule,
    create_card_sync,
    create_deck_sync,
    delete_card_sync,
    delete_deck_sync,
    get_study_queue_sync,
    get_vocab_stats_sync,
    import_srs_bundle_sync,
    list_cards_sync,
    list_decks_sync,
    review_card_sync,
    undo_review_sync,
)
from app.dictionaries.store import init_dictionary_db_sync


def test_clean_textbook_headword():
    assert clean_textbook_headword("Flexibilität (Sg.)") == "Flexibilität"
    assert clean_textbook_headword("sich kümmern (um + A.)") == "sich kümmern"
    assert clean_textbook_headword("das/der Start-up, -s") == "Start-up"
    assert clean_textbook_headword("den Überblick (über + A.) … verlieren/behalten") == "den Überblick verlieren"


def test_srs_crud_verbatim_and_undo(tmp_path: Path):
    db = tmp_path / "dicts.db"
    init_dictionary_db_sync(db)

    deck = create_deck_sync(name="B2 Kapitel 1", source_lang="de", target_lang="uk", db_path=db)
    assert deck["id"] > 0

    # Idiom with parentheses & ellipsis must be accepted verbatim as a study card
    card = create_card_sync(
        deck_id=deck["id"],
        word="den Überblick (über + A.) … verlieren/behalten",
        translation="втрачати / зберігати загальну картину",
        grammar_note="Redewendung",
        index_personal_dict=True,
        db_path=db,
    )
    assert card["word"] == "den Überblick (über + A.) … verlieren/behalten"
    assert card["state"] == "new"

    listed = list_cards_sync(deck_id=deck["id"], db_path=db)
    assert listed["total"] == 1

    q = get_study_queue_sync(deck_id=deck["id"], limit=10, db_path=db)
    assert len(q["items"]) == 1

    r1 = review_card_sync(card["id"], "good", duration_ms=1200, db_path=db)
    assert r1 is not None
    assert r1["card"]["state"] == "learning"

    r2 = review_card_sync(card["id"], "good", duration_ms=900, db_path=db)
    assert r2 is not None
    assert r2["card"]["state"] == "review"
    assert r2["card"]["interval_days"] == 1.0

    undone = undo_review_sync(r2["log_id"], db_path=db)
    assert undone is not None
    assert undone["card"]["state"] == "learning"

    assert delete_card_sync(card["id"], db_path=db) is True
    assert delete_deck_sync(deck["id"], db_path=db) is True


def test_compute_next_schedule_review_transitions():
    now = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
    nxt_again = compute_next_schedule(
        state="review",
        learning_step=0,
        ease_factor=2.5,
        interval_days=10.0,
        repetitions=3,
        lapses=0,
        grade="again",
        learning_steps=[1, 10],
        relearning_steps=[10],
        now=now,
    )
    assert nxt_again["state"] == "relearning"
    assert nxt_again["lapses"] == 1
    assert nxt_again["ease_factor"] == 2.3

    nxt_easy = compute_next_schedule(
        state="review",
        learning_step=0,
        ease_factor=2.5,
        interval_days=10.0,
        repetitions=3,
        lapses=0,
        grade="easy",
        learning_steps=[1, 10],
        relearning_steps=[10],
        now=now,
    )
    assert nxt_easy["state"] == "review"
    assert nxt_easy["interval_days"] > 25.0
    assert nxt_easy["ease_factor"] == 2.65


def test_import_srs_bundle_idempotent(tmp_path: Path):
    db = tmp_path / "dicts.db"
    init_dictionary_db_sync(db)

    decks = [{"id": 10, "name": "B1 Kapitel 1", "source_lang": "de", "target_lang": "uk"}]
    cards = [
        {
            "id": 101,
            "deck_id": 10,
            "word": "Flexibilität (Sg.)",
            "translation": "гнучкість",
            "source_lang": "de",
            "target_lang": "uk",
            "state": "review",
            "interval_days": 5.0,
            "ease_factor": 2.6,
            "repetitions": 2,
            "next_review_at": "2026-12-01T10:00:00+00:00",
        }
    ]
    logs = [
        {
            "id": 1,
            "entry_id": 101,
            "grade": "good",
            "prev_state": "learning",
            "new_state": "review",
            "reviewed_at": "2026-11-26T10:00:00+00:00",
        }
    ]
    res1 = import_srs_bundle_sync(decks=decks, cards=cards, review_logs=logs, db_path=db)
    assert res1["decks_imported"] == 1
    assert res1["cards_imported"] == 1
    assert res1["logs_imported"] == 1

    res2 = import_srs_bundle_sync(decks=decks, cards=cards, review_logs=logs, db_path=db)
    assert res2["logs_imported"] == 0

    stats = get_vocab_stats_sync(db_path=db)
    assert stats["decks"] == 1
    assert stats["cards"] == 1
    assert stats["review_cards"] == 1
    assert stats["review_logs"] == 1

    deck_rows = list_decks_sync(db_path=db)
    assert deck_rows[0]["due_cards"] == 1
