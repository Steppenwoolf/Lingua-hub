from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.api import v1_benchmarks
from app.main import app
from benchmarks.scoring import score_passage_deterministic, score_word_deterministic


def test_scoring_language_aware():
    # Non-Cyrillic target (en -> fr) must NOT fail Cyrillic purity check
    raw = json.dumps(
        {
            "translation": "contrat",
            "lemma": "contract",
            "article": None,
            "plural": "contracts",
            "grammar_note": "noun",
            "explanation": "legal binding agreement between parties",
        }
    )
    res = score_word_deterministic(raw, {"lemma": "contract", "article": None}, source_lang="en", target_lang="fr", source_term="contract")
    assert res["raw_json_ok"] is True
    assert res["target_lang_purity"] is True
    assert res["det_score_40"] == 40

    # Single-paragraph custom passage passes when expected_paragraphs=1
    ps = score_passage_deterministic("Це короткий тестовий переклад.", [], expected_paragraphs=1)
    assert ps["paragraph_ok"] is True
    assert ps["det_score_20"] == 20


def test_benchmarks_api_crud_and_existing_results(tmp_path: Path, monkeypatch):
    bench_dir = tmp_path / "benchmarks"
    datasets_dir = bench_dir / "datasets"
    results_dir = bench_dir / "results"
    bench_dir.mkdir()
    datasets_dir.mkdir()
    results_dir.mkdir()

    # Seed a read-only root dataset & a saved result with yesterday's date
    root_ds = {
        "dataset_id": "de_uk_v1",
        "version": "1.0.0",
        "source_lang": "de",
        "target_lang": "uk",
        "words": [{"id": "w01", "term": "Vertrag", "tier": "B2", "expected": {"lemma": "Vertrag", "article": "der"}}],
        "passage": {"id": "p01", "text": "Hallo Welt.", "glossary": [], "traps": []},
    }
    (bench_dir / "dataset_de_uk_v1.json").write_text(json.dumps(root_ds), encoding="utf-8")
    (results_dir / "20261218_210435Z_sample.json").write_text(
        json.dumps(
            {
                "dataset_id": "de_uk_v1",
                "profile": "sample-model",
                "model_id": "sample-model",
                "timestamp": "20261218_210435Z",
                "summary": {
                    "word_count": 1,
                    "word_det_avg_40": 38.0,
                    "raw_json_rate_pct": 100.0,
                    "repaired_json_rate_pct": 100.0,
                    "article_rate_pct": 100.0,
                    "purity_rate_pct": 100.0,
                    "word_avg_time_s": 2.1,
                    "passage_det_20": 20,
                    "passage_glossary_hits": 0,
                    "passage_glossary_total": 0,
                    "passage_time_s": 5.0,
                    "avg_tps": 55.0,
                },
                "words": [],
                "passage": {"translated_text": "Привіт, світе."},
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(v1_benchmarks, "BENCH_DIR", bench_dir)
    monkeypatch.setattr(v1_benchmarks, "DATASETS_DIR", datasets_dir)
    monkeypatch.setattr(v1_benchmarks, "RESULTS_DIR", results_dir)

    client = TestClient(app)

    # List datasets
    r = client.get("/v1/benchmarks/datasets")
    assert r.status_code == 200
    assert r.json()["items"][0]["dataset_id"] == "de_uk_v1"
    assert r.json()["items"][0]["readonly"] is True

    # Cannot delete or overwrite root dataset
    assert client.delete("/v1/benchmarks/datasets/de_uk_v1").status_code == 403
    assert client.put("/v1/benchmarks/datasets/de_uk_v1", json={**root_ds}).status_code == 409

    # Create & read & delete custom dataset
    custom = {
        "dataset_id": "en_fr_custom",
        "name": "English to French Test",
        "source_lang": "en",
        "target_lang": "fr",
        "words": [{"term": "liability", "tier": "C1"}],
        "passage": {"text": "The court ruled today.", "glossary": [{"source": "court", "target": "tribunal"}]},
    }
    rc = client.put("/v1/benchmarks/datasets/en_fr_custom", json=custom)
    assert rc.status_code == 200
    assert rc.json()["readonly"] is False

    # Path traversal rejected
    assert client.get("/v1/benchmarks/datasets/..%2Fsecret").status_code in (400, 404)
    assert client.get("/v1/benchmarks/results/..secret.json").status_code == 400

    # List results & detail
    rr = client.get("/v1/benchmarks/results")
    assert rr.status_code == 200
    row = rr.json()["items"][0]
    assert row["date"] == "2026-12-18 21:04"
    assert client.get(f"/v1/benchmarks/results/{row['filename']}").status_code == 200

    # Delete custom dataset
    assert client.delete("/v1/benchmarks/datasets/en_fr_custom").status_code == 200
    assert client.get("/v1/benchmarks/datasets/en_fr_custom").status_code == 404
