from __future__ import annotations

import gzip
import io
import json
import struct
import time
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import config
from app.core.auth import invalidate_api_key_cache
from app.db import (
    get_chunk_cache,
    get_chunk_cache_count,
    get_db,
    get_quick_cache,
    get_quick_cache_count,
    init_db,
    prune_caches,
    set_chunk_cache,
    set_quick_cache,
)
from app.dictionaries.importers import import_kaikki_file_sync, import_stardict_zip_sync, resolve_kaikki_download
from app.dictionaries.store import init_dictionary_db, lookup_word
from app.main import app
from app.providers.registry import provider_registry


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(config, "SOURCE_PDF_DIR", tmp_path / "source_pdfs")
    monkeypatch.setattr(config, "ASSETS_DIR", tmp_path / "assets")
    monkeypatch.setattr(config, "EXPORTS_DIR", tmp_path / "exports")
    monkeypatch.setattr(config, "DICTIONARIES_DIR", tmp_path / "dictionaries")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "lingua_hub.db")
    monkeypatch.setattr(config, "DICTIONARIES_DB_PATH", tmp_path / "dictionaries.db")
    monkeypatch.setattr(config, "AUTH_MODE", "open")
    monkeypatch.setattr(config, "INTERNAL_API_TOKEN", "test-internal-secret")
    provider_registry.invalidate()
    invalidate_api_key_cache()
    return tmp_path


@pytest.mark.asyncio
async def test_cache_ttl_and_max_entries_pruning(isolated_env: Path, monkeypatch: pytest.MonkeyPatch):
    await init_db()
    monkeypatch.setattr(config, "QUICK_CACHE_MAX_ENTRIES", 3)
    monkeypatch.setattr(config, "QUICK_CACHE_TTL_DAYS", 10)
    monkeypatch.setattr(config, "CHUNK_CACHE_MAX_ENTRIES", 2)
    monkeypatch.setattr(config, "CHUNK_CACHE_TTL_DAYS", 5)

    # Seed expired + valid quick cache rows
    old_ms = int((time.time() - 20 * 86400) * 1000)
    async with get_db() as conn:
        await conn.execute(
            "INSERT INTO quick_translation_cache VALUES (?, 'de', 'uk', 'fast', 'p', ?, ?)",
            ("expired_q", json.dumps({"translation": "старе"}), old_ms),
        )
        await conn.commit()

    assert await get_quick_cache("expired_q") is None

    for idx in range(5):
        await set_quick_cache(f"q_{idx}", "de", "uk", "fast", "p", {"translation": f"w{idx}"})
        async with get_db() as conn:
            await conn.execute("UPDATE quick_translation_cache SET created_at = ? WHERE hash = ?", (1000000000000 + idx * 1000, f"q_{idx}"))
            await conn.commit()

    monkeypatch.setattr(config, "QUICK_CACHE_TTL_DAYS", 0)
    res = await prune_caches()
    assert res["deleted_quick"] == 2
    assert await get_quick_cache_count() == 3
    assert await get_quick_cache("q_0") is None
    assert await get_quick_cache("q_4") is not None

    # Seed expired + overflow chunk cache rows
    async with get_db() as conn:
        await conn.execute(
            "INSERT INTO chunk_translation_cache (cache_key, translated_text, model_id, created_at) VALUES (?, ?, 'm', datetime('now', '-10 days'))",
            ("expired_c", "давній абзац"),
        )
        await conn.commit()

    assert await get_chunk_cache("expired_c") is None

    for idx in range(4):
        await set_chunk_cache(f"c_{idx}", f"текст {idx}", "m")
        async with get_db() as conn:
            await conn.execute(
                "UPDATE chunk_translation_cache SET created_at = datetime('2026-01-01 00:00:00', ?) WHERE cache_key = ?",
                (f"+{idx} minutes", f"c_{idx}"),
            )
            await conn.commit()

    monkeypatch.setattr(config, "CHUNK_CACHE_TTL_DAYS", 0)
    await prune_caches()
    assert await get_chunk_cache_count() == 2
    assert await get_chunk_cache("c_0") is None
    assert await get_chunk_cache("c_3") == "текст 3"


@pytest.mark.asyncio
async def test_kaikki_and_stardict_import_and_lookup(isolated_env: Path):
    await init_dictionary_db()

    # 1) Kaikki dewiktionary-style JSONL.GZ (uses lang_code + forms[].article)
    kaikki_gz = isolated_env / "de_sample.jsonl.gz"
    entries = [
        {
            "word": "Haus",
            "lang_code": "de",
            "pos": "noun",
            "sounds": [{"ipa": "/haʊ̯s/"}],
            "forms": [
                {"form": "Haus", "tags": ["nominative", "singular"], "article": "das"},
                {"form": "Häuser", "tags": ["nominative", "plural"], "article": "die"},
                {"form": "Hauses", "tags": ["genitive", "singular"], "article": "des"},
            ],
            "translations": [
                {"lang_code": "uk", "word": "будинок"},
                {"lang_code": "uk", "word": "дім"},
                {"lang_code": "fr", "word": "maison"},
            ],
            "senses": [{"glosses": ["будівля для проживання"]}],
        },
        {
            "word": "gehen",
            "lang_code": "de",
            "pos": "verb",
            "forms": [
                {"form": "ging", "tags": ["past"]},
                {"form": "gegangen", "tags": ["participle"]},
                {"form": "geht!", "tags": ["imperative", "plural"]},
            ],
            "translations": [{"code": "uk", "word": "іти"}, {"code": "uk", "word": "ходити"}],
        },
    ]
    with gzip.open(kaikki_gz, "wt", encoding="utf-8") as fh:
        for obj in entries:
            fh.write(json.dumps(obj, ensure_ascii=False) + "\n")

    counts = import_kaikki_file_sync(
        kaikki_gz,
        source_id="test_kaikki_de_uk",
        name="Test Kaikki DE-UK",
        source_lang="de",
        target_lang="uk",
    )
    assert counts["entries"] == 2
    assert counts["forms"] >= 3

    hit_noun = await lookup_word("das Haus", "de", "uk")
    assert hit_noun is not None
    assert hit_noun["article"] == "das"
    assert hit_noun["plural"] == "Häuser"
    assert "будинок" in hit_noun["translation"]

    hit_inflected = await lookup_word("Häuser", "de", "uk")
    assert hit_inflected is not None
    assert hit_inflected["lemma"] == "Haus"

    hit_verb = await lookup_word("gegangen", "de", "uk")
    assert hit_verb is not None
    assert hit_verb["lemma"] == "gehen"
    assert hit_verb["plural"] is None
    assert "іти" in hit_verb["translation"]

    # Arbitrary language pair resolution without hardcoded presets
    fr_uk = resolve_kaikki_download("fr", "uk")
    assert fr_uk["source_id"] == "kaikki-fr-uk"
    assert "fr-extract.jsonl.gz" in fr_uk["url"]
    en_es = resolve_kaikki_download("en", "es")
    assert en_es["source_id"] == "kaikki-en-es"
    assert "English/kaikki.org-dictionary-English.jsonl" in en_es["url"]

    # 2) StarDict .zip bundle (.ifo + .idx + .dict.dz)
    dict_buf = bytearray()
    idx_buf = bytearray()
    for hw, defn in [("Freiheit", "<i>ж.</i> свобода; воля"), ("Zukunft", "майбутнє")]:
        off = len(dict_buf)
        b_def = defn.encode("utf-8")
        dict_buf.extend(b_def)
        idx_buf.extend(hw.encode("utf-8") + b"\x00" + struct.pack(">II", off, len(b_def)))

    dz_buf = io.BytesIO()
    with gzip.GzipFile(fileobj=dz_buf, mode="wb") as gz:
        gz.write(bytes(dict_buf))

    sd_zip = isolated_env / "stardict_de_uk.zip"
    with zipfile.ZipFile(sd_zip, "w") as zf:
        zf.writestr("sample.ifo", "StarDict's dict ifo file\nversion=2.4.2\nbookname=Custom StarDict\nwordcount=2\nidxoffsetbits=32\n")
        zf.writestr("sample.idx", bytes(idx_buf))
        zf.writestr("sample.dict.dz", dz_buf.getvalue())

    sd_counts = import_stardict_zip_sync(
        sd_zip,
        source_id="sd_custom",
        name=None,
        source_lang="de",
        target_lang="uk",
    )
    assert sd_counts["entries"] == 2
    hit_sd = await lookup_word("Freiheit,", "de", "uk")
    assert hit_sd is not None
    assert "свобода" in hit_sd["translation"]


def test_dictionary_api_and_router_integration(isolated_env: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "", raising=False)
    with TestClient(app) as client:
        # 1. Check /v1/usage returns cache retention limits
        u_resp = client.get("/v1/usage")
        assert u_resp.status_code == 200
        cache_info = u_resp.json()["cache"]
        assert cache_info["quick_max_entries"] == config.QUICK_CACHE_MAX_ENTRIES
        assert cache_info["chunk_ttl_days"] == config.CHUNK_CACHE_TTL_DAYS

        # 2. Upload TSV dictionary via API
        tsv_bytes = "Morgen\tранок; завтра\tnoun\tder\tMorgen\nBuch\tкнига\tnoun\tdas\tBücher\n".encode("utf-8")
        up_resp = client.post(
            "/v1/dictionaries/import/upload",
            data={"source_lang": "de", "target_lang": "uk", "name": "Mini German-UK", "source_id": "mini_de_uk"},
            files={"file": ("mini.tsv", tsv_bytes, "text/tab-separated-values")},
        )
        assert up_resp.status_code == 200, up_resp.text
        assert up_resp.json()["entries"] == 2

        # 3. Direct lookup endpoint
        lk = client.get("/v1/dictionaries/lookup", params={"text": "Buch", "from": "de", "to": "uk"})
        assert lk.status_code == 200
        assert lk.json()["found"] is True
        assert lk.json()["result"]["article"] == "das"
        assert lk.json()["result"]["plural"] == "Bücher"

        # 4. Word fast chain routes straight to local_dict without calling remote/GPU providers!
        tr_resp = client.post("/v1/translate", json={"text": "Buch", "from": "de", "to": "uk", "mode": "fast"})
        assert tr_resp.status_code == 200, tr_resp.text
        body = tr_resp.json()
        assert body["provider"] == "local_dict"
        assert "книга" in body["translation"]
        assert body["article"] == "das"
        assert body["plural"] == "Bücher"

        # 5. Delete dictionary source
        del_resp = client.delete("/v1/dictionaries/mini_de_uk")
        assert del_resp.status_code == 200
        assert del_resp.json()["deleted"] is True
        assert client.get("/v1/dictionaries/lookup", params={"text": "Buch", "from": "de", "to": "uk"}).json()["found"] is False
