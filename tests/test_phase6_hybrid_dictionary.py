from __future__ import annotations

import gzip
import io
import json
import struct
import tarfile
import zipfile
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app import config
from app.core.auth import invalidate_api_key_cache
from app.core.router import chain_router
from app.db import get_db, init_db
from app.dictionaries.batch_builder import start_batch_job
from app.dictionaries.compound import split_compound_sync
from app.dictionaries.importers import (
    import_dictcc_tsv_sync,
    import_kaikki_file_sync,
    import_stardict_archive_sync,
)
from app.dictionaries.personal import is_lexical_candidate, upsert_personal_entry_sync
from app.dictionaries.store import init_dictionary_db, lookup_word
from app.main import app
from app.providers.base import LlmResponse, ProviderConfig, TranslateRequest, TranslateResponse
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
async def test_kaikki_gloss_lang_isolation_and_dictcc_and_tar_gz(isolated_env: Path):
    await init_dictionary_db()

    # 1. German extract (de-extract.jsonl.gz) with target_lang='uk' must NOT leak German glosses into explanation
    de_gz = isolated_env / "de-extract.jsonl.gz"
    with gzip.open(de_gz, "wt", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "word": "arbeiten",
                    "lang_code": "de",
                    "pos": "verb",
                    "translations": [{"lang_code": "uk", "word": "працювати"}],
                    "senses": [{"glosses": ["geistig oder körperlich tätig sein"]}],
                },
                ensure_ascii=False,
            )
            + "\n"
        )
    import_kaikki_file_sync(de_gz, source_id="kaikki-de-uk", name="Kaikki DE-UK", source_lang="de", target_lang="uk")
    hit = await lookup_word("arbeiten", "de", "uk")
    assert hit is not None
    assert hit["translation"] == "працювати"
    assert hit["explanation"] is None

    # 2. dict.cc user-supplied TSV parser ({m}/{f}/{n}, [ugs.], # comments)
    dictcc_raw = (
        "# dict.cc DE-UK vocabulary\n"
        "Macht {f} [fig.]\tміць; влада\tnoun\tpolitics\n"
        "Probe {f}\tпроба; випробування\tnoun\tgeneral\n"
        "Staat {m}\tдержава\tnoun\tpolitics\n"
        "Staat {m}\tштат\tnoun\tadmin\n"
    )
    dc = import_dictcc_tsv_sync(dictcc_raw, source_id="dictcc_de_uk", name="dict.cc DE-UK", source_lang="de", target_lang="uk")
    assert dc["entries"] == 3
    hit_staat = await lookup_word("Staat", "de", "uk")
    assert hit_staat is not None
    assert hit_staat["article"] == "der"
    assert "держава" in hit_staat["translation"] and "штат" in hit_staat["translation"]

    # 3. StarDict .tar.gz with multi-.ifo dictionaries
    def _build_sd(entries: list[tuple[str, str]]) -> tuple[bytes, bytes]:
        dbuf, ibuf = bytearray(), bytearray()
        for w, t in entries:
            off = len(dbuf)
            tb = t.encode("utf-8")
            dbuf.extend(tb)
            ibuf.extend(w.encode("utf-8") + b"\x00" + struct.pack(">II", off, len(tb)))
        return bytes(dbuf), bytes(ibuf)

    tgz = isolated_env / "multi_sd.tar.gz"
    d1, i1 = _build_sd([("Erfolg", "успіх")])
    d2, i2 = _build_sd([("Zukunft", "майбутнє")])
    with tarfile.open(tgz, "w:gz") as tf:
        for folder, d_bytes, i_bytes, bname in [("d1", d1, i1, "Dict1"), ("d2", d2, i2, "Dict2")]:
            ifo_b = f"version=2.4.2\nbookname={bname}\nidxoffsetbits=32\n".encode("utf-8")
            for fname, payload in [(f"{folder}/{bname}.ifo", ifo_b), (f"{folder}/{bname}.idx", i_bytes), (f"{folder}/{bname}.dict", d_bytes)]:
                ti = tarfile.TarInfo(fname)
                ti.size = len(payload)
                tf.addfile(ti, io.BytesIO(payload))

    sd_res = import_stardict_archive_sync(tgz, source_id="sd_multi", name="Bundle", source_lang="de", target_lang="uk")
    assert sd_res["dictionaries"] == 2
    assert sd_res["entries"] == 2
    assert (await lookup_word("Erfolg", "de", "uk"))["translation"] == "успіх"
    assert (await lookup_word("Zukunft", "de", "uk"))["translation"] == "майбутнє"


@pytest.mark.asyncio
async def test_personal_filter_upgrade_polysemy_and_compound_offline(isolated_env: Path, monkeypatch: pytest.MonkeyPatch):
    await init_db()
    await init_dictionary_db()

    # Lexical candidate filtering
    assert is_lexical_candidate("Machtprobe", "de", "uk") is True
    assert is_lexical_candidate("auf jeden Fall", "de", "uk") is True
    assert is_lexical_candidate("der neue Plan", "de", "uk") is True
    assert is_lexical_candidate("Das ist ein langer Satz.", "de", "uk") is False
    assert is_lexical_candidate("https://example.com/test", "de", "uk") is False
    assert is_lexical_candidate("word " * 15, "de", "uk") is False

    # Populate components for compound splitter
    upsert_personal_entry_sync(input_text="Macht", source_lang="de", target_lang="uk", translation="міць", article="die", enrichment_level=2)
    upsert_personal_entry_sync(input_text="Probe", source_lang="de", target_lang="uk", translation="проба", article="die", plural="Proben", enrichment_level=2)
    upsert_personal_entry_sync(input_text="Schutz", source_lang="de", target_lang="uk", translation="захист", article="der", enrichment_level=2)
    upsert_personal_entry_sync(input_text="Daten", source_lang="de", target_lang="uk", translation="дані", enrichment_level=2)
    upsert_personal_entry_sync(input_text="Recht", source_lang="de", target_lang="uk", translation="право", article="das", plural="Rechte", enrichment_level=2)

    # 2-part & Fugen-s 3-part offline compound splits
    c2 = split_compound_sync("Machtprobe", "de", "uk")
    assert c2 is not None and c2["article"] == "die" and c2["plural"] == "Proben"
    c3 = split_compound_sync("Datenschutzrecht", "de", "uk")
    assert c3 is not None and c3["article"] == "das" and len(c3["components"]) in (2, 3)

    # Seed router: local_dict -> fake google (L1) -> fake lm_local (L2)
    async with get_db() as db:
        await db.executemany(
            "INSERT INTO provider_endpoints (id, name, kind, capabilities_json, limits_json, enabled, is_local_gpu) VALUES (?, ?, ?, ?, ?, 1, ?)",
            [
                ("local_dict", "Offline Dict", "dictionary", '["translate"]', '{}', 0),
                ("google_web", "Google", "google", '["translate"]', '{}', 0),
                ("lm_local", "LM Local", "lm_studio", '["translate","analyze"]', '{}', 1),
            ],
        )
        await db.executemany(
            "INSERT INTO routing_chains (task_tier, step_order, provider_id, enabled) VALUES (?, ?, ?, 1)",
            [
                ("word_fast", 0, "local_dict"),
                ("word_fast", 1, "google_web"),
                ("word_deep_analyze", 0, "lm_local"),
            ],
        )
        await db.commit()
    provider_registry.invalidate()

    # Mock Google (bare L1) and LM Studio (analyzed L2 with lemma + form + explanation)
    from app.providers.google import GoogleTranslateProvider
    from app.providers.lmstudio import LmStudioProvider

    async def fake_google(self, req: TranslateRequest, **_kw):
        return TranslateResponse(translation="випробування сил", provider=self.id, model="google_web")

    async def fake_lm(self, req: TranslateRequest, **_kw):
        return TranslateResponse(
            translation="проба сил",
            provider=self.id,
            model="hy-mt3-7b",
            lemma="Machtprobe",
            article="die",
            plural="Machtproben",
            grammar_note="іменник, жін. рід",
            explanation="Macht (влада) + Probe (випробування)",
        )

    monkeypatch.setattr(GoogleTranslateProvider, "translate", fake_google)
    monkeypatch.setattr(LmStudioProvider, "translate", fake_lm)
    monkeypatch.setattr(LmStudioProvider, "is_available", lambda self, p=None: True)

    # 1. Online word_fast MUST NOT use literal compound breakdown ('міць + проба') — it falls through to Google and saves L1!
    r1 = await chain_router.translate(TranslateRequest(text="Machtprobe", source_lang="de", target_lang="uk", mode="fast"))
    assert r1.provider == "google_web"
    assert r1.translation == "випробування сил"
    lk1 = await lookup_word("Machtprobe", "de", "uk")
    assert lk1 is not None and lk1["enrichment_level"] == 1

    # 2. Analyze upgrades L1 -> L2 with article, plural, Ukrainian explanation & adds contextual meaning cleanly
    r2 = await chain_router.translate(TranslateRequest(text="Machtproben", source_lang="de", target_lang="uk", mode="deep", context="Eine politische Machtprobe"))
    assert r2.provider == "lm_local"
    lk2 = await lookup_word("Machtproben", "de", "uk")
    assert lk2 is not None
    assert lk2["enrichment_level"] == 2
    assert lk2["article"] == "die"
    assert lk2["plural"] == "Machtproben"
    assert "випробування сил" in lk2["translation"] and "проба сил" in lk2["translation"]

    # 3. Subsequent fast lookup hits upgraded personal dict at 0 ms!
    r3 = await chain_router.translate(TranslateRequest(text="Machtproben", source_lang="de", target_lang="uk", mode="fast"))
    assert r3.cached is True or r3.provider == "local_dict"


@pytest.mark.asyncio
async def test_cards_api_user_edit_protection_and_batch_builder(isolated_env: Path, monkeypatch: pytest.MonkeyPatch):
    with TestClient(app) as client:
        # 1. JSON cards import (BookOrbit standard schema)
        imp = client.post(
            "/v1/dictionaries/import/cards",
            json={
                "source_lang": "de",
                "target_lang": "uk",
                "cards": [
                    {
                        "word": "Szenario",
                        "lemma": "Szenario",
                        "article": "das",
                        "plural": "Szenarien",
                        "translation": "сценарій",
                        "explanation": "план розвитку подій",
                    }
                ],
            },
        )
        assert imp.status_code == 200 and imp.json()["imported"] == 1

        # 2. Browse + Edit to L3 (user_edited) + Export TSV
        lst = client.get("/v1/dictionaries/entries", params={"q": "Szenario"}).json()
        assert lst["total"] == 1
        eid = lst["items"][0]["id"]
        patch = client.patch(f"/v1/dictionaries/entries/{eid}", json={"translation": "сценарій (редаговано)"})
        assert patch.status_code == 200

        # Auto-learning L2 attempt must NOT overwrite L3 user_edited entry
        upsert_personal_entry_sync(
            input_text="Szenario",
            source_lang="de",
            target_lang="uk",
            translation="інший варіант",
            enrichment_level=2,
        )
        hit = await lookup_word("Szenario", "de", "uk")
        assert hit is not None and hit["translation"] == "сценарій (редаговано)"

        tsv = client.get("/v1/dictionaries/personal-de-uk/export")
        assert tsv.status_code == 200 and "Szenario" in tsv.text

        # 3. Offline compound fallback when all online providers fail
        async def fail_all(*_a, **_kw):
            raise RuntimeError("offline")

        # Add base components and query compound offline directly through router after disabling online providers
        upsert_personal_entry_sync(input_text="Macht", source_lang="de", target_lang="uk", translation="міць", article="die", enrichment_level=2)
        upsert_personal_entry_sync(input_text="Probe", source_lang="de", target_lang="uk", translation="проба", article="die", plural="Proben", enrichment_level=2)
        async with get_db() as db:
            await db.execute("UPDATE provider_endpoints SET enabled = 0 WHERE kind != 'dictionary'")
            await db.commit()
        provider_registry.invalidate()

        off_res = client.post("/v1/translate", json={"text": "Machtprobe", "from": "de", "to": "uk", "mode": "fast"})
        assert off_res.status_code == 200
        assert off_res.json()["provider"] == "local_dict_compound"
        assert off_res.json()["article"] == "die"

    # 4. Batch vocabulary builder skips already-enriched L>=2 terms & enriches new ones
    async def mock_complete_chain(tier, req, **_kw):
        return LlmResponse(
            content=json.dumps(
                [
                    {
                        "input": "Vertrag",
                        "lemma": "Vertrag",
                        "pos": "noun",
                        "article": "der",
                        "plural": "Verträge",
                        "translation": "договір; контракт",
                        "grammar_note": "іменник чол. роду",
                        "explanation": "письмова угода",
                    }
                ],
                ensure_ascii=False,
            ),
            provider_id="mock_llm",
            model="qwen3.8",
        )

    monkeypatch.setattr(chain_router, "complete_chain", mock_complete_chain)
    b = await start_batch_job(raw_wordlist="Szenario\nVertrag\n", source_lang="de", target_lang="uk")
    assert b["skipped_existing"] == 1
    assert b["pending_items"] == 1
    # Let background task run a tick
    import asyncio
    await asyncio.sleep(0.35)
    v_hit = await lookup_word("Vertrag", "de", "uk")
    assert v_hit is not None and v_hit["article"] == "der" and "договір" in v_hit["translation"]
