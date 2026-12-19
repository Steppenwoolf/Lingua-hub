from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import config
from app.core.router import chain_router, compute_quick_cache_key
from app.core.vram import VramArbitrator, VramPriority, VramUnavailableError
from app.db import get_quick_cache, init_db
from app.main import app
from app.providers.base import (
    BaseProvider,
    LlmRequest,
    LlmResponse,
    ProviderConfig,
    ProviderUnavailableError,
    TranslateRequest,
    TranslateResponse,
)
from app.providers.registry import provider_registry, seed_default_providers_and_chains
from scripts.migrate_v1_to_v2 import migrate_v1_to_v2


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(config, "SOURCE_PDF_DIR", tmp_path / "source_pdfs")
    monkeypatch.setattr(config, "ASSETS_DIR", tmp_path / "assets")
    monkeypatch.setattr(config, "EXPORTS_DIR", tmp_path / "exports")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "lingua_hub.db")
    monkeypatch.setattr(config, "AUTH_MODE", "open")
    provider_registry.invalidate()
    return tmp_path


@pytest.mark.asyncio
async def test_vram_arbitrator_priority_preemption_and_isolated_breakers():
    arb = VramArbitrator(max_batch_queue=5, cooldown_ms=5000)
    order: list[str] = []
    gate = asyncio.Event()

    async def blocker() -> str:
        order.append("blocker_start")
        await gate.wait()
        return "done"

    async def job(name: str) -> str:
        order.append(name)
        return name

    t_block = asyncio.create_task(arb.run(blocker, priority=VramPriority.P1))
    await asyncio.sleep(0.02)
    t_p2 = asyncio.create_task(arb.run(lambda: job("p2"), priority=VramPriority.P2))
    t_p1 = asyncio.create_task(arb.run(lambda: job("p1"), priority=VramPriority.P1))
    t_p0 = asyncio.create_task(arb.run(lambda: job("p0"), priority=VramPriority.P0))
    t_cancel = asyncio.create_task(arb.run(lambda: job("cancelled"), priority=VramPriority.P2))
    await asyncio.sleep(0.02)
    t_cancel.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t_cancel

    gate.set()
    assert await asyncio.gather(t_block, t_p0, t_p1, t_p2) == ["done", "p0", "p1", "p2"]
    assert order == ["blocker_start", "p0", "p1", "p2"]

    # P2-only circuit breaker MUST NOT block P0 interactive lookups
    arb.mark_offline(VramPriority.P2, batch_only=True)
    assert arb.is_online(VramPriority.P2) is False
    assert arb.is_online(VramPriority.P0) is True
    with pytest.raises(VramUnavailableError):
        await arb.run(lambda: job("blocked_p2"), priority=VramPriority.P2)
    assert await arb.run(lambda: job("ok_p0"), priority=VramPriority.P0) == "ok_p0"
    await arb.shutdown()


@pytest.mark.asyncio
async def test_chain_router_fallback_without_polluting_deep_cache(isolated_env: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    await init_db()
    await seed_default_providers_and_chains()

    class OfflineLm(BaseProvider):
        async def translate(self, req: TranslateRequest, **kwargs) -> TranslateResponse:
            raise ProviderUnavailableError(self.id, "PC GPU asleep")

    class FakeGoogle(BaseProvider):
        async def translate(self, req: TranslateRequest, **kwargs) -> TranslateResponse:
            return TranslateResponse(translation="відблиск надії", provider="google", latency_ms=12)

    provider_registry._cache["lm_local"] = OfflineLm(
        ProviderConfig(id="lm_local", name="LM", kind="lm_studio", capabilities=["translate", "analyze"], is_local_gpu=True)
    )
    provider_registry._cache["deepl_web"] = OfflineLm(
        ProviderConfig(id="deepl_web", name="DeepL", kind="deepl", capabilities=["translate"])
    )
    provider_registry._cache["google_web"] = FakeGoogle(
        ProviderConfig(id="google_web", name="Google", kind="google", capabilities=["translate"])
    )

    req = TranslateRequest(text="Hoffnungsschimmer", source_lang="de", target_lang="uk", mode="deep")
    res = await chain_router.translate(req)
    assert res.translation == "відблиск надії"
    assert res.provider == "google"
    assert res.fallback is True

    # Deep cache must remain clean because fallback came from non-LLM provider
    key = compute_quick_cache_key("Hoffnungsschimmer", None, "de", "uk", "deep")
    assert await get_quick_cache(key) is None


def test_admin_providers_chains_and_translate_api_parity(isolated_env: Path):
    with TestClient(app) as client:
        # Health parity with BookOrbit
        h = client.get("/v1/health")
        assert h.status_code == 200
        hd = h.json()
        for k in ("status", "lmStudioOnline", "lmStudioModel", "deeplConfigured", "cacheCount", "vram"):
            assert k in hd

        # Reject raw secret in api_key_env
        bad = client.post(
            "/v1/providers",
            json={"id": "mistral_bad", "name": "Bad", "kind": "openai_compat", "base_url": "https://api.mistral.ai/v1", "api_key_env": "sk-secret-123"},
        )
        assert bad.status_code == 400

        # Add custom OpenAI-compat provider (e.g. Mistral) dynamically
        created = client.post(
            "/v1/providers",
            json={
                "id": "mistral_small",
                "name": "Mistral Small",
                "kind": "openai_compat",
                "base_url": "https://api.mistral.ai/v1",
                "model": "mistral-small-latest",
                "api_key_env": "MISTRAL_API_KEY",
                "capabilities": ["translate", "analyze", "chat", "json"],
            },
        )
        assert created.status_code == 201
        assert created.json()["item"]["api_key_env"] == "MISTRAL_API_KEY"

        # Reorder chain to put custom provider first
        put = client.put(
            "/v1/chains/word_deep_analyze",
            json={"steps": [{"provider_id": "mistral_small"}, {"provider_id": "google_web"}], "offline_policy": "fallback_chain"},
        )
        assert put.status_code == 200
        chains = client.get("/v1/chains").json()
        assert chains["chains"]["word_deep_analyze"][0]["provider_id"] == "mistral_small"

        # Inject mocked provider to verify /v1/translate, /v1/analyze, /v1/translate/batch, /v1/llm/complete
        class FakeLlm(BaseProvider):
            async def complete(self, req: LlmRequest) -> LlmResponse:
                content = json.dumps(
                    {
                        "translation": "проблиск надії",
                        "lemma": "Hoffnungsschimmer",
                        "article": "der",
                        "plural": "die Hoffnungsschimmer",
                        "grammar_note": "Чоловічий рід",
                        "explanation": "Hoffnung (надія) + -s- + Schimmer (відблиск)",
                    },
                    ensure_ascii=False,
                )
                return LlmResponse(content=content, provider_id=self.id, model="mistral-small-latest", tokens_in=20, tokens_out=40, duration_ms=15)

        provider_registry._cache["mistral_small"] = FakeLlm(
            ProviderConfig(id="mistral_small", name="Mistral", kind="openai_compat", model="mistral-small-latest", capabilities=["translate", "analyze", "chat", "json"])
        )

        tr = client.post("/v1/translate", json={"text": "Hoffnungsschimmer", "from": "de", "to": "uk", "mode": "deep"})
        assert tr.status_code == 200
        td = tr.json()
        assert td["translation"] == "проблиск надії"
        assert td["article"] == "der"
        assert "Hoffnung" in td["explanation"]
        assert td["cached"] is False

        # Second identical request must hit quick_translation_cache
        tr2 = client.post("/v1/translate", json={"text": "Hoffnungsschimmer", "from": "de", "to": "uk", "mode": "deep"})
        assert tr2.status_code == 200
        assert tr2.json()["cached"] is True

        # Batch & /v1/llm/complete
        br = client.post("/v1/translate/batch", json={"items": [{"text": "Hoffnungsschimmer"}, {"text": "Hoffnungsschimmer"}], "mode": "deep"})
        assert br.status_code == 200 and len(br.json()["items"]) == 2

        cr = client.post("/v1/llm/complete", json={"provider_id": "mistral_small", "messages": [{"role": "user", "content": "Hi"}]})
        assert cr.status_code == 200 and cr.json()["tokensOut"] == 40

        u = client.get("/v1/usage")
        assert u.status_code == 200 and u.json()["cache"]["quick_count"] >= 1


def test_idempotent_migrator_preserves_ids_and_assets(tmp_path: Path):
    v1_db = tmp_path / "cache.db"
    c1 = sqlite3.connect(v1_db)
    c1.execute("CREATE TABLE translation_cache (hash TEXT PRIMARY KEY, source_lang TEXT, target_lang TEXT, mode TEXT, provider TEXT, response_json TEXT, created_at INTEGER)")
    c1.execute("INSERT INTO translation_cache VALUES ('abc123', 'de', 'uk', 'fast', 'deepl', '{\"translation\":\"привіт\"}', 1700000000000)")
    c1.commit()
    c1.close()

    st_db = tmp_path / "studio.db"
    c2 = sqlite3.connect(st_db)
    c2.executescript(
        """
        CREATE TABLE projects (id INTEGER PRIMARY KEY, title TEXT, source_type TEXT, source_lang TEXT, target_lang TEXT, genre TEXT, model_profile TEXT, status TEXT, external_ref TEXT);
        CREATE TABLE chapters (id INTEGER PRIMARY KEY, project_id INTEGER, idx INTEGER, title_orig TEXT, enabled INTEGER);
        CREATE TABLE chunks (id INTEGER PRIMARY KEY, project_id INTEGER, chapter_id INTEGER, idx INTEGER, source_text TEXT, status TEXT);
        INSERT INTO projects VALUES (42, 'Harvard Sleep', 'pdf_magazine', 'en', 'uk', 'nonfiction', 'local_hybrid', 'paused', 'bookorbit:987');
        INSERT INTO chapters VALUES (105, 42, 0, 'The Four Sleep Stages', 1);
        INSERT INTO chunks VALUES (901, 42, 105, 0, 'Sleep matters.', 'pending');
        """
    )
    c2.commit()
    c2.close()

    st_data = tmp_path / "studio_data"
    (st_data / "assets" / "project_42").mkdir(parents=True)
    (st_data / "assets" / "project_42" / "cover.jpg").write_bytes(b"fakejpg")

    target_db = tmp_path / "v2" / "lingua_hub.db"
    target_data = tmp_path / "v2" / "data"

    s1 = migrate_v1_to_v2(target_db=target_db, target_data_dir=target_data, v1_cache_db=v1_db, studio_db=st_db, studio_data_dir=st_data)
    assert s1["quick_cache"] == 1 and s1["projects"] == 1 and s1["chunks"] == 1 and s1["files_copied"] == 1

    # Second run must be completely idempotent
    s2 = migrate_v1_to_v2(target_db=target_db, target_data_dir=target_data, v1_cache_db=v1_db, studio_db=st_db, studio_data_dir=st_data)
    assert s2["quick_cache"] == 0 and s2["projects"] == 0 and s2["files_copied"] == 0

    verify = sqlite3.connect(target_db)
    assert verify.execute("SELECT id, external_ref FROM projects").fetchone() == (42, "bookorbit:987")
    assert verify.execute("SELECT id, project_id FROM chapters").fetchone() == (105, 42)
    assert verify.execute("SELECT id, chapter_id FROM chunks").fetchone() == (901, 105)
    verify.close()
    assert (target_data / "assets" / "project_42" / "cover.jpg").is_file()
