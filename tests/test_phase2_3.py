from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path
from typing import Any

import fitz
import pytest
from fastapi.testclient import TestClient

from app import config
from app.core.security import SecurityError, ensure_within_dir, validate_magic_bytes, validate_public_url
from app.db import get_chunk_cache_count, get_db, init_db
from app.main import app
from app.pipeline.worker import LlmOfflineError, run_profile_llm, worker_manager
from app.providers.base import (
    BaseProvider,
    LlmRequest,
    LlmResponse,
    ProviderConfig,
    ProviderUnavailableError,
)
from app.providers.registry import provider_registry, seed_default_providers_and_chains, validate_provider_url


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(config, "SOURCE_PDF_DIR", tmp_path / "source_pdfs")
    monkeypatch.setattr(config, "ASSETS_DIR", tmp_path / "assets")
    monkeypatch.setattr(config, "EXPORTS_DIR", tmp_path / "exports")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "lingua_hub.db")
    monkeypatch.setattr(config, "AUTH_MODE", "open")
    monkeypatch.setattr(config, "INTERNAL_API_TOKEN", "test-internal-secret")
    monkeypatch.setattr(config, "ENABLE_LIBRETRANSLATE_COMPAT", True)
    monkeypatch.setattr(config, "ENABLE_DEEPL_COMPAT", True)
    provider_registry.invalidate()
    return tmp_path


def _make_sample_pdf(path: Path, pages: int = 2) -> Path:
    doc = fitz.open()
    for pno in range(pages):
        page = doc.new_page(width=595, height=842)
        if pno == 0:
            page.insert_text((72, 90), "Sleep Science Overview", fontsize=24)
            page.insert_text(
                (72, 140),
                "Deep sleep restores bodily tissues and consolidates long-term memory across neural networks. "
                "Consistent circadian alignment improves metabolic regulation and daytime alertness.",
                fontsize=11,
            )
        else:
            page.insert_text((72, 90), "REM Sleep Architecture", fontsize=20)
            page.insert_text(
                (72, 140),
                "During REM stages, cortical regions integrate emotional memories and procedural skills. "
                "Fragmented sleep architecture disrupts overnight synaptic homeostasis in healthy adults.",
                fontsize=11,
            )
    doc.save(path)
    doc.close()
    return path


def test_security_ssrf_traversal_and_magic_bytes(tmp_path: Path):
    # Private/cloud metadata IPs must be blocked for remote fetch / cloud endpoints
    with pytest.raises(SecurityError):
        validate_public_url("http://169.254.169.254/latest/meta-data/")
    with pytest.raises(SecurityError):
        validate_public_url("http://127.0.0.1:8086/v1/health")
    with pytest.raises(ValueError):
        validate_provider_url("ftp://example.com/v1")
    # Local/LAN LM Studio endpoints are allowed in provider config
    assert validate_provider_url("http://192.168.88.198:1234/v1") == "http://192.168.88.198:1234/v1"

    base_dir = tmp_path / "assets"
    base_dir.mkdir(parents=True)
    inside = base_dir / "fig1.png"
    inside.write_bytes(b"\x89PNG\r\n\x1a\n")
    assert ensure_within_dir(inside, base_dir) is True
    assert ensure_within_dir(base_dir / ".." / "lingua_hub.db", base_dir) is False

    validate_magic_bytes(b"%PDF-1.7\n", ".pdf")
    validate_magic_bytes(b"PK\x03\x04", ".epub")
    with pytest.raises(SecurityError):
        validate_magic_bytes(b"<html>not pdf", ".pdf")


def test_projects_magazine_ingest_export_and_cleanup(isolated_env: Path, monkeypatch: pytest.MonkeyPatch):
    # Disable real HTTP network calls from lm_studio health checks if any
    pdf_path = _make_sample_pdf(isolated_env / "sample_sleep.pdf", pages=2)

    with TestClient(app) as client:
        # Root (legacy index.html), Swagger /docs & OpenAPI check
        r_root = client.get("/")
        assert r_root.status_code == 200
        assert "<!doctype html>" in r_root.text.lower() or "<html" in r_root.text.lower()
        assert client.get("/docs").status_code == 200
        r_docs = client.get("/openapi.json")
        assert r_docs.status_code == 200
        assert "/v1/translate" in r_docs.json()["paths"]
        assert "/v1/projects" in r_docs.json()["paths"]

        # Create project via /api/projects (legacy SPA path mirror) using page_range="2"
        with pdf_path.open("rb") as f:
            r_create = client.post(
                "/api/projects",
                data={
                    "title": "Sleep Test Magazine",
                    "source_lang": "en",
                    "target_lang": "uk",
                    "genre": "nonfiction",
                    "pdf_mode": "magazine_book",
                    "page_range": "2",
                },
                files={"file": ("sample_sleep.pdf", f, "application/pdf")},
            )
        assert r_create.status_code == 200, r_create.text
        proj = r_create.json()
        pid = proj["id"]
        assert proj["title"] == "Sleep Test Magazine [p.2]"

        # Verify /v1/projects/{id} returns chapters from page 2 only
        r_det = client.get(f"/v1/projects/{pid}")
        assert r_det.status_code == 200
        det = r_det.json()
        assert len(det["chapters"]) >= 1
        chunks_res = client.get(f"/v1/projects/{pid}/chunks?offset=0&limit=1")
        assert chunks_res.status_code == 200
        chunk_items = chunks_res.json()["items"]
        assert "total" in chunks_res.json() and chunks_res.json()["total"] >= 1
        assert len(chunk_items) == 1
        assert any("REM" in c["source_text"] for c in chunk_items)
        assert not any("bodily tissues" in c["source_text"] for c in chunk_items)

        # Save manual edit to chunk + add glossary term
        cid = chunk_items[0]["id"]
        r_patch = client.patch(f"/v1/chunks/{cid}", json={"final_translation": "Архітектура швидкого сну"})
        assert r_patch.status_code == 200
        assert r_patch.json()["updated"] is True
        r_filtered = client.get(f"/v1/projects/{pid}/chunks?status=approved")
        assert r_filtered.status_code == 200 and len(r_filtered.json()["items"]) == 1

        r_gloss = client.post(
            f"/v1/projects/{pid}/glossary",
            json={"term_orig": "REM", "term_trans": "швидкий сон", "category": "term"},
        )
        assert r_gloss.status_code == 200
        assert r_gloss.json()["saved"] is True
        r_gloss_list = client.get(f"/v1/projects/{pid}/glossary")
        assert len(r_gloss_list.json()["items"]) == 1

        # Export Markdown, Bilingual HTML, and EPUB
        r_md = client.get(f"/v1/projects/{pid}/export?format=md")
        assert r_md.status_code == 200
        assert "Архітектура швидкого сну" in r_md.text

        r_html = client.get(f"/v1/projects/{pid}/export?format=bilingual_html")
        assert r_html.status_code == 200
        assert "Архітектура швидкого сну" in r_html.text

        r_epub = client.get(f"/v1/projects/{pid}/export?format=epub")
        assert r_epub.status_code == 200
        assert r_epub.content[:2] == b"PK"
        cd = r_epub.headers.get("content-disposition", "")
        assert "Sleep Test Magazine" in cd and f"project_{pid}" not in cd

        # Path traversal on assets must be rejected
        r_trav = client.get(f"/v1/projects/{pid}/assets/..%2Flingua_hub.db")
        assert r_trav.status_code in (400, 403, 404)

        # Delete cleans up project + uploads
        r_del = client.delete(f"/v1/projects/{pid}")
        assert r_del.status_code == 200
        assert r_del.json()["deleted"] is True
        assert client.get(f"/v1/projects/{pid}").status_code == 404


@pytest.mark.asyncio
async def test_pipeline_worker_passes_rolling_context_and_offline_policy(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    await init_db()
    await seed_default_providers_and_chains()

    seen_prompts: list[str] = []

    class FakePassProvider(BaseProvider):
        def __init__(self, cfg: ProviderConfig, response_fn):
            super().__init__(cfg)
            self._fn = response_fn

        async def complete(self, req: LlmRequest, **kwargs) -> LlmResponse:
            return self._fn(req)

    def _lm_unified_resp(req: LlmRequest) -> LlmResponse:
        sys_txt = req.messages[0].content
        user_txt = req.messages[-1].content
        if "terminology extraction" in sys_txt.lower():
            return LlmResponse(
                content='[{"source": "Sleep", "target": "сон", "category": "term"}]',
                provider_id="lm_local",
                model="qwen3.8-9b-distill",
            )
        seen_prompts.append(user_txt)
        if "First Heading Title" in user_txt:
            return LlmResponse(content="Перший заголовок", provider_id="lm_local", model="hy-mt3-7b")
        return LlmResponse(
            content="Регулярний сон покращує концентрацію та відновлення нейронів.",
            provider_id="lm_local",
            model="hy-mt3-7b",
        )

    provider_registry._cache["lm_local"] = FakePassProvider(
        ProviderConfig(
            id="lm_local",
            name="LM Studio (Local GPU)",
            kind="lm_studio",
            model="hy-mt3-7b",
            capabilities=["translate", "chat", "glossary"],
            is_local_gpu=True,
        ),
        _lm_unified_resp,
    )

    # Seed project with heading chunk (h1_title) followed by body chunk
    async with get_db() as db:
        cur = await db.execute(
            "INSERT INTO projects (title, source_type, source_lang, target_lang, genre, status) VALUES (?, 'text', ?, ?, ?, 'paused')",
            ("Worker Test", "en", "uk", "nonfiction"),
        )
        proj_id = int(cur.lastrowid)
        cur_ch = await db.execute(
            "INSERT INTO chapters (project_id, idx, title_orig, status, enabled) VALUES (?, 0, 'Ch 1', 'pending', 1)",
            (proj_id,),
        )
        ch_id = int(cur_ch.lastrowid)
        await db.execute(
            "INSERT INTO chunks (project_id, chapter_id, idx, source_text, status, structure_meta_json) VALUES (?, ?, 0, ?, 'pending', ?)",
            (proj_id, ch_id, "First Heading Title", json.dumps({"role": "h1_title"})),
        )
        await db.execute(
            "INSERT INTO chunks (project_id, chapter_id, idx, source_text, status, structure_meta_json) VALUES (?, ?, 1, ?, 'pending', ?)",
            (
                proj_id,
                ch_id,
                "Regular sleep strengthens concentration and neural recovery across long cognitive tasks.",
                json.dumps({"role": "body"}),
            ),
        )
        await db.commit()

    worker_manager.start(proj_id, auto_pass1=True)
    # Wait for background worker to finish
    for _ in range(100):
        await asyncio.sleep(0.05)
        if not worker_manager.is_running(proj_id):
            break

    async with get_db() as db:
        cur = await db.execute("SELECT status, warning_message FROM projects WHERE id = ?", (proj_id,))
        proj_row = await cur.fetchone()
        assert proj_row["status"] == "completed", f"worker error: {proj_row['warning_message']}"
        cur2 = await db.execute("SELECT idx, status, final_translation FROM chunks WHERE project_id = ? ORDER BY idx", (proj_id,))
        chunks = await cur2.fetchall()
        assert len(chunks) == 2
        assert all(c["status"] == "pass2_done" for c in chunks)

    # Rolling context MUST skip h1_title prev chunk so Pass 2 prompt does NOT include "Previous original" with First Heading Title
    body_prompts = [p for p in seen_prompts if "<source_text>" in p and "Regular sleep" in p]
    assert body_prompts
    assert "First Heading Title" not in body_prompts[0]
    assert await get_chunk_cache_count() >= 1

    # Now test offline GPU policy: wait_for_gpu raises LlmOfflineError while fallback_cloud falls back to cloud provider
    class OfflineLocal(BaseProvider):
        async def complete(self, req: LlmRequest, **kwargs) -> LlmResponse:
            raise ProviderUnavailableError(self.id, "LM Studio offline")

    class CloudBackup(BaseProvider):
        async def complete(self, req: LlmRequest, **kwargs) -> LlmResponse:
            return LlmResponse(content="Хмарний переклад", provider_id=self.id, model="cloud-test")

    provider_registry._cache["lm_local"] = OfflineLocal(
        ProviderConfig(id="lm_local", name="Local MT", kind="lm_studio", capabilities=["chat"], is_local_gpu=True)
    )
    provider_registry._cache["gemini_cloud"] = CloudBackup(
        ProviderConfig(id="gemini_cloud", name="Cloud Gemma", kind="gemini", model="cloud-test", capabilities=["chat"], is_local_gpu=False)
    )

    with pytest.raises(LlmOfflineError):
        await run_profile_llm(
            "default",
            "pass2",
            [{"role": "user", "content": "Hello"}],
        )

    fallback_res = await run_profile_llm(
        "fallback_cloud",
        "pass2",
        [{"role": "user", "content": "Hello"}],
    )
    assert fallback_res.content == "Хмарний переклад"


def test_ingest_openai_compat_libre_deepl_and_auth(isolated_env: Path):
    pdf_path = _make_sample_pdf(isolated_env / "bookorbit_issue.pdf", pages=1)

    with TestClient(app) as client:
        # Mock chat + translate providers directly into registry cache for compat endpoints
        class MockCompatProvider(BaseProvider):
            async def translate(self, req, **kwargs):
                from app.providers.base import TranslateResponse
                return TranslateResponse(translation=f"UK:{req.text}", provider=self.id, model="mock-mt")

            async def complete(self, req: LlmRequest, **kwargs) -> LlmResponse:
                return LlmResponse(content=f"ECHO:{req.messages[-1].content}", provider_id=self.id, model="mock-llm", tokens_in=10, tokens_out=5)

            async def health_check(self) -> dict[str, Any]:
                return {"ok": True, "provider": self.id, "models": ["mock-llm"]}

        provider_registry._cache["deepl_web"] = MockCompatProvider(
            ProviderConfig(id="deepl_web", name="Mock DeepL", kind="deepl", capabilities=["translate"])
        )
        provider_registry._cache["google_web"] = MockCompatProvider(
            ProviderConfig(id="google_web", name="Mock Google", kind="google", capabilities=["translate"])
        )
        provider_registry._cache["lm_local"] = MockCompatProvider(
            ProviderConfig(id="lm_local", name="Mock LM", kind="lm_studio", model="mock-mt", capabilities=["translate", "chat", "glossary"], is_local_gpu=True)
        )

        # 1. BookOrbit internal ingest mirror + /v1/ingest
        r_missing = client.post(
            "/api/internal/pdf-clips",
            json={
                "external_ref": "issue-42",
                "articles": [{"regions": [{"page": 0, "rect": [0.05, 0.05, 0.95, 0.6]}]}],
            },
        )
        assert r_missing.status_code == 409
        assert r_missing.json()["code"] == "SOURCE_PDF_REQUIRED"

        with pdf_path.open("rb") as f:
            r_up = client.post("/api/internal/projects/issue-42/source-pdf", files={"file": ("issue.pdf", f, "application/pdf")})
        assert r_up.status_code == 200
        assert r_up.json()["ok"] is True

        r_clip = client.post(
            "/v1/ingest/pdf-clips",
            json={
                "external_ref": "issue-42",
                "issue_title": "Test Issue 42",
                "articles": [{"regions": [{"page": 0, "rect": [0.05, 0.05, 0.95, 0.65]}]}],
            },
        )
        assert r_clip.status_code == 200
        assert r_clip.json()["chapters_added"] == 1

        r_txt = client.post(
            "/api/internal/text-clips",
            json={"external_ref": "issue-42", "title": "Web Clip", "text": "Long paragraph from BookOrbit reader for translation test."},
        )
        assert r_txt.status_code == 200
        assert r_txt.json()["created"] is True

        # 2. OpenAI-compatible (/v1/models & /v1/chat/completions JSON + SSE)
        r_models = client.get("/v1/models")
        assert r_models.status_code == 200
        model_ids = [m["id"] for m in r_models.json()["data"]]
        assert "lingua/auto" in model_ids

        r_chat = client.post(
            "/v1/chat/completions",
            json={"model": "lingua/local", "messages": [{"role": "user", "content": "Hi"}]},
        )
        assert r_chat.status_code == 200
        assert r_chat.json()["choices"][0]["message"]["content"] == "ECHO:Hi"

        r_stream = client.post(
            "/v1/chat/completions",
            json={"model": "lingua/auto", "messages": [{"role": "user", "content": "StreamTest"}], "stream": True},
        )
        assert r_stream.status_code == 200
        assert "text/event-stream" in r_stream.headers["content-type"]
        assert r_stream.headers.get("x-accel-buffering") == "no"
        assert "data: [DONE]" in r_stream.text

        # 3. LibreTranslate-compat & DeepL-compat + usage + cache delete + provider test
        assert client.get("/languages").status_code == 200
        assert client.post("/detect", json={"q": "Привіт світ"}).json()[0]["language"] == "uk"
        r_lt_batch = client.post("/translate", json={"q": ["One", "Two"], "source": "en", "target": "uk"})
        assert r_lt_batch.status_code == 200
        assert r_lt_batch.json()["translatedText"] == ["UK:One", "UK:Two"]

        r_dl = client.post("/v2/translate", json={"text": ["Alpha"], "source_lang": "EN", "target_lang": "UK"})
        assert r_dl.status_code == 200
        assert r_dl.json()["translations"][0]["text"] == "UK:Alpha"

        r_usage = client.get("/api/usage")
        assert r_usage.status_code == 200
        assert "items" in r_usage.json() and "limits" in r_usage.json()

        r_test = client.post("/v1/providers/lm_local/test")
        assert r_test.status_code == 200
        assert r_test.json()["ok"] is True

        r_clr = client.delete("/v1/cache?kind=all")
        assert r_clr.status_code == 200
        assert "deleted_quick" in r_clr.json()

        # 4. API Keys + split / api_key Auth enforcement
        r_key = client.post("/v1/api-keys", json={"name": "Calibre Key", "scopes": ["translate"]})
        assert r_key.status_code == 201 or r_key.status_code == 200
        raw_api_key = r_key.json()["api_key"]
        assert raw_api_key.startswith("lh_")
        key_id = r_key.json()["item"]["id"]

        r_list_keys = client.get("/v1/api-keys")
        assert r_list_keys.status_code == 200
        assert any(k["id"] == key_id and "key_hash" not in k for k in r_list_keys.json()["items"])

        # Switch to split mode: /v1/translate stays open, /v1/admin & /v1/projects & /v1/chat/completions require auth
        old_mode = config.AUTH_MODE
        config.AUTH_MODE = "split"
        try:
            assert client.post("/v1/translate", json={"text": "One", "from": "en", "to": "uk"}).status_code == 200
            assert client.get("/v1/api-keys").status_code == 401
            # Translate-scoped key lacks admin/llm scope -> 403
            assert client.get("/v1/api-keys", headers={"X-API-Key": raw_api_key}).status_code == 403
            assert client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {raw_api_key}"}, json={"model": "lingua/auto", "messages": [{"role": "user", "content": "x"}]}).status_code == 403
            # Internal token has full access
            assert client.get("/v1/api-keys", headers={"X-Internal-Token": "test-internal-secret"}).status_code == 200

            # api_key mode: verify DeepL-Auth-Key header & LibreTranslate JSON body api_key
            config.AUTH_MODE = "api_key"
            assert client.post("/v2/translate", json={"text": "One", "target_lang": "UK"}).status_code == 401
            assert client.post(
                "/v2/translate",
                headers={"Authorization": f"DeepL-Auth-Key {raw_api_key}"},
                json={"text": "One", "target_lang": "UK"},
            ).status_code == 200
            assert client.post(
                "/translate",
                json={"q": "One", "source": "en", "target": "uk", "api_key": raw_api_key},
            ).status_code == 200
        finally:
            config.AUTH_MODE = old_mode

        assert client.delete(f"/v1/api-keys/{key_id}").status_code == 200

        # Guard flags disable compat routes dynamically
        config.ENABLE_LIBRETRANSLATE_COMPAT = False
        config.ENABLE_DEEPL_COMPAT = False
        assert client.get("/languages").status_code == 404
        assert client.post("/v2/translate", json={"text": "x", "target_lang": "UK"}).status_code == 404
