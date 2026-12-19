from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from app import config
from app.core.auth import invalidate_api_key_cache
from app.db import get_db, init_db
from app.main import app
from app.providers.base import ProviderConfig
from app.providers.registry import consolidate_duplicate_providers, provider_registry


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
    invalidate_api_key_cache()
    return tmp_path


@pytest.mark.asyncio
async def test_provider_models_discovery_and_consolidation(isolated_env: Path, monkeypatch: pytest.MonkeyPatch):
    await init_db()

    # Seed legacy duplicated endpoints (lm_local_mt + lm_local_editor sharing URL, plus 2 gemini rows)
    async with get_db() as db:
        await db.executemany(
            """
            INSERT INTO provider_endpoints
            (id, name, kind, base_url, model, api_key_env, capabilities_json, limits_json, enabled, is_local_gpu)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
            """,
            [
                ("lm_local_mt", "LM Studio MT", "lm_studio", "http://127.0.0.1:8085", "hy-mt3-7b", None, '["translate","chat"]', '{"temperature":0.2}', 1),
                ("lm_local_editor", "LM Studio Editor", "lm_studio", "http://127.0.0.1:8085", "qwen3.8-9b-distill", None, '["glossary","chat"]', '{"temperature":0.15,"reasoning_effort":"none"}', 1),
                ("cloud_gemma_hq", "Gemma 31B", "gemini", "https://generativelanguage.googleapis.com/v1beta", "gemma-4-31b-it", "GEMINI_API_KEY", '["chat","glossary"]', '{"rpd":14400,"thinking_level":"minimal"}', 0),
                ("cloud_gemini_flash", "Gemini 3.8", "gemini", "https://generativelanguage.googleapis.com/v1beta", "gemini-3.8-flash", "GEMINI_API_KEY", '["chat","glossary"]', '{"rpd":20,"thinking_level":"low"}', 0),
            ],
        )
        await db.executemany(
            "INSERT INTO routing_chains (task_tier, step_order, provider_id, enabled) VALUES (?, ?, ?, 1)",
            [
                ("book_pass1", 0, "lm_local_editor"),
                ("book_pass1", 1, "cloud_gemini_flash"),
                ("book_pass2", 0, "lm_local_mt"),
                ("book_pass2", 1, "cloud_gemma_hq"),
            ],
        )
        await db.commit()

    res = await consolidate_duplicate_providers(force=True)
    assert res["consolidated"] is True
    assert res["merged_groups"] == 2
    assert res["removed_providers"] == 2

    configs = await provider_registry.list_configs(enabled_only=False)
    assert len(configs) == 2

    gem_cfg = next(c for c in configs if c.kind == "gemini")
    assert gem_cfg.effective_limits("gemini-3.8-flash")["rpd"] == 20
    assert gem_cfg.effective_limits("gemma-4-31b-it")["rpd"] == 14400

    lm_cfg = next(c for c in configs if c.kind == "lm_studio")
    assert lm_cfg.effective_limits("qwen3.8-9b-distill").get("reasoning_effort") == "none"
    assert set(lm_cfg.selected_models) == {"hy-mt3-7b", "qwen3.8-9b-distill"}

    async with get_db() as db:
        cur = await db.execute("SELECT task_tier, step_order, provider_id, model_override FROM routing_chains ORDER BY task_tier, step_order")
        rows = [dict(r) for r in await cur.fetchall()]
    pass1_models = [r["model_override"] for r in rows if r["task_tier"] == "book_pass1"]
    assert pass1_models == ["qwen3.8-9b-distill", "gemini-3.8-flash"]

    # Verify /v1/providers/{id}/models discovery (both live mock & graceful offline)
    class FakeResp:
        def __init__(self, code: int, body: dict[str, Any]):
            self.status_code = code
            self._body = body

        def json(self) -> dict[str, Any]:
            return self._body

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise httpx.HTTPStatusError("err", request=None, response=None)  # type: ignore[arg-type]

    class FakeClient:
        async def get(self, url: str, **kwargs):
            if url.endswith("/api/v1/models"):
                return FakeResp(
                    200,
                    {
                        "models": [
                            {"key": "hy-mt3-7b", "display_name": "Hy MT3 7B", "loaded_instances": [{"id": "hy-mt3-7b"}], "max_context_length": 36608},
                            {"key": "qwen3.8-9b-distill", "display_name": "Qwen 3.8 9B", "loaded_instances": [], "max_context_length": 32768},
                        ]
                    },
                )
            raise httpx.ConnectError("offline")

    monkeypatch.setattr("app.providers.lmstudio.get_http_client", lambda: FakeClient())
    with TestClient(app) as client:
        r_disc = client.get(f"/v1/providers/{lm_cfg.id}/models?refresh=true")
        assert r_disc.status_code == 200
        d = r_disc.json()
        assert d["ok"] is True
        assert d["models"][0]["id"] == "hy-mt3-7b"
        assert d["models"][0]["loaded"] is True

        # Offline Gemini without API key gracefully returns ok=False HTTP 200 (never 500)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        r_gem = client.get(f"/v1/providers/{gem_cfg.id}/models?refresh=true")
        assert r_gem.status_code == 200
        assert r_gem.json()["ok"] is False

        # Updating selected_models via PATCH preserves model_overrides & returns updated working list
        r_patch_sel = client.patch(
            f"/v1/providers/{gem_cfg.id}",
            json={"selected_models": ["gemma-4-31b-it", "gemini-3.8-flash"]},
        )
        assert r_patch_sel.status_code == 200
        item_sel = r_patch_sel.json()["item"]
        assert item_sel["selected_models"] == ["gemma-4-31b-it", "gemini-3.8-flash"]
        assert "model_overrides" in item_sel["limits"]


def test_session_cookie_auth_csrf_and_instant_revocation(isolated_env: Path):
    with TestClient(app) as client:
        # 1. Seed a project & create scoped API key in open mode first
        r_proj = client.post(
            "/v1/projects",
            data={"title": "Auth Test", "source_lang": "en", "target_lang": "uk", "raw_text": "One two three."},
        )
        assert r_proj.status_code == 200
        pid = r_proj.json()["id"]

        r_key = client.post("/v1/api-keys", json={"name": "SPA Key", "scopes": ["projects", "translate", "admin"]})
        assert r_key.status_code == 200
        raw_key = r_key.json()["api_key"]
        key_id = r_key.json()["item"]["id"]

        config.AUTH_MODE = "api_key"
        try:
            # Unauthenticated fails
            assert client.get("/v1/projects").status_code == 401
            assert client.get("/v1/auth/me").json()["authenticated"] is False

            # Exchange API key -> HttpOnly session cookie
            r_login = client.post("/v1/auth/session", json={"api_key": raw_key})
            assert r_login.status_code == 200
            assert "lh_session=" in r_login.headers.get("set-cookie", "")
            assert "httponly" in r_login.headers.get("set-cookie", "").lower()

            # Cookie allows GET /v1/projects and /v1/auth/me cleanly without Authorization header
            assert client.get("/v1/projects").status_code == 200
            assert client.get("/v1/auth/me").json()["authenticated"] is True

            # Cookie mutation WITHOUT X-Requested-With / matching Origin -> 403 CSRF check
            r_csrf = client.post(
                f"/v1/projects/{pid}/glossary",
                json={"term_orig": "X", "term_trans": "Y"},
            )
            assert r_csrf.status_code == 403

            # Cookie mutation WITH X-Requested-With: fetch -> 200 OK
            r_ok = client.post(
                f"/v1/projects/{pid}/glossary",
                headers={"X-Requested-With": "fetch"},
                json={"term_orig": "X", "term_trans": "Y"},
            )
            assert r_ok.status_code == 200

            # Disable key via internal token -> cookie MUST be revoked immediately (401)
            r_dis = client.patch(
                f"/v1/api-keys/{key_id}",
                headers={"X-Internal-Token": "test-internal-secret"},
                json={"enabled": False},
            )
            assert r_dis.status_code == 200
            assert client.get("/v1/projects").status_code == 401
        finally:
            config.AUTH_MODE = "open"


def test_libretranslate_multipart_languages_health_and_chains_meta(isolated_env: Path):
    from app.providers.base import BaseProvider, TranslateResponse

    class MockTranslateProv(BaseProvider):
        async def translate(self, req, **kwargs):
            return TranslateResponse(translation=f"OK:{req.text}", provider="google", model=None)

    with TestClient(app) as client:
        provider_registry._cache["google_web"] = MockTranslateProv(
            ProviderConfig(id="google_web", name="Google", kind="google", capabilities=["translate"])
        )
        provider_registry._cache["deepl_web"] = MockTranslateProv(
            ProviderConfig(id="deepl_web", name="DeepL", kind="deepl", capabilities=["translate"])
        )

        # /v1/languages & /v1/chains tiers_meta
        r_lang = client.get("/v1/languages")
        assert r_lang.status_code == 200
        assert any(l["code"] == "uk" for l in r_lang.json()["items"])

        r_chains = client.get("/v1/chains")
        assert r_chains.status_code == 200
        assert "tiers_meta" in r_chains.json()
        assert len(r_chains.json()["tiers_meta"]) >= 6

        # /v1/health exposes gpu, vram, auth_mode, lmStudioOnline
        r_h = client.get("/v1/health")
        assert r_h.status_code == 200
        hd = r_h.json()
        assert "gpu" in hd and "vram" in hd and "auth_mode" in hd

        # Create translate key & test multipart/form-data on /translate under AUTH_MODE=api_key
        r_key = client.post("/v1/api-keys", json={"name": "Multipart Key", "scopes": ["translate"]})
        raw_key = r_key.json()["api_key"]

        config.AUTH_MODE = "api_key"
        try:
            r_bad = client.post(
                "/translate",
                data={"q": "Hello", "source": "en", "target": "uk", "api_key": "wrong"},
                files={"dummy": ("d.txt", b"1", "text/plain")},
            )
            assert r_bad.status_code == 401

            r_good = client.post(
                "/translate",
                data={"q": "Hello", "source": "en", "target": "uk", "api_key": raw_key},
                files={"dummy": ("d.txt", b"1", "text/plain")},
            )
            assert r_good.status_code == 200
            assert r_good.json()["translatedText"] == "OK:Hello"
        finally:
            config.AUTH_MODE = "open"
