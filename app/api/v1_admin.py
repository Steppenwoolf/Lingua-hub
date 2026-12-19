from __future__ import annotations

import json
import os
import re
import secrets
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from app import config
from app.core.auth import (
    SESSION_COOKIE_NAME,
    authenticate_raw_token,
    create_session_cookie_value,
    hash_api_key,
    invalidate_api_key_cache,
    require_auth,
    verify_session_cookie_value,
)
from app.core.vram import VramPriority, vram_arbitrator
from app.db import (
    check_db_health,
    get_app_setting,
    get_chunk_cache_count,
    get_daily_usage,
    get_db,
    get_quick_cache_count,
    pacific_today,
    set_app_setting,
)
from app.providers.base import SUPPORTED_LANGUAGES, get_http_client
from app.providers.registry import (
    SLUG_RE,
    VALID_PROVIDER_KINDS,
    consolidate_duplicate_providers,
    provider_registry,
    validate_api_key_env,
    validate_provider_url,
)

router = APIRouter(prefix="/v1", tags=["Admin & Routing"])


class ProviderCreateBody(BaseModel):
    id: str = Field(..., min_length=2, max_length=64)
    name: str = Field(..., min_length=1, max_length=120)
    kind: Literal["lm_studio", "gemini", "openai_compat", "deepl", "google", "dictionary"]
    base_url: str | None = None
    model: str | None = Field(default=None, max_length=160)
    selected_models: list[str] | None = None
    api_key_env: str | None = Field(default=None, max_length=64)
    capabilities: list[str] = Field(default_factory=lambda: ["translate"])
    limits: dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True
    is_local_gpu: bool = False


class ProviderPatchBody(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    base_url: str | None = None
    model: str | None = Field(default=None, max_length=160)
    selected_models: list[str] | None = None
    api_key_env: str | None = Field(default=None, max_length=64)
    capabilities: list[str] | None = None
    limits: dict[str, Any] | None = None
    enabled: bool | None = None
    is_local_gpu: bool | None = None


class ChainStepInput(BaseModel):
    provider_id: str = Field(..., min_length=2, max_length=64)
    model_override: str | None = Field(default=None, max_length=160)
    params: dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True


class ChainReplaceBody(BaseModel):
    steps: list[ChainStepInput] = Field(default_factory=list, max_length=20)
    offline_policy: Literal["fallback_chain", "wait_for_gpu"] | None = None


class ChainPolicyBody(BaseModel):
    offline_policy: Literal["fallback_chain", "wait_for_gpu"]


def _serialize_provider(cfg: Any) -> dict[str, Any]:
    return {
        "id": cfg.id,
        "name": cfg.name,
        "kind": cfg.kind,
        "base_url": cfg.base_url,
        "model": cfg.model,
        "selected_models": cfg.selected_models,
        "api_key_env": cfg.api_key_env,
        "has_api_key": bool(cfg.resolve_api_key()) if cfg.api_key_env else True,
        "capabilities": cfg.capabilities,
        "limits": cfg.limits,
        "enabled": cfg.enabled,
        "is_local_gpu": cfg.is_local_gpu,
    }


class SessionLoginBody(BaseModel):
    api_key: str = Field(default="", max_length=512)


@router.post("/auth/session")
async def create_browser_session(request: Request, body: SessionLoginBody | None = None) -> Response:
    raw_token = (body.api_key if body else "").strip()
    if not raw_token:
        auth_hdr = request.headers.get("Authorization", "").strip()
        if auth_hdr.lower().startswith("bearer "):
            raw_token = auth_hdr[7:].strip()
        else:
            raw_token = request.headers.get("X-API-Key", "").strip() or request.headers.get("X-Internal-Token", "").strip()

    auth_res = await authenticate_raw_token(raw_token)
    if not auth_res:
        raise HTTPException(status_code=401, detail="Invalid API key or internal token")
    key_id, scopes = auth_res
    cookie_val = create_session_cookie_value(key_id, scopes)
    is_https = request.url.scheme == "https" or request.headers.get("x-forwarded-proto", "").lower() == "https"
    resp = JSONResponse({"ok": True, "scopes": sorted(scopes)})
    resp.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=cookie_val,
        httponly=True,
        samesite="lax",
        secure=is_https,
        path="/",
        max_age=43200,
    )
    return resp


@router.delete("/auth/session")
async def delete_browser_session() -> Response:
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return resp


@router.get("/auth/me")
async def auth_me(request: Request) -> dict[str, Any]:
    if config.AUTH_MODE == "open":
        return {"auth_mode": config.AUTH_MODE, "authenticated": True, "scopes": ["*"]}
    auth_hdr = request.headers.get("Authorization", "").strip()
    hdr_tok = auth_hdr[7:].strip() if auth_hdr.lower().startswith("bearer ") else (
        request.headers.get("X-API-Key", "").strip() or request.headers.get("X-Internal-Token", "").strip()
    )
    if hdr_tok:
        res = await authenticate_raw_token(hdr_tok)
        if res:
            return {"auth_mode": config.AUTH_MODE, "authenticated": True, "scopes": sorted(res[1])}
    cookie_val = request.cookies.get(SESSION_COOKIE_NAME)
    s_res = await verify_session_cookie_value(cookie_val) if cookie_val else None
    if s_res:
        return {"auth_mode": config.AUTH_MODE, "authenticated": True, "scopes": sorted(s_res[1])}
    return {"auth_mode": config.AUTH_MODE, "authenticated": False, "scopes": []}


@router.get("/languages")
async def list_supported_languages() -> dict[str, Any]:
    return {"items": SUPPORTED_LANGUAGES}


@router.get("/health")
async def health(probe: bool = Query(default=False)) -> Response:
    db_ok = await check_db_health()
    if not db_ok:
        return JSONResponse({"status": "error", "db": False}, status_code=503)

    configs = await provider_registry.list_configs(enabled_only=True)
    deepl_cfg = next((c for c in configs if c.kind == "deepl" and c.resolve_api_key()), None)
    lm_cfg = next((c for c in configs if c.kind == "lm_studio"), None)

    if probe and lm_cfg and not vram_arbitrator.get_status().get("busy"):
        lm_url = (lm_cfg.base_url or config.LM_STUDIO_BASE_URL).rstrip("/")
        try:
            models = await vram_arbitrator.fetch_models(get_http_client(), lm_url, priority=VramPriority.P0)
            vram_arbitrator.mark_online()
            loaded_key = next(
                (str(m.get("key") or m.get("id") or "").strip() for m in models if m.get("loaded_instances")),
                None,
            )
            if loaded_key:
                vram_arbitrator._active_base_url = lm_url
                vram_arbitrator._active_model = loaded_key
            elif vram_arbitrator._active_base_url == lm_url:
                vram_arbitrator._active_model = None
        except Exception:
            pass

    quick_cnt = await get_quick_cache_count()
    chunk_cnt = await get_chunk_cache_count()
    vram_status = vram_arbitrator.get_status()

    return JSONResponse(
        {
            "status": "ok",
            "service": "lingua-hub",
            "version": config.APP_VERSION,
            "db": True,
            "auth_mode": config.AUTH_MODE,
            # Backward-compatible Node v1 / BookOrbit keys:
            "lmStudioOnline": vram_status["online"],
            "lmStudioModel": vram_status["active_model"] or (lm_cfg.model if lm_cfg and lm_cfg.model else config.LM_STUDIO_MODEL),
            "deeplConfigured": deepl_cfg is not None,
            "cacheCount": quick_cnt,
            # Extended v2 diagnostics:
            "chunkCacheCount": chunk_cnt,
            "vram": vram_status,
            "gpu": vram_status,
            "providersEnabled": len(configs),
        }
    )


@router.get("/providers", dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def list_providers() -> dict[str, Any]:
    configs = await provider_registry.list_configs(enabled_only=False)
    items = []
    for cfg in configs:
        prov = await provider_registry.get_provider(cfg.id)
        entry = _serialize_provider(cfg)
        entry["available"] = prov.is_available() if prov else False
        items.append(entry)
    return {"items": items}


@router.post("/providers", status_code=201, dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def create_provider(body: ProviderCreateBody) -> dict[str, Any]:
    pid = body.id.strip().lower()
    if not SLUG_RE.match(pid):
        raise HTTPException(status_code=400, detail="id must match ^[a-z0-9][a-z0-9_-]{1,63}$")
    if body.kind not in VALID_PROVIDER_KINDS:
        raise HTTPException(status_code=400, detail="Unsupported provider kind")
    try:
        clean_url = validate_provider_url(body.base_url)
        clean_env = validate_api_key_env(body.api_key_env)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    is_gpu = 1 if (body.is_local_gpu or body.kind == "lm_studio") else 0
    limits_dict = dict(body.limits or {})
    if body.selected_models is not None:
        clean_sel = [str(m).strip() for m in body.selected_models if str(m).strip()]
        limits_dict["selected_models"] = list(dict.fromkeys(clean_sel))
    elif body.model and body.model.strip():
        limits_dict.setdefault("selected_models", [body.model.strip()])
    primary_model = (body.model.strip() if body.model else None) or (
        (limits_dict.get("selected_models") or [None])[0]
    )
    async with get_db() as db:
        existing = await db.execute("SELECT 1 FROM provider_endpoints WHERE id = ?", (pid,))
        if await existing.fetchone():
            raise HTTPException(status_code=409, detail=f"Provider '{pid}' already exists")
        await db.execute(
            """
            INSERT INTO provider_endpoints
            (id, name, kind, base_url, model, api_key_env, capabilities_json, limits_json, enabled, is_local_gpu)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                pid,
                body.name.strip(),
                body.kind,
                clean_url,
                primary_model,
                clean_env,
                json.dumps(body.capabilities),
                json.dumps(limits_dict),
                1 if body.enabled else 0,
                is_gpu,
            ),
        )
        await db.commit()
    provider_registry.invalidate(pid)
    prov = await provider_registry.get_provider(pid)
    return {"item": _serialize_provider(prov.cfg)} if prov else {"ok": True}


@router.patch("/providers/{provider_id}", dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def update_provider(provider_id: str, body: ProviderPatchBody) -> dict[str, Any]:
    patch = body.model_dump(exclude_unset=True)
    if not patch:
        raise HTTPException(status_code=400, detail="No fields to update")
    updates: list[str] = []
    params: list[Any] = []
    try:
        if "name" in patch and patch["name"] is not None:
            updates.append("name = ?")
            params.append(str(patch["name"]).strip())
        if "base_url" in patch:
            updates.append("base_url = ?")
            params.append(validate_provider_url(patch["base_url"]))
        if "model" in patch:
            updates.append("model = ?")
            params.append(str(patch["model"]).strip() if patch["model"] else None)
        if "api_key_env" in patch:
            updates.append("api_key_env = ?")
            params.append(validate_api_key_env(patch["api_key_env"]))
        if "capabilities" in patch and patch["capabilities"] is not None:
            updates.append("capabilities_json = ?")
            params.append(json.dumps(patch["capabilities"]))
        if "selected_models" in patch and patch["selected_models"] is not None:
            clean_sel = list(dict.fromkeys(str(m).strip() for m in patch["selected_models"] if str(m).strip()))
            async with get_db() as db_cur:
                c_row = await db_cur.execute("SELECT limits_json FROM provider_endpoints WHERE id = ?", (provider_id,))
                cur_row = await c_row.fetchone()
                if not cur_row:
                    raise HTTPException(status_code=404, detail="Provider not found")
                cur_lim = json.loads(cur_row["limits_json"] or "{}") if cur_row else {}
                if not isinstance(cur_lim, dict):
                    cur_lim = {}
            cur_lim["selected_models"] = clean_sel
            updates.append("limits_json = ?")
            params.append(json.dumps(cur_lim))
            if "model" not in patch:
                updates.append("model = ?")
                params.append(clean_sel[0] if clean_sel else None)
        elif "limits" in patch and patch["limits"] is not None:
            updates.append("limits_json = ?")
            params.append(json.dumps(patch["limits"]))
        if "enabled" in patch and patch["enabled"] is not None:
            updates.append("enabled = ?")
            params.append(1 if patch["enabled"] else 0)
        if "is_local_gpu" in patch and patch["is_local_gpu"] is not None:
            updates.append("is_local_gpu = ?")
            params.append(1 if patch["is_local_gpu"] else 0)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    updates.append("updated_at = datetime('now')")
    params.append(provider_id)
    async with get_db() as db:
        cur = await db.execute(f"UPDATE provider_endpoints SET {', '.join(updates)} WHERE id = ?", params)
        await db.commit()
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Provider not found")
    provider_registry.invalidate(provider_id)
    prov = await provider_registry.get_provider(provider_id)
    return {"item": _serialize_provider(prov.cfg)} if prov else {"ok": True}


@router.delete("/providers/{provider_id}", dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def delete_provider(provider_id: str) -> dict[str, bool]:
    async with get_db() as db:
        cur = await db.execute("DELETE FROM provider_endpoints WHERE id = ?", (provider_id,))
        await db.commit()
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Provider not found")
    provider_registry.invalidate(provider_id)
    return {"deleted": True}


@router.post("/providers/{provider_id}/test", dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def test_provider(provider_id: str) -> dict[str, Any]:
    prov = await provider_registry.get_provider(provider_id)
    if not prov:
        raise HTTPException(status_code=404, detail="Provider not found")
    return await provider_registry.test_provider(provider_id)


@router.get("/providers/{provider_id}/models", dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def list_provider_models(provider_id: str, refresh: bool = Query(default=False)) -> dict[str, Any]:
    prov = await provider_registry.get_provider(provider_id)
    if not prov:
        raise HTTPException(status_code=404, detail="Provider not found")
    return await provider_registry.list_provider_models(provider_id, refresh=refresh)


@router.post("/providers/consolidate", dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def consolidate_providers() -> dict[str, Any]:
    return await consolidate_duplicate_providers(force=True)


_KNOWN_TIERS_META: dict[str, dict[str, Any]] = {
    "word_fast": {"order": 0, "label": "Fast Word Lookup", "description": "Single words & short phrases (cache + fast engines)"},
    "word_deep_analyze": {"order": 1, "label": "Deep Word Analysis", "description": "Morphology, article, plural & compound breakdown"},
    "snippet": {"order": 2, "label": "Contextual Snippets", "description": "Multi-sentence & paragraph translation"},
    "book_pass1": {"order": 3, "label": "Book Pass 1 (Glossary)", "description": "Terminology & proper noun extraction"},
    "book_pass2": {"order": 4, "label": "Book Pass 2 (Draft)", "description": "Main paragraph translation across chapters"},
    "book_pass3": {"order": 5, "label": "Book Pass 3 (Editorial)", "description": "Refinement & QA repair pass"},
}


@router.get("/chains", dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def list_chains() -> dict[str, Any]:
    async with get_db() as db:
        cur = await db.execute(
            "SELECT task_tier, step_order, provider_id, model_override, params_json, enabled FROM routing_chains ORDER BY task_tier, step_order"
        )
        rows = await cur.fetchall()
    grouped: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        tier = str(r["task_tier"])
        grouped.setdefault(tier, []).append(
            {
                "step_order": int(r["step_order"]),
                "provider_id": str(r["provider_id"]),
                "model_override": r["model_override"],
                "params": json.loads(r["params_json"] or "{}"),
                "enabled": bool(r["enabled"]),
            }
        )
    policies: dict[str, str] = {}
    tiers_meta: list[dict[str, Any]] = []
    sorted_tiers = sorted(
        grouped.keys(),
        key=lambda t: (_KNOWN_TIERS_META.get(t, {}).get("order", 100), t),
    )
    for tier in sorted_tiers:
        default_pol = "wait_for_gpu" if tier.startswith("book_") else "fallback_chain"
        policies[tier] = await get_app_setting(f"offline_policy.{tier}", default_pol)
        meta = _KNOWN_TIERS_META.get(tier, {})
        tiers_meta.append(
            {
                "id": tier,
                "label": meta.get("label", tier),
                "description": meta.get("description", ""),
            }
        )
    return {"chains": grouped, "policies": policies, "tiers_meta": tiers_meta}


@router.put("/chains/{task_tier}", dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def replace_chain(task_tier: str, body: ChainReplaceBody) -> dict[str, Any]:
    tier = task_tier.strip().lower()
    if not SLUG_RE.match(tier):
        raise HTTPException(status_code=400, detail="Invalid task_tier slug")

    async with get_db() as db:
        for step in body.steps:
            chk = await db.execute("SELECT 1 FROM provider_endpoints WHERE id = ?", (step.provider_id,))
            if not await chk.fetchone():
                raise HTTPException(status_code=400, detail=f"Unknown provider_id: '{step.provider_id}'")
        await db.execute("DELETE FROM routing_chains WHERE task_tier = ?", (tier,))
        for order_idx, step in enumerate(body.steps):
            await db.execute(
                """
                INSERT INTO routing_chains (task_tier, step_order, provider_id, model_override, params_json, enabled)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    tier,
                    order_idx,
                    step.provider_id,
                    step.model_override.strip() if step.model_override else None,
                    json.dumps(step.params),
                    1 if step.enabled else 0,
                ),
            )
        await db.commit()

    if body.offline_policy:
        await set_app_setting(f"offline_policy.{tier}", body.offline_policy)
    return {"ok": True, "task_tier": tier, "steps_count": len(body.steps)}


@router.patch("/chains/{task_tier}/policy", dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def update_chain_policy(task_tier: str, body: ChainPolicyBody) -> dict[str, Any]:
    tier = task_tier.strip().lower()
    if not SLUG_RE.match(tier):
        raise HTTPException(status_code=400, detail="Invalid task_tier slug")
    await set_app_setting(f"offline_policy.{tier}", body.offline_policy)
    return {"ok": True, "task_tier": tier, "offline_policy": body.offline_policy}


@router.get("/usage", dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def get_usage() -> dict[str, Any]:
    daily = await get_daily_usage()
    configs = await provider_registry.list_configs(enabled_only=False)
    limits_by_model: dict[str, dict[str, Any]] = {}
    for cfg in configs:
        if cfg.model and cfg.limits:
            limits_by_model[cfg.model] = cfg.limits
    async with get_db() as db:
        cur = await db.execute(
            """
            SELECT task_tier, provider_id, COUNT(*) AS requests,
                   SUM(cached) AS cached_hits, SUM(fallback) AS fallback_hits,
                   SUM(CASE WHEN status != 'ok' THEN 1 ELSE 0 END) AS errors,
                   ROUND(AVG(latency_ms), 1) AS avg_latency_ms
            FROM usage_events
            GROUP BY task_tier, provider_id
            ORDER BY requests DESC
            """
        )
        events = [dict(r) for r in await cur.fetchall()]
    return {
        "date_pt": pacific_today(),
        "daily_llm": daily,
        "items": daily,
        "model_limits": limits_by_model,
        "limits": limits_by_model,
        "events_summary": events,
        "cache": {
            "quick_count": await get_quick_cache_count(),
            "quick_max_entries": config.QUICK_CACHE_MAX_ENTRIES,
            "quick_ttl_days": config.QUICK_CACHE_TTL_DAYS,
            "chunk_count": await get_chunk_cache_count(),
            "chunk_max_entries": config.CHUNK_CACHE_MAX_ENTRIES,
            "chunk_ttl_days": config.CHUNK_CACHE_TTL_DAYS,
        },
    }


VALID_API_SCOPES = {"translate", "llm", "projects", "ingest", "read", "vocab", "benchmarks", "admin", "*"}


class ApiKeyCreateBody(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    scopes: list[str] = Field(default_factory=lambda: ["translate"])


@router.get("/api-keys", dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def list_api_keys() -> dict[str, Any]:
    async with get_db() as db:
        cur = await db.execute(
            """
            SELECT id, name, key_prefix, scopes_json, enabled, last_used_at, created_at
            FROM api_keys
            ORDER BY id DESC
            """
        )
        rows = await cur.fetchall()
    items = []
    for r in rows:
        try:
            scopes = json.loads(r["scopes_json"] or "[]")
        except Exception:
            scopes = []
        items.append(
            {
                "id": int(r["id"]),
                "name": r["name"],
                "key_prefix": r["key_prefix"],
                "scopes": scopes,
                "enabled": bool(r["enabled"]),
                "last_used_at": r["last_used_at"],
                "created_at": r["created_at"],
            }
        )
    return {"items": items}


@router.post("/api-keys", dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def create_api_key(body: ApiKeyCreateBody) -> dict[str, Any]:
    scopes = [s.strip() for s in body.scopes if s and s.strip()]
    if not scopes or any(s not in VALID_API_SCOPES for s in scopes):
        raise HTTPException(status_code=400, detail=f"scopes must be subset of {sorted(VALID_API_SCOPES)}")
    raw_key = f"lh_{secrets.token_urlsafe(24)}"
    key_prefix = raw_key[:10]
    key_hash = hash_api_key(raw_key)
    async with get_db() as db:
        cur = await db.execute(
            "INSERT INTO api_keys (name, key_prefix, key_hash, scopes_json, enabled) VALUES (?, ?, ?, ?, 1)",
            (body.name.strip(), key_prefix, key_hash, json.dumps(scopes)),
        )
        await db.commit()
        key_id = int(cur.lastrowid)
        cur2 = await db.execute(
            "SELECT id, name, key_prefix, scopes_json, enabled, last_used_at, created_at FROM api_keys WHERE id = ?",
            (key_id,),
        )
        row = await cur2.fetchone()
    return {
        "api_key": raw_key,
        "item": {
            "id": int(row["id"]),
            "name": row["name"],
            "key_prefix": row["key_prefix"],
            "scopes": json.loads(row["scopes_json"]),
            "enabled": bool(row["enabled"]),
            "last_used_at": row["last_used_at"],
            "created_at": row["created_at"],
        },
    }


class ApiKeyPatchBody(BaseModel):
    enabled: bool | None = None
    name: str | None = Field(default=None, min_length=1, max_length=120)


@router.patch("/api-keys/{key_id}", dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def patch_api_key(key_id: int, body: ApiKeyPatchBody) -> dict[str, Any]:
    patch = body.model_dump(exclude_unset=True)
    if not patch:
        raise HTTPException(status_code=400, detail="No fields to update")
    updates: list[str] = []
    params: list[Any] = []
    if "enabled" in patch and patch["enabled"] is not None:
        updates.append("enabled = ?")
        params.append(1 if patch["enabled"] else 0)
    if "name" in patch and patch["name"] is not None:
        updates.append("name = ?")
        params.append(patch["name"].strip())
    params.append(key_id)
    async with get_db() as db:
        cur = await db.execute(f"UPDATE api_keys SET {', '.join(updates)} WHERE id = ?", params)
        await db.commit()
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="API key not found")
    invalidate_api_key_cache(key_id)
    return {"ok": True, "id": key_id}


@router.delete("/api-keys/{key_id}", dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def delete_api_key(key_id: int) -> dict[str, bool]:
    async with get_db() as db:
        cur = await db.execute("DELETE FROM api_keys WHERE id = ?", (key_id,))
        await db.commit()
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="API key not found")
    invalidate_api_key_cache(key_id)
    return {"deleted": True}


@router.delete("/cache", dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def clear_cache(kind: Literal["all", "quick", "chunk"] = Query(default="all")) -> dict[str, int]:
    deleted_quick = 0
    deleted_chunk = 0
    async with get_db() as db:
        if kind in ("all", "quick"):
            cur = await db.execute("DELETE FROM quick_translation_cache")
            deleted_quick = int(cur.rowcount or 0)
        if kind in ("all", "chunk"):
            cur = await db.execute("DELETE FROM chunk_translation_cache")
            deleted_chunk = int(cur.rowcount or 0)
        await db.commit()
    return {"deleted_quick": deleted_quick, "deleted_chunk": deleted_chunk}


# ---------------------------------------------------------------------------
# External provider API keys stored securely in .env (masked on read only!)
# ---------------------------------------------------------------------------

_PROVIDER_KEY_ENV_RE = re.compile(r"^[A-Z][A-Z0-9_]{2,60}_(API_KEY|KEY)$")
_BLOCKED_KEY_ENVS = frozenset({
    "INTERNAL_API_TOKEN",
    "ADMIN_API_KEY",
    "SECRET_KEY",
    "SESSION_SECRET_KEY",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_ACCESS_KEY_ID",
    "GITHUB_API_KEY",
    "SSH_PRIVATE_KEY",
    "PRIVATE_KEY",
    "MASTER_KEY",
    "ENCRYPTION_KEY",
})
_COMMON_PROVIDER_KEYS: list[tuple[str, str]] = [
    ("GEMINI_API_KEY", "Google AI Studio (Gemini / Gemma)"),
    ("DEEPL_API_KEY", "DeepL API"),
    ("OPENAI_API_KEY", "OpenAI"),
    ("OPENROUTER_API_KEY", "OpenRouter"),
    ("DEEPSEEK_API_KEY", "DeepSeek"),
    ("MISTRAL_API_KEY", "Mistral"),
]


def _env_file_path() -> Path:
    return config.BASE_DIR / ".env"


def _read_env_file_map(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def _quote_dotenv_value(val: str) -> str:
    escaped = val.replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$")
    return f'"{escaped}"'


def _write_env_file_key(path: Path, key_name: str, value: str | None) -> None:
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines() if path.exists() else []
    new_lines: list[str] = []
    replaced = False
    for raw in lines:
        stripped = raw.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            k = stripped.split("=", 1)[0].strip()
            if k == key_name:
                if value is not None:
                    new_lines.append(f"{key_name}={_quote_dotenv_value(value)}")
                replaced = True
                continue
        new_lines.append(raw)
    if value is not None and not replaced:
        new_lines.append(f"{key_name}={_quote_dotenv_value(value)}")
    tmp = path.parent / f".{path.name}.{secrets.token_hex(6)}.tmp"
    content = ("\n".join(new_lines) + "\n").encode("utf-8")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, content)
    finally:
        os.close(fd)
    try:
        os.replace(str(tmp), str(path))
    except OSError:
        tmp.unlink(missing_ok=True)
        raise


def _mask_secret(value: str) -> str:
    if not value:
        return ""
    if len(value) <= 8:
        return "•" * len(value)
    return f"{value[:4]}…{value[-4:]}"


def _validate_provider_secret_name(name: str) -> str:
    cleaned = (name or "").strip().upper()
    if cleaned in _BLOCKED_KEY_ENVS or not _PROVIDER_KEY_ENV_RE.match(cleaned):
        raise HTTPException(
            status_code=400,
            detail="Env var name must match ^[A-Z][A-Z0-9_]+_(API_KEY|KEY)$ and cannot be a system token",
        )
    return cleaned


class ProviderSecretBody(BaseModel):
    value: str = Field(..., min_length=1, max_length=512)


@router.get("/provider-secrets", dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def list_provider_secrets() -> dict[str, Any]:
    env_map = _read_env_file_map(_env_file_path())
    label_map = dict(_COMMON_PROVIDER_KEYS)
    names: list[str] = [k for k, _ in _COMMON_PROVIDER_KEYS]

    # Include any custom *_API_KEY referenced by registered providers
    configs = await provider_registry.list_configs(enabled_only=False)
    for cfg in configs:
        if cfg.api_key_env and cfg.api_key_env not in names and cfg.api_key_env not in _BLOCKED_KEY_ENVS:
            if _PROVIDER_KEY_ENV_RE.match(cfg.api_key_env):
                names.append(cfg.api_key_env)
                label_map.setdefault(cfg.api_key_env, cfg.name)

    # Include any other *_API_KEY already stored in .env
    for k in env_map:
        if k not in names and k not in _BLOCKED_KEY_ENVS and _PROVIDER_KEY_ENV_RE.match(k):
            names.append(k)
            label_map.setdefault(k, k)

    items = []
    for name in names:
        raw_val = (os.getenv(name) or env_map.get(name) or "").strip()
        items.append(
            {
                "name": name,
                "label": label_map.get(name, name),
                "is_set": bool(raw_val),
                "masked": _mask_secret(raw_val),
                "in_env_file": name in env_map and bool(env_map[name]),
            }
        )
    return {"items": items}


@router.put("/provider-secrets/{name}", dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def set_provider_secret(name: str, body: ProviderSecretBody) -> dict[str, Any]:
    key_name = _validate_provider_secret_name(name)
    val = body.value.strip()
    if not val or "\n" in val or "\r" in val:
        raise HTTPException(status_code=400, detail="Secret value must be a single non-empty line")
    try:
        _write_env_file_key(_env_file_path(), key_name, val)
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Failed to persist secret to env file: {exc}") from exc
    os.environ[key_name] = val
    provider_registry.invalidate()
    return {
        "name": key_name,
        "is_set": True,
        "masked": _mask_secret(val),
        "in_env_file": True,
    }


@router.delete("/provider-secrets/{name}", dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def delete_provider_secret(name: str) -> dict[str, Any]:
    key_name = _validate_provider_secret_name(name)
    _write_env_file_key(_env_file_path(), key_name, None)
    os.environ.pop(key_name, None)
    provider_registry.invalidate()
    return {"name": key_name, "deleted": True}
