from __future__ import annotations

import json
import os
import re
import time
from typing import Any
from urllib.parse import urlparse

from app import config
from app.db import get_app_setting, get_db, set_app_setting
from app.providers.base import BaseProvider, LlmMessage, LlmRequest, ProviderConfig, TranslateRequest
from app.providers.deepl import DeepLProvider
from app.providers.dictionary import DictionaryProvider
from app.providers.gemini import GeminiProvider
from app.providers.google import GoogleTranslateProvider
from app.providers.lmstudio import LmStudioProvider
from app.providers.openai_compat import OpenAiCompatProvider

VALID_PROVIDER_KINDS = {"lm_studio", "gemini", "openai_compat", "deepl", "google", "dictionary"}
VALID_TASK_TIERS = {
    "word_fast",
    "word_deep_analyze",
    "snippet",
    "book_pass1",
    "book_pass2",
    "book_pass3",
}
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,63}$")
ENV_VAR_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,63}$")


def validate_provider_url(url: str | None) -> str | None:
    if url is None:
        return None
    cleaned = url.strip().rstrip("/")
    if not cleaned:
        return None
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("base_url must be a valid http:// or https:// URL")
    return cleaned


def validate_api_key_env(env_name: str | None) -> str | None:
    if env_name is None:
        return None
    cleaned = env_name.strip()
    if not cleaned:
        return None
    if not ENV_VAR_RE.match(cleaned):
        raise ValueError("api_key_env must be an uppercase env var name (e.g. GEMINI_API_KEY), never a raw secret")
    return cleaned


def _row_to_config(row: Any) -> ProviderConfig:
    try:
        caps = json.loads(row["capabilities_json"] or "[]")
    except Exception:
        caps = []
    try:
        limits = json.loads(row["limits_json"] or "{}")
    except Exception:
        limits = {}
    return ProviderConfig(
        id=str(row["id"]),
        name=str(row["name"]),
        kind=str(row["kind"]),
        base_url=row["base_url"],
        model=row["model"],
        api_key_env=row["api_key_env"],
        capabilities=[str(c) for c in caps] if isinstance(caps, list) else [],
        limits=limits if isinstance(limits, dict) else {},
        enabled=bool(row["enabled"]),
        is_local_gpu=bool(row["is_local_gpu"]),
    )


def _instantiate(cfg: ProviderConfig) -> BaseProvider:
    if cfg.kind == "lm_studio":
        return LmStudioProvider(cfg)
    if cfg.kind == "gemini":
        return GeminiProvider(cfg)
    if cfg.kind == "openai_compat":
        return OpenAiCompatProvider(cfg)
    if cfg.kind == "deepl":
        return DeepLProvider(cfg)
    if cfg.kind == "google":
        return GoogleTranslateProvider(cfg)
    if cfg.kind == "dictionary":
        return DictionaryProvider(cfg)
    raise ValueError(f"Unsupported provider kind: {cfg.kind}")


class ProviderRegistry:
    """Dynamic SQLite-backed provider registry with live reload & test probes."""

    def __init__(self) -> None:
        self._cache: dict[str, BaseProvider] = {}
        self._models_cache: dict[str, tuple[float, list[dict[str, Any]]]] = {}

    def invalidate(self, provider_id: str | None = None) -> None:
        if provider_id is None:
            self._cache.clear()
            self._models_cache.clear()
        else:
            self._cache.pop(provider_id, None)
            self._models_cache.pop(provider_id, None)

    async def list_configs(self, *, enabled_only: bool = False) -> list[ProviderConfig]:
        async with get_db() as db:
            sql = "SELECT * FROM provider_endpoints WHERE enabled = 1 ORDER BY id" if enabled_only else "SELECT * FROM provider_endpoints ORDER BY id"
            cur = await db.execute(sql)
            return [_row_to_config(r) for r in await cur.fetchall()]

    async def get_provider(self, provider_id: str) -> BaseProvider | None:
        if provider_id in self._cache:
            return self._cache[provider_id]
        async with get_db() as db:
            cur = await db.execute("SELECT * FROM provider_endpoints WHERE id = ?", (provider_id,))
            row = await cur.fetchone()
            if not row:
                return None
            inst = _instantiate(_row_to_config(row))
            self._cache[provider_id] = inst
            return inst

    async def find_by_kind(self, kind: str, *, enabled_only: bool = True) -> BaseProvider | None:
        configs = await self.list_configs(enabled_only=enabled_only)
        for cfg in configs:
            if cfg.kind == kind:
                return await self.get_provider(cfg.id)
        return None

    async def list_provider_models(self, provider_id: str, *, refresh: bool = False) -> dict[str, Any]:
        prov = await self.get_provider(provider_id)
        if not prov:
            return {"ok": False, "provider_id": provider_id, "models": [], "cached": False, "error": "Provider not found"}

        now = time.monotonic()
        if not refresh and provider_id in self._models_cache:
            ts, cached_models = self._models_cache[provider_id]
            if (now - ts) < 45.0:
                return {"ok": True, "provider_id": provider_id, "models": cached_models, "cached": True}

        try:
            models = await prov.list_models()
            self._models_cache[provider_id] = (now, models)
            return {"ok": True, "provider_id": provider_id, "models": models, "cached": False}
        except Exception as exc:
            fallback_models = [{"id": prov.cfg.model, "label": prov.cfg.model, "loaded": False}] if prov.cfg.model else []
            return {
                "ok": False,
                "provider_id": provider_id,
                "models": fallback_models,
                "cached": False,
                "error": str(exc),
            }

    async def test_provider(self, provider_id: str) -> dict[str, Any]:
        prov = await self.get_provider(provider_id)
        if not prov:
            return {"ok": False, "error": "Provider not found"}
        try:
            if prov.kind in ("deepl", "google"):
                res = await prov.translate(TranslateRequest(text="Hello", source_lang="en", target_lang="uk", mode="fast"))
                return {"ok": True, "sample": res.translation, "latency_ms": res.latency_ms}
            if prov.kind == "dictionary":
                ok = prov.is_available()
                return {
                    "ok": ok,
                    "sample": "Offline dictionary index ready" if ok else "No dictionary sources imported yet",
                    "latency_ms": 0,
                }
            if prov.kind == "lm_studio":
                hc = await prov.health_check()
                if not hc.get("ok"):
                    return hc
                llm_res = await prov.complete(
                    LlmRequest(
                        messages=[LlmMessage(role="user", content="Reply with OK only.")],
                        max_tokens=64,
                        temperature=0.0,
                    )
                )
                return {"ok": True, "sample": llm_res.content[:80], "model": llm_res.model, "latency_ms": llm_res.duration_ms}
            if prov.kind in ("gemini", "openai_compat"):
                llm_res = await prov.complete(
                    LlmRequest(
                        messages=[LlmMessage(role="user", content="Reply with OK only.")],
                        max_tokens=64,
                        temperature=0.0,
                    )
                )
                return {"ok": True, "sample": llm_res.content[:80], "model": llm_res.model, "latency_ms": llm_res.duration_ms}
            return {"ok": False, "error": f"Unsupported provider kind '{prov.kind}'"}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}


provider_registry = ProviderRegistry()


async def _backfill_selected_models() -> None:
    """Ensure every LLM provider without explicit limits.selected_models gets its chain/default models."""
    async with get_db() as db:
        cur = await db.execute("SELECT id, kind, model, limits_json FROM provider_endpoints")
        rows = [dict(r) for r in await cur.fetchall()]
        for r in rows:
            if r["kind"] not in ("lm_studio", "gemini", "openai_compat"):
                continue
            lim = json.loads(r.get("limits_json") or "{}")
            if not isinstance(lim, dict):
                lim = {}
            if isinstance(lim.get("selected_models"), list):
                continue
            selected: list[str] = []
            cur_rc = await db.execute(
                "SELECT model_override FROM routing_chains WHERE provider_id = ? AND model_override IS NOT NULL AND model_override != '' ORDER BY task_tier, step_order",
                (r["id"],),
            )
            for rc in await cur_rc.fetchall():
                mv = str(rc["model_override"]).strip()
                if mv and mv not in selected:
                    selected.append(mv)
            default_m = str(r.get("model") or "").strip()
            if default_m and default_m not in selected:
                selected.append(default_m)
            lim["selected_models"] = selected
            await db.execute(
                "UPDATE provider_endpoints SET limits_json = ? WHERE id = ?",
                (json.dumps(lim), r["id"]),
            )
        await db.commit()


async def consolidate_duplicate_providers(*, force: bool = False) -> dict[str, Any]:
    """Idempotently merge duplicate lm_studio / gemini endpoints that share the same URL/key env."""
    if not force and await get_app_setting("providers_consolidated_v21", "") == "1":
        await _backfill_selected_models()
        return {"consolidated": False, "merged_groups": 0, "removed_providers": 0}

    merged_groups = 0
    removed_providers = 0

    async with get_db() as db:
        cur = await db.execute("SELECT * FROM provider_endpoints ORDER BY id")
        rows = [dict(r) for r in await cur.fetchall()]

        groups: dict[tuple[str, ...], list[dict[str, Any]]] = {}
        for r in rows:
            kind = str(r["kind"])
            if kind == "lm_studio":
                key = ("lm_studio", str(r["base_url"] or config.LM_STUDIO_BASE_URL).strip().rstrip("/").lower())
            elif kind == "gemini":
                key = (
                    "gemini",
                    str(r["base_url"] or "https://generativelanguage.googleapis.com/v1beta").strip().rstrip("/").lower(),
                    str(r["api_key_env"] or "").strip(),
                )
            else:
                continue
            groups.setdefault(key, []).append(r)

        for key, members in groups.items():
            if len(members) <= 1:
                continue
            merged_groups += 1
            preferred = next((m for m in members if m["id"] in ("lm_local", "gemini_cloud")), members[0])
            canon_id = str(preferred["id"])

            caps: list[str] = []
            merged_limits: dict[str, Any] = {}
            overrides: dict[str, dict[str, Any]] = {}
            for m in members:
                for c in json.loads(m.get("capabilities_json") or "[]"):
                    if c not in caps:
                        caps.append(c)
                m_lim = json.loads(m.get("limits_json") or "{}")
                if isinstance(m_lim, dict):
                    existing_ov = m_lim.get("model_overrides")
                    if isinstance(existing_ov, dict):
                        for mk, mv in existing_ov.items():
                            if isinstance(mv, dict):
                                overrides[str(mk)] = mv
                    clean_m_lim = {k: v for k, v in m_lim.items() if k not in ("model_overrides", "selected_models")}
                    if m["id"] == canon_id:
                        merged_limits = {**clean_m_lim, **merged_limits}
                    m_model = str(m.get("model") or "").strip()
                    if m_model and clean_m_lim:
                        overrides.setdefault(m_model, {}).update(clean_m_lim)

            if overrides:
                merged_limits["model_overrides"] = overrides

            canon_name = "LM Studio (Local GPU)" if key[0] == "lm_studio" else "Google AI Studio (Gemini / Gemma)"
            await db.execute(
                "UPDATE provider_endpoints SET name = ?, capabilities_json = ?, limits_json = ?, updated_at = datetime('now') WHERE id = ?",
                (canon_name, json.dumps(caps), json.dumps(merged_limits), canon_id),
            )

            for m in members:
                dup_id = str(m["id"])
                dup_model = str(m.get("model") or "").strip()
                m_lim = json.loads(m.get("limits_json") or "{}")
                if dup_id == canon_id:
                    if dup_model:
                        await db.execute(
                            "UPDATE routing_chains SET model_override = COALESCE(NULLIF(model_override, ''), ?) WHERE provider_id = ?",
                            (dup_model, canon_id),
                        )
                    continue

                dup_params = {}
                if isinstance(m_lim, dict):
                    for pk in ("temperature", "max_tokens", "reasoning_effort", "thinking_level"):
                        if pk in m_lim:
                            dup_params[pk] = m_lim[pk]
                cur_rc = await db.execute(
                    "SELECT task_tier, step_order, model_override, params_json FROM routing_chains WHERE provider_id = ?",
                    (dup_id,),
                )
                for rc in await cur_rc.fetchall():
                    try:
                        ep = json.loads(rc["params_json"] or "{}")
                    except Exception:
                        ep = {}
                    new_params = {**dup_params, **(ep if isinstance(ep, dict) else {})}
                    new_mod = rc["model_override"] or dup_model or None
                    await db.execute(
                        "UPDATE routing_chains SET provider_id = ?, model_override = ?, params_json = ? WHERE task_tier = ? AND step_order = ?",
                        (canon_id, new_mod, json.dumps(new_params), rc["task_tier"], rc["step_order"]),
                    )
                await db.execute("DELETE FROM provider_endpoints WHERE id = ?", (dup_id,))
                removed_providers += 1

        # Deduplicate consecutive identical (provider_id, model_override) in each tier and re-index step_order
        cur_tiers = await db.execute("SELECT DISTINCT task_tier FROM routing_chains")
        for tr in await cur_tiers.fetchall():
            tier = str(tr["task_tier"])
            cur_steps = await db.execute(
                "SELECT provider_id, model_override, params_json, enabled FROM routing_chains WHERE task_tier = ? ORDER BY step_order",
                (tier,),
            )
            seen_pairs: set[tuple[str, str]] = set()
            kept: list[tuple[str, str | None, str, int]] = []
            for st in await cur_steps.fetchall():
                pair = (str(st["provider_id"]), str(st["model_override"] or ""))
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                kept.append((str(st["provider_id"]), st["model_override"], str(st["params_json"] or "{}"), int(st["enabled"])))
            await db.execute("DELETE FROM routing_chains WHERE task_tier = ?", (tier,))
            for idx, (pid, mov, pj, en) in enumerate(kept):
                await db.execute(
                    "INSERT INTO routing_chains (task_tier, step_order, provider_id, model_override, params_json, enabled) VALUES (?, ?, ?, ?, ?, ?)",
                    (tier, idx, pid, mov, pj, en),
                )
        await db.commit()

    await _backfill_selected_models()
    await set_app_setting("providers_consolidated_v21", "1")
    provider_registry.invalidate()
    return {"consolidated": True, "merged_groups": merged_groups, "removed_providers": removed_providers}


async def _ensure_local_dict_seeded() -> None:
    """One-time non-intrusive registration of local_dict provider & word_fast step 0."""
    if await get_app_setting("seeded_local_dict_v1", "") == "1":
        return
    async with get_db() as db:
        await db.execute(
            """
            INSERT OR IGNORE INTO provider_endpoints
            (id, name, kind, base_url, model, api_key_env, capabilities_json, limits_json, enabled, is_local_gpu)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, 0)
            """,
            (
                "local_dict",
                "Offline Dictionaries (SQLite)",
                "dictionary",
                None,
                None,
                None,
                json.dumps(["translate"]),
                json.dumps({}),
            ),
        )
        cur = await db.execute("SELECT 1 FROM routing_chains WHERE task_tier = 'word_fast' AND provider_id = 'local_dict'")
        if not await cur.fetchone():
            existing_cur = await db.execute(
                "SELECT provider_id, model_override, params_json, enabled FROM routing_chains WHERE task_tier = 'word_fast' ORDER BY step_order ASC"
            )
            existing_steps = await existing_cur.fetchall()
            await db.execute("DELETE FROM routing_chains WHERE task_tier = 'word_fast'")
            await db.execute(
                "INSERT INTO routing_chains (task_tier, step_order, provider_id, model_override, params_json, enabled) VALUES ('word_fast', 0, 'local_dict', NULL, '{}', 1)"
            )
            for idx, st in enumerate(existing_steps, start=1):
                await db.execute(
                    "INSERT INTO routing_chains (task_tier, step_order, provider_id, model_override, params_json, enabled) VALUES ('word_fast', ?, ?, ?, ?, ?)",
                    (idx, st["provider_id"], st["model_override"], st["params_json"], st["enabled"]),
                )
        await db.commit()
    await set_app_setting("seeded_local_dict_v1", "1")
    provider_registry.invalidate()


async def seed_default_providers_and_chains() -> None:
    """Populate initial editable providers & routing chains ONLY if provider_endpoints is empty."""
    async with get_db() as db:
        cur = await db.execute("SELECT COUNT(*) AS cnt FROM provider_endpoints")
        existing_cnt = int((await cur.fetchone())["cnt"])

    if existing_cnt > 0:
        await consolidate_duplicate_providers(force=False)
        await _ensure_local_dict_seeded()
        return

    async with get_db() as db:
        defaults: list[tuple[Any, ...]] = [
            (
                "lm_local",
                "LM Studio (Local GPU)",
                "lm_studio",
                config.LM_STUDIO_BASE_URL,
                config.LM_STUDIO_MODEL,
                None,
                json.dumps(["translate", "analyze", "chat", "json", "glossary", "edit"]),
                json.dumps(
                    {
                        "temperature": 0.2,
                        "max_tokens": 4096,
                        "selected_models": [config.LM_STUDIO_MODEL, config.LM_EDITOR_MODEL]
                        if config.LM_EDITOR_MODEL != config.LM_STUDIO_MODEL
                        else [config.LM_STUDIO_MODEL],
                        "model_overrides": {
                            config.LM_STUDIO_MODEL: {"temperature": 0.2, "max_tokens": 2048},
                            config.LM_EDITOR_MODEL: {"temperature": 0.15, "max_tokens": 4096, "reasoning_effort": "none"},
                        },
                    }
                ),
                1,
                1,
            ),
            (
                "deepl_web",
                "DeepL API",
                "deepl",
                config.DEEPL_API_URL,
                None,
                "DEEPL_API_KEY",
                json.dumps(["translate"]),
                json.dumps({"timeout_sec": 8.0}),
                1,
                0,
            ),
            (
                "google_web",
                "Google Translate (Web Fallback)",
                "google",
                None,
                None,
                None,
                json.dumps(["translate"]),
                json.dumps({"timeout_sec": 6.0}),
                1,
                0,
            ),
        ]

        if os.getenv("GEMINI_API_KEY", "").strip():
            defaults.append(
                (
                    "gemini_cloud",
                    "Google AI Studio (Gemini / Gemma)",
                    "gemini",
                    "https://generativelanguage.googleapis.com/v1beta",
                    "gemma-4-31b-it",
                    "GEMINI_API_KEY",
                    json.dumps(["translate", "analyze", "chat", "json", "glossary", "edit"]),
                    json.dumps(
                        {
                            "rpm": 24,
                            "tpm": 200000,
                            "rpd": 14400,
                            "thinking_level": "minimal",
                            "max_tokens": 8192,
                            "selected_models": ["gemma-4-31b-it", "gemma-4-26b-a4b-it", "gemini-3.8-flash"],
                            "model_overrides": {
                                "gemma-4-26b-a4b-it": {"rpm": 24, "tpm": 200000, "rpd": 14400, "thinking_level": "minimal", "max_tokens": 8192},
                                "gemma-4-31b-it": {"rpm": 24, "tpm": 200000, "rpd": 14400, "thinking_level": "minimal", "max_tokens": 8192},
                                "gemini-3.8-flash": {"rpm": 4, "tpm": 220000, "rpd": 20, "thinking_level": "low", "max_tokens": 8192},
                            },
                        }
                    ),
                    1,
                    0,
                )
            )

        if os.getenv("OPENAI_COMPAT_BASE_URL", "").strip() and os.getenv("OPENAI_COMPAT_MODEL", "").strip():
            defaults.append(
                (
                    "openai_compat_default",
                    f"OpenAI-Compat ({os.getenv('OPENAI_COMPAT_MODEL', '').strip()})",
                    "openai_compat",
                    os.getenv("OPENAI_COMPAT_BASE_URL", "").strip().rstrip("/"),
                    os.getenv("OPENAI_COMPAT_MODEL", "").strip(),
                    "OPENAI_COMPAT_API_KEY" if os.getenv("OPENAI_COMPAT_API_KEY", "").strip() else None,
                    json.dumps(["translate", "analyze", "chat", "json", "glossary", "edit"]),
                    json.dumps({"temperature": 0.2, "max_tokens": 4096}),
                    1,
                    0,
                )
            )

        await db.executemany(
            """
            INSERT OR IGNORE INTO provider_endpoints
            (id, name, kind, base_url, model, api_key_env, capabilities_json, limits_json, enabled, is_local_gpu)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            defaults,
        )

        ids = {d[0] for d in defaults}
        chains: dict[str, list[tuple[str, str | None, dict[str, Any]]]] = {
            "word_fast": [
                ("deepl_web", None, {}),
                ("google_web", None, {}),
                ("lm_local", config.LM_STUDIO_MODEL, {}),
                ("gemini_cloud", "gemma-4-26b-a4b-it", {}),
            ],
            "word_deep_analyze": [
                ("lm_local", config.LM_STUDIO_MODEL, {}),
                ("gemini_cloud", "gemma-4-26b-a4b-it", {}),
                ("openai_compat_default", None, {}),
                ("deepl_web", None, {}),
                ("google_web", None, {}),
            ],
            "snippet": [
                ("lm_local", config.LM_STUDIO_MODEL, {}),
                ("gemini_cloud", "gemma-4-26b-a4b-it", {}),
                ("openai_compat_default", None, {}),
                ("deepl_web", None, {}),
                ("google_web", None, {}),
            ],
            "book_pass1": [
                ("lm_local", config.LM_EDITOR_MODEL, {"temperature": 0.1, "reasoning_effort": "none"}),
                ("gemini_cloud", "gemini-3.8-flash", {}),
                ("gemini_cloud", "gemma-4-31b-it", {}),
                ("openai_compat_default", None, {}),
            ],
            "book_pass2": [
                ("lm_local", config.LM_STUDIO_MODEL, {"temperature": 0.2}),
                ("gemini_cloud", "gemma-4-31b-it", {}),
                ("openai_compat_default", None, {}),
            ],
            "book_pass3": [
                ("lm_local", config.LM_EDITOR_MODEL, {"temperature": 0.15, "reasoning_effort": "none"}),
                ("gemini_cloud", "gemma-4-31b-it", {}),
                ("openai_compat_default", None, {}),
            ],
        }
        for tier, steps in chains.items():
            order_idx = 0
            for pid, mod, prm in steps:
                if pid not in ids:
                    continue
                await db.execute(
                    "INSERT OR IGNORE INTO routing_chains (task_tier, step_order, provider_id, model_override, params_json, enabled) VALUES (?, ?, ?, ?, ?, 1)",
                    (tier, order_idx, pid, mod, json.dumps(prm)),
                )
                order_idx += 1
        await db.commit()

    await set_app_setting("providers_consolidated_v21", "1")
    await _ensure_local_dict_seeded()
    for tier in ("word_fast", "word_deep_analyze", "snippet"):
        await set_app_setting(f"offline_policy.{tier}", "fallback_chain")
    for tier in ("book_pass1", "book_pass2", "book_pass3"):
        await set_app_setting(f"offline_policy.{tier}", "wait_for_gpu")
    provider_registry.invalidate()
