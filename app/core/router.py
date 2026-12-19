from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any

from app.core.vram import VramPriority
from app.db import get_app_setting, get_db, get_quick_cache, record_usage_event, set_quick_cache
from app.dictionaries.personal import is_lexical_candidate, upsert_personal_entry
from app.providers.base import (
    AnalyzeRequest,
    LlmRequest,
    LlmResponse,
    ProviderCallError,
    ProviderUnavailableError,
    TranslateRequest,
    TranslateResponse,
)
from app.providers.dictionary import DictionaryMissError
from app.providers.registry import provider_registry


@dataclass
class ChainStep:
    step_order: int
    provider_id: str
    model_override: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    enabled: bool = True


def compute_quick_cache_key(
    text: str,
    context: str | None,
    source_lang: str,
    target_lang: str,
    resolved_mode: str,
) -> str:
    # Matches Node v1 JSON.stringify key format for seamless migrated cache hits
    payload = json.dumps(
        {
            "text": text.strip(),
            "context": (context or "").strip(),
            "from": source_lang.strip().lower(),
            "to": target_lang.strip().lower(),
            "mode": resolved_mode,
        },
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ChainRouter:
    """Executes user-ordered fallback chains per task_tier while protecting deep cache purity."""

    def resolve_mode_and_tier(self, req: TranslateRequest) -> tuple[str, str]:
        if req.task_tier:
            resolved_mode = "fast" if req.task_tier == "word_fast" else "deep"
            return resolved_mode, req.task_tier

        words = [w for w in req.text.strip().split() if w]
        if req.mode == "fast":
            return "fast", "word_fast"
        if req.mode == "deep":
            return "deep", ("word_deep_analyze" if len(words) <= 3 or req.include_morphology else "snippet")

        # mode == 'auto'
        if len(words) <= 2 and not (req.context and req.context.strip()) and not req.include_morphology:
            return "fast", "word_fast"
        return "deep", ("word_deep_analyze" if len(words) <= 3 or req.include_morphology else "snippet")

    async def get_chain(self, task_tier: str) -> list[ChainStep]:
        async with get_db() as db:
            cur = await db.execute(
                """
                SELECT step_order, provider_id, model_override, params_json, enabled
                FROM routing_chains
                WHERE task_tier = ? AND enabled = 1
                ORDER BY step_order ASC
                """,
                (task_tier,),
            )
            rows = await cur.fetchall()
            steps: list[ChainStep] = []
            for r in rows:
                try:
                    params = json.loads(r["params_json"] or "{}")
                except Exception:
                    params = {}
                steps.append(
                    ChainStep(
                        step_order=int(r["step_order"]),
                        provider_id=str(r["provider_id"]),
                        model_override=r["model_override"],
                        params=params if isinstance(params, dict) else {},
                        enabled=bool(r["enabled"]),
                    )
                )
            return steps

    async def translate(self, req: TranslateRequest) -> TranslateResponse:
        resolved_mode, task_tier = self.resolve_mode_and_tier(req)
        cache_key = compute_quick_cache_key(req.text, req.context, req.source_lang, req.target_lang, resolved_mode)

        cached = await get_quick_cache(cache_key)
        if cached:
            await record_usage_event(
                task_tier=task_tier,
                provider_id=str(cached.get("provider", "cache")),
                model_id=cached.get("model"),
                cached=True,
                fallback=bool(cached.get("fallback", False)),
            )
            return TranslateResponse(
                translation=str(cached.get("translation", "")),
                provider=str(cached.get("provider", "cache")),
                model=cached.get("model"),
                lemma=cached.get("lemma"),
                article=cached.get("article"),
                plural=cached.get("plural"),
                grammar_note=cached.get("grammar_note"),
                explanation=cached.get("explanation"),
                cached=True,
                fallback=bool(cached.get("fallback", False)),
                latency_ms=0,
            )

        steps = await self.get_chain(task_tier)
        if not steps:
            raise ProviderUnavailableError("router", f"No enabled providers configured in chain '{task_tier}'")

        priority = VramPriority.P0 if task_tier in ("word_fast", "word_deep_analyze") else VramPriority.P1
        req.priority = priority
        errors: list[str] = []
        had_provider_failure = False

        for step in steps:
            prov = await provider_registry.get_provider(step.provider_id)
            if not prov or not prov.cfg.enabled:
                continue
            if not prov.cfg.has_capability("translate"):
                continue
            if not prov.is_available(priority):
                if prov.kind != "dictionary":
                    errors.append(f"{step.provider_id}: unavailable/cooldown")
                    had_provider_failure = True
                continue

            t0 = time.perf_counter()
            try:
                result = await prov.translate(req, model_override=step.model_override, step_params=step.params)
            except DictionaryMissError:
                continue
            except (ProviderUnavailableError, ProviderCallError) as exc:
                errors.append(f"{step.provider_id}: {exc}")
                had_provider_failure = True
                await record_usage_event(
                    task_tier=task_tier,
                    provider_id=step.provider_id,
                    model_id=step.model_override or prov.cfg.model,
                    status="error",
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                )
                continue

            is_fallback = had_provider_failure
            result.fallback = is_fallback
            is_non_llm_deep_fallback = resolved_mode == "deep" and prov.kind in ("deepl", "google")

            # Never pollute 'deep' cache with basic non-LLM fallback when GPU/LLM is temporarily down
            if not is_non_llm_deep_fallback:
                await set_quick_cache(cache_key, req.source_lang, req.target_lang, resolved_mode, result.provider, result.to_api_dict())

            # Auto-learn clean lexical entries into permanent personal dictionary (only non-dictionary providers)
            if prov.kind != "dictionary" and not is_non_llm_deep_fallback:
                await self._maybe_record_personal(req, result, prov.kind)

            await record_usage_event(
                task_tier=task_tier,
                provider_id=step.provider_id,
                model_id=result.model,
                cached=False,
                fallback=is_fallback,
                tokens_in=result.tokens_in,
                tokens_out=result.tokens_out,
                latency_ms=result.latency_ms,
            )
            return result

        # Last-resort offline compound breakdown when all online/LLM providers failed
        for step in steps:
            prov = await provider_registry.get_provider(step.provider_id)
            if prov and prov.kind == "dictionary" and hasattr(prov, "lookup_offline_fallback"):
                fb = await prov.lookup_offline_fallback(req)  # type: ignore[attr-defined]
                if fb:
                    await record_usage_event(
                        task_tier=task_tier,
                        provider_id=fb.provider,
                        model_id=fb.model,
                        cached=False,
                        fallback=True,
                        latency_ms=fb.latency_ms,
                    )
                    return fb

        raise ProviderUnavailableError("router", f"All providers in '{task_tier}' failed: {'; '.join(errors)[:400]}")

    async def _maybe_record_personal(self, req: TranslateRequest, result: TranslateResponse, provider_kind: str) -> None:
        try:
            if not is_lexical_candidate(req.text, req.source_lang, req.target_lang):
                return
            if await get_app_setting("personal_dict.auto_collect", "1") != "1":
                return
            is_llm = provider_kind in ("lm_studio", "gemini", "openai_compat")
            has_morph = bool(result.article or result.plural or result.grammar_note or result.explanation)
            level = 2 if (is_llm or has_morph) else 1
            if level < 2 and await get_app_setting("personal_dict.allow_mt_bare", "1") != "1":
                return
            await upsert_personal_entry(
                input_text=req.text,
                source_lang=req.source_lang,
                target_lang=req.target_lang,
                translation=result.translation,
                provider=result.model or result.provider,
                lemma=result.lemma,
                article=result.article,
                plural=result.plural,
                grammar_note=result.grammar_note,
                explanation=result.explanation,
                enrichment_level=level,
                has_context=bool(req.context and req.context.strip()),
            )
        except Exception:
            pass

    async def analyze(self, req: AnalyzeRequest) -> TranslateResponse:
        t_req = TranslateRequest(
            text=req.text,
            source_lang=req.source_lang,
            target_lang=req.target_lang,
            context=req.context,
            mode="deep",
            include_morphology=True,
            task_tier=req.task_tier or "word_deep_analyze",
            priority=VramPriority.P0,
        )
        return await self.translate(t_req)

    async def complete_chain(self, task_tier: str, req: LlmRequest, *, required_capability: str = "chat") -> LlmResponse:
        steps = await self.get_chain(task_tier)
        if not steps:
            raise ProviderUnavailableError("router", f"No enabled providers in chain '{task_tier}'")

        errors: list[str] = []
        attempted_local = False
        attempted_remote = False
        for step in steps:
            prov = await provider_registry.get_provider(step.provider_id)
            if not prov or not prov.cfg.enabled:
                continue
            if required_capability and not prov.cfg.has_capability(required_capability):
                continue
            if prov.cfg.is_local_gpu:
                attempted_local = True
            else:
                attempted_remote = True
            if not prov.is_available(req.priority):
                errors.append(f"{step.provider_id}: unavailable/cooldown")
                continue

            step_req = LlmRequest(
                messages=req.messages,
                model=req.model or step.model_override or prov.cfg.model,
                temperature=req.temperature if req.temperature is not None else step.params.get("temperature"),
                max_tokens=req.max_tokens if req.max_tokens is not None else step.params.get("max_tokens"),
                top_p=req.top_p if req.top_p is not None else step.params.get("top_p"),
                top_k=req.top_k if req.top_k is not None else step.params.get("top_k"),
                repetition_penalty=req.repetition_penalty if req.repetition_penalty is not None else step.params.get("repetition_penalty"),
                merge_system_to_user=req.merge_system_to_user if req.merge_system_to_user is not None else step.params.get("merge_system_to_user"),
                priority=req.priority,
                reasoning_effort=req.reasoning_effort or step.params.get("reasoning_effort"),
                json_mode=req.json_mode,
                response_schema=req.response_schema,
            )
            try:
                resp = await prov.complete(step_req)
                await record_usage_event(
                    task_tier=task_tier,
                    provider_id=step.provider_id,
                    model_id=resp.model,
                    tokens_in=resp.tokens_in,
                    tokens_out=resp.tokens_out,
                    latency_ms=resp.duration_ms,
                )
                return resp
            except (ProviderUnavailableError, ProviderCallError) as exc:
                errors.append(f"{step.provider_id}: {exc}")
                continue

        raise ProviderUnavailableError(
            "router",
            f"All LLM providers in '{task_tier}' failed: {'; '.join(errors)[:400]}",
            is_local_offline=(attempted_local and not attempted_remote),
        )


chain_router = ChainRouter()
