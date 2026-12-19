from __future__ import annotations

import asyncio
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.core.auth import require_auth
from app.core.router import chain_router
from app.core.vram import VramPriority
from app.providers.base import (
    AnalyzeRequest,
    LlmMessage,
    LlmRequest,
    ProviderCallError,
    ProviderUnavailableError,
    TranslateRequest,
)
from app.providers.registry import provider_registry

router = APIRouter(prefix="/v1", tags=["Translation"])


class TranslateBody(BaseModel):
    text: str = Field(..., min_length=1, max_length=20000)
    context: str | None = Field(default=None, max_length=20000)
    from_lang: str = Field(default="de", alias="from", min_length=2, max_length=16)
    to: str = Field(default="uk", min_length=2, max_length=16)
    mode: Literal["auto", "fast", "deep"] = "auto"
    include_morphology: bool = False
    task_tier: str | None = Field(default=None, max_length=64)

    model_config = {"populate_by_name": True}


class BatchTranslateItem(BaseModel):
    text: str = Field(..., min_length=1, max_length=20000)
    context: str | None = Field(default=None, max_length=20000)
    from_lang: str | None = Field(default=None, alias="from", min_length=2, max_length=16)
    to: str | None = Field(default=None, min_length=2, max_length=16)
    mode: Literal["auto", "fast", "deep"] | None = None

    model_config = {"populate_by_name": True}


class BatchTranslateBody(BaseModel):
    items: list[BatchTranslateItem] = Field(..., min_length=1, max_length=100)
    from_lang: str = Field(default="de", alias="from", min_length=2, max_length=16)
    to: str = Field(default="uk", min_length=2, max_length=16)
    mode: Literal["auto", "fast", "deep"] = "auto"
    task_tier: str | None = Field(default=None, max_length=64)

    model_config = {"populate_by_name": True}


class AnalyzeBody(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)
    context: str | None = Field(default=None, max_length=10000)
    from_lang: str = Field(default="de", alias="from", min_length=2, max_length=16)
    to: str = Field(default="uk", min_length=2, max_length=16)
    task_tier: str | None = Field(default=None, max_length=64)

    model_config = {"populate_by_name": True}


class LlmMessageBody(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(..., min_length=1, max_length=60000)


class LlmCompleteBody(BaseModel):
    messages: list[LlmMessageBody] = Field(..., min_length=1, max_length=20)
    provider_id: str | None = Field(default=None, max_length=64)
    task_tier: str | None = Field(default=None, max_length=64)
    model: str | None = Field(default=None, min_length=1, max_length=120)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=16384)
    priority: Literal["high", "normal", "low"] = "low"
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high"] | None = None
    json_mode: bool = False


@router.post("/translate", dependencies=[Depends(require_auth("translate"))])
async def translate(body: TranslateBody) -> dict[str, Any]:
    text = body.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="text must not be empty")
    req = TranslateRequest(
        text=text,
        source_lang=body.from_lang.strip(),
        target_lang=body.to.strip(),
        context=body.context,
        mode=body.mode,
        include_morphology=body.include_morphology,
        task_tier=body.task_tier,
    )
    try:
        res = await chain_router.translate(req)
        return res.to_api_dict()
    except ProviderUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ProviderCallError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.post("/translate/batch", dependencies=[Depends(require_auth("translate"))])
async def translate_batch(body: BatchTranslateBody) -> dict[str, Any]:
    sem = asyncio.Semaphore(4)
    dedup: dict[tuple[str, str, str, str, str], asyncio.Task[dict[str, Any]]] = {}

    async def _run_one(item: BatchTranslateItem) -> dict[str, Any]:
        async with sem:
            req = TranslateRequest(
                text=item.text.strip(),
                source_lang=(item.from_lang or body.from_lang).strip(),
                target_lang=(item.to or body.to).strip(),
                context=item.context,
                mode=item.mode or body.mode,
                task_tier=body.task_tier,
            )
            try:
                res = await chain_router.translate(req)
                return {"ok": True, **res.to_api_dict()}
            except (ProviderUnavailableError, ProviderCallError) as exc:
                return {"ok": False, "error": str(exc)}

    tasks: list[asyncio.Task[dict[str, Any]]] = []
    for it in body.items:
        key = (
            it.text.strip(),
            (it.context or "").strip(),
            (it.from_lang or body.from_lang).strip().lower(),
            (it.to or body.to).strip().lower(),
            it.mode or body.mode,
        )
        if key not in dedup:
            dedup[key] = asyncio.create_task(_run_one(it))
        tasks.append(dedup[key])

    results = await asyncio.gather(*tasks)
    return {"items": [dict(r) for r in results], "total": len(results)}


@router.post("/analyze", dependencies=[Depends(require_auth("translate"))])
async def analyze(body: AnalyzeBody) -> dict[str, Any]:
    text = body.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="text must not be empty")
    req = AnalyzeRequest(
        text=text,
        source_lang=body.from_lang.strip(),
        target_lang=body.to.strip(),
        context=body.context,
        task_tier=body.task_tier,
    )
    try:
        res = await chain_router.analyze(req)
        return res.to_api_dict()
    except ProviderUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ProviderCallError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.post("/llm/complete", dependencies=[Depends(require_auth("llm", protected_in_split=True))])
async def llm_complete(body: LlmCompleteBody) -> dict[str, Any]:
    prio_map = {"high": VramPriority.P0, "normal": VramPriority.P1, "low": VramPriority.P2}
    llm_req = LlmRequest(
        messages=[LlmMessage(role=m.role, content=m.content) for m in body.messages],
        model=body.model,
        temperature=body.temperature,
        max_tokens=body.max_tokens,
        priority=prio_map[body.priority],
        reasoning_effort=body.reasoning_effort,
        json_mode=body.json_mode,
    )
    try:
        if body.provider_id:
            prov = await provider_registry.get_provider(body.provider_id)
            if not prov:
                raise HTTPException(status_code=404, detail=f"Provider '{body.provider_id}' not found")
            res = await prov.complete(llm_req)
        elif body.task_tier:
            res = await chain_router.complete_chain(body.task_tier, llm_req)
        else:
            lm_prov = await provider_registry.find_by_kind("lm_studio", enabled_only=True)
            if lm_prov:
                res = await lm_prov.complete(llm_req)
            else:
                res = await chain_router.complete_chain("snippet", llm_req)
        return {
            "content": res.content,
            "model": res.model,
            "provider": res.provider_id,
            "tokensIn": res.tokens_in,
            "tokensOut": res.tokens_out,
            "durationMs": res.duration_ms,
        }
    except HTTPException:
        raise
    except ProviderUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ProviderCallError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
