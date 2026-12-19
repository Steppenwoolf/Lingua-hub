from __future__ import annotations

import json
import time
import uuid
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.core.auth import require_auth
from app.core.router import chain_router
from app.core.vram import VramPriority
from app.providers.base import (
    LlmMessage,
    LlmRequest,
    ProviderCallError,
    ProviderUnavailableError,
)
from app.providers.registry import provider_registry

router = APIRouter(prefix="/v1", tags=["OpenAI-Compatible"])

_VIRTUAL_MODELS = [
    "lingua/auto",
    "lingua/fast",
    "lingua/deep",
    "lingua/local",
    "lingua/cloud",
]


class OpenAiMessage(BaseModel):
    role: Literal["system", "user", "assistant", "developer"]
    content: Any


class OpenAiChatRequest(BaseModel):
    model: str = Field(default="lingua/auto", min_length=1, max_length=160)
    messages: list[OpenAiMessage] = Field(..., min_length=1, max_length=64)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=32768)
    stream: bool = False


def _flatten_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(p for p in parts if p)
    return str(content or "")


async def _resolve_target_provider(model_name: str):
    """Resolve virtual alias or direct provider_id / model identifier."""
    m = model_name.strip()
    if m.startswith("provider:"):
        pid = m.split(":", 1)[1].strip()
        return await provider_registry.get_provider(pid), None

    configs = await provider_registry.list_configs(enabled_only=True)
    for cfg in configs:
        if cfg.kind not in ("lm_studio", "gemini", "openai_compat"):
            continue
        if cfg.id == m or (cfg.model and cfg.model == m):
            return await provider_registry.get_provider(cfg.id), cfg.model
    return None, m


@router.get("/models", dependencies=[Depends(require_auth("llm", protected_in_split=True))])
async def list_openai_models() -> dict[str, Any]:
    now = int(time.time())
    data: list[dict[str, Any]] = [
        {"id": vid, "object": "model", "created": now, "owned_by": "lingua-hub"}
        for vid in _VIRTUAL_MODELS
    ]
    seen: set[str] = set(_VIRTUAL_MODELS)
    for cfg in await provider_registry.list_configs(enabled_only=True):
        if cfg.kind not in ("lm_studio", "gemini", "openai_compat"):
            continue
        for mid in (cfg.model, cfg.id):
            if mid and mid not in seen:
                seen.add(mid)
                data.append({"id": mid, "object": "model", "created": now, "owned_by": cfg.kind})
    return {"object": "list", "data": data}


@router.post("/chat/completions", dependencies=[Depends(require_auth("llm", protected_in_split=True))])
async def openai_chat_completions(body: OpenAiChatRequest):
    msgs = [
        LlmMessage(
            role="system" if m.role == "developer" else m.role,
            content=_flatten_content(m.content),
        )
        for m in body.messages
    ]
    llm_req = LlmRequest(
        messages=msgs,
        temperature=body.temperature,
        max_tokens=body.max_tokens,
        priority=VramPriority.P1,
    )

    m_req = body.model.strip()
    try:
        if m_req in ("lingua/auto", "lingua/deep", "lingua/fast", "lingua/local", "lingua/cloud"):
            if m_req == "lingua/local":
                lm = await provider_registry.find_by_kind("lm_studio", enabled_only=True)
                if not lm:
                    raise ProviderUnavailableError("lm_studio", "No enabled LM Studio provider")
                resp = await lm.complete(llm_req)
            elif m_req == "lingua/cloud":
                resp = await chain_router.complete_chain("book_pass1", llm_req, required_capability="chat")
            elif m_req == "lingua/deep":
                resp = await chain_router.complete_chain("word_deep_analyze", llm_req, required_capability="chat")
            else:
                resp = await chain_router.complete_chain("snippet", llm_req, required_capability="chat")
        else:
            prov, resolved_model = await _resolve_target_provider(m_req)
            if prov:
                llm_req.model = resolved_model or prov.cfg.model
                resp = await prov.complete(llm_req)
            else:
                # Fallback to snippet chain passing requested model name
                llm_req.model = m_req
                resp = await chain_router.complete_chain("snippet", llm_req, required_capability="chat")
    except ProviderUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ProviderCallError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    comp_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())
    model_used = resp.model or body.model

    if body.stream:
        async def _sse_stream():
            chunk1 = {
                "id": comp_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_used,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": resp.content}, "finish_reason": None}],
            }
            chunk2 = {
                "id": comp_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_used,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(chunk1, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps(chunk2, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            _sse_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return {
        "id": comp_id,
        "object": "chat.completion",
        "created": created,
        "model": model_used,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": resp.content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": resp.tokens_in,
            "completion_tokens": resp.tokens_out,
            "total_tokens": resp.tokens_in + resp.tokens_out,
        },
        "provider": resp.provider_id,
    }
