from __future__ import annotations

import time
from typing import Any

import httpx

from app.core.vram import VramPriority
from app.db import record_daily_usage
from app.providers.base import (
    BaseProvider,
    LlmRequest,
    LlmResponse,
    ProviderCallError,
    ProviderConfig,
    ProviderUnavailableError,
    get_http_client,
    strip_thought_blocks,
)


class OpenAiCompatProvider(BaseProvider):
    """Universal adapter for OpenAI-compatible endpoints (Mistral, DeepSeek, OpenRouter, Ollama, vLLM)."""

    def __init__(self, cfg: ProviderConfig) -> None:
        super().__init__(cfg)
        self._model_cooldown_until: dict[str, float] = {}

    def _is_model_cooled(self, model: str) -> bool:
        return time.monotonic() < self._model_cooldown_until.get(model or "", 0.0)

    def is_available(self, priority: VramPriority = VramPriority.P0) -> bool:
        if not self.cfg.enabled or not (self.cfg.base_url or "").strip():
            return False
        if self.cfg.api_key_env and not self.cfg.resolve_api_key():
            return False
        return not self._is_model_cooled((self.cfg.model or "").strip())

    async def complete(self, req: LlmRequest) -> LlmResponse:
        base_url = (self.cfg.base_url or "").strip().rstrip("/").removesuffix("/chat/completions")
        if not base_url:
            raise ProviderUnavailableError(self.id, "base_url is not configured")
        api_key = self.cfg.resolve_api_key()
        if self.cfg.api_key_env and not api_key:
            raise ProviderUnavailableError(self.id, f"Env var '{self.cfg.api_key_env}' is not configured", is_quota_or_auth=True)
        model = (req.model or self.cfg.model or "").strip()
        if not model:
            raise ProviderCallError(self.id, "Model is not configured")
        if self._is_model_cooled(model):
            raise ProviderUnavailableError(self.id, f"Provider cooldown active for model '{model}'", is_quota_or_auth=True)
        limits = self.cfg.effective_limits(model)

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        messages = [{"role": m.role, "content": m.content} for m in req.messages]
        merge_sys = req.merge_system_to_user if req.merge_system_to_user is not None else bool(limits.get("merge_system_to_user", False))
        if merge_sys and len(messages) >= 2 and messages[0]["role"] == "system":
            sys_txt = str(messages[0]["content"] or "").strip()
            rest = messages[1:]
            if rest and rest[0]["role"] == "user":
                rest[0] = {"role": "user", "content": f"{sys_txt}\n\n{rest[0]['content']}"}
                messages = rest

        payload: dict[str, Any] = {
            "model": model,
            "temperature": req.temperature if req.temperature is not None else float(limits.get("temperature", 0.2)),
            "messages": messages,
        }
        max_toks = req.max_tokens if req.max_tokens is not None else limits.get("max_tokens")
        if max_toks:
            payload["max_tokens"] = int(max_toks)
        top_p = req.top_p if req.top_p is not None else limits.get("top_p")
        if top_p is not None:
            payload["top_p"] = float(top_p)
        top_k = req.top_k if req.top_k is not None else limits.get("top_k")
        if top_k is not None:
            payload["top_k"] = int(top_k)
        rep_pen = req.repetition_penalty if req.repetition_penalty is not None else limits.get("repetition_penalty")
        if rep_pen is not None:
            payload["repetition_penalty"] = float(rep_pen)
        effort = req.reasoning_effort or limits.get("reasoning_effort")
        if effort:
            payload["reasoning_effort"] = effort
        if req.json_mode and limits.get("supports_response_format", True):
            payload["response_format"] = {"type": "json_object"}

        read_timeout = float(limits.get("timeout_sec", 90.0))
        client = get_http_client()
        t0 = time.perf_counter()
        try:
            resp = await client.post(
                f"{base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=httpx.Timeout(connect=10.0, read=read_timeout, write=30.0, pool=10.0),
            )
        except httpx.RequestError as exc:
            raise ProviderUnavailableError(self.id, f"OpenAI-compat network error ({type(exc).__name__}): {exc}") from exc

        if resp.status_code in (401, 403, 429):
            self._model_cooldown_until[model] = time.monotonic() + (60.0 if resp.status_code == 429 else 300.0)
            raise ProviderUnavailableError(self.id, f"OpenAI-compat HTTP {resp.status_code}: {resp.text[:240]}", is_quota_or_auth=True)
        if resp.status_code >= 500:
            raise ProviderUnavailableError(self.id, f"OpenAI-compat HTTP {resp.status_code}: {resp.text[:240]}")
        if resp.status_code >= 400:
            raise ProviderCallError(self.id, f"OpenAI-compat HTTP {resp.status_code}: {resp.text[:300]}")

        data = resp.json()
        raw = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        if isinstance(raw, list):
            parts: list[str] = []
            for item in raw:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text") or ""))
                elif isinstance(item, str):
                    parts.append(item)
            raw_text = "".join(parts)
        else:
            raw_text = str(raw)
        content = strip_thought_blocks(raw_text)
        if not content:
            raise ProviderCallError(self.id, "OpenAI-compat returned empty content")

        usage = data.get("usage") or {}
        tokens_in = int(usage.get("prompt_tokens", 0))
        tokens_out = int(usage.get("completion_tokens", 0))
        await record_daily_usage(model, tokens_in, tokens_out)
        return LlmResponse(
            content=content,
            provider_id=self.id,
            model=model,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            duration_ms=int((time.perf_counter() - t0) * 1000),
        )

    async def list_models(self) -> list[dict[str, Any]]:
        base_url = (self.cfg.base_url or "").strip().rstrip("/").removesuffix("/chat/completions")
        if not base_url:
            return []
        headers: dict[str, str] = {}
        api_key = self.cfg.resolve_api_key()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        client = get_http_client()
        try:
            resp = await client.get(
                f"{base_url}/models",
                headers=headers,
                timeout=httpx.Timeout(connect=5.0, read=8.0, write=5.0, pool=5.0),
            )
            resp.raise_for_status()
            rows = (resp.json() or {}).get("data") or []
            out = [
                {"id": str(r["id"]), "label": str(r["id"]), "loaded": False}
                for r in rows
                if isinstance(r, dict) and r.get("id")
            ]
            return sorted(out, key=lambda item: item["id"].lower())
        except Exception as exc:
            raise ProviderUnavailableError(self.id, f"OpenAI-compat models discovery failed: {exc}") from exc
