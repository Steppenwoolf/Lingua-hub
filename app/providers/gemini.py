from __future__ import annotations

import asyncio
import re
import time
from collections import deque
from typing import Any

import httpx

from app.core.vram import VramPriority
from app.db import get_model_requests_today, record_daily_usage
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

_rate_locks: dict[str, asyncio.Lock] = {}
_rate_windows: dict[str, deque[tuple[float, int]]] = {}
_no_thinking_models: set[str] = set()
_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


def _resolve_thinking_config(model: str, limits: dict[str, Any]) -> dict[str, Any] | None:
    if "thinking_level" in limits and limits["thinking_level"]:
        return {"thinkingLevel": str(limits["thinking_level"])}
    if "thinking_budget" in limits and limits["thinking_budget"] is not None:
        return {"thinkingBudget": int(limits["thinking_budget"])}
    if model.startswith("gemma-4"):
        return {"thinkingLevel": "minimal"}
    if model.startswith(("gemini-3.8", "gemini-3.7", "gemini-3-pro", "gemini-3.1-pro", "gemini-4")):
        return {"thinkingLevel": "low"}
    if model.startswith("gemini-3"):
        return {"thinkingLevel": "minimal"}
    if model.startswith("gemini-2.5"):
        return {"thinkingBudget": 0}
    return None


async def _wait_for_rate_limit(model: str, rpm: int, tpm: int, est_tokens: int) -> None:
    lock = _rate_locks.setdefault(model, asyncio.Lock())
    window = _rate_windows.setdefault(model, deque())
    while True:
        async with lock:
            now = time.monotonic()
            while window and now - window[0][0] >= 60.0:
                window.popleft()
            used_tokens = sum(tok for _, tok in window)
            if len(window) < rpm and (not window or used_tokens + est_tokens <= tpm):
                window.append((now, est_tokens))
                return
            wait_sec = max(0.5, 60.0 - (now - window[0][0]) + 0.25)
        await asyncio.sleep(wait_sec)


class GeminiProvider(BaseProvider):
    """Native Google Gemini / Gemma generateContent provider with RPM/TPM pacing & RPD tracking."""

    def __init__(self, cfg: ProviderConfig) -> None:
        super().__init__(cfg)
        self._auth_cooldown_until = 0.0
        self._model_cooldown_until: dict[str, float] = {}

    def _is_model_cooled(self, model: str) -> bool:
        now = time.monotonic()
        return now < self._auth_cooldown_until or now < self._model_cooldown_until.get(model or "", 0.0)

    def is_available(self, priority: VramPriority = VramPriority.P0) -> bool:
        if not self.cfg.enabled or not bool(self.cfg.resolve_api_key()):
            return False
        if time.monotonic() < self._auth_cooldown_until:
            return False
        candidates = self.cfg.selected_models or ([self.cfg.model] if self.cfg.model else [])
        if not candidates:
            return True
        return any(not self._is_model_cooled(m) for m in candidates)

    async def complete(self, req: LlmRequest) -> LlmResponse:
        api_key = self.cfg.resolve_api_key()
        if not api_key:
            raise ProviderUnavailableError(self.id, f"Env var '{self.cfg.api_key_env}' is not configured", is_quota_or_auth=True)
        if time.monotonic() < self._auth_cooldown_until:
            raise ProviderUnavailableError(self.id, "Gemini provider auth cooldown active", is_quota_or_auth=True)

        model = (req.model or self.cfg.model or "").strip()
        if not model:
            raise ProviderCallError(self.id, "Gemini model is not configured")
        if not _MODEL_ID_RE.match(model):
            raise ProviderCallError(self.id, f"Invalid Gemini model identifier: '{model[:40]}'")
        if self._is_model_cooled(model):
            raise ProviderUnavailableError(self.id, f"Gemini cooldown active for model '{model}'", is_quota_or_auth=True)

        limits = self.cfg.effective_limits(model)
        rpm = max(1, int(limits.get("rpm", 15)))
        tpm = max(10_000, int(limits.get("tpm", 200_000)))
        rpd = int(limits.get("rpd", 1500))
        read_timeout = float(limits.get("timeout_sec", 240.0))

        if rpd > 0:
            used_today = await get_model_requests_today(model)
            if used_today >= rpd:
                raise ProviderUnavailableError(self.id, f"RPD quota exhausted for {model} ({used_today}/{rpd})", is_quota_or_auth=True)

        est_tokens_in = max(1, sum(len(m.content) for m in req.messages) // 3)
        await _wait_for_rate_limit(model, rpm, tpm, est_tokens_in)

        sys_parts = [m.content for m in req.messages if m.role == "system" and m.content]
        contents = [
            {"role": "model" if m.role == "assistant" else "user", "parts": [{"text": m.content}]}
            for m in req.messages
            if m.role != "system"
        ]

        def _build_body(use_thinking: bool) -> dict[str, Any]:
            gen_cfg: dict[str, Any] = {
                "temperature": req.temperature if req.temperature is not None else float(limits.get("temperature", 0.2)),
                "maxOutputTokens": req.max_tokens if req.max_tokens is not None else int(limits.get("max_tokens", 8192)),
            }
            if req.json_mode:
                gen_cfg["responseMimeType"] = "application/json"
            if req.response_schema:
                gen_cfg["responseSchema"] = req.response_schema
            if use_thinking:
                t_cfg = _resolve_thinking_config(model, limits)
                if t_cfg:
                    gen_cfg["thinkingConfig"] = t_cfg
            body: dict[str, Any] = {
                "contents": contents,
                "generationConfig": gen_cfg,
                "safetySettings": [
                    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
                    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
                    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
                    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
                ],
            }
            if sys_parts:
                body["systemInstruction"] = {"parts": [{"text": "\n\n".join(sys_parts)}]}
            return body

        base_url = (self.cfg.base_url or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
        url = f"{base_url}/models/{model}:generateContent"
        timeout = httpx.Timeout(connect=10.0, read=read_timeout, write=30.0, pool=10.0)
        client = get_http_client()
        t0 = time.perf_counter()
        use_thinking = model not in _no_thinking_models
        resp: httpx.Response | None = None

        for attempt in range(3):
            try:
                resp = await client.post(
                    url,
                    headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                    json=_build_body(use_thinking),
                    timeout=timeout,
                )
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                if attempt >= 2:
                    raise ProviderUnavailableError(self.id, f"Gemini connect error ({type(exc).__name__}): {exc or 'failed'}") from exc
                await asyncio.sleep(2.5 * (attempt + 1))
                continue
            except httpx.ReadTimeout as exc:
                await record_daily_usage(model, est_tokens_in, 0)
                raise ProviderUnavailableError(self.id, f"Gemini ReadTimeout after {read_timeout:.0f}s (RPD counted)") from exc
            except httpx.RequestError as exc:
                await record_daily_usage(model, est_tokens_in, 0)
                raise ProviderUnavailableError(self.id, f"Gemini network error ({type(exc).__name__}): {exc or 'failed'}") from exc

            if resp.status_code == 400 and use_thinking and "thinking" in resp.text.lower():
                _no_thinking_models.add(model)
                use_thinking = False
                if attempt < 2:
                    continue
                raise ProviderCallError(self.id, f"Gemini HTTP 400 (thinking rejected): {resp.text[:300]}")

            if resp.status_code in (429, 503):
                body_low = resp.text.lower()
                if resp.status_code == 429 and any(k in body_low for k in ("perday", "per_day", "rpd")):
                    self._model_cooldown_until[model] = time.monotonic() + 300.0
                    raise ProviderUnavailableError(self.id, f"Gemini RPD exhausted for {model}: {resp.text[:240]}", is_quota_or_auth=True)
                if attempt >= 2:
                    raise ProviderUnavailableError(self.id, f"Gemini HTTP {resp.status_code}: {resp.text[:240]}")
                ra = resp.headers.get("retry-after", "").strip()
                delay = min(60.0, max(1.0, float(ra))) if ra.isdigit() else float([3, 8][attempt] if resp.status_code == 503 else [8, 20][attempt])
                await asyncio.sleep(delay)
                continue

            if resp.status_code in (401, 403):
                self._auth_cooldown_until = time.monotonic() + 300.0
                raise ProviderUnavailableError(self.id, f"Gemini auth HTTP {resp.status_code}", is_quota_or_auth=True)
            if resp.status_code >= 400:
                raise ProviderCallError(self.id, f"Gemini HTTP {resp.status_code}: {resp.text[:300]}")
            break

        assert resp is not None
        data = resp.json()
        usage = data.get("usageMetadata") or {}
        tokens_in = int(usage.get("promptTokenCount", 0))
        tokens_out = int(usage.get("candidatesTokenCount", 0))
        parts = ((data.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
        raw = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict) and not p.get("thought") and p.get("text"))
        content = strip_thought_blocks(raw)
        if not content:
            raise ProviderCallError(self.id, "Gemini returned empty content")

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
        api_key = self.cfg.resolve_api_key()
        if not api_key:
            raise ProviderUnavailableError(self.id, f"Env var '{self.cfg.api_key_env}' is not configured", is_quota_or_auth=True)
        base_url = (self.cfg.base_url or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
        client = get_http_client()
        try:
            resp = await client.get(
                f"{base_url}/models",
                headers={"x-goog-api-key": api_key},
                params={"pageSize": 100},
                timeout=httpx.Timeout(connect=5.0, read=8.0, write=5.0, pool=5.0),
            )
            resp.raise_for_status()
            rows = (resp.json() or {}).get("models") or []
            out: list[dict[str, Any]] = []
            for r in rows:
                if not isinstance(r, dict):
                    continue
                methods = r.get("supportedGenerationMethods") or []
                if "generateContent" not in methods:
                    continue
                raw_name = str(r.get("name") or "").strip()
                mid = raw_name.removeprefix("models/")
                if not mid:
                    continue
                disp = str(r.get("displayName") or mid).strip()
                out.append(
                    {
                        "id": mid,
                        "label": f"{disp} ({mid})" if disp != mid else mid,
                        "loaded": False,
                        "context_length": int(r["inputTokenLimit"]) if isinstance(r.get("inputTokenLimit"), int) else None,
                    }
                )
            return out
        except Exception as exc:
            raise ProviderUnavailableError(self.id, f"Gemini models discovery failed: {exc}") from exc
