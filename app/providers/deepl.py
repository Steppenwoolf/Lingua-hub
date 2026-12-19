from __future__ import annotations

import time
from typing import Any

import httpx

from app import config
from app.core.vram import VramPriority
from app.providers.base import (
    BaseProvider,
    ProviderConfig,
    ProviderUnavailableError,
    TranslateRequest,
    TranslateResponse,
    get_http_client,
)


class DeepLProvider(BaseProvider):
    """DeepL REST translator with 5-minute cooldown on quota/auth limits."""

    def __init__(self, cfg: ProviderConfig) -> None:
        super().__init__(cfg)
        self._cooldown_until = 0.0

    def is_available(self, priority: VramPriority = VramPriority.P0) -> bool:
        return self.cfg.enabled and bool(self.cfg.resolve_api_key()) and time.monotonic() >= self._cooldown_until

    async def translate(
        self,
        req: TranslateRequest,
        *,
        model_override: str | None = None,
        step_params: dict[str, Any] | None = None,
    ) -> TranslateResponse:
        api_key = self.cfg.resolve_api_key()
        if not api_key:
            raise ProviderUnavailableError(self.id, f"Env var '{self.cfg.api_key_env}' is not configured", is_quota_or_auth=True)
        if time.monotonic() < self._cooldown_until:
            raise ProviderUnavailableError(self.id, "DeepL temporary cooldown active", is_quota_or_auth=True)

        url = (self.cfg.base_url or config.DEEPL_API_URL).strip()
        target = req.target_lang.strip().upper()
        if target == "EN":
            target = "EN-US"
        elif target == "PT":
            target = "PT-PT"
        form: dict[str, str] = {"text": req.text, "target_lang": target}
        if req.source_lang and req.source_lang.strip().lower() != "auto":
            form["source_lang"] = req.source_lang.strip().upper()

        client = get_http_client()
        t0 = time.perf_counter()
        try:
            resp = await client.post(
                url,
                headers={"Authorization": f"DeepL-Auth-Key {api_key}"},
                data=form,
                timeout=float(self.cfg.limits.get("timeout_sec", 8.0)),
            )
        except httpx.RequestError as exc:
            raise ProviderUnavailableError(self.id, f"DeepL network error: {type(exc).__name__}: {exc}") from exc

        if resp.status_code in (456, 403, 429):
            self._cooldown_until = time.monotonic() + 300.0
            raise ProviderUnavailableError(self.id, f"DeepL quota/auth error HTTP {resp.status_code}", is_quota_or_auth=True)
        if resp.status_code >= 400:
            raise ProviderUnavailableError(self.id, f"DeepL HTTP {resp.status_code}")

        data = resp.json()
        translated = str(((data.get("translations") or [{}])[0]).get("text") or "").strip()
        if not translated:
            raise ProviderUnavailableError(self.id, "DeepL returned empty translation")

        return TranslateResponse(
            translation=translated,
            provider="deepl",
            latency_ms=int((time.perf_counter() - t0) * 1000),
        )
