from __future__ import annotations

import time
from typing import Any

import httpx

from app.providers.base import (
    BaseProvider,
    ProviderConfig,
    ProviderUnavailableError,
    TranslateRequest,
    TranslateResponse,
    get_http_client,
)

_GTX_URL = "https://translate.googleapis.com/translate_a/single"
_CLIENTS5_URL = "https://clients5.google.com/translate_a/t"
_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"


def _parse_gtx(data: Any) -> str:
    if not isinstance(data, list) or not data or not isinstance(data[0], list):
        raise ValueError("Unexpected Google GTX response shape")
    return "".join(str(seg[0]) for seg in data[0] if isinstance(seg, list) and seg and isinstance(seg[0], str)).strip()


def _parse_clients5(data: Any) -> str:
    if not isinstance(data, list) or not data:
        raise ValueError("Unexpected Google clients5 response shape")
    parts: list[str] = []
    for item in data:
        if isinstance(item, str):
            parts.append(item)
        elif isinstance(item, list) and item and isinstance(item[0], str):
            parts.append(item[0])
    return " ".join(p for p in parts if p).strip()


class GoogleTranslateProvider(BaseProvider):
    """24/7 keyless web MT fallback (GTX -> clients5)."""

    async def _fetch_gtx(self, text: str, src: str, tgt: str, timeout: float) -> str:
        client = get_http_client()
        resp = await client.get(
            _GTX_URL,
            params={"client": "gtx", "sl": src or "auto", "tl": tgt, "dt": "t", "q": text},
            headers={"Accept": "application/json", "User-Agent": _UA},
            timeout=timeout,
        )
        resp.raise_for_status()
        return _parse_gtx(resp.json())

    async def _fetch_clients5(self, text: str, src: str, tgt: str, timeout: float) -> str:
        client = get_http_client()
        resp = await client.get(
            _CLIENTS5_URL,
            params={"client": "dict-chrome-ex", "sl": src or "auto", "tl": tgt, "q": text},
            headers={"Accept": "application/json", "User-Agent": _UA},
            timeout=timeout,
        )
        resp.raise_for_status()
        return _parse_clients5(resp.json())

    async def translate(
        self,
        req: TranslateRequest,
        *,
        model_override: str | None = None,
        step_params: dict[str, Any] | None = None,
    ) -> TranslateResponse:
        timeout = float(self.cfg.limits.get("timeout_sec", 6.0))
        t0 = time.perf_counter()
        translated = ""
        try:
            translated = await self._fetch_gtx(req.text, req.source_lang, req.target_lang, timeout)
        except Exception:
            try:
                translated = await self._fetch_clients5(req.text, req.source_lang, req.target_lang, timeout)
            except Exception as exc:
                raise ProviderUnavailableError(self.id, f"Google Translate failed: {exc}") from exc

        if not translated:
            raise ProviderUnavailableError(self.id, "Google Translate returned empty text")

        return TranslateResponse(
            translation=translated,
            provider="google",
            latency_ms=int((time.perf_counter() - t0) * 1000),
        )
