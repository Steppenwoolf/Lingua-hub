from __future__ import annotations

import time
from typing import Any

from app.core.vram import VramPriority
from app.dictionaries.compound import split_compound
from app.dictionaries.store import has_dictionary_sources_sync, lookup_word
from app.providers.base import (
    BaseProvider,
    ProviderConfig,
    ProviderUnavailableError,
    TranslateRequest,
    TranslateResponse,
)


class DictionaryMissError(ProviderUnavailableError):
    """Raised when an entry is absent from the offline dictionary so the router advances without error penalty."""


_SOURCES_CACHE: tuple[float, bool] | None = None
_SOURCES_TTL_SEC = 10.0


def invalidate_dictionary_sources_cache() -> None:
    global _SOURCES_CACHE
    _SOURCES_CACHE = None


class DictionaryProvider(BaseProvider):
    """Zero-latency offline SQLite dictionary lookup provider (Personal / StarDict / dict.cc / Kaikki)."""

    def __init__(self, cfg: ProviderConfig) -> None:
        super().__init__(cfg)

    def is_available(self, priority: VramPriority = VramPriority.P0) -> bool:
        global _SOURCES_CACHE
        if not self.cfg.enabled:
            return False
        now = time.monotonic()
        if _SOURCES_CACHE is not None and (now - _SOURCES_CACHE[0]) < _SOURCES_TTL_SEC:
            return _SOURCES_CACHE[1]
        avail = has_dictionary_sources_sync()
        _SOURCES_CACHE = (now, avail)
        return avail

    async def translate(
        self,
        req: TranslateRequest,
        *,
        model_override: str | None = None,
        step_params: dict[str, Any] | None = None,
    ) -> TranslateResponse:
        if req.source_lang.strip().lower() == "auto" or req.target_lang.strip().lower() == "auto":
            raise DictionaryMissError(self.id, "Auto language detection requires LLM/web translator")

        # Deep analysis with surrounding context sentence is better handled by an LLM
        if req.mode == "deep" and req.context and req.context.strip():
            raise DictionaryMissError(self.id, "Contextual deep analysis delegated to LLM")

        t0 = time.perf_counter()
        match = await lookup_word(req.text, req.source_lang, req.target_lang)
        if not match:
            raise DictionaryMissError(
                self.id,
                f"'{req.text[:30]}' not found in {req.source_lang}->{req.target_lang} offline dictionaries",
            )

        return TranslateResponse(
            translation=str(match["translation"]),
            provider=self.id,
            model=str(match.get("source_name") or "offline_dict"),
            lemma=match.get("lemma"),
            article=match.get("article"),
            plural=match.get("plural"),
            grammar_note=match.get("grammar_note"),
            explanation=match.get("explanation"),
            latency_ms=int((time.perf_counter() - t0) * 1000),
        )

    async def lookup_offline_fallback(self, req: TranslateRequest) -> TranslateResponse | None:
        """Last-resort compound breakdown when all online/LLM providers are unavailable."""
        if not self.cfg.enabled:
            return None
        t0 = time.perf_counter()
        comp = await split_compound(req.text, req.source_lang, req.target_lang)
        if not comp:
            return None
        return TranslateResponse(
            translation=str(comp["translation"]),
            provider=f"{self.id}_compound",
            model="compound_splitter",
            lemma=comp.get("lemma"),
            article=comp.get("article"),
            plural=comp.get("plural"),
            grammar_note=comp.get("grammar_note"),
            explanation=comp.get("explanation"),
            fallback=True,
            latency_ms=int((time.perf_counter() - t0) * 1000),
        )
