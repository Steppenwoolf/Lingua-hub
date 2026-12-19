from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request

from app import config
from app.core.auth import require_auth
from app.core.router import chain_router
from app.providers.base import ProviderCallError, ProviderUnavailableError, SUPPORTED_LANGUAGES, TranslateRequest

router = APIRouter(tags=["Compatibility Adapters"])


def _detect_lang_heuristic(text: str) -> str:
    s = text.strip()
    if any(ch in s for ch in ("і", "ї", "є", "ґ", "І", "Ї", "Є", "Ґ")):
        return "uk"
    if any(ch in s for ch in ("ä", "ö", "ü", "ß", "Ä", "Ö", "Ü")):
        return "de"
    if any(ch in s for ch in ("ą", "ć", "ę", "ł", "ń", "ó", "ś", "ź", "ż")):
        return "pl"
    if any("\u0400" <= ch <= "\u04ff" for ch in s):
        return "uk"
    return "en"


async def _parse_request_payload(request: Request) -> dict[str, Any]:
    ctype = request.headers.get("content-type", "").lower()
    if "application/json" in ctype:
        data = await request.json()
        return dict(data) if isinstance(data, dict) else {}
    form = await request.form()
    out: dict[str, Any] = {}
    for k in form.keys():
        vals = form.getlist(k)
        out[k] = vals if len(vals) > 1 else vals[0]
    return out


# ---- LibreTranslate-compatible endpoints ----

@router.get("/languages")
async def libre_languages() -> list[dict[str, Any]]:
    if not config.ENABLE_LIBRETRANSLATE_COMPAT:
        raise HTTPException(status_code=404, detail="LibreTranslate compat disabled")
    targets = [lang["code"] for lang in SUPPORTED_LANGUAGES]
    return [{**lang, "targets": targets} for lang in SUPPORTED_LANGUAGES]


@router.post("/detect", dependencies=[Depends(require_auth("translate"))])
async def libre_detect(request: Request) -> list[dict[str, Any]]:
    if not config.ENABLE_LIBRETRANSLATE_COMPAT:
        raise HTTPException(status_code=404, detail="LibreTranslate compat disabled")
    payload = await _parse_request_payload(request)
    q = str(payload.get("q") or "").strip()
    if not q:
        raise HTTPException(status_code=400, detail="q is required")
    return [{"confidence": 0.9, "language": _detect_lang_heuristic(q)}]


@router.post("/translate", dependencies=[Depends(require_auth("translate"))])
async def libre_translate(request: Request) -> dict[str, Any]:
    if not config.ENABLE_LIBRETRANSLATE_COMPAT:
        raise HTTPException(status_code=404, detail="LibreTranslate compat disabled")
    payload = await _parse_request_payload(request)
    q = payload.get("q")
    source = str(payload.get("source") or "auto").strip()
    target = str(payload.get("target") or "uk").strip()
    if not q:
        raise HTTPException(status_code=400, detail="q is required")

    try:
        if isinstance(q, list):
            items = [str(item).strip() for item in q if str(item).strip()]
            if not items:
                raise HTTPException(status_code=400, detail="q list is empty")
            results = await asyncio.gather(
                *(
                    chain_router.translate(
                        TranslateRequest(text=txt, source_lang=source, target_lang=target, mode="auto")
                    )
                    for txt in items
                )
            )
            return {"translatedText": [r.translation for r in results]}

        text = str(q).strip()
        if not text:
            raise HTTPException(status_code=400, detail="q must not be empty")
        res = await chain_router.translate(
            TranslateRequest(text=text, source_lang=source, target_lang=target, mode="auto")
        )
        return {"translatedText": res.translation}
    except ProviderUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ProviderCallError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


# ---- DeepL-compatible endpoint ----

@router.post("/v2/translate", dependencies=[Depends(require_auth("translate"))])
async def deepl_compat_translate(request: Request) -> dict[str, Any]:
    if not config.ENABLE_DEEPL_COMPAT:
        raise HTTPException(status_code=404, detail="DeepL compat disabled")
    payload = await _parse_request_payload(request)
    raw_text = payload.get("text")
    target_lang = str(payload.get("target_lang") or "UK").strip().lower()
    source_lang = str(payload.get("source_lang") or "auto").strip().lower()
    if not raw_text:
        raise HTTPException(status_code=400, detail="text is required")

    texts = [str(t) for t in raw_text] if isinstance(raw_text, list) else [str(raw_text)]
    texts = [t.strip() for t in texts if t.strip()]
    if not texts:
        raise HTTPException(status_code=400, detail="text must not be empty")

    try:
        results = await asyncio.gather(
            *(
                chain_router.translate(
                    TranslateRequest(text=t, source_lang=source_lang, target_lang=target_lang, mode="auto")
                )
                for t in texts
            )
        )
    except ProviderUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ProviderCallError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    detected = (_detect_lang_heuristic(texts[0]) if source_lang == "auto" else source_lang).upper()
    return {
        "translations": [
            {"detected_source_language": detected, "text": r.translation}
            for r in results
        ]
    }
