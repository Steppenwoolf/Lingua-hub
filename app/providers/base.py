from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

import httpx

from app.core.vram import VramPriority


class ProviderUnavailableError(RuntimeError):
    """Transient unavailability, offline GPU, cooldown, or quota exhaustion (triggers chain fallback)."""

    def __init__(
        self,
        provider_id: str,
        message: str,
        *,
        is_quota_or_auth: bool = False,
        is_local_offline: bool = False,
    ) -> None:
        super().__init__(message)
        self.provider_id = provider_id
        self.is_quota_or_auth = is_quota_or_auth
        self.is_local_offline = is_local_offline


class ProviderCallError(RuntimeError):
    """Non-recoverable or provider-specific call error."""

    def __init__(self, provider_id: str, message: str) -> None:
        super().__init__(message)
        self.provider_id = provider_id


_http_client: httpx.AsyncClient | None = None


async def init_http_client() -> None:
    global _http_client
    if _http_client is None:
        _http_client = httpx.AsyncClient(timeout=httpx.Timeout(connect=10.0, read=180.0, write=30.0, pool=10.0))


async def close_http_client() -> None:
    global _http_client
    if _http_client is not None:
        await _http_client.aclose()
        _http_client = None


def get_http_client() -> httpx.AsyncClient:
    global _http_client
    if _http_client is None:
        _http_client = httpx.AsyncClient(timeout=httpx.Timeout(connect=10.0, read=180.0, write=30.0, pool=10.0))
    return _http_client


@dataclass
class ProviderConfig:
    id: str
    name: str
    kind: str  # lm_studio | gemini | openai_compat | deepl | google
    base_url: str | None = None
    model: str | None = None
    api_key_env: str | None = None
    capabilities: list[str] = field(default_factory=list)
    limits: dict[str, Any] = field(default_factory=dict)
    enabled: bool = True
    is_local_gpu: bool = False

    def resolve_api_key(self) -> str:
        if not self.api_key_env:
            return ""
        return os.getenv(self.api_key_env, "").strip()

    def has_capability(self, cap: str) -> bool:
        return cap in self.capabilities

    @property
    def selected_models(self) -> list[str]:
        raw = self.limits.get("selected_models")
        if isinstance(raw, list):
            out: list[str] = []
            for item in raw:
                s = str(item).strip()
                if s and s not in out:
                    out.append(s)
            return out
        return [self.model] if self.model else []

    def effective_limits(self, model: str | None = None) -> dict[str, Any]:
        """Merge base endpoint limits with per-model overrides (`limits.model_overrides[model]`)."""
        base = {k: v for k, v in self.limits.items() if k not in ("model_overrides", "selected_models")}
        overrides_map = self.limits.get("model_overrides")
        target_model = (model or self.model or "").strip()
        if isinstance(overrides_map, dict) and target_model:
            specific = overrides_map.get(target_model)
            if isinstance(specific, dict):
                base.update(specific)
        return base


@dataclass
class LlmMessage:
    role: str  # system | user | assistant
    content: str


@dataclass
class LlmRequest:
    messages: list[LlmMessage]
    model: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    priority: VramPriority = VramPriority.P1
    reasoning_effort: str | None = None
    json_mode: bool = False
    response_schema: dict[str, Any] | None = None
    top_p: float | None = None
    top_k: int | None = None
    repetition_penalty: float | None = None
    merge_system_to_user: bool = False


@dataclass
class LlmResponse:
    content: str
    provider_id: str
    model: str
    tokens_in: int = 0
    tokens_out: int = 0
    duration_ms: int = 0


@dataclass
class TranslateRequest:
    text: str
    source_lang: str = "de"
    target_lang: str = "uk"
    context: str | None = None
    mode: str = "auto"  # auto | fast | deep
    include_morphology: bool = False
    task_tier: str | None = None
    priority: VramPriority = VramPriority.P0


@dataclass
class TranslateResponse:
    translation: str
    provider: str
    model: str | None = None
    lemma: str | None = None
    article: str | None = None
    plural: str | None = None
    grammar_note: str | None = None
    explanation: str | None = None
    cached: bool = False
    fallback: bool = False
    latency_ms: int = 0
    tokens_in: int = 0
    tokens_out: int = 0

    def to_api_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "translation": self.translation,
            "provider": self.provider,
            "cached": self.cached,
            "fallback": self.fallback,
            "latency_ms": self.latency_ms,
        }
        if self.model:
            out["model"] = self.model
        if self.lemma:
            out["lemma"] = self.lemma
        if self.article:
            out["article"] = self.article
        if self.plural:
            out["plural"] = self.plural
        if self.grammar_note:
            out["grammar_note"] = self.grammar_note
        if self.explanation:
            out["explanation"] = self.explanation
        return out


@dataclass
class AnalyzeRequest:
    text: str
    source_lang: str = "de"
    target_lang: str = "uk"
    context: str | None = None
    task_tier: str | None = None


_THOUGHT_RE = re.compile(r"<(?:thought|think)>.*?</(?:thought|think)>\s*", re.DOTALL | re.IGNORECASE)
SUPPORTED_LANGUAGES: list[dict[str, str]] = [
    {"code": "de", "name": "German"},
    {"code": "en", "name": "English"},
    {"code": "uk", "name": "Ukrainian"},
    {"code": "pl", "name": "Polish"},
    {"code": "fr", "name": "French"},
    {"code": "es", "name": "Spanish"},
    {"code": "it", "name": "Italian"},
    {"code": "cs", "name": "Czech"},
    {"code": "nl", "name": "Dutch"},
    {"code": "pt", "name": "Portuguese"},
    {"code": "tr", "name": "Turkish"},
    {"code": "ja", "name": "Japanese"},
    {"code": "zh", "name": "Chinese"},
]
_LANGUAGE_NAMES: dict[str, str] = {
    **{item["code"]: item["name"] for item in SUPPORTED_LANGUAGES},
    "ua": "Ukrainian",
    "ru": "Russian",
}


def resolve_language_name(code: str) -> str:
    norm = (code or "").strip().lower()
    return _LANGUAGE_NAMES.get(norm, code or "German")


def strip_thought_blocks(text: str) -> str:
    cleaned = _THOUGHT_RE.sub("", text or "")
    for tag in ("thought", "think"):
        if f"</{tag}>" in cleaned.lower():
            cleaned = re.split(rf"</{tag}>\s*", cleaned, maxsplit=1, flags=re.IGNORECASE)[-1]
        if f"<{tag}>" in cleaned.lower():
            cleaned = re.split(rf"<{tag}>", cleaned, maxsplit=1, flags=re.IGNORECASE)[0]
    return cleaned.strip()


def clean_field(val: Any) -> str | None:
    if not isinstance(val, str):
        return None
    trimmed = val.strip()
    if not trimmed or re.fullmatch(r"(null|none|n/a|-)", trimmed, re.IGNORECASE):
        return None
    return trimmed


def clean_article(val: Any) -> str | None:
    cleaned = clean_field(val)
    if not cleaned:
        return None
    return cleaned.lower() if re.fullmatch(r"der|die|das", cleaned, re.IGNORECASE) else None


def clean_plural(val: Any, is_german_source: bool) -> str | None:
    cleaned = clean_field(val)
    if not cleaned:
        return None
    if is_german_source and re.search(r"[\u0400-\u04FF]", cleaned):
        return None
    return cleaned


def infer_german_article_from_note(note: str | None) -> str | None:
    if not note:
        return None
    if re.search(r"чоловіч(ого|ий)\s+род", note, re.IGNORECASE):
        return "der"
    if re.search(r"жіноч(ого|ий)\s+род", note, re.IGNORECASE):
        return "die"
    if re.search(r"середнь(ого|ій)\s+род", note, re.IGNORECASE):
        return "das"
    return None


def extract_json_object(raw: str) -> dict[str, Any] | None:
    trimmed = strip_thought_blocks(raw)
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", trimmed, re.IGNORECASE)
    candidate = m.group(1).strip() if m else trimmed
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start == -1 or end <= start:
        return None
    snippet = candidate[start : end + 1]
    try:
        obj = json.loads(snippet)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # Safe syntax repair for common small-LLM punctuation slips (e.g. `". "key":` instead of `", "key":`)
    repaired = re.sub(r'"\s*\.\s*(?="[a-zA-Z_][a-zA-Z0-9_]*"\s*:)', '", ', snippet)
    repaired = re.sub(r'"\s+(?="[a-zA-Z_][a-zA-Z0-9_]*"\s*:)', '", ', repaired)
    repaired = re.sub(r'"\s*\.\s*}', '"}', repaired)
    repaired = re.sub(r",\s*}", "}", repaired)
    try:
        obj = json.loads(repaired)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        return None
    return None


def build_translate_messages(req: TranslateRequest) -> list[LlmMessage]:
    src_code = (req.source_lang or "auto").strip().lower()
    source_name = "the source language" if src_code == "auto" else resolve_language_name(src_code)
    target_name = resolve_language_name(req.target_lang)
    is_german = src_code.startswith("de")
    word_count = len([w for w in req.text.strip().split() if w])
    is_short = word_count <= 3 or req.include_morphology

    if is_german and is_short:
        sys_prompt = "\n".join(
            [
                f"You are a precise {source_name}-to-{target_name} translator and grammar analyst.",
                f'CRITICAL: "translation", "grammar_note", and "explanation" MUST be written in {target_name} ONLY.',
                "Return ONLY a valid JSON object with these exact keys:",
                '{ "translation": string, "lemma": string | null, "article": string | null, "plural": string | null, "grammar_note": string | null, "explanation": string | null }',
                "Rules:",
                f'- "translation": accurate contextual translation in {target_name}.',
                '- "lemma": base German dictionary form (infinitive for verbs, nominative singular for nouns), else null.',
                '- "article": "der" | "die" | "das" REQUIRED for every German noun (never for verbs/adjectives), else null.',
                '- "plural": German plural form ONLY in German (never translate plural into target language), else null.',
                f'- "grammar_note": concise grammar note in {target_name} if helpful, else null.',
                f'- "explanation": concise word breakdown in {target_name} (for compound words: components + literal meaning in {target_name}; for simple words: root/prefix/origin if helpful), else null.',
            ]
        )
    elif is_german:
        sys_prompt = "\n".join(
            [
                f"You are a precise {source_name}-to-{target_name} translator for articles and longer passages.",
                f'CRITICAL: "translation" and "grammar_note" MUST be written in {target_name} ONLY.',
                'Return ONLY a valid JSON object: { "translation": string, "grammar_note": string | null }.',
            ]
        )
    elif is_short:
        sys_prompt = "\n".join(
            [
                f"You are a precise {source_name}-to-{target_name} translator and linguistic analyst.",
                f'CRITICAL: "translation", "grammar_note", and "explanation" MUST be written in {target_name} ONLY.',
                'Return ONLY a valid JSON object: { "translation": string, "lemma": string | null, "article": null, "plural": string | null, "grammar_note": string | null, "explanation": string | null }.',
            ]
        )
    else:
        sys_prompt = "\n".join(
            [
                f"You are a precise {source_name}-to-{target_name} translator.",
                f'CRITICAL: "translation" MUST be written in {target_name} ONLY.',
                'Return ONLY a valid JSON object: { "translation": string, "grammar_note": string | null }.',
            ]
        )

    user_msg = (
        f"Context:\n{req.context.strip()}\n\nText to translate:\n{req.text.strip()}"
        if req.context and req.context.strip()
        else req.text.strip()
    )
    return [LlmMessage(role="system", content=sys_prompt), LlmMessage(role="user", content=user_msg)]


def parse_structured_translation(
    raw_content: str,
    req: TranslateRequest,
    *,
    provider_name: str,
    model: str | None,
    duration_ms: int,
    tokens_in: int = 0,
    tokens_out: int = 0,
) -> TranslateResponse:
    src_code = (req.source_lang or "auto").strip().lower()
    is_german = src_code.startswith("de")
    word_count = len([w for w in req.text.strip().split() if w])
    is_short = word_count <= 3 or req.include_morphology

    obj = extract_json_object(raw_content)
    if obj:
        translation = clean_field(obj.get("translation"))
        if translation:
            grammar_note = clean_field(obj.get("grammar_note"))
            article = clean_article(obj.get("article")) or (infer_german_article_from_note(grammar_note) if is_german else None)
            return TranslateResponse(
                translation=translation,
                provider=provider_name,
                model=model,
                lemma=clean_field(obj.get("lemma")) if is_short else None,
                article=article if is_short else None,
                plural=clean_plural(obj.get("plural"), is_german) if is_short else None,
                grammar_note=grammar_note,
                explanation=clean_field(obj.get("explanation")) if is_short else None,
                latency_ms=duration_ms,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
            )
    cleaned = strip_thought_blocks(raw_content)
    if not cleaned:
        raise ProviderCallError(provider_name, "Provider returned empty translation")
    return TranslateResponse(
        translation=cleaned,
        provider=provider_name,
        model=model,
        latency_ms=duration_ms,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
    )


class BaseProvider:
    def __init__(self, cfg: ProviderConfig) -> None:
        self.cfg = cfg

    @property
    def id(self) -> str:
        return self.cfg.id

    @property
    def kind(self) -> str:
        return self.cfg.kind

    def is_available(self, priority: VramPriority = VramPriority.P0) -> bool:
        return self.cfg.enabled

    async def complete(self, req: LlmRequest) -> LlmResponse:
        raise ProviderUnavailableError(self.id, f"Provider '{self.id}' does not support chat completions")

    async def translate(
        self,
        req: TranslateRequest,
        *,
        model_override: str | None = None,
        step_params: dict[str, Any] | None = None,
    ) -> TranslateResponse:
        params = step_params or {}
        target_model = model_override or self.cfg.model
        eff = self.cfg.effective_limits(target_model)
        msgs = build_translate_messages(req)
        llm_resp = await self.complete(
            LlmRequest(
                messages=msgs,
                model=target_model,
                temperature=params.get("temperature", eff.get("temperature", 0.2)),
                max_tokens=params.get("max_tokens", eff.get("max_tokens", 1024)),
                priority=req.priority,
                reasoning_effort=params.get("reasoning_effort", eff.get("reasoning_effort")),
                json_mode=self.cfg.has_capability("json"),
                top_p=params.get("top_p", eff.get("top_p")),
                top_k=params.get("top_k", eff.get("top_k")),
                repetition_penalty=params.get("repetition_penalty", eff.get("repetition_penalty")),
                merge_system_to_user=bool(params.get("merge_system_to_user", eff.get("merge_system_to_user", False))),
            )
        )
        return parse_structured_translation(
            llm_resp.content,
            req,
            provider_name=self.kind if self.kind in ("lm_studio", "deepl", "google") else self.id,
            model=llm_resp.model,
            duration_ms=llm_resp.duration_ms,
            tokens_in=llm_resp.tokens_in,
            tokens_out=llm_resp.tokens_out,
        )

    async def list_models(self) -> list[dict[str, Any]]:
        if self.cfg.model:
            return [{"id": self.cfg.model, "label": self.cfg.model, "loaded": False}]
        return [{"id": "", "label": "Default Engine", "loaded": False}]

    async def health_check(self) -> dict[str, Any]:
        return {"ok": self.is_available(), "provider_id": self.id, "kind": self.kind}
