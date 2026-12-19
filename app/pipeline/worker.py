from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
import uuid
from typing import Any

from app import config
from app.core.router import chain_router
from app.core.vram import VramPriority, vram_arbitrator
from app.db import get_app_setting, get_chunk_cache, get_db, set_chunk_cache
from app.providers.base import (
    LlmMessage,
    LlmRequest,
    LlmResponse,
    ProviderCallError,
    ProviderUnavailableError,
    get_http_client,
)
from app.providers.registry import provider_registry


class LlmOfflineError(RuntimeError):
    """Raised when local GPU is offline/cooldown and project policy is wait_for_gpu."""


class LlmCallError(RuntimeError):
    """Raised when an LLM pipeline step fails."""


_VALID_GLOSSARY_CATS = {"person", "org", "place", "term"}
_LANG_NAMES = {
    "uk": "Ukrainian",
    "ua": "Ukrainian",
    "en": "English",
    "de": "German",
    "pl": "Polish",
    "fr": "French",
    "es": "Spanish",
    "it": "Italian",
}
_INLINE_TAG_STRIP_RE = re.compile(r"</?(?:em|strong|sup)>", re.IGNORECASE)

_ROLE_PROMPTS: dict[str, str] = {
    "h1_title": "This is a magazine headline: keep it punchy, concise, and idiomatic.",
    "kicker": "This is a magazine kicker label: keep it punchy, concise, and idiomatic.",
    "lead": "This is a magazine deck/subheadline: keep it engaging and natural.",
    "pullquote": "This is a highlighted magazine pull-quote: keep it expressive.",
    "sidebar_title": "This is a magazine callout sidebar title: keep it clear and structured.",
    "sidebar_body": "This is a magazine callout sidebar box: keep it clear and structured.",
    "diagram_legend": "This is an infographic title and short diagram labels separated by newlines: translate each label concisely and preserve exact line breaks.",
    "caption": "This is a photo caption: keep it concise and descriptive.",
}

# Backward-compatible profile aliases for legacy Studio / BookOrbit requests
_LEGACY_PROFILE_MAP: dict[str, dict[str, tuple[str, str | None]]] = {
    "local_hy_mt3": {
        "pass1": ("lm_local", config.LM_STUDIO_MODEL),
        "pass2": ("lm_local", config.LM_STUDIO_MODEL),
        "pass3": ("lm_local", config.LM_STUDIO_MODEL),
    },
    "local_hybrid": {
        "pass1": ("lm_local", config.LM_EDITOR_MODEL),
        "pass2": ("lm_local", config.LM_STUDIO_MODEL),
        "pass3": ("lm_local", config.LM_EDITOR_MODEL),
    },
    "cloud_gemma4_31b": {
        "pass1": ("gemini_cloud", "gemma-4-31b-it"),
        "pass2": ("gemini_cloud", "gemma-4-31b-it"),
        "pass3": ("gemini_cloud", "gemma-4-31b-it"),
    },
    "cloud_gemma4_26b": {
        "pass1": ("gemini_cloud", "gemma-4-26b-a4b-it"),
        "pass2": ("gemini_cloud", "gemma-4-26b-a4b-it"),
        "pass3": ("gemini_cloud", "gemma-4-26b-a4b-it"),
    },
    "cloud_gemini_3_8_flash": {
        "pass1": ("gemini_cloud", "gemini-3.8-flash"),
        "pass2": ("gemini_cloud", "gemini-3.8-flash"),
        "pass3": ("gemini_cloud", "gemini-3.8-flash"),
    },
    "cloud_hybrid_magazine": {
        "pass1": ("gemini_cloud", "gemini-3.8-flash"),
        "pass2": ("gemini_cloud", "gemma-4-31b-it"),
        "pass3": ("gemini_cloud", "gemma-4-31b-it"),
    },
}


def _lang_name(code: str) -> str:
    return _LANG_NAMES.get((code or "").strip().lower(), code)


async def _run_bounded_batch(item_ids: list[int], concurrency: int, worker_fn: Any) -> None:
    """Run up to `concurrency` coroutines; cancel and drain siblings immediately on exception (e.g. LlmOfflineError)."""
    sem = asyncio.Semaphore(max(1, concurrency))

    async def _wrapped(item_id: int) -> None:
        async with sem:
            await worker_fn(item_id)

    tasks = [asyncio.create_task(_wrapped(cid)) for cid in item_ids]
    try:
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
        first_exc: BaseException | None = None
        for t in done:
            if t.cancelled():
                first_exc = asyncio.CancelledError()
                break
            exc = t.exception()
            if exc is not None:
                first_exc = exc
                break
        if first_exc is not None:
            for pt in pending:
                pt.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            raise first_exc
    except asyncio.CancelledError:
        for t in tasks:
            if not t.done():
                t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


def _tail_sentences(text: str, count: int = 2) -> str:
    sents = re.split(r"(?<=[.!?…])\s+", (text or "").strip())
    return " ".join(sents[-count:]).strip() if sents else ""


def _extract_json_array(raw: str) -> list[dict[str, Any]]:
    trimmed = raw.strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", trimmed, re.IGNORECASE)
    candidate = m.group(1).strip() if m else trimmed
    start = candidate.find("[")
    end = candidate.rfind("]")
    if start != -1 and end > start:
        try:
            data = json.loads(candidate[start : end + 1])
            if isinstance(data, list):
                return [x for x in data if isinstance(x, dict)]
        except json.JSONDecodeError:
            pass
    return []


def _match_active_terms(source_text: str, all_terms: list[tuple[str, str]]) -> list[tuple[str, str]]:
    active: list[tuple[str, str]] = []
    for orig, trans in all_terms:
        if not orig:
            continue
        if re.search(rf"(?<!\w){re.escape(orig)}(?!\w)", source_text, re.IGNORECASE):
            active.append((orig, trans))
    return active


def compute_cache_key(
    source_text: str,
    glossary_pairs: list[tuple[str, str]],
    model_id: str,
    genre: str,
    source_lang: str = "de",
    target_lang: str = "uk",
    style_prompt: str = "",
) -> str:
    glossary_str = "|".join(f"{k}={v}" for k, v in sorted(glossary_pairs))
    raw = f"{source_lang}->{target_lang}::{model_id}::{genre}::{style_prompt}::{glossary_str}::{source_text}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def run_qa_checks(
    source_text: str,
    translated_text: str,
    active_terms: list[tuple[str, str]],
    target_lang: str = "",
) -> list[str]:
    flags: list[str] = []
    tgt_clean = _INLINE_TAG_STRIP_RE.sub("", (translated_text or "")).strip()
    if not tgt_clean:
        return ["empty_output"]

    src_clean = _INLINE_TAG_STRIP_RE.sub("", (source_text or "")).strip()
    if len(src_clean) >= 60:
        ratio = len(tgt_clean) / max(1, len(src_clean))
        if ratio < 0.35 or ratio > 2.6:
            flags.append("length_anomaly")

    lower_tgt = tgt_clean.lower()
    for _orig, trans in active_terms:
        t_low = trans.lower().strip()
        if not t_low:
            continue
        words = [w for w in re.split(r"[\s\-–—/(),.;:]+", t_low) if len(w) >= 4]
        if not words:
            if t_low not in lower_tgt:
                flags.append("missing_glossary_term")
                break
        else:
            missing_word = False
            for w in words:
                stem = w[: max(3, int(len(w) * 0.65))]
                if stem not in lower_tgt:
                    missing_word = True
                    break
            if missing_word:
                flags.append("missing_glossary_term")
                break

    if (target_lang or "").strip().lower() == "uk":
        letters = [c for c in tgt_clean if c.isalpha()]
        if len(letters) >= 20:
            cyr = sum(1 for c in letters if "\u0400" <= c <= "\u04ff")
            if cyr / len(letters) < 0.7:
                flags.append("wrong_script")

    if any(marker in tgt_clean for marker in ("Попередній контекст:", "Previous context:", "Глосарій (", "Glossary (")):
        flags.append("prompt_leak")

    return flags


def _has_inline_markup(text: str) -> bool:
    return bool(_INLINE_TAG_STRIP_RE.search(text or ""))


def _extract_font_role(structure_meta_json: str | None) -> str:
    if not structure_meta_json:
        return "body"
    try:
        return str((json.loads(structure_meta_json) or {}).get("font_role") or "body")
    except Exception:
        return "body"


async def resolve_step_descriptor(model_profile: str, pass_key: str) -> dict[str, Any]:
    """Inspect active target provider metadata for chunking / concurrency / VRAM swap decisions."""
    prof = (model_profile or "default").strip()
    if prof.startswith("provider:"):
        pid = prof.split(":", 1)[1].strip()
        prov = await provider_registry.get_provider(pid)
        if prov:
            return {"provider_id": prov.id, "kind": prov.kind, "model": prov.cfg.model or "", "is_local_gpu": prov.cfg.is_local_gpu}

    if prof in _LEGACY_PROFILE_MAP:
        pid, model_ov = _LEGACY_PROFILE_MAP[prof].get(pass_key, ("lm_local", None))
        prov = await provider_registry.get_provider(pid)
        if not prov:
            prov = await provider_registry.find_by_kind("lm_studio" if pid == "lm_local" else "gemini", enabled_only=True)
        if prov and prov.cfg.enabled:
            return {"provider_id": prov.id, "kind": prov.kind, "model": model_ov or prov.cfg.model or "", "is_local_gpu": prov.cfg.is_local_gpu}

    tier = f"book_{pass_key}"
    steps = await chain_router.get_chain(tier)
    for st in steps:
        prov = await provider_registry.get_provider(st.provider_id)
        if prov and prov.cfg.enabled:
            return {
                "provider_id": prov.id,
                "kind": prov.kind,
                "model": st.model_override or prov.cfg.model or "",
                "is_local_gpu": prov.cfg.is_local_gpu,
            }
    return {"provider_id": "unknown", "kind": "unknown", "model": "", "is_local_gpu": False}


async def run_profile_llm(
    model_profile: str,
    pass_key: str,
    messages: list[dict[str, str]],
    *,
    priority: VramPriority = VramPriority.P2,
    json_mode: bool = False,
    response_schema: dict[str, Any] | None = None,
) -> LlmResponse:
    """Execute an LLM step via in-process ProviderRegistry / ChainRouter respecting offline_policy."""
    prof = (model_profile or "default").strip()
    temp_map = {"pass1": 0.1, "pass2": 0.2, "pass3": 0.15}
    req = LlmRequest(
        messages=[LlmMessage(role=m["role"], content=m["content"]) for m in messages],
        temperature=temp_map.get(pass_key, 0.2),
        priority=priority,
        json_mode=json_mode,
        response_schema=response_schema,
    )

    # Explicit single provider override (`provider:<id>` or legacy named profile)
    explicit_pid: str | None = None
    explicit_model: str | None = None
    if prof.startswith("provider:"):
        explicit_pid = prof.split(":", 1)[1].strip()
    elif prof in _LEGACY_PROFILE_MAP:
        explicit_pid, explicit_model = _LEGACY_PROFILE_MAP[prof].get(pass_key, ("lm_local", None))

    if explicit_pid:
        prov = await provider_registry.get_provider(explicit_pid)
        if not prov and explicit_pid in ("lm_local", "gemini_cloud"):
            prov = await provider_registry.find_by_kind("lm_studio" if explicit_pid == "lm_local" else "gemini", enabled_only=True)
        if not prov or not prov.cfg.enabled:
            if prof.startswith("provider:"):
                raise LlmCallError(f"Configured provider '{explicit_pid}' is missing or disabled")
        else:
            if explicit_model:
                req.model = explicit_model
            try:
                return await prov.complete(req)
            except ProviderUnavailableError as exc:
                if prov.cfg.is_local_gpu or exc.is_local_offline:
                    raise LlmOfflineError(str(exc)) from exc
                raise LlmCallError(str(exc)) from exc
            except ProviderCallError as exc:
                raise LlmCallError(str(exc)) from exc

    tier = f"book_{pass_key}"
    policy = "fallback_chain" if prof == "fallback_cloud" else await get_app_setting(f"offline_policy.{tier}", "wait_for_gpu")

    if policy == "wait_for_gpu":
        steps = await chain_router.get_chain(tier)
        if not steps:
            raise LlmCallError(f"No enabled providers configured in chain '{tier}'")
        local_steps: list[tuple[Any, Any]] = []
        for st in steps:
            prov = await provider_registry.get_provider(st.provider_id)
            if prov and prov.cfg.enabled and prov.cfg.is_local_gpu:
                local_steps.append((st, prov))
        # Strict GPU lock on mixed chains: wait_for_gpu NEVER falls back to cloud steps
        first_prov = await provider_registry.get_provider(steps[0].provider_id)
        if first_prov and first_prov.cfg.is_local_gpu and local_steps:
            last_offline: Exception | None = None
            for st, prov in local_steps:
                try:
                    step_req = LlmRequest(
                        messages=req.messages,
                        model=st.model_override or prov.cfg.model,
                        temperature=st.params.get("temperature", req.temperature),
                        max_tokens=st.params.get("max_tokens", req.max_tokens),
                        top_p=st.params.get("top_p", req.top_p),
                        top_k=st.params.get("top_k", req.top_k),
                        repetition_penalty=st.params.get("repetition_penalty", req.repetition_penalty),
                        merge_system_to_user=st.params.get("merge_system_to_user", req.merge_system_to_user),
                        priority=req.priority,
                        reasoning_effort=st.params.get("reasoning_effort"),
                        json_mode=req.json_mode,
                        response_schema=req.response_schema,
                    )
                    return await prov.complete(step_req)
                except ProviderUnavailableError as exc:
                    last_offline = exc
                except ProviderCallError as exc:
                    raise LlmCallError(str(exc)) from exc
            if last_offline is not None:
                raise LlmOfflineError(str(last_offline)) from last_offline

    req_cap = "glossary" if pass_key == "pass1" else "chat"
    try:
        return await chain_router.complete_chain(tier, req, required_capability=req_cap)
    except ProviderUnavailableError as exc:
        if getattr(exc, "is_local_offline", False):
            raise LlmOfflineError(str(exc)) from exc
        raise LlmCallError(str(exc)) from exc
    except ProviderCallError as exc:
        raise LlmCallError(str(exc)) from exc


async def check_local_gpu_online() -> bool:
    lm_prov = await provider_registry.find_by_kind("lm_studio", enabled_only=True)
    if not lm_prov:
        return False
    client = get_http_client()
    try:
        base = (lm_prov.cfg.base_url or config.LM_STUDIO_BASE_URL).rstrip("/")
        await vram_arbitrator.fetch_models(client, base, priority=VramPriority.P1)
        vram_arbitrator.mark_online()
        return True
    except Exception:
        return False


def _build_pass2_messages(
    proj: Any,
    chunk_text: str,
    active_terms: list[tuple[str, str]],
    prev_chunk: Any | None,
    prev_chapter_summary: str = "",
    font_role: str = "body",
) -> list[dict[str, str]]:
    style = (proj["style_prompt"] or "").strip() if "style_prompt" in proj.keys() else ""
    style_note = f" Style instructions: {style}." if style else ""
    role_hint = _ROLE_PROMPTS.get(font_role, "")
    role_note = f" {role_hint}" if role_hint else ""
    inline_note = (
        " Preserve inline HTML tags (<em>, <strong>, <sup>) around the corresponding translated words; do not add any other HTML tags."
        if _has_inline_markup(chunk_text)
        else ""
    )
    sys_prompt = (
        f"You are an expert literary and technical translator from {_lang_name(proj['source_lang'])} to {_lang_name(proj['target_lang'])}. "
        f"Genre/style: {proj['genre']}.{style_note}{role_note}{inline_note} Translate ONLY the text inside <source_text>. "
        "NEVER translate, repeat, or output the Glossary or Previous context. Return ONLY the translation."
    )
    glossary_block = (
        "Glossary (use these exact translations):\n" + "\n".join(f"- {o} -> {t}" for o, t in active_terms)
        if active_terms
        else ""
    )
    summary_block = (
        f"Previous chapter summary (reference only):\n{prev_chapter_summary.strip()}"
        if prev_chapter_summary and prev_chapter_summary.strip()
        else ""
    )
    rolling_parts: list[str] = []
    if prev_chunk:
        prev_role = (
            _extract_font_role(prev_chunk["structure_meta_json"])
            if "structure_meta_json" in prev_chunk.keys()
            else "body"
        )
        prev_src_txt = (prev_chunk["source_text"] or "").strip()
        if prev_role not in ("h1_title", "title", "subheading", "kicker", "byline") and len(prev_src_txt) >= 80:
            orig_tail = _tail_sentences(prev_src_txt)
            if orig_tail:
                rolling_parts.append(f"Previous original (reference-only, do NOT translate):\n{orig_tail}")
            prev_trans = (prev_chunk["final_translation"] or prev_chunk["draft_translation"] or "").strip() if "final_translation" in prev_chunk.keys() else ""
            trans_tail = _tail_sentences(prev_trans)
            if trans_tail:
                rolling_parts.append(f"Previous translation (reference-only, keep terminology/gender consistent):\n{trans_tail}")
    rolling = "\n".join(rolling_parts)
    user_msg = "\n\n".join(p for p in [glossary_block, summary_block, rolling, f"<source_text>\n{chunk_text}\n</source_text>"] if p)
    return [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_msg}]


def _build_pass3_messages(
    proj: Any,
    chunk_text: str,
    draft: str,
    active_terms: list[tuple[str, str]],
    font_role: str = "body",
) -> list[dict[str, str]]:
    style = (proj["style_prompt"] or "").strip() if "style_prompt" in proj.keys() else ""
    style_note = f" Style instructions: {style}." if style else ""
    role_hint = _ROLE_PROMPTS.get(font_role, "")
    role_note = f" {role_hint}" if role_hint else ""
    inline_note = (
        " Preserve inline HTML tags (<em>, <strong>, <sup>) around the corresponding translated words; do not add any other HTML tags."
        if _has_inline_markup(chunk_text)
        else ""
    )
    edit_sys = (
        f"You are a senior {_lang_name(proj['target_lang'])} editor and stylist.{style_note}{role_note}{inline_note} "
        f"Ensure the entire text is written in natural, idiomatic {_lang_name(proj['target_lang'])}; "
        "if Draft is empty or in the wrong language, translate directly from Original. "
        "Improve naturalness, fix calques, and ensure glossary compliance. Return ONLY the edited translation."
    )
    edit_user = f"Original:\n{chunk_text}\n\nDraft:\n{draft}"
    if active_terms:
        edit_user += "\n\nGlossary:\n" + "\n".join(f"- {o} -> {t}" for o, t in active_terms)
    return [{"role": "system", "content": edit_sys}, {"role": "user", "content": edit_user}]


async def _translate_chapter_title(project_id: int, proj: Any, ch_row: Any, emit: Any) -> None:
    title_orig = str(ch_row["title_orig"] or "").strip()
    if not title_orig or re.match(r"^Розділ\s+\d+$", title_orig, re.IGNORECASE):
        return
    try:
        desc = await resolve_step_descriptor(proj["model_profile"], "pass2")
        resolved_model = str(desc.get("model") or "default")
        cache_key = compute_cache_key(
            title_orig,
            [],
            resolved_model,
            proj["genre"],
            proj["source_lang"],
            proj["target_lang"],
            "chapter_title",
        )
        cached_title = await get_chunk_cache(cache_key)
        if cached_title and cached_title.strip():
            title_trans = cached_title.strip()
        else:
            sys_p = f"Translate this book chapter title from {_lang_name(proj['source_lang'])} to {_lang_name(proj['target_lang'])}. Return ONLY the translated title."
            resp = await run_profile_llm(
                proj["model_profile"],
                "pass2",
                [{"role": "system", "content": sys_p}, {"role": "user", "content": title_orig}],
            )
            title_trans = resp.content.strip().splitlines()[0][:160]
            if not title_trans:
                return
            await set_chunk_cache(cache_key, title_trans, resp.model)
        async with get_db() as db:
            await db.execute("UPDATE chapters SET title_trans = ? WHERE id = ?", (title_trans, ch_row["id"]))
            await db.commit()
        emit(project_id, "chapter_updated", {"chapter_id": ch_row["id"], "title_trans": title_trans})
    except Exception:
        pass


async def _generate_chapter_summary(project_id: int, proj: Any, chapter_id: int, emit: Any) -> None:
    try:
        async with get_db() as db:
            cur = await db.execute("SELECT source_text FROM chunks WHERE chapter_id = ? ORDER BY idx", (chapter_id,))
            texts = [str(r["source_text"] or "") for r in await cur.fetchall()]
        total_chars = sum(len(t) for t in texts)
        if len(texts) < 3 and total_chars < 2500:
            return
        sample = "\n\n".join(texts)[:8000]
        sys_p = f"Summarize the key plot/content of this chapter in 2-3 concise sentences in {_lang_name(proj['target_lang'])}. Return ONLY the summary."
        resp = await run_profile_llm(
            proj["model_profile"],
            "pass3",
            [{"role": "system", "content": sys_p}, {"role": "user", "content": sample}],
        )
        summary = resp.content.strip()[:1000]
        if not summary:
            return
        async with get_db() as db:
            await db.execute("UPDATE chapters SET summary = ? WHERE id = ?", (summary, chapter_id))
            await db.commit()
        emit(project_id, "chapter_updated", {"chapter_id": chapter_id, "summary": summary})
    except Exception:
        pass


class WorkerManager:
    """Manages background document translation jobs with SSE events and P2 VRAM integration."""

    def __init__(self) -> None:
        self._tasks: dict[int, asyncio.Task[None]] = {}
        self._run_tokens: dict[int, str] = {}
        self._paused: set[int] = set()
        self._subscribers: dict[int, list[asyncio.Queue[dict[str, Any]]]] = {}
        self._phase_meta: dict[int, dict[str, Any]] = {}

    def subscribe(self, project_id: int) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=100)
        self._subscribers.setdefault(project_id, []).append(q)
        return q

    def unsubscribe(self, project_id: int, q: asyncio.Queue[dict[str, Any]]) -> None:
        lst = self._subscribers.get(project_id, [])
        if q in lst:
            lst.remove(q)

    def _emit(self, project_id: int, event_type: str, data: dict[str, Any]) -> None:
        for q in list(self._subscribers.get(project_id, [])):
            if not q.full():
                q.put_nowait({"type": event_type, **data})

    async def _build_progress_payload(
        self, db: Any, project_id: int, phase: str, *, increment_session: bool = True
    ) -> dict[str, Any]:
        cur = await db.execute(
            """
            SELECT
                COUNT(*) AS total,
                COALESCE(SUM(CASE WHEN c.status = 'error' THEN 1 ELSE 0 END), 0) AS error_count,
                COALESCE(SUM(CASE WHEN c.status IN ('pass2_done', 'pass3_done', 'approved') THEN 1 ELSE 0 END), 0) AS p2_done
            FROM chunks c
            JOIN chapters ch ON ch.id = c.chapter_id
            WHERE c.project_id = ? AND ch.enabled = 1
            """,
            (project_id,),
        )
        row = await cur.fetchone()
        total = int(row["total"] or 0) if row else 0
        error_count = int(row["error_count"] or 0) if row else 0
        p2_done = int(row["p2_done"] or 0) if row else 0

        meta = self._phase_meta.get(project_id)
        if not meta or meta.get("phase") != phase:
            meta = {"phase": phase, "started_at": time.monotonic(), "session_done": 0, "p3_total": total}
            self._phase_meta[project_id] = meta
        if increment_session:
            meta["session_done"] = int(meta.get("session_done", 0)) + 1

        if phase == "pass3":
            eff_total = int(meta.get("p3_total") or total)
            done = min(eff_total, int(meta.get("session_done", 0)))
            remaining = max(0, eff_total - done)
        else:
            eff_total = total
            done = p2_done
            remaining = max(0, eff_total - done - error_count)

        session_done = int(meta.get("session_done", 0))
        eta_sec: int | None = None
        if session_done >= 1 and remaining > 0:
            elapsed = max(0.2, time.monotonic() - float(meta.get("started_at", time.monotonic())))
            eta_sec = max(1, round(remaining * elapsed / session_done))
        return {
            "phase": phase,
            "done": done,
            "total": eff_total,
            "error_count": error_count,
            "eta_sec": eta_sec,
        }

    def is_running(self, project_id: int) -> bool:
        t = self._tasks.get(project_id)
        return t is not None and not t.done()

    def start(
        self,
        project_id: int,
        force_full_pass3: bool = False,
        auto_pass1: bool = False,
        pass1_chapter_ids: list[int] | None = None,
    ) -> None:
        self._paused.discard(project_id)
        if self.is_running(project_id):
            return
        token = uuid.uuid4().hex
        self._run_tokens[project_id] = token
        self._tasks[project_id] = asyncio.create_task(
            self._run_project(project_id, token, force_full_pass3, auto_pass1, pass1_chapter_ids)
        )

    def start_pass1(self, project_id: int) -> bool:
        if self.is_running(project_id):
            return False
        self._paused.discard(project_id)
        token = uuid.uuid4().hex
        self._run_tokens[project_id] = token
        self._tasks[project_id] = asyncio.create_task(self._run_pass1_task(project_id, token))
        return True

    def pause(self, project_id: int) -> None:
        self._paused.add(project_id)
        t = self._tasks.get(project_id)
        if t and not t.done():
            t.cancel()

    async def pause_and_wait(self, project_id: int) -> None:
        self.pause(project_id)
        t = self._tasks.get(project_id)
        if t and not t.done():
            try:
                await t
            except asyncio.CancelledError:
                pass

    async def stop_all(self) -> None:
        for pid in list(self._tasks.keys()):
            await self.pause_and_wait(pid)

    async def _run_pass1_task(self, project_id: int, token: str) -> None:
        try:
            self._emit(project_id, "project_status", {"status": "pass1_started"})
            added = await extract_project_glossary(project_id)
            self._emit(project_id, "project_status", {"status": "pass1_done", "added": added})
        except asyncio.CancelledError:
            if self._run_tokens.get(project_id) == token:
                self._emit(project_id, "project_status", {"status": "paused"})
        except Exception as exc:
            self._emit(project_id, "project_status", {"status": "pass1_error", "detail": str(exc)[:300]})

    async def _process_pass2_chunk(self, project_id: int, chunk_id: int, proj: Any, all_terms: list[tuple[str, str]]) -> None:
        async with get_db() as db:
            c_cur = await db.execute("SELECT * FROM chunks WHERE id = ? AND status = 'pending'", (chunk_id,))
            chunk = await c_cur.fetchone()
            if not chunk:
                return
            await db.execute("UPDATE chunks SET status = 'in_progress' WHERE id = ?", (chunk_id,))
            prev_cur = await db.execute(
                "SELECT source_text, draft_translation, final_translation, structure_meta_json FROM chunks WHERE chapter_id = ? AND idx < ? ORDER BY idx DESC LIMIT 1",
                (chunk["chapter_id"], chunk["idx"]),
            )
            prev_chunk = await prev_cur.fetchone()
            ch_cur = await db.execute("SELECT id, idx, title_orig, title_trans, summary FROM chapters WHERE id = ?", (chunk["chapter_id"],))
            cur_ch = await ch_cur.fetchone()
            prev_summary = ""
            if cur_ch:
                sum_cur = await db.execute(
                    "SELECT summary FROM chapters WHERE project_id = ? AND enabled = 1 AND idx < ? AND summary IS NOT NULL AND summary != '' ORDER BY idx DESC LIMIT 1",
                    (project_id, cur_ch["idx"]),
                )
                sum_row = await sum_cur.fetchone()
                if sum_row:
                    prev_summary = str(sum_row["summary"] or "")

            active_terms = _match_active_terms(chunk["source_text"], all_terms)
            desc = await resolve_step_descriptor(proj["model_profile"], "pass2")
            resolved_model = str(desc.get("model") or "default")
            style_prompt = (proj["style_prompt"] or "").strip() if "style_prompt" in proj.keys() else ""
            cache_key = compute_cache_key(
                chunk["source_text"],
                active_terms,
                resolved_model,
                proj["genre"],
                proj["source_lang"],
                proj["target_lang"],
                style_prompt,
            )
            cached_draft = await get_chunk_cache(cache_key, conn=db)
            await db.commit()

        if cur_ch and not (cur_ch["title_trans"] or "").strip():
            ch_id_int = int(cur_ch["id"])
            title_set = getattr(self, "_title_inflight", None)
            if title_set is None:
                title_set = set()
                self._title_inflight = title_set
            if ch_id_int not in title_set:
                title_set.add(ch_id_int)
                try:
                    await _translate_chapter_title(project_id, proj, cur_ch, self._emit)
                finally:
                    title_set.discard(ch_id_int)

        if cached_draft and cached_draft.strip():
            draft = cached_draft
            tokens_in, tokens_out, duration_ms, model_id = 0, 0, 0, "cache"
        else:
            font_role = _extract_font_role(chunk["structure_meta_json"])
            msgs = _build_pass2_messages(
                proj,
                chunk["source_text"],
                active_terms,
                prev_chunk,
                prev_chapter_summary=prev_summary,
                font_role=font_role,
            )
            try:
                resp = await run_profile_llm(proj["model_profile"], "pass2", msgs, priority=VramPriority.P2)
            except LlmCallError as exc:
                new_retry = int(chunk["retry_count"] or 0) + 1
                should_sleep = False
                async with get_db() as db:
                    if new_retry < 2:
                        await db.execute(
                            "UPDATE chunks SET status = 'pending', retry_count = ?, error_message = ?, updated_at = datetime('now') WHERE id = ?",
                            (new_retry, str(exc)[:300], chunk_id),
                        )
                        await db.commit()
                        should_sleep = True
                    else:
                        await db.execute(
                            "UPDATE chunks SET status = 'error', retry_count = ?, error_message = ?, updated_at = datetime('now') WHERE id = ?",
                            (new_retry, str(exc)[:300], chunk_id),
                        )
                        await db.commit()
                        prog = await self._build_progress_payload(db, project_id, "pass2")
                if should_sleep:
                    await asyncio.sleep(3.0)
                    return
                self._emit(project_id, "chunk_updated", {"chunk_id": chunk_id, "status": "error", "detail": str(exc)[:300], **prog})
                return
            draft = resp.content
            tokens_in, tokens_out, duration_ms, model_id = resp.tokens_in, resp.tokens_out, resp.duration_ms, resp.model

            prev_trans_txt = (
                (prev_chunk["final_translation"] or prev_chunk["draft_translation"] or "").strip()
                if prev_chunk and "final_translation" in prev_chunk.keys()
                else ""
            )
            qa_pre = run_qa_checks(chunk["source_text"], draft, active_terms, proj["target_lang"])
            src_len = len(chunk["source_text"].strip())
            is_echo_or_truncated = (
                (bool(prev_trans_txt) and draft.strip() == prev_trans_txt)
                or ("length_anomaly" in qa_pre and src_len >= 120 and len(draft.strip()) < src_len * 0.25)
            )
            if is_echo_or_truncated and (prev_chunk is not None or bool(prev_summary.strip())):
                clean_msgs = _build_pass2_messages(
                    proj,
                    chunk["source_text"],
                    active_terms,
                    None,
                    prev_chapter_summary="",
                    font_role=font_role,
                )
                try:
                    resp2 = await run_profile_llm(proj["model_profile"], "pass2", clean_msgs, priority=VramPriority.P2)
                    tokens_in += resp2.tokens_in
                    tokens_out += resp2.tokens_out
                    duration_ms += resp2.duration_ms
                    if resp2.content.strip():
                        draft = resp2.content
                        model_id = resp2.model
                except LlmCallError:
                    pass

        qa_flags = run_qa_checks(chunk["source_text"], draft, active_terms, proj["target_lang"])
        async with get_db() as db:
            if not cached_draft and draft.strip() and not qa_flags:
                await set_chunk_cache(cache_key, draft, model_id, conn=db)
            await db.execute(
                """
                UPDATE chunks
                SET draft_translation = ?, final_translation = ?, qa_flags_json = ?, error_message = NULL,
                    tokens_in = ?, tokens_out = ?, duration_ms = ?, model_id = ?, status = 'pass2_done', updated_at = datetime('now')
                WHERE id = ?
                """,
                (draft, draft, json.dumps(qa_flags), tokens_in, tokens_out, duration_ms, model_id, chunk_id),
            )
            await db.commit()
            prog = await self._build_progress_payload(db, project_id, "pass2")
        self._emit(project_id, "chunk_updated", {"chunk_id": chunk_id, "status": "pass2_done", "qa_flags": qa_flags, **prog})

        if cur_ch and not (cur_ch["summary"] or "").strip() and proj["source_type"] == "epub":
            pass2_desc = await resolve_step_descriptor(proj["model_profile"], "pass2")
            pass3_desc = await resolve_step_descriptor(proj["model_profile"], "pass3")
            is_local_swap = (
                pass2_desc.get("is_local_gpu")
                and pass2_desc.get("model") != pass3_desc.get("model")
            )
            if not is_local_swap:
                ch_id_sum = int(chunk["chapter_id"])
                summary_set = getattr(self, "_summary_inflight", None)
                if summary_set is None:
                    summary_set = set()
                    self._summary_inflight = summary_set
                if ch_id_sum not in summary_set:
                    async with get_db() as db:
                        rem_cur = await db.execute(
                            "SELECT COUNT(*) AS rem FROM chunks WHERE chapter_id = ? AND status IN ('pending', 'in_progress')",
                            (ch_id_sum,),
                        )
                        rem = int((await rem_cur.fetchone())["rem"])
                    if rem == 0:
                        summary_set.add(ch_id_sum)
                        try:
                            await _generate_chapter_summary(project_id, proj, ch_id_sum, self._emit)
                        finally:
                            summary_set.discard(ch_id_sum)

    async def _process_pass3_chunk(self, project_id: int, chunk_id: int, proj: Any, all_terms: list[tuple[str, str]]) -> None:
        async with get_db() as db:
            c_cur = await db.execute("SELECT * FROM chunks WHERE id = ?", (chunk_id,))
            chunk = await c_cur.fetchone()
            if not chunk:
                return
        active_terms = _match_active_terms(chunk["source_text"], all_terms)
        draft = (chunk["final_translation"] or chunk["draft_translation"] or "").strip()
        qa_flags = json.loads(chunk["qa_flags_json"] or "[]")
        font_role = _extract_font_role(chunk["structure_meta_json"])
        msgs = _build_pass3_messages(proj, chunk["source_text"], draft, active_terms, font_role=font_role)
        try:
            edit_resp = await run_profile_llm(proj["model_profile"], "pass3", msgs, priority=VramPriority.P2)
        except LlmCallError as exc:
            async with get_db() as db:
                await db.execute(
                    "UPDATE chunks SET status = 'error', editor_note = 'retry_pass3', error_message = ?, updated_at = datetime('now') WHERE id = ?",
                    (str(exc)[:300], chunk_id),
                )
                await db.commit()
                prog = await self._build_progress_payload(db, project_id, "pass3")
            self._emit(project_id, "chunk_updated", {"chunk_id": chunk_id, "status": "error", "detail": str(exc)[:300], **prog})
            return
        final_text = edit_resp.content
        new_flags = run_qa_checks(chunk["source_text"], final_text, active_terms, proj["target_lang"])
        editor_note = f"QA-gated Pass 3 ({', '.join(qa_flags) if qa_flags else 'full'})"
        async with get_db() as db:
            await db.execute(
                """
                UPDATE chunks
                SET final_translation = ?, editor_note = ?, qa_flags_json = ?, error_message = NULL,
                    status = 'pass3_done', updated_at = datetime('now')
                WHERE id = ?
                """,
                (final_text, editor_note, json.dumps(new_flags), chunk_id),
            )
            await db.commit()
            prog = await self._build_progress_payload(db, project_id, "pass3")
        self._emit(project_id, "chunk_updated", {"chunk_id": chunk_id, "status": "pass3_done", "qa_flags": new_flags, **prog})

    async def _wait_for_gpu_recovery(self, project_id: int, token: str) -> bool:
        while project_id not in self._paused and self._run_tokens.get(project_id) == token:
            await asyncio.sleep(config.GPU_POLL_INTERVAL_SEC)
            if project_id in self._paused or self._run_tokens.get(project_id) != token:
                return False
            if await check_local_gpu_online():
                return True
        return False

    async def _run_project(
        self,
        project_id: int,
        token: str,
        force_full_pass3: bool,
        auto_pass1: bool = False,
        pass1_chapter_ids: list[int] | None = None,
    ) -> None:
        while project_id not in self._paused and self._run_tokens.get(project_id) == token:
            try:
                async with get_db() as db:
                    await db.execute("UPDATE projects SET status = 'running', warning_message = NULL, updated_at = datetime('now') WHERE id = ?", (project_id,))
                    await db.commit()
                self._emit(project_id, "project_status", {"status": "running"})

                if auto_pass1 and project_id not in self._paused:
                    if pass1_chapter_ids:
                        for ch_id in pass1_chapter_ids:
                            await extract_chapter_glossary(project_id, ch_id)
                    else:
                        await extract_project_glossary(project_id)
                    auto_pass1 = False

                self._phase_meta[project_id] = {"phase": "pass2", "started_at": time.monotonic(), "session_done": 0, "p3_total": 0}
                while project_id not in self._paused:
                    async with get_db() as db:
                        p_cur = await db.execute("SELECT * FROM projects WHERE id = ?", (project_id,))
                        proj = await p_cur.fetchone()
                        if not proj:
                            return
                        g_cur = await db.execute("SELECT term_orig, term_trans FROM glossary_terms WHERE project_id = ?", (project_id,))
                        all_terms = [(r["term_orig"], r["term_trans"]) for r in await g_cur.fetchall()]
                        desc2 = await resolve_step_descriptor(proj["model_profile"], "pass2")
                        is_cloud = not desc2.get("is_local_gpu")
                        limit = config.CLOUD_CONCURRENCY if is_cloud else 1
                        c_cur = await db.execute(
                            """
                            SELECT c.id FROM chunks c
                            JOIN chapters ch ON ch.id = c.chapter_id
                            WHERE c.project_id = ? AND ch.enabled = 1 AND c.status = 'pending'
                            ORDER BY ch.idx, c.idx LIMIT ?
                            """,
                            (project_id, limit),
                        )
                        batch_ids = [int(r["id"]) for r in await c_cur.fetchall()]
                    if not batch_ids:
                        break
                    if is_cloud and len(batch_ids) > 1:
                        await _run_bounded_batch(
                            batch_ids,
                            config.CLOUD_CONCURRENCY,
                            lambda cid: self._process_pass2_chunk(project_id, cid, proj, all_terms),
                        )
                    else:
                        for cid in batch_ids:
                            if project_id in self._paused:
                                break
                            await self._process_pass2_chunk(project_id, cid, proj, all_terms)

                if project_id not in self._paused:
                    async with get_db() as db:
                        p_cur = await db.execute("SELECT * FROM projects WHERE id = ?", (project_id,))
                        proj = await p_cur.fetchone()
                        if not proj:
                            return
                        g_cur = await db.execute("SELECT term_orig, term_trans FROM glossary_terms WHERE project_id = ?", (project_id,))
                        all_terms = [(r["term_orig"], r["term_trans"]) for r in await g_cur.fetchall()]
                        if force_full_pass3:
                            p3_cur = await db.execute(
                                """
                                SELECT c.id FROM chunks c
                                JOIN chapters ch ON ch.id = c.chapter_id
                                WHERE c.project_id = ? AND ch.enabled = 1 AND c.status = 'pass2_done'
                                ORDER BY ch.idx, c.idx
                                """,
                                (project_id,),
                            )
                        else:
                            p3_cur = await db.execute(
                                """
                                SELECT c.id FROM chunks c
                                JOIN chapters ch ON ch.id = c.chapter_id
                                WHERE c.project_id = ? AND ch.enabled = 1 AND c.status = 'pass2_done'
                                  AND ((c.qa_flags_json IS NOT NULL AND c.qa_flags_json != '[]') OR c.editor_note = 'retry_pass3')
                                ORDER BY ch.idx, c.idx
                                """,
                                (project_id,),
                            )
                        p3_ids = [int(r["id"]) for r in await p3_cur.fetchall()]

                    desc3 = await resolve_step_descriptor(proj["model_profile"], "pass3")
                    is_cloud_p3 = not desc3.get("is_local_gpu")
                    self._phase_meta[project_id] = {"phase": "pass3", "started_at": time.monotonic(), "session_done": 0, "p3_total": len(p3_ids)}
                    if p3_ids and is_cloud_p3:
                        await _run_bounded_batch(
                            p3_ids,
                            config.CLOUD_CONCURRENCY,
                            lambda cid: self._process_pass3_chunk(project_id, cid, proj, all_terms),
                        )
                    else:
                        for cid in p3_ids:
                            if project_id in self._paused:
                                break
                            await self._process_pass3_chunk(project_id, cid, proj, all_terms)

                async with get_db() as db:
                    err_cur = await db.execute(
                        "SELECT COUNT(*) AS cnt FROM chunks c JOIN chapters ch ON ch.id = c.chapter_id WHERE c.project_id = ? AND ch.enabled = 1 AND c.status = 'error'",
                        (project_id,),
                    )
                    err_cnt = int((await err_cur.fetchone())["cnt"])
                    if err_cnt > 0:
                        warn = f"{err_cnt} чанк(ів) завершилися з помилкою"
                        await db.execute(
                            "UPDATE projects SET status = 'completed_with_errors', warning_message = ?, updated_at = datetime('now') WHERE id = ?",
                            (warn, project_id),
                        )
                        await db.commit()
                        self._emit(project_id, "project_status", {"status": "completed_with_errors", "detail": warn})
                    else:
                        await db.execute("UPDATE projects SET status = 'completed', warning_message = NULL, updated_at = datetime('now') WHERE id = ?", (project_id,))
                        await db.commit()
                        self._emit(project_id, "project_status", {"status": "completed"})
                return

            except asyncio.CancelledError:
                if self._run_tokens.get(project_id) == token:
                    async with get_db() as db:
                        await db.execute("UPDATE chunks SET status = 'pending' WHERE project_id = ? AND status = 'in_progress'", (project_id,))
                        await db.execute("UPDATE projects SET status = 'paused', updated_at = datetime('now') WHERE id = ?", (project_id,))
                        await db.commit()
                    self._emit(project_id, "project_status", {"status": "paused"})
                return
            except LlmOfflineError:
                async with get_db() as db:
                    await db.execute("UPDATE chunks SET status = 'pending' WHERE project_id = ? AND status = 'in_progress'", (project_id,))
                    await db.execute("UPDATE projects SET status = 'waiting_for_gpu', updated_at = datetime('now') WHERE id = ?", (project_id,))
                    await db.commit()
                self._emit(project_id, "project_status", {"status": "waiting_for_gpu"})
                recovered = await self._wait_for_gpu_recovery(project_id, token)
                if not recovered:
                    return
            except Exception as exc:
                async with get_db() as db:
                    await db.execute("UPDATE chunks SET status = 'error', error_message = ? WHERE project_id = ? AND status = 'in_progress'", (str(exc)[:300], project_id))
                    await db.execute("UPDATE projects SET status = 'error', warning_message = ?, updated_at = datetime('now') WHERE id = ?", (str(exc)[:300], project_id))
                    await db.commit()
                self._emit(project_id, "project_status", {"status": "error", "detail": str(exc)[:300]})
                return


worker_manager = WorkerManager()


async def retry_error_chunks(project_id: int) -> int:
    async with get_db() as db:
        p3_cur = await db.execute(
            """
            UPDATE chunks
            SET status = 'pass2_done', retry_count = 0, error_message = NULL,
                editor_note = 'retry_pass3', updated_at = datetime('now')
            WHERE project_id = ? AND status = 'error'
              AND draft_translation IS NOT NULL AND TRIM(draft_translation) != ''
            """,
            (project_id,),
        )
        p2_cur = await db.execute(
            """
            UPDATE chunks
            SET status = 'pending', retry_count = 0, error_message = NULL, updated_at = datetime('now')
            WHERE project_id = ? AND status = 'error'
              AND (draft_translation IS NULL OR TRIM(draft_translation) = '')
            """,
            (project_id,),
        )
        await db.commit()
        return int(p3_cur.rowcount or 0) + int(p2_cur.rowcount or 0)


async def _upsert_glossary_terms(project_id: int, terms: list[dict[str, Any]]) -> int:
    added = 0
    async with get_db() as db:
        for t in terms:
            orig = str(t.get("term_orig", "")).strip()
            trans = str(t.get("term_trans", "")).strip()
            cat = str(t.get("category", "term")).strip().lower()
            if cat not in _VALID_GLOSSARY_CATS:
                cat = "term"
            if not orig or not trans:
                continue
            await db.execute(
                """
                INSERT INTO glossary_terms (project_id, term_orig, term_trans, category)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(project_id, term_orig) DO UPDATE SET
                    term_trans = CASE WHEN glossary_terms.locked = 0 THEN excluded.term_trans ELSE glossary_terms.term_trans END
                """,
                (project_id, orig, trans, cat),
            )
            added += 1
        await db.commit()
    return added


GLOSSARY_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {
            "term_orig": {"type": "STRING"},
            "term_trans": {"type": "STRING"},
            "category": {"type": "STRING"},
        },
        "required": ["term_orig", "term_trans", "category"],
    },
}


async def extract_project_glossary(project_id: int) -> int:
    async with get_db() as db:
        p_cur = await db.execute("SELECT * FROM projects WHERE id = ?", (project_id,))
        proj = await p_cur.fetchone()
        if not proj:
            return 0
        c_cur = await db.execute(
            """
            SELECT c.source_text FROM chunks c
            JOIN chapters ch ON ch.id = c.chapter_id
            WHERE c.project_id = ? AND ch.enabled = 1
            ORDER BY ch.idx, c.idx
            """,
            (project_id,),
        )
        all_texts = [r["source_text"] for r in await c_cur.fetchall() if r["source_text"] and r["source_text"].strip()]

    if not all_texts:
        return 0

    desc = await resolve_step_descriptor(proj["model_profile"], "pass1")
    p1_model = str(desc.get("model") or "")
    if desc.get("kind") == "gemini":
        max_batch_chars = 480_000 if p1_model.startswith("gemini-") else 250_000
    else:
        max_batch_chars = 20_000
    batches: list[str] = []
    cur_batch: list[str] = []
    cur_len = 0
    for txt in all_texts:
        if cur_batch and cur_len + len(txt) + 2 > max_batch_chars:
            batches.append("\n\n".join(cur_batch))
            cur_batch = [txt]
            cur_len = len(txt)
        else:
            cur_batch.append(txt)
            cur_len += len(txt) + 2
    if cur_batch:
        batches.append("\n\n".join(cur_batch))

    src_label = _lang_name(proj["source_lang"])
    target_label = _lang_name(proj["target_lang"])
    sys_prompt = (
        f"Extract up to 80 most important recurring proper nouns, organizations, places, and domain terms from the {src_label} text. "
        f'Translate each term into {target_label} in the "term_trans" field. '
        'Return ONLY a valid JSON array: [{"term_orig": "...", "term_trans": "...", "category": "person|org|place|term"}].'
    )
    is_gemini_p1 = desc.get("kind") == "gemini"
    added = 0
    for i, batch_text in enumerate(batches, start=1):
        resp = await run_profile_llm(
            proj["model_profile"],
            "pass1",
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": batch_text}],
            priority=VramPriority.P2,
            json_mode=is_gemini_p1,
            response_schema=GLOSSARY_RESPONSE_SCHEMA if is_gemini_p1 else None,
        )
        added += await _upsert_glossary_terms(project_id, _extract_json_array(resp.content))
        worker_manager._emit(project_id, "pass1_progress", {"batch": i, "total_batches": len(batches), "added": added})
    return added


async def retranslate_chunk(chunk_id: int) -> dict[str, Any]:
    async with get_db() as db:
        c_cur = await db.execute("SELECT * FROM chunks WHERE id = ?", (chunk_id,))
        chunk = await c_cur.fetchone()
        if not chunk:
            return {"ok": False, "detail": "Chunk not found"}
        p_cur = await db.execute("SELECT * FROM projects WHERE id = ?", (chunk["project_id"],))
        proj = await p_cur.fetchone()
        g_cur = await db.execute("SELECT term_orig, term_trans FROM glossary_terms WHERE project_id = ?", (chunk["project_id"],))
        glossary = [(r["term_orig"], r["term_trans"]) for r in await g_cur.fetchall()]
        prev_cur = await db.execute(
            "SELECT source_text, draft_translation, final_translation, structure_meta_json FROM chunks WHERE chapter_id = ? AND idx < ? ORDER BY idx DESC LIMIT 1",
            (chunk["chapter_id"], chunk["idx"]),
        )
        prev_chunk = await prev_cur.fetchone()

    active_terms = _match_active_terms(chunk["source_text"], glossary)
    font_role = _extract_font_role(chunk["structure_meta_json"])
    msgs = _build_pass2_messages(proj, chunk["source_text"], active_terms, prev_chunk, font_role=font_role)
    resp = await run_profile_llm(proj["model_profile"], "pass2", msgs, priority=VramPriority.P1)
    draft = resp.content
    resolved_model = str(resp.model or "default")
    style_prompt = (proj["style_prompt"] or "").strip() if "style_prompt" in proj.keys() else ""
    cache_key = compute_cache_key(
        chunk["source_text"],
        active_terms,
        resolved_model,
        proj["genre"],
        proj["source_lang"],
        proj["target_lang"],
        style_prompt,
    )
    qa_flags = run_qa_checks(chunk["source_text"], draft, active_terms, proj["target_lang"])
    status = "pass2_done"

    async with get_db() as db:
        if draft.strip() and not qa_flags:
            await set_chunk_cache(cache_key, draft, resp.model, conn=db)
        await db.execute(
            """
            UPDATE chunks
            SET draft_translation = ?, final_translation = ?, editor_note = ?, qa_flags_json = ?, error_message = NULL,
                tokens_in = ?, tokens_out = ?, duration_ms = ?, model_id = ?, status = ?, updated_at = datetime('now')
            WHERE id = ?
            """,
            (draft, draft, None, json.dumps(qa_flags), resp.tokens_in, resp.tokens_out, resp.duration_ms, resp.model, status, chunk_id),
        )
        await db.commit()
    worker_manager._emit(
        chunk["project_id"],
        "chunk_updated",
        {
            "phase": "pass2",
            "chunk_id": chunk_id,
            "status": status,
            "draft_translation": draft,
            "final_translation": draft,
            "qa_flags_json": json.dumps(qa_flags),
            "error_message": None,
        },
    )
    return {"ok": True, "chunk_id": chunk_id, "status": status}


async def pass3_chunk(chunk_id: int) -> dict[str, Any]:
    async with get_db() as db:
        c_cur = await db.execute("SELECT * FROM chunks WHERE id = ?", (chunk_id,))
        chunk = await c_cur.fetchone()
        if not chunk:
            return {"ok": False, "detail": "Chunk not found"}
        p_cur = await db.execute("SELECT * FROM projects WHERE id = ?", (chunk["project_id"],))
        proj = await p_cur.fetchone()
        g_cur = await db.execute("SELECT term_orig, term_trans FROM glossary_terms WHERE project_id = ?", (chunk["project_id"],))
        glossary = [(r["term_orig"], r["term_trans"]) for r in await g_cur.fetchall()]

    current_trans = (chunk["final_translation"] or chunk["draft_translation"] or "").strip()
    active_terms = _match_active_terms(chunk["source_text"], glossary)
    font_role = _extract_font_role(chunk["structure_meta_json"])
    edit_resp = await run_profile_llm(
        proj["model_profile"],
        "pass3",
        _build_pass3_messages(proj, chunk["source_text"], current_trans, active_terms, font_role=font_role),
        priority=VramPriority.P1,
    )
    final_text = edit_resp.content
    qa_flags = run_qa_checks(chunk["source_text"], final_text, active_terms, proj["target_lang"])
    editor_note = f"Manual Pass 3 ({edit_resp.model})"

    async with get_db() as db:
        await db.execute(
            """
            UPDATE chunks
            SET final_translation = ?, editor_note = ?, qa_flags_json = ?, error_message = NULL,
                tokens_in = ?, tokens_out = ?, duration_ms = ?, model_id = ?, status = 'pass3_done', updated_at = datetime('now')
            WHERE id = ?
            """,
            (final_text, editor_note, json.dumps(qa_flags), edit_resp.tokens_in, edit_resp.tokens_out, edit_resp.duration_ms, edit_resp.model, chunk_id),
        )
        await db.commit()
    worker_manager._emit(
        chunk["project_id"],
        "chunk_updated",
        {
            "phase": "pass3",
            "chunk_id": chunk_id,
            "status": "pass3_done",
            "final_translation": final_text,
            "qa_flags_json": json.dumps(qa_flags),
            "error_message": None,
        },
    )
    return {"ok": True, "chunk_id": chunk_id, "status": "pass3_done", "model": edit_resp.model}


async def extract_chapter_glossary(project_id: int, chapter_id: int) -> int:
    async with get_db() as db:
        p_cur = await db.execute("SELECT * FROM projects WHERE id = ?", (project_id,))
        proj = await p_cur.fetchone()
        if not proj:
            return 0
        c_cur = await db.execute(
            "SELECT source_text FROM chunks WHERE project_id = ? AND chapter_id = ? ORDER BY idx LIMIT 6",
            (project_id, chapter_id),
        )
        sample = "\n\n".join(r["source_text"] for r in await c_cur.fetchall())

    if not sample.strip():
        return 0

    src_label = _lang_name(proj["source_lang"])
    target_label = _lang_name(proj["target_lang"])
    sys_prompt = (
        f"Extract key proper nouns, organizations, places, and domain terms from the {src_label} text. "
        f'Translate each term into {target_label} in the "term_trans" field. '
        'Return ONLY a valid JSON array: [{"term_orig": "...", "term_trans": "...", "category": "person|org|place|term"}].'
    )
    resp = await run_profile_llm(
        proj["model_profile"],
        "pass1",
        [{"role": "system", "content": sys_prompt}, {"role": "user", "content": sample[:6000]}],
        priority=VramPriority.P2,
        json_mode=True,
    )
    return await _upsert_glossary_terms(project_id, _extract_json_array(resp.content))
