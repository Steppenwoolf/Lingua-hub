from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import httpx
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from app import config
from app.core.auth import require_auth
from app.providers.base import (
    TranslateRequest,
    build_translate_messages,
    resolve_language_name,
    strip_thought_blocks,
)
from app.providers.registry import provider_registry
from benchmarks.run_benchmark import rebuild_leaderboard
from benchmarks.scoring import score_passage_deterministic, score_word_deterministic

router = APIRouter(prefix="/v1/benchmarks", tags=["Benchmarks"])

BENCH_DIR = config.BASE_DIR / "benchmarks"
DATASETS_DIR = BENCH_DIR / "datasets"
RESULTS_DIR = BENCH_DIR / "results"

DATASET_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,63}$")
RESULT_FILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{1,120}\.json$")

_JOBS: dict[str, dict[str, Any]] = {}
_JOB_TASKS: dict[str, asyncio.Task[None]] = {}


def _safe_name(val: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in val)


def _format_date_from_ts(ts: str) -> str:
    m = re.match(r"^(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})Z?$", (ts or "").strip())
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)} {m.group(4)}:{m.group(5)}"
    if len(ts or "") >= 10:
        return ts[:10]
    return ""


def _resolve_dataset_path(dataset_id: str) -> tuple[Path | None, bool]:
    """Return (path, is_root_file) for an existing dataset_id."""
    if not DATASET_ID_RE.match(dataset_id):
        raise HTTPException(status_code=400, detail="dataset_id must match ^[a-z0-9][a-z0-9_-]{1,63}$")
    custom = (DATASETS_DIR / f"{dataset_id}.json").resolve()
    if DATASETS_DIR.exists() and custom.is_file() and custom.parent == DATASETS_DIR.resolve():
        return custom, False
    # Check legacy top-level dataset_*.json files (e.g. dataset_de_uk_v1.json)
    if BENCH_DIR.exists():
        for fp in sorted(BENCH_DIR.glob("dataset_*.json")):
            try:
                data = json.loads(fp.read_text(encoding="utf-8"))
                if str(data.get("dataset_id") or "") == dataset_id:
                    return fp, True
            except Exception:
                continue
    return None, False


def _list_all_datasets() -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    sources: list[tuple[Path, bool]] = []
    if BENCH_DIR.exists():
        for fp in sorted(BENCH_DIR.glob("dataset_*.json")):
            sources.append((fp, True))
    if DATASETS_DIR.exists():
        for fp in sorted(DATASETS_DIR.glob("*.json")):
            sources.append((fp, False))

    for fp, is_root in sources:
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        did = str(data.get("dataset_id") or fp.stem).strip()
        if not did:
            continue
        passage = data.get("passage") or {}
        by_id[did] = {
            "dataset_id": did,
            "name": data.get("name") or did,
            "version": data.get("version") or "1.0.0",
            "source_lang": str(data.get("source_lang") or "").lower(),
            "target_lang": str(data.get("target_lang") or "").lower(),
            "description": data.get("description") or "",
            "words_count": len(data.get("words") or []),
            "has_passage": bool(str(passage.get("text") or "").strip()),
            "glossary_count": len(passage.get("glossary") or []),
            "readonly": is_root,
            "updated_at": data.get("updated_at") or datetime.fromtimestamp(fp.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%d"),
        }
    return sorted(by_id.values(), key=lambda x: (x["name"].lower(), x["dataset_id"]))


def _normalize_result_row(fp: Path, data: dict[str, Any]) -> dict[str, Any]:
    s = data.get("summary") or {}
    ts = str(data.get("timestamp") or "")
    return {
        "filename": fp.name,
        "dataset_id": str(data.get("dataset_id") or ""),
        "profile": str(data.get("profile") or fp.stem),
        "provider": str(data.get("provider") or "lm_studio"),
        "model_id": str(data.get("model_id") or ""),
        "reasoning_mode": str(data.get("reasoning_mode") or "default"),
        "timestamp": ts,
        "date": _format_date_from_ts(ts),
        "word_count": int(s.get("word_count") or 0),
        "word_det_avg_40": float(s.get("word_det_avg_40") or 0.0),
        "raw_json_rate_pct": float(s.get("raw_json_rate_pct") or 0.0),
        "repaired_json_rate_pct": float(s.get("repaired_json_rate_pct") or 0.0),
        "article_rate_pct": float(s.get("article_rate_pct") or 0.0),
        "purity_rate_pct": float(s.get("purity_rate_pct") or 0.0),
        "word_avg_time_s": float(s.get("word_avg_time_s") or 0.0),
        "passage_det_20": int(s.get("passage_det_20") or 0),
        "passage_glossary_hits": int(s.get("passage_glossary_hits") or 0),
        "passage_glossary_total": int(s.get("passage_glossary_total") or 0),
        "passage_time_s": float(s.get("passage_time_s") or 0.0),
        "avg_tps": float(s.get("avg_tps") or 0.0),
    }


def _build_passage_messages(
    text: str,
    glossary: list[dict[str, str]],
    *,
    source_lang: str,
    target_lang: str,
    traps: list[str] | None = None,
    official: bool = False,
) -> list[dict[str, str]]:
    src_name = resolve_language_name(source_lang)
    tgt_name = resolve_language_name(target_lang)
    if official:
        gloss_block = "\n".join(f"{g['source']} translates to {g['target']}" for g in glossary if g.get("source") and g.get("target"))
        tasks = ["1. Preserve paragraph breaks exactly as in the source text."]
        idx = 2
        for t in (traps or [])[:5]:
            tasks.append(f"{idx}. {t}")
            idx += 1
        tasks.append(f"{idx}. Translate the [Source Text] into {tgt_name}. Note that you must ONLY output the translated result without any additional explanation.")
        parts = []
        if gloss_block:
            parts.append(f"Reference the following translations:\n{gloss_block}")
        parts.append(f"[Source Text]\n{text}")
        parts.append("[Translation Tasks]\n" + "\n".join(tasks))
        return [{"role": "user", "content": "\n\n".join(parts)}]

    rules = [
        "- Preserve paragraph breaks verbatim.",
        "- Clean any PDF line-break hyphens if present.",
    ]
    for t in (traps or [])[:5]:
        rules.append(f"- {t}")
    if glossary:
        gloss_lines = "\n".join(f"- {g['source']} => {g['target']}" for g in glossary if g.get("source") and g.get("target"))
        if gloss_lines:
            rules.append(f"- Follow this mandatory glossary:\n{gloss_lines}")
    rules.append(f"- Output ONLY the {tgt_name} translation.")
    return [
        {
            "role": "system",
            "content": f"You are an expert {src_name}-to-{tgt_name} translator.\nRules:\n" + "\n".join(rules),
        },
        {"role": "user", "content": text},
    ]


class WordExpectedBody(BaseModel):
    lemma: str | None = None
    article: str | None = None
    plural_contains: str | None = None


class WordItemBody(BaseModel):
    id: str | None = None
    term: str = Field(..., min_length=1, max_length=200)
    tier: str = Field(default="B2", max_length=16)
    category: str = Field(default="custom", max_length=64)
    context: str | None = None
    reason: str | None = None
    expected: WordExpectedBody = Field(default_factory=WordExpectedBody)


class GlossaryPairBody(BaseModel):
    source: str = Field(..., min_length=1, max_length=200)
    target: str = Field(..., min_length=1, max_length=300)


class PassageBody(BaseModel):
    id: str = "p01"
    source: str = ""
    text: str = ""
    glossary: list[GlossaryPairBody] = Field(default_factory=list)
    traps: list[str] = Field(default_factory=list)


class DatasetSaveBody(BaseModel):
    dataset_id: str = Field(..., min_length=2, max_length=64)
    name: str | None = Field(default=None, max_length=120)
    version: str = Field(default="1.0.0", max_length=24)
    source_lang: str = Field(..., min_length=2, max_length=12)
    target_lang: str = Field(..., min_length=2, max_length=12)
    description: str = ""
    words: list[WordItemBody] = Field(default_factory=list)
    passage: PassageBody = Field(default_factory=PassageBody)


class RunBenchmarkBody(BaseModel):
    dataset_id: str = Field(..., min_length=2, max_length=64)
    provider_id: str = Field(..., min_length=2, max_length=64)
    model_id: str = Field(..., min_length=1, max_length=160)
    reasoning_mode: Literal["default", "no_think", "think", "official"] = "default"
    delay_s: float = Field(default=0.0, ge=0.0, le=30.0)


@router.get("/datasets", dependencies=[Depends(require_auth("read"))])
async def list_datasets() -> dict[str, Any]:
    return {"items": _list_all_datasets()}


@router.get("/datasets/{dataset_id}", dependencies=[Depends(require_auth("read"))])
async def get_dataset(dataset_id: str) -> dict[str, Any]:
    path, is_root = _resolve_dataset_path(dataset_id)
    if not path:
        raise HTTPException(status_code=404, detail="Dataset not found")
    data = json.loads(path.read_text(encoding="utf-8"))
    data.setdefault("name", data.get("dataset_id") or dataset_id)
    data["readonly"] = is_root
    return data


@router.post("/datasets", status_code=201, dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def create_dataset(body: DatasetSaveBody) -> dict[str, Any]:
    did = body.dataset_id.strip().lower()
    if not DATASET_ID_RE.match(did):
        raise HTTPException(status_code=400, detail="dataset_id must match ^[a-z0-9][a-z0-9_-]{1,63}$")
    existing, is_root = _resolve_dataset_path(did)
    if existing and is_root:
        raise HTTPException(status_code=409, detail="Cannot overwrite built-in root dataset; use a new dataset_id")
    if existing and not is_root:
        raise HTTPException(status_code=409, detail=f"Dataset '{did}' already exists")
    return _persist_dataset(did, body)


@router.put("/datasets/{dataset_id}", dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def save_dataset(dataset_id: str, body: DatasetSaveBody) -> dict[str, Any]:
    did = dataset_id.strip().lower()
    existing, is_root = _resolve_dataset_path(did)
    if existing and is_root:
        raise HTTPException(status_code=409, detail="Built-in root dataset is read-only; clone it with a new ID")
    return _persist_dataset(did, body)


def _persist_dataset(did: str, body: DatasetSaveBody) -> dict[str, Any]:
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    words_out = []
    for idx, w in enumerate(body.words, 1):
        term = w.term.strip()
        if not term:
            continue
        words_out.append(
            {
                "id": (w.id or f"w{idx:02d}").strip(),
                "term": term,
                "tier": (w.tier or "B2").strip(),
                "category": (w.category or "custom").strip(),
                "context": w.context.strip() if w.context and w.context.strip() else None,
                "reason": w.reason.strip() if w.reason and w.reason.strip() else "",
                "expected": {
                    "lemma": w.expected.lemma.strip() if w.expected.lemma and w.expected.lemma.strip() else None,
                    "article": w.expected.article.strip().lower() if w.expected.article and w.expected.article.strip() else None,
                    "plural_contains": w.expected.plural_contains.strip() if w.expected.plural_contains and w.expected.plural_contains.strip() else None,
                },
            }
        )
    gloss_out = [
        {"source": g.source.strip(), "target": g.target.strip()}
        for g in body.passage.glossary
        if g.source.strip() and g.target.strip()
    ]
    traps_out = [t.strip() for t in body.passage.traps if t and t.strip()]
    payload = {
        "dataset_id": did,
        "name": (body.name or did).strip(),
        "version": body.version.strip() or "1.0.0",
        "source_lang": body.source_lang.strip().lower(),
        "target_lang": body.target_lang.strip().lower(),
        "description": body.description.strip(),
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "words": words_out,
        "passage": {
            "id": (body.passage.id or "p01").strip(),
            "source": body.passage.source.strip(),
            "text": body.passage.text.strip(),
            "glossary": gloss_out,
            "traps": traps_out,
        },
    }
    if not payload["words"] and not payload["passage"]["text"]:
        raise HTTPException(status_code=400, detail="Provide at least one word or a passage text")
    out = DATASETS_DIR / f"{did}.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    payload["readonly"] = False
    return payload


@router.delete("/datasets/{dataset_id}", dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def delete_dataset(dataset_id: str) -> dict[str, Any]:
    path, is_root = _resolve_dataset_path(dataset_id)
    if not path:
        raise HTTPException(status_code=404, detail="Dataset not found")
    if is_root:
        raise HTTPException(status_code=403, detail="Built-in root dataset cannot be deleted")
    path.unlink()
    return {"deleted": True, "dataset_id": dataset_id}


@router.get("/results", dependencies=[Depends(require_auth("read"))])
async def list_results(dataset_id: str | None = Query(default=None)) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    if RESULTS_DIR.exists():
        for fp in sorted(RESULTS_DIR.glob("*.json")):
            try:
                data = json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                continue
            if "summary" not in data:
                continue
            row = _normalize_result_row(fp, data)
            if dataset_id and row["dataset_id"] != dataset_id:
                continue
            items.append(row)
    items.sort(key=lambda r: (r["word_det_avg_40"] + r["passage_det_20"], r["timestamp"]), reverse=True)
    return {"items": items}


@router.get("/results/{filename}", dependencies=[Depends(require_auth("read"))])
async def get_result_detail(filename: str) -> dict[str, Any]:
    if not RESULT_FILE_RE.match(filename):
        raise HTTPException(status_code=400, detail="Invalid result filename")
    fp = (RESULTS_DIR / filename).resolve()
    if not RESULTS_DIR.exists() or fp.parent != RESULTS_DIR.resolve() or not fp.is_file():
        raise HTTPException(status_code=404, detail="Result not found")
    data = json.loads(fp.read_text(encoding="utf-8"))
    data["filename"] = fp.name
    data["date"] = _format_date_from_ts(str(data.get("timestamp") or ""))
    return data


@router.delete("/results/{filename}", dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def delete_result(filename: str) -> dict[str, Any]:
    if not RESULT_FILE_RE.match(filename):
        raise HTTPException(status_code=400, detail="Invalid result filename")
    fp = (RESULTS_DIR / filename).resolve()
    if not RESULTS_DIR.exists() or fp.parent != RESULTS_DIR.resolve() or not fp.is_file():
        raise HTTPException(status_code=404, detail="Result not found")
    fp.unlink()
    rebuild_leaderboard(RESULTS_DIR)
    return {"deleted": True, "filename": filename}


@router.get("/jobs", dependencies=[Depends(require_auth("read"))])
async def list_jobs() -> dict[str, Any]:
    items = sorted(_JOBS.values(), key=lambda j: j.get("started_at", ""), reverse=True)[:15]
    return {"items": items}


@router.post("/jobs/{job_id}/cancel", dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def cancel_job(job_id: str) -> dict[str, Any]:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    task = _JOB_TASKS.get(job_id)
    if task and not task.done():
        task.cancel()
    job["status"] = "cancelled"
    job["message"] = "Cancelled by user"
    return {"ok": True, "job_id": job_id}


async def _call_chat_endpoint(
    client: httpx.AsyncClient,
    *,
    kind: str,
    base_url: str,
    api_key: str,
    model_id: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    reasoning_mode: str,
) -> dict[str, Any]:
    if kind == "gemini":
        sys_parts = [m["content"] for m in messages if m["role"] == "system"]
        contents = [
            {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
            for m in messages
            if m["role"] != "system"
        ]
        gen_cfg: dict[str, Any] = {"temperature": temperature, "maxOutputTokens": max_tokens}
        if reasoning_mode in ("no_think", "default"):
            gen_cfg["thinkingConfig"] = {"thinkingLevel": "MINIMAL"}
        payload: dict[str, Any] = {"contents": contents, "generationConfig": gen_cfg}
        if sys_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(sys_parts)}]}
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent"
        for attempt in range(4):
            t0 = time.perf_counter()
            resp = await client.post(url, headers={"x-goog-api-key": api_key}, json=payload)
            wall_s = time.perf_counter() - t0
            if resp.status_code == 400 and "thinkingLevel" in resp.text and "thinkingConfig" in gen_cfg:
                gen_cfg.pop("thinkingConfig", None)
                continue
            if resp.status_code in (429, 500, 502, 503) and attempt < 3:
                await asyncio.sleep(10 * (attempt + 1))
                continue
            resp.raise_for_status()
            data = resp.json()
            parts = (((data.get("candidates") or [{}])[0].get("content")) or {}).get("parts") or []
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            r_chars = sum(len(p.get("text", "")) for p in parts if p.get("thought"))
            usage = data.get("usageMetadata") or {}
            out_toks = int(usage.get("candidatesTokenCount") or 0)
            return {
                "content": text,
                "reasoning_chars": r_chars,
                "tokens_in": int(usage.get("promptTokenCount") or 0),
                "tokens_out": out_toks,
                "wall_time_s": round(wall_s, 3),
                "tps": round(out_toks / wall_s, 1) if wall_s > 0 and out_toks > 0 else 0.0,
            }
        raise RuntimeError("Exceeded retry attempts for Gemini API")

    # OpenAI-compatible (LM Studio / OpenRouter / DeepSeek / etc.)
    msgs = list(messages)
    if reasoning_mode == "official" and any(m["role"] == "system" for m in msgs):
        sys_txt = "\n\n".join(m["content"] for m in msgs if m["role"] == "system")
        others = [m for m in msgs if m["role"] != "system"]
        if others and others[0]["role"] == "user":
            others[0] = {"role": "user", "content": f"{sys_txt}\n\n{others[0]['content']}"}
        else:
            others.insert(0, {"role": "user", "content": sys_txt})
        msgs = others

    payload = {
        "model": model_id,
        "messages": msgs,
        "temperature": 0.7 if reasoning_mode == "official" else temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if reasoning_mode == "no_think":
        payload["reasoning_effort"] = "none"
    elif reasoning_mode == "official":
        payload["top_p"] = 0.6
        payload["top_k"] = 20
        payload["repetition_penalty"] = 1.05

    headers: dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    t0 = time.perf_counter()
    resp = await client.post(url, headers=headers, json=payload)
    wall_s = time.perf_counter() - t0
    resp.raise_for_status()
    data = resp.json()
    msg = ((data.get("choices") or [{}])[0].get("message")) or {}
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or "")
    usage = data.get("usage") or {}
    out_toks = int(usage.get("completion_tokens") or 0)
    return {
        "content": content,
        "reasoning_chars": len(reasoning),
        "tokens_in": int(usage.get("prompt_tokens") or 0),
        "tokens_out": out_toks,
        "wall_time_s": round(wall_s, 3),
        "tps": round(out_toks / wall_s, 1) if wall_s > 0 and out_toks > 0 else 0.0,
    }


async def _run_job(job_id: str, body: RunBenchmarkBody, dataset: dict[str, Any], cfg: Any) -> None:
    job = _JOBS[job_id]
    job["status"] = "running"
    src_lang = str(dataset.get("source_lang") or "de").lower()
    tgt_lang = str(dataset.get("target_lang") or "uk").lower()
    words = dataset.get("words") or []
    passage = dataset.get("passage") or {}
    has_passage = bool(str(passage.get("text") or "").strip())
    total_steps = len(words) + (1 if has_passage else 0)
    job["total"] = total_steps
    api_key = cfg.resolve_api_key()
    base_url = (cfg.base_url or config.LM_STUDIO_BASE_URL).rstrip("/")
    profile = f"{cfg.kind}:{body.model_id}" if cfg.kind != "lm_studio" else body.model_id
    if body.reasoning_mode != "default":
        profile = f"{profile}@{body.reasoning_mode}"

    word_results: list[dict[str, Any]] = []
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(connect=10.0, read=240.0, write=30.0, pool=10.0)) as client:
            for idx, item in enumerate(words, 1):
                if idx > 1 and body.delay_s > 0:
                    await asyncio.sleep(body.delay_s)
                job["completed"] = idx - 1
                job["message"] = f"[{idx}/{len(words)}] {item['term']}"
                req = TranslateRequest(
                    text=item["term"],
                    source_lang=src_lang,
                    target_lang=tgt_lang,
                    context=item.get("context"),
                    include_morphology=True,
                )
                msgs = [{"role": m.role, "content": m.content} for m in build_translate_messages(req)]
                resp = await _call_chat_endpoint(
                    client,
                    kind=cfg.kind,
                    base_url=base_url,
                    api_key=api_key,
                    model_id=body.model_id,
                    messages=msgs,
                    temperature=0.0,
                    max_tokens=2048 if body.reasoning_mode == "think" else 768,
                    reasoning_mode=body.reasoning_mode,
                )
                scored = score_word_deterministic(
                    resp["content"],
                    item.get("expected") or {},
                    source_lang=src_lang,
                    target_lang=tgt_lang,
                    source_term=item["term"],
                )
                word_results.append({**item, "response": resp, "score": scored})

            p_resp: dict[str, Any] = {"content": "", "reasoning_chars": 0, "tokens_in": 0, "tokens_out": 0, "wall_time_s": 0.0, "tps": 0.0}
            p_clean = ""
            p_score: dict[str, Any] = {"paragraph_count": 0, "paragraph_ok": True, "hyphen_clean_ok": True, "glossary_hits": 0, "glossary_total": 0, "glossary_details": [], "det_score_20": 0}
            if has_passage:
                if words and body.delay_s > 0:
                    await asyncio.sleep(body.delay_s)
                job["completed"] = len(words)
                job["message"] = "Translating passage..."
                p_msgs = _build_passage_messages(
                    passage["text"],
                    passage.get("glossary") or [],
                    source_lang=src_lang,
                    target_lang=tgt_lang,
                    traps=passage.get("traps") or [],
                    official=(body.reasoning_mode == "official"),
                )
                p_resp = await _call_chat_endpoint(
                    client,
                    kind=cfg.kind,
                    base_url=base_url,
                    api_key=api_key,
                    model_id=body.model_id,
                    messages=p_msgs,
                    temperature=0.2,
                    max_tokens=6144 if body.reasoning_mode == "think" else 4096,
                    reasoning_mode=body.reasoning_mode,
                )
                p_clean = strip_thought_blocks(p_resp["content"])
                exp_paras = len([p for p in re.split(r"\n\s*\n", passage["text"].strip()) if p.strip()])
                p_score = score_passage_deterministic(p_clean, passage.get("glossary") or [], expected_paragraphs=max(1, exp_paras))

        n = len(word_results)
        summary = {
            "word_count": n,
            "word_det_avg_40": round(sum(w["score"]["det_score_40"] for w in word_results) / n, 2) if n else 0.0,
            "raw_json_rate_pct": round(100 * sum(1 for w in word_results if w["score"]["raw_json_ok"]) / n, 1) if n else 0.0,
            "repaired_json_rate_pct": round(100 * sum(1 for w in word_results if w["score"]["repaired_json_ok"]) / n, 1) if n else 0.0,
            "article_rate_pct": round(100 * sum(1 for w in word_results if w["score"]["article_ok"]) / n, 1) if n else 0.0,
            "purity_rate_pct": round(100 * sum(1 for w in word_results if w["score"]["target_lang_purity"]) / n, 1) if n else 0.0,
            "word_avg_time_s": round(sum(w["response"]["wall_time_s"] for w in word_results) / n, 2) if n else 0.0,
            "passage_det_20": p_score["det_score_20"],
            "passage_glossary_hits": p_score["glossary_hits"],
            "passage_glossary_total": p_score["glossary_total"],
            "passage_time_s": p_resp["wall_time_s"],
            "avg_tps": round(
                (sum(w["response"]["tps"] for w in word_results) + (p_resp["tps"] if has_passage else 0.0))
                / max(1, n + (1 if has_passage else 0)),
                1,
            ),
        }

        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%SZ")
        out_file = RESULTS_DIR / f"{ts}_{_safe_name(profile)}.json"
        out_file.write_text(
            json.dumps(
                {
                    "dataset_id": dataset.get("dataset_id") or body.dataset_id,
                    "dataset_version": dataset.get("version") or "1.0.0",
                    "profile": profile,
                    "provider": cfg.kind,
                    "model_id": body.model_id,
                    "reasoning_mode": body.reasoning_mode,
                    "timestamp": ts,
                    "summary": summary,
                    "words": word_results,
                    "passage": {
                        "id": passage.get("id") or "p01",
                        "source": passage.get("source") or "",
                        "response": p_resp,
                        "translated_text": p_clean,
                        "score": p_score,
                    },
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        rebuild_leaderboard(RESULTS_DIR)
        job["completed"] = total_steps
        job["status"] = "done"
        job["result_file"] = out_file.name
        job["message"] = f"Saved {out_file.name}"
    except asyncio.CancelledError:
        job["status"] = "cancelled"
        job["message"] = "Cancelled"
        raise
    except Exception as exc:
        job["status"] = "error"
        job["error"] = str(exc)
        job["message"] = str(exc)


@router.post("/run", status_code=202, dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def start_benchmark_run(body: RunBenchmarkBody) -> dict[str, Any]:
    path, _ = _resolve_dataset_path(body.dataset_id)
    if not path:
        raise HTTPException(status_code=404, detail="Dataset not found")
    dataset = json.loads(path.read_text(encoding="utf-8"))

    prov = await provider_registry.get_provider(body.provider_id)
    if not prov:
        raise HTTPException(status_code=404, detail=f"Provider '{body.provider_id}' not found")
    if prov.cfg.kind not in ("lm_studio", "gemini", "openai_compat"):
        raise HTTPException(status_code=400, detail=f"Provider kind '{prov.cfg.kind}' does not support benchmark runs")

    job_id = uuid.uuid4().hex[:12]
    _JOBS[job_id] = {
        "job_id": job_id,
        "dataset_id": body.dataset_id,
        "provider_id": body.provider_id,
        "model_id": body.model_id,
        "reasoning_mode": body.reasoning_mode,
        "status": "queued",
        "completed": 0,
        "total": len(dataset.get("words") or []) + (1 if str((dataset.get("passage") or {}).get("text") or "").strip() else 0),
        "message": "Queued",
        "result_file": None,
        "error": None,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    task = asyncio.create_task(_run_job(job_id, body, dataset, prov.cfg))
    _JOB_TASKS[job_id] = task
    return _JOBS[job_id]
