from __future__ import annotations

import asyncio
import json
import re
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field

from app import config
from app.core.auth import require_auth
from app.db import get_app_setting, set_app_setting
from app.dictionaries.batch_builder import (
    list_batch_jobs,
    pause_batch_job,
    resume_batch_job,
    start_batch_job,
)
from app.dictionaries.compound import split_compound
from app.dictionaries.importers import (
    discover_kaikki_sources_sync,
    get_import_job,
    import_kaikki_file_sync,
    import_stardict_archive_sync,
    import_tsv_text_sync,
    list_import_jobs,
    resolve_kaikki_download,
    start_kaikki_url_import_job,
)
from app.dictionaries.personal import (
    delete_dict_entry,
    export_source_tsv,
    import_json_cards,
    list_dict_entries,
    update_dict_entry,
)
from app.dictionaries.store import (
    delete_dictionary_source,
    get_dictionary_stats,
    list_dictionary_sources,
    lookup_word,
)
from app.providers.base import SUPPORTED_LANGUAGES

router = APIRouter(prefix="/v1/dictionaries", tags=["Dictionaries"])

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,63}$")


class KaikkiImportBody(BaseModel):
    source_lang: str = Field(..., min_length=2, max_length=12)
    target_lang: str = Field(..., min_length=2, max_length=12)
    url: str | None = Field(default=None, max_length=1000)
    name: str | None = Field(default=None, max_length=120)
    source_id: str | None = Field(default=None, max_length=64)


class DictSettingsBody(BaseModel):
    auto_collect: bool | None = None
    allow_mt_bare: bool | None = None


class DictEntryPatchBody(BaseModel):
    lemma: str | None = Field(default=None, min_length=1, max_length=120)
    translation: str | None = Field(default=None, min_length=1, max_length=300)
    translations: list[str] | None = None
    pos: str | None = Field(default=None, max_length=40)
    article: str | None = Field(default=None, max_length=16)
    plural: str | None = Field(default=None, max_length=80)
    grammar_note: str | None = Field(default=None, max_length=240)
    explanation: str | None = Field(default=None, max_length=400)


class CardsImportBody(BaseModel):
    source_lang: str = Field(default="de", min_length=2, max_length=12)
    target_lang: str = Field(default="uk", min_length=2, max_length=12)
    source_id: str | None = Field(default=None, max_length=64)
    source_name: str | None = Field(default=None, max_length=120)
    cards: list[dict[str, Any]] = Field(..., min_length=1, max_length=20000)


@router.get("", dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def get_dictionaries(refresh: bool = Query(default=False)) -> dict[str, Any]:
    sources = await list_dictionary_sources()
    available_kaikki = await asyncio.to_thread(discover_kaikki_sources_sync, force_refresh=refresh)
    auto_collect = (await get_app_setting("personal_dict.auto_collect", "1")) == "1"
    allow_mt_bare = (await get_app_setting("personal_dict.allow_mt_bare", "1")) == "1"
    return {
        "sources": sources,
        "stats": await get_dictionary_stats(),
        "languages": SUPPORTED_LANGUAGES,
        "kaikki_available_codes": sorted(available_kaikki.keys()),
        "jobs": list_import_jobs(),
        "batch_jobs": await list_batch_jobs(),
        "settings": {"auto_collect": auto_collect, "allow_mt_bare": allow_mt_bare},
    }


@router.put("/settings", dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def update_dictionary_settings(body: DictSettingsBody) -> dict[str, bool]:
    if body.auto_collect is not None:
        await set_app_setting("personal_dict.auto_collect", "1" if body.auto_collect else "0")
    if body.allow_mt_bare is not None:
        await set_app_setting("personal_dict.allow_mt_bare", "1" if body.allow_mt_bare else "0")
    return {
        "auto_collect": (await get_app_setting("personal_dict.auto_collect", "1")) == "1",
        "allow_mt_bare": (await get_app_setting("personal_dict.allow_mt_bare", "1")) == "1",
    }


@router.get("/lookup", dependencies=[Depends(require_auth("translate"))])
async def dictionary_lookup(
    text: str = Query(..., min_length=1, max_length=120),
    from_lang: str = Query(..., alias="from", min_length=2, max_length=16),
    to: str = Query(..., min_length=2, max_length=16),
    compound_fallback: bool = Query(default=False),
) -> dict[str, Any]:
    res = await lookup_word(text, from_lang, to)
    if not res and compound_fallback:
        res = await split_compound(text, from_lang, to)
    return {"found": res is not None, "result": res}


@router.get("/entries", dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def browse_entries(
    source_id: str | None = Query(default=None),
    q: str = Query(default=""),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=40, ge=1, le=200),
) -> dict[str, Any]:
    return await list_dict_entries(source_id=source_id, q=q, offset=offset, limit=limit)


@router.patch("/entries/{entry_id}", dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def edit_entry(entry_id: int, body: DictEntryPatchBody) -> dict[str, Any]:
    patch = body.model_dump(exclude_unset=True)
    if not patch:
        raise HTTPException(status_code=400, detail="No fields to update")
    ok = await update_dict_entry(entry_id, patch)
    if not ok:
        raise HTTPException(status_code=404, detail="Dictionary entry not found")
    return {"ok": True, "id": entry_id}


@router.delete("/entries/{entry_id}", dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def remove_entry(entry_id: int) -> dict[str, Any]:
    ok = await delete_dict_entry(entry_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Dictionary entry not found")
    return {"deleted": True, "id": entry_id}


@router.get("/{source_id}/export", dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def export_dictionary_tsv(source_id: str) -> Response:
    tsv_data = await export_source_tsv(source_id)
    safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", source_id).strip("_") or "dictionary"
    return Response(
        content=tsv_data.encode("utf-8"),
        media_type="text/tab-separated-values; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}.tsv"'},
    )


@router.get("/jobs/{job_id}", dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def get_job_status(job_id: str) -> dict[str, Any]:
    job = get_import_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Import job not found")
    return job


@router.post("/import/kaikki", dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def import_kaikki_pair(body: KaikkiImportBody) -> dict[str, Any]:
    try:
        resolved = await asyncio.to_thread(
            resolve_kaikki_download,
            body.source_lang,
            body.target_lang,
            custom_url=body.url,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    sid = (body.source_id or resolved["source_id"]).strip().lower()
    if not _SLUG_RE.match(sid):
        raise HTTPException(status_code=400, detail="source_id must match ^[a-z0-9][a-z0-9_-]{1,63}$")

    prog = start_kaikki_url_import_job(
        url=resolved["url"],
        source_id=sid,
        name=(body.name or resolved["name"]).strip(),
        source_lang=resolved["source_lang"],
        target_lang=resolved["target_lang"],
    )
    return {"started": True, "job": prog.to_dict()}


@router.post("/import/cards", dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def import_cards_json(body: CardsImportBody) -> dict[str, int]:
    res = await import_json_cards(
        cards=body.cards,
        default_source_lang=body.source_lang,
        default_target_lang=body.target_lang,
        source_id=body.source_id,
        source_name=body.source_name,
    )
    return res


@router.post("/import/upload", dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def import_upload(
    file: UploadFile = File(...),
    source_lang: str = Form(...),
    target_lang: str = Form(...),
    name: str = Form(""),
    source_id: str = Form(""),
) -> dict[str, Any]:
    src = source_lang.strip().lower()
    tgt = target_lang.strip().lower()
    if not src or not tgt or src == tgt:
        raise HTTPException(status_code=400, detail="source_lang and target_lang must be distinct language codes")

    filename = Path(file.filename or "dictionary.tsv").name
    lower_fn = filename.lower()
    raw_name = (name or Path(filename).stem).strip()[:120]
    sid = (source_id or "").strip().lower()
    if not sid:
        slug_base = re.sub(r"[^a-z0-9_-]+", "_", raw_name.lower()).strip("_-")[:40] or "dict"
        sid = f"custom_{src}_{tgt}_{slug_base}_{uuid.uuid4().hex[:6]}"
    if not _SLUG_RE.match(sid):
        raise HTTPException(status_code=400, detail="Invalid source_id slug")

    config.DICTIONARIES_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = config.DICTIONARIES_DIR / f".upload_{uuid.uuid4().hex}_{filename}"
    size = 0
    try:
        with tmp_path.open("wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > config.MAX_DICT_DOWNLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Uploaded dictionary exceeds max size limit")
                out.write(chunk)

        if lower_fn.endswith((".zip", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar")):
            counts = await asyncio.to_thread(
                import_stardict_archive_sync,
                tmp_path,
                source_id=sid,
                name=raw_name,
                source_lang=src,
                target_lang=tgt,
            )
        elif lower_fn.endswith((".jsonl", ".jsonl.gz")):
            counts = await asyncio.to_thread(
                import_kaikki_file_sync,
                tmp_path,
                source_id=sid,
                name=raw_name,
                source_lang=src,
                target_lang=tgt,
            )
        elif lower_fn.endswith(".json"):
            parsed = json.loads(tmp_path.read_text(encoding="utf-8", errors="replace"))
            cards = parsed.get("items") or parsed.get("cards") if isinstance(parsed, dict) else parsed
            if not isinstance(cards, list):
                raise ValueError("JSON vocabulary file must be an array of {word, translation, ...} objects")
            counts = await import_json_cards(
                cards=cards,
                default_source_lang=src,
                default_target_lang=tgt,
                source_id=sid if source_id else None,
                source_name=raw_name,
            )
        else:
            raw_text = tmp_path.read_text(encoding="utf-8", errors="replace")
            counts = await asyncio.to_thread(
                import_tsv_text_sync,
                raw_text,
                source_id=sid,
                name=raw_name,
                source_lang=src,
                target_lang=tgt,
            )
        return {"ok": True, "source_id": sid, **counts}
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        tmp_path.unlink(missing_ok=True)


@router.get("/batch", dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def get_batch_jobs() -> dict[str, Any]:
    return {"items": await list_batch_jobs()}


@router.post("/batch", dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def create_batch_job(
    source_lang: str = Form(...),
    target_lang: str = Form(...),
    name: str = Form(""),
    task_tier: str = Form("book_pass2"),
    batch_size: int = Form(20),
    wordlist_text: str = Form(""),
    file: UploadFile | None = File(default=None),
) -> dict[str, Any]:
    raw_wl = wordlist_text or ""
    if file is not None:
        raw_bytes = await file.read(10 * 1024 * 1024)
        raw_wl = raw_bytes.decode("utf-8", errors="replace")
    if not raw_wl.strip():
        raise HTTPException(status_code=400, detail="Provide frequency wordlist file or text")
    res = await start_batch_job(
        raw_wordlist=raw_wl,
        source_lang=source_lang,
        target_lang=target_lang,
        name=name or None,
        batch_size=max(5, min(30, batch_size)),
        task_tier=task_tier,
    )
    return {"started": True, **res}


@router.post("/batch/{job_id}/pause", dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def pause_batch(job_id: str) -> dict[str, Any]:
    return {"ok": pause_batch_job(job_id), "job_id": job_id}


@router.post("/batch/{job_id}/resume", dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def resume_batch(job_id: str) -> dict[str, Any]:
    ok = await resume_batch_job(job_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Batch job not resumable")
    return {"ok": True, "job_id": job_id}


@router.delete("/{source_id}", dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def remove_dictionary(source_id: str) -> dict[str, Any]:
    deleted = await delete_dictionary_source(source_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Dictionary source not found")
    return {"deleted": True, "source_id": source_id}
