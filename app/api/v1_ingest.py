from __future__ import annotations

import asyncio
import hashlib
import json
import re
import shutil
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Body, Depends, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response

from app import config
from app.core.auth import require_auth
from app.db import get_app_setting, get_db
from app.ingestion.magazine_parser import parse_magazine_pdf
from app.ingestion.parsers import chunk_blocks, extract_pdf_regions, parse_text_or_md, serialize_meta
from app.pipeline.worker import resolve_step_descriptor, worker_manager

# Mounted at /v1/ingest AND /api/internal for zero-downtime BookOrbit migration
router = APIRouter(tags=["Ingest & Connectors"])

_REF_RE = re.compile(r"^[a-zA-Z0-9:_-]{1,120}$")


def _source_pdf_path(external_ref: str) -> Path:
    if not _REF_RE.match(external_ref):
        raise HTTPException(status_code=400, detail="Invalid external_ref")
    safe_name = hashlib.sha256(external_ref.encode("utf-8")).hexdigest() + ".pdf"
    return config.SOURCE_PDF_DIR / safe_name


async def _get_or_create_issue_project(
    external_ref: str | None,
    title: str,
    source_lang: str,
    target_lang: str,
    genre: str,
    model_profile: str,
) -> int:
    async with get_db() as db:
        if external_ref:
            cur = await db.execute("SELECT id FROM projects WHERE external_ref = ?", (external_ref,))
            row = await cur.fetchone()
            if row:
                return int(row["id"])
        cur = await db.execute(
            """
            INSERT INTO projects (title, source_type, source_lang, target_lang, genre, model_profile, status, external_ref)
            VALUES (?, 'bookorbit_pdf', ?, ?, ?, ?, 'draft', ?)
            """,
            (title, source_lang, target_lang, genre, model_profile, external_ref),
        )
        project_id = int(cur.lastrowid)
        await db.commit()
        return project_id


async def _append_article_chapter(
    project_id: int,
    chapter_title: str,
    chunks: list[Any],
    fingerprint: str,
) -> tuple[int | None, bool]:
    async with get_db() as db:
        dup = await db.execute(
            "SELECT id FROM chapters WHERE project_id = ? AND source_fingerprint = ?",
            (project_id, fingerprint),
        )
        existing = await dup.fetchone()
        if existing:
            return int(existing["id"]), False

        idx_cur = await db.execute("SELECT COALESCE(MAX(idx), -1) + 1 AS next_idx FROM chapters WHERE project_id = ?", (project_id,))
        next_idx = int((await idx_cur.fetchone())["next_idx"])
        ch_cur = await db.execute(
            "INSERT INTO chapters (project_id, idx, title_orig, source_fingerprint, status) VALUES (?, ?, ?, ?, 'pending')",
            (project_id, next_idx, chapter_title, fingerprint),
        )
        chapter_id = int(ch_cur.lastrowid)
        for ck in chunks:
            await db.execute(
                "INSERT INTO chunks (project_id, chapter_id, idx, source_text, structure_meta_json) VALUES (?, ?, ?, ?, ?)",
                (project_id, chapter_id, ck.idx, ck.source_text, serialize_meta(ck.structure_meta)),
            )
        await db.execute(
            "UPDATE projects SET status = CASE WHEN status = 'completed' THEN 'paused' ELSE status END, updated_at = datetime('now') WHERE id = ?",
            (project_id,),
        )
        await db.commit()
        return chapter_id, True


@router.post("/projects/{external_ref}/source-pdf", dependencies=[Depends(require_auth("ingest", protected_in_split=True))])
async def upload_source_pdf(external_ref: str, file: UploadFile = File(...)) -> dict[str, Any]:
    config.SOURCE_PDF_DIR.mkdir(parents=True, exist_ok=True)
    dest = _source_pdf_path(external_ref)
    total = 0
    header = b""
    tmp_path = dest.with_suffix(f".{uuid.uuid4().hex}.tmp")
    try:
        with tmp_path.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                if not header:
                    header = chunk[:8]
                    if not header.startswith(b"%PDF-"):
                        raise HTTPException(status_code=400, detail="Invalid PDF magic bytes")
                total += len(chunk)
                if total > config.MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="PDF exceeds MAX_UPLOAD_BYTES")
                out.write(chunk)
        if total == 0:
            raise HTTPException(status_code=400, detail="Empty PDF file")
        tmp_path.replace(dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return {"ok": True, "external_ref": external_ref, "bytes": total}


@router.post("/pdf-clips", dependencies=[Depends(require_auth("ingest", protected_in_split=True))])
async def ingest_pdf_clips(payload: dict[str, Any] = Body(...)) -> Response:
    external_ref = str(payload.get("external_ref") or "").strip()
    if not external_ref:
        raise HTTPException(status_code=400, detail="external_ref is required")
    pdf_path = _source_pdf_path(external_ref)
    if not pdf_path.is_file():
        return JSONResponse(status_code=409, content={"code": "SOURCE_PDF_REQUIRED", "external_ref": external_ref})

    articles = payload.get("articles") or []
    if not isinstance(articles, list) or not articles:
        raise HTTPException(status_code=400, detail="articles list is required")

    separate = bool(payload.get("separate_project", False))
    issue_title = str(payload.get("issue_title") or "BookOrbit PDF").strip()[:160]
    source_lang = str(payload.get("source_lang") or "de").strip()
    target_lang = str(payload.get("target_lang") or "uk").strip()
    genre = str(payload.get("genre") or "journalism").strip()
    raw_profile = str(payload.get("model_profile") or "").strip()
    model_profile = raw_profile or await get_app_setting("default_model_profile", "default")
    auto_start = bool(payload.get("auto_start", False))

    extracted_articles: list[tuple[str, list[Any], str]] = []
    skipped_empty = 0
    for idx, art in enumerate(articles):
        regions = art.get("regions") or []
        try:
            detected_title, blocks = await asyncio.to_thread(extract_pdf_regions, pdf_path, regions)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not blocks:
            skipped_empty += 1
            continue
        ch_title = str(art.get("title") or detected_title or f"Стаття #{idx + 1}").strip()[:160]
        chunks = chunk_blocks(blocks)
        fp = hashlib.sha256(json.dumps(regions, sort_keys=True).encode("utf-8")).hexdigest()
        extracted_articles.append((ch_title, chunks, fp))

    project_id = await _get_or_create_issue_project(
        None if separate else external_ref,
        issue_title,
        source_lang,
        target_lang,
        genre,
        model_profile,
    )

    added_ids: list[int] = []
    for ch_title, chunks, fp in extracted_articles:
        ch_id, created = await _append_article_chapter(project_id, ch_title, chunks, fp)
        if created and ch_id is not None:
            added_ids.append(ch_id)

    if auto_start and added_ids:
        worker_manager.start(project_id, auto_pass1=True, pass1_chapter_ids=added_ids)

    return JSONResponse(
        {
            "ok": True,
            "project_id": project_id,
            "chapters_added": len(added_ids),
            "skipped_empty": skipped_empty,
            "started": bool(auto_start and added_ids),
        }
    )


@router.post("/text-clips", dependencies=[Depends(require_auth("ingest", protected_in_split=True))])
async def ingest_text_clips(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    text = str(payload.get("text") or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="text is required")

    external_ref = str(payload.get("external_ref") or "").strip() or None
    separate = bool(payload.get("separate_project", False))
    issue_title = str(payload.get("issue_title") or "BookOrbit Clip").strip()[:160]
    ch_title = str(payload.get("title") or text.splitlines()[0][:80] or "Фрагмент").strip()[:160]
    source_lang = str(payload.get("source_lang") or "de").strip()
    target_lang = str(payload.get("target_lang") or "uk").strip()
    genre = str(payload.get("genre") or "journalism").strip()
    raw_profile = str(payload.get("model_profile") or "").strip()
    model_profile = raw_profile or await get_app_setting("default_model_profile", "default")
    auto_start = bool(payload.get("auto_start", False))

    doc = await asyncio.to_thread(parse_text_or_md, text, ch_title)
    chunks = [ck for ch in doc.chapters for ck in ch.chunks]
    if not chunks:
        raise HTTPException(status_code=400, detail="No readable text")

    project_id = await _get_or_create_issue_project(
        None if separate else external_ref,
        issue_title,
        source_lang,
        target_lang,
        genre,
        model_profile,
    )
    fp = hashlib.sha256(text.encode("utf-8")).hexdigest()
    ch_id, created = await _append_article_chapter(project_id, ch_title, chunks, fp)
    if auto_start and created and ch_id is not None:
        worker_manager.start(project_id, auto_pass1=True, pass1_chapter_ids=[ch_id])
    return {"ok": True, "project_id": project_id, "chapter_id": ch_id, "created": created}


@router.post("/projects/{external_ref}/ingest-magazine", dependencies=[Depends(require_auth("ingest", protected_in_split=True))])
async def ingest_magazine(external_ref: str, payload: dict[str, Any] = Body(...)) -> Response:
    pdf_path = _source_pdf_path(external_ref)
    if not pdf_path.is_file():
        return JSONResponse(status_code=409, content={"code": "SOURCE_PDF_REQUIRED", "external_ref": external_ref})

    pdf_mode = str(payload.get("pdf_mode") or "magazine_book").strip()
    if pdf_mode not in ("magazine_book", "magazine_multi"):
        raise HTTPException(status_code=400, detail="Invalid pdf_mode")
    page_range = str(payload.get("page_range") or "").strip() or None
    title = str(payload.get("title") or payload.get("issue_title") or "BookOrbit Magazine").strip()[:160]
    source_lang = str(payload.get("source_lang") or "en").strip().lower() or "en"
    target_lang = str(payload.get("target_lang") or "uk").strip().lower() or "uk"
    genre = str(payload.get("genre") or "nonfiction").strip() or "nonfiction"
    raw_profile = str(payload.get("model_profile") or "").strip()
    model_profile = raw_profile or await get_app_setting("default_model_profile", "default")
    desc2 = await resolve_step_descriptor(model_profile, "pass2")
    target_chars = 2400 if not desc2.get("is_local_gpu") else config.CHUNK_TARGET_CHARS
    auto_start = bool(payload.get("auto_start", False))

    tmp_assets_dir = config.ASSETS_DIR / f".tmp_{uuid.uuid4().hex}"
    try:
        parsed = await asyncio.to_thread(
            parse_magazine_pdf,
            pdf_path,
            title,
            mode=pdf_mode,
            target_chars=target_chars,
            page_range=page_range,
            assets_dir=tmp_assets_dir,
        )
    except ValueError as exc:
        shutil.rmtree(tmp_assets_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception:
        shutil.rmtree(tmp_assets_dir, ignore_errors=True)
        raise

    if not parsed.chapters:
        shutil.rmtree(tmp_assets_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=parsed.warning or "No readable chapters extracted")

    try:
        async with get_db() as db:
            cur = await db.execute(
                """
                INSERT INTO projects (title, author, source_type, source_lang, target_lang, genre, model_profile, source_file_path, meta_json, warning_message)
                VALUES (?, ?, 'pdf_magazine', ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    parsed.title,
                    parsed.author,
                    source_lang,
                    target_lang,
                    genre,
                    model_profile,
                    str(pdf_path),
                    serialize_meta(parsed.meta) if parsed.meta else None,
                    parsed.warning,
                ),
            )
            project_id = int(cur.lastrowid)
            for ch in parsed.chapters:
                ch_enabled = 0 if (ch.meta and ch.meta.get("auto_disable")) else 1
                ch_cur = await db.execute(
                    "INSERT INTO chapters (project_id, idx, title_orig, enabled, meta_json) VALUES (?, ?, ?, ?, ?)",
                    (project_id, ch.idx, ch.title, ch_enabled, serialize_meta(ch.meta) if ch.meta else None),
                )
                chapter_id = int(ch_cur.lastrowid)
                for ck in ch.chunks:
                    await db.execute(
                        "INSERT INTO chunks (project_id, chapter_id, idx, source_text, structure_meta_json) VALUES (?, ?, ?, ?, ?)",
                        (project_id, chapter_id, ck.idx, ck.source_text, serialize_meta(ck.structure_meta)),
                    )
            await db.commit()
    except Exception:
        shutil.rmtree(tmp_assets_dir, ignore_errors=True)
        raise

    dest_assets = config.ASSETS_DIR / f"project_{project_id}"
    if any(tmp_assets_dir.iterdir()):
        if dest_assets.exists():
            shutil.rmtree(dest_assets, ignore_errors=True)
        tmp_assets_dir.replace(dest_assets)
    else:
        shutil.rmtree(tmp_assets_dir, ignore_errors=True)

    if auto_start:
        worker_manager.start(project_id, auto_pass1=True)

    return JSONResponse(
        {
            "ok": True,
            "project_id": project_id,
            "title": parsed.title,
            "chapters": len(parsed.chapters),
            "warning": parsed.warning,
        }
    )
