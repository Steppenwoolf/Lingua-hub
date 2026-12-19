from __future__ import annotations

import asyncio
import json
import re
import shutil
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import APIRouter, Body, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse

from app import config
from app.core.auth import require_auth
from app.core.router import chain_router
from app.core.security import SecurityError, ensure_within_dir, validate_magic_bytes
from app.db import get_app_setting, get_db, set_app_setting
from app.export.exporter import export_epub, export_html, export_markdown
from app.ingestion.magazine_parser import detect_pdf_mode, parse_magazine_pdf
from app.ingestion.parsers import (
    ParsedDocument,
    parse_epub,
    parse_pdf,
    parse_text_or_md,
    parse_url,
    serialize_meta,
)
from app.pipeline.worker import (
    LlmCallError,
    LlmOfflineError,
    extract_project_glossary,
    pass3_chunk,
    resolve_step_descriptor,
    retranslate_chunk,
    retry_error_chunks,
    worker_manager,
)
from app.providers.registry import provider_registry

# Note: Mounted at /v1 and mirrored at /api for legacy Studio SPA compatibility
router = APIRouter(tags=["Documents & Projects"])

_SAFE_ASSET_NAME_RE = re.compile(r"^[a-zA-Z0-9_.-]{1,120}\.(jpg|jpeg|png|webp)$", re.IGNORECASE)
_ALLOWED_CHUNK_STATUSES = {None, "pending", "pass2_done", "pass3_done", "approved"}


def _content_disposition(title: str, ext: str) -> str:
    clean_title = re.sub(r'[\\/:*?"<>|\r\n]+', " ", (title or "")).strip() or "export"
    safe_ascii = "".join(c if c.isascii() and (c.isalnum() or c in " -_()[]") else "_" for c in clean_title).strip() or "export"
    encoded = quote(f"{clean_title}.{ext}")
    return f"attachment; filename=\"{safe_ascii}.{ext}\"; filename*=UTF-8''{encoded}"


@router.get("/profiles")
async def list_profiles() -> dict[str, Any]:
    default_profile = await get_app_setting("default_model_profile", "default")
    configs = await provider_registry.list_configs(enabled_only=True)
    p1 = (await resolve_step_descriptor("default", "pass1")).get("model") or "auto"
    p2 = (await resolve_step_descriptor("default", "pass2")).get("model") or "auto"
    p3 = (await resolve_step_descriptor("default", "pass3")).get("model") or "auto"
    chain_hint = f"Pass1: {p1} · Pass2: {p2}" if p1 == p3 else f"Pass1: {p1} · Pass2: {p2} · Pass3: {p3}"
    items: list[dict[str, Any]] = [
        {
            "id": "default",
            "label": f"Авто ({chain_hint})",
            "provider": "chain",
            "model": None,
        },
        {
            "id": "fallback_cloud",
            "label": f"Авто + хмарний резерв ({chain_hint})",
            "provider": "chain",
            "model": None,
        },
    ]
    for cfg in configs:
        if cfg.kind in ("lm_studio", "gemini", "openai_compat"):
            items.append(
                {
                    "id": f"provider:{cfg.id}",
                    "label": f"Фіксована: {cfg.name}" + (f" [{cfg.model}]" if cfg.model else ""),
                    "provider": cfg.kind,
                    "model": cfg.model,
                }
            )
    valid_ids = {it["id"] for it in items}
    if default_profile not in valid_ids:
        default_profile = "default"
    return {"default_profile": default_profile, "items": items}


@router.put("/settings/default-profile", dependencies=[Depends(require_auth("admin", protected_in_split=True))])
async def update_default_profile(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    profile = str(payload.get("model_profile") or "").strip()
    if not profile:
        raise HTTPException(status_code=400, detail="model_profile is required")
    await set_app_setting("default_model_profile", profile)
    return {"ok": True, "default_profile": profile}


@router.get("/projects", dependencies=[Depends(require_auth("projects", protected_in_split=True))])
async def list_projects() -> dict[str, Any]:
    async with get_db() as db:
        cursor = await db.execute(
            """
            SELECT p.*,
                   (SELECT COUNT(*) FROM chapters c WHERE c.project_id = p.id) AS chapter_count,
                   (SELECT COUNT(*) FROM chunks ch WHERE ch.project_id = p.id) AS chunk_count,
                   (SELECT COALESCE(SUM(LENGTH(ch.source_text)), 0) FROM chunks ch WHERE ch.project_id = p.id) AS total_chars
            FROM projects p
            ORDER BY p.id DESC
            """
        )
        rows = [dict(r) for r in await cursor.fetchall()]
    return {"items": rows}


@router.post("/projects", dependencies=[Depends(require_auth("projects", protected_in_split=True))])
async def create_project(
    title: str = Form(default=""),
    source_lang: str = Form(default="de"),
    target_lang: str = Form(default="uk"),
    genre: str = Form(default="nonfiction"),
    style_prompt: str = Form(default=""),
    model_profile: str = Form(default=""),
    pdf_mode: str = Form(default="auto"),
    page_range: str = Form(default=""),
    url: str = Form(default=""),
    raw_text: str = Form(default=""),
    file: UploadFile | None = File(default=None),
) -> dict[str, Any]:
    parsed: ParsedDocument | None = None
    source_type = "text"
    saved_path: Path | None = None
    tmp_assets_dir: Path | None = None

    mode_val = (pdf_mode or "auto").strip()
    if mode_val not in ("auto", "standard", "magazine_book", "magazine_multi"):
        raise HTTPException(status_code=400, detail="Invalid pdf_mode")
    page_range_clean = page_range.strip() or None

    resolved_profile = (model_profile or "").strip() or await get_app_setting("default_model_profile", "default")
    desc2 = await resolve_step_descriptor(resolved_profile, "pass2")
    target_chars = 2400 if not desc2.get("is_local_gpu") else config.CHUNK_TARGET_CHARS

    try:
        if file is not None and file.filename:
            ext = Path(file.filename).suffix.lower()
            if ext not in (".epub", ".pdf", ".txt", ".md"):
                raise HTTPException(status_code=400, detail="Unsupported file format. Use .epub, .pdf, .txt, or .md")

            config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            safe_name = f"{uuid.uuid4().hex}{ext}"
            saved_path = config.UPLOAD_DIR / safe_name
            total = 0
            header = b""
            with saved_path.open("wb") as out:
                while chunk := await file.read(1024 * 1024):
                    if not header:
                        header = chunk[:8]
                        validate_magic_bytes(header, ext)
                    total += len(chunk)
                    if total > config.MAX_UPLOAD_BYTES:
                        raise HTTPException(status_code=413, detail="File exceeds maximum upload limit")
                    out.write(chunk)

            fallback_title = title.strip() or Path(file.filename).stem
            if ext == ".epub":
                source_type = "epub"
                parsed = await asyncio.to_thread(parse_epub, saved_path, fallback_title, target_chars)
            elif ext == ".pdf":
                effective_mode = await asyncio.to_thread(detect_pdf_mode, saved_path) if mode_val == "auto" else mode_val
                if effective_mode in ("magazine_book", "magazine_multi"):
                    source_type = "pdf_magazine"
                    tmp_assets_dir = config.ASSETS_DIR / f".tmp_{uuid.uuid4().hex}"
                    parsed = await asyncio.to_thread(
                        parse_magazine_pdf,
                        saved_path,
                        fallback_title,
                        mode=effective_mode,
                        target_chars=target_chars,
                        page_range=page_range_clean,
                        assets_dir=tmp_assets_dir,
                    )
                else:
                    source_type = "pdf"
                    parsed = await asyncio.to_thread(parse_pdf, saved_path, fallback_title, target_chars, page_range_clean)
            else:
                source_type = "text"
                raw_bytes = saved_path.read_bytes()
                parsed = await asyncio.to_thread(parse_text_or_md, raw_bytes.decode("utf-8", errors="replace"), fallback_title, target_chars)

        elif url.strip():
            source_type = "url"
            parsed = await parse_url(url.strip(), target_chars=target_chars)
            if title.strip():
                parsed.title = title.strip()

        elif raw_text.strip():
            source_type = "text"
            parsed = await asyncio.to_thread(parse_text_or_md, raw_text, title.strip() or "Новий переклад", target_chars)
        else:
            raise HTTPException(status_code=400, detail="Provide a file, URL, or raw_text")

    except ValueError as exc:
        if saved_path and saved_path.exists():
            saved_path.unlink(missing_ok=True)
        if tmp_assets_dir and tmp_assets_dir.exists():
            shutil.rmtree(tmp_assets_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except SecurityError as exc:
        if saved_path and saved_path.exists():
            saved_path.unlink(missing_ok=True)
        if tmp_assets_dir and tmp_assets_dir.exists():
            shutil.rmtree(tmp_assets_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except HTTPException:
        if saved_path and saved_path.exists():
            saved_path.unlink(missing_ok=True)
        if tmp_assets_dir and tmp_assets_dir.exists():
            shutil.rmtree(tmp_assets_dir, ignore_errors=True)
        raise
    except Exception as exc:
        if saved_path and saved_path.exists():
            saved_path.unlink(missing_ok=True)
        if tmp_assets_dir and tmp_assets_dir.exists():
            shutil.rmtree(tmp_assets_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"Failed to parse input: {exc}") from exc

    if not parsed or not parsed.chapters:
        if saved_path and saved_path.exists():
            saved_path.unlink(missing_ok=True)
        if tmp_assets_dir and tmp_assets_dir.exists():
            shutil.rmtree(tmp_assets_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=parsed.warning if parsed and parsed.warning else "No readable text found")

    try:
        async with get_db() as db:
            cur = await db.execute(
                """
                INSERT INTO projects (title, author, source_type, source_lang, target_lang, genre, style_prompt, model_profile, source_file_path, meta_json, warning_message)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    parsed.title,
                    parsed.author,
                    source_type,
                    source_lang.strip().lower() or "de",
                    target_lang.strip().lower() or "uk",
                    genre.strip() or "nonfiction",
                    style_prompt.strip() or None,
                    resolved_profile,
                    str(saved_path) if saved_path else None,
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
                        """
                        INSERT INTO chunks (project_id, chapter_id, idx, source_text, structure_meta_json)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (project_id, chapter_id, ck.idx, ck.source_text, serialize_meta(ck.structure_meta)),
                    )

            await db.commit()
    except Exception:
        if tmp_assets_dir and tmp_assets_dir.exists():
            shutil.rmtree(tmp_assets_dir, ignore_errors=True)
        raise

    if tmp_assets_dir and tmp_assets_dir.exists():
        dest_assets = config.ASSETS_DIR / f"project_{project_id}"
        if any(tmp_assets_dir.iterdir()):
            if dest_assets.exists():
                shutil.rmtree(dest_assets, ignore_errors=True)
            tmp_assets_dir.replace(dest_assets)
        else:
            shutil.rmtree(tmp_assets_dir, ignore_errors=True)

    return {"id": project_id, "title": parsed.title, "chapters": len(parsed.chapters), "warning": parsed.warning}


@router.get("/projects/{project_id}", dependencies=[Depends(require_auth("projects", protected_in_split=True))])
async def get_project(project_id: int) -> dict[str, Any]:
    async with get_db() as db:
        cur = await db.execute("SELECT * FROM projects WHERE id = ?", (project_id,))
        row = await cur.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Project not found")
        ch_cur = await db.execute(
            """
            SELECT c.*,
                   (SELECT COUNT(*) FROM chunks ck WHERE ck.chapter_id = c.id) AS chunk_count,
                   (SELECT COUNT(*) FROM chunks ck WHERE ck.chapter_id = c.id AND ck.status IN ('pass2_done', 'pass3_done', 'approved')) AS done_count,
                   (SELECT COUNT(*) FROM chunks ck WHERE ck.chapter_id = c.id AND ck.status = 'error') AS error_count,
                   (SELECT COALESCE(SUM(LENGTH(ck.source_text)), 0) FROM chunks ck WHERE ck.chapter_id = c.id) AS char_count
            FROM chapters c
            WHERE c.project_id = ?
            ORDER BY c.idx
            """,
            (project_id,),
        )
        chapters = [dict(r) for r in await ch_cur.fetchall()]
    return {"project": dict(row), "chapters": chapters}


@router.patch("/chapters/{chapter_id}", dependencies=[Depends(require_auth("projects", protected_in_split=True))])
async def update_chapter(chapter_id: int, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    enabled = payload.get("enabled")
    title_trans = payload.get("title_trans")
    enabled_val = (1 if enabled else 0) if enabled is not None else None
    title_val = str(title_trans).strip()[:160] if title_trans is not None else None
    async with get_db() as db:
        cur = await db.execute(
            """
            UPDATE chapters
            SET enabled = COALESCE(?, enabled),
                title_trans = COALESCE(?, title_trans)
            WHERE id = ?
            """,
            (enabled_val, title_val, chapter_id),
        )
        await db.commit()
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Chapter not found")
    return {"ok": True, "chapter_id": chapter_id}


@router.delete("/chapters/{chapter_id}", dependencies=[Depends(require_auth("projects", protected_in_split=True))])
async def delete_chapter(chapter_id: int) -> dict[str, Any]:
    async with get_db() as db:
        cur = await db.execute("SELECT project_id FROM chapters WHERE id = ?", (chapter_id,))
        row = await cur.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Chapter not found")
        project_id = int(row["project_id"])
    await worker_manager.pause_and_wait(project_id)
    async with get_db() as db:
        await db.execute("DELETE FROM chapters WHERE id = ?", (chapter_id,))
        rem_cur = await db.execute("SELECT id FROM chapters WHERE project_id = ? ORDER BY idx, id", (project_id,))
        rem_rows = await rem_cur.fetchall()
        for new_idx, r in enumerate(rem_rows):
            await db.execute("UPDATE chapters SET idx = ? WHERE id = ?", (new_idx, r["id"]))
        await db.execute("UPDATE projects SET updated_at = datetime('now') WHERE id = ?", (project_id,))
        await db.commit()
    return {"deleted": True, "chapter_id": chapter_id, "project_id": project_id}


@router.post("/projects/{project_id}/chapters/bulk-enable", dependencies=[Depends(require_auth("projects", protected_in_split=True))])
async def bulk_enable_chapters(project_id: int, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    async with get_db() as db:
        cur = await db.execute("SELECT id, meta_json FROM chapters WHERE project_id = ? ORDER BY idx", (project_id,))
        rows = await cur.fetchall()
        if not rows:
            raise HTTPException(status_code=404, detail="Project or chapters not found")

        if payload.get("disable_frontmatter"):
            if len(rows) <= 1:
                return {"updated": 0}
            to_disable: list[int] = []
            for r in rows:
                try:
                    meta = json.loads(r["meta_json"]) if r["meta_json"] else {}
                    if meta.get("is_frontmatter"):
                        to_disable.append(int(r["id"]))
                except Exception:
                    pass
            if len(to_disable) >= len(rows):
                to_disable = to_disable[:-1]
            if to_disable:
                placeholders = ",".join("?" for _ in to_disable)
                await db.execute(f"UPDATE chapters SET enabled = 0 WHERE id IN ({placeholders})", to_disable)
                await db.commit()
            return {"updated": len(to_disable)}

        enabled = 1 if payload.get("enabled", True) else 0
        chapter_ids = payload.get("chapter_ids")
        if isinstance(chapter_ids, list) and chapter_ids:
            ids = [int(x) for x in chapter_ids]
            placeholders = ",".join("?" for _ in ids)
            res = await db.execute(
                f"UPDATE chapters SET enabled = ? WHERE project_id = ? AND id IN ({placeholders})",
                [enabled, project_id, *ids],
            )
        else:
            res = await db.execute("UPDATE chapters SET enabled = ? WHERE project_id = ?", (enabled, project_id))
        await db.commit()
        return {"updated": int(res.rowcount or 0)}


@router.get("/projects/{project_id}/chunks", dependencies=[Depends(require_auth("projects", protected_in_split=True))])
async def get_project_chunks(
    project_id: int,
    chapter_id: int | None = None,
    status: str | None = None,
    offset: int = 0,
    limit: int | None = None,
) -> dict[str, Any]:
    if offset < 0:
        raise HTTPException(status_code=400, detail="offset must be >= 0")
    if limit is not None and (limit < 1 or limit > 500):
        raise HTTPException(status_code=400, detail="limit must be between 1 and 500")

    where_clauses = ["project_id = ?"]
    params: list[Any] = [project_id]
    if chapter_id is not None:
        where_clauses.append("chapter_id = ?")
        params.append(chapter_id)
    if status:
        st = status.strip()
        if st == "qa_flagged":
            where_clauses.append("qa_flags_json IS NOT NULL AND qa_flags_json != '[]'")
        else:
            where_clauses.append("status = ?")
            params.append(st)

    where_sql = " AND ".join(where_clauses)
    order_sql = "idx" if chapter_id is not None else "chapter_id, idx"

    async with get_db() as db:
        cnt_cur = await db.execute(f"SELECT COUNT(*) AS cnt FROM chunks WHERE {where_sql}", params)
        total = int((await cnt_cur.fetchone())["cnt"])
        sql = f"SELECT * FROM chunks WHERE {where_sql} ORDER BY {order_sql}"
        q_params = list(params)
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            q_params.extend([limit, offset])
        elif offset > 0:
            sql += " LIMIT -1 OFFSET ?"
            q_params.append(offset)
        cur = await db.execute(sql, q_params)
        chunks = [dict(r) for r in await cur.fetchall()]
    return {"items": chunks, "total": total}


@router.delete("/projects/{project_id}", dependencies=[Depends(require_auth("projects", protected_in_split=True))])
async def delete_project(project_id: int) -> dict[str, bool]:
    await worker_manager.pause_and_wait(project_id)
    async with get_db() as db:
        cur = await db.execute("SELECT source_file_path, external_ref FROM projects WHERE id = ?", (project_id,))
        row = await cur.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Project not found")
        if row["source_file_path"]:
            src_p = Path(row["source_file_path"])
            if ensure_within_dir(src_p, config.UPLOAD_DIR):
                src_p.unlink(missing_ok=True)
        if row["external_ref"]:
            import hashlib
            safe_name = hashlib.sha256(str(row["external_ref"]).encode("utf-8")).hexdigest() + ".pdf"
            pdf_p = config.SOURCE_PDF_DIR / safe_name
            if ensure_within_dir(pdf_p, config.SOURCE_PDF_DIR):
                pdf_p.unlink(missing_ok=True)
        if config.EXPORTS_DIR.is_dir():
            for exp in config.EXPORTS_DIR.glob(f"project_{project_id}_*.epub"):
                if ensure_within_dir(exp, config.EXPORTS_DIR):
                    exp.unlink(missing_ok=True)
        proj_assets = config.ASSETS_DIR / f"project_{project_id}"
        if ensure_within_dir(proj_assets, config.ASSETS_DIR) and proj_assets.is_dir():
            shutil.rmtree(proj_assets, ignore_errors=True)
        await db.execute("DELETE FROM projects WHERE id = ?", (project_id,))
        await db.commit()
    return {"deleted": True}


@router.get("/projects/{project_id}/assets/{filename}", dependencies=[Depends(require_auth("projects", protected_in_split=True))])
async def get_project_asset(project_id: int, filename: str) -> FileResponse:
    if not _SAFE_ASSET_NAME_RE.match(filename):
        raise HTTPException(status_code=400, detail="Invalid asset filename")
    proj_dir = config.ASSETS_DIR / f"project_{project_id}"
    asset_path = proj_dir / filename
    if not ensure_within_dir(asset_path, config.ASSETS_DIR) or not ensure_within_dir(asset_path, proj_dir):
        raise HTTPException(status_code=400, detail="Unsafe asset path")
    if not asset_path.is_file():
        raise HTTPException(status_code=404, detail="Asset not found")
    return FileResponse(
        asset_path,
        headers={
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "private, max-age=3600",
        },
    )


@router.post("/projects/{project_id}/pass1", dependencies=[Depends(require_auth("projects", protected_in_split=True))])
async def run_pass1(project_id: int, background: bool = True) -> Response:
    if background:
        started = worker_manager.start_pass1(project_id)
        return JSONResponse({"status": "running", "background": True, "already_running": not started}, status_code=202)
    try:
        added = await extract_project_glossary(project_id)
    except LlmOfflineError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LlmCallError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return JSONResponse({"terms_added": added})


@router.post("/projects/{project_id}/retry-errors", dependencies=[Depends(require_auth("projects", protected_in_split=True))])
async def retry_errors(project_id: int) -> dict[str, int]:
    count = await retry_error_chunks(project_id)
    if count > 0:
        worker_manager.start(project_id)
    return {"retried": count}


@router.get("/projects/{project_id}/glossary", dependencies=[Depends(require_auth("projects", protected_in_split=True))])
async def list_glossary(project_id: int) -> dict[str, Any]:
    async with get_db() as db:
        cur = await db.execute("SELECT * FROM glossary_terms WHERE project_id = ? ORDER BY term_orig", (project_id,))
        return {"items": [dict(r) for r in await cur.fetchall()]}


@router.post("/projects/{project_id}/glossary", dependencies=[Depends(require_auth("projects", protected_in_split=True))])
async def upsert_glossary(project_id: int, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    orig = str(payload.get("term_orig", "")).strip()
    trans = str(payload.get("term_trans", "")).strip()
    cat = str(payload.get("category", "term")).strip() or "term"
    locked = 1 if payload.get("locked", True) else 0
    if not orig or not trans:
        raise HTTPException(status_code=400, detail="term_orig and term_trans are required")
    async with get_db() as db:
        await db.execute(
            """
            INSERT INTO glossary_terms (project_id, term_orig, term_trans, category, locked)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(project_id, term_orig) DO UPDATE SET
                term_trans = excluded.term_trans,
                category = excluded.category,
                locked = excluded.locked
            """,
            (project_id, orig, trans, cat, locked),
        )
        await db.commit()
    return {"saved": True}


@router.delete("/glossary/{term_id}", dependencies=[Depends(require_auth("projects", protected_in_split=True))])
async def delete_glossary_term(term_id: int) -> dict[str, bool]:
    async with get_db() as db:
        await db.execute("DELETE FROM glossary_terms WHERE id = ?", (term_id,))
        await db.commit()
    return {"deleted": True}


@router.post("/projects/{project_id}/start", dependencies=[Depends(require_auth("projects", protected_in_split=True))])
async def start_project(project_id: int, force_full_pass3: bool = False) -> dict[str, str]:
    worker_manager.start(project_id, force_full_pass3=force_full_pass3)
    return {"status": "running"}


@router.post("/projects/{project_id}/pause", dependencies=[Depends(require_auth("projects", protected_in_split=True))])
async def pause_project(project_id: int) -> dict[str, str]:
    worker_manager.pause(project_id)
    return {"status": "paused"}


@router.patch("/projects/{project_id}", dependencies=[Depends(require_auth("projects", protected_in_split=True))])
async def update_project_profile(project_id: int, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    model_profile = str(payload.get("model_profile") or "").strip()
    if not model_profile:
        raise HTTPException(status_code=400, detail="model_profile is required")
    async with get_db() as db:
        await db.execute(
            "UPDATE projects SET model_profile = ?, updated_at = datetime('now') WHERE id = ?",
            (model_profile, project_id),
        )
        await db.commit()
    await set_app_setting("default_model_profile", model_profile)
    return {"ok": True, "model_profile": model_profile}


@router.post("/chunks/{chunk_id}/retranslate", dependencies=[Depends(require_auth("projects", protected_in_split=True))])
async def retranslate_single_chunk(chunk_id: int) -> dict[str, Any]:
    try:
        res = await retranslate_chunk(chunk_id)
    except LlmOfflineError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LlmCallError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    if not res.get("ok"):
        raise HTTPException(status_code=404, detail=res.get("detail", "Chunk not found"))
    return res


@router.post("/chunks/{chunk_id}/pass3", dependencies=[Depends(require_auth("projects", protected_in_split=True))])
async def pass3_single_chunk(chunk_id: int) -> dict[str, Any]:
    try:
        res = await pass3_chunk(chunk_id)
    except LlmOfflineError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LlmCallError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    if not res.get("ok"):
        raise HTTPException(status_code=404, detail=res.get("detail", "Chunk not found"))
    return res


@router.patch("/chunks/{chunk_id}", dependencies=[Depends(require_auth("projects", protected_in_split=True))])
async def update_chunk(chunk_id: int, payload: dict[str, Any] = Body(...)) -> dict[str, bool]:
    source_text = payload.get("source_text")
    final_translation = payload.get("final_translation")
    status = payload.get("status", "approved")
    if status not in _ALLOWED_CHUNK_STATUSES:
        raise HTTPException(status_code=400, detail="Invalid chunk status")
    async with get_db() as db:
        cur = await db.execute(
            """
            UPDATE chunks
            SET source_text = COALESCE(?, source_text),
                final_translation = COALESCE(?, final_translation),
                status = COALESCE(?, status),
                error_message = NULL,
                updated_at = datetime('now')
            WHERE id = ?
            """,
            (source_text, final_translation, status, chunk_id),
        )
        await db.commit()
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Chunk not found")
    return {"updated": True}


@router.delete("/chunks/{chunk_id}", dependencies=[Depends(require_auth("projects", protected_in_split=True))])
async def delete_chunk(chunk_id: int) -> dict[str, Any]:
    async with get_db() as db:
        cur = await db.execute("SELECT project_id, chapter_id FROM chunks WHERE id = ?", (chunk_id,))
        row = await cur.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Chunk not found")
        project_id = int(row["project_id"])
        chapter_id = int(row["chapter_id"])
        await db.execute("DELETE FROM chunks WHERE id = ?", (chunk_id,))
        rem_cur = await db.execute("SELECT id FROM chunks WHERE chapter_id = ? ORDER BY idx, id", (chapter_id,))
        rem_rows = await rem_cur.fetchall()
        for new_idx, r in enumerate(rem_rows):
            await db.execute("UPDATE chunks SET idx = ? WHERE id = ?", (new_idx, r["id"]))
        await db.execute("UPDATE projects SET updated_at = datetime('now') WHERE id = ?", (project_id,))
        await db.commit()
    return {"deleted": True, "chunk_id": chunk_id, "chapter_id": chapter_id}


@router.get("/projects/{project_id}/events", dependencies=[Depends(require_auth("projects", protected_in_split=True))])
async def project_events(project_id: int) -> StreamingResponse:
    q = worker_manager.subscribe(project_id)

    async def event_gen():
        try:
            while True:
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=20.0)
                    yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        except asyncio.CancelledError:
            return
        finally:
            worker_manager.unsubscribe(project_id, q)

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/projects/{project_id}/export", dependencies=[Depends(require_auth("projects", protected_in_split=True))])
async def export_project(project_id: int, format: str = "epub") -> Response:
    if format == "md":
        title, content = await export_markdown(project_id)
        return PlainTextResponse(content, headers={"Content-Disposition": _content_disposition(title, "md")})
    if format in ("html", "bilingual_html"):
        title, content = await export_html(project_id, bilingual=(format == "bilingual_html"))
        return Response(content, media_type="text/html", headers={"Content-Disposition": _content_disposition(title, "html")})
    if format in ("epub", "bilingual_epub"):
        title, out_path = await export_epub(project_id, bilingual=(format == "bilingual_epub"))
        dl_title = f"{title} (bilingual)" if format == "bilingual_epub" else title
        return FileResponse(
            out_path,
            media_type="application/epub+zip",
            headers={"Content-Disposition": _content_disposition(dl_title, "epub")},
        )
    raise HTTPException(status_code=400, detail="Unsupported export format")
