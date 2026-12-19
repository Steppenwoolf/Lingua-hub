from __future__ import annotations

import asyncio
import base64
import html
import json
import os
import posixpath
import re
import uuid
import zipfile
from pathlib import Path
from typing import Any

from ebooklib import epub
from fastapi import HTTPException

from app import config
from app.db import get_db
from app.core.security import ensure_within_dir

_ALLOWED_INLINE = ("em", "strong", "sup")
_TOKEN_RE = re.compile(r"(</?(?:em|strong|sup)\b[^>]*>)", re.IGNORECASE)
_ALLOWED_BLOCK_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6", "p", "blockquote", "li"}
_ALLOWED_IMAGE_EXTS = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".webp": "image/webp",
}
_MAX_IMAGE_BYTES = 15 * 1024 * 1024

STUDIO_CSS = """
body { line-height: 1.65; }
.orig { opacity: 0.72; font-size: 0.92em; font-style: italic; border-left: 2px solid currentColor; padding-left: 0.7em; margin-bottom: 0.35em; }
.trans { margin-top: 0; margin-bottom: 1.1em; }
.bi-orig { opacity: 0.72; font-size: 0.92em; font-style: italic; border-left: 2px solid currentColor; padding-left: 0.7em; margin-bottom: 0.5em; }
.bi-trans { margin-bottom: 1.2em; }
figure.illus { text-align: center; margin: 1.2em 0; }
figure.illus img { max-width: 100%; height: auto; border-radius: 6px; }
figure.illus figcaption, .mag-caption { font-size: 0.85em; font-style: italic; opacity: 0.78; margin-top: 0.4em; }
.mag-cover { text-align: center; margin: 0 auto 2rem; }
.mag-cover img { max-height: 460px; max-width: 100%; border-radius: 8px; }
.mag-toc { border: 1px solid rgba(128,128,128,0.3); border-radius: 8px; padding: 1rem 1.2rem; margin: 1.5rem 0 2rem; }
.mag-toc ul { margin: 0.5rem 0 0; padding-left: 1.2rem; }
.mag-section { font-size: 0.78em; text-transform: uppercase; letter-spacing: 0.08em; opacity: 0.65; margin-bottom: 0.2em; }
.mag-kicker { font-size: 0.78em; text-transform: uppercase; letter-spacing: 0.08em; font-weight: 700; opacity: 0.78; margin-bottom: 0.25em; }
.mag-lead { font-size: 1.15em; font-weight: 600; line-height: 1.45; margin-bottom: 1em; opacity: 0.92; }
.mag-pullquote { font-size: 1.18em; font-style: italic; border-left: 3px solid currentColor; padding: 0.4em 0 0.4em 0.9em; margin: 1.2em 0; opacity: 0.9; }
.mag-sidebar { border: 1px solid rgba(128,128,128,0.35); background: rgba(128,128,128,0.08); border-radius: 8px; padding: 0.9em 1.1em; margin: 1em 0; }
.mag-sidebar-title { font-size: 1.05em; font-weight: 700; text-transform: uppercase; letter-spacing: 0.03em; margin: 1.2em 0 0.4em; }
.mag-legend { border: 1px dashed rgba(128,128,128,0.4); border-radius: 6px; padding: 0.75em 1em; margin: 0.4em 0 1.2em; font-size: 0.9em; white-space: pre-line; }
""".strip()

_ROLE_HTML_WRAP: dict[str, tuple[str, str]] = {
    "kicker": ("<div class='mag-kicker'>", "</div>"),
    "lead": ("<div class='mag-lead'>", "</div>"),
    "pullquote": ("<blockquote class='mag-pullquote'>", "</blockquote>"),
    "sidebar_title": ("<div class='mag-sidebar-title'>", "</div>"),
    "sidebar_body": ("<div class='mag-sidebar'>", "</div>"),
    "diagram_legend": ("<aside class='mag-legend'>", "</aside>"),
    "caption": ("<div class='mag-caption'>", "</div>"),
}


def _render_safe_inline_xhtml(text: str) -> str:
    tokens = _TOKEN_RE.split(text or "")
    out: list[str] = []
    stack: list[str] = []
    for tok in tokens:
        if not tok:
            continue
        m = re.fullmatch(r"<(/?)(em|strong|sup)(?:\b[^>]*)?>", tok, re.IGNORECASE)
        if not m:
            out.append(html.escape(tok))
            continue
        closing = bool(m.group(1))
        tag = m.group(2).lower()
        if not closing:
            stack.append(tag)
            out.append(f"<{tag}>")
        else:
            if tag in stack:
                while stack:
                    top = stack.pop()
                    out.append(f"</{top}>")
                    if top == tag:
                        break
    while stack:
        out.append(f"</{stack.pop()}>")
    return "".join(out)


def _split_paras(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n{2,}", (text or "").strip()) if p.strip()]


def _render_para_list(paras: list[str], tags: list[str], cls: str = "", skip_title: str | None = None) -> list[str]:
    out: list[str] = []
    in_ul = False
    use_tags = len(tags) == len(paras)
    class_attr = f" class='{cls}'" if cls else ""

    for idx, para in enumerate(paras):
        tag = tags[idx].lower() if use_tags and tags[idx].lower() in _ALLOWED_BLOCK_TAGS else "p"
        if idx == 0 and tag in ("h1", "h2") and skip_title and para.strip().lower() == skip_title.strip().lower():
            continue
        if tag == "li":
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            out.append(f"<li{class_attr}>{_render_safe_inline_xhtml(para)}</li>")
        else:
            if in_ul:
                out.append("</ul>")
                in_ul = False
            out.append(f"<{tag}{class_attr}>{_render_safe_inline_xhtml(para)}</{tag}>")

    if in_ul:
        out.append("</ul>")
    return out


def _render_chunk_blocks(
    source_text: str,
    translated_text: str,
    structure_meta: dict[str, Any] | None,
    *,
    bilingual: bool,
    image_map: dict[str, str],
    skip_title: str | None = None,
) -> list[str]:
    meta = structure_meta or {}
    block_tags = [str(t) for t in (meta.get("block_tags") or [])]
    font_role = str(meta.get("font_role") or "body")
    images = meta.get("images") or []

    def _img_html(pos: str) -> list[str]:
        res: list[str] = []
        for img in images:
            if str(img.get("position") or "after") != pos:
                continue
            href = str(img.get("href") or "")
            mapped = image_map.get(href) or image_map.get(posixpath.basename(href))
            if mapped:
                alt = html.escape(str(img.get("alt") or ""))
                cap_txt = str(img.get("caption") or "").strip()
                cap_html = f"<figcaption>{html.escape(cap_txt)}</figcaption>" if cap_txt else ""
                res.append(f"<figure class='illus'><img src='{html.escape(mapped)}' alt='{alt}'/>{cap_html}</figure>")
        return res

    out: list[str] = _img_html("before")
    src_paras = _split_paras(source_text)
    tgt_raw = (translated_text or "").strip() or source_text
    tgt_paras = _split_paras(tgt_raw)

    inner: list[str] = []
    if bilingual:
        if len(src_paras) == len(tgt_paras) and len(src_paras) > 0:
            use_tags = len(block_tags) == len(src_paras)
            in_ul = False
            for idx, (sp, tp) in enumerate(zip(src_paras, tgt_paras)):
                tag = block_tags[idx].lower() if use_tags and block_tags[idx].lower() in _ALLOWED_BLOCK_TAGS else "p"
                if idx == 0 and tag in ("h1", "h2") and skip_title and (sp.strip().lower() == skip_title.strip().lower() or tp.strip().lower() == skip_title.strip().lower()):
                    continue
                if tag == "li":
                    if not in_ul:
                        inner.append("<ul>")
                        in_ul = True
                    inner.append(f"<li class='orig'>{_render_safe_inline_xhtml(sp)}</li>")
                    inner.append(f"<li class='trans'>{_render_safe_inline_xhtml(tp)}</li>")
                else:
                    if in_ul:
                        inner.append("</ul>")
                        in_ul = False
                    inner.append(f"<{tag} class='orig'>{_render_safe_inline_xhtml(sp)}</{tag}>")
                    inner.append(f"<{tag} class='trans'>{_render_safe_inline_xhtml(tp)}</{tag}>")
            if in_ul:
                inner.append("</ul>")
        else:
            inner.append("<div class='bi-orig'>")
            inner.extend(_render_para_list(src_paras, block_tags, skip_title=skip_title))
            inner.append("</div><div class='bi-trans'>")
            inner.extend(_render_para_list(tgt_paras, block_tags, skip_title=skip_title))
            inner.append("</div>")
    else:
        inner.extend(_render_para_list(tgt_paras, block_tags, cls="trans", skip_title=skip_title))

    if inner:
        wrap = _ROLE_HTML_WRAP.get(font_role)
        if wrap:
            out.append(wrap[0])
            out.extend(inner)
            out.append(wrap[1])
        else:
            out.extend(inner)

    out.extend(_img_html("after"))
    return out


async def _fetch_enabled_chapters(db: Any, project_id: int) -> list[Any]:
    cur = await db.execute(
        "SELECT id, idx, title_orig, title_trans, meta_json FROM chapters WHERE project_id = ? AND enabled = 1 ORDER BY idx",
        (project_id,),
    )
    rows = await cur.fetchall()
    if not rows:
        cur = await db.execute(
            "SELECT id, idx, title_orig, title_trans, meta_json FROM chapters WHERE project_id = ? ORDER BY idx",
            (project_id,),
        )
        rows = await cur.fetchall()
    return list(rows)


def _load_project_assets_sync(
    project_id: int,
    source_type: str,
    source_file_path: str | None,
    needed_hrefs: set[str],
    book: epub.EpubBook | None = None,
    *,
    for_html_data_uri: bool = False,
) -> tuple[dict[str, str], str | None]:
    """Load EPUB or disk magazine assets either into an EpubBook or as base64 data URIs for HTML."""
    image_map: dict[str, str] = {}
    cover_data_uri: str | None = None

    if source_type == "epub" and source_file_path:
        src_p = Path(source_file_path)
        if not ensure_within_dir(src_p, config.UPLOAD_DIR) or not src_p.is_file() or not zipfile.is_zipfile(src_p):
            return image_map, None
        if book is not None and not for_html_data_uri:
            return _extract_epub_assets(src_p, needed_hrefs, book), None
        with zipfile.ZipFile(src_p, "r") as zf:
            names = {n.lstrip("./"): n for n in zf.namelist()}
            by_base = {posixpath.basename(k): k for k in names}
            for href in sorted(needed_hrefs):
                clean = href.lstrip("./")
                zip_key = names.get(clean) or by_base.get(posixpath.basename(clean))
                if not zip_key:
                    continue
                mime = _ALLOWED_IMAGE_EXTS.get(Path(zip_key).suffix.lower())
                if not mime:
                    continue
                try:
                    data = zf.read(names[zip_key])
                except Exception:
                    continue
                if 0 < len(data) <= _MAX_IMAGE_BYTES:
                    uri = f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
                    image_map[clean] = uri
                    image_map[posixpath.basename(clean)] = uri
        return image_map, None

    proj_dir = config.ASSETS_DIR / f"project_{project_id}"
    if not ensure_within_dir(proj_dir, config.ASSETS_DIR) or not proj_dir.is_dir():
        return image_map, None

    cov_path = proj_dir / "cover.jpg"
    if cov_path.is_file() and ensure_within_dir(cov_path, proj_dir):
        cov_bytes = cov_path.read_bytes()
        if 0 < len(cov_bytes) <= _MAX_IMAGE_BYTES:
            if book is not None:
                try:
                    book.set_cover("images/cover.jpg", cov_bytes)
                except Exception:
                    pass
            if for_html_data_uri:
                cover_data_uri = f"data:image/jpeg;base64,{base64.b64encode(cov_bytes).decode('ascii')}"

    for href in sorted(needed_hrefs):
        base = posixpath.basename(href.lstrip("./"))
        if not base:
            continue
        ext = Path(base).suffix.lower()
        mime = _ALLOWED_IMAGE_EXTS.get(ext)
        if not mime:
            continue
        fpath = proj_dir / base
        if not ensure_within_dir(fpath, proj_dir) or not fpath.is_file():
            continue
        data = fpath.read_bytes()
        if not data or len(data) > _MAX_IMAGE_BYTES:
            continue
        if for_html_data_uri:
            uri = f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
            image_map[href] = uri
            image_map[base] = uri
        elif book is not None:
            dest_name = f"images/{len(image_map)}_{base}"
            book.add_item(
                epub.EpubItem(
                    uid=f"img_{len(image_map)}",
                    file_name=dest_name,
                    media_type=mime,
                    content=data,
                )
            )
            image_map[href] = dest_name
            image_map[base] = dest_name

    return image_map, cover_data_uri


async def export_markdown(project_id: int) -> tuple[str, str]:
    async with get_db() as db:
        p_cur = await db.execute("SELECT title FROM projects WHERE id = ?", (project_id,))
        proj = await p_cur.fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        chapters = await _fetch_enabled_chapters(db, project_id)

        lines = [f"# {proj['title']}\n"]
        for ch in chapters:
            lines.append(f"\n## {ch['title_trans'] or ch['title_orig']}\n")
            ck_cur = await db.execute(
                "SELECT source_text, final_translation, draft_translation FROM chunks WHERE chapter_id = ? ORDER BY idx",
                (ch["id"],),
            )
            for ck in await ck_cur.fetchall():
                lines.append((ck["final_translation"] or ck["draft_translation"] or ck["source_text"]) + "\n")

    return proj["title"], "\n".join(lines)


async def export_html(project_id: int, bilingual: bool = False) -> tuple[str, str]:
    async with get_db() as db:
        p_cur = await db.execute("SELECT title, source_type, source_file_path FROM projects WHERE id = ?", (project_id,))
        proj = await p_cur.fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        chapters = await _fetch_enabled_chapters(db, project_id)

        chapter_chunks: list[tuple[Any, list[Any]]] = []
        needed_hrefs: set[str] = set()
        for ch in chapters:
            ck_cur = await db.execute(
                "SELECT source_text, final_translation, draft_translation, structure_meta_json FROM chunks WHERE chapter_id = ? ORDER BY idx",
                (ch["id"],),
            )
            rows = list(await ck_cur.fetchall())
            chapter_chunks.append((ch, rows))
            for ck in rows:
                if ck["structure_meta_json"]:
                    try:
                        m = json.loads(ck["structure_meta_json"])
                        for img in m.get("images") or []:
                            if img.get("href"):
                                needed_hrefs.add(str(img["href"]))
                    except Exception:
                        pass

    image_map, cover_data_uri = await asyncio.to_thread(
        _load_project_assets_sync,
        project_id,
        proj["source_type"],
        proj["source_file_path"],
        needed_hrefs,
        None,
        for_html_data_uri=True,
    )

    parts = [
        "<!doctype html><html lang='uk'><head><meta charset='utf-8'>",
        f"<title>{html.escape(proj['title'])}</title>",
        "<style>"
        "body{font-family:Georgia,serif;max-width:780px;margin:2rem auto;padding:0 1rem;color:#18181b;background:#fafafa}"
        "@media(prefers-color-scheme:dark){body{background:#141416;color:#ececf1}a{color:#818cf8}}"
        f"{STUDIO_CSS}</style>",
        "</head><body>",
        f"<h1>{html.escape(proj['title'])}</h1>",
    ]
    if cover_data_uri:
        parts.append(f"<div class='mag-cover'><img src='{html.escape(cover_data_uri)}' alt='Cover'/></div>")
    if len(chapter_chunks) >= 2:
        parts.append("<nav class='mag-toc'><strong>Зміст</strong><ul>")
        for ch, _ in chapter_chunks:
            ch_title = ch["title_trans"] or ch["title_orig"]
            parts.append(f"<li><a href='#ch-{ch['idx']}'>{html.escape(ch_title)}</a></li>")
        parts.append("</ul></nav>")

    for ch, rows in chapter_chunks:
        ch_title = ch["title_trans"] or ch["title_orig"]
        sec_name = ""
        if ch["meta_json"]:
            try:
                sec_name = str((json.loads(ch["meta_json"]) or {}).get("section_name") or "").strip()
            except Exception:
                sec_name = ""
        if sec_name:
            parts.append(f"<div class='mag-section'>{html.escape(sec_name)}</div>")
        parts.append(f"<h2 id='ch-{ch['idx']}'>{html.escape(ch_title)}</h2>")
        for ck in rows:
            meta = None
            try:
                meta = json.loads(ck["structure_meta_json"]) if ck["structure_meta_json"] else None
            except Exception:
                meta = None
            trans = ck["final_translation"] or ck["draft_translation"] or ""
            parts.extend(
                _render_chunk_blocks(
                    ck["source_text"],
                    trans,
                    meta,
                    bilingual=bilingual,
                    image_map=image_map,
                    skip_title=ch_title,
                )
            )
    parts.append("</body></html>")

    return proj["title"], "\n".join(parts)


def _extract_epub_assets(src_epub: Path, needed_hrefs: set[str], book: epub.EpubBook) -> dict[str, str]:
    image_map: dict[str, str] = {}
    if not src_epub.is_file() or not zipfile.is_zipfile(src_epub):
        return image_map
    with zipfile.ZipFile(src_epub, "r") as zf:
        names = {n.lstrip("./"): n for n in zf.namelist()}
        by_base = {posixpath.basename(k): k for k in names}

        # Best-effort cover detection
        cover_candidates = [k for k in names if "cover" in k.lower() and Path(k).suffix.lower() in _ALLOWED_IMAGE_EXTS]
        if cover_candidates:
            cov_key = sorted(cover_candidates, key=len)[0]
            try:
                cov_bytes = zf.read(names[cov_key])
                if 0 < len(cov_bytes) <= _MAX_IMAGE_BYTES:
                    book.set_cover(f"images/cover{Path(cov_key).suffix.lower()}", cov_bytes)
            except Exception:
                pass

        for href in sorted(needed_hrefs):
            clean = href.lstrip("./")
            zip_key = names.get(clean) or by_base.get(posixpath.basename(clean))
            if not zip_key:
                continue
            ext = Path(zip_key).suffix.lower()
            mime = _ALLOWED_IMAGE_EXTS.get(ext)
            if not mime:
                continue
            try:
                data = zf.read(names[zip_key])
            except Exception:
                continue
            if not data or len(data) > _MAX_IMAGE_BYTES:
                continue
            dest_name = f"images/{len(image_map)}_{posixpath.basename(zip_key)}"
            item = epub.EpubItem(
                uid=f"img_{len(image_map)}",
                file_name=dest_name,
                media_type=mime,
                content=data,
            )
            book.add_item(item)
            image_map[clean] = dest_name
            image_map[posixpath.basename(clean)] = dest_name
    return image_map


async def export_epub(project_id: int, bilingual: bool = False) -> tuple[str, Path]:
    async with get_db() as db:
        p_cur = await db.execute("SELECT title, author, target_lang, source_type, source_file_path FROM projects WHERE id = ?", (project_id,))
        proj = await p_cur.fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        chapters = await _fetch_enabled_chapters(db, project_id)

        chapter_chunks: list[tuple[Any, list[Any]]] = []
        needed_hrefs: set[str] = set()
        for ch in chapters:
            ck_cur = await db.execute(
                "SELECT source_text, final_translation, draft_translation, structure_meta_json FROM chunks WHERE chapter_id = ? ORDER BY idx",
                (ch["id"],),
            )
            rows = list(await ck_cur.fetchall())
            chapter_chunks.append((ch, rows))
            for ck in rows:
                if ck["structure_meta_json"]:
                    try:
                        m = json.loads(ck["structure_meta_json"])
                        for img in m.get("images") or []:
                            if img.get("href"):
                                needed_hrefs.add(str(img["href"]))
                    except Exception:
                        pass

    book = epub.EpubBook()
    book.set_identifier(f"translation-studio-{project_id}")
    book.set_title(proj["title"] + (" (Bilingual)" if bilingual else ""))
    lang = proj["target_lang"] or "uk"
    book.set_language(lang)
    if proj["author"]:
        book.add_author(proj["author"])

    style_item = epub.EpubItem(uid="studio_css", file_name="style/studio.css", media_type="text/css", content=STUDIO_CSS.encode("utf-8"))
    book.add_item(style_item)

    image_map, _ = await asyncio.to_thread(
        _load_project_assets_sync,
        project_id,
        proj["source_type"],
        proj["source_file_path"],
        needed_hrefs,
        book,
        for_html_data_uri=False,
    )

    epub_chapters = []
    for ch, rows in chapter_chunks:
        ch_title = ch["title_trans"] or ch["title_orig"]
        c = epub.EpubHtml(title=ch_title, file_name=f"chap_{ch['idx']}.xhtml", lang=lang)
        c.add_item(style_item)
        body = [f"<h2>{html.escape(ch_title)}</h2>"]
        for ck in rows:
            meta = None
            try:
                meta = json.loads(ck["structure_meta_json"]) if ck["structure_meta_json"] else None
            except Exception:
                meta = None
            trans = ck["final_translation"] or ck["draft_translation"] or ""
            body.extend(
                _render_chunk_blocks(
                    ck["source_text"],
                    trans,
                    meta,
                    bilingual=bilingual,
                    image_map=image_map,
                    skip_title=ch_title,
                )
            )
        c.content = (
            "<?xml version='1.0' encoding='utf-8'?>"
            f"<html xmlns='http://www.w3.org/1999/xhtml' xml:lang='{html.escape(lang)}'>"
            f"<head><title>{html.escape(ch_title)}</title>"
            "<link rel='stylesheet' type='text/css' href='style/studio.css'/></head>"
            f"<body>{''.join(body)}</body></html>"
        )
        book.add_item(c)
        epub_chapters.append(c)

    book.toc = tuple(epub_chapters)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", *epub_chapters]

    out_dir = config.DATA_DIR / "exports"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"project_{project_id}_{'bilingual' if bilingual else 'translated'}.epub"
    tmp_path = out_dir / f".{out_path.name}.{uuid.uuid4().hex}.tmp"
    try:
        await asyncio.to_thread(epub.write_epub, str(tmp_path), book)
        os.replace(tmp_path, out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return proj["title"], out_path
