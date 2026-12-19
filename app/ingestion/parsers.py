from __future__ import annotations

import asyncio
import json
import posixpath
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import ebooklib
import fitz  # PyMuPDF
import trafilatura
from bs4 import BeautifulSoup, NavigableString, Tag
from ebooklib import epub

from app import config
from app.config import CHUNK_TARGET_CHARS
from app.core.security import fetch_safe_url, validate_epub_archive

BLOCK_TAGS = ("h1", "h2", "h3", "h4", "h5", "h6", "p", "blockquote", "li")


@dataclass
class ParsedBlock:
    tag: str
    text: str
    spine_item_id: str | None = None
    font_size: float | None = None
    font_family: str | None = None
    font_bold: bool = False
    font_italic: bool = False
    role_hint: str | None = None
    images: list[dict[str, str]] = field(default_factory=list)


@dataclass
class ParsedChunk:
    idx: int
    source_text: str
    structure_meta: dict[str, Any]


@dataclass
class ParsedChapter:
    idx: int
    title: str
    chunks: list[ParsedChunk] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class ParsedDocument:
    title: str
    author: str | None
    chapters: list[ParsedChapter]
    warning: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


_ABBR_RE = re.compile(
    r"\b(?:Dr|Prof|Mr|Mrs|Ms|St|bzw|ca|usw|etc|Nr|Abs|vgl|z\.?\s*B|u\.?\s*a|т\.?\s*д|т\.?\s*ін|р|ст|S)\.",
    re.IGNORECASE,
)
_ORDINAL_RE = re.compile(r"\b(\d{1,2})\.(\s+(?=[A-ZА-ЯІЇЄҐa-zа-яіїєґ]))")
_DOT_PLACEHOLDER = "\u0007"


def _split_long_paragraph(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    protected = _ABBR_RE.sub(lambda m: m.group(0)[:-1] + _DOT_PLACEHOLDER, text)
    protected = _ORDINAL_RE.sub(lambda m: f"{m.group(1)}{_DOT_PLACEHOLDER}{m.group(2)}", protected)
    sentences = [s.replace(_DOT_PLACEHOLDER, ".") for s in re.split(r"(?<=[.!?…])\s+", protected)]
    parts: list[str] = []
    buf = ""
    for sent in sentences:
        if not sent:
            continue
        if buf and len(buf) + 1 + len(sent) > max_chars:
            parts.append(buf.strip())
            buf = sent
        else:
            buf = f"{buf} {sent}".strip() if buf else sent
    if buf:
        parts.append(buf.strip())
    return parts or [text]


def _classify_font_role(
    font_size: float | None,
    body_font: float | None,
    tags: list[str],
    role_hint: str | None = None,
) -> str:
    if role_hint:
        return role_hint
    if "h1" in tags:
        return "h1_title"
    if "h2" in tags:
        if font_size and body_font and body_font > 0 and (font_size / body_font) >= 1.9:
            return "h1_title"
        return "title"
    if any(t == "h3" for t in tags):
        return "subheading"
    if font_size is None or body_font is None or body_font <= 0:
        return "body"
    ratio = font_size / body_font
    if ratio >= 2.0:
        return "h1_title"
    if ratio >= 1.50:
        return "title"
    if ratio >= 1.20:
        return "lead"
    if ratio >= 1.08:
        return "subheading"
    if ratio <= 0.90 or font_size <= body_font - 1.0:
        return "caption"
    return "body"


def _compute_body_font(blocks: list[ParsedBlock]) -> float | None:
    weights: dict[float, int] = {}
    for b in blocks:
        if b.font_size and b.font_size > 0 and len(b.text.strip()) >= 2:
            q = round(b.font_size * 2) / 2
            weights[q] = weights.get(q, 0) + len(b.text)
    if not weights:
        return None
    return max(weights.items(), key=lambda kv: kv[1])[0]


def chunk_blocks(blocks: list[ParsedBlock], target_chars: int = CHUNK_TARGET_CHARS) -> list[ParsedChunk]:
    body_font = _compute_body_font(blocks)
    chunks: list[ParsedChunk] = []
    buf_texts: list[str] = []
    buf_tags: list[str] = []
    buf_spine: str | None = None
    buf_font: float | None = None
    buf_family: str | None = None
    buf_role: str = "body"
    buf_bold_chars = 0
    buf_italic_chars = 0
    buf_style_chars = 0
    buf_images: list[dict[str, str]] = []
    buf_len = 0

    def flush() -> None:
        nonlocal buf_texts, buf_tags, buf_spine, buf_font, buf_family, buf_role, buf_bold_chars, buf_italic_chars, buf_style_chars, buf_images, buf_len
        if not buf_texts:
            return
        meta: dict[str, Any] = {
            "spine_item_id": buf_spine,
            "block_tags": buf_tags[:],
            "font_size": buf_font,
            "body_font": body_font,
            "font_role": buf_role,
            "font_family": buf_family or "sans",
            "font_bold": bool(buf_style_chars > 0 and buf_bold_chars >= buf_style_chars * 0.6),
            "font_italic": bool(buf_style_chars > 0 and buf_italic_chars >= buf_style_chars * 0.6),
        }
        if buf_images:
            meta["images"] = buf_images[:]
        chunks.append(
            ParsedChunk(
                idx=len(chunks),
                source_text="\n\n".join(buf_texts),
                structure_meta=meta,
            )
        )
        buf_texts = []
        buf_tags = []
        buf_spine = None
        buf_font = None
        buf_family = None
        buf_role = "body"
        buf_bold_chars = 0
        buf_italic_chars = 0
        buf_style_chars = 0
        buf_images = []
        buf_len = 0

    for block in blocks:
        if block.role_hint == "diagram_legend":
            clean = "\n".join(
                re.sub(r"[ \t]+", " ", ln).strip()
                for ln in block.text.replace("\u00ad", "").splitlines()
                if ln.strip()
            )
            pieces = [clean] if clean else []
        else:
            clean = re.sub(r"\s+", " ", block.text.replace("\u00ad", "")).strip()
            pieces = _split_long_paragraph(clean, target_chars) if clean else []
        if not pieces:
            continue
        b_role = _classify_font_role(block.font_size, body_font, [block.tag], role_hint=block.role_hint)
        for idx_piece, piece in enumerate(pieces):
            font_diff = bool(
                buf_texts
                and buf_font is not None
                and block.font_size is not None
                and abs(block.font_size - buf_font) >= 1.0
            )
            family_diff = bool(
                buf_texts
                and buf_family is not None
                and block.font_family is not None
                and block.font_family != buf_family
            )
            role_diff = bool(buf_texts and b_role != buf_role)
            if buf_texts and (buf_len + len(piece) > target_chars or font_diff or family_diff or role_diff):
                flush()
            buf_texts.append(piece)
            buf_tags.append(block.tag)
            buf_spine = buf_spine or block.spine_item_id
            if buf_font is None and block.font_size is not None:
                buf_font = block.font_size
            if buf_family is None and block.font_family is not None:
                buf_family = block.font_family
            buf_style_chars += len(piece)
            if block.font_bold:
                buf_bold_chars += len(piece)
            if block.font_italic:
                buf_italic_chars += len(piece)
            if block.images and idx_piece == 0:
                buf_images.extend(block.images)
            buf_role = b_role
            buf_len += len(piece) + 2
            if block.tag.startswith("h") or b_role in ("h1_title", "kicker", "lead", "pullquote", "sidebar_title", "diagram_legend", "caption", "byline"):
                flush()

    flush()
    return chunks


def parse_text_or_md(raw_text: str, title: str = "Без назви", target_chars: int = CHUNK_TARGET_CHARS) -> ParsedDocument:
    lines = raw_text.replace("\r\n", "\n").split("\n")
    chapters: list[ParsedChapter] = []
    current_title = title
    current_blocks: list[ParsedBlock] = []
    para_buf: list[str] = []

    def flush_para() -> None:
        if para_buf:
            current_blocks.append(ParsedBlock(tag="p", text=" ".join(para_buf).strip()))
            para_buf.clear()

    for line in lines:
        stripped = line.strip()
        if not stripped:
            flush_para()
            continue
        heading_match = re.match(r"^(#{1,3})\s+(.+)$", stripped)
        if heading_match:
            flush_para()
            level = len(heading_match.group(1))
            heading_text = heading_match.group(2).strip()
            if level == 1 and current_blocks:
                chapters.append(
                    ParsedChapter(idx=len(chapters), title=current_title, chunks=chunk_blocks(current_blocks, target_chars=target_chars))
                )
                current_blocks = []
                current_title = heading_text
            else:
                current_blocks.append(ParsedBlock(tag=f"h{level}", text=heading_text))
        else:
            para_buf.append(stripped)

    flush_para()
    if current_blocks or not chapters:
        chapters.append(ParsedChapter(idx=len(chapters), title=current_title, chunks=chunk_blocks(current_blocks, target_chars=target_chars)))

    return ParsedDocument(title=title, author=None, chapters=[c for c in chapters if c.chunks])


_INLINE_TAG_MAP = {"em": "em", "i": "em", "strong": "strong", "b": "strong", "sup": "sup"}
_SKIP_TAGS = {"script", "style", "nav", "noscript"}
_FRONTMATTER_RE = re.compile(
    r"(?:cover|copyright|colophon|isbn|titlepage|toc|contents|impressum|inhalt|acknowledg|about\s+the\s+author|also\s+by|werbung)",
    re.IGNORECASE,
)


def _extract_inline_markup(el: Tag) -> str:
    def _walk(node: Any) -> str:
        if isinstance(node, NavigableString):
            return str(node)
        if not isinstance(node, Tag):
            return ""
        name = (node.name or "").lower()
        if name in _SKIP_TAGS:
            return ""
        if name == "br":
            return " "
        inner = "".join(_walk(ch) for ch in node.children)
        mapped = _INLINE_TAG_MAP.get(name)
        if mapped:
            if not inner.strip():
                return ""
            return f"<{mapped}>{inner.strip()}</{mapped}>"
        return inner

    raw = _walk(el)
    return re.sub(r"\s+", " ", raw).strip()


def _extract_toc_map(toc: Any) -> dict[str, str]:
    toc_map: dict[str, str] = {}

    def _visit(node: Any) -> None:
        if isinstance(node, (list, tuple)):
            for item in node:
                _visit(item)
            return
        href = getattr(node, "href", None)
        title = getattr(node, "title", None)
        if href and title:
            clean_href = str(href).split("#", 1)[0].lstrip("./")
            if clean_href and clean_href not in toc_map:
                toc_map[clean_href] = str(title).strip()
            base = posixpath.basename(clean_href)
            if base and base not in toc_map:
                toc_map[base] = str(title).strip()

    _visit(toc)
    return toc_map


def _resolve_epub_href(base_item_href: str, src: str) -> str:
    clean_src = (src or "").split("#", 1)[0].split("?", 1)[0].strip()
    if not clean_src or clean_src.startswith(("http://", "https://", "data:")):
        return ""
    base_dir = posixpath.dirname(base_item_href or "")
    joined = posixpath.normpath(posixpath.join(base_dir, clean_src)) if base_dir else posixpath.normpath(clean_src)
    return joined.lstrip("./")


def parse_epub(file_path: Path, fallback_title: str = "EPUB книга", target_chars: int = CHUNK_TARGET_CHARS) -> ParsedDocument:
    validate_epub_archive(file_path)
    book = epub.read_epub(str(file_path))

    dc_title = book.get_metadata("DC", "title")
    dc_creator = book.get_metadata("DC", "creator")
    title = dc_title[0][0] if dc_title and dc_title[0] else fallback_title
    author = dc_creator[0][0] if dc_creator and dc_creator[0] else None
    toc_map = _extract_toc_map(getattr(book, "toc", []))

    chapters: list[ParsedChapter] = []
    spine_items = [book.get_item_with_id(item_id) for item_id, _ in book.spine] if book.spine else []
    doc_items = [it for it in spine_items if it is not None and it.get_type() == ebooklib.ITEM_DOCUMENT]
    if not doc_items:
        doc_items = list(book.get_items_of_type(ebooklib.ITEM_DOCUMENT))

    for item in doc_items:
        item_href = (getattr(item, "file_name", None) or item.get_name() or "").lstrip("./")
        if isinstance(item, epub.EpubNav) or item.get_id() == "nav" or posixpath.basename(item_href).lower() == "nav.xhtml":
            continue
        soup = BeautifulSoup(item.get_content(), "html.parser")
        blocks: list[ParsedBlock] = []
        pending_images: list[dict[str, str]] = []
        standalone_images: list[dict[str, str]] = []
        chapter_title = toc_map.get(item_href) or toc_map.get(posixpath.basename(item_href)) or ""

        def _is_leaf_div(tag: Tag) -> bool:
            if tag.name != "div":
                return False
            if tag.find(BLOCK_TAGS):
                return False
            for sub in tag.find_all("div"):
                if sub is not tag and sub.get_text(strip=True):
                    return False
            return bool(tag.get_text(strip=True))

        for el in soup.find_all(list(BLOCK_TAGS) + ["div", "img", "image"]):
            if el.name in ("img", "image"):
                src = el.get("src") or el.get("xlink:href") or el.get("href") or ""
                resolved = _resolve_epub_href(item_href, str(src))
                if resolved:
                    img_info = {"href": resolved, "alt": str(el.get("alt") or "").strip(), "position": "after" if blocks else "before"}
                    if blocks:
                        blocks[-1].images.append(img_info)
                    else:
                        pending_images.append(img_info)
                    standalone_images.append(img_info)
                continue

            if el.name == "div":
                if el.find_parent(BLOCK_TAGS) or not _is_leaf_div(el):
                    continue
                tag_name = "p"
            else:
                if el.find_parent(BLOCK_TAGS):
                    continue
                tag_name = el.name

            txt = _extract_inline_markup(el)
            if not txt:
                continue
            plain_txt = el.get_text(" ", strip=True)
            if not chapter_title and tag_name in ("h1", "h2", "h3"):
                chapter_title = plain_txt[:120]
            blk = ParsedBlock(tag=tag_name, text=txt, spine_item_id=item.get_id())
            if pending_images:
                blk.images.extend(pending_images)
                pending_images.clear()
            blocks.append(blk)

        chunks = chunk_blocks(blocks, target_chars=target_chars)
        if chunks:
            ch_title = chapter_title or f"Розділ {len(chapters) + 1}"
            total_ch_chars = sum(len(ck.source_text) for ck in chunks)
            is_fm = bool(_FRONTMATTER_RE.search(f"{ch_title} {item_href}") or total_ch_chars < 120)
            chapters.append(
                ParsedChapter(
                    idx=len(chapters),
                    title=ch_title,
                    chunks=chunks,
                    meta={
                        "is_frontmatter": is_fm,
                        "spine_item_id": item.get_id(),
                        "href": item_href,
                        "standalone_images": standalone_images,
                    },
                )
            )

    return ParsedDocument(title=title, author=author, chapters=chapters)


def _parse_simple_page_range(page_range: str | None, total_pages: int) -> list[int]:
    if total_pages <= 0:
        return []
    if not page_range or not page_range.strip():
        return list(range(total_pages))
    pages: set[int] = set()
    for part in page_range.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            bits = tok.split("-", 1)
            if len(bits) != 2 or not bits[0].strip().isdigit() or not bits[1].strip().isdigit():
                raise ValueError(f"Invalid page range token: '{tok}'")
            a, b = int(bits[0].strip()), int(bits[1].strip())
            if a < 1 or b < a or b > total_pages:
                raise ValueError(f"Page range '{tok}' out of bounds (1..{total_pages})")
            pages.update(range(a - 1, b))
        else:
            if not tok.isdigit():
                raise ValueError(f"Invalid page number: '{tok}'")
            n = int(tok)
            if n < 1 or n > total_pages:
                raise ValueError(f"Page number {n} out of bounds (1..{total_pages})")
            pages.add(n - 1)
    if not pages:
        raise ValueError("Empty page_range")
    return sorted(pages)


def parse_pdf(
    file_path: Path,
    fallback_title: str = "PDF документ",
    target_chars: int = CHUNK_TARGET_CHARS,
    page_range: str | None = None,
) -> ParsedDocument:
    doc = fitz.open(str(file_path))
    try:
        total_pages = len(doc)
        if total_pages > config.MAX_PDF_PAGES:
            raise ValueError(f"PDF exceeds maximum page limit ({total_pages} > {config.MAX_PDF_PAGES})")
        selected_pages = _parse_simple_page_range(page_range, total_pages)
        total_chars = 0
        blocks: list[ParsedBlock] = []

        for pidx in selected_pages:
            page = doc[pidx]
            page_height = page.rect.height or 800.0
            top_cut = page_height * 0.08
            bot_cut = page_height * 0.92
            page_dict = page.get_text("dict")
            for b in page_dict.get("blocks", []):
                if b.get("type") != 0:
                    continue
                bbox = b.get("bbox", [0, 0, 0, 0])
                if bbox[3] < top_cut or bbox[1] > bot_cut:
                    continue
                lines_text: list[str] = []
                for line in b.get("lines", []):
                    spans = "".join(span.get("text", "") for span in line.get("spans", [])).replace("\u00ad", "").strip()
                    if not spans:
                        continue
                    if lines_text and lines_text[-1].endswith("-") and spans[0].islower():
                        lines_text[-1] = lines_text[-1][:-1] + spans
                    else:
                        lines_text.append(spans)
                joined = " ".join(lines_text).strip()
                if joined:
                    total_chars += len(joined)
                    blocks.append(ParsedBlock(tag="p", text=joined))

        warning: str | None = None
        if selected_pages and (total_chars / len(selected_pages)) < 50:
            warning = "Схоже на скан-PDF без текстового шару (мало тексту на сторінку)."

        chunks = chunk_blocks(blocks, target_chars=target_chars)
        chapters = [ParsedChapter(idx=0, title=fallback_title, chunks=chunks)] if chunks else []
        return ParsedDocument(title=fallback_title, author=None, chapters=chapters, warning=warning)
    finally:
        doc.close()


async def parse_url(url: str, target_chars: int = CHUNK_TARGET_CHARS) -> ParsedDocument:
    html = await fetch_safe_url(url)

    def _extract() -> ParsedDocument:
        extracted = trafilatura.extract(html, include_comments=False, include_tables=False, output_format="txt")
        soup = BeautifulSoup(html, "html.parser")
        page_title = soup.title.string.strip() if soup.title and soup.title.string else url

        if extracted and len(extracted.strip()) > 100:
            return parse_text_or_md(extracted, title=page_title[:160], target_chars=target_chars)

        blocks = [
            ParsedBlock(tag=el.name, text=el.get_text(" ", strip=True))
            for el in soup.find_all(("h1", "h2", "h3", "p"))
            if el.get_text(strip=True)
        ]
        chunks = chunk_blocks(blocks, target_chars=target_chars)
        chapters = [ParsedChapter(idx=0, title=page_title[:160], chunks=chunks)] if chunks else []
        return ParsedDocument(title=page_title[:160], author=None, chapters=chapters)

    return await asyncio.to_thread(_extract)


def serialize_meta(meta: dict[str, Any]) -> str:
    return json.dumps(meta, ensure_ascii=False)


RawPdfBlock = tuple[float, float, float, float, float, str, str, bool, bool]
SortedPdfBlock = tuple[float, str, str, bool, bool]
PdfImageBox = tuple[float, float, float, float]


def _sort_narrow_columns(
    narrow: list[RawPdfBlock],
    clip_width: float,
) -> list[SortedPdfBlock]:
    if not narrow:
        return []
    narrow_sorted = sorted(narrow, key=lambda b: (b[0], b[1]))
    col_tol = max(35.0, clip_width * 0.12) if clip_width > 0 else 50.0
    columns: list[tuple[float, float, list[RawPdfBlock]]] = []
    for blk in narrow_sorted:
        bx0, _by0, bx1, _by1 = blk[0], blk[1], blk[2], blk[3]
        placed = False
        for idx, (cx0, cx1, items) in enumerate(columns):
            overlap = min(bx1, cx1) - max(bx0, cx0)
            if overlap > 0 or abs(bx0 - cx0) <= col_tol:
                items.append(blk)
                columns[idx] = (min(cx0, bx0), max(cx1, bx1), items)
                placed = True
                break
        if not placed:
            columns.append((bx0, bx1, [blk]))
    columns.sort(key=lambda c: c[0])
    out: list[SortedPdfBlock] = []
    for _cx0, _cx1, items in columns:
        # Place multi-line drop-caps immediately before the overlapping text block to their right
        caps: list[RawPdfBlock] = []
        regular: list[RawPdfBlock] = []
        for it in items:
            if len(it[5].strip()) == 1 and it[5].strip().isalpha() and it[4] >= 16.0:
                caps.append(it)
            else:
                regular.append(it)
        regular.sort(key=lambda b: (b[1], b[0]))
        for cap in sorted(caps, key=lambda b: b[1]):
            insert_idx = len(regular)
            for idx_r, reg in enumerate(regular):
                overlap_y = min(cap[3] + 4.0, reg[3]) - max(cap[1] - 4.0, reg[1])
                if overlap_y > 0 and cap[0] <= reg[0] + 15.0:
                    insert_idx = idx_r
                    break
            if insert_idx == len(regular):
                # Fallback by nearest y0 if no strict overlap
                for idx_r, reg in enumerate(regular):
                    if reg[1] >= cap[1] - 8.0:
                        insert_idx = idx_r
                        break
            regular.insert(insert_idx, cap)
        out.extend((b[4], b[5], b[6], b[7], b[8]) for b in regular)
    return out


def _sort_column_blocks(
    raw_blocks: list[RawPdfBlock],
    clip_width: float = 0.0,
) -> list[SortedPdfBlock]:
    """Sort blocks within columns left-to-right, honoring genuine full-width Y-band dividers."""
    if not raw_blocks:
        return []

    wide_thresh = clip_width * 0.6 if clip_width > 0 else 1e9
    wide: list[RawPdfBlock] = []
    narrow: list[RawPdfBlock] = []
    for blk in raw_blocks:
        if (blk[2] - blk[0]) > wide_thresh:
            wide.append(blk)
        else:
            narrow.append(blk)

    if not wide:
        return _sort_narrow_columns(narrow, clip_width)

    wide.sort(key=lambda b: b[1])
    ordered: list[SortedPdfBlock] = []
    remaining = list(narrow)
    for w in wide:
        wy0 = w[1]
        above = [b for b in remaining if ((b[1] + b[3]) / 2.0) < wy0]
        remaining = [b for b in remaining if ((b[1] + b[3]) / 2.0) >= wy0]
        ordered.extend(_sort_narrow_columns(above, clip_width))
        ordered.append((w[4], w[5], w[6], w[7], w[8]))
    ordered.extend(_sort_narrow_columns(remaining, clip_width))
    return ordered


def _estimate_body_stats(raw_blocks: list[RawPdfBlock]) -> tuple[float, str]:
    size_weights: dict[float, int] = {}
    for b in raw_blocks:
        n = len(b[5].strip())
        if n < 2 or b[4] <= 0:
            continue
        q = round(b[4] * 2) / 2
        size_weights[q] = size_weights.get(q, 0) + n
    body_font = max(size_weights.items(), key=lambda kv: kv[1])[0] if size_weights else 10.0

    # Determine body_family strictly from blocks matching body_font (never from display headlines)
    fam_weights: dict[str, int] = {}
    for b in raw_blocks:
        n = len(b[5].strip())
        if n >= 2 and b[4] > 0 and abs(b[4] - body_font) <= 1.0:
            fam_weights[b[6]] = fam_weights.get(b[6], 0) + n
    if not fam_weights:
        for b in raw_blocks:
            n = len(b[5].strip())
            if n >= 2:
                fam_weights[b[6]] = fam_weights.get(b[6], 0) + n
    body_family = max(fam_weights.items(), key=lambda kv: kv[1])[0] if fam_weights else "sans"
    return body_font, body_family


def _merge_adjacent_same_style_lines(raw_blocks: list[RawPdfBlock], body_font: float, body_family: str) -> list[RawPdfBlock]:
    """Merge multi-line split headlines, decks, or sidebars that share font size, family, and style."""
    if len(raw_blocks) < 2:
        return raw_blocks

    blocks = sorted(raw_blocks, key=lambda b: (b[1], b[0]))
    merged: list[RawPdfBlock] = []
    for cur in blocks:
        cx0, cy0, cx1, cy1, cfont, ctxt, cfam, cbold, cital = cur
        if len(ctxt.strip()) < 2:
            merged.append(cur)
            continue

        # Target non-body structural blocks (headlines, leads, captions, sidebars) so body paragraphs stay clean
        is_structural = (
            cfont >= body_font * 1.12
            or cfont <= body_font * 0.91
            or cfam != body_family
            or cital
        )
        matched_idx: int | None = None
        if is_structural:
            for idx in range(len(merged) - 1, -1, -1):
                px0, py0, px1, py1, pfont, ptxt, pfam, pbold, pital = merged[idx]
                if len(ptxt.strip()) < 2:
                    continue
                gap_y = cy0 - py1
                if gap_y > max(pfont * 1.15, 10.0):
                    break
                if gap_y < -4.0 or abs(cy0 - py0) < 2.0:
                    continue
                if abs(cfont - pfont) > 0.8 or cfam != pfam or cbold != pbold or cital != pital:
                    continue
                if ptxt.rstrip().endswith((".", "!", "?", "»", '"', "”")) and cfont < body_font * 1.3:
                    continue
                overlap_x = min(cx1, px1) - max(cx0, px0)
                center_diff = abs(((cx0 + cx1) / 2.0) - ((px0 + px1) / 2.0))
                if overlap_x > 0 or center_diff <= max(pfont * 2.5, 45.0) or abs(cx0 - px0) <= 12.0:
                    if len(ptxt) + len(ctxt) <= 600:
                        matched_idx = idx
                        break

        if matched_idx is not None:
            px0, py0, px1, py1, pfont, ptxt, pfam, pbold, pital = merged[matched_idx]
            join_txt = (ptxt[:-1] + ctxt) if (ptxt.endswith("-") and ctxt[0].islower()) else f"{ptxt} {ctxt}"
            merged[matched_idx] = (
                min(px0, cx0),
                min(py0, cy0),
                max(px1, cx1),
                max(py1, cy1),
                pfont,
                join_txt.strip(),
                pfam,
                pbold,
                pital,
            )
        else:
            merged.append(cur)
    return merged


def _classify_sidebar_or_caption(
    blk: RawPdfBlock,
    body_font: float,
    body_family: str,
    img_boxes: list[PdfImageBox],
    clip_y0: float,
    clip_y1: float,
    clip_width: float,
    clip_height: float,
) -> bool:
    """Detect photo captions, photo credits, edge rubrics, and boxed sidebars via geometry & relative typography."""
    bx0, by0, bx1, by1, bfont, btxt, bfam, bbold, bital = blk
    n = len(btxt.strip())
    if n == 0:
        return False
    if n == 1 and btxt.strip().isalpha():
        return False
    # Headlines (>= 1.5x body) never belong in captions/sidebars
    if bfont >= body_font * 1.50:
        return False

    style_diff = bital or bbold or (bfam != body_family) or (bfont <= body_font * 0.96)

    # 1. Tiny typographic notes / credits / footnotes (< 80% of body font size)
    if bfont <= body_font * 0.80 and n <= 160:
        return True

    # 2. Directly adjacent to a page image -> require stylistic distinction so plain body text is never misclassified
    for ix0, iy0, ix1, iy1 in img_boxes:
        im_w = ix1 - ix0
        im_h = iy1 - iy0
        horiz_overlap = min(bx1, ix1 + 14.0) - max(bx0, ix0 - 14.0)
        if horiz_overlap > 0 and style_diff and bfont < body_font * 1.35:
            gap_below = by0 - iy1
            gap_above = iy0 - by1
            short_caption_box = (by1 - by0) <= max(body_font * 8.0, 80.0) and n <= 450
            if -6.0 <= gap_below <= max(body_font * 3.5, 34.0) and short_caption_box:
                return True
            if -6.0 <= gap_above <= max(body_font * 2.2, 22.0) and n <= 220:
                return True

        # 3. Side info-box next to a small thumbnail/portrait/book-cover image (must differ from plain body style)
        if clip_width > 0 and im_w <= clip_width * 0.30 and (clip_height <= 0 or im_h <= clip_height * 0.30):
            vert_overlap = min(by1, iy1 + 15.0) - max(by0, iy0 - 15.0)
            horiz_gap = max(0.0, max(bx0 - ix1, ix0 - bx1))
            if vert_overlap > 0 and horiz_gap <= max(clip_width * 0.08, 30.0) and style_diff and bfont <= body_font * 1.15:
                return True

    # 4. Edge running headers / section rubrics (contrasting font at top/bottom edge of clip)
    edge_band = max(body_font * 4.0, 36.0)
    if bfam != body_family and n <= 80 and (by0 <= clip_y0 + edge_band or by1 >= clip_y1 - edge_band):
        return True

    # 5. Smaller-font or styled contrasting-font callout/info-box (not a full body paragraph)
    if bfont <= body_font * 0.91 and bfont >= body_font * 0.5 and n <= 1200:
        return True
    if bfam != body_family and bfont <= body_font * 1.02 and (bbold or bital or bfont < body_font - 0.3) and n <= 600:
        return True

    return False


def _split_pdf_layout_streams(
    raw_blocks: list[RawPdfBlock],
    img_boxes: list[PdfImageBox],
    clip_y0: float,
    clip_y1: float,
    clip_width: float,
    clip_height: float,
    allow_header: bool,
) -> tuple[list[tuple[RawPdfBlock, str]], list[RawPdfBlock], list[RawPdfBlock]]:
    """Split a clip's blocks into (header_with_roles, body_blocks, sidebar_caption_blocks)."""
    if not raw_blocks:
        return [], [], []

    body_font, body_family = _estimate_body_stats(raw_blocks)
    normalized = _merge_adjacent_same_style_lines(raw_blocks, body_font, body_family)

    sidebar_indices: set[int] = set()
    for i, blk in enumerate(normalized):
        if _classify_sidebar_or_caption(blk, body_font, body_family, img_boxes, clip_y0, clip_y1, clip_width, clip_height):
            sidebar_indices.add(i)

    header_items: list[tuple[RawPdfBlock, str]] = []
    header_indices: set[int] = set()
    if allow_header:
        display_candidates = [
            (i, b)
            for i, b in enumerate(normalized)
            if i not in sidebar_indices and b[4] >= body_font * 1.45 and 2 <= len(b[5].strip()) <= 240
        ]
        if display_candidates:
            max_head_font = max(b[4] for _, b in display_candidates)
            # Pick the top-most headline matching the primary display tier (>= 85% of max headline size)
            main_idx, main_blk = min(
                ((i, b) for i, b in display_candidates if b[4] >= max_head_font * 0.85),
                key=lambda kv: (kv[1][1], kv[1][0]),
            )
            header_indices.add(main_idx)
            header_items.append((main_blk, "h1_title"))

            hx0, _hy0, hx1, hy1, hfont, *_ = main_blk
            # Attach stacked subheadline / deck / italic byline directly below main headline
            for i, b in sorted(enumerate(normalized), key=lambda kv: (kv[1][1], kv[1][0])):
                if i in header_indices or i in sidebar_indices:
                    continue
                txt = b[5].strip()
                if len(txt) < 2 or len(txt) > 600:
                    continue
                if b[1] < main_blk[1] or b[1] > hy1 + max(hfont * 1.4, body_font * 4.5, 45.0):
                    continue
                horiz_overlap = min(b[2], hx1 + 45.0) > max(b[0], hx0 - 45.0)
                is_deck = b[4] >= body_font * 1.15 and b[4] < hfont * 0.85
                is_byline = b[8] and len(txt) <= 120
                if horiz_overlap and (is_deck or is_byline):
                    header_indices.add(i)
                    header_items.append((b, "lead" if is_deck else "caption"))
                    hx0 = min(hx0, b[0])
                    hx1 = max(hx1, b[2])
                    hy1 = max(hy1, b[3])

    body_list = [b for i, b in enumerate(normalized) if i not in sidebar_indices and i not in header_indices]
    sidebar_list = sorted((normalized[i] for i in sidebar_indices), key=lambda b: (b[1], b[0]))
    return header_items, body_list, sidebar_list


def _stitch_body_blocks(
    sorted_body: list[SortedPdfBlock],
    main_title_text: str | None = None,
) -> list[ParsedBlock]:
    """Merge drop-caps and stitch broken same-font sentences across columns or removed sidebars."""
    out: list[ParsedBlock] = []
    for max_font, text, block_family, is_bold, is_italic in sorted_body:
        clean = text.strip()
        if not clean:
            continue
        is_heading = bool(main_title_text and clean == main_title_text and max_font >= 13.0)
        tag = "h2" if is_heading else "p"
        if out and clean[0].islower():
            prev = out[-1]
            # Drop-cap initial: always adopt the continuing body paragraph font/style
            if len(prev.text) == 1 and prev.text.isalpha():
                out[-1] = ParsedBlock(
                    tag="p",
                    text=prev.text + clean,
                    font_size=round(max_font, 1) if max_font > 0 else prev.font_size,
                    font_family=block_family,
                    font_bold=is_bold,
                    font_italic=is_italic,
                )
                continue
            same_style = (
                tag == "p"
                and prev.tag == "p"
                and prev.font_size is not None
                and max_font > 0
                and abs(max_font - prev.font_size) < 1.0
                and prev.font_family == block_family
                and prev.font_bold == is_bold
                and prev.font_italic == is_italic
            )
            if same_style:
                if prev.text.endswith("-"):
                    out[-1] = ParsedBlock(
                        tag="p",
                        text=prev.text[:-1] + clean,
                        font_size=prev.font_size,
                        font_family=prev.font_family,
                        font_bold=prev.font_bold,
                        font_italic=prev.font_italic,
                    )
                    continue
                if not prev.text.rstrip().endswith((".", "!", "?", "»", '"', "”", "…", ":")):
                    out[-1] = ParsedBlock(
                        tag="p",
                        text=f"{prev.text} {clean}",
                        font_size=prev.font_size,
                        font_family=prev.font_family,
                        font_bold=prev.font_bold,
                        font_italic=prev.font_italic,
                    )
                    continue
        out.append(
            ParsedBlock(
                tag=tag,
                text=clean,
                font_size=round(max_font, 1) if max_font > 0 else None,
                font_family=block_family,
                font_bold=is_bold,
                font_italic=is_italic,
            )
        )
    return out


def extract_pdf_regions(pdf_path: Path, regions: list[dict[str, Any]]) -> tuple[str | None, list[ParsedBlock]]:
    if not regions or len(regions) > 50:
        raise ValueError("Regions count must be between 1 and 50")

    doc = fitz.open(str(pdf_path))
    try:
        total_pages = len(doc)
        header_blocks: list[ParsedBlock] = []
        body_blocks: list[ParsedBlock] = []
        sidebar_blocks: list[ParsedBlock] = []
        best_title: str | None = None

        for reg_idx, reg in enumerate(regions):
            page_num = int(reg.get("page", -1))
            rect = reg.get("rect")
            if page_num < 0 or page_num >= total_pages:
                raise ValueError(f"Invalid page index: {page_num}")
            if not isinstance(rect, list) or len(rect) != 4:
                raise ValueError("Region rect must be [x0, y0, x1, y1]")
            x0, y0, x1, y1 = (float(v) for v in rect)
            if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
                raise ValueError(f"Invalid normalized rect: {rect}")

            page = doc[page_num]
            pr = page.rect
            clip = fitz.Rect(
                pr.x0 + x0 * pr.width,
                pr.y0 + y0 * pr.height,
                pr.x0 + x1 * pr.width,
                pr.y0 + y1 * pr.height,
            )
            img_boxes: list[PdfImageBox] = []
            try:
                for im in page.get_image_info():
                    ibb = im.get("bbox")
                    if ibb and fitz.Rect(ibb).intersects(clip):
                        img_boxes.append((float(ibb[0]), float(ibb[1]), float(ibb[2]), float(ibb[3])))
            except Exception:
                pass

            page_dict = page.get_text("dict", clip=clip)
            raw_blocks: list[RawPdfBlock] = []

            for b in page_dict.get("blocks", []):
                if b.get("type") != 0:
                    continue
                bbox = b.get("bbox", [0.0, 0.0, 0.0, 0.0])
                # Track (x0, y0, x1, y1, font_size, lines, serif_chars, sans_chars, bold_chars, italic_chars, total_chars)
                sub_groups: list[tuple[float, float, float, float, float, list[str], int, int, int, int, int]] = []
                cur_font = 0.0
                cur_box = [float(bbox[2]), float(bbox[3]), float(bbox[0]), float(bbox[1])]
                cur_lines: list[str] = []
                serif_chars = sans_chars = bold_chars = italic_chars = total_chars = 0
                for line in b.get("lines", []):
                    size_weights: dict[float, int] = {}
                    l_serif = l_sans = l_bold = l_italic = l_total = 0
                    for sp in line.get("spans", []):
                        stxt = sp.get("text", "").replace("\u00ad", "").strip()
                        if not stxt:
                            continue
                        n = len(stxt)
                        l_total += n
                        sz = round(float(sp.get("size", 0.0) or 0.0) * 2) / 2
                        if sz > 0:
                            size_weights[sz] = size_weights.get(sz, 0) + n
                        fname = (sp.get("font") or "").lower()
                        flags = int(sp.get("flags", 0) or 0)
                        if any(k in fname for k in ("serif", "times", "georgia", "garamond", "minion", "palatino", "charter", "utopia", "century", "book", "antiqua", "cambria")):
                            l_serif += n
                        else:
                            l_sans += n
                        if (flags & 16) or any(k in fname for k in ("bold", "black", "heavy", "semibold", "demi")):
                            l_bold += n
                        if (flags & 2) or any(k in fname for k in ("italic", "oblique", "slant")):
                            l_italic += n
                    line_font = max(size_weights.items(), key=lambda kv: kv[1])[0] if size_weights else 0.0
                    spans = "".join(span.get("text", "") for span in line.get("spans", [])).replace("\u00ad", "").strip()
                    if not spans:
                        continue
                    lbb = line.get("bbox", bbox)
                    if cur_lines and cur_font > 0 and line_font > 0 and abs(line_font - cur_font) >= 1.5:
                        sub_groups.append((cur_box[0], cur_box[1], cur_box[2], cur_box[3], cur_font, cur_lines, serif_chars, sans_chars, bold_chars, italic_chars, total_chars))
                        cur_lines = []
                        cur_box = [float(lbb[0]), float(lbb[1]), float(lbb[2]), float(lbb[3])]
                        serif_chars = sans_chars = bold_chars = italic_chars = total_chars = 0
                        cur_font = line_font
                    else:
                        cur_box[0] = min(cur_box[0], float(lbb[0]))
                        cur_box[1] = min(cur_box[1], float(lbb[1]))
                        cur_box[2] = max(cur_box[2], float(lbb[2]))
                        cur_box[3] = max(cur_box[3], float(lbb[3]))
                    if cur_font == 0.0:
                        cur_font = line_font
                    serif_chars += l_serif
                    sans_chars += l_sans
                    bold_chars += l_bold
                    italic_chars += l_italic
                    total_chars += l_total
                    if cur_lines and cur_lines[-1].endswith("-") and spans[0].islower():
                        cur_lines[-1] = cur_lines[-1][:-1] + spans
                    else:
                        cur_lines.append(spans)
                if cur_lines:
                    sub_groups.append((cur_box[0], cur_box[1], cur_box[2], cur_box[3], cur_font, cur_lines, serif_chars, sans_chars, bold_chars, italic_chars, total_chars))

                for sx0, sy0, sx1, sy1, sg_font, sg_lines, sg_serif, sg_sans, sg_bold, sg_italic, sg_total in sub_groups:
                    joined = " ".join(sg_lines).strip()
                    if joined:
                        sg_family = "serif" if sg_serif > sg_sans else "sans"
                        is_bold = bool(sg_total > 0 and sg_bold >= sg_total * 0.6)
                        is_italic = bool(sg_total > 0 and sg_italic >= sg_total * 0.6)
                        raw_blocks.append((sx0, sy0, sx1, sy1, sg_font, joined, sg_family, is_bold, is_italic))

            hdrs, bodies, sidebars = _split_pdf_layout_streams(
                raw_blocks,
                img_boxes,
                clip.y0,
                clip.y1,
                clip.width,
                clip.height,
                allow_header=(reg_idx == 0 and not header_blocks),
            )
            for blk, role in hdrs:
                if role == "h1_title" and not best_title:
                    best_title = blk[5][:160]
                header_blocks.append(
                    ParsedBlock(
                        tag="h2" if role == "h1_title" else "p",
                        text=blk[5],
                        font_size=round(blk[4], 1) if blk[4] > 0 else None,
                        font_family=blk[6],
                        font_bold=blk[7],
                        font_italic=blk[8],
                        role_hint=role,
                    )
                )

            sorted_body = _sort_column_blocks(bodies, clip.width)
            body_blocks.extend(_stitch_body_blocks(sorted_body, best_title))

            for sb in sidebars:
                sidebar_blocks.append(
                    ParsedBlock(
                        tag="p",
                        text=sb[5],
                        font_size=round(sb[4], 1) if sb[4] > 0 else None,
                        font_family=sb[6],
                        font_bold=sb[7],
                        font_italic=sb[8],
                        role_hint="caption",
                    )
                )

        if not best_title:
            for blk in header_blocks + body_blocks:
                if 2 <= len(blk.text) <= 180 and (blk.font_size or 0) >= 13.0:
                    best_title = blk.text[:160]
                    break

        all_blocks = header_blocks + body_blocks + sidebar_blocks
        return best_title, all_blocks
    finally:
        doc.close()
