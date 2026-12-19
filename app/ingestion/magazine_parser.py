from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF

from app import config
from app.ingestion.figure_extractor import (
    ExtractedFigure,
    crop_pdf_region_asset,
    detect_and_extract_page_figures,
    extract_cover_asset,
    trim_rect_against_text,
)
from app.ingestion.parsers import (
    ParsedBlock,
    ParsedChapter,
    ParsedDocument,
    RawPdfBlock,
    _sort_column_blocks,
    chunk_blocks,
)

_SERIF_HINTS = (
    "serif", "times", "georgia", "garamond", "minion", "palatino",
    "charter", "utopia", "century", "book", "antiqua", "cambria",
)
_BULLET_RE = re.compile(r"^[•▪▸►●◦\u2022]\s*(.+)$")
_TOC_KEYWORDS_RE = re.compile(r"\b(contents|table of contents|inhalt|inhaltsverzeichnis|index)\b", re.IGNORECASE)
_PAGE_NUM_EDGE_RE = re.compile(r"(?:^\s*(\d{1,3})\s+\S|\S\s+(\d{1,3})\s*$|\b(\d{1,3})\s+\d{2}\.\d{2}\.\d{4}\b)")
_TRAILING_DOTS_RE = re.compile(r"[\s.·•]+$")


@dataclass
class PageProfile:
    page_idx: int
    printed_page: int | None
    rect: tuple[float, float, float, float]
    running_header: str = ""
    running_footer: str = ""
    page_kind: str = "content"  # cover|toc|section_divider|opener|content|ad_or_filler|table_dense
    body_chars: int = 0
    max_font: float = 0.0
    median_font: float = 0.0


@dataclass
class MagazineBlock:
    page_idx: int
    bbox: tuple[float, float, float, float]
    text: str
    font_size: float
    font_family: str
    font_name: str
    color_hex: str
    bold: bool
    italic: bool
    is_rotated: bool = False
    role: str = "body"
    rich_text: str | None = None


@dataclass
class TocEntry:
    printed_page: int
    pdf_page_idx: int
    title: str
    is_section: bool = False
    section_name: str = ""


@dataclass
class MagazineArticle:
    idx: int
    section_name: str
    title: str
    start_page: int
    end_page: int
    is_filler: bool = False
    auto_disable: bool = False
    blocks: list[MagazineBlock] = field(default_factory=list)
    figures: list[ExtractedFigure] = field(default_factory=list)


def parse_page_range(page_range: str | None, total_pages: int) -> list[int]:
    """Parse 1-based inclusive range like '10-13' or '1,10-13,16-17' into sorted 0-based indices."""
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


def detect_pdf_mode(pdf_path: Path) -> str:
    """Auto-detect whether a PDF is a magazine_book or standard document."""
    doc = fitz.open(str(pdf_path))
    try:
        n = len(doc)
        if n < 10:
            return "standard"
        step = max(1, n // 12)
        sampled = list(range(0, n, step))[:12]
        full_raster_pages = 0
        display_pages = 0
        for pidx in sampled:
            page = doc[pidx]
            pr = page.rect
            p_area = max(1.0, pr.width * pr.height)
            imgs = page.get_image_info()
            if len(imgs) == 1:
                ibb = imgs[0].get("bbox")
                if ibb:
                    ir = fitz.Rect(ibb)
                    if (ir.width * ir.height) / p_area >= 0.85:
                        full_raster_pages += 1
            d = page.get_text("dict")
            max_sz = 0.0
            for b in d.get("blocks", []):
                if b.get("type") != 0:
                    continue
                for ln in b.get("lines", []):
                    for sp in ln.get("spans", []):
                        sz = float(sp.get("size", 0.0) or 0.0)
                        if sz > max_sz:
                            max_sz = sz
            if max_sz >= 26.0:
                display_pages += 1
        if full_raster_pages >= max(3, len(sampled) // 2) or display_pages >= 3:
            return "magazine_book"
        return "standard"
    finally:
        doc.close()


def _norm_text(s: str) -> str:
    return unicodedata.normalize("NFKC", s or "").replace("\u00ad", "")


def _extract_raw_page_blocks(page: fitz.Page, page_idx: int) -> list[MagazineBlock]:
    """Extract style-homogeneous blocks from a PDF page with rotation, color, and bullet lead-in detection."""
    page_dict = page.get_text("dict")
    out: list[MagazineBlock] = []

    for b in page_dict.get("blocks", []):
        if b.get("type") != 0:
            continue
        bbox = b.get("bbox", [0.0, 0.0, 0.0, 0.0])
        sub_groups: list[dict[str, Any]] = []
        cur: dict[str, Any] | None = None

        for line in b.get("lines", []):
            ldir = line.get("dir", (1.0, 0.0))
            is_rot = abs(float(ldir[0])) < 0.5
            size_w: dict[float, int] = {}
            font_w: dict[str, int] = {}
            color_w: dict[str, int] = {}
            l_serif = l_sans = l_bold = l_ital = l_tot = 0
            span_parts: list[tuple[str, bool]] = []

            for sp in line.get("spans", []):
                raw_t = _norm_text(sp.get("text", ""))
                stxt = raw_t.strip()
                if not stxt:
                    continue
                n = len(stxt)
                l_tot += n
                sz = round(float(sp.get("size", 0.0) or 0.0) * 2) / 2
                if sz > 0:
                    size_w[sz] = size_w.get(sz, 0) + n
                fname = str(sp.get("font") or "")
                fl = fname.lower()
                font_w[fname] = font_w.get(fname, 0) + n
                c_int = int(sp.get("color", 0) or 0)
                chex = f"0x{c_int:06x}"
                color_w[chex] = color_w.get(chex, 0) + n
                flags = int(sp.get("flags", 0) or 0)
                if any(k in fl for k in _SERIF_HINTS):
                    l_serif += n
                else:
                    l_sans += n
                sp_bold = bool((flags & 16) or any(k in fl for k in ("bold", "black", "heavy", "demi", "dmc", "dem", "hvy")))
                sp_ital = bool((flags & 2) or any(k in fl for k in ("italic", "oblique", "slant")))
                if sp_bold:
                    l_bold += n
                if sp_ital:
                    l_ital += n
                span_parts.append((raw_t, sp_bold))

            line_txt = "".join(t for t, _ in span_parts).strip()
            if not line_txt:
                continue
            line_font = max(size_w.items(), key=lambda kv: kv[1])[0] if size_w else 0.0
            line_fname = max(font_w.items(), key=lambda kv: kv[1])[0] if font_w else ""
            line_color = max(color_w.items(), key=lambda kv: kv[1])[0] if color_w else "0x000000"
            lbb = line.get("bbox", bbox)

            split_here = (
                cur is not None
                and (
                    (cur["font"] > 0 and line_font > 0 and abs(line_font - cur["font"]) >= 1.5)
                    or (cur["is_rot"] != is_rot)
                )
            )
            if cur is None or split_here:
                if cur is not None:
                    sub_groups.append(cur)
                cur = {
                    "box": [float(lbb[0]), float(lbb[1]), float(lbb[2]), float(lbb[3])],
                    "font": line_font,
                    "fname": line_fname,
                    "color": line_color,
                    "is_rot": is_rot,
                    "lines": [line_txt],
                    "first_spans": span_parts,
                    "serif": l_serif,
                    "sans": l_sans,
                    "bold": l_bold,
                    "ital": l_ital,
                    "tot": l_tot,
                }
            else:
                cur["box"][0] = min(cur["box"][0], float(lbb[0]))
                cur["box"][1] = min(cur["box"][1], float(lbb[1]))
                cur["box"][2] = max(cur["box"][2], float(lbb[2]))
                cur["box"][3] = max(cur["box"][3], float(lbb[3]))
                cur["serif"] += l_serif
                cur["sans"] += l_sans
                cur["bold"] += l_bold
                cur["ital"] += l_ital
                cur["tot"] += l_tot
                if cur["lines"][-1].endswith("-") and line_txt[0].islower():
                    cur["lines"][-1] = cur["lines"][-1][:-1] + line_txt
                else:
                    cur["lines"].append(line_txt)
        if cur is not None:
            sub_groups.append(cur)

        for sg in sub_groups:
            joined = re.sub(r"\s+", " ", " ".join(sg["lines"])).strip()
            if not joined:
                continue
            fam = "serif" if sg["serif"] > sg["sans"] else "sans"
            tot = max(1, sg["tot"])
            is_bold = sg["bold"] >= tot * 0.6
            is_ital = sg["ital"] >= tot * 0.6
            rich_text: str | None = None
            bm = _BULLET_RE.match(joined)
            if bm:
                item_body = bm.group(1).strip()
                m_lead = re.match(r"^([^.!?]{2,60}[.:])\s+(.+)$", item_body)
                if m_lead and any(sb for _t, sb in sg["first_spans"][:3]):
                    rich_text = f"<strong>{m_lead.group(1)}</strong> {m_lead.group(2)}"
            out.append(
                MagazineBlock(
                    page_idx=page_idx,
                    bbox=(sg["box"][0], sg["box"][1], sg["box"][2], sg["box"][3]),
                    text=joined,
                    font_size=sg["font"],
                    font_family=fam,
                    font_name=sg["fname"],
                    color_hex=sg["color"],
                    bold=is_bold,
                    italic=is_ital,
                    is_rotated=sg["is_rot"],
                    rich_text=rich_text,
                )
            )
    return out


def _normalize_chrome_pattern(text: str) -> str:
    return re.sub(r"\d+", "#", text.strip().upper())


def _extract_edge_page_num(text: str) -> int | None:
    m = _PAGE_NUM_EDGE_RE.search(text.strip())
    if not m:
        return None
    for grp in m.groups():
        if grp and grp.isdigit():
            val = int(grp)
            if 1 <= val <= 999:
                return val
    return None


def _parse_visual_toc(
    doc: fitz.Document,
    all_page_blocks: list[list[MagazineBlock]],
    page_offset: int,
) -> tuple[list[int], list[TocEntry]]:
    """Parse visual TOC from the first 12 pages (supports Harvard '<num> <Title>' & Stern '<Title> <num>')."""
    total_pages = len(doc)
    toc_pages: list[int] = []
    entries: list[TocEntry] = []

    for pidx in range(min(12, total_pages)):
        raw = _norm_text(doc[pidx].get_text("text") or "")
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        if len(lines) < 8:
            continue
        parsed_here: list[tuple[int, str]] = []
        i = 0
        while i < len(lines):
            ln = lines[i]
            # Pattern 1: '10 The Four Sleep Stages' or '24 CAN'T SLEEP?'
            m_same = re.match(r'^(\d{1,3})\s+([A-Za-zА-ЯІЇЄҐÄÖÜäöüß"\'«“].{2,140})$', ln)
            if m_same:
                pnum = int(m_same.group(1))
                title = _TRAILING_DOTS_RE.sub("", m_same.group(2))
                if (
                    i + 1 < len(lines)
                    and not re.match(r"^\d{1,3}\b", lines[i + 1])
                    and title.isupper()
                    and lines[i + 1].rstrip(" .").isupper()
                    and len(lines[i + 1]) <= 60
                ):
                    title = f"{title} {_TRAILING_DOTS_RE.sub('', lines[i + 1])}".strip()
                    i += 1
                if 2 <= pnum <= total_pages + 10 and not re.match(r"^(19|20)\d{2}\b", ln):
                    parsed_here.append((pnum, title))
                i += 1
                continue

            # Pattern 2: standalone number on line i, title on line i+1 (Harvard p.5)
            if ln.isdigit() and i + 1 < len(lines):
                pnum = int(ln)
                nxt = _TRAILING_DOTS_RE.sub("", lines[i + 1])
                if (
                    2 <= pnum <= total_pages + 10
                    and not nxt.isdigit()
                    and len(nxt) >= 3
                    and not re.search(r"©|all rights reserved|medical content", nxt, re.I)
                ):
                    parsed_here.append((pnum, nxt))
                    i += 2
                    continue

            # Pattern 3: title on line i, standalone number on line i+1 (Stern p.6)
            if not ln.isdigit() and len(ln) >= 4 and i + 1 < len(lines) and lines[i + 1].isdigit():
                pnum = int(lines[i + 1])
                if 2 <= pnum <= total_pages + 10 and not _TOC_KEYWORDS_RE.fullmatch(ln.strip()):
                    parsed_here.append((pnum, _TRAILING_DOTS_RE.sub("", ln)))
                    i += 2
                    continue

            # Pattern 4: '... Seite 20'
            m_seite = re.search(r"^(.{4,120}?)\s+Seite\s+(\d{1,3})$", ln)
            if m_seite:
                pnum = int(m_seite.group(2))
                if 2 <= pnum <= total_pages + 10:
                    parsed_here.append((pnum, m_seite.group(1).strip()))
            i += 1

        distinct_nums = {p for p, _ in parsed_here}
        if len(distinct_nums) >= 5:
            toc_pages.append(pidx)
            cur_section = ""
            seen_pages: set[int] = set()
            for pnum, title in parsed_here:
                if pnum in seen_pages:
                    continue
                seen_pages.add(pnum)
                pdf_idx = max(0, min(total_pages - 1, pnum + page_offset - 1))
                letters = [c for c in title if c.isalpha()]
                is_sec = bool(letters and sum(1 for c in letters if c.isupper()) / len(letters) >= 0.85 and len(title) >= 6)
                if is_sec:
                    cur_section = title.title()
                entries.append(
                    TocEntry(
                        printed_page=pnum,
                        pdf_page_idx=pdf_idx,
                        title=title,
                        is_section=is_sec,
                        section_name=cur_section,
                    )
                )
            if len(toc_pages) >= 2:
                break
    return toc_pages, entries


def _profile_document(
    doc: fitz.Document,
) -> tuple[float, str, int, list[int], list[TocEntry], list[PageProfile], list[list[MagazineBlock]]]:
    total_pages = len(doc)
    all_blocks: list[list[MagazineBlock]] = []
    size_weights: dict[float, int] = {}
    fam_weights: dict[str, int] = {}
    edge_patterns: dict[str, int] = {}
    offsets: list[int] = []

    for pidx in range(total_pages):
        page = doc[pidx]
        pr = page.rect
        blks = _extract_raw_page_blocks(page, pidx)
        all_blocks.append(blks)
        top_cut = pr.y0 + pr.height * 0.065
        bot_cut = pr.y0 + pr.height * 0.935
        for b in blks:
            if b.is_rotated:
                continue
            if b.bbox[3] <= top_cut or b.bbox[1] >= bot_cut:
                pat = _normalize_chrome_pattern(b.text)
                edge_patterns[pat] = edge_patterns.get(pat, 0) + 1
                pnum = _extract_edge_page_num(b.text)
                if pnum is not None and abs((pidx + 1) - pnum) <= 10:
                    offsets.append((pidx + 1) - pnum)
                continue
            n = len(b.text)
            if n >= 8 and b.font_size > 0:
                size_weights[b.font_size] = size_weights.get(b.font_size, 0) + n
                fam_weights[b.font_family] = fam_weights.get(b.font_family, 0) + n

    doc_body_font = max(size_weights.items(), key=lambda kv: kv[1])[0] if size_weights else 9.0
    doc_body_family = max(fam_weights.items(), key=lambda kv: kv[1])[0] if fam_weights else "sans"
    if offsets:
        offsets.sort()
        page_offset = offsets[len(offsets) // 2]
    else:
        page_offset = 0

    chrome_threshold = max(2, int(total_pages * 0.15))
    repeating_chrome = {pat for pat, cnt in edge_patterns.items() if cnt >= chrome_threshold}

    toc_pages, toc_entries = _parse_visual_toc(doc, all_blocks, page_offset)
    toc_set = set(toc_pages)

    profiles: list[PageProfile] = []
    for pidx in range(total_pages):
        pr = doc[pidx].rect
        top_cut = pr.y0 + pr.height * 0.065
        bot_cut = pr.y0 + pr.height * 0.935
        run_hdr = ""
        run_ftr = ""
        printed_page: int | None = None
        content_chars = 0
        max_font = 0.0
        font_samples: list[float] = []

        for b in all_blocks[pidx]:
            if b.is_rotated and b.font_size <= doc_body_font * 0.85:
                b.role = "running_chrome"
                continue
            is_top = b.bbox[3] <= top_cut
            is_bot = b.bbox[1] >= bot_cut
            if is_top or is_bot:
                pat = _normalize_chrome_pattern(b.text)
                pnum = _extract_edge_page_num(b.text)
                if pat in repeating_chrome or pnum is not None or len(b.text) <= 45:
                    b.role = "running_chrome"
                    if is_top and not run_hdr:
                        run_hdr = b.text
                    if is_bot and not run_ftr:
                        run_ftr = b.text
                    if pnum is not None and printed_page is None:
                        printed_page = pnum
                    continue
            content_chars += len(b.text)
            if b.font_size > max_font:
                max_font = b.font_size
            font_samples.extend([b.font_size] * max(1, len(b.text) // 40))

        font_samples.sort()
        med_font = font_samples[len(font_samples) // 2] if font_samples else doc_body_font

        if pidx == 0:
            kind = "cover"
        elif pidx in toc_set:
            kind = "toc"
        elif max_font >= max(doc_body_font * 5.8, 60.0) and content_chars < 1500:
            kind = "section_divider"
        elif max_font >= max(doc_body_font * 2.8, 28.0):
            kind = "opener"
        elif content_chars < 120:
            kind = "ad_or_filler"
        elif content_chars >= 400 and med_font <= doc_body_font * 0.78:
            kind = "table_dense"
        else:
            kind = "content"

        profiles.append(
            PageProfile(
                page_idx=pidx,
                printed_page=printed_page,
                rect=(pr.x0, pr.y0, pr.x1, pr.y1),
                running_header=run_hdr,
                running_footer=run_ftr,
                page_kind=kind,
                body_chars=content_chars,
                max_font=max_font,
                median_font=med_font,
            )
        )

    return doc_body_font, doc_body_family, page_offset, toc_pages, toc_entries, profiles, all_blocks


def _detect_panels_on_page(
    blocks: list[MagazineBlock],
    doc_body_font: float,
    page_rect: fitz.Rect,
    content_rect: fitz.Rect,
) -> tuple[list[tuple[fitz.Rect, list[MagazineBlock]]], list[list[MagazineBlock]], set[int]]:
    """Identify Infographic Panels (e.g. EEG p.13) vs Text Sidebars (p.17, p.21)."""
    infographics: list[tuple[fitz.Rect, list[MagazineBlock]]] = []
    sidebars: list[list[MagazineBlock]] = []
    consumed: set[int] = set()

    title_idxs = [
        i
        for i, b in enumerate(blocks)
        if b.role != "running_chrome"
        and doc_body_font * 1.75 <= b.font_size < max(doc_body_font * 2.75, 28.0)
        and len(b.text) <= 100
        and (
            b.bold
            or b.text.isupper()
            or (b.color_hex == "0xffffff" and len(b.text) <= 55 and not b.text.rstrip().endswith("."))
        )
    ]

    for ti in title_idxs:
        if ti in consumed:
            continue
        tb = blocks[ti]
        tx0, ty0, tx1, ty1 = tb.bbox
        if (tx1 - tx0) < page_rect.width * 0.18:
            continue

        band_x0 = tx0 - 18.0
        band_x1 = max(tx1 + 45.0, page_rect.x1 - 30.0) if tx0 > page_rect.width * 0.35 else tx1 + 25.0
        group_idxs = [ti]
        for j, cand in enumerate(blocks):
            if j == ti or j in consumed or cand.role == "running_chrome":
                continue
            cx0, cy0, cx1, cy1 = cand.bbox
            if cy0 < ty0 - 5.0:
                continue
            if cx0 >= band_x0 and cx1 <= band_x1 + 20.0:
                if (
                    abs(cand.font_size - doc_body_font) <= 0.3
                    and cand.color_hex != "0xffffff"
                    and not cand.bold
                    and len(cand.text) > 180
                    and (cy0 - ty1) > 260.0
                ):
                    continue
                group_idxs.append(j)

        if len(group_idxs) < 2:
            continue

        group_blks = [blocks[i] for i in group_idxs]
        non_title = group_blks[1:]
        px0 = min(b.bbox[0] for b in group_blks)
        py0 = min(b.bbox[1] for b in group_blks)
        px1 = max(b.bbox[2] for b in group_blks)
        py1 = max(b.bbox[3] for b in group_blks)
        panel_area = max(1.0, (px1 - px0) * (py1 - py0))
        text_area = sum(max(1.0, (b.bbox[2] - b.bbox[0]) * (b.bbox[3] - b.bbox[1])) for b in group_blks)
        fill_ratio = text_area / panel_area

        lengths = sorted(len(b.text) for b in non_title)
        med_len = lengths[len(lengths) // 2] if lengths else 0
        short_labels = sum(1 for b in non_title if len(b.text) <= 55)

        is_infographic = (
            short_labels >= 4
            and med_len <= 55
            and fill_ratio < 0.28
            and panel_area >= (content_rect.width * content_rect.height) * 0.11
        )
        consumed.update(group_idxs)
        if is_infographic:
            pad_bot = min(72.0, max(18.0, content_rect.y1 - py1))
            panel_rect = fitz.Rect(
                max(content_rect.x0, px0 - 12.0),
                max(content_rect.y0, py0 - 10.0),
                min(content_rect.x1, px1 + 12.0),
                min(content_rect.y1, py1 + pad_bot),
            )
            infographics.append((panel_rect, group_blks))
        else:
            sidebars.append(group_blks)

    return infographics, sidebars, consumed


def _stitch_cross_page_blocks(blocks: list[ParsedBlock]) -> list[ParsedBlock]:
    """Stitch body paragraphs split across consecutive pages."""
    if not blocks:
        return []
    out: list[ParsedBlock] = [blocks[0]]
    for cur in blocks[1:]:
        prev = out[-1]
        can_stitch = (
            cur.tag == "p"
            and prev.tag == "p"
            and (cur.role_hint or "body") == "body"
            and (prev.role_hint or "body") == "body"
            and bool(cur.text)
            and cur.text[0].islower()
            and not cur.images
        )
        if can_stitch:
            if prev.text.endswith("-"):
                prev.text = prev.text[:-1] + cur.text
                continue
            if not prev.text.rstrip().endswith((".", "!", "?", "»", '"', "”", "…", ":")):
                prev.text = f"{prev.text} {cur.text}"
                continue
        out.append(cur)
    return out


def _segment_phase1_articles(
    total_pages: int,
    selected_pages: list[int],
    profiles: list[PageProfile],
    toc_entries: list[TocEntry],
    all_blocks: list[list[MagazineBlock]],
    doc_body_font: float,
) -> tuple[list[MagazineArticle], list[int]]:
    """Group selected pages into structured chapters using TOC + opener typography."""
    starts: dict[int, tuple[str, str, bool]] = {}
    for te in toc_entries:
        starts[te.pdf_page_idx] = (te.title, te.section_name, te.is_section)

    for prof in profiles:
        if prof.page_kind == "opener" and prof.page_idx not in starts:
            top_blks = [b for b in all_blocks[prof.page_idx] if b.role != "running_chrome" and b.font_size >= doc_body_font * 2.5]
            t = " ".join(b.text for b in sorted(top_blks, key=lambda x: x.bbox[1]))[:140] or f"Сторінка {prof.page_idx + 1}"
            starts[prof.page_idx] = (t, prof.running_header, False)

    page_chapter_owner: list[tuple[int, str, str]] = []
    cur_start = -1
    cur_title = "Вступ"
    cur_section = ""
    for pidx in range(total_pages):
        if pidx in starts:
            t, sec, is_div = starts[pidx]
            if is_div:
                cur_section = t.title()
            cur_start = pidx
            cur_title = t
            if sec and not is_div:
                cur_section = sec
        page_chapter_owner.append((cur_start, cur_title, cur_section))

    articles: list[MagazineArticle] = []
    skipped_pages: list[int] = []
    by_owner: dict[int, list[int]] = {}
    owner_order: list[int] = []

    for pidx in selected_pages:
        prof = profiles[pidx]
        if prof.page_kind in ("cover", "toc", "ad_or_filler"):
            skipped_pages.append(pidx + 1)
            continue
        if prof.page_kind == "section_divider" and prof.body_chars < 220:
            skipped_pages.append(pidx + 1)
            continue
        owner_id, _t, _s = page_chapter_owner[pidx]
        if owner_id not in by_owner:
            by_owner[owner_id] = []
            owner_order.append(owner_id)
        by_owner[owner_id].append(pidx)

    for art_idx, owner_id in enumerate(owner_order):
        p_list = by_owner[owner_id]
        _, ch_title, ch_sec = page_chapter_owner[p_list[0]]
        if owner_id >= 0 and p_list[0] > owner_id:
            ch_title = f"{ch_title} (стор. {p_list[0] + 1}-{p_list[-1] + 1})"
        articles.append(
            MagazineArticle(
                idx=art_idx,
                section_name=ch_sec,
                title=ch_title,
                start_page=p_list[0],
                end_page=p_list[-1],
                is_filler=False,
                auto_disable=False,
            )
        )
    return articles, skipped_pages


def _segment_phase2_multi_articles(
    total_pages: int,
    selected_pages: list[int],
    profiles: list[PageProfile],
    toc_entries: list[TocEntry],
    all_blocks: list[list[MagazineBlock]],
    doc_body_font: float,
) -> tuple[list[MagazineArticle], list[int]]:
    """Phase 2 hook for multi-article magazines (e.g. Der Stern): TOC anchors + auto-disable dense tables."""
    articles, skipped = _segment_phase1_articles(
        total_pages, selected_pages, profiles, toc_entries, all_blocks, doc_body_font
    )
    selected_set = set(selected_pages)
    for art in articles:
        kinds = {profiles[p].page_kind for p in range(art.start_page, art.end_page + 1) if p in selected_set}
        if kinds == {"table_dense"}:
            art.is_filler = True
            art.auto_disable = True
    return articles, skipped


def _build_chapter_blocks_and_figures(
    doc: fitz.Document,
    art: MagazineArticle,
    pages_in_art: list[int],
    profiles: list[PageProfile],
    all_blocks: list[list[MagazineBlock]],
    doc_body_font: float,
    assets_dir: Path | None,
) -> tuple[list[ParsedBlock], list[ExtractedFigure]]:
    header_out: list[ParsedBlock] = []
    body_out: list[ParsedBlock] = []
    info_out: list[ParsedBlock] = []
    pullquote_out: list[ParsedBlock] = []
    sidebar_out: list[ParsedBlock] = []
    caption_out: list[ParsedBlock] = []
    figures: list[ExtractedFigure] = []

    for pidx in pages_in_art:
        page = doc[pidx]
        pr = page.rect
        prof = profiles[pidx]
        content_rect = fitz.Rect(pr.x0 + 18.0, pr.y0 + pr.height * 0.065, pr.x1 - 18.0, pr.y0 + pr.height * 0.935)
        p_blks = [b for b in all_blocks[pidx] if b.role != "running_chrome"]
        is_opener = prof.page_kind in ("opener", "section_divider")
        is_chapter_head = is_opener or (pidx == art.start_page and prof.max_font >= max(doc_body_font * 2.4, 24.0))

        info_panels, sidebars, consumed = _detect_panels_on_page(p_blks, doc_body_font, pr, content_rect)
        exclude_rects: list[tuple[float, float, float, float]] = []
        remaining_body_bboxes = [b.bbox for i, b in enumerate(p_blks) if i not in consumed]

        page_info_blocks: list[ParsedBlock] = []
        for idx_inf, (panel_rect, grp) in enumerate(info_panels):
            trimmed = trim_rect_against_text(panel_rect, remaining_body_bboxes, pad=6.0)
            exclude_rects.append((trimmed.x0, trimmed.y0, trimmed.x1, trimmed.y1))
            fig: ExtractedFigure | None = None
            if assets_dir is not None:
                fig = crop_pdf_region_asset(
                    page,
                    trimmed,
                    assets_dir,
                    f"p{pidx + 1}_infographic_{idx_inf}.jpg",
                    "infographic",
                )
            if fig:
                figures.append(fig)
            grp_sorted = sorted(grp, key=lambda b: (b.bbox[1], b.bbox[0]))
            legend_lines = [b.text for b in grp_sorted]
            imgs_meta = (
                [{"href": fig.rel_path, "alt": grp_sorted[0].text[:120], "position": "before", "kind": "infographic"}]
                if fig
                else []
            )
            page_info_blocks.append(
                ParsedBlock(
                    tag="p",
                    text="\n".join(legend_lines),
                    font_size=round(grp_sorted[0].font_size, 1),
                    font_family=grp_sorted[0].font_family,
                    role_hint="diagram_legend",
                    images=imgs_meta,
                )
            )

        for sb_grp in sidebars:
            sb_title = sb_grp[0]
            sb_rest = sb_grp[1:]
            sidebar_out.append(
                ParsedBlock(
                    tag="h3",
                    text=sb_title.text,
                    font_size=round(sb_title.font_size, 1),
                    font_family=sb_title.font_family,
                    font_bold=True,
                    role_hint="sidebar_title",
                )
            )
            raw_sb: list[RawPdfBlock] = [
                (b.bbox[0], b.bbox[1], b.bbox[2], b.bbox[3], b.font_size, b.rich_text or b.text, b.font_family, b.bold, b.italic)
                for b in sb_rest
            ]
            sb_w = max(1.0, max(b.bbox[2] for b in sb_grp) - min(b.bbox[0] for b in sb_grp))
            for sz, txt, fam, bld, itl in _sort_column_blocks(raw_sb, sb_w):
                sidebar_out.append(
                    ParsedBlock(
                        tag="p",
                        text=txt,
                        font_size=round(sz, 1),
                        font_family=fam,
                        font_bold=bld,
                        font_italic=itl,
                        role_hint="sidebar_body",
                    )
                )

        page_captions: list[MagazineBlock] = []
        page_pullquotes: list[MagazineBlock] = []
        raw_body: list[RawPdfBlock] = []
        opener_hdrs: list[tuple[MagazineBlock, str]] = []

        for i, b in enumerate(p_blks):
            if i in consumed:
                continue
            if is_chapter_head and b.font_size >= max(doc_body_font * 2.4, 24.0):
                opener_hdrs.append((b, "h1_title"))
                continue
            if is_chapter_head and b.font_size >= doc_body_font * 1.35 and len(b.text) <= 400:
                opener_hdrs.append((b, "lead"))
                continue
            if not is_chapter_head and doc_body_font * 1.75 <= b.font_size < max(doc_body_font * 2.75, 28.0) and len(b.text) <= 350:
                page_pullquotes.append(b)
                continue
            if b.font_size <= doc_body_font * 0.89 and len(b.text) <= 450:
                page_captions.append(b)
                continue
            if b.font_size >= doc_body_font * 1.25 and len(b.text) <= 160:
                raw_body.append((b.bbox[0], b.bbox[1], b.bbox[2], b.bbox[3], b.font_size, f"\u0001H3\u0001{b.text}", b.font_family, b.bold, b.italic))
                continue
            bm = _BULLET_RE.match(b.text)
            if bm:
                li_txt = b.rich_text or bm.group(1).strip()
                raw_body.append((b.bbox[0], b.bbox[1], b.bbox[2], b.bbox[3], b.font_size, f"\u0001LI\u0001{li_txt}", b.font_family, b.bold, b.italic))
                continue
            raw_body.append((b.bbox[0], b.bbox[1], b.bbox[2], b.bbox[3], b.font_size, b.text, b.font_family, b.bold, b.italic))

        page_figs: list[ExtractedFigure] = []
        if assets_dir is not None and prof.page_kind not in ("ad_or_filler", "toc", "table_dense"):
            all_text_boxes = [b.bbox for b in p_blks]
            page_figs = detect_and_extract_page_figures(
                page,
                pidx,
                all_text_boxes,
                content_rect,
                assets_dir,
                is_opener=is_opener,
                exclude_rects=exclude_rects,
                max_figures=1 if is_opener else 2,
            )
            figures.extend(page_figs)

        used_caps: set[int] = set()
        for fig in page_figs:
            fx0 = pr.x0 + fig.bbox_norm[0] * pr.width
            fy0 = pr.y0 + fig.bbox_norm[1] * pr.height
            fx1 = pr.x0 + fig.bbox_norm[2] * pr.width
            fy1 = pr.y0 + fig.bbox_norm[3] * pr.height
            for ci, cap in enumerate(page_captions):
                if ci in used_caps:
                    continue
                cx0, cy0, cx1, cy1 = cap.bbox
                dist_x = max(0.0, cx0 - fx1, fx0 - cx1)
                dist_y = max(0.0, cy0 - fy1, fy0 - cy1)
                if dist_x <= 40.0 and dist_y <= 40.0:
                    fig.caption_text = cap.text
                    used_caps.add(ci)
                    break

        opener_hdrs.sort(key=lambda kv: (0 if kv[1] == "h1_title" else 1, kv[0].bbox[1]))
        for idx_h, (hb, hrole) in enumerate(opener_hdrs):
            imgs_here: list[dict[str, str]] = []
            if idx_h == len(opener_hdrs) - 1 and is_opener and page_figs:
                imgs_here = [
                    {"href": f.rel_path, "alt": hb.text[:100], "position": "after", "kind": f.kind, "caption": f.caption_text or ""}
                    for f in page_figs
                ]
                page_figs = []
            header_out.append(
                ParsedBlock(
                    tag="h1" if hrole == "h1_title" else "p",
                    text=hb.text,
                    font_size=round(hb.font_size, 1),
                    font_family=hb.font_family,
                    font_bold=hb.bold,
                    font_italic=hb.italic,
                    role_hint=hrole,
                    images=imgs_here,
                )
            )

        page_body_blocks: list[ParsedBlock] = []
        for sz, txt, fam, bld, itl in _sort_column_blocks(raw_body, content_rect.width):
            if txt.startswith("\u0001H3\u0001"):
                page_body_blocks.append(ParsedBlock(tag="h3", text=txt[4:], font_size=round(sz, 1), font_family=fam, font_bold=True, role_hint="subheading"))
            elif txt.startswith("\u0001LI\u0001"):
                page_body_blocks.append(ParsedBlock(tag="li", text=txt[4:], font_size=round(sz, 1), font_family=fam, role_hint="body"))
            else:
                if page_body_blocks and txt and txt[0].islower():
                    prev = page_body_blocks[-1]
                    if len(prev.text) == 1 and prev.text.isalpha():
                        prev.text = prev.text + txt
                        prev.font_size = round(sz, 1)
                        continue
                    if prev.tag == "p" and (prev.role_hint or "body") == "body":
                        if prev.text.endswith("-"):
                            prev.text = prev.text[:-1] + txt
                            continue
                        if not prev.text.rstrip().endswith((".", "!", "?", "»", '"', "”", "…", ":")):
                            prev.text = f"{prev.text} {txt}"
                            continue
                page_body_blocks.append(ParsedBlock(tag="p", text=txt, font_size=round(sz, 1), font_family=fam, font_bold=bld, font_italic=itl, role_hint="body"))

        if page_figs:
            fig_dicts = [{"href": f.rel_path, "alt": art.title[:100], "position": "after", "kind": f.kind, "caption": f.caption_text or ""} for f in page_figs]
            if page_body_blocks:
                page_body_blocks[-1].images.extend(fig_dicts)
            elif header_out:
                header_out[-1].images.extend(fig_dicts)

        body_out.extend(page_body_blocks)

        for pq in page_pullquotes:
            pullquote_out.append(
                ParsedBlock(
                    tag="blockquote",
                    text=pq.text,
                    font_size=round(pq.font_size, 1),
                    font_family=pq.font_family,
                    font_italic=True,
                    role_hint="pullquote",
                )
            )

        info_out.extend(page_info_blocks)

        for ci, cap in enumerate(page_captions):
            if ci in used_caps:
                continue
            caption_out.append(
                ParsedBlock(
                    tag="p",
                    text=cap.text,
                    font_size=round(cap.font_size, 1),
                    font_family=cap.font_family,
                    font_italic=cap.italic,
                    role_hint="caption",
                )
            )

    stitched_body = _stitch_cross_page_blocks(body_out)
    return header_out + stitched_body + info_out + pullquote_out + sidebar_out + caption_out, figures


def parse_magazine_pdf(
    file_path: Path,
    fallback_title: str = "PDF журнал",
    *,
    mode: str = "magazine_book",
    target_chars: int | None = None,
    page_range: str | None = None,
    assets_dir: Path | None = None,
) -> ParsedDocument:
    """Full magazine/book-magazine PDF parser with selective figure extraction & page_range support."""
    if target_chars is None:
        target_chars = config.CHUNK_TARGET_CHARS
    doc = fitz.open(str(file_path))
    try:
        total_pages = len(doc)
        if total_pages > config.MAX_PDF_PAGES:
            raise ValueError(f"PDF exceeds maximum page limit ({total_pages} > {config.MAX_PDF_PAGES})")

        selected_pages = parse_page_range(page_range, total_pages)
        doc_body_font, _fam, page_offset, toc_pages, toc_entries, profiles, all_blocks = _profile_document(doc)

        total_sel_chars = sum(profiles[p].body_chars for p in selected_pages)
        warning: str | None = None
        if selected_pages and (total_sel_chars / len(selected_pages)) < 50:
            warning = "Схоже на скан-PDF або обрані лише ілюстративні сторінки без тексту."

        cover_asset: str | None = None
        if assets_dir is not None:
            cov = extract_cover_asset(doc, assets_dir)
            if cov is not None:
                cover_asset = cov.rel_path

        if mode == "magazine_multi":
            articles, skipped_pages = _segment_phase2_multi_articles(
                total_pages, selected_pages, profiles, toc_entries, all_blocks, doc_body_font
            )
        else:
            articles, skipped_pages = _segment_phase1_articles(
                total_pages, selected_pages, profiles, toc_entries, all_blocks, doc_body_font
            )

        chapters: list[ParsedChapter] = []
        selected_set = set(selected_pages)
        for art in articles:
            art_pages = [p for p in range(art.start_page, art.end_page + 1) if p in selected_set]
            blocks, figs = _build_chapter_blocks_and_figures(
                doc, art, art_pages, profiles, all_blocks, doc_body_font, assets_dir
            )
            chunks = chunk_blocks(blocks, target_chars=target_chars)
            if not chunks:
                continue
            chapters.append(
                ParsedChapter(
                    idx=len(chapters),
                    title=art.title[:160],
                    chunks=chunks,
                    meta={
                        "is_frontmatter": art.is_filler,
                        "auto_disable": art.auto_disable,
                        "section_name": art.section_name,
                        "start_page": art.start_page + 1,
                        "end_page": art.end_page + 1,
                        "figures": [asdict(f) for f in figs],
                    },
                )
            )

        pdf_meta = doc.metadata or {}
        title = (pdf_meta.get("title") or "").strip() or fallback_title
        if page_range and page_range.strip():
            title = f"{title} [p.{page_range.strip()}]"
        author = (pdf_meta.get("author") or "").strip() or None
        return ParsedDocument(
            title=title[:160],
            author=author,
            chapters=chapters,
            warning=warning,
            meta={
                "pdf_mode": mode,
                "page_range": page_range,
                "cover_asset": cover_asset,
                "page_offset": page_offset,
                "doc_body_font": doc_body_font,
                "toc_pages": [p + 1 for p in toc_pages],
                "skipped_pages": skipped_pages,
                "total_pdf_pages": total_pages,
            },
        )
    finally:
        doc.close()
