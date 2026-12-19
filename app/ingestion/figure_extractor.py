from __future__ import annotations

import math
import os
import uuid
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image, ImageFilter

from app.core.security import ensure_within_dir

_GRID_W = 60
_GRID_H = 80
_CELL_PX = 3


@dataclass
class ExtractedFigure:
    asset_id: str
    page_idx: int
    bbox_norm: tuple[float, float, float, float]
    kind: str  # 'cover' | 'opener_art' | 'photo' | 'infographic'
    caption_text: str | None = None
    width: int = 0
    height: int = 0
    rel_path: str = ""


def _pixmap_to_rgb_image(pix: fitz.Pixmap) -> Image.Image:
    work = pix
    if work.n - work.alpha > 3:
        work = fitz.Pixmap(fitz.csRGB, work)
    if work.alpha:
        work = fitz.Pixmap(work, 0)
    return Image.frombytes("RGB", (work.width, work.height), work.samples)


def _save_pixmap_jpeg(
    pix: fitz.Pixmap,
    dest_path: Path,
    *,
    max_dim: int = 1400,
    quality: int = 82,
) -> tuple[int, int]:
    """Resize and atomically save a PyMuPDF Pixmap as JPEG inside dest_path.parent."""
    img = _pixmap_to_rgb_image(pix)
    w, h = img.size
    if max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        img = img.resize((nw, nh), Image.Resampling.LANCZOS)
        w, h = nw, nh

    base_dir = dest_path.parent
    base_dir.mkdir(parents=True, exist_ok=True)
    if not ensure_within_dir(dest_path, base_dir):
        raise ValueError(f"Unsafe asset destination: {dest_path}")
    tmp_path = dest_path.with_name(f".{dest_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        img.save(tmp_path, format="JPEG", quality=quality, optimize=True)
        os.replace(tmp_path, dest_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return w, h


def extract_cover_asset(
    doc: fitz.Document,
    out_dir: Path,
    *,
    max_dim: int = 1000,
    quality: int = 85,
) -> ExtractedFigure | None:
    """Render page 0 of the PDF as the project cover JPEG asset."""
    if len(doc) == 0:
        return None
    page = doc[0]
    if page.rect.width <= 1 or page.rect.height <= 1:
        return None
    scale = min(2.0, max_dim / max(1.0, max(page.rect.width, page.rect.height)))
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
    asset_id = "cover.jpg"
    w, h = _save_pixmap_jpeg(pix, out_dir / asset_id, max_dim=max_dim, quality=quality)
    return ExtractedFigure(
        asset_id=asset_id,
        page_idx=0,
        bbox_norm=(0.0, 0.0, 1.0, 1.0),
        kind="cover",
        caption_text=None,
        width=w,
        height=h,
        rel_path=asset_id,
    )


def trim_rect_against_text(
    rect: fitz.Rect,
    text_bboxes: list[tuple[float, float, float, float]],
    pad: float = 4.0,
) -> fitz.Rect:
    """Shrink a panel rect minimally along the side where it touches outside body columns."""
    r = fitz.Rect(rect)
    for tx0, ty0, tx1, ty1 in text_bboxes:
        tb = fitz.Rect(tx0 - pad, ty0 - pad, tx1 + pad, ty1 + pad)
        if not r.intersects(tb):
            continue
        if tb.x0 < r.x0 and tb.x1 < r.x1:
            r.x0 = max(r.x0, tb.x1)
        elif tb.x1 > r.x1 and tb.x0 > r.x0:
            r.x1 = min(r.x1, tb.x0)
        elif tb.y0 < r.y0 and tb.y1 < r.y1:
            r.y0 = max(r.y0, tb.y1)
        elif tb.y1 > r.y1 and tb.y0 > r.y0:
            r.y1 = min(r.y1, tb.y0)
    return r


def crop_pdf_region_asset(
    page: fitz.Page,
    clip_rect: fitz.Rect,
    out_dir: Path,
    asset_id: str,
    kind: str,
    *,
    caption_text: str | None = None,
    max_dim: int = 1400,
    quality: int = 82,
) -> ExtractedFigure | None:
    """Crop a validated PDF region at 2x resolution and save it as a project asset."""
    pr = page.rect
    rect = fitz.Rect(clip_rect) & pr
    if rect.is_empty or rect.width < 24.0 or rect.height < 24.0:
        return None
    scale = min(2.0, max_dim / max(1.0, max(rect.width, rect.height)))
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=rect, alpha=False)
    w, h = _save_pixmap_jpeg(pix, out_dir / asset_id, max_dim=max_dim, quality=quality)
    bbox_norm = (
        round((rect.x0 - pr.x0) / max(1.0, pr.width), 4),
        round((rect.y0 - pr.y0) / max(1.0, pr.height), 4),
        round((rect.x1 - pr.x0) / max(1.0, pr.width), 4),
        round((rect.y1 - pr.y0) / max(1.0, pr.height), 4),
    )
    return ExtractedFigure(
        asset_id=asset_id,
        page_idx=int(page.number),
        bbox_norm=bbox_norm,
        kind=kind,
        caption_text=caption_text,
        width=w,
        height=h,
        rel_path=asset_id,
    )


def _largest_rectangle_in_mask(mask: list[list[bool]]) -> tuple[int, int, int, int, int]:
    """Return (area, r0, c0, r1, c1) inclusive for the largest True sub-rectangle."""
    rows = len(mask)
    cols = len(mask[0]) if rows else 0
    heights = [0] * cols
    best = (0, 0, 0, 0, 0)
    for r in range(rows):
        for c in range(cols):
            heights[c] = heights[c] + 1 if mask[r][c] else 0
        stack: list[int] = []
        for c in range(cols + 1):
            cur_h = heights[c] if c < cols else 0
            while stack and heights[stack[-1]] > cur_h:
                h = heights[stack.pop()]
                left = stack[-1] + 1 if stack else 0
                right = c - 1
                area = h * (right - left + 1)
                if area > best[0]:
                    best = (area, r - h + 1, left, r, right)
            stack.append(c)
    return best


def _cell_stats(
    rgb_buf: bytes,
    edge_buf: bytes,
    pw: int,
    r: int,
    c: int,
) -> tuple[float, float, float, float, float]:
    """Return (mean_r, mean_g, mean_b, std_rgb, mean_edge) for grid cell (r, c)."""
    y0 = r * _CELL_PX
    x0 = c * _CELL_PX
    sr = sg = sb = 0.0
    sr2 = sg2 = sb2 = 0.0
    se = 0.0
    n = _CELL_PX * _CELL_PX
    for dy in range(_CELL_PX):
        row_off = (y0 + dy) * pw + x0
        rgb_off = row_off * 3
        for dx in range(_CELL_PX):
            ri = rgb_off + dx * 3
            rv = rgb_buf[ri]
            gv = rgb_buf[ri + 1]
            bv = rgb_buf[ri + 2]
            sr += rv
            sg += gv
            sb += bv
            sr2 += rv * rv
            sg2 += gv * gv
            sb2 += bv * bv
            se += edge_buf[row_off + dx]
    mr, mg, mb = sr / n, sg / n, sb / n
    vr = max(0.0, sr2 / n - mr * mr)
    vg = max(0.0, sg2 / n - mg * mg)
    vb = max(0.0, sb2 / n - mb * mb)
    std_rgb = math.sqrt((vr + vg + vb) / 3.0)
    return mr, mg, mb, std_rgb, se / n


def _region_visual_metrics(
    img_rgb: Image.Image,
    img_edges: Image.Image,
    box_px: tuple[int, int, int, int],
) -> tuple[float, float]:
    crop_rgb = img_rgb.crop(box_px)
    crop_edge = img_edges.crop(box_px)
    rgb_b = crop_rgb.tobytes()
    edge_b = crop_edge.tobytes()
    n = len(edge_b)
    if n == 0:
        return 0.0, 0.0
    step = max(1, n // 4000)
    cnt = 0
    sr = sg = sb = sr2 = sg2 = sb2 = se = 0.0
    for i in range(0, n, step):
        ri = i * 3
        rv, gv, bv = rgb_b[ri], rgb_b[ri + 1], rgb_b[ri + 2]
        sr += rv
        sg += gv
        sb += bv
        sr2 += rv * rv
        sg2 += gv * gv
        sb2 += bv * bv
        se += edge_b[i]
        cnt += 1
    mr, mg, mb = sr / cnt, sg / cnt, sb / cnt
    vr = max(0.0, sr2 / cnt - mr * mr)
    vg = max(0.0, sg2 / cnt - mg * mg)
    vb = max(0.0, sb2 / cnt - mb * mb)
    return math.sqrt((vr + vg + vb) / 3.0), se / cnt


def detect_and_extract_page_figures(
    page: fitz.Page,
    page_idx: int,
    text_bboxes: list[tuple[float, float, float, float]],
    content_rect: fitz.Rect,
    out_dir: Path,
    *,
    is_opener: bool = False,
    exclude_rects: list[tuple[float, float, float, float]] | None = None,
    max_figures: int = 2,
    text_pad_pt: float = 10.0,
) -> list[ExtractedFigure]:
    """Extract high-value non-text illustrations from flattened imgs=1 PDF pages."""
    cw = content_rect.width
    ch = content_rect.height
    if cw < 50.0 or ch < 50.0:
        return []

    pw = _GRID_W * _CELL_PX
    ph = _GRID_H * _CELL_PX
    pix = page.get_pixmap(matrix=fitz.Matrix(pw / cw, ph / ch), clip=content_rect, alpha=False)
    preview_rgb = _pixmap_to_rgb_image(pix).resize((pw, ph), Image.Resampling.BILINEAR)
    preview_edges = preview_rgb.convert("L").filter(ImageFilter.FIND_EDGES)
    rgb_buf = preview_rgb.tobytes()
    edge_buf = preview_edges.tobytes()

    occupied = [[False] * _GRID_W for _ in range(_GRID_H)]

    def _mark_box(bx0: float, by0: float, bx1: float, by1: float, pad: float) -> None:
        gx0 = max(0, int(math.floor(((bx0 - pad) - content_rect.x0) / cw * _GRID_W)))
        gy0 = max(0, int(math.floor(((by0 - pad) - content_rect.y0) / ch * _GRID_H)))
        gx1 = min(_GRID_W - 1, int(math.ceil(((bx1 + pad) - content_rect.x0) / cw * _GRID_W)) - 1)
        gy1 = min(_GRID_H - 1, int(math.ceil(((by1 + pad) - content_rect.y0) / ch * _GRID_H)) - 1)
        for r in range(gy0, gy1 + 1):
            row = occupied[r]
            for c in range(gx0, gx1 + 1):
                row[c] = True

    for tb in text_bboxes:
        _mark_box(tb[0], tb[1], tb[2], tb[3], text_pad_pt)
    for ex in exclude_rects or []:
        _mark_box(ex[0], ex[1], ex[2], ex[3], 6.0)

    stats: list[list[tuple[float, float, float, float, float] | None]] = [[None] * _GRID_W for _ in range(_GRID_H)]
    quiet_r: list[float] = []
    quiet_g: list[float] = []
    quiet_b: list[float] = []
    for r in range(_GRID_H):
        for c in range(_GRID_W):
            if occupied[r][c]:
                continue
            st = _cell_stats(rgb_buf, edge_buf, pw, r, c)
            stats[r][c] = st
            if st[3] < 6.0 and st[4] < 6.0 and min(st[0], st[1], st[2]) >= 210.0:
                quiet_r.append(st[0])
                quiet_g.append(st[1])
                quiet_b.append(st[2])

    if quiet_r:
        quiet_r.sort()
        quiet_g.sort()
        quiet_b.sort()
        mid = len(quiet_r) // 2
        paper_rgb = (quiet_r[mid], quiet_g[mid], quiet_b[mid])
    else:
        paper_rgb = (255.0, 255.0, 255.0)

    active = [[False] * _GRID_W for _ in range(_GRID_H)]
    for r in range(_GRID_H):
        for c in range(_GRID_W):
            st = stats[r][c]
            if st is None:
                continue
            dist_paper = max(abs(st[0] - paper_rgb[0]), abs(st[1] - paper_rgb[1]), abs(st[2] - paper_rgb[2]))
            if st[3] >= 8.5 or st[4] >= 9.5 or dist_paper >= 26.0:
                active[r][c] = True

    # 1-pass morphological closing inside non-occupied space to bridge small smooth areas inside photos
    closed = [row[:] for row in active]
    for r in range(1, _GRID_H - 1):
        for c in range(1, _GRID_W - 1):
            if occupied[r][c] or active[r][c]:
                continue
            nbrs = 0
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if (dr or dc) and active[r + dr][c + dc]:
                        nbrs += 1
            if nbrs >= 5:
                closed[r][c] = True

    visited = [[False] * _GRID_W for _ in range(_GRID_H)]
    candidates: list[tuple[float, fitz.Rect]] = []
    min_area_ratio = 0.12 if is_opener else 0.14

    for sr in range(_GRID_H):
        for sc in range(_GRID_W):
            if not closed[sr][sc] or visited[sr][sc]:
                continue
            q: deque[tuple[int, int]] = deque([(sr, sc)])
            visited[sr][sc] = True
            comp: list[tuple[int, int]] = []
            r0 = r1 = sr
            c0 = c1 = sc
            while q:
                cr, cc = q.popleft()
                comp.append((cr, cc))
                if cr < r0:
                    r0 = cr
                if cr > r1:
                    r1 = cr
                if cc < c0:
                    c0 = cc
                if cc > c1:
                    c1 = cc
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < _GRID_H and 0 <= nc < _GRID_W and closed[nr][nc] and not visited[nr][nc]:
                        visited[nr][nc] = True
                        q.append((nr, nc))

            if len(comp) < 40:
                continue

            sub_h = r1 - r0 + 1
            sub_w = c1 - c0 + 1
            has_occ = any(occupied[r][c] for r in range(r0, r1 + 1) for c in range(c0, c1 + 1))
            if not has_occ:
                br0, bc0, br1, bc1 = r0, c0, r1, c1
            else:
                sub_mask = [[not occupied[r0 + dr][c0 + dc] for dc in range(sub_w)] for dr in range(sub_h)]
                area_cells, lr0, lc0, lr1, lc1 = _largest_rectangle_in_mask(sub_mask)
                if area_cells < 40:
                    continue
                br0, bc0, br1, bc1 = r0 + lr0, c0 + lc0, r0 + lr1, c0 + lc1

            rect_cells = (br1 - br0 + 1) * (bc1 - bc0 + 1)
            active_in_rect = sum(1 for r in range(br0, br1 + 1) for c in range(bc0, bc1 + 1) if closed[r][c])
            if active_in_rect / max(1, rect_cells) < 0.45:
                continue

            cand_rect = fitz.Rect(
                content_rect.x0 + (bc0 / _GRID_W) * cw,
                content_rect.y0 + (br0 / _GRID_H) * ch,
                content_rect.x0 + ((bc1 + 1) / _GRID_W) * cw,
                content_rect.y0 + ((br1 + 1) / _GRID_H) * ch,
            )
            area_ratio = (cand_rect.width * cand_rect.height) / (cw * ch)
            if area_ratio < min_area_ratio:
                continue
            if cand_rect.width < cw * 0.34 or cand_rect.height < ch * 0.14:
                continue
            ar = cand_rect.width / max(1.0, cand_rect.height)
            if ar < 0.35 or ar > 3.2:
                continue

            if any(cand_rect.intersects(fitz.Rect(tb[0] + 1.0, tb[1] + 1.0, tb[2] - 1.0, tb[3] - 1.0)) for tb in text_bboxes):
                continue

            box_px = (bc0 * _CELL_PX, br0 * _CELL_PX, (bc1 + 1) * _CELL_PX, (br1 + 1) * _CELL_PX)
            reg_std, reg_edge = _region_visual_metrics(preview_rgb, preview_edges, box_px)
            if reg_std < 12.0 and reg_edge < 7.0:
                continue

            score = area_ratio * (1.0 + min(2.0, reg_edge / 18.0))
            candidates.append((score, cand_rect))

    candidates.sort(key=lambda kv: kv[0], reverse=True)
    selected: list[fitz.Rect] = []
    limit = 1 if is_opener else max_figures
    for _score, rect in candidates:
        if len(selected) >= limit:
            break
        if any((rect & prev).get_area() > 0.25 * min(rect.get_area(), prev.get_area()) for prev in selected):
            continue
        selected.append(rect)

    kind = "opener_art" if is_opener else "photo"
    extracted: list[ExtractedFigure] = []
    for idx, rect in enumerate(selected):
        asset_id = f"p{page_idx + 1}_{kind}_{idx}.jpg"
        fig = crop_pdf_region_asset(page, rect, out_dir, asset_id, kind)
        if fig is not None:
            extracted.append(fig)
    return extracted
