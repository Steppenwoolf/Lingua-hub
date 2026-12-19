from __future__ import annotations

import asyncio
import gzip
import io
import ipaddress
import json
import re
import shutil
import socket
import struct
import tarfile
import time
import uuid
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx

from app import config
from app.dictionaries.store import ensure_dict_schema_sync, normalize_term, open_dict_conn
from app.providers.base import SUPPORTED_LANGUAGES, resolve_language_name

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_SPACE_RE = re.compile(r"\s+")
_DICTCC_GENDER_RE = re.compile(r"\{([mfn]|pl)\}", re.IGNORECASE)
_DICTCC_META_RE = re.compile(r"(\{[^}]*\}|\[[^\]]*\]|\([^)]*\))")
_KAIKKI_RAWDATA_URL = "https://kaikki.org/dictionary/rawdata.html"
_KAIKKI_EXTRACT_RE = re.compile(r'href=["\'](downloads/([a-z0-9-]+)/[^"\']+\.jsonl\.gz)["\']', re.IGNORECASE)

# Cached dynamic discovery from https://kaikki.org/dictionary/rawdata.html (code -> download URL)
_kaikki_extracts_cache: tuple[float, dict[str, str]] | None = None
_FALLBACK_EXTRACT_CODES = (
    "de", "fr", "es", "it", "pl", "cs", "nl", "pt", "ru", "ja", "zh", "ko", "tr", "el", "id", "th", "vi", "ms", "ku"
)


def discover_kaikki_sources_sync(*, force_refresh: bool = False) -> dict[str, str]:
    """Discover available Kaikki native Wiktionary extracts dynamically from rawdata.html (6h cache)."""
    global _kaikki_extracts_cache
    now = time.monotonic()
    if not force_refresh and _kaikki_extracts_cache and (now - _kaikki_extracts_cache[0]) < 21600:
        return dict(_kaikki_extracts_cache[1])

    mapping: dict[str, str] = {
        "en": "https://kaikki.org/dictionary/English/kaikki.org-dictionary-English.jsonl",
    }
    try:
        resp = httpx.get(_KAIKKI_RAWDATA_URL, timeout=10.0, follow_redirects=True)
        if resp.status_code < 400:
            for rel_path, code in _KAIKKI_EXTRACT_RE.findall(resp.text):
                c = code.strip().lower()
                if c and c != "simple":
                    mapping[c] = f"https://kaikki.org/dictionary/{rel_path.lstrip('/')}"
    except Exception:
        for c in _FALLBACK_EXTRACT_CODES:
            mapping.setdefault(c, f"https://kaikki.org/dictionary/downloads/{c}/{c}-extract.jsonl.gz")

    _kaikki_extracts_cache = (now, mapping)
    return dict(mapping)


def resolve_kaikki_download(source_lang: str, target_lang: str, *, custom_url: str | None = None) -> dict[str, str]:
    """Resolve the best Kaikki dataset URL & metadata for any user-selected language pair."""
    src = source_lang.strip().lower()
    tgt = target_lang.strip().lower()
    if not src or not tgt or src == tgt:
        raise ValueError("Source and target languages must be distinct ISO codes")

    src_name = resolve_language_name(src)
    tgt_name = resolve_language_name(tgt)
    source_id = f"kaikki-{src}-{tgt}"
    display_name = f"{src_name} → {tgt_name} (Kaikki / Wiktionary)"

    if custom_url and custom_url.strip():
        return {
            "source_id": source_id,
            "name": display_name,
            "url": custom_url.strip(),
            "source_lang": src,
            "target_lang": tgt,
        }

    available = discover_kaikki_sources_sync()
    if src in available:
        url = available[src]
    elif tgt == "en" and src_name and src_name != src:
        # English Wiktionary stores English glosses for every language page
        encoded = src_name.replace(" ", "%20")
        url = f"https://kaikki.org/dictionary/{encoded}/kaikki.org-dictionary-{encoded}.jsonl"
    else:
        raise ValueError(
            f"No automatic Kaikki edition found for source='{src}' -> target='{tgt}'. "
            f"Available auto-sources: {', '.join(sorted(available))}. Provide a custom Kaikki URL or upload a StarDict .zip."
        )

    return {
        "source_id": source_id,
        "name": display_name,
        "url": url,
        "source_lang": src,
        "target_lang": tgt,
    }


@dataclass
class DictImportProgress:
    job_id: str
    source_id: str
    name: str
    format: str
    source_lang: str
    target_lang: str
    status: str = "queued"  # queued | downloading | parsing | done | error
    bytes_downloaded: int = 0
    total_bytes: int = 0
    lines_processed: int = 0
    entries_imported: int = 0
    forms_imported: int = 0
    error_message: str | None = None
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "source_id": self.source_id,
            "name": self.name,
            "format": self.format,
            "source_lang": self.source_lang,
            "target_lang": self.target_lang,
            "status": self.status,
            "bytes_downloaded": self.bytes_downloaded,
            "total_bytes": self.total_bytes,
            "lines_processed": self.lines_processed,
            "entries_imported": self.entries_imported,
            "forms_imported": self.forms_imported,
            "error_message": self.error_message,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


_jobs: dict[str, DictImportProgress] = {}


def list_import_jobs() -> list[dict[str, Any]]:
    return [j.to_dict() for j in sorted(_jobs.values(), key=lambda x: x.started_at, reverse=True)[:20]]


def get_import_job(job_id: str) -> dict[str, Any] | None:
    j = _jobs.get(job_id)
    return j.to_dict() if j else None


def _extract_kaikki_record(
    obj: dict[str, Any],
    source_lang: str,
    target_lang: str,
    *,
    extract_lang: str = "en",
) -> tuple[dict[str, Any], list[str]] | None:
    entry_lang = str(obj.get("lang_code") or obj.get("code") or "").strip().lower()
    if entry_lang != source_lang:
        return None
    lemma = str(obj.get("word") or "").strip()
    lemma_norm = normalize_term(lemma)
    if not lemma or not lemma_norm or len(lemma_norm) > 120:
        return None

    pos = str(obj.get("pos") or "").strip() or None
    translations: list[str] = []
    seen_tr: set[str] = set()

    def _collect_trans_list(items: Any) -> None:
        if not isinstance(items, list):
            return
        for tr in items:
            if not isinstance(tr, dict):
                continue
            code = str(tr.get("code") or tr.get("lang_code") or "").strip().lower()
            if code != target_lang:
                continue
            w = str(tr.get("word") or "").strip()
            if w and w.casefold() not in seen_tr:
                seen_tr.add(w.casefold())
                translations.append(w)

    _collect_trans_list(obj.get("translations"))
    glosses: list[str] = []
    senses = obj.get("senses") or []
    if isinstance(senses, list):
        for s in senses:
            if not isinstance(s, dict):
                continue
            _collect_trans_list(s.get("translations"))
            s_glosses = s.get("glosses") or []
            if isinstance(s_glosses, list):
                for g in s_glosses:
                    gs = str(g).strip()
                    if gs and gs not in glosses and len(glosses) < 4:
                        glosses.append(gs)

    if not translations and target_lang == "en" and glosses:
        # English Wiktionary German entries store English definitions inside senses[].glosses
        for gs in glosses[:5]:
            # Clean parenthetical qualifiers lightly without losing meaning
            short = gs.split(";")[0].strip() if len(gs) > 80 else gs
            if short and short.casefold() not in seen_tr:
                seen_tr.add(short.casefold())
                translations.append(short)

    if not translations:
        return None

    article: str | None = None
    plural: str | None = None
    form_norms: list[str] = []
    seen_forms: set[str] = {lemma_norm}

    raw_forms = obj.get("forms") or []
    if isinstance(raw_forms, list):
        for f in raw_forms:
            if not isinstance(f, dict):
                continue
            tags = {str(t).lower() for t in (f.get("tags") or []) if isinstance(t, str)}
            if "table-tags" in tags or "inflection-template" in tags:
                continue
            form_val = str(f.get("form") or "").strip()
            if not form_val or form_val in ("-", "—"):
                continue

            if source_lang == "de" and pos == "noun":
                art_val = str(f.get("article") or "").strip().lower()
                if not article and "nominative" in tags and "singular" in tags and art_val in ("der", "die", "das"):
                    article = art_val
                if not plural and "nominative" in tags and "plural" in tags:
                    plural = form_val
            elif pos in ("noun", "name") and not plural and "plural" in tags and len(tags) <= 2:
                plural = form_val

            fn = normalize_term(form_val)
            if fn and fn not in seen_forms and len(seen_forms) < 45 and len(fn) <= 120:
                seen_forms.add(fn)
                form_norms.append(fn)

    # Fallback gender tag on German noun
    if source_lang == "de" and pos == "noun" and not article:
        entry_tags = {str(t).lower() for t in (obj.get("tags") or []) if isinstance(t, str)}
        for s in senses if isinstance(senses, list) else []:
            if isinstance(s, dict):
                entry_tags.update(str(t).lower() for t in (s.get("tags") or []) if isinstance(t, str))
        if "masculine" in entry_tags:
            article = "der"
        elif "feminine" in entry_tags:
            article = "die"
        elif "neuter" in entry_tags:
            article = "das"

    ipa: str | None = None
    sounds = obj.get("sounds") or []
    if isinstance(sounds, list):
        for snd in sounds:
            if isinstance(snd, dict) and snd.get("ipa"):
                ipa = str(snd["ipa"]).strip()[:80]
                break

    # Prevent foreign-language Wiktionary glosses (e.g. German textbook definitions) from leaking into target_lang UI
    keep_glosses = extract_lang.strip().lower() == target_lang.strip().lower()
    rec = {
        "lemma": lemma,
        "lemma_norm": lemma_norm,
        "pos": pos,
        "article": article,
        "plural": plural,
        "translations": translations[:10],
        "glosses": glosses[:4] if keep_glosses else [],
        "gloss_lang": extract_lang if keep_glosses else None,
        "grammar_note": None,
        "ipa": ipa,
    }
    return rec, form_norms


def _begin_source_replace(
    conn: Any,
    source_id: str,
    name: str,
    fmt: str,
    source_lang: str,
    target_lang: str,
    file_size: int = 0,
    priority: int | None = None,
) -> None:
    ensure_dict_schema_sync(conn)
    prio = priority if priority is not None else (80 if fmt == "kaikki_jsonl" else 50)
    conn.execute("DELETE FROM dict_sources WHERE id = ?", (source_id,))
    conn.execute(
        """
        INSERT INTO dict_sources (id, name, format, source_lang, target_lang, priority, file_size_bytes)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (source_id, name, fmt, source_lang, target_lang, prio, file_size),
    )


def _flush_batch(
    conn: Any,
    source_id: str,
    source_lang: str,
    target_lang: str,
    batch: list[tuple[dict[str, Any], list[str]]],
) -> tuple[int, int]:
    if not batch:
        return 0, 0
    forms_total = 0
    cur = conn.cursor()
    for rec, forms in batch:
        cur.execute(
            """
            INSERT INTO dict_entries
            (source_id, source_lang, target_lang, lemma, lemma_norm, pos, article, plural,
             translations_json, glosses_json, gloss_lang, grammar_note, ipa, enrichment_level, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, datetime('now'))
            """,
            (
                source_id,
                source_lang,
                target_lang,
                rec["lemma"],
                rec["lemma_norm"],
                rec["pos"],
                rec["article"],
                rec["plural"],
                json.dumps(rec["translations"], ensure_ascii=False),
                json.dumps(rec["glosses"], ensure_ascii=False) if rec.get("glosses") else None,
                rec.get("gloss_lang"),
                rec["grammar_note"],
                rec["ipa"],
            ),
        )
        entry_id = int(cur.lastrowid)
        if forms:
            cur.executemany(
                "INSERT INTO dict_forms (form_norm, source_lang, target_lang, entry_id) VALUES (?, ?, ?, ?)",
                [(fn, source_lang, target_lang, entry_id) for fn in forms],
            )
            forms_total += len(forms)
    conn.commit()
    return len(batch), forms_total


def _finalize_source(conn: Any, source_id: str, entries_count: int, forms_count: int, file_size: int) -> None:
    conn.execute(
        "UPDATE dict_sources SET entries_count = ?, forms_count = ?, file_size_bytes = ?, imported_at = datetime('now') WHERE id = ?",
        (entries_count, forms_count, file_size, source_id),
    )
    conn.commit()


def import_kaikki_file_sync(
    file_path: Path,
    *,
    source_id: str,
    name: str,
    source_lang: str,
    target_lang: str,
    db_path: Path | None = None,
    progress: DictImportProgress | None = None,
) -> dict[str, int]:
    """Import a local Kaikki/Wiktextract .jsonl or .jsonl.gz file into SQLite."""
    src_lang = source_lang.strip().lower()
    tgt_lang = target_lang.strip().lower()
    is_gz = file_path.suffix.lower() == ".gz"
    if not is_gz:
        with file_path.open("rb") as fh:
            is_gz = fh.read(2) == b"\x1f\x8b"

    file_size = file_path.stat().st_size if file_path.exists() else 0
    conn = open_dict_conn(db_path, fast_import=True)
    total_entries = 0
    total_forms = 0
    batch: list[tuple[dict[str, Any], list[str]]] = []

    extract_lang = "en"
    m_ext = re.search(r"/([a-z]{2})-extract\.jsonl", file_path.as_posix(), re.IGNORECASE)
    if m_ext:
        extract_lang = m_ext.group(1).lower()
    elif "-extract" in file_path.name.lower():
        m_fn = re.match(r"([a-z]{2})-extract", file_path.name.lower())
        if m_fn:
            extract_lang = m_fn.group(1)

    try:
        _begin_source_replace(conn, source_id, name, "kaikki_jsonl", src_lang, tgt_lang, file_size)
        conn.commit()

        opener = gzip.open if is_gz else open
        with opener(file_path, "rt", encoding="utf-8", errors="replace") as fh:  # type: ignore[call-overload]
            for line in fh:
                if progress:
                    progress.lines_processed += 1
                raw = line.strip()
                if not raw:
                    continue
                try:
                    obj = json.loads(raw)
                except Exception:
                    continue
                parsed = _extract_kaikki_record(obj, src_lang, tgt_lang, extract_lang=extract_lang)
                if not parsed:
                    continue
                batch.append(parsed)
                if len(batch) >= 1500:
                    e_cnt, f_cnt = _flush_batch(conn, source_id, src_lang, tgt_lang, batch)
                    total_entries += e_cnt
                    total_forms += f_cnt
                    batch.clear()
                    if progress:
                        progress.entries_imported = total_entries
                        progress.forms_imported = total_forms

        if batch:
            e_cnt, f_cnt = _flush_batch(conn, source_id, src_lang, tgt_lang, batch)
            total_entries += e_cnt
            total_forms += f_cnt
            batch.clear()

        _finalize_source(conn, source_id, total_entries, total_forms, file_size)
        if progress:
            progress.entries_imported = total_entries
            progress.forms_imported = total_forms
        return {"entries": total_entries, "forms": total_forms}
    except Exception:
        try:
            conn.execute("DELETE FROM dict_sources WHERE id = ?", (source_id,))
            conn.commit()
        except Exception:
            pass
        raise
    finally:
        conn.close()


_MAX_REDIRECTS = 5
_MAX_DICT_UNCOMPRESSED_BYTES = 512 * 1024 * 1024  # 512 MB cap against gzip/zip bombs


def validate_public_url(url: str) -> str:
    """Validate that a URL uses http/https and resolves strictly to public non-local IP addresses."""
    cleaned = (url or "").strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Invalid URL: only http:// or https:// URLs are allowed")
    host = parsed.hostname.strip().lower()
    if host in ("localhost", "localhost.localdomain") or host.endswith(".localhost"):
        raise ValueError(f"Blocked non-public URL host: {host}")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError(f"Cannot resolve host '{host}': {exc}") from exc
    if not infos:
        raise ValueError(f"Host '{host}' resolved to no addresses")
    for info in infos:
        ip_str = info[4][0]
        ip_obj = ipaddress.ip_address(ip_str)
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
        ):
            raise ValueError(f"Blocked non-public IP address for host '{host}': {ip_str}")
    return cleaned


def _read_gzip_limited(path: Path, max_bytes: int = _MAX_DICT_UNCOMPRESSED_BYTES) -> bytes:
    out = bytearray()
    with gzip.open(path, "rb") as gz:
        while True:
            chunk = gz.read(65536)
            if not chunk:
                break
            if len(out) + len(chunk) > max_bytes:
                raise ValueError(f"Decompressed dictionary exceeds safety limit ({max_bytes} bytes)")
            out.extend(chunk)
    return bytes(out)


def _copy_stream_limited(src_f: Any, out_f: Any, max_remaining: int) -> int:
    written = 0
    while True:
        chunk = src_f.read(65536)
        if not chunk:
            break
        written += len(chunk)
        if written > max_remaining:
            raise ValueError("Archive entry exceeded uncompressed size safety limit")
        out_f.write(chunk)
    return written


def _import_kaikki_from_url_sync(
    url: str,
    *,
    source_id: str,
    name: str,
    source_lang: str,
    target_lang: str,
    db_path: Path | None = None,
    progress: DictImportProgress | None = None,
) -> dict[str, int]:
    """Stream-download and parse Kaikki JSONL(.gz) on the fly without storing 1GB temp files unless desired."""
    safe_url = validate_public_url(url)
    parsed_url = urlparse(safe_url)

    src_lang = source_lang.strip().lower()
    tgt_lang = target_lang.strip().lower()
    is_gz = parsed_url.path.lower().endswith(".gz")
    dec = zlib.decompressobj(16 + zlib.MAX_WBITS) if is_gz else None

    extract_lang = "en"
    m_url_ext = re.search(r"/([a-z]{2})-extract\.jsonl", parsed_url.path, re.IGNORECASE)
    if m_url_ext:
        extract_lang = m_url_ext.group(1).lower()

    conn = open_dict_conn(db_path, fast_import=True)
    total_entries = 0
    total_forms = 0
    bytes_read = 0
    batch: list[tuple[dict[str, Any], list[str]]] = []
    buf = b""

    try:
        _begin_source_replace(conn, source_id, name, "kaikki_jsonl", src_lang, tgt_lang, 0)
        conn.commit()

        if progress:
            progress.status = "downloading"

        with httpx.Client(timeout=httpx.Timeout(connect=15.0, read=120.0, write=15.0, pool=15.0), follow_redirects=False) as client:
            cur_url = safe_url
            for _ in range(_MAX_REDIRECTS + 1):
                with client.stream("GET", cur_url) as resp:
                    if resp.status_code in (301, 302, 303, 307, 308):
                        loc = resp.headers.get("location", "").strip()
                        if not loc:
                            raise RuntimeError(f"Redirect HTTP {resp.status_code} missing Location header")
                        cur_url = validate_public_url(urljoin(cur_url, loc))
                        continue
                    if resp.status_code >= 400:
                        raise RuntimeError(f"Download failed HTTP {resp.status_code}")
                    content_len = int(resp.headers.get("content-length") or 0)
                    if content_len > config.MAX_DICT_DOWNLOAD_BYTES:
                        raise RuntimeError(f"Dictionary file exceeds MAX_DICT_DOWNLOAD_BYTES ({config.MAX_DICT_DOWNLOAD_BYTES})")
                    if progress:
                        progress.total_bytes = content_len
                        progress.status = "parsing"

                    total_decompressed = 0
                    for chunk in resp.iter_bytes(chunk_size=131072):
                        if not chunk:
                            continue
                        bytes_read += len(chunk)
                        if bytes_read > config.MAX_DICT_DOWNLOAD_BYTES:
                            raise RuntimeError("Downloaded stream exceeded MAX_DICT_DOWNLOAD_BYTES")
                        if progress:
                            progress.bytes_downloaded = bytes_read

                        if dec is None and bytes_read <= len(chunk) and chunk[:2] == b"\x1f\x8b":
                            dec = zlib.decompressobj(16 + zlib.MAX_WBITS)

                        data = dec.decompress(chunk) if dec is not None else chunk
                        total_decompressed += len(data)
                        if total_decompressed > _MAX_DICT_UNCOMPRESSED_BYTES * 2:
                            raise RuntimeError("Decompressed Kaikki stream exceeded safety limit")
                        buf += data
                        while b"\n" in buf:
                            raw_line, buf = buf.split(b"\n", 1)
                            if progress:
                                progress.lines_processed += 1
                            line_str = raw_line.decode("utf-8", errors="replace").strip()
                            if not line_str:
                                continue
                            try:
                                obj = json.loads(line_str)
                            except Exception:
                                continue
                            parsed = _extract_kaikki_record(obj, src_lang, tgt_lang, extract_lang=extract_lang)
                            if not parsed:
                                continue
                            batch.append(parsed)
                            if len(batch) >= 1500:
                                e_cnt, f_cnt = _flush_batch(conn, source_id, src_lang, tgt_lang, batch)
                                total_entries += e_cnt
                                total_forms += f_cnt
                                batch.clear()
                                if progress:
                                    progress.entries_imported = total_entries
                                    progress.forms_imported = total_forms
                    break
            else:
                raise RuntimeError(f"Too many redirects (> {_MAX_REDIRECTS})")

        if dec is not None:
            buf += dec.flush()
        if buf.strip():
            try:
                obj = json.loads(buf.decode("utf-8", errors="replace").strip())
                parsed = _extract_kaikki_record(obj, src_lang, tgt_lang, extract_lang=extract_lang)
                if parsed:
                    batch.append(parsed)
            except Exception:
                pass

        if batch:
            e_cnt, f_cnt = _flush_batch(conn, source_id, src_lang, tgt_lang, batch)
            total_entries += e_cnt
            total_forms += f_cnt
            batch.clear()

        _finalize_source(conn, source_id, total_entries, total_forms, bytes_read)
        if progress:
            progress.entries_imported = total_entries
            progress.forms_imported = total_forms
        return {"entries": total_entries, "forms": total_forms}
    except Exception:
        try:
            conn.execute("DELETE FROM dict_sources WHERE id = ?", (source_id,))
            conn.commit()
        except Exception:
            pass
        raise
    finally:
        conn.close()


def _clean_stardict_definition(raw_text: str) -> list[str]:
    text = _HTML_TAG_RE.sub(" ", raw_text)
    lines = [ln.strip() for ln in text.replace("\r", "\n").split("\n") if ln.strip()]
    joined = "; ".join(lines)
    joined = _SPACE_RE.sub(" ", joined).strip()
    if not joined:
        return []
    # Split semi-colon or numbered senses while keeping concise items
    parts = [p.strip(" ;,-") for p in joined.split(";") if p.strip(" ;,-")]
    return parts[:8] if parts else [joined[:300]]


def _import_single_stardict_ifo(
    ifo_path: Path,
    *,
    source_id: str,
    name: str | None,
    source_lang: str,
    target_lang: str,
    db_path: Path | None,
) -> dict[str, int]:
    stem_dir = ifo_path.parent
    stem = ifo_path.stem

    idx_path = stem_dir / f"{stem}.idx"
    if not idx_path.exists():
        idx_candidates = list(stem_dir.glob("*.idx"))
        if not idx_candidates:
            raise ValueError(f"No .idx file found alongside {ifo_path.name}")
        idx_path = idx_candidates[0]

    dict_dz = stem_dir / f"{stem}.dict.dz"
    dict_raw = stem_dir / f"{stem}.dict"
    if dict_dz.exists():
        dict_bytes = _read_gzip_limited(dict_dz)
    elif dict_raw.exists():
        if dict_raw.stat().st_size > _MAX_DICT_UNCOMPRESSED_BYTES:
            raise ValueError("Dictionary file exceeds safety limit")
        dict_bytes = dict_raw.read_bytes()
    else:
        dz_alt = list(stem_dir.glob("*.dict.dz"))
        raw_alt = list(stem_dir.glob("*.dict"))
        if dz_alt:
            dict_bytes = _read_gzip_limited(dz_alt[0])
        elif raw_alt:
            if raw_alt[0].stat().st_size > _MAX_DICT_UNCOMPRESSED_BYTES:
                raise ValueError("Dictionary file exceeds safety limit")
            dict_bytes = raw_alt[0].read_bytes()
        else:
            raise ValueError(f"No .dict or .dict.dz file found alongside {ifo_path.name}")

    ifo_meta: dict[str, str] = {}
    for ln in ifo_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "=" in ln:
            k, v = ln.split("=", 1)
            ifo_meta[k.strip()] = v.strip()

    offset_bits = int(ifo_meta.get("idxoffsetbits", "32") or 32)
    offset_fmt = ">QI" if offset_bits == 64 else ">II"
    entry_tail_size = struct.calcsize(offset_fmt)
    display_name = (name or ifo_meta.get("bookname") or source_id).strip()

    idx_bytes = idx_path.read_bytes()
    pos = 0
    n = len(idx_bytes)
    src_lang = source_lang.strip().lower()
    tgt_lang = target_lang.strip().lower()
    file_size = idx_path.stat().st_size + len(dict_bytes)

    conn = open_dict_conn(db_path, fast_import=True)
    batch: list[tuple[dict[str, Any], list[str]]] = []
    total_entries = 0

    try:
        _begin_source_replace(conn, source_id, display_name, "stardict", src_lang, tgt_lang, file_size, priority=50)
        conn.commit()

        while pos < n:
            nul = idx_bytes.find(b"\x00", pos)
            if nul == -1 or nul + 1 + entry_tail_size > n:
                break
            headword = idx_bytes[pos:nul].decode("utf-8", errors="replace").strip()
            offset, size = struct.unpack(offset_fmt, idx_bytes[nul + 1 : nul + 1 + entry_tail_size])
            pos = nul + 1 + entry_tail_size
            if not headword or offset + size > len(dict_bytes):
                continue
            head_norm = normalize_term(headword)
            if not head_norm:
                continue
            raw_def = dict_bytes[offset : offset + size].decode("utf-8", errors="replace")
            translations = _clean_stardict_definition(raw_def)
            if not translations:
                continue
            rec = {
                "lemma": headword,
                "lemma_norm": head_norm,
                "pos": None,
                "article": None,
                "plural": None,
                "translations": translations,
                "glosses": [],
                "gloss_lang": None,
                "grammar_note": None,
                "ipa": None,
            }
            batch.append((rec, []))
            if len(batch) >= 2000:
                e_cnt, _ = _flush_batch(conn, source_id, src_lang, tgt_lang, batch)
                total_entries += e_cnt
                batch.clear()

        if batch:
            e_cnt, _ = _flush_batch(conn, source_id, src_lang, tgt_lang, batch)
            total_entries += e_cnt
            batch.clear()

        _finalize_source(conn, source_id, total_entries, 0, file_size)
        return {"entries": total_entries, "forms": 0}
    except Exception:
        try:
            conn.execute("DELETE FROM dict_sources WHERE id = ?", (source_id,))
            conn.commit()
        except Exception:
            pass
        raise
    finally:
        conn.close()


def import_stardict_bundle_sync(
    bundle_dir: Path,
    *,
    source_id: str,
    name: str | None = None,
    source_lang: str,
    target_lang: str,
    db_path: Path | None = None,
) -> dict[str, int]:
    """Import one or multiple StarDict (.ifo + .idx + .dict/.dict.dz) dictionaries from a directory."""
    ifo_files = sorted(bundle_dir.rglob("*.ifo"))
    if not ifo_files:
        raise ValueError("No .ifo file found in StarDict bundle")

    total_entries = 0
    total_forms = 0
    multi = len(ifo_files) > 1
    for idx, ifo_path in enumerate(ifo_files):
        sub_id = source_id if not multi else f"{source_id}_{idx + 1}"
        sub_name = name if not multi else (f"{name} ({ifo_path.stem})" if name else None)
        res = _import_single_stardict_ifo(
            ifo_path,
            source_id=sub_id,
            name=sub_name,
            source_lang=source_lang,
            target_lang=target_lang,
            db_path=db_path,
        )
        total_entries += int(res.get("entries") or 0)
        total_forms += int(res.get("forms") or 0)
    return {"entries": total_entries, "forms": total_forms, "dictionaries": len(ifo_files)}


def import_stardict_archive_sync(
    archive_path: Path,
    *,
    source_id: str,
    name: str | None = None,
    source_lang: str,
    target_lang: str,
    db_path: Path | None = None,
) -> dict[str, int]:
    """Safely extract and import a StarDict .zip, .tar.gz/.tgz, or .tar.bz2 archive."""
    tmp_dir = config.DICTIONARIES_DIR / f".tmp_sd_{uuid.uuid4().hex[:8]}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        total_uncompressed = 0
        lower_name = archive_path.name.lower()
        if lower_name.endswith(".zip"):
            with zipfile.ZipFile(archive_path, "r") as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    total_uncompressed += info.file_size
                    if total_uncompressed > config.MAX_EPUB_UNCOMPRESSED_BYTES:
                        raise ValueError("StarDict archive exceeds uncompressed size limit")
                    rel = Path(info.filename)
                    if rel.is_absolute() or ".." in rel.parts:
                        raise ValueError(f"Unsafe archive entry path: {info.filename}")
                    target_file = (tmp_dir / rel).resolve()
                    if tmp_dir.resolve() not in target_file.parents and target_file != tmp_dir.resolve():
                        raise ValueError("Zip path traversal blocked")
                    target_file.parent.mkdir(parents=True, exist_ok=True)
                    remaining = config.MAX_EPUB_UNCOMPRESSED_BYTES - total_uncompressed
                    if remaining <= 0:
                        raise ValueError("StarDict archive exceeds uncompressed size limit")
                    with zf.open(info, "r") as src_f, target_file.open("wb") as out_f:
                        total_uncompressed += _copy_stream_limited(src_f, out_f, remaining)
        else:
            with tarfile.open(archive_path, "r:*") as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    total_uncompressed += member.size
                    if total_uncompressed > config.MAX_EPUB_UNCOMPRESSED_BYTES:
                        raise ValueError("StarDict tar archive exceeds uncompressed size limit")
                    rel = Path(member.name)
                    if rel.is_absolute() or ".." in rel.parts:
                        raise ValueError(f"Unsafe archive entry path: {member.name}")
                    target_file = (tmp_dir / rel).resolve()
                    if tmp_dir.resolve() not in target_file.parents and target_file != tmp_dir.resolve():
                        raise ValueError("Tar path traversal blocked")
                    target_file.parent.mkdir(parents=True, exist_ok=True)
                    extracted = tf.extractfile(member)
                    if extracted is not None:
                        remaining = config.MAX_EPUB_UNCOMPRESSED_BYTES - total_uncompressed
                        if remaining <= 0:
                            raise ValueError("StarDict tar archive exceeds uncompressed size limit")
                        with extracted, target_file.open("wb") as out_f:
                            total_uncompressed += _copy_stream_limited(extracted, out_f, remaining)
        return import_stardict_bundle_sync(
            tmp_dir,
            source_id=source_id,
            name=name,
            source_lang=source_lang,
            target_lang=target_lang,
            db_path=db_path,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def import_stardict_zip_sync(
    zip_path: Path,
    *,
    source_id: str,
    name: str | None = None,
    source_lang: str,
    target_lang: str,
    db_path: Path | None = None,
) -> dict[str, int]:
    return import_stardict_archive_sync(
        zip_path,
        source_id=source_id,
        name=name,
        source_lang=source_lang,
        target_lang=target_lang,
        db_path=db_path,
    )


def _clean_dictcc_side(raw: str, source_lang: str) -> tuple[str, str | None]:
    """Strip dict.cc tags ({m}, {f}, {n}, [ugs.], (...)) and infer German article if present."""
    article: str | None = None
    if source_lang == "de":
        for m in _DICTCC_GENDER_RE.finditer(raw):
            tag = m.group(1).lower()
            if tag == "m":
                article = "der"
                break
            if tag == "f":
                article = "die"
                break
            if tag == "n":
                article = "das"
                break
    cleaned = _DICTCC_META_RE.sub(" ", raw)
    cleaned = _SPACE_RE.sub(" ", cleaned).strip(" \t\r\n.,;/-")
    return cleaned, article


def import_dictcc_tsv_sync(
    raw_text: str,
    *,
    source_id: str,
    name: str,
    source_lang: str,
    target_lang: str,
    db_path: Path | None = None,
) -> dict[str, int]:
    """Import user-supplied dict.cc TSV text export (supports # comments, {m}/{f}/{n}, POS, domain)."""
    src_lang = source_lang.strip().lower()
    tgt_lang = target_lang.strip().lower()
    conn = open_dict_conn(db_path, fast_import=True)
    grouped: dict[tuple[str, str | None], dict[str, Any]] = {}
    try:
        _begin_source_replace(conn, source_id, name, "dictcc_tsv", src_lang, tgt_lang, len(raw_text.encode("utf-8")), priority=50)
        conn.commit()

        for line in raw_text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) < 2:
                continue
            left_clean, article = _clean_dictcc_side(cols[0], src_lang)
            right_clean, _ = _clean_dictcc_side(cols[1], tgt_lang)
            lemma_norm = normalize_term(left_clean)
            if not left_clean or not lemma_norm or not right_clean:
                continue
            pos = cols[2].strip() if len(cols) > 2 and cols[2].strip() else None
            domain = cols[3].strip() if len(cols) > 3 and cols[3].strip() else None

            key = (lemma_norm, pos)
            bucket = grouped.get(key)
            if not bucket:
                bucket = {
                    "lemma": left_clean,
                    "lemma_norm": lemma_norm,
                    "pos": pos,
                    "article": article,
                    "plural": None,
                    "translations": [],
                    "seen": set(),
                    "glosses": [],
                    "gloss_lang": None,
                    "grammar_note": domain,
                    "ipa": None,
                }
                grouped[key] = bucket
            elif article and not bucket["article"]:
                bucket["article"] = article

            for part in right_clean.split(";"):
                pt = part.strip()
                pl = pt.casefold()
                if pt and pl not in bucket["seen"] and len(bucket["translations"]) < 10:
                    bucket["seen"].add(pl)
                    bucket["translations"].append(pt)

        batch = [(item, []) for item in grouped.values() if item["translations"]]
        total_entries = 0
        for i in range(0, len(batch), 2000):
            e_cnt, _ = _flush_batch(conn, source_id, src_lang, tgt_lang, batch[i : i + 2000])
            total_entries += e_cnt

        _finalize_source(conn, source_id, total_entries, 0, len(raw_text.encode("utf-8")))
        return {"entries": total_entries, "forms": 0}
    finally:
        conn.close()


def import_tsv_text_sync(
    raw_text: str,
    *,
    source_id: str,
    name: str,
    source_lang: str,
    target_lang: str,
    db_path: Path | None = None,
) -> dict[str, int]:
    """Import TSV dictionary (auto-detects user-supplied dict.cc TSV vs standard tabfile)."""
    head_lines = "\n".join(raw_text.splitlines()[:12])
    if "dict.cc" in head_lines.lower() or _DICTCC_GENDER_RE.search(head_lines):
        return import_dictcc_tsv_sync(
            raw_text,
            source_id=source_id,
            name=name,
            source_lang=source_lang,
            target_lang=target_lang,
            db_path=db_path,
        )

    src_lang = source_lang.strip().lower()
    tgt_lang = target_lang.strip().lower()
    conn = open_dict_conn(db_path, fast_import=True)
    batch: list[tuple[dict[str, Any], list[str]]] = []
    total_entries = 0
    try:
        _begin_source_replace(conn, source_id, name, "tsv", src_lang, tgt_lang, len(raw_text.encode("utf-8")), priority=50)
        conn.commit()

        for line in raw_text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) < 2:
                continue
            lemma = cols[0].strip()
            lemma_norm = normalize_term(lemma)
            trans_raw = cols[1].strip()
            if not lemma or not lemma_norm or not trans_raw or lemma_norm == "lemma":
                continue
            translations = [t.strip() for t in trans_raw.split(";") if t.strip()][:8]
            pos = cols[2].strip() if len(cols) > 2 and cols[2].strip() else None
            article = cols[3].strip().lower() if len(cols) > 3 and cols[3].strip() else None
            plural = cols[4].strip() if len(cols) > 4 and cols[4].strip() else None
            rec = {
                "lemma": lemma,
                "lemma_norm": lemma_norm,
                "pos": pos,
                "article": article,
                "plural": plural,
                "translations": translations,
                "glosses": [],
                "gloss_lang": None,
                "grammar_note": cols[5].strip() if len(cols) > 5 and cols[5].strip() else None,
                "ipa": None,
            }
            batch.append((rec, []))
            if len(batch) >= 2000:
                e_cnt, _ = _flush_batch(conn, source_id, src_lang, tgt_lang, batch)
                total_entries += e_cnt
                batch.clear()

        if batch:
            e_cnt, _ = _flush_batch(conn, source_id, src_lang, tgt_lang, batch)
            total_entries += e_cnt
            batch.clear()

        _finalize_source(conn, source_id, total_entries, 0, len(raw_text.encode("utf-8")))
        return {"entries": total_entries, "forms": 0}
    finally:
        conn.close()


def start_kaikki_url_import_job(
    *,
    url: str,
    source_id: str,
    name: str,
    source_lang: str,
    target_lang: str,
) -> DictImportProgress:
    job_id = uuid.uuid4().hex[:12]
    prog = DictImportProgress(
        job_id=job_id,
        source_id=source_id,
        name=name,
        format="kaikki_jsonl",
        source_lang=source_lang.strip().lower(),
        target_lang=target_lang.strip().lower(),
        status="queued",
    )
    _jobs[job_id] = prog

    async def _runner() -> None:
        try:
            await asyncio.to_thread(
                _import_kaikki_from_url_sync,
                url,
                source_id=source_id,
                name=name,
                source_lang=source_lang,
                target_lang=target_lang,
                progress=prog,
            )
            prog.status = "done"
        except Exception as exc:
            prog.status = "error"
            prog.error_message = str(exc)
        finally:
            prog.finished_at = time.time()

    asyncio.create_task(_runner())
    return prog
