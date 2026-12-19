from __future__ import annotations

import asyncio
import ipaddress
import socket
import zipfile
from pathlib import Path
from urllib.parse import urljoin, urlparse

import httpx

from app import config


class SecurityError(ValueError):
    """Raised when an input fails security validation (SSRF, zip-bomb, path traversal)."""


def _is_forbidden_ip(ip_str: str) -> bool:
    ip = ipaddress.ip_address(ip_str)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return not ip.is_global


def validate_public_url(url: str) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        raise SecurityError("Only http and https URLs are allowed")
    if not parsed.hostname:
        raise SecurityError("URL must include a hostname")

    host = parsed.hostname.lower()
    if host in ("localhost", "localhost.localdomain") or host.endswith(".home") or host.endswith(".local"):
        raise SecurityError(f"Access to local/internal host '{host}' is blocked")

    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        raise SecurityError(f"Could not resolve hostname '{host}': {exc}") from exc

    if not infos:
        raise SecurityError(f"No DNS records for '{host}'")

    for info in infos:
        ip_str = info[4][0]
        if _is_forbidden_ip(ip_str):
            raise SecurityError(f"Access to private/internal IP '{ip_str}' is blocked (SSRF protection)")

    return parsed.geturl()


async def validate_public_url_async(url: str) -> str:
    return await asyncio.to_thread(validate_public_url, url)


async def fetch_safe_url(url: str, max_redirects: int = 3) -> str:
    current_url = await validate_public_url_async(url)
    async with httpx.AsyncClient(follow_redirects=False, timeout=15.0) as client:
        for _ in range(max_redirects + 1):
            async with client.stream(
                "GET",
                current_url,
                headers={"User-Agent": "Mozilla/5.0 (compatible; LinguaHub/2.0)"},
            ) as resp:
                if resp.status_code in (301, 302, 303, 307, 308):
                    location = resp.headers.get("location")
                    if not location:
                        raise SecurityError("Redirect response missing Location header")
                    current_url = await validate_public_url_async(urljoin(current_url, location))
                    continue

                resp.raise_for_status()
                ctype = resp.headers.get("content-type", "").lower()
                if ctype and not any(t in ctype for t in ("text/html", "text/plain", "application/xhtml+xml", "text/markdown")):
                    raise SecurityError(f"Unsupported Content-Type: {ctype}")

                chunks: list[bytes] = []
                total = 0
                async for part in resp.aiter_bytes():
                    total += len(part)
                    if total > config.MAX_URL_RESPONSE_BYTES:
                        raise SecurityError("Remote page exceeds maximum allowed size")
                    chunks.append(part)
                return b"".join(chunks).decode(resp.encoding or "utf-8", errors="replace")

    raise SecurityError("Too many redirects")


def validate_magic_bytes(header: bytes, ext: str) -> None:
    ext = ext.lower()
    if ext == ".pdf" and not header.startswith(b"%PDF-"):
        raise SecurityError("Invalid PDF magic bytes")
    if ext == ".epub" and not header.startswith(b"PK\x03\x04"):
        raise SecurityError("Invalid EPUB magic bytes")


def ensure_within_dir(path: Path, base_dir: Path) -> bool:
    try:
        path.resolve().relative_to(base_dir.resolve())
        return True
    except ValueError:
        return False


def validate_epub_archive(file_path: Path) -> None:
    with open(file_path, "rb") as fh:
        validate_magic_bytes(fh.read(8), ".epub")
    if not zipfile.is_zipfile(file_path):
        raise SecurityError("Invalid EPUB archive")

    total_uncompressed = 0
    with zipfile.ZipFile(file_path, "r") as zf:
        infos = zf.infolist()
        if len(infos) > 2000:
            raise SecurityError("EPUB contains too many files")
        for info in infos:
            name = info.filename
            if name.startswith("/") or "\\" in name or ".." in Path(name).parts:
                raise SecurityError(f"Unsafe path inside EPUB archive: {name}")
            entry_actual = 0
            is_xml = name.lower().endswith((".xml", ".xhtml", ".html", ".opf", ".ncx"))
            head_checked = False
            with zf.open(info, "r") as f:
                while True:
                    chunk = f.read(65536)
                    if not chunk:
                        break
                    if is_xml and not head_checked:
                        head_checked = True
                        if b"<!ENTITY" in chunk[:4096].upper():
                            raise SecurityError(f"Unsafe XML entity declaration in {name}")
                    entry_actual += len(chunk)
                    total_uncompressed += len(chunk)
                    if total_uncompressed > config.MAX_EPUB_UNCOMPRESSED_BYTES:
                        raise SecurityError("EPUB uncompressed size exceeds safety limit (zip-bomb protection)")
                    if entry_actual > 1024 * 1024 and info.compress_size > 0 and (entry_actual / info.compress_size) > 100:
                        raise SecurityError(f"Suspicious compression ratio in EPUB entry: {name}")
