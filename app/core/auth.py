from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, urlparse

from fastapi import HTTPException, Request

from app import config
from app.db import get_db

SESSION_COOKIE_NAME = "lh_session"
_LAST_USED_FLUSH: dict[int, float] = {}
_LAST_USED_INTERVAL_SEC = 60.0
_VALID_KEY_CACHE: dict[int, tuple[float, bool, set[str]]] = {}
_KEY_CACHE_TTL_SEC = 30.0
_SESSION_SECRETS: dict[str, bytes] = {}
_COMPAT_BODY_AUTH_PATHS = frozenset({"/translate", "/detect", "/v2/translate"})
_MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def hash_api_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def invalidate_api_key_cache(key_id: int | None = None) -> None:
    if key_id is None:
        _VALID_KEY_CACHE.clear()
        _LAST_USED_FLUSH.clear()
    else:
        _VALID_KEY_CACHE.pop(int(key_id), None)
        _LAST_USED_FLUSH.pop(int(key_id), None)


def _get_session_secret() -> bytes:
    env_secret = os.getenv("SESSION_SECRET", "").strip()
    if env_secret:
        return env_secret.encode("utf-8")

    data_dir = Path(config.DATA_DIR)
    cache_key = str(data_dir)
    if cache_key in _SESSION_SECRETS:
        return _SESSION_SECRETS[cache_key]

    secret_file = data_dir / ".session_secret"
    data_dir.mkdir(parents=True, exist_ok=True)
    if secret_file.is_file():
        raw = secret_file.read_text(encoding="utf-8").strip()
        if raw:
            sec = raw.encode("utf-8")
            _SESSION_SECRETS[cache_key] = sec
            return sec

    generated = secrets.token_hex(32)
    try:
        secret_file.write_text(generated, encoding="utf-8")
        try:
            os.chmod(secret_file, 0o600)
        except OSError:
            pass
    except OSError:
        pass
    sec = generated.encode("utf-8")
    _SESSION_SECRETS[cache_key] = sec
    return sec


def _b64u_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64u_decode(text: str) -> bytes:
    pad = "=" * ((4 - (len(text) % 4)) % 4)
    return base64.urlsafe_b64decode(text + pad)


def create_session_cookie_value(key_id: int, scopes: list[str] | set[str], ttl_sec: int = 43200) -> str:
    payload = {
        "kid": int(key_id),
        "scopes": sorted({str(s) for s in scopes if s}),
        "exp": int(time.time()) + ttl_sec,
    }
    raw_b64 = _b64u_encode(json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    sig = hmac.new(_get_session_secret(), raw_b64.encode("ascii"), hashlib.sha256).digest()
    return f"{raw_b64}.{_b64u_encode(sig)}"


async def _is_key_active(key_id: int) -> tuple[bool, set[str]]:
    now = time.monotonic()
    cached = _VALID_KEY_CACHE.get(key_id)
    if cached and (now - cached[0]) < _KEY_CACHE_TTL_SEC:
        return cached[1], set(cached[2])

    async with get_db() as db:
        cur = await db.execute(
            "SELECT scopes_json, enabled FROM api_keys WHERE id = ?",
            (key_id,),
        )
        row = await cur.fetchone()

    if not row or not bool(row["enabled"]):
        _VALID_KEY_CACHE[key_id] = (now, False, set())
        return False, set()

    try:
        scopes = {str(s) for s in json.loads(row["scopes_json"] or "[]")}
    except Exception:
        scopes = set()
    _VALID_KEY_CACHE[key_id] = (now, True, scopes)
    return True, scopes


async def verify_session_cookie_value(raw: str | None) -> tuple[int, set[str]] | None:
    if not raw or "." not in raw:
        return None
    raw_b64, sig_b64 = raw.split(".", 1)
    expected_sig = _b64u_encode(
        hmac.new(_get_session_secret(), raw_b64.encode("ascii"), hashlib.sha256).digest()
    )
    if not hmac.compare_digest(sig_b64, expected_sig):
        return None

    try:
        payload = json.loads(_b64u_decode(raw_b64).decode("utf-8"))
        kid = int(payload.get("kid", -1))
        exp = int(payload.get("exp", 0))
        scopes = {str(s) for s in (payload.get("scopes") or [])}
    except Exception:
        return None

    if exp < int(time.time()):
        return None
    if kid == 0:
        return 0, (scopes or {"*"})
    if kid > 0:
        active, db_scopes = await _is_key_active(kid)
        if not active:
            return None
        return kid, db_scopes
    return None


def _extract_header_token(request: Request) -> str:
    auth_hdr = request.headers.get("Authorization", "").strip()
    lower_hdr = auth_hdr.lower()
    if lower_hdr.startswith("bearer "):
        return auth_hdr[7:].strip()
    if lower_hdr.startswith("deepl-auth-key "):
        return auth_hdr[15:].strip()
    return (
        request.headers.get("X-API-Key", "").strip()
        or request.headers.get("X-Internal-Token", "").strip()
    )


async def _extract_compat_body_token(request: Request) -> str:
    if request.url.path not in _COMPAT_BODY_AUTH_PATHS:
        return ""
    clen_hdr = request.headers.get("content-length")
    if clen_hdr and clen_hdr.isdigit() and int(clen_hdr) > 1_048_576:
        return ""

    ctype = request.headers.get("content-type", "").lower()
    try:
        if "multipart/form-data" in ctype:
            raw_bytes = await request.body()
            if len(raw_bytes) > 1_048_576:
                return ""
            form = await request.form()
            val = form.get("api_key") or form.get("auth_key") or ""
            return str(val).strip()

        raw = await request.body()
        if not raw or len(raw) > 1_048_576:
            return ""
        if "application/json" in ctype:
            parsed = json.loads(raw.decode("utf-8"))
            if isinstance(parsed, dict):
                return str(parsed.get("api_key") or parsed.get("auth_key") or "").strip()
        elif "application/x-www-form-urlencoded" in ctype:
            qs = parse_qs(raw.decode("utf-8", errors="ignore"), keep_blank_values=False)
            vals = qs.get("api_key") or qs.get("auth_key") or []
            return str(vals[0]).strip() if vals else ""
    except Exception:
        return ""
    return ""


async def authenticate_raw_token(token: str) -> tuple[int, set[str]] | None:
    if not token:
        return None
    if config.INTERNAL_API_TOKEN and hmac.compare_digest(token, config.INTERNAL_API_TOKEN):
        return 0, {"*"}

    key_hash = hash_api_key(token)
    async with get_db() as db:
        cur = await db.execute(
            "SELECT id, scopes_json FROM api_keys WHERE key_hash = ? AND enabled = 1",
            (key_hash,),
        )
        row = await cur.fetchone()
        if not row:
            return None
        try:
            scopes = {str(s) for s in json.loads(row["scopes_json"] or "[]")}
        except Exception:
            scopes = set()

        key_id = int(row["id"])
        now = time.monotonic()
        _VALID_KEY_CACHE[key_id] = (now, True, set(scopes))
        last_flush = _LAST_USED_FLUSH.get(key_id, 0.0)
        if now - last_flush >= _LAST_USED_INTERVAL_SEC:
            _LAST_USED_FLUSH[key_id] = now
            await db.execute("UPDATE api_keys SET last_used_at = datetime('now') WHERE id = ?", (key_id,))
            await db.commit()
    return key_id, scopes


def _check_cookie_csrf(request: Request) -> None:
    if request.method not in _MUTATING_METHODS:
        return
    if request.headers.get("X-Requested-With", "").strip().lower() == "fetch":
        return
    host_hdr = (request.headers.get("host") or request.url.netloc or "").strip().lower()
    origin_hdr = request.headers.get("origin", "").strip()
    referer_hdr = request.headers.get("referer", "").strip()
    for candidate in (origin_hdr, referer_hdr):
        if candidate:
            parsed_host = (urlparse(candidate).netloc or "").strip().lower()
            if parsed_host and host_hdr and parsed_host == host_hdr:
                return
    raise HTTPException(status_code=403, detail="CSRF validation failed for cookie-authenticated mutation")


def require_auth(scope: str = "translate", *, protected_in_split: bool = False) -> Callable[[Request], object]:
    """Dependency enforcing open / split / api_key auth modes via header, HttpOnly session cookie, or compat body."""
    async def _dependency(request: Request) -> None:
        mode = config.AUTH_MODE
        if mode == "open":
            return
        if mode == "split" and not protected_in_split:
            return

        token = _extract_header_token(request)
        if token:
            auth_res = await authenticate_raw_token(token)
            if not auth_res:
                raise HTTPException(status_code=401, detail="Invalid API key")
            _, scopes = auth_res
        else:
            cookie_val = request.cookies.get(SESSION_COOKIE_NAME)
            session_res = await verify_session_cookie_value(cookie_val) if cookie_val else None
            if session_res is not None:
                _check_cookie_csrf(request)
                _, scopes = session_res
            else:
                body_token = await _extract_compat_body_token(request)
                if not body_token:
                    raise HTTPException(status_code=401, detail="Missing API key or valid session")
                auth_res = await authenticate_raw_token(body_token)
                if not auth_res:
                    raise HTTPException(status_code=401, detail="Invalid API key")
                _, scopes = auth_res

        if "admin" not in scopes and "*" not in scopes and scope not in scopes:
            raise HTTPException(status_code=403, detail=f"API key lacks required scope '{scope}'")

    return _dependency
