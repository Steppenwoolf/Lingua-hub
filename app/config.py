from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env", override=False)

APP_VERSION = os.getenv("APP_VERSION", "1.0.0").strip() or "1.0.0"

HOST = os.getenv("HOST", "0.0.0.0").strip() or "0.0.0.0"
PORT = int(os.getenv("PORT", "8086"))

DATA_DIR = Path(os.getenv("DATA_DIR", str(BASE_DIR / "data")))
UPLOAD_DIR = DATA_DIR / "uploads"
SOURCE_PDF_DIR = DATA_DIR / "source_pdfs"
ASSETS_DIR = DATA_DIR / "assets"
EXPORTS_DIR = DATA_DIR / "exports"
DICTIONARIES_DIR = Path(os.getenv("DICTIONARIES_DIR", str(DATA_DIR / "dictionaries")))
DB_PATH = Path(os.getenv("DB_PATH", str(DATA_DIR / "lingua_hub.db")))
DICTIONARIES_DB_PATH = Path(os.getenv("DICTIONARIES_DB_PATH", str(DATA_DIR / "dictionaries.db")))

AUTH_MODE = os.getenv("AUTH_MODE", "open").strip().lower()
if AUTH_MODE not in ("open", "split", "api_key"):
    AUTH_MODE = "open"
INTERNAL_API_TOKEN = os.getenv("INTERNAL_API_TOKEN", "").strip()
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://books.home,http://translate.home,http://lingua.home",
    ).split(",")
    if origin.strip()
]

# Initial seed defaults for Local GPU (editable at runtime in SQLite provider_endpoints)
LM_STUDIO_BASE_URL = os.getenv("LM_STUDIO_BASE_URL", "http://192.168.88.254:8085").strip().rstrip("/")
LM_STUDIO_MODEL = os.getenv("LM_STUDIO_MODEL", "hy-mt3-7b").strip()
LM_EDITOR_MODEL = os.getenv("LM_EDITOR_MODEL", "qwen3.8-9b-distill").strip()
LM_CONNECT_TIMEOUT_MS = max(500, int(os.getenv("LM_CONNECT_TIMEOUT_MS", "2500")))
LM_REQUEST_TIMEOUT_MS = max(5000, int(os.getenv("LM_REQUEST_TIMEOUT_MS", "60000")))
LM_COMPLETE_TIMEOUT_MS = max(10000, int(os.getenv("LM_COMPLETE_TIMEOUT_MS", "180000")))
LM_COOLDOWN_MS = max(5000, int(os.getenv("LM_COOLDOWN_MS", "60000")))
LM_MAX_BATCH_QUEUE = max(1, int(os.getenv("LM_MAX_BATCH_QUEUE", "10")))

DEEPL_API_URL = os.getenv("DEEPL_API_URL", "https://api-free.deepl.com/v2/translate").strip()

CLOUD_CONCURRENCY = max(1, min(6, int(os.getenv("CLOUD_CONCURRENCY", "3"))))
GPU_POLL_INTERVAL_SEC = max(10, int(os.getenv("GPU_POLL_INTERVAL_SEC", "45")))
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(120 * 1024 * 1024)))
MAX_EPUB_UNCOMPRESSED_BYTES = int(os.getenv("MAX_EPUB_UNCOMPRESSED_BYTES", str(200 * 1024 * 1024)))
MAX_URL_RESPONSE_BYTES = int(os.getenv("MAX_URL_RESPONSE_BYTES", str(10 * 1024 * 1024)))
MAX_PDF_PAGES = int(os.getenv("MAX_PDF_PAGES", "3000"))
CHUNK_TARGET_CHARS = int(os.getenv("CHUNK_TARGET_CHARS", "1000"))

QUICK_CACHE_MAX_ENTRIES = max(0, int(os.getenv("QUICK_CACHE_MAX_ENTRIES", "20000")))
QUICK_CACHE_TTL_DAYS = max(0, int(os.getenv("QUICK_CACHE_TTL_DAYS", "90")))
CHUNK_CACHE_MAX_ENTRIES = max(0, int(os.getenv("CHUNK_CACHE_MAX_ENTRIES", "10000")))
CHUNK_CACHE_TTL_DAYS = max(0, int(os.getenv("CHUNK_CACHE_TTL_DAYS", "30")))
MAX_DICT_DOWNLOAD_BYTES = int(os.getenv("MAX_DICT_DOWNLOAD_BYTES", str(1500 * 1024 * 1024)))

WEB_DIST_DIR = Path(os.getenv("WEB_DIST_DIR", str(BASE_DIR / "web" / "dist")))
LEGACY_STATIC_DIR = Path(os.getenv("LEGACY_STATIC_DIR", str(BASE_DIR / "app" / "static")))
ENABLE_LIBRETRANSLATE_COMPAT = os.getenv("ENABLE_LIBRETRANSLATE_COMPAT", "true").strip().lower() in ("1", "true", "yes")
ENABLE_DEEPL_COMPAT = os.getenv("ENABLE_DEEPL_COMPAT", "true").strip().lower() in ("1", "true", "yes")
