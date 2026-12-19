from __future__ import annotations

import sys
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from app import config
from app.api.v1_admin import get_usage, health as admin_health, router as admin_router
from app.api.v1_benchmarks import router as benchmarks_router
from app.api.v1_compat import router as compat_router
from app.api.v1_dictionaries import router as dictionaries_router
from app.api.v1_ingest import router as ingest_router
from app.api.v1_openai import router as openai_router
from app.api.v1_projects import router as projects_router
from app.api.v1_translate import router as translate_router
from app.api.v1_vocab import router as vocab_router
from app.core.auth import require_auth
from app.core.vram import vram_arbitrator
from app.db import init_db
from app.dictionaries.store import init_dictionary_db
from app.pipeline.worker import worker_manager
from app.providers.base import close_http_client, init_http_client
from app.providers.registry import seed_default_providers_and_chains


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if config.AUTH_MODE == "open":
        print(
            "[lingua-hub] WARNING: AUTH_MODE=open (LAN trusted mode; set AUTH_MODE=split|api_key for restricted access)",
            file=sys.stderr,
        )
    await init_db()
    await init_dictionary_db()
    await seed_default_providers_and_chains()
    await init_http_client()
    yield
    await worker_manager.stop_all()
    await vram_arbitrator.shutdown()
    await close_http_client()


app = FastAPI(
    title="Lingua-Hub Universal Translation Platform",
    version=config.APP_VERSION,
    description="Local-first + cloud-capable universal translation router, VRAM arbitrator, and document engine.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_credentials=("*" not in config.CORS_ORIGINS),
    allow_methods=["*"],
    allow_headers=["*"],
)

# Canonical v2 API
app.include_router(translate_router)
app.include_router(admin_router)
app.include_router(benchmarks_router)
app.include_router(dictionaries_router)
app.include_router(vocab_router)
app.include_router(openai_router)
app.include_router(projects_router, prefix="/v1")
app.include_router(ingest_router, prefix="/v1/ingest")
app.include_router(compat_router)

# Zero-downtime legacy Studio & BookOrbit mirrors
app.include_router(projects_router, prefix="/api", include_in_schema=False)
app.include_router(ingest_router, prefix="/api/internal", include_in_schema=False)
app.add_api_route("/api/health", admin_health, methods=["GET"], include_in_schema=False)
app.add_api_route(
    "/api/usage",
    get_usage,
    methods=["GET"],
    dependencies=[Depends(require_auth("admin", protected_in_split=True))],
    include_in_schema=False,
)

web_assets_dir = config.WEB_DIST_DIR / "assets"
if web_assets_dir.is_dir():
    app.mount("/assets", StaticFiles(directory=str(web_assets_dir)), name="web_assets")

if config.LEGACY_STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(config.LEGACY_STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def root() -> Response:
    web_index = config.WEB_DIST_DIR / "index.html"
    if web_index.is_file():
        return FileResponse(web_index)
    legacy_index = config.LEGACY_STATIC_DIR / "index.html"
    if legacy_index.is_file():
        return FileResponse(legacy_index)
    return JSONResponse({"service": "lingua-hub", "version": config.APP_VERSION, "docs": "/docs", "health": "/v1/health"})


@app.get("/legacy", include_in_schema=False)
async def legacy_ui() -> Response:
    legacy_index = config.LEGACY_STATIC_DIR / "index.html"
    if legacy_index.is_file():
        return FileResponse(legacy_index)
    return JSONResponse({"detail": "Legacy UI not found"}, status_code=404)
