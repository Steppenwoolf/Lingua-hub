# Lingua-Hub

**Lingua-Hub** is a self-hosted, local-first, cloud-capable universal translation and language analysis hub. It combines a multi-provider translation gateway, an in-process GPU VRAM arbitrator, a 3-pass document/book/magazine translation workbench, offline SQLite dictionaries with SRS flashcards, and a deterministic model benchmark suite in a single **Python 3.12 + FastAPI** service with a **Vue 3** web UI.

Interactive OpenAPI docs are available at `/docs` once the server is running.

---

## Key Features

### 1. Interactive Playground & Language Analysis
- Translate words, phrases, and multi-paragraph passages with optional surrounding context (`auto`, `fast`, and `deep` modes).
- On-demand morphological and compound-word breakdown (`/v1/analyze`): lemma, grammatical article, plural, grammar notes, and word-component explanation.
- Live route telemetry (provider, model, `cached` vs. `fresh`, `fallback`, latency), copy button, character limit indicator (`20,000`), and session history.

### 2. Document, Book & Magazine Workbench
- **Inputs:** Upload `.epub`, `.pdf`, `.md`, `.txt`, fetch public article URLs (`trafilatura`), paste raw text, or ingest programmatically from external readers (multi-region PDF clips, text clips, full magazines).
- **3-Pass Translation Pipeline:**
  - **Pass 1 (Glossary):** Batched extraction of proper nouns, organizations, places, and recurring domain terms with live SSE progress.
  - **Pass 2 (Draft):** Contextual translation using matched glossary terms, rolling context, role-aware prompts, and automatic echo/truncation retry.
  - **Pass 3 (Editorial & QA):** QA-gated (length anomaly, empty output, wrong script, missing glossary stem, prompt leak) or full stylistic editing, run in a consolidated phase after Pass 2 to minimize VRAM model swaps.
- **EPUB Books:** Spine-order parsing, inline `<em>`, `<strong>`, and `<sup>` preservation, cover and image retention, chapter title translation, optional chapter summaries, and chapter enable/disable toggles.
- **PDF & Illustrated Magazines:** Supports standard PDFs and book-magazines (`magazine_book`), `page_range` slicing (e.g., `10-13`, `1,10-13`), visual TOC parsing, running header/footer removal, semantic role classification, cross-page paragraph stitching, and CPU-only selective figure extraction (PyMuPDF + Pillow).
- **Exports:** Reflowable EPUB, Bilingual EPUB, standalone HTML & Bilingual HTML (embedded base64 images), and Markdown (`.md`).
- **Side-by-Side Editor:** Paginated chunk editing, status/QA filters, single-chunk retranslate and Pass 3 actions, unsaved-edit protection during live SSE updates, chapter & glossary management, and `#project=<id>` deep-linking.

### 3. Hybrid Offline Dictionaries & SRS Flashcards
- Dedicated `dictionaries.db` (SQLite WAL) for zero-latency offline lookups.
- **Supported Formats:** Kaikki / Wiktionary streaming imports (`.jsonl`, `.jsonl.gz`), StarDict archives (`.zip`, `.tar.gz`, `.tgz`, `.tar.bz2`), `dict.cc` TSV, standard TSV, and JSON vocabulary bundles.
- **Auto-Growing Personal Dictionary:** Automatically captures clean lexical lookups with enrichment levels (`L1`–`L3`); manually edited `L3` entries are preserved.
- **Offline Compound Splitter:** Last-resort decompounder when online/LLM providers are unavailable.
- **Batch Wordlist Builder:** Pausable/resumable background LLM job to enrich uploaded frequency lists at low `P2` priority.
- **SRS Flashcards (`Vocab`):** Decks, cards, SM-2 / step-based scheduling (`new`, `learning`, `review`, `relearning`), four grades (`again`, `hard`, `good`, `easy`), review logs with undo, on-demand LLM morphological analysis, and JSON bundle import.

### 4. Live VRAM Arbitrator (Local GPU)
- Single-slot, in-process GPU queue with strict priority ordering:
  - **`P0` (Interactive):** Word lookups and morphological analysis.
  - **`P1` (Normal):** Snippets, OpenAI-compatible chat, and manual chunk retranslation.
  - **`P2` (Batch):** Background books, magazines, and dictionary batch jobs.
- Native LM Studio `/api/v1/models` lifecycle management with automatic model unloading/loading.
- **Isolated Circuit Breakers:** A timeout on a heavy `P2` batch chunk cools down only `P2` without blocking `P0` interactive lookups.

### 5. Dynamic Provider Registry & Routing Chains
- No hardcoded model lock-in. Register and configure any combination of:
  - `lm_studio` (local GPU via LM Studio / proxy)
  - `gemini` (native Google `generateContent` REST API with per-model `thinkingLevel` / `thinkingBudget`, RPM/TPM pacing, and daily RPD tracking resetting at midnight `America/Los_Angeles`)
  - `openai_compat` (OpenRouter, DeepSeek, Mistral, Ollama, vLLM, OpenAI, Groq, etc.)
  - `deepl` (DeepL REST API with automatic `EN-US`/`PT-PT` normalization and cooldown on quota/auth errors)
  - `google` (keyless web fallback: GTX → clients5)
  - `dictionary` (offline SQLite dictionary provider)
- Live model discovery (`GET /v1/providers/{id}/models`), selectable working models, per-model limit overrides (`limits.model_overrides`), and per-model cooldowns.
- User-ordered fallback chains per task tier (`word_fast`, `word_deep_analyze`, `snippet`, `book_pass1`, `book_pass2`, `book_pass3`) with configurable `offline_policy` (`wait_for_gpu` or `fallback_chain`) for book tiers.
- Dual isolated SQLite caches (`quick_translation_cache` and `chunk_translation_cache`) with configurable TTL and retention limits.

### 6. Built-in Model Benchmark Suite
- Deterministic scoring for word analysis (`/40`: strict raw JSON, repaired JSON, schema completeness, target-language script purity, article, lemma, plural, explanation) and passage translation (`/20`: paragraph count, hyphenation cleanup, glossary adherence).
- Create, clone, edit, and run custom dataset presets from the UI, inspect per-word results, and sort the leaderboard.

### 7. Compatibility APIs & Bilingual UI (EN / UK)
- **OpenAI-compatible:** `GET /v1/models`, `POST /v1/chat/completions` (JSON & SSE `stream: true`) with virtual routing aliases (`lingua/auto`, `lingua/fast`, `lingua/deep`, `lingua/local`, `lingua/cloud`).
- **LibreTranslate-compatible:** `GET /languages`, `POST /detect`, `POST /translate` (`ENABLE_LIBRETRANSLATE_COMPAT`).
- **DeepL-compatible:** `POST /v2/translate` (`ENABLE_DEEPL_COMPAT`).
- **External Reader Ingest:** `/v1/ingest/*` with deduplicated source-PDF caching, multi-region PDF clips, text clips, and magazine ingestion.
- **Web UI:** Vue 3, TypeScript, Vite, Tailwind CSS v4, and `vue-i18n` (`en` default, `uk` included), compiled into the image with zero runtime CDN dependencies.

---

## Architecture

```text
┌──────────────────────────────────────────────────────────────────────┐
│  Clients                                                             │
│  Web UI (Vue 3) · OpenAI SDK · LibreTranslate · DeepL · E-Readers    │
└──────────────────────────────────┬───────────────────────────────────┘
                                   │ HTTP / SSE (:8086)
┌──────────────────────────────────▼───────────────────────────────────┐
│  Lingua-Hub (Python 3.12 · FastAPI · uvicorn --workers 1)            │
│                                                                      │
│  ├── Auth (Bearer / DeepL-Auth-Key / X-API-Key / HttpOnly Session)   │
│  ├── ChainRouter ──► Quick Cache (SQLite WAL)                        │
│  ├── VramArbitrator (P0 > P1 > P2 + isolated breakers)               │
│  ├── WorkerManager (3-pass EPUB/PDF/Magazine pipeline + SSE)         │
│  ├── Ingestion & Export (PyMuPDF, Pillow, ebooklib, trafilatura)     │
│  ├── Dictionaries & SRS Engine (dictionaries.db)                     │
│  └── Benchmark Runner & Deterministic Scoring                        │
└──────────┬──────────────────┬──────────────────┬─────────────────────┘
           ▼                  ▼                  ▼
  Local GPU (LM Studio)   Cloud LLMs       Web MT & Local SQLite
  /api/v1/models +        Gemini / Gemma   DeepL · Google ·
  /v1/chat/completions    OpenAI-compat    lingua_hub.db / dictionaries.db
```

**Why `--workers 1`?** The `VramArbitrator`, RPM/TPM rate-limit windows, SSE subscribers, and background job state live in memory inside a single asyncio event loop. CPU-bound work (PDF/EPUB parsing, Pillow image extraction, dictionary imports, exports) runs in background threads via `asyncio.to_thread()`.

---

## Quick Start

### Option 1: Docker Compose (Recommended)
The production `Dockerfile` uses a multi-stage build (`node:22-alpine` → `python:3.12-slim`) with a hardened container (`read_only: true`, non-root `USER 1000:1000`, `cap_drop: [ALL]`, `no-new-privileges`, `tmpfs: [/tmp]`, and a Python `urllib` healthcheck on `127.0.0.1:8086/v1/health`).

```bash
git clone https://github.com/<your-username>/lingua-hub.git
cd lingua-hub
cp .env.example .env
# Edit .env with your LM Studio URL and/or cloud API keys

# Create writable host directories owned by UID/GID 1000 (Linux / NAS)
mkdir -p data benchmarks/datasets benchmarks/results
chown -R 1000:1000 data benchmarks/datasets benchmarks/results

docker compose up -d --build
```

Verify health:
```bash
curl http://127.0.0.1:8086/v1/health
```

Open the Web UI at `http://localhost:8086` and Swagger docs at `http://localhost:8086/docs`.

### Option 2: Local Development
**Requirements:** Python 3.12+, Node.js 22+.

```bash
# 1. Backend environment
python -m venv .venv
source .venv/bin/activate  # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env

# 2. Build frontend (served by FastAPI from web/dist)
cd web
npm install
npm run build
cd ..

# 3. Start server
uvicorn app.main:app --host 0.0.0.0 --port 8086 --workers 1 --timeout-graceful-shutdown 15
```

For frontend hot-reload during development, run `npm run dev` inside `web/`.

---

## Configuration

Copy `.env.example` to `.env`. Most runtime settings, provider endpoints, and routing chains can also be edited live in the Web UI.

| Variable | Default | Description |
|---|---|---|
| `HOST` / `PORT` | `0.0.0.0` / `8086` | Server bind address and port |
| `DATA_DIR` | `./data` | Root directory for SQLite DBs, uploads, assets, and exports |
| `DB_PATH` | `./data/lingua_hub.db` | Primary SQLite database path |
| `DICTIONARIES_DB_PATH` | `./data/dictionaries.db` | Offline dictionaries and SRS database path |
| `AUTH_MODE` | `open` | Authentication mode: `open`, `split`, or `api_key` |
| `INTERNAL_API_TOKEN` | *(empty)* | Master token (`*` scope when `AUTH_MODE != open`) |
| `CORS_ORIGINS` | `http://localhost:5173,...` | Comma-separated allowed origins |
| `LM_STUDIO_BASE_URL` | `http://localhost:1234` | LM Studio (or LAN proxy) base URL |
| `GEMINI_API_KEY` | *(empty)* | Google AI Studio API key (Gemini / Gemma) |
| `DEEPL_API_KEY` / `DEEPL_API_URL` | *(empty)* / Free API URL | DeepL REST credentials |
| `CLOUD_CONCURRENCY` | `3` | Max concurrent cloud LLM chunks per Pass 2/3 batch |
| `ENABLE_LIBRETRANSLATE_COMPAT` | `true` | Enable `/languages`, `/detect`, `/translate` |
| `ENABLE_DEEPL_COMPAT` | `true` | Enable `/v2/translate` |
| `MAX_UPLOAD_BYTES` | `125829120` (120 MB) | Maximum uploaded file size |
| `MAX_PDF_PAGES` | `3000` | Maximum page count for uploaded PDFs |

### Authentication Modes (`AUTH_MODE`)
- **`open`** — Isolated, trusted local LAN only (logs a warning at startup). Do **not** expose publicly.
- **`split`** — Translation, analysis, dictionary lookup, and compat adapters remain open on LAN; admin/project/provider/secret routes require auth.
- **`api_key`** — Only `/v1/health`, `/v1/languages`, `/v1/auth/session`, and `/v1/auth/me` are public; all other endpoints require authentication.

---

## Core API Endpoints

| Prefix | Purpose |
|---|---|
| `POST /v1/translate`, `/v1/translate/batch` | Single and batch translation via routing chains |
| `POST /v1/analyze` | Morphological, grammatical, and compound-word analysis |
| `POST /v1/llm/complete` | Direct chat completion targeting a provider or task tier |
| `/v1/projects/*` | Document/book/magazine upload, chapters, chunks, glossary, Pass 1–3 control, SSE `/events`, `/assets/{filename}`, `/export` |
| `/v1/ingest/*` | External reader integration (`source-pdf`, `pdf-clips`, `text-clips`, `ingest-magazine`) |
| `/v1/dictionaries/*` | Offline lookup, Kaikki/StarDict/TSV imports, entry browse/edit, batch generator |
| `/v1/vocab/*` | SRS decks, cards, study queue, grading, undo, and bundle import |
| `/v1/benchmarks/*` | Benchmark datasets CRUD, async runs, job status/cancel, and results |
| `/v1/providers/*`, `/v1/chains/*` | Provider CRUD, model discovery, tests, and routing chains |
| `/v1/api-keys/*`, `/v1/provider-secrets/*` | Scoped `lh_*` API keys and masked `.env` provider secret updates |
| `GET /v1/health`, `/v1/usage`, `DELETE /v1/cache` | Health check (`?probe=true`), daily usage telemetry, cache clearing |

### Compatibility Examples

**OpenAI SDK** (`GET /v1/models`, `POST /v1/chat/completions`):
```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8086/v1", api_key="lh_...")
resp = client.chat.completions.create(
    model="lingua/auto",
    messages=[{"role": "user", "content": "Translate to English: Guten Morgen"}],
)
print(resp.choices[0].message.content)
```

**LibreTranslate** (`POST /translate`):
```bash
curl -X POST http://localhost:8086/translate \
  -H "Content-Type: application/json" \
  -d '{"q": "Guten Morgen", "source": "de", "target": "en", "api_key": "lh_..."}'
```

**DeepL-compatible** (`POST /v2/translate`):
```bash
curl -X POST http://localhost:8086/v2/translate \
  -H "Authorization: DeepL-Auth-Key lh_..." \
  -H "Content-Type: application/json" \
  -d '{"text": ["Guten Morgen"], "source_lang": "DE", "target_lang": "EN"}'
```

---

## Security
- **SSRF Protection:** URL ingestion and Kaikki dictionary downloads validate DNS-resolved IPs against private, loopback, link-local, multicast, reserved, and unspecified ranges on every redirect hop (`follow_redirects=False`).
- **Archive Bomb Protection:** Streaming gzip, ZIP, and tar extraction enforces strict decompressed byte caps regardless of archive header claims.
- **SVG Stripping:** `.svg` assets are excluded from export embedding to prevent stored XSS/XXE.
- **Atomic Secret Storage:** Provider API keys updated via UI/API are written atomically to `.env` with `0o600` permissions and proper dotenv escaping; system tokens (`INTERNAL_API_TOKEN`, `ADMIN_API_KEY`, `AWS_SECRET_ACCESS_KEY`, etc.) are blocked.
- **Scoped API Keys:** `translate`, `llm`, `projects`, `ingest`, `read`, `vocab`, `benchmarks`, `admin`, `*`.

---

## Testing & Verification

```bash
# Install dev dependencies
pip install -r requirements-dev.txt

# Backend test suite
python -m pytest -q tests/

# Frontend type-check & production build
cd web && npm run build
```

---

## License

MIT License. Contributions, bug reports, and pull requests are welcome.
