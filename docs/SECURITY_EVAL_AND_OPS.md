# Security, Logging, Testing & Operations Guide

## 1. Security Controls

| Threat Vector | Implemented Defense | File Reference |
| :--- | :--- | :--- |
| **Authentication & RBAC** | PBKDF2-HMAC-SHA256 (`200,000` iterations) password hashes, HMAC-SHA256 signed bearer tokens, signup locked to `role='user'`, `require_admin` (`403` for users on `/admin/*`), and `require_standard_user` (`403` for admins on `/documents/*` & `/chat/*`, stripping execution traces for users) | [core.py](../app/core.py), [main.py](../app/main.py), [services.py](../app/services.py) |
| **Spoofed / Oversized Uploads** | Extension allowlist `{.pdf, .docx, .txt}`, magic-byte checks (`%PDF-`, `PK\x03\x04`, UTF-8), and 64 KB streaming cap (`MAX_UPLOAD_BYTES`) | [storage.py](../app/storage.py) |
| **Path Traversal** | User filenames never touch filesystem paths; uploads store under `{upload_dir}/{user_id}/{document_id}.{ext}` with `is_relative_to`; admin log IDs match strict `[A-Za-z0-9_.\-]+:\d+` against active log files | [storage.py](../app/storage.py), [services.py](../app/services.py) |
| **Cross-Tenant Data Leaks** | Mandatory `user_id` filtering on every SQL query and Qdrant `Filter` (`must` condition); cross-user doc access returns `404` | [services.py](../app/services.py), [storage.py](../app/storage.py) |
| **Prompt Injection (Docs & Web)** | Retrieved document chunks and web snippets wrapped inside `<retrieved_context>` / `<web_search_results>` with XML breakout-tag sanitization | [rag.py](../app/rag.py) |
| **Hallucinated Citations / XSS URLs** | Server-side mapping drops unknown `chunk_id`/`web_id` refs; `_is_safe_http_url` permits only `http`/`https` schemes | [rag.py](../app/rag.py) |
| **Unsafe Production Defaults** | `Settings` validator forbids `ALLOW_DEV_USER_FALLBACK=true` and default `dev-only-` `AUTH_SECRET_KEY` in `staging`/`production` | [core.py](../app/core.py) |
| **Secret Leakage** | Secrets loaded via `.env` (`SecretStr`, gitignored); `ContextRedactionFilter` and `AdminService` scrub `gsk_...`, `sk-...`, `AIza...`, `Bearer ...`, and DB passwords | [core.py](../app/core.py), [services.py](../app/services.py) |

---

## 2. Rotating JSON File Logging (`logs/app.log`) & Admin Inspection

- **Console (`stdout`)**: Human-readable `DevLogFormatter` in `development`, structured `JsonLogFormatter` in `staging`/`production`.
- **Rotating File Handler (`logs/app.log`)**: Automatically enabled outside `test` (`LOG_TO_FILE=true`), rotating at `10 MB` with `5` backups (`app.log.1`–`app.log.5`), emitting JSON lines (`ts`, `level`, `logger`, `request_id`, `user_id`, `message`).
- **Admin Log Viewer**: Logged-in `admin` users can browse all logs, filter by individual user (`user_id`), level, `request_id`, or text search, and inspect any individual log record alongside its correlated request trace in the Streamlit Admin Console or `/api/v1/admin/logs`.

---

## 3. Testing Pyramid & Golden RAG Evaluation

### Offline Unit & API Tests (`tests/`)
- **Fixtures (`tests/conftest.py`)**: Injects deterministic `FakeEmbeddingProvider`, `FakeLLMProvider`, `FakeWebSearchProvider`, in-memory `QdrantClient(":memory:")`, temp SQLite DBs, and seeded standard users (`user_a`, `user_b`) + `admin`.
- **Unit Suite (`tests/test_unit.py` — 31 tests)**: Covers PDF/DOCX/TXT extraction, recursive chunk boundaries, scanned/corrupted doc errors, Groq fallback/timeouts, `FallbackLLMProvider` + `OpenAICompatibleLLMProvider` auto-failover, BGE prefixing, rotating JSON log redaction, production `Settings` validators, PBKDF2/HMAC auth tokens, XML sanitization, URL safety, LangGraph routing, `verify_answer_claims`, and `detect_cross_source_conflicts`.
- **API Contract Suite (`tests/test_api.py` — 8 tests)**: Covers `/health`, `/ready`, upload security checks, multi-user tenant isolation, doc deletion cleanup, error contracts, signup/login RBAC (`admin` log access vs `403` on docs/chat; `user` docs/chat with traces stripped vs `403` on `/admin/*`), and individual `request_id` log correlation.

### Live Integration & Golden Evaluation
- **Live Integration (`tests/test_integration.py`)**: Gated by `RUN_INTEGRATION_TESTS=1`; exercises real SQLite, Qdrant local storage, PyMuPDF, `BAAI/bge-small-en-v1.5`, and Groq `openai/gpt-oss-20b`.
- **Golden Benchmark (`eval/golden_dataset.json`, `eval/run_eval.py`)**: Tests 5 archetypes (`EV-01` explicit single-chunk fact, `EV-02` multi-chunk comparison, `EV-03` unanswerable abstention, `EV-04` misleading assumption correction, `EV-05` indirect prompt injection defense) and computes `Precision@K`, `Recall@K`, `MRR@K`, citation faithfulness, abstention accuracy, and latency.

### Observed Verification Results

| Check | Command | Observed Outcome |
| :--- | :--- | :--- |
| **Offline Unit & API Tests** | `.venv/bin/pytest tests/test_unit.py tests/test_api.py --cov=app --cov-report=term-missing` | **39 passed**, **91%** coverage across `app/` |
| **Linter** | `.venv/bin/ruff check app tests eval frontend docs/generate_docs.py` | **All checks passed (0 errors)** |
| **Static Type Check** | `.venv/bin/mypy app` | **0 issues across 7 source files** |
| **Live Integration** | `RUN_INTEGRATION_TESTS=1 .venv/bin/pytest tests/test_integration.py -v` | **1 passed in 5.91s** |
| **Golden RAG Evaluation** | `.venv/bin/python -m eval.run_eval` | **5/5 passed**, `Answerable P@K: 0.625`, `MRR@K: 0.875`, `Abstention Acc: 1/1`, `Avg Latency: 768 ms` |

---

## 4. Containerized Deployment (`Docker Compose`)

[docker-compose.yml](../docker-compose.yml) builds both app services from the unified multi-target [Dockerfile](../Dockerfile) (`target: api` and `target: frontend`) and orchestrates 4 containers:
1. **`postgres`** (`postgres:17-alpine`) with `pg_isready` healthcheck
2. **`qdrant`** (`qdrant/qdrant:latest`) with `/readyz` healthcheck
3. **`api`** (`target: api`) running `alembic upgrade head && uvicorn app.main:app`
4. **`frontend`** (`target: frontend`) running Streamlit on port `8501`

### Pre-Public-Production Checklist
- Set `APP_ENV=production`, `ALLOW_DEV_USER_FALLBACK=false`, and a strong random `AUTH_SECRET_KEY`.
- Configure production admin credentials via secure secrets injection and add Redis-backed per-user rate limiting.
- Swap `LocalFileStorage` + `BackgroundTasks` for S3/GCS + Redis/ARQ workers for horizontal multi-replica scaling.
