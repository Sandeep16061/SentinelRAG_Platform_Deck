# Grounded RAG & LangGraph Web Assistant (`SentinelRAG`)

An evidence-grounded, $0-cost **Agentic RAG & Verification Platform** built with **FastAPI**, **Pydantic v2**, **LangGraph**, **Qdrant**, **PostgreSQL/SQLite**, **SQLAlchemy**, **Alembic**, **BAAI/bge-small-en-v1.5**, **Groq (`openai/gpt-oss-20b`)**, **DDGS Web Search**, **Rotating JSON Logging**, and a **Streamlit UI**.

---

## Key Highlights

- **Account Gate & Two-Way RBAC**:
  - Dedicated **Sign In / Create Account** experience with PBKDF2-HMAC-SHA256 passwords and signed HMAC-SHA256 bearer tokens (`POST /api/v1/auth/register` always creates standard `user` accounts).
  - **`admin`** users see **only the Logging Dashboard** (browse all logs, filter by individual user/request/level, inspect single-log correlated traces; `/documents/*` and `/chat/*` return `403 Forbidden`).
  - **`user`** accounts see **Document Ingestion & RAG Chat** with **minimized** `Sources & Citations` cards and stripped execution traces (`/admin/*` returns `403 Forbidden`).
- **6-Node LangGraph `StateGraph` ([rag.py](app/rag.py))**:
  - Supports **Auto (Docs + Web + Chat)**, **Strict Docs Only**, **Web Search Only**, and **AI Chat Only**, plus an **Epistemic Claim Auditor** and **Cross-Source Conflict Detector**.
- **Compact 6-Folder & 6-Module Architecture**:
  - Consolidated codebase with zero duplicate helpers and full production parity.

---

## Consolidated 6-Folder Structure

```text
python_2/
├── app/                     # 6 core Python modules (+ __init__.py)
│   ├── core.py              # Settings, exceptions, rotating JSON logs, PBKDF2 & HMAC tokens
│   ├── models.py            # Async SQLAlchemy 2.x ORM (6 tables) & Pydantic v2 schemas
│   ├── storage.py           # Upload validation, PDF/DOCX/TXT extraction, chunking & Qdrant
│   ├── rag.py               # Groq/Fallback/OpenAI-compat/BGE/DDGS, Claim Auditor & LangGraph
│   ├── services.py          # AuthService, DocumentService, ChatService & AdminService
│   └── main.py              # AppContainer DI, RBAC guards, /api/v1 routers & create_app()
├── alembic/                 # Async Alembic setup & squashed 0001_initial_schema.py
├── docs/                    # Architecture/API, Security/Eval, generator & PPTX/PDF decks
├── eval/                    # Golden 5-case RAG evaluation dataset & runner
├── frontend/                # Role-aware Streamlit UI (:8501)
├── tests/                   # Consolidated unit, API contract & live integration tests
├── Dockerfile               # Multi-target build (api + frontend)
├── docker-compose.yml       # Postgres 17 + Qdrant + FastAPI + Streamlit
└── pyproject.toml           # Dependencies, pytest, coverage, ruff & mypy config
```

---

## Documentation & Deliverables

- **Portfolio Presentation Deck (12 Slides)**: [SentinelRAG_Platform_Deck.pptx](docs/SentinelRAG_Platform_Deck.pptx)
- **Codebase & Folder PDF Guide**: [SentinelRAG_Codebase_Guide.pdf](docs/SentinelRAG_Codebase_Guide.pdf)
- **Unified Deck & PDF Generator**: [generate_docs.py](docs/generate_docs.py)
- **Architecture & REST API Reference**: [ARCHITECTURE_AND_API.md](docs/ARCHITECTURE_AND_API.md)
- **Security, Testing, Eval & Docker Ops**: [SECURITY_EVAL_AND_OPS.md](docs/SECURITY_EVAL_AND_OPS.md)

---

## Quickstart (Local Zero-Cost Mode)

1. **Configure `.env`** (copy [.env.example](.env.example) and set `GROQ_API_KEY` and `AUTH_SECRET_KEY`).
2. **Apply database migrations**:
   ```bash
   .venv/bin/alembic upgrade head
   ```
3. **Start the FastAPI backend**:
   ```bash
   .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
   ```
   Swagger UI: <http://127.0.0.1:8000/docs> | Readiness: <http://127.0.0.1:8000/api/v1/ready>
4. **Start the Streamlit frontend**:
   ```bash
   .venv/bin/streamlit run frontend/streamlit_app.py --server.port 8501
   ```
   UI: <http://127.0.0.1:8501> *(local dev seed accounts `admin@local.dev` and `dev@local.dev` require configuring credentials when deploying beyond localhost).*

---

## Testing, Linting & Evaluation

- **Offline Unit & API Suite** (`39 passed`, **91%** coverage across `app/`):
  ```bash
  .venv/bin/pytest tests/test_unit.py tests/test_api.py --cov=app --cov-report=term-missing
  ```
- **Static Quality & Types**:
  ```bash
  .venv/bin/ruff check app tests eval frontend docs/generate_docs.py && .venv/bin/mypy app
  ```
- **Live Integration & Golden RAG Eval** (`5/5 passed`, `P@K: 0.625`, `MRR@K: 0.875`):
  ```bash
  RUN_INTEGRATION_TESTS=1 .venv/bin/pytest tests/test_integration.py -v
  .venv/bin/python -m eval.run_eval
  ```
