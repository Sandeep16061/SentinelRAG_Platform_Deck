# System Architecture & REST API Reference

This document describes the consolidated 6-folder architecture, role-based access control, 6-node LangGraph workflow, database schema, and REST API contracts of **SentinelRAG (Grounded RAG & LangGraph Assistant)**.

---

## 1. Consolidated 6-Folder & 6-Module Architecture

```text
python_2/
├── app/                              # 6 core Python backend modules (+ __init__.py)
│   ├── core.py                       # Pydantic Settings, typed exceptions, rotating JSON logs, PBKDF2 & HMAC tokens
│   ├── models.py                     # Async SQLAlchemy 2.x ORM (6 tables) & Pydantic v2 API contracts
│   ├── storage.py                    # Extension/magic-byte checks, UUID local storage, PDF/DOCX/TXT extraction, chunker & Qdrant store
│   ├── rag.py                        # Groq + FallbackLLMProvider/OpenAI-compat, BGE embeddings, DDGS web, XML prompts, Claim Auditor & 6-node LangGraph
│   ├── services.py                   # AuthService, DocumentService, ChatService & AdminService (strict RBAC + log reader)
│   └── main.py                       # AppContainer DI, auth/role guards, all /api/v1 routers, lifespan & create_app()
├── alembic/                          # Single squashed schema migration (0001_initial_schema.py)
├── docs/                             # Consolidated architecture, security/eval docs, generator & PPTX/PDF deliverables
├── eval/                             # Golden 5-case RAG evaluation dataset & runner
├── frontend/                         # Streamlit UI (Login/Signup gate, Admin Logs Console, Minimized RAG Chat)
└── tests/                            # Consolidated test suite (conftest, unit, API contracts, live integration)
```

---

## 2. High-Level Architecture

```mermaid
flowchart LR
    User["User / Admin (Browser)"] --> UI["Streamlit Frontend (:8501)\nLogin Gate · Minimized Chat · Admin Logs"]
    User -->|"REST / Swagger"| API["FastAPI REST API (:8000)"]
    UI -->|"HTTPX + Bearer Token"| API

    subgraph Core["Application Core"]
        API --> Auth["RBAC & Request-ID Middleware\n(User & Admin Guards)"]
        Auth --> DocsSvc["Document & Ingestion Service\n(PyMuPDF / DOCX / TXT)"]
        Auth --> ChatSvc["LangGraph StateGraph (6 Nodes)\n& Epistemic Verifier"]
        Auth --> AdminSvc["Admin Service\n(Users & Redacted JSON Logs)"]
    end

    DocsSvc -->|"UUID-keyed Files"| Store["Local Storage (./data/uploads)"]
    DocsSvc -->|"384d Embeddings"| Embed["BAAI/bge-small-en-v1.5"]
    DocsSvc -->|"UUIDv5 Upsert"| Qdrant["Qdrant Vector DB"]
    DocsSvc -->|"Documents & Jobs"| DB["SQLite (Dev) / PostgreSQL 17 (Prod)"]

    ChatSvc -->|"Query + Claim Audit Embeddings"| Embed
    ChatSvc -->|"user_id Filtered Search"| Qdrant
    ChatSvc -->|"Free Live Search"| DDGS["DDGS Web Provider"]
    ChatSvc -->|"Structured JSON"| Groq["Groq API (openai/gpt-oss-20b)"]
    ChatSvc -->|"Sessions, Citations, Audits"| DB
    AdminSvc -->|"Read Redacted Logs"| Logs["Rotating JSON Logs (logs/app.log)"]
    AdminSvc -->|"User & Counts"| DB
```

---

## 3. LangGraph Agentic Workflow (`app/rag.py`)

```mermaid
flowchart TD
    Start(["START"]) --> Route["route_query"]
    Route -->|"GENERAL_CHAT or HYBRID (no docs + greeting)"| Synth["synthesize_answer"]
    Route -->|"WEB_ONLY"| Web["web_search"]
    Route -->|"STRICT_DOCS or HYBRID (has docs)"| Docs["retrieve_docs"]

    Docs -->|"STRICT_DOCS & 0 hits"| Abstain["abstain_no_docs"]
    Docs -->|"HYBRID & web enabled & (web cue or 0 hits)"| Web
    Docs -->|"Docs found & no web needed"| Synth

    Web --> Synth
    Synth --> Verify["verify_claims (Epistemic Audit & Conflict Guard)"]
    Verify --> EndNode(["END"])
    Abstain --> EndNode
```

---

## 4. Relational Database Schema & Migrations

- **SQL (`PostgreSQL 17` / `SQLite + aiosqlite`)** holds users (with roles and PBKDF2 hashes), documents, jobs, sessions, messages, citations, prediction contexts, and verification reports.
- **Qdrant (`document_chunks`)** stores `384`-dimensional `COSINE` vectors and minimal chunk payloads filtered by `user_id` and `document_id`.

```mermaid
erDiagram
    USERS ||--o{ DOCUMENTS : owns
    USERS ||--o{ CHAT_SESSIONS : owns
    DOCUMENTS ||--o{ DOCUMENT_PROCESSING_JOBS : tracks
    CHAT_SESSIONS ||--o{ CHAT_MESSAGES : contains
    CHAT_MESSAGES ||--o{ CHAT_CITATIONS : cites
    DOCUMENTS ||--o{ CHAT_CITATIONS : referenced_by

    USERS {
        uuid id PK
        string email UK
        string full_name
        string role
        string password_hash
        string api_key_hash UK
        boolean is_active
        datetime created_at
    }
    DOCUMENTS {
        uuid id PK
        uuid user_id FK
        string original_filename
        string storage_key
        string file_type
        bigint file_size_bytes
        string sha256_hash
        string status
        int page_count
        int chunk_count
    }
    CHAT_MESSAGES {
        uuid id PK
        uuid session_id FK
        string role
        text content
        boolean is_grounded
        string response_mode
        json web_sources
        json node_trace
        json prediction_context
        json verification_report
    }
```

### Alembic Migrations (`alembic/versions/`)
- `0001_initial_schema.py`: Squashed initial schema creating all 6 tables (`users` with `full_name`, `role`, `password_hash`, nullable `api_key_hash`; `documents`; `document_processing_jobs`; `chat_sessions`; `chat_messages` with `response_mode`, `web_sources`, `node_trace`, `prediction_context`, `verification_report`; and `chat_citations` with `ON DELETE SET NULL`), plus all relational and lookup indexes.

---

## 5. REST API Reference (`/api/v1`)

Interactive OpenAPI/Swagger documentation is available at **`http://127.0.0.1:8000/docs`**.

## Authentication & Authorization

- **Signup & Login**: `POST /api/v1/auth/register` and `POST /api/v1/auth/login` return a signed HMAC-SHA256 Bearer token (`v1.<payload>.<signature>`) and user role (`user` or `admin`).
- **Headers**: `Authorization: Bearer <TOKEN_OR_API_KEY>` (and optional `X-Request-ID`).
- **RBAC**:
  - Every `/api/v1/admin/*` route requires `role == "admin"` (`403 Forbidden` for standard users).
  - Document and chat routes (`/api/v1/documents/*`, `/api/v1/chat/*`) require `role == "user"` (`403 Forbidden` for `admin`, restricting admins strictly to logging) and strip internal `node_trace` / `prediction_context` traces from user responses.

## Standard Error Format

```json
{
  "error": {
    "code": "FORBIDDEN",
    "message": "Administrator privileges required.",
    "request_id": "90a94b56acec4fa7"
  }
}
```

---

## Authentication Endpoints (`/api/v1/auth`)

- **`POST /api/v1/auth/register`** (`201 Created`, `409 Conflict`, `422`)
  - Body: `{"email": "alex@example.com", "password": "StrongPassword!1", "full_name": "Alex Rivera"}`
  - Always registers `role: "user"` (ignores any client attempt to elevate privileges).
- **`POST /api/v1/auth/login`** (`200 OK`, `401 Unauthorized`)
  - Body: `{"email": "admin@local.dev", "password": "Admin@12345"}`
  - Returns `{"access_token": "v1....", "token_type": "bearer", "expires_in": 86400, "user": {...}}`.
- **`GET /api/v1/auth/me`** (`200 OK`, `401`)
  - Returns `user_id`, `email`, `full_name`, `role`, `is_active`, `created_at`.

---

## Admin Endpoints (`/api/v1/admin` — Admin Role Only)

- **`GET /api/v1/admin/users`** (`200 OK`, `401`, `403`)
  - Returns all registered users with `role`, `is_active`, `document_count`, and `session_count`.
- **`GET /api/v1/admin/logs`** (`200 OK`, `401`, `403`)
  - Query params: `level` (`INFO`, `WARNING`, `ERROR`, ...), `user_id` (filter an individual user's logs or `"-"`), `request_id`, `search`, `limit` (`1..500`), `offset` (`>=0`).
  - Returns redacted JSON log summaries (`log_id`, `ts`, `level`, `user_id`, `user_email`, `request_id`, `logger`, `message`) plus `level_counts`.
- **`GET /api/v1/admin/logs/{log_id}`** (`200 OK`, `401`, `403`, `404`)
  - Inspects one individual log record (e.g., `app.log:42`) with `raw_json`, `extra_fields`, resolved `user_email`, and `correlated_logs` sharing the same `request_id`.

---

## Document Management Endpoints (`/api/v1/documents`)

- **`POST /api/v1/documents/upload`** (`202 Accepted`, `400`, `401`, `413`, `415`, `422`) — Upload `.pdf`, `.docx`, or `.txt` (magic-byte verified, `<= 20 MB`).
- **`GET /api/v1/documents`** (`200 OK`, `401`) — Query params `limit`, `offset`, `status`.
- **`GET /api/v1/documents/{document_id}`** (`200 OK`, `401`, `404`) — Metadata & ingestion job status.
- **`DELETE /api/v1/documents/{document_id}`** (`200 OK`, `401`, `404`, `409`) — Removes Qdrant vectors, stored file, and SQL document row while preserving historical citation excerpts.

---

## Question Answering Endpoints (`/api/v1/chat` — Standard User Role Only)

- **`POST /api/v1/chat/sessions`** (`201 Created`, `401`, `403`, `422`) — Create conversation session.
- **`GET /api/v1/chat/sessions/{session_id}`** (`200 OK`, `401`, `403`, `404`) — Full session thread with citations and web sources (`node_trace` & internal pipeline traces stripped for standard users).
- **`POST /api/v1/chat/ask`** (`200 OK`, `400`, `401`, `403`, `404`, `422`, `502`, `504`)
  - Body: `question`, optional `session_id`, optional `document_ids`, `top_k` (`1..15`), `chat_mode` (`hybrid` | `strict_docs` | `web_only` | `general_chat`), `enable_web_search`.
  - Returns grounded answer, document citations (`[C1]`), web sources (`[W1]`), and verification conflict status (execution traces hidden from non-admin users).

---

## System Health Endpoints

- **`GET /api/v1/health`** (`200 OK`): Process liveness (`status`, `version`, `environment`).
- **`GET /api/v1/ready`** (`200 OK` / `503`): Relational DB (`SELECT 1`) + Qdrant collection readiness.
