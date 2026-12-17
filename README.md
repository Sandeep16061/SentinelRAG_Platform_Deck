# Grounded RAG & LangGraph Assistant

Evidence-grounded RAG and Web Research assistant built with **FastAPI**, **Pydantic v2**, **atomic JSON persistence (`data/db.json`)**, **LangChain**, **LangGraph**, **Qdrant**, **BAAI/bge-small-en-v1.5**, **Groq (`openai/gpt-oss-20b`)**, **DDGS Web Search**, and a **Streamlit UI**.

## Project Structure

```text
python_2/
├── app/
│   ├── __init__.py
│   ├── app.py            # FastAPI REST routes only
│   ├── data_manager.py   # JSON DB, upload parsing (PDF/DOCX/TXT), CRUD & plain-English logs
│   ├── main.py           # AppError, redacted plain-English logs, auth crypto, DI & create_app()
│   ├── rag.py            # BGE embeddings, Qdrant, semantic check, LLM, web search & LangGraph
│   └── validation.py     # Pydantic Settings, enums, and request/response schemas
├── data/                 # Persisted JSON store, local Qdrant vectors & uploaded files
├── docs/
│   └── Project_Files_and_Functions.pdf
├── frontend/
│   └── streamlit_app.py  # Role-aware Streamlit UI (:8501) with colored Admin Logs
├── logs/
│   └── app.log           # Human-readable activity logs
├── .env.example
├── .gitignore
├── pyproject.toml
└── uv.lock
```

## Quickstart

1. Copy `.env.example` to `.env` and set `GROQ_API_KEY` (and `AUTH_SECRET_KEY` in production).
2. Start the FastAPI backend:
   ```bash
   .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
   ```
3. Start the Streamlit frontend:
   ```bash
   .venv/bin/streamlit run frontend/streamlit_app.py --server.port 8501
   ```

## Checks

```bash
.venv/bin/ruff check app frontend
.venv/bin/mypy app
```
