"""Shared Pytest fixtures, deterministic LangChain fakes, and synthetic document builders."""

import hashlib
import math
import re
from collections.abc import AsyncIterator
from io import BytesIO
from pathlib import Path
from typing import Any
from uuid import UUID

import docx
import httpx
import pymupdf
import pytest
from asgi_lifespan import LifespanManager
from langchain_core.embeddings import Embeddings
from langchain_core.runnables import Runnable
from qdrant_client import QdrantClient

from app.config import AppError, Settings
from app.main import AppContainer, build_app_container, create_app
from app.rag_graph import LLMGenerationResult
from app.schemas import UserRole
from app.semantic_check import WebResult
from app.services import AuthService
from app.vector_db import VectorDB


class FakeEmbeddings(Embeddings):
    """Deterministic local bag-of-tokens LangChain Embeddings (384 dims, L2 normalized)."""

    model_name = "fake-bge-small"
    dimension = 384

    def _embed_text(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "big") % self.dimension
            vec[idx] += 1.0
        norm = math.sqrt(sum(x * x for x in vec))
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_text(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_text(text)


class FakeLLM(Runnable[Any, LLMGenerationResult]):
    """Scriptable fake LangChain Runnable avoiding live Groq API calls in unit/API tests."""

    model_name = "fake-groq-oss-20b"

    def __init__(self) -> None:
        self.next_result: LLMGenerationResult | None = None
        self.next_error: Exception | None = None
        self.calls: list[Any] = []

    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> LLMGenerationResult:
        _ = (config, kwargs)
        self.calls.append(input)
        if self.next_error is not None:
            err = self.next_error
            self.next_error = None
            raise err
        if self.next_result is not None:
            res = self.next_result
            self.next_result = None
            return res
        return LLMGenerationResult(
            answer="The document states that audit logs are retained for 365 days.",
            is_answerable=True,
            cited_chunk_ids=["C1"],
            cited_web_ids=[],
            model_used=self.model_name,
            response_mode="grounded",
            prompt_tokens=150,
            completion_tokens=20,
        )

    async def ainvoke(self, input: Any, config: Any = None, **kwargs: Any) -> LLMGenerationResult:
        return self.invoke(input, config=config, **kwargs)


class FakeWebSearch:
    """Deterministic fake web search provider avoiding live network calls in tests."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.next_results: list[WebResult] | None = None

    async def search(self, query: str, *, max_results: int = 5) -> list[WebResult]:
        _ = max_results
        self.calls.append(query)
        if self.next_results is not None:
            res = self.next_results
            self.next_results = None
            return res
        return [
            WebResult(
                web_ref="W1",
                title="LangGraph Official Docs",
                url="https://langchain-ai.github.io/langgraph/",
                snippet="LangGraph builds stateful, multi-actor LLM workflows as graphs.",
            )
        ]


def make_pdf_bytes(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def make_scanned_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 50, 50), 0)
    pix.clear_with(200)
    page.insert_image(pymupdf.Rect(50, 50, 200, 200), pixmap=pix)
    data = doc.tobytes()
    doc.close()
    return data


def make_docx_bytes(
    sections: list[tuple[str, str]], table_rows: list[list[str]] | None = None
) -> bytes:
    document = docx.Document()
    for heading, body in sections:
        document.add_heading(heading, level=1)
        document.add_paragraph(body)
    if table_rows:
        table = document.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, val in enumerate(row):
                table.cell(r_idx, c_idx).text = val
    buf = BytesIO()
    document.save(buf)
    return buf.getvalue()


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def fake_embedder() -> FakeEmbeddings:
    return FakeEmbeddings()


@pytest.fixture
def fake_web() -> FakeWebSearch:
    return FakeWebSearch()


@pytest.fixture
async def test_context(
    tmp_path: Path,
    fake_embedder: FakeEmbeddings,
    fake_llm: FakeLLM,
    fake_web: FakeWebSearch,
) -> AsyncIterator[dict]:
    """Spin up FastAPI app backed by temp JSON DB + in-memory Qdrant + fake LangChain components."""
    db_file = tmp_path / "test_db.json"
    upload_dir = tmp_path / "uploads"
    log_file = tmp_path / "test_app.log"

    settings = Settings(
        _env_file=None,
        app_env="test",
        allow_dev_user_fallback=False,
        log_file_path=str(log_file),
        json_db_path=str(db_file),
        qdrant_url=None,
        qdrant_local_path=str(tmp_path / "qdrant_test"),
        qdrant_collection_name="test_chunks",
        upload_dir=str(upload_dir),
        max_upload_bytes=1024 * 1024,
        embedding_provider="sentence_transformers",
        embedding_model="fake-bge-small",
        embedding_dimension=384,
        llm_provider="groq",
        llm_model="fake-groq-oss-20b",
        groq_api_key="gsk_test_placeholder_not_real",
        min_similarity_score=0.2,
    )

    vector_db = VectorDB(settings, fake_embedder, client=QdrantClient(":memory:"))
    container: AppContainer = build_app_container(
        settings,
        embeddings=fake_embedder,
        llm=fake_llm,
        web_search_provider=fake_web,
        vector_db=vector_db,
    )

    user_a = await AuthService.ensure_api_user(
        container.db,
        email="user_a@test.local",
        raw_api_key="key-user-a",
        password="PasswordA!1",
        full_name="User Alpha",
        role=UserRole.USER,
    )
    user_b = await AuthService.ensure_api_user(
        container.db,
        email="user_b@test.local",
        raw_api_key="key-user-b",
        password="PasswordB!1",
        full_name="User Beta",
        role=UserRole.USER,
    )
    admin_user = await AuthService.ensure_api_user(
        container.db,
        email="admin@test.local",
        raw_api_key="key-admin",
        password="AdminPass!1",
        full_name="Test Admin",
        role=UserRole.ADMIN,
    )
    user_a_id: UUID = UUID(user_a["user_id"])
    user_b_id: UUID = UUID(user_b["user_id"])
    admin_id: UUID = UUID(admin_user["user_id"])

    app = create_app(settings, container=container)
    async with (
        LifespanManager(app) as manager,
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=manager.app), base_url="http://testserver"
        ) as client,
    ):
        yield {
            "client": client,
            "container": container,
            "settings": settings,
            "log_file": log_file,
            "fake_llm": fake_llm,
            "fake_embedder": fake_embedder,
            "fake_web": fake_web,
            "user_a_id": user_a_id,
            "user_b_id": user_b_id,
            "admin_id": admin_id,
            "headers_a": {"Authorization": "Bearer key-user-a"},
            "headers_b": {"Authorization": "Bearer key-user-b"},
            "headers_admin": {"Authorization": "Bearer key-admin"},
            "app_error_cls": AppError,
        }
