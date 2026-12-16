"""Integration tests exercising real local DB, Qdrant, BGE embeddings, and Groq."""

import os
from pathlib import Path

import httpx
import pytest
from asgi_lifespan import LifespanManager

from app.config import Settings, get_settings
from app.main import build_app_container, create_app
from app.services import AuthService
from tests.conftest import make_pdf_bytes

pytestmark = pytest.mark.integration

_RUN_LIVE = os.getenv("RUN_INTEGRATION_TESTS") == "1"


@pytest.mark.skipif(
    not _RUN_LIVE, reason="Set RUN_INTEGRATION_TESTS=1 to run live integration tests."
)
async def test_full_live_rag_pipeline_with_bge_and_groq(tmp_path: Path) -> None:
    base_settings = get_settings()
    if not base_settings.groq_api_key:
        pytest.skip("GROQ_API_KEY not configured for live integration test.")

    settings = Settings(
        app_env="test",
        allow_dev_user_fallback=False,
        json_db_path=str(tmp_path / "integration_db.json"),
        qdrant_url=None,
        qdrant_local_path=str(tmp_path / "qdrant_int"),
        qdrant_collection_name="integration_chunks",
        upload_dir=str(tmp_path / "uploads"),
        groq_api_key=base_settings.groq_api_key,
        llm_provider="groq",
        llm_model=base_settings.llm_model,
        embedding_provider="sentence_transformers",
        embedding_model="BAAI/bge-small-en-v1.5",
        embedding_dimension=384,
        min_similarity_score=0.35,
    )

    container = build_app_container(settings)
    await AuthService.ensure_api_user(container.db, email="int@test.local", raw_api_key="int-key")

    app = create_app(settings, container=container)
    headers = {"Authorization": "Bearer int-key"}
    pdf_bytes = make_pdf_bytes(
        [
            "Acme Cloud Backup Policy: Daily encrypted snapshots run at 02:00 UTC "
            "and are retained for 90 days across multi-AZ storage."
        ]
    )

    async with (
        LifespanManager(app) as manager,
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=manager.app), base_url="http://testserver"
        ) as client,
    ):
        up = await client.post(
            "/api/v1/documents/upload",
            headers=headers,
            files={"file": ("backup_policy.pdf", pdf_bytes, "application/pdf")},
        )
        assert up.status_code == 202
        doc_id = up.json()["document_id"]

        detail = await client.get(f"/api/v1/documents/{doc_id}", headers=headers)
        assert detail.status_code == 200
        assert detail.json()["status"] == "COMPLETED"

        ask = await client.post(
            "/api/v1/chat/ask",
            headers=headers,
            json={"question": "How long are Acme Cloud daily snapshots retained?"},
        )
        assert ask.status_code == 200
        data = ask.json()
        assert data["is_grounded"] is True
        assert "90 days" in data["answer"]
        assert len(data["citations"]) >= 1
        assert data["citations"][0]["page_number"] == 1
