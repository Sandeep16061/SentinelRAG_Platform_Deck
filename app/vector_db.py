"""LangChain HuggingFace BGE embeddings and QdrantVectorStore wrapper."""

import asyncio
import contextlib
import logging
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

from langchain_core.documents import Document as LCDocument
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client import models as qdrant_models

from app.config import AppError, Settings

logger = logging.getLogger(__name__)

_BGE_QUERY_PROMPT = "Represent this sentence for searching relevant passages: "


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_ref: str
    document_id: UUID
    filename: str
    chunk_index: int
    page_number: int | None
    section_title: str | None
    content: str
    content_hash: str
    score: float


class LazyBGEEmbeddings(Embeddings):
    """Lazily initializes LangChain HuggingFaceEmbeddings on first embed call."""

    def __init__(self, settings: Settings) -> None:
        self.model_name = settings.embedding_model
        self.dimension = settings.embedding_dimension
        self.batch_size = settings.embedding_batch_size
        self._inner: HuggingFaceEmbeddings | None = None
        self._lock = threading.Lock()

    def _get_inner(self) -> HuggingFaceEmbeddings:
        if self._inner is not None:
            return self._inner
        with self._lock:
            if self._inner is None:
                encode_kwargs: dict[str, Any] = {
                    "normalize_embeddings": True,
                    "batch_size": self.batch_size,
                }
                query_kwargs: dict[str, Any] = {"normalize_embeddings": True}
                if "bge" in self.model_name.lower():
                    query_kwargs["prompt"] = _BGE_QUERY_PROMPT
                inner = HuggingFaceEmbeddings(
                    model_name=self.model_name,
                    model_kwargs={"device": "cpu"},
                    encode_kwargs=encode_kwargs,
                    query_encode_kwargs=query_kwargs,
                )
                actual_dim = inner._client.get_embedding_dimension()
                if actual_dim != self.dimension:
                    raise AppError(
                        500,
                        "CONFIGURATION_ERROR",
                        f"Embedding model {self.model_name} outputs {actual_dim} dims, "
                        f"expected {self.dimension}.",
                    )
                self._inner = inner
        return self._inner

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._get_inner().embed_documents(texts) if texts else []

    def embed_query(self, text: str) -> list[float]:
        return self._get_inner().embed_query(text)


def build_embeddings(settings: Settings) -> Embeddings:
    return LazyBGEEmbeddings(settings)


class VectorDB:
    """Qdrant vector database powered by langchain_qdrant.QdrantVectorStore."""

    def __init__(
        self,
        settings: Settings,
        embeddings: Embeddings,
        client: QdrantClient | None = None,
    ) -> None:
        self.collection_name = settings.qdrant_collection_name
        self.dimension = settings.embedding_dimension
        self.embeddings = embeddings
        self.is_local = not bool(settings.qdrant_url)
        if client is not None:
            self.client = client
        elif settings.qdrant_url:
            api_key = (
                settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None
            )
            self.client = QdrantClient(
                url=settings.qdrant_url,
                api_key=api_key,
                timeout=int(settings.qdrant_timeout_seconds),
            )
        else:
            local_path = Path(settings.qdrant_local_path or "./data/qdrant_local")
            local_path.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(local_path))

        self.store = QdrantVectorStore(
            client=self.client,
            collection_name=self.collection_name,
            embedding=self.embeddings,
            validate_embeddings=False,
            validate_collection_config=False,
        )

    def _ensure_collection_sync(self) -> None:
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=qdrant_models.VectorParams(
                    size=self.dimension, distance=qdrant_models.Distance.COSINE
                ),
            )
        else:
            info = self.client.get_collection(self.collection_name)
            cfg = info.config.params.vectors
            vec = next(iter(cfg.values())) if isinstance(cfg, dict) else cfg
            if (
                vec is None
                or vec.size != self.dimension
                or vec.distance != qdrant_models.Distance.COSINE
            ):
                raise AppError(
                    500,
                    "CONFIGURATION_ERROR",
                    f"Qdrant collection '{self.collection_name}' mismatch.",
                )
        if not self.is_local:
            for field in ("metadata.user_id", "metadata.document_id"):
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field,
                    field_schema=qdrant_models.PayloadSchemaType.KEYWORD,
                )

    async def ensure_collection(self) -> None:
        await asyncio.to_thread(self._ensure_collection_sync)

    async def add_chunks(
        self, *, user_id: UUID, document_id: UUID, filename: str, chunks: list[LCDocument]
    ) -> None:
        if not chunks:
            return
        docs: list[LCDocument] = []
        ids: list[str] = []
        for chunk in chunks:
            idx = int(chunk.metadata["chunk_index"])
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{document_id}:{idx}"))
            ids.append(point_id)
            docs.append(
                LCDocument(
                    id=point_id,
                    page_content=chunk.page_content,
                    metadata={
                        **chunk.metadata,
                        "user_id": str(user_id),
                        "document_id": str(document_id),
                        "filename": filename,
                    },
                )
            )
        try:
            await self.store.aadd_documents(docs, ids=ids)
        except Exception as exc:
            logger.exception("Qdrant upsert failed for document_id=%s", document_id)
            raise AppError(502, "QDRANT_UPSERT_ERROR", "Failed to store chunk embeddings.") from exc

    async def search(
        self,
        *,
        query: str,
        user_id: UUID,
        document_ids: list[UUID] | None = None,
        top_k: int = 6,
        score_threshold: float = 0.38,
    ) -> list[RetrievedChunk]:
        conditions: list[qdrant_models.Condition] = [
            qdrant_models.FieldCondition(
                key="metadata.user_id", match=qdrant_models.MatchValue(value=str(user_id))
            )
        ]
        if document_ids:
            conditions.append(
                qdrant_models.FieldCondition(
                    key="metadata.document_id",
                    match=qdrant_models.MatchAny(any=[str(d) for d in document_ids]),
                )
            )
        try:
            hits = await self.store.asimilarity_search_with_score(
                query=query,
                k=top_k * 2,
                filter=qdrant_models.Filter(must=conditions),
                score_threshold=score_threshold,
            )
        except Exception as exc:
            logger.exception("Qdrant search failed for user_id=%s", user_id)
            raise AppError(502, "QDRANT_SEARCH_ERROR", "Vector search failed in Qdrant.") from exc

        results: list[RetrievedChunk] = []
        seen_hashes: set[str] = set()
        for doc, raw_score in hits:
            meta = doc.metadata or {}
            content_hash = str(meta.get("content_hash", ""))
            if content_hash and content_hash in seen_hashes:
                continue
            if content_hash:
                seen_hashes.add(content_hash)
            results.append(
                RetrievedChunk(
                    chunk_ref=f"C{len(results) + 1}",
                    document_id=UUID(str(meta["document_id"])),
                    filename=str(meta["filename"]),
                    chunk_index=int(meta["chunk_index"]),
                    page_number=meta.get("page_number"),
                    section_title=meta.get("section_title"),
                    content=doc.page_content,
                    content_hash=content_hash,
                    score=round(min(max(float(raw_score), 0.0), 1.0), 4),
                )
            )
            if len(results) >= top_k:
                break
        return results

    async def delete_document(self, *, user_id: UUID, document_id: UUID) -> None:
        selector = qdrant_models.FilterSelector(
            filter=qdrant_models.Filter(
                must=[
                    qdrant_models.FieldCondition(
                        key="metadata.user_id", match=qdrant_models.MatchValue(value=str(user_id))
                    ),
                    qdrant_models.FieldCondition(
                        key="metadata.document_id",
                        match=qdrant_models.MatchValue(value=str(document_id)),
                    ),
                ]
            )
        )
        try:
            await asyncio.to_thread(
                self.client.delete,
                collection_name=self.collection_name,
                points_selector=selector,
                wait=True,
            )
        except Exception as exc:
            logger.exception("Qdrant delete failed for document_id=%s", document_id)
            raise AppError(
                502, "QDRANT_DELETE_ERROR", "Failed to delete vectors from Qdrant."
            ) from exc

    async def check_ready(self) -> tuple[bool, str]:
        try:
            exists = await asyncio.to_thread(self.client.collection_exists, self.collection_name)
            return (True, "ok") if exists else (False, "collection missing")
        except Exception as exc:
            return False, type(exc).__name__

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.client.close()
