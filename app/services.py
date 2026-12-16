"""Business services backed by JsonDB: Auth, Documents, Chat, and Admin."""

import asyncio
import json
import logging
import re
import uuid
from collections import Counter
from pathlib import Path
from typing import Any
from uuid import UUID

from fastapi import UploadFile

from app.config import (
    AppError,
    Settings,
    hash_api_key,
    hash_password,
    redact_secrets,
    user_id_ctx,
    verify_password,
)
from app.documents import StorageBackend, detect_file_type, extract_and_split
from app.json_db import JsonDB, utc_now_iso
from app.rag_graph import RAGPipeline
from app.schemas import (
    AdminLogDetailResponse,
    AdminLogListResponse,
    AdminUserListResponse,
    AdminUserSummary,
    AskQuestionRequest,
    AskQuestionResponse,
    ChatMode,
    ChatSessionDetailResponse,
    ChatSessionResponse,
    CitationCreateInput,
    CitationSchema,
    DocumentDeleteResponse,
    DocumentDetailResponse,
    DocumentJobResponse,
    DocumentListResponse,
    DocumentMetadataResponse,
    DocumentStatus,
    DocumentUploadResponse,
    FileType,
    JobStatus,
    LogEntrySummary,
    MessageRole,
    ResponseMode,
    UserRole,
)
from app.vector_db import VectorDB

logger = logging.getLogger(__name__)


class AuthService:
    """User registration, login, API-key lookup, and dev account seeding."""

    @staticmethod
    async def get_by_id(db: JsonDB, user_id: UUID) -> dict[str, Any] | None:
        data = await db.read()
        uid = str(user_id)
        return next(
            (u for u in data["users"] if u["user_id"] == uid and u.get("is_active", True)),
            None,
        )

    @staticmethod
    async def get_by_email(db: JsonDB, email: str) -> dict[str, Any] | None:
        cleaned = email.strip().lower()
        data = await db.read()
        return next((u for u in data["users"] if u["email"] == cleaned), None)

    @staticmethod
    async def get_by_api_key(db: JsonDB, raw_api_key: str) -> dict[str, Any] | None:
        key_hash = hash_api_key(raw_api_key)
        data = await db.read()
        return next(
            (
                u
                for u in data["users"]
                if u.get("api_key_hash") == key_hash and u.get("is_active", True)
            ),
            None,
        )

    @staticmethod
    async def ensure_api_user(
        db: JsonDB,
        *,
        email: str,
        raw_api_key: str | None = None,
        password: str | None = None,
        full_name: str | None = None,
        role: str = UserRole.USER,
    ) -> dict[str, Any]:
        normalized = email.strip().lower()
        key_hash = hash_api_key(raw_api_key) if raw_api_key else None
        async with db.transaction() as data:
            existing = next((u for u in data["users"] if u["email"] == normalized), None)
            if existing is not None:
                if key_hash:
                    existing["api_key_hash"] = key_hash
                if password and not existing.get("password_hash"):
                    existing["password_hash"] = hash_password(password)
                if role == UserRole.ADMIN:
                    existing["role"] = UserRole.ADMIN.value
                if full_name and not existing.get("full_name"):
                    existing["full_name"] = full_name
                return dict(existing)

            user: dict[str, Any] = {
                "user_id": str(uuid.uuid4()),
                "email": normalized,
                "full_name": full_name,
                "role": str(role),
                "password_hash": hash_password(password) if password else None,
                "api_key_hash": key_hash,
                "is_active": True,
                "created_at": utc_now_iso(),
            }
            data["users"].append(user)
            return dict(user)

    @staticmethod
    async def bootstrap_dev_accounts(db: JsonDB, settings: Settings) -> None:
        await AuthService.ensure_api_user(
            db,
            email=settings.dev_bootstrap_email,
            raw_api_key=settings.dev_bootstrap_api_key.get_secret_value(),
            password=settings.dev_bootstrap_password.get_secret_value(),
            full_name="Standard User",
            role=UserRole.USER,
        )
        await AuthService.ensure_api_user(
            db,
            email=settings.admin_bootstrap_email,
            password=settings.admin_bootstrap_password.get_secret_value(),
            full_name="System Admin",
            role=UserRole.ADMIN,
        )

    @staticmethod
    async def register_user(
        db: JsonDB, *, email: str, password: str, full_name: str | None = None
    ) -> dict[str, Any]:
        normalized = email.strip().lower()
        async with db.transaction() as data:
            if any(u["email"] == normalized for u in data["users"]):
                raise AppError(409, "CONFLICT", "An account with this email already exists.")
            user: dict[str, Any] = {
                "user_id": str(uuid.uuid4()),
                "email": normalized,
                "full_name": full_name,
                "role": UserRole.USER.value,
                "password_hash": hash_password(password),
                "api_key_hash": None,
                "is_active": True,
                "created_at": utc_now_iso(),
            }
            data["users"].append(user)
        user_id_ctx.set(user["user_id"])
        logger.info("Registered user email=%s role=%s", user["email"], user["role"])
        return user

    @staticmethod
    async def authenticate_user(db: JsonDB, *, email: str, password: str) -> dict[str, Any]:
        user = await AuthService.get_by_email(db, email)
        if (
            user is None
            or not user.get("is_active", True)
            or not verify_password(password, user.get("password_hash"))
        ):
            logger.warning("Failed login attempt email=%s", email.strip().lower())
            raise AppError(401, "UNAUTHORIZED", "Invalid email or password.")
        user_id_ctx.set(user["user_id"])
        logger.info("User logged in email=%s role=%s", user["email"], user["role"])
        return user


class DocumentService:
    """Document upload staging, LangChain chunking + Qdrant indexing, listing, and deletion."""

    def __init__(
        self,
        *,
        settings: Settings,
        storage: StorageBackend,
        vector_db: VectorDB,
        db: JsonDB,
    ) -> None:
        self.settings = settings
        self.storage = storage
        self.vector_db = vector_db
        self.db = db

    @staticmethod
    async def get_user_ready_document_ids(
        db: JsonDB, user_id: UUID, requested_ids: list[UUID] | None = None
    ) -> list[UUID]:
        data = await db.read()
        uid = str(user_id)
        allowed = {str(d) for d in requested_ids} if requested_ids is not None else None
        return [
            UUID(doc["document_id"])
            for doc in data["documents"]
            if doc["user_id"] == uid
            and doc["status"] == DocumentStatus.COMPLETED.value
            and (allowed is None or doc["document_id"] in allowed)
        ]

    @staticmethod
    async def get_user_existing_document_ids(
        db: JsonDB, user_id: UUID, requested_ids: list[UUID]
    ) -> set[UUID]:
        data = await db.read()
        uid = str(user_id)
        wanted = {str(d) for d in requested_ids}
        return {
            UUID(doc["document_id"])
            for doc in data["documents"]
            if doc["user_id"] == uid and doc["document_id"] in wanted
        }

    @staticmethod
    async def mark_stale_jobs_failed(db: JsonDB) -> int:
        count = 0
        now = utc_now_iso()
        async with db.transaction() as data:
            for doc in data["documents"]:
                if doc["status"] in {DocumentStatus.PENDING.value, DocumentStatus.PROCESSING.value}:
                    doc["status"] = DocumentStatus.FAILED.value
                    doc["error_code"] = "WORKER_INTERRUPTED"
                    doc["error_message"] = "Server restarted before ingestion completed."
                    doc["updated_at"] = now
                    job = doc.get("latest_job")
                    if isinstance(job, dict):
                        job["status"] = JobStatus.FAILED.value
                        job["stage"] = "FAILED"
                        job["error_code"] = "WORKER_INTERRUPTED"
                        job["error_detail"] = "Worker terminated before job finished."
                        job["finished_at"] = now
                    count += 1
        return count

    async def stage_upload(
        self, *, user_id: UUID, upload_file: UploadFile
    ) -> DocumentUploadResponse:
        file_type = detect_file_type(upload_file.filename)
        document_id = uuid.uuid4()
        job_id = uuid.uuid4()
        safe_name = (upload_file.filename or f"document.{file_type}")[:255]
        stored = await self.storage.save_upload(
            upload_file=upload_file,
            user_id=user_id,
            document_id=document_id,
            extension=file_type.value,
            max_bytes=self.settings.max_upload_bytes,
        )
        now = utc_now_iso()
        doc_record: dict[str, Any] = {
            "document_id": str(document_id),
            "user_id": str(user_id),
            "filename": safe_name,
            "storage_key": stored.storage_key,
            "file_type": file_type.value,
            "file_size_bytes": stored.file_size_bytes,
            "sha256_hash": stored.sha256_hash,
            "status": DocumentStatus.PENDING.value,
            "page_count": None,
            "chunk_count": None,
            "embedding_model": None,
            "embedding_dimension": None,
            "error_code": None,
            "error_message": None,
            "created_at": now,
            "updated_at": now,
            "latest_job": {
                "job_id": str(job_id),
                "status": JobStatus.QUEUED.value,
                "stage": "QUEUED",
                "attempt_count": 1,
                "error_code": None,
                "error_detail": None,
                "started_at": None,
                "finished_at": None,
                "created_at": now,
            },
        }
        try:
            async with self.db.transaction() as data:
                data["documents"].append(doc_record)
        except Exception:
            await self.storage.delete(stored.storage_key)
            raise

        return DocumentUploadResponse(
            document_id=document_id,
            job_id=job_id,
            filename=safe_name,
            file_type=file_type,
            file_size_bytes=stored.file_size_bytes,
            status=DocumentStatus.PENDING,
            created_at=doc_record["created_at"],
        )

    async def process_document_job(self, document_id: UUID, job_id: UUID) -> None:
        _ = job_id
        doc_id_str = str(document_id)
        async with self.db.transaction() as data:
            doc = next((d for d in data["documents"] if d["document_id"] == doc_id_str), None)
            if doc is None:
                return
            now = utc_now_iso()
            doc["status"], doc["updated_at"] = DocumentStatus.PROCESSING.value, now
            doc["latest_job"]["status"] = JobStatus.PROCESSING.value
            doc["latest_job"]["stage"] = "CHUNKING"
            doc["latest_job"]["started_at"] = doc["latest_job"].get("started_at") or now
            storage_key = doc["storage_key"]
            file_type = FileType(doc["file_type"])
            user_id = UUID(doc["user_id"])
            filename = doc["filename"]

        indexed = False
        try:
            raw_bytes = await self.storage.read_bytes(storage_key)
            chunks, page_count = await asyncio.to_thread(
                extract_and_split,
                raw_bytes,
                file_type,
                chunk_size=self.settings.chunk_size_chars,
                chunk_overlap=self.settings.chunk_overlap_chars,
                max_pdf_pages=self.settings.max_pdf_pages,
            )
            if not chunks:
                raise AppError(422, "EMPTY_DOCUMENT", "No non-empty chunks were produced.")

            async with self.db.transaction() as data:
                doc = next((d for d in data["documents"] if d["document_id"] == doc_id_str), None)
                if doc is not None:
                    doc["latest_job"]["stage"] = "INDEXING"

            await self.vector_db.add_chunks(
                user_id=user_id, document_id=document_id, filename=filename, chunks=chunks
            )
            indexed = True

            done = utc_now_iso()
            async with self.db.transaction() as data:
                doc = next((d for d in data["documents"] if d["document_id"] == doc_id_str), None)
                if doc is not None:
                    doc["status"] = DocumentStatus.COMPLETED.value
                    doc["page_count"] = page_count
                    doc["chunk_count"] = len(chunks)
                    doc["embedding_model"] = getattr(
                        self.vector_db.embeddings, "model_name", self.settings.embedding_model
                    )
                    doc["embedding_dimension"] = self.vector_db.dimension
                    doc["error_code"] = None
                    doc["error_message"] = None
                    doc["updated_at"] = done
                    doc["latest_job"]["status"] = JobStatus.COMPLETED.value
                    doc["latest_job"]["stage"] = "INDEXED"
                    doc["latest_job"]["finished_at"] = done
            logger.info(
                "Indexed document_id=%s pages=%d chunks=%d", document_id, page_count, len(chunks)
            )
        except AppError as exc:
            if indexed:
                await self._cleanup_vectors(user_id, document_id)
            await self._mark_failed(doc_id_str, exc.code, exc.message)
        except Exception as exc:
            if indexed:
                await self._cleanup_vectors(user_id, document_id)
            await self._mark_failed(
                doc_id_str,
                "INGESTION_FAILED",
                "Unexpected error during ingestion.",
                detail=type(exc).__name__,
            )
            logger.exception("Unexpected ingestion failure document_id=%s", document_id)

    async def _cleanup_vectors(self, user_id: UUID, document_id: UUID) -> None:
        try:
            await self.vector_db.delete_document(user_id=user_id, document_id=document_id)
        except Exception:
            logger.exception("Vector cleanup failed document_id=%s", document_id)

    async def _mark_failed(
        self, doc_id_str: str, code: str, msg: str, *, detail: str | None = None
    ) -> None:
        now = utc_now_iso()
        async with self.db.transaction() as data:
            doc = next((d for d in data["documents"] if d["document_id"] == doc_id_str), None)
            if doc is None:
                return
            doc["status"] = DocumentStatus.FAILED.value
            doc["error_code"] = code[:64]
            doc["error_message"] = msg[:512]
            doc["updated_at"] = now
            job = doc.get("latest_job")
            if isinstance(job, dict):
                job["status"] = JobStatus.FAILED.value
                job["stage"] = "FAILED"
                job["error_code"] = code[:64]
                job["error_detail"] = detail or msg
                job["finished_at"] = now

    async def list_documents(
        self,
        *,
        user_id: UUID,
        limit: int = 20,
        offset: int = 0,
        status: DocumentStatus | None = None,
    ) -> DocumentListResponse:
        data = await db_read_for_user(self.db, user_id, status)
        page = data[offset : offset + limit]
        return DocumentListResponse(
            items=[DocumentMetadataResponse.model_validate(d) for d in page],
            total=len(data),
            limit=limit,
            offset=offset,
        )

    async def get_document_detail(
        self, *, user_id: UUID, document_id: UUID
    ) -> DocumentDetailResponse:
        data = await self.db.read()
        uid, did = str(user_id), str(document_id)
        doc = next(
            (d for d in data["documents"] if d["document_id"] == did and d["user_id"] == uid),
            None,
        )
        if doc is None:
            raise AppError(404, "NOT_FOUND", "Document not found.")
        base = DocumentMetadataResponse.model_validate(doc)
        job = (
            DocumentJobResponse.model_validate(doc["latest_job"]) if doc.get("latest_job") else None
        )
        return DocumentDetailResponse(**base.model_dump(), latest_job=job)

    async def delete_document(self, *, user_id: UUID, document_id: UUID) -> DocumentDeleteResponse:
        uid, did = str(user_id), str(document_id)
        data = await self.db.read()
        doc = next(
            (d for d in data["documents"] if d["document_id"] == did and d["user_id"] == uid),
            None,
        )
        if doc is None:
            raise AppError(404, "NOT_FOUND", "Document not found.")
        if doc["status"] in {DocumentStatus.PENDING.value, DocumentStatus.PROCESSING.value}:
            raise AppError(
                409, "CONFLICT", "Cannot delete a document while ingestion is in progress."
            )

        await self.vector_db.delete_document(user_id=user_id, document_id=document_id)
        file_deleted = await self.storage.delete(doc["storage_key"])

        async with self.db.transaction() as tx:
            tx["documents"] = [d for d in tx["documents"] if d["document_id"] != did]
            for sess in tx["sessions"]:
                if sess["user_id"] != uid:
                    continue
                for msg in sess.get("messages", []):
                    for cite in msg.get("citations", []):
                        if cite.get("document_id") == did:
                            cite["document_id"] = None

        return DocumentDeleteResponse(
            document_id=document_id,
            deleted=True,
            vectors_deleted=True,
            file_deleted=file_deleted,
        )


async def db_read_for_user(
    db: JsonDB, user_id: UUID, status: DocumentStatus | None
) -> list[dict[str, Any]]:
    data = await db.read()
    uid = str(user_id)
    docs = [
        d
        for d in data["documents"]
        if d["user_id"] == uid and (status is None or d["status"] == status.value)
    ]
    docs.sort(key=lambda d: d["created_at"], reverse=True)
    return docs


class ChatService:
    """Manages chat sessions, JSON persistence, and LangGraph RAG execution."""

    def __init__(self, *, settings: Settings, rag_pipeline: RAGPipeline, db: JsonDB) -> None:
        self.settings = settings
        self.rag_pipeline = rag_pipeline
        self.db = db

    async def create_session(
        self, *, user_id: UUID, title: str | None = None
    ) -> ChatSessionResponse:
        now = utc_now_iso()
        session: dict[str, Any] = {
            "session_id": str(uuid.uuid4()),
            "user_id": str(user_id),
            "title": title,
            "created_at": now,
            "updated_at": now,
            "messages": [],
        }
        async with self.db.transaction() as data:
            data["sessions"].append(session)
        return ChatSessionResponse.model_validate(session)

    async def get_session_detail(
        self, *, user_id: UUID, session_id: UUID
    ) -> ChatSessionDetailResponse:
        data = await self.db.read()
        uid, sid = str(user_id), str(session_id)
        session = next(
            (s for s in data["sessions"] if s["session_id"] == sid and s["user_id"] == uid),
            None,
        )
        if session is None:
            raise AppError(404, "NOT_FOUND", "Chat session not found.")
        return ChatSessionDetailResponse.model_validate(session)

    async def _save_turn(
        self,
        *,
        session_id: str,
        user_id: str,
        question: str,
        answer: str,
        is_grounded: bool,
        response_mode: str,
        model_used: str,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        latency_ms: int,
        citations: list[CitationCreateInput],
        web_sources: list[dict[str, Any]] | None = None,
        verification_report: dict[str, Any] | None = None,
    ) -> UUID:
        now = utc_now_iso()
        assistant_id = uuid.uuid4()
        user_msg: dict[str, Any] = {
            "message_id": str(uuid.uuid4()),
            "role": MessageRole.USER.value,
            "content": question,
            "is_grounded": None,
            "response_mode": None,
            "model_used": None,
            "latency_ms": None,
            "citations": [],
            "web_sources": [],
            "node_trace": [],
            "prediction_context": None,
            "verification_report": None,
            "created_at": now,
        }
        assistant_msg = {
            "message_id": str(assistant_id),
            "role": MessageRole.ASSISTANT.value,
            "content": answer,
            "is_grounded": is_grounded,
            "response_mode": response_mode,
            "model_used": model_used,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "latency_ms": latency_ms,
            "citations": [
                {
                    "document_id": str(c.document_id) if c.document_id else None,
                    "filename": c.document_filename,
                    "page_number": c.page_number,
                    "section_title": c.section_title,
                    "chunk_index": c.chunk_index,
                    "score": c.similarity_score,
                    "excerpt": c.excerpt,
                }
                for c in citations
            ],
            "web_sources": web_sources or [],
            "node_trace": [],
            "prediction_context": None,
            "verification_report": verification_report,
            "created_at": utc_now_iso(),
        }
        async with self.db.transaction() as data:
            sess = next(
                (
                    s
                    for s in data["sessions"]
                    if s["session_id"] == session_id and s["user_id"] == user_id
                ),
                None,
            )
            if sess is None:
                sess = {
                    "session_id": session_id,
                    "user_id": user_id,
                    "title": question[:80].strip(),
                    "created_at": now,
                    "updated_at": now,
                    "messages": [],
                }
                data["sessions"].append(sess)
            sess["messages"].extend([user_msg, assistant_msg])
            if not sess.get("title"):
                sess["title"] = question[:80].strip()
            sess["updated_at"] = utc_now_iso()
        return assistant_id

    async def ask_question(
        self,
        *,
        user_id: UUID,
        payload: AskQuestionRequest,
        request_id: str | None = None,
    ) -> AskQuestionResponse:
        uid = str(user_id)
        data = await self.db.read()
        if payload.session_id is not None:
            sid = str(payload.session_id)
            sess = next(
                (s for s in data["sessions"] if s["session_id"] == sid and s["user_id"] == uid),
                None,
            )
            if sess is None:
                raise AppError(404, "NOT_FOUND", "Chat session not found.")
            existing_messages = list(sess.get("messages", []))
        else:
            sid = str(uuid.uuid4())
            existing_messages = []

        ready_doc_ids: list[UUID] | None = None
        has_documents = True
        if payload.document_ids is not None:
            if not payload.document_ids:
                raise AppError(
                    400, "VALIDATION_ERROR", "document_ids cannot be empty when provided."
                )
            owned = await DocumentService.get_user_existing_document_ids(
                self.db, user_id, payload.document_ids
            )
            if len(owned) != len(payload.document_ids):
                raise AppError(404, "NOT_FOUND", "One or more specified documents were not found.")
            ready_doc_ids = await DocumentService.get_user_ready_document_ids(
                self.db, user_id, payload.document_ids
            )
            if not ready_doc_ids:
                raise AppError(
                    400,
                    "DOCUMENTS_NOT_READY",
                    "None of the specified documents have finished indexing.",
                )
        else:
            has_documents = bool(
                await DocumentService.get_user_ready_document_ids(self.db, user_id)
            )
            if not has_documents and payload.chat_mode == ChatMode.STRICT_DOCS:
                msg_text = (
                    "You do not have any processed documents yet. "
                    "Please upload a PDF, DOCX, or TXT file."
                )
                msg_id = await self._save_turn(
                    session_id=sid,
                    user_id=uid,
                    question=payload.question,
                    answer=msg_text,
                    is_grounded=False,
                    response_mode=ResponseMode.ABSTAINED.value,
                    model_used="abstention-no-documents",
                    prompt_tokens=0,
                    completion_tokens=0,
                    latency_ms=0,
                    citations=[],
                )
                return AskQuestionResponse(
                    session_id=UUID(sid),
                    message_id=msg_id,
                    answer=msg_text,
                    is_grounded=False,
                    response_mode=ResponseMode.ABSTAINED,
                    citations=[],
                    model_used="abstention-no-documents",
                    prompt_tokens=0,
                    completion_tokens=0,
                    latency_ms=0,
                    request_id=request_id,
                )

        limit = self.settings.max_history_turns * 2
        history = existing_messages[-limit:] if limit > 0 else []

        rag_res = await self.rag_pipeline.answer_question(
            user_id=user_id,
            question=payload.question,
            document_ids=ready_doc_ids,
            top_k=payload.top_k,
            history=history,
            chat_mode=payload.chat_mode,
            has_documents=has_documents,
            enable_web_search=payload.enable_web_search,
        )
        msg_id = await self._save_turn(
            session_id=sid,
            user_id=uid,
            question=payload.question,
            answer=rag_res.answer,
            is_grounded=rag_res.is_grounded,
            response_mode=rag_res.response_mode.value,
            model_used=rag_res.model_used,
            prompt_tokens=rag_res.prompt_tokens,
            completion_tokens=rag_res.completion_tokens,
            latency_ms=rag_res.latency_ms,
            citations=rag_res.citations,
            web_sources=[w.model_dump(mode="json") for w in rag_res.web_sources],
            verification_report=(
                rag_res.verification_report.model_dump(mode="json")
                if rag_res.verification_report
                else None
            ),
        )
        return AskQuestionResponse(
            session_id=UUID(sid),
            message_id=msg_id,
            answer=rag_res.answer,
            is_grounded=rag_res.is_grounded,
            response_mode=rag_res.response_mode,
            citations=[
                CitationSchema(
                    document_id=c.document_id,
                    filename=c.document_filename,
                    page_number=c.page_number,
                    section_title=c.section_title,
                    chunk_index=c.chunk_index,
                    score=c.similarity_score,
                    excerpt=c.excerpt,
                )
                for c in rag_res.citations
            ],
            web_sources=rag_res.web_sources,
            verification_report=rag_res.verification_report,
            model_used=rag_res.model_used,
            prompt_tokens=rag_res.prompt_tokens,
            completion_tokens=rag_res.completion_tokens,
            latency_ms=rag_res.latency_ms,
            request_id=request_id,
        )


_LOG_ID_RE = re.compile(r"^([A-Za-z0-9_.\-]+):(\d+)$")


class AdminService:
    """Admin-only user directory and redacted JSON log explorer."""

    def __init__(self, settings: Settings, db: JsonDB) -> None:
        self.settings = settings
        self.db = db

    async def list_users(self) -> AdminUserListResponse:
        data = await self.db.read()
        doc_counts = Counter(d["user_id"] for d in data["documents"])
        sess_counts = Counter(s["user_id"] for s in data["sessions"])
        users = sorted(data["users"], key=lambda u: u["created_at"])
        items = [
            AdminUserSummary(
                user_id=UUID(u["user_id"]),
                email=u["email"],
                full_name=u.get("full_name"),
                role=UserRole(u["role"]),
                is_active=bool(u.get("is_active", True)),
                document_count=doc_counts[u["user_id"]],
                session_count=sess_counts[u["user_id"]],
                created_at=u["created_at"],
            )
            for u in users
        ]
        return AdminUserListResponse(items=items, total=len(items))

    def _log_files(self) -> list[Path]:
        primary = Path(self.settings.log_file_path)
        files = [primary] if primary.exists() else []
        for idx in range(1, self.settings.log_backup_count + 1):
            rotated = Path(f"{primary}.{idx}")
            if rotated.exists():
                files.append(rotated)
        return files

    async def _load_entries(self) -> list[tuple[LogEntrySummary, str]]:
        data = await self.db.read()
        email_map = {u["user_id"]: u["email"] for u in data["users"]}
        base_keys = {"ts", "level", "logger", "request_id", "user_id", "message"}
        entries: list[tuple[LogEntrySummary, str]] = []
        for path in self._log_files():
            for idx, line in enumerate(
                path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1
            ):
                if not line.strip():
                    continue
                raw = redact_secrets(line.rstrip("\r\n"))
                extra: dict[str, Any] = {}
                try:
                    parsed = json.loads(raw)
                    if not isinstance(parsed, dict):
                        raise ValueError("not dict")
                    ts, level = (
                        str(parsed.get("ts") or ""),
                        str(parsed.get("level") or "INFO").upper(),
                    )
                    logger_name, req_id = (
                        str(parsed.get("logger") or "-"),
                        str(parsed.get("request_id") or "-"),
                    )
                    uid, msg = (
                        str(parsed.get("user_id") or "-"),
                        redact_secrets(str(parsed.get("message") or "")),
                    )
                    extra = {
                        k: redact_secrets(v) if isinstance(v, str) else v
                        for k, v in parsed.items()
                        if k not in base_keys
                    }
                except Exception:
                    ts, level, logger_name, req_id, uid, msg = "", "INFO", "raw", "-", "-", raw
                entries.append(
                    (
                        LogEntrySummary(
                            log_id=f"{path.name}:{idx}",
                            source_file=path.name,
                            line_number=idx,
                            ts=ts,
                            level=level,
                            logger=logger_name,
                            request_id=req_id,
                            user_id=uid,
                            user_email=email_map.get(uid),
                            message=msg,
                            extra_fields=extra,
                        ),
                        raw,
                    )
                )
        entries.sort(key=lambda item: (item[0].ts, item[0].line_number), reverse=True)
        return entries

    async def list_logs(
        self,
        *,
        level: str | None = None,
        user_id: str | None = None,
        request_id: str | None = None,
        search: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> AdminLogListResponse:
        all_entries = await self._load_entries()
        counts = Counter(e.level for e, _ in all_entries)
        lvl = level.strip().upper() if level and level.strip().upper() != "ALL" else None
        uid = user_id.strip() if user_id and user_id.strip() else None
        rid = request_id.strip() if request_id and request_id.strip() else None
        q = search.strip().lower() if search and search.strip() else None
        filtered = [
            e
            for e, _ in all_entries
            if (not lvl or e.level == lvl)
            and (not uid or e.user_id == uid)
            and (not rid or rid in e.request_id)
            and (
                not q
                or q
                in f"{e.message} {e.logger} {e.request_id} {e.user_email or ''} {e.user_id}".lower()
            )
        ]
        return AdminLogListResponse(
            items=filtered[offset : offset + limit],
            total=len(filtered),
            log_file=self.settings.log_file_path,
            level_counts=dict(counts),
        )

    async def get_log_detail(self, *, log_id: str) -> AdminLogDetailResponse:
        match = _LOG_ID_RE.match(log_id.strip())
        if not match:
            raise AppError(404, "NOT_FOUND", "Invalid log entry identifier.")
        target_file, target_line = match.group(1), int(match.group(2))
        all_entries = await self._load_entries()
        found = next(
            (
                (e, raw)
                for e, raw in all_entries
                if e.source_file == target_file and e.line_number == target_line
            ),
            None,
        )
        if found is None:
            raise AppError(404, "NOT_FOUND", "Requested log entry was not found.")
        entry, raw_json = found
        correlated = (
            sorted(
                (e for e, _ in all_entries if e.request_id == entry.request_id),
                key=lambda e: (e.ts, e.line_number),
            )
            if entry.request_id not in {"", "-"}
            else []
        )
        return AdminLogDetailResponse(entry=entry, correlated_logs=correlated, raw_json=raw_json)
