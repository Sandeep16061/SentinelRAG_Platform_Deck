"""Backend data manager: atomic JSON DB, combined file parsing, user/doc/chat CRUD, and logs."""

import asyncio
import hashlib
import json
import logging
import os
import re
import uuid
from collections import Counter
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import Any
from uuid import UUID
from zipfile import BadZipFile

import docx
import pymupdf
from docx.opc.exceptions import PackageNotFoundError
from docx.table import Table
from docx.text.paragraph import Paragraph
from fastapi import UploadFile
from langchain_core.documents import Document as LCDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient

from app.main import AppError, hash_password, redact_secrets, user_id_ctx, verify_password
from app.rag import add_chunks, ask_rag, delete_document_vectors
from app.validation import (
    AdminLogDetailResponse,
    AdminLogListResponse,
    AdminUserListResponse,
    AdminUserSummary,
    AskQuestionRequest,
    AskQuestionResponse,
    ChatMode,
    ChatSessionDetailResponse,
    ChatSessionResponse,
    CitationSchema,
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentMetadataResponse,
    DocumentStatus,
    DocumentUploadResponse,
    FileType,
    LogEntrySummary,
    MessageRole,
    ResponseMode,
    Settings,
    UserRole,
)

logger = logging.getLogger(__name__)
_DB_LOCKS: dict[Path, asyncio.Lock] = {}


# ---------------------------------------------------------------------------
# 1. Atomic JSON Database (data/db.json)
# ---------------------------------------------------------------------------


def _db_io(
    db_path: str | Path, write_data: dict[str, list[dict[str, Any]]] | None = None
) -> tuple[Path, dict[str, list[dict[str, Any]]]]:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if write_data is not None:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(write_data, indent=2), encoding="utf-8")
        os.replace(tmp, path)
        return path, write_data
    if not path.exists():
        empty: dict[str, list[dict[str, Any]]] = {"users": [], "documents": [], "sessions": []}
        return _db_io(path, empty)
    raw = json.loads(path.read_text(encoding="utf-8"))
    return path, {k: list(raw.get(k, [])) for k in ("users", "documents", "sessions")}


async def read_db(db_path: str | Path) -> dict[str, list[dict[str, Any]]]:
    resolved = Path(db_path).resolve()
    lock = _DB_LOCKS.setdefault(resolved, asyncio.Lock())
    async with lock:
        _, data = await asyncio.to_thread(_db_io, db_path)
        return data


@asynccontextmanager
async def db_transaction(db_path: str | Path) -> AsyncIterator[dict[str, list[dict[str, Any]]]]:
    resolved = Path(db_path).resolve()
    lock = _DB_LOCKS.setdefault(resolved, asyncio.Lock())
    async with lock:
        path, data = await asyncio.to_thread(_db_io, db_path)
        yield data
        await asyncio.to_thread(_db_io, path, data)


async def check_db_ready(db_path: str | Path) -> tuple[bool, str]:
    try:
        await read_db(db_path)
        return True, "json"
    except Exception as exc:
        return False, type(exc).__name__


# ---------------------------------------------------------------------------
# 2. Storage, Cleaning & Combined PDF/DOCX/TXT Extraction
# ---------------------------------------------------------------------------


def resolve_storage_path(upload_dir: str | Path, storage_key: str) -> Path:
    base = Path(upload_dir).resolve()
    base.mkdir(parents=True, exist_ok=True)
    target = (base / storage_key).resolve()
    if not target.is_relative_to(base):
        raise AppError(400, "INVALID_STORAGE_KEY", "Invalid storage key path.")
    return target


def clean_text(raw_text: str) -> str:
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", raw_text.replace("\r\n", "\n"))
    lines = [re.sub(r"[ \t]{2,}", " ", ln).rstrip() for ln in text.replace("\r", "\n").split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def extract_and_split(
    content: bytes,
    file_type: FileType,
    *,
    chunk_size: int = 1200,
    chunk_overlap: int = 200,
    max_pdf_pages: int = 300,
) -> tuple[list[LCDocument], int]:
    """Extract PDF, DOCX, or TXT with conditional branches and split into chunks."""
    docs: list[LCDocument] = []
    if file_type == FileType.PDF:
        try:
            doc = pymupdf.open(stream=content, filetype="pdf")
        except Exception as exc:
            raise AppError(422, "CORRUPTED_DOCUMENT", "Unable to parse PDF.") from exc
        try:
            if doc.is_encrypted:
                raise AppError(
                    422, "ENCRYPTED_PDF_UNSUPPORTED", "Encrypted PDFs are not supported."
                )
            if doc.page_count == 0:
                raise AppError(422, "EMPTY_DOCUMENT", "Uploaded PDF contains zero pages.")
            if doc.page_count > max_pdf_pages:
                raise AppError(
                    422, "PDF_PAGE_LIMIT_EXCEEDED", f"PDF exceeds {max_pdf_pages} pages."
                )

            raw_pages, img_pages, char_total = [], 0, 0
            for idx in range(doc.page_count):
                page = doc.load_page(idx)
                txt = clean_text(page.get_text("text"))
                raw_pages.append(txt)
                char_total += len(txt)
                if page.get_images(full=False):
                    img_pages += 1
            if char_total == 0 and img_pages == 0:
                raise AppError(422, "EMPTY_DOCUMENT", "PDF contains no extractable text.")
            if (char_total / doc.page_count) < 30 and img_pages > 0:
                raise AppError(422, "SCANNED_PDF_UNSUPPORTED", "Scanned PDFs are not supported.")

            repeated: set[str] = set()
            if doc.page_count >= 3:
                counts: Counter[str] = Counter()
                for p_txt in raw_pages:
                    lns = [ln.strip() for ln in p_txt.splitlines() if ln.strip()]
                    counts.update(set(lns[:2] + lns[-2:]))
                cutoff = max(3, int(doc.page_count * 0.6))
                repeated = {ln for ln, n in counts.items() if n >= cutoff}

            for idx, txt in enumerate(raw_pages):
                if repeated and txt:
                    txt = "\n".join(
                        ln for ln in txt.splitlines() if ln.strip() not in repeated
                    ).strip()
                if txt:
                    docs.append(
                        LCDocument(
                            page_content=txt,
                            metadata={"page_number": idx + 1, "section_title": None},
                        )
                    )
            pages = doc.page_count
        finally:
            doc.close()
        if not docs:
            raise AppError(422, "EMPTY_DOCUMENT", "PDF contains no readable text.")
    elif file_type == FileType.DOCX:
        try:
            document = docx.Document(BytesIO(content))
        except (BadZipFile, PackageNotFoundError, ValueError) as exc:
            raise AppError(422, "CORRUPTED_DOCUMENT", "Unable to parse DOCX.") from exc
        section: str | None = None
        buf: list[str] = []
        for item in document.iter_inner_content():
            if isinstance(item, Paragraph):
                txt = clean_text(item.text)
                if not txt:
                    continue
                if item.style and (item.style.name or "").lower().startswith("heading"):
                    if buf:
                        docs.append(
                            LCDocument(
                                page_content=clean_text("\n\n".join(buf)),
                                metadata={"page_number": None, "section_title": section},
                            )
                        )
                        buf.clear()
                    section = txt[:200]
                buf.append(txt)
            elif isinstance(item, Table):
                rows = [
                    " | ".join(clean_text(c.text).replace("\n", " ") for c in r.cells)
                    for r in item.rows
                ]
                if any(rows):
                    buf.append("\n".join(rows))
        if buf:
            docs.append(
                LCDocument(
                    page_content=clean_text("\n\n".join(buf)),
                    metadata={"page_number": None, "section_title": section},
                )
            )
        if not docs:
            raise AppError(422, "EMPTY_DOCUMENT", "Uploaded DOCX is empty.")
        pages = 1
    elif file_type == FileType.TXT:
        if b"\x00" in content:
            raise AppError(422, "CORRUPTED_DOCUMENT", "TXT contains binary bytes.")
        try:
            cleaned = clean_text(content.decode("utf-8-sig"))
        except UnicodeDecodeError as exc:
            raise AppError(422, "UNSUPPORTED_ENCODING", "TXT file must be valid UTF-8.") from exc
        if not cleaned:
            raise AppError(422, "EMPTY_DOCUMENT", "Uploaded TXT is empty.")
        docs = [
            LCDocument(page_content=cleaned, metadata={"page_number": None, "section_title": None})
        ]
        pages = 1
    else:
        raise AppError(415, "UNSUPPORTED_FILE_TYPE", f"Unsupported file type: {file_type}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = [c for c in splitter.split_documents(docs) if c.page_content.strip()]
    for idx, c in enumerate(chunks):
        c.page_content = c.page_content.strip()
        c.metadata["chunk_index"] = idx
        c.metadata["content_hash"] = hashlib.sha256(c.page_content.encode()).hexdigest()
    return chunks, pages


# ---------------------------------------------------------------------------
# 3. User & Auth Management
# ---------------------------------------------------------------------------


async def find_user(
    db_path: str | Path,
    *,
    user_id: UUID | None = None,
    email: str | None = None,
    raw_api_key: str | None = None,
) -> dict[str, Any] | None:
    """Look up an active user by user_id, email, or raw API key."""
    data = await read_db(db_path)
    if user_id is not None:
        uid = str(user_id)
        return next(
            (u for u in data["users"] if u["user_id"] == uid and u.get("is_active", True)), None
        )
    if raw_api_key is not None:
        key_hash = hashlib.sha256(raw_api_key.encode()).hexdigest()
        return next(
            (
                u
                for u in data["users"]
                if u.get("api_key_hash") == key_hash and u.get("is_active", True)
            ),
            None,
        )
    if email is not None:
        norm = email.strip().lower()
        return next((u for u in data["users"] if u["email"] == norm), None)
    return None


async def ensure_api_user(
    db_path: str | Path,
    *,
    email: str,
    raw_api_key: str | None = None,
    password: str | None = None,
    full_name: str | None = None,
    role: str = UserRole.USER,
) -> dict[str, Any]:
    norm = email.strip().lower()
    key_hash = hashlib.sha256(raw_api_key.encode()).hexdigest() if raw_api_key else None
    async with db_transaction(db_path) as data:
        existing = next((u for u in data["users"] if u["email"] == norm), None)
        if existing:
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
            "email": norm,
            "full_name": full_name,
            "role": str(role),
            "password_hash": hash_password(password) if password else None,
            "api_key_hash": key_hash,
            "is_active": True,
            "created_at": datetime.now(UTC).isoformat(),
        }
        data["users"].append(user)
        return dict(user)


async def register_or_login(
    db_path: str | Path,
    *,
    email: str,
    password: str,
    full_name: str | None = None,
    register: bool = False,
) -> dict[str, Any]:
    """Handle both user signup (`register=True`) and login (`register=False`)."""
    norm = email.strip().lower()
    if register:
        async with db_transaction(db_path) as data:
            if any(u["email"] == norm for u in data["users"]):
                raise AppError(409, "CONFLICT", "An account with this email already exists.")
            user: dict[str, Any] = {
                "user_id": str(uuid.uuid4()),
                "email": norm,
                "full_name": full_name,
                "role": UserRole.USER.value,
                "password_hash": hash_password(password),
                "api_key_hash": None,
                "is_active": True,
                "created_at": datetime.now(UTC).isoformat(),
            }
            data["users"].append(user)
    else:
        user_found = await find_user(db_path, email=norm)
        if (
            not user_found
            or not user_found.get("is_active", True)
            or not verify_password(password, user_found.get("password_hash"))
        ):
            raise AppError(401, "UNAUTHORIZED", "Invalid email or password.")
        user = user_found
    user_id_ctx.set(user["user_id"])
    return user


# ---------------------------------------------------------------------------
# 4. Document Add, Index, List & Delete
# ---------------------------------------------------------------------------


async def stage_upload(
    deps: dict[str, Any], *, user_id: UUID, upload_file: UploadFile
) -> DocumentUploadResponse:
    settings: Settings = deps["settings"]
    db_path: str = deps["db_path"]
    filename = upload_file.filename
    if not filename or "." not in filename:
        raise AppError(415, "UNSUPPORTED_FILE_TYPE", "Only .pdf, .docx, and .txt files work.")
    try:
        file_type = FileType(filename.rsplit(".", 1)[-1].strip().lower())
    except ValueError as exc:
        raise AppError(415, "UNSUPPORTED_FILE_TYPE", "Only .pdf, .docx, and .txt work.") from exc

    raw = await upload_file.read()
    if not raw:
        raise AppError(400, "EMPTY_FILE", "Uploaded file is empty.")
    if len(raw) > settings.max_upload_bytes:
        limit_mb = settings.max_upload_bytes / (1024 * 1024)
        raise AppError(413, "FILE_TOO_LARGE", f"File exceeds {limit_mb:.1f} MB.")
    head = raw[:64]
    if file_type == FileType.PDF and b"%PDF-" not in head[:16]:
        raise AppError(415, "UNSUPPORTED_FILE_TYPE", "Invalid PDF signature.")
    if file_type == FileType.DOCX and not head.startswith(b"PK\x03\x04"):
        raise AppError(415, "UNSUPPORTED_FILE_TYPE", "Invalid DOCX archive.")
    if file_type == FileType.TXT and b"\x00" in head:
        raise AppError(415, "UNSUPPORTED_FILE_TYPE", "Binary bytes in TXT upload.")

    document_id = uuid.uuid4()
    key = f"{user_id}/{document_id}.{file_type.value}"
    target = resolve_storage_path(settings.upload_path, key)
    target.parent.mkdir(parents=True, exist_ok=True)
    await asyncio.to_thread(target.write_bytes, raw)

    now = datetime.now(UTC).isoformat()
    safe_name = filename[:255]
    record: dict[str, Any] = {
        "document_id": str(document_id),
        "user_id": str(user_id),
        "filename": safe_name,
        "storage_key": key,
        "file_type": file_type.value,
        "file_size_bytes": len(raw),
        "status": DocumentStatus.PENDING.value,
        "page_count": None,
        "chunk_count": None,
        "error_code": None,
        "error_message": None,
        "created_at": now,
        "updated_at": now,
    }
    try:
        async with db_transaction(db_path) as data:
            data["documents"].append(record)
    except Exception:
        await asyncio.to_thread(target.unlink, missing_ok=True)
        raise

    return DocumentUploadResponse(
        document_id=document_id,
        filename=safe_name,
        file_type=file_type,
        file_size_bytes=len(raw),
        status=DocumentStatus.PENDING,
        created_at=record["created_at"],
    )


async def process_document_job(deps: dict[str, Any], document_id: UUID) -> None:
    settings: Settings = deps["settings"]
    db_path: str = deps["db_path"]
    qdrant: QdrantClient = deps["qdrant_client"]
    did = str(document_id)

    async with db_transaction(db_path) as data:
        doc = next((d for d in data["documents"] if d["document_id"] == did), None)
        if not doc:
            return
        doc["status"] = DocumentStatus.PROCESSING.value
        doc["updated_at"] = datetime.now(UTC).isoformat()
        storage_key, ftype = doc["storage_key"], FileType(doc["file_type"])
        uid, filename = UUID(doc["user_id"]), doc["filename"]

    indexed, err_code, err_msg = False, "", ""
    try:
        raw_bytes = await asyncio.to_thread(
            resolve_storage_path(settings.upload_path, storage_key).read_bytes
        )
        chunks, pages = await asyncio.to_thread(
            extract_and_split,
            raw_bytes,
            ftype,
            chunk_size=settings.chunk_size_chars,
            chunk_overlap=settings.chunk_overlap_chars,
            max_pdf_pages=settings.max_pdf_pages,
        )
        if not chunks:
            raise AppError(422, "EMPTY_DOCUMENT", "No chunks were produced.")
        await add_chunks(
            qdrant,
            settings.qdrant_collection_name,
            deps["embeddings"],
            user_id=uid,
            document_id=document_id,
            filename=filename,
            chunks=chunks,
        )
        indexed = True
        async with db_transaction(db_path) as data:
            doc = next((d for d in data["documents"] if d["document_id"] == did), None)
            if doc:
                doc.update(
                    status=DocumentStatus.COMPLETED.value,
                    page_count=pages,
                    chunk_count=len(chunks),
                    error_code=None,
                    error_message=None,
                    updated_at=datetime.now(UTC).isoformat(),
                )
        return
    except AppError as exc:
        err_code, err_msg = exc.code, exc.message
    except Exception:
        err_code, err_msg = "INGESTION_FAILED", "Unexpected error during ingestion."
        logger.exception("Unexpected ingestion failure document_id=%s", document_id)

    if indexed:
        await delete_document_vectors(
            qdrant, settings.qdrant_collection_name, user_id=uid, document_id=document_id
        )
    async with db_transaction(db_path) as data:
        doc = next((d for d in data["documents"] if d["document_id"] == did), None)
        if doc:
            doc.update(
                status=DocumentStatus.FAILED.value,
                error_code=err_code[:64],
                error_message=err_msg[:512],
                updated_at=datetime.now(UTC).isoformat(),
            )


async def get_documents(
    db_path: str | Path,
    *,
    user_id: UUID,
    document_id: UUID | None = None,
    limit: int = 20,
    offset: int = 0,
    status: DocumentStatus | None = None,
) -> DocumentMetadataResponse | DocumentListResponse:
    """List documents or fetch a single document detail based on `document_id`."""
    data = await read_db(db_path)
    uid = str(user_id)
    if document_id is not None:
        did = str(document_id)
        doc = next(
            (d for d in data["documents"] if d["document_id"] == did and d["user_id"] == uid), None
        )
        if not doc:
            raise AppError(404, "NOT_FOUND", "Document not found.")
        return DocumentMetadataResponse.model_validate(doc)
    docs = [
        d
        for d in data["documents"]
        if d["user_id"] == uid and (status is None or d["status"] == status.value)
    ]
    docs.sort(key=lambda d: d["created_at"], reverse=True)
    return DocumentListResponse(
        items=[DocumentMetadataResponse.model_validate(d) for d in docs[offset : offset + limit]],
        total=len(docs),
        limit=limit,
        offset=offset,
    )


async def delete_document(
    deps: dict[str, Any], *, user_id: UUID, document_id: UUID
) -> DocumentDeleteResponse:
    settings: Settings = deps["settings"]
    db_path: str = deps["db_path"]
    uid, did = str(user_id), str(document_id)
    data = await read_db(db_path)
    doc = next(
        (d for d in data["documents"] if d["document_id"] == did and d["user_id"] == uid), None
    )
    if not doc:
        raise AppError(404, "NOT_FOUND", "Document not found.")
    if doc["status"] in {DocumentStatus.PENDING.value, DocumentStatus.PROCESSING.value}:
        raise AppError(409, "CONFLICT", "Cannot delete a document while indexing.")

    await delete_document_vectors(
        deps["qdrant_client"],
        settings.qdrant_collection_name,
        user_id=user_id,
        document_id=document_id,
    )
    target = resolve_storage_path(settings.upload_path, doc["storage_key"])
    file_deleted = target.exists()
    if file_deleted:
        await asyncio.to_thread(target.unlink, missing_ok=True)
    async with db_transaction(db_path) as tx:
        tx["documents"] = [d for d in tx["documents"] if d["document_id"] != did]
        for sess in tx["sessions"]:
            if sess["user_id"] == uid:
                for msg in sess.get("messages", []):
                    for cite in msg.get("citations", []):
                        if cite.get("document_id") == did:
                            cite["document_id"] = None
    return DocumentDeleteResponse(
        document_id=document_id, deleted=True, vectors_deleted=True, file_deleted=file_deleted
    )


# ---------------------------------------------------------------------------
# 5. Chat Sessions & Q&A Orchestration
# ---------------------------------------------------------------------------


async def manage_session(
    db_path: str | Path,
    *,
    user_id: UUID,
    session_id: UUID | None = None,
    title: str | None = None,
) -> ChatSessionResponse | ChatSessionDetailResponse:
    """Fetch a chat session (`session_id` given) or create a new one (`session_id=None`)."""
    if session_id is not None:
        data = await read_db(db_path)
        uid, sid = str(user_id), str(session_id)
        sess = next(
            (s for s in data["sessions"] if s["session_id"] == sid and s["user_id"] == uid), None
        )
        if not sess:
            raise AppError(404, "NOT_FOUND", "Chat session not found.")
        return ChatSessionDetailResponse.model_validate(sess)
    now = datetime.now(UTC).isoformat()
    new_sess: dict[str, Any] = {
        "session_id": str(uuid.uuid4()),
        "user_id": str(user_id),
        "title": title,
        "created_at": now,
        "updated_at": now,
        "messages": [],
    }
    async with db_transaction(db_path) as data:
        data["sessions"].append(new_sess)
    return ChatSessionResponse.model_validate(new_sess)


async def ask_question(
    deps: dict[str, Any],
    *,
    user_id: UUID,
    payload: AskQuestionRequest,
    request_id: str | None = None,
) -> AskQuestionResponse:
    settings: Settings = deps["settings"]
    db_path: str = deps["db_path"]
    uid = str(user_id)
    data = await read_db(db_path)

    if payload.session_id is not None:
        sid = str(payload.session_id)
        sess = next(
            (s for s in data["sessions"] if s["session_id"] == sid and s["user_id"] == uid), None
        )
        if not sess:
            raise AppError(404, "NOT_FOUND", "Chat session not found.")
        history = list(sess.get("messages", []))
    else:
        sid, history = str(uuid.uuid4()), []

    user_docs = [d for d in data["documents"] if d["user_id"] == uid]
    ready_docs = {
        UUID(d["document_id"]) for d in user_docs if d["status"] == DocumentStatus.COMPLETED.value
    }
    owned_docs = {UUID(d["document_id"]) for d in user_docs}

    ready_doc_ids: list[UUID] | None = None
    has_docs = bool(ready_docs)
    rag_res: dict[str, Any] | None = None
    if payload.document_ids is not None:
        if not payload.document_ids:
            raise AppError(400, "VALIDATION_ERROR", "document_ids cannot be empty.")
        if not set(payload.document_ids).issubset(owned_docs):
            raise AppError(404, "NOT_FOUND", "One or more specified documents were not found.")
        ready_doc_ids = [d for d in payload.document_ids if d in ready_docs]
        if not ready_doc_ids:
            raise AppError(
                400, "DOCUMENTS_NOT_READY", "Specified documents have not finished indexing."
            )
        has_docs = True
    elif not has_docs and payload.chat_mode == ChatMode.STRICT_DOCS:
        rag_res = {
            "answer": (
                "You do not have any processed documents yet. "
                "Please upload a PDF, DOCX, or TXT file."
            ),
            "is_grounded": False,
            "response_mode": ResponseMode.ABSTAINED,
            "citations": [],
            "web_sources": [],
            "verification_report": None,
            "model_used": "abstention-no-documents",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "latency_ms": 0,
        }

    if rag_res is None:
        limit = settings.max_history_turns * 2
        rag_res = await ask_rag(
            deps["rag_graph"],
            settings=settings,
            user_id=user_id,
            question=payload.question,
            document_ids=ready_doc_ids,
            top_k=payload.top_k,
            history=history[-limit:] if limit > 0 else [],
            chat_mode=payload.chat_mode,
            has_documents=has_docs,
            enable_web_search=payload.enable_web_search,
        )

    now = datetime.now(UTC).isoformat()
    assistant_id = uuid.uuid4()
    report = rag_res.get("verification_report")
    cites = [
        {**c, "document_id": str(c["document_id"]) if c.get("document_id") else None}
        for c in rag_res.get("citations", [])
    ]
    user_msg = {
        "message_id": str(uuid.uuid4()),
        "role": MessageRole.USER.value,
        "content": payload.question,
        "created_at": now,
    }
    bot_msg = {
        "message_id": str(assistant_id),
        "role": MessageRole.ASSISTANT.value,
        "content": rag_res["answer"],
        "is_grounded": rag_res["is_grounded"],
        "response_mode": rag_res["response_mode"].value,
        "model_used": rag_res["model_used"],
        "latency_ms": rag_res["latency_ms"],
        "citations": cites,
        "web_sources": [w.model_dump(mode="json") for w in rag_res.get("web_sources", [])],
        "verification_report": report.model_dump(mode="json") if report else None,
        "created_at": datetime.now(UTC).isoformat(),
    }
    async with db_transaction(db_path) as tx:
        s_rec: dict[str, Any] | None = next(
            (s for s in tx["sessions"] if s["session_id"] == sid and s["user_id"] == uid), None
        )
        if s_rec is None:
            s_rec = {
                "session_id": sid,
                "user_id": uid,
                "title": payload.question[:80].strip(),
                "created_at": now,
                "updated_at": now,
                "messages": [],
            }
            tx["sessions"].append(s_rec)
        s_rec["messages"].extend([user_msg, bot_msg])
        s_rec["title"] = s_rec.get("title") or payload.question[:80].strip()
        s_rec["updated_at"] = datetime.now(UTC).isoformat()

    return AskQuestionResponse(
        session_id=UUID(sid),
        message_id=assistant_id,
        answer=rag_res["answer"],
        is_grounded=rag_res["is_grounded"],
        response_mode=rag_res["response_mode"],
        citations=[CitationSchema.model_validate(c) for c in rag_res["citations"]],
        web_sources=rag_res["web_sources"],
        verification_report=report,
        model_used=rag_res["model_used"],
        prompt_tokens=rag_res["prompt_tokens"],
        completion_tokens=rag_res["completion_tokens"],
        latency_ms=rag_res["latency_ms"],
        request_id=request_id,
    )


# ---------------------------------------------------------------------------
# 6. Admin Users & Logs
# ---------------------------------------------------------------------------


async def list_users(db_path: str | Path) -> AdminUserListResponse:
    data = await read_db(db_path)
    doc_cnt = Counter(d["user_id"] for d in data["documents"])
    sess_cnt = Counter(s["user_id"] for s in data["sessions"])
    items = [
        AdminUserSummary(
            user_id=UUID(u["user_id"]),
            email=u["email"],
            full_name=u.get("full_name"),
            role=UserRole(u["role"]),
            is_active=bool(u.get("is_active", True)),
            document_count=doc_cnt[u["user_id"]],
            session_count=sess_cnt[u["user_id"]],
            created_at=u["created_at"],
        )
        for u in sorted(data["users"], key=lambda u: u["created_at"])
    ]
    return AdminUserListResponse(items=items, total=len(items))


async def get_logs(
    settings: Settings,
    db_path: str | Path,
    *,
    log_id: str | None = None,
    level: str | None = None,
    user_id: str | None = None,
    request_id: str | None = None,
    search: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> AdminLogListResponse | AdminLogDetailResponse:
    """Read redacted logs, either filtered list (`log_id=None`) or single detail (`log_id` set)."""
    data = await read_db(db_path)
    emails = {u["user_id"]: u["email"] for u in data["users"]}
    primary = Path(settings.log_file_path)
    files = [
        p
        for p in [
            primary,
            *(Path(f"{primary}.{i}") for i in range(1, settings.log_backup_count + 1)),
        ]
        if p.exists()
    ]
    base_keys = {"ts", "level", "logger", "request_id", "user_id", "message"}
    entries: list[tuple[LogEntrySummary, str]] = []
    for path in files:
        for idx, line in enumerate(
            path.read_text(encoding="utf-8", errors="replace").splitlines(), 1
        ):
            if not line.strip():
                continue
            raw = redact_secrets(line.rstrip("\r\n"))
            try:
                p = json.loads(raw)
                if not isinstance(p, dict):
                    raise ValueError("not dict")
                uid = str(p.get("user_id") or "-")
                summary = LogEntrySummary(
                    log_id=f"{path.name}:{idx}",
                    source_file=path.name,
                    line_number=idx,
                    ts=str(p.get("ts") or ""),
                    level=str(p.get("level") or "INFO").upper(),
                    logger=str(p.get("logger") or "-"),
                    request_id=str(p.get("request_id") or "-"),
                    user_id=uid,
                    user_email=emails.get(uid),
                    message=redact_secrets(str(p.get("message") or "")),
                    extra_fields={
                        k: redact_secrets(v) if isinstance(v, str) else v
                        for k, v in p.items()
                        if k not in base_keys
                    },
                )
            except Exception:
                summary = LogEntrySummary(
                    log_id=f"{path.name}:{idx}",
                    source_file=path.name,
                    line_number=idx,
                    ts="",
                    level="INFO",
                    logger="raw",
                    request_id="-",
                    user_id="-",
                    user_email=None,
                    message=raw,
                )
            entries.append((summary, raw))
    entries.sort(key=lambda item: (item[0].ts, item[0].line_number), reverse=True)

    if log_id is not None:
        m = re.match(r"^([A-Za-z0-9_.\-]+):(\d+)$", log_id.strip())
        if not m:
            raise AppError(404, "NOT_FOUND", "Invalid log entry identifier.")
        target_file, target_line = m.group(1), int(m.group(2))
        found = next(
            (
                (e, r)
                for e, r in entries
                if e.source_file == target_file and e.line_number == target_line
            ),
            None,
        )
        if not found:
            raise AppError(404, "NOT_FOUND", "Requested log entry was not found.")
        entry, raw_json = found
        correlated = (
            sorted(
                (e for e, _ in entries if e.request_id == entry.request_id),
                key=lambda e: (e.ts, e.line_number),
            )
            if entry.request_id not in {"", "-"}
            else []
        )
        return AdminLogDetailResponse(entry=entry, correlated_logs=correlated, raw_json=raw_json)

    counts = Counter(e.level for e, _ in entries)
    lvl = level.strip().upper() if level and level.strip().upper() != "ALL" else None
    filter_uid = user_id.strip() if user_id and user_id.strip() else None
    rid = request_id.strip() if request_id and request_id.strip() else None
    q = search.strip().lower() if search and search.strip() else None
    filtered = [
        e
        for e, _ in entries
        if (not lvl or e.level == lvl)
        and (not filter_uid or e.user_id == filter_uid)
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
        log_file=settings.log_file_path,
        level_counts=dict(counts),
    )
