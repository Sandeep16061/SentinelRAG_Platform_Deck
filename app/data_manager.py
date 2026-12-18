"""Backend data manager: atomic JSON DB, combined file parsing, user/doc/chat CRUD, and logs."""

import asyncio
import hashlib
import json
import logging
import os
import re
import time
import uuid
from collections import Counter
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import Any, NoReturn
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

from app.main import (
    AppError,
    hash_password,
    log_event,
    redact_secrets,
    request_id_ctx,
    user_email_ctx,
    user_id_ctx,
    verify_password,
)
from app.rag import add_chunks, ask_rag, delete_document_vectors
from app.validation import (
    AdminLogDetailResponse,
    AdminLogListResponse,
    AdminRuntimeStatusResponse,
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

_CHAT_MODE_LABELS = {
    ChatMode.HYBRID: "Hybrid (Documents + Live Web + AI)",
    ChatMode.STRICT_DOCS: "Strict Documents Only",
    ChatMode.WEB_ONLY: "Live Web Search Only",
    ChatMode.GENERAL_CHAT: "General AI Chat",
}

_RESPONSE_MODE_LABELS = {
    ResponseMode.GROUNDED: "Answered strictly from uploaded documents",
    ResponseMode.WEB_GROUNDED: "Answered using live web search",
    ResponseMode.HYBRID_GROUNDED: "Answered using documents and live web search",
    ResponseMode.CHAT: "Answered directly from AI general knowledge",
    ResponseMode.ABSTAINED: "Declined to answer (not enough verified evidence)",
}

_NODE_STEP_LABELS = {
    "route_query": "Understand Question",
    "retrieve_docs": "Search Documents",
    "web_search": "Search Live Web",
    "abstain_no_docs": "No Matching Documents Found",
    "synthesize_answer": "Write Answer",
    "semantic_check": "Verify Claims",
}

_LOG_HEADER_RE = re.compile(
    r"^\[(?P<ts>[^\]]+)\]\s+\[(?P<level>[A-Z]+)\]\s+\[(?P<area>[^\]]+)\]\s+"
    r"(?P<who>.+?)(?:\s+\|\s+Ref:\s*(?P<ref>\S+))?$"
)


def _format_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} bytes"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def _parse_log_ts(ts_text: str) -> float:
    text = ts_text.strip()
    if not text:
        return 0.0
    try:
        return datetime.fromisoformat(text).timestamp()
    except ValueError:
        pass
    try:
        return datetime.strptime(text[:19], "%Y-%m-%d %H:%M:%S").astimezone().timestamp()
    except ValueError:
        return 0.0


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
                log_event(
                    logger,
                    logging.WARNING,
                    area="Account Signup",
                    user_email=norm,
                    summary=(
                        f"Could not create account for '{norm}': an account with this email "
                        "already exists."
                    ),
                    details={"Email": norm, "Reason": "Email already registered"},
                )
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
        user_id_ctx.set(user["user_id"])
        user_email_ctx.set(norm)
        log_event(
            logger,
            logging.INFO,
            area="Account Signup",
            user_id=user["user_id"],
            user_email=norm,
            summary=f"Created a new account for '{full_name or norm}' ({norm}).",
            details={
                "Email": norm,
                "Full Name": full_name or "(not provided)",
                "Role": "Standard User",
            },
        )
        return user

    user_found = await find_user(db_path, email=norm)
    if (
        not user_found
        or not user_found.get("is_active", True)
        or not verify_password(password, user_found.get("password_hash"))
    ):
        reason = (
            "Account is disabled."
            if user_found and not user_found.get("is_active", True)
            else "Incorrect email or password."
        )
        log_event(
            logger,
            logging.WARNING,
            area="Sign In",
            user_email=norm,
            summary=f"Sign-in failed for '{norm}': {reason}",
            details={"Email": norm, "Reason": reason},
        )
        raise AppError(401, "UNAUTHORIZED", "Invalid email or password.")
    user = user_found
    user_id_ctx.set(user["user_id"])
    user_email_ctx.set(user["email"])
    role_label = "Administrator" if user.get("role") == UserRole.ADMIN.value else "Standard User"
    log_event(
        logger,
        logging.INFO,
        area="Sign In",
        user_id=user["user_id"],
        user_email=user["email"],
        summary=f"{user.get('full_name') or norm} ({norm}) signed in successfully as {role_label}.",
        details={"Email": norm, "Account Role": role_label},
    )
    return user


# ---------------------------------------------------------------------------
# 4. Document Add, Index, List & Delete
# ---------------------------------------------------------------------------


def _ensure_backend_running(
    deps: dict[str, Any], *, area: str, summary: str, details: dict[str, str] | None = None
) -> None:
    if deps.get("backend_stopped"):
        log_event(
            logger,
            logging.ERROR,
            area=area,
            summary=summary,
            details={**(details or {}), "Error Code": "BACKEND_STOPPED"},
        )
        raise AppError(
            503, "BACKEND_STOPPED", "Backend service is currently stopped by administrator."
        )


async def stage_upload(
    deps: dict[str, Any], *, user_id: UUID, upload_file: UploadFile
) -> DocumentUploadResponse:
    _ensure_backend_running(
        deps,
        area="Document Upload",
        summary="Rejected upload: backend service is currently stopped by administrator.",
    )
    settings: Settings = deps["settings"]
    db_path: str = deps["db_path"]
    filename = upload_file.filename

    def _reject(status_code: int, code: str, msg: str) -> NoReturn:
        log_event(
            logger,
            logging.WARNING,
            area="Document Upload",
            summary=f"Rejected file upload '{filename or '(unnamed)'}': {msg}",
            details={"Filename": filename or "(unnamed)", "Error Code": code, "Reason": msg},
        )
        raise AppError(status_code, code, msg)

    if not filename or "." not in filename:
        _reject(415, "UNSUPPORTED_FILE_TYPE", "Only .pdf, .docx, and .txt files work.")
    try:
        file_type = FileType(filename.rsplit(".", 1)[-1].strip().lower())
    except ValueError:
        _reject(415, "UNSUPPORTED_FILE_TYPE", "Only .pdf, .docx, and .txt files work.")

    raw = await upload_file.read()
    if not raw:
        _reject(400, "EMPTY_FILE", "Uploaded file is empty.")
    if len(raw) > settings.max_upload_bytes:
        limit_mb = settings.max_upload_bytes / (1024 * 1024)
        _reject(413, "FILE_TOO_LARGE", f"File exceeds {limit_mb:.1f} MB.")
    head = raw[:64]
    if file_type == FileType.PDF and b"%PDF-" not in head[:16]:
        _reject(415, "UNSUPPORTED_FILE_TYPE", "Invalid PDF signature.")
    if file_type == FileType.DOCX and not head.startswith(b"PK\x03\x04"):
        _reject(415, "UNSUPPORTED_FILE_TYPE", "Invalid DOCX archive.")
    if file_type == FileType.TXT and b"\x00" in head:
        _reject(415, "UNSUPPORTED_FILE_TYPE", "Binary bytes in TXT upload.")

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

    log_event(
        logger,
        logging.INFO,
        area="Document Upload",
        summary=(
            f"Uploaded '{safe_name}' ({_format_size(len(raw))}, {file_type.value.upper()}); "
            "queued for text extraction and indexing."
        ),
        details={
            "Filename": safe_name,
            "File Type": file_type.value.upper(),
            "File Size": _format_size(len(raw)),
            "Document ID": str(document_id),
            "Status": "Queued for indexing",
        },
    )
    return DocumentUploadResponse(
        document_id=document_id,
        filename=safe_name,
        file_type=file_type,
        file_size_bytes=len(raw),
        status=DocumentStatus.PENDING,
        created_at=record["created_at"],
    )


async def process_document_job(
    deps: dict[str, Any], document_id: UUID, *, request_id: str | None = None
) -> None:
    settings: Settings = deps["settings"]
    db_path: str = deps["db_path"]
    qdrant: QdrantClient = deps["qdrant_client"]
    did = str(document_id)
    started = time.perf_counter()

    async with db_transaction(db_path) as data:
        doc = next((d for d in data["documents"] if d["document_id"] == did), None)
        if not doc:
            return
        doc["status"] = DocumentStatus.PROCESSING.value
        doc["updated_at"] = datetime.now(UTC).isoformat()
        storage_key, ftype = doc["storage_key"], FileType(doc["file_type"])
        uid, filename = UUID(doc["user_id"]), doc["filename"]
        owner_email = next(
            (u["email"] for u in data["users"] if u["user_id"] == str(uid)), None
        )

    t_uid = user_id_ctx.set(str(uid))
    t_email = user_email_ctx.set(owner_email)
    t_rid = request_id_ctx.set(request_id) if request_id else None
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
            raise AppError(422, "EMPTY_DOCUMENT", "No readable text was found in this file.")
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
        secs = time.perf_counter() - started
        log_event(
            logger,
            logging.INFO,
            area="Document Indexing",
            summary=(
                f"Finished processing '{filename}': extracted {pages} page(s) into "
                f"{len(chunks)} searchable chunk(s) in {secs:.2f}s. Ready for Q&A."
            ),
            details={
                "Filename": filename,
                "File Type": ftype.value.upper(),
                "Pages or Sections": str(pages),
                "Searchable Chunks": str(len(chunks)),
                "Time Taken": f"{secs:.2f} seconds",
                "Document ID": did,
                "Status": "Ready for Q&A",
            },
            mark_handled=False,
        )
        return
    except AppError as exc:
        err_code, err_msg = exc.code, exc.message
        log_event(
            logger,
            logging.ERROR,
            area="Document Indexing",
            summary=f"Failed to process document '{filename}': {err_msg}",
            details={
                "Filename": filename,
                "Document ID": did,
                "Error Code": err_code,
                "Reason": err_msg,
            },
            mark_handled=False,
        )
    except Exception as exc:
        err_code, err_msg = "INGESTION_FAILED", "Unexpected error while reading or indexing file."
        log_event(
            logger,
            logging.ERROR,
            area="Document Indexing",
            summary=f"Failed to process document '{filename}': {type(exc).__name__}.",
            details={
                "Filename": filename,
                "Document ID": did,
                "Error Code": err_code,
                "Reason": str(exc) or err_msg,
            },
            exc_info=True,
            mark_handled=False,
        )
    finally:
        user_id_ctx.reset(t_uid)
        user_email_ctx.reset(t_email)
        if t_rid is not None:
            request_id_ctx.reset(t_rid)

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
    _ensure_backend_running(
        deps,
        area="Document Management",
        summary="Cannot delete document: backend service is currently stopped.",
        details={"Document ID": str(document_id)},
    )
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
    log_event(
        logger,
        logging.INFO,
        area="Document Management",
        summary=(
            f"Deleted document '{doc['filename']}' from storage and removed its search vectors."
        ),
        details={
            "Filename": doc["filename"],
            "Document ID": did,
            "Storage File Removed": "Yes" if file_deleted else "No (file already missing)",
            "Search Index Cleaned": "Yes",
        },
    )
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
    log_event(
        logger,
        logging.INFO,
        area="Chat Session",
        summary="Started a new chat session.",
        details={
            "Session ID": new_sess["session_id"],
            "Title": title or "New conversation",
        },
    )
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
        q_short = payload.question.strip()[:120]
        both_off = bool(deps.get("api_removed") or not settings.groq_api_key)
        extra_msg = " (AI API key is also disconnected)" if both_off else ""
        extra_det = (
            {"AI API Status": "Disconnected (API key removed)"} if both_off else {}
        )
        _ensure_backend_running(
            deps,
            area="System Outage",
            summary=f'Blocked question "{q_short}": backend service is disconnected{extra_msg}.',
            details={"Question": payload.question.strip()[:300], **extra_det},
        )
        if deps.get("api_removed") or not settings.groq_api_key:
            log_event(
                logger,
                logging.CRITICAL,
                area="AI Service (API Key)",
                summary=f'CRITICAL: Failed to answer "{q_short}" because AI API key is removed.',
                details={
                    "Question": payload.question.strip()[:300],
                    "Error Code": "API_KEY_MISSING",
                    "Reason": "AI API key was removed from runtime settings",
                },
            )
            raise AppError(
                502,
                "API_KEY_MISSING",
                "AI API key is disconnected. Click 'Reconnect API' / 'Restore API' to continue.",
            )
        limit = settings.max_history_turns * 2
        try:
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
        except AppError as exc:
            log_event(
                logger,
                logging.ERROR,
                area="AI Chat & Research",
                summary=f'Failed to answer question "{q_short}": {exc.message}',
                details={
                    "Question": payload.question.strip()[:300],
                    "Assistant Mode": _CHAT_MODE_LABELS.get(
                        payload.chat_mode, payload.chat_mode.value
                    ),
                    "Error Code": exc.code,
                    "Reason": exc.message,
                },
            )
            raise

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

    q_preview = payload.question.strip()
    if len(q_preview) > 100:
        q_preview = f"{q_preview[:97].rstrip()}..."
    ans_preview = str(rag_res["answer"]).strip()
    if len(ans_preview) > 220:
        ans_preview = f"{ans_preview[:217].rstrip()}..."
    doc_names = list(dict.fromkeys(str(c["filename"]) for c in rag_res.get("citations", [])))
    web_titles = list(dict.fromkeys(str(w.title) for w in rag_res.get("web_sources", [])))
    web_preview = ", ".join(t[:40] for t in web_titles[:3])
    doc_source_text = (
        f"{len(rag_res.get('citations', []))} excerpt(s) from {', '.join(doc_names[:4])}"
        if doc_names
        else "None used"
    )
    web_source_text = (
        f"{len(rag_res.get('web_sources', []))} website(s): {web_preview}"
        + (f" (+{len(web_titles) - 3} more)" if len(web_titles) > 3 else "")
        if web_titles
        else "None used"
    )
    if report is not None:
        fact_text = (
            f"{report.verified_count} of {report.total_claims} claim(s) verified against sources"
        )
        if report.conflicts:
            fact_text += (
                f"; {len(report.conflicts)} conflict notice(s): {report.conflicts[0].detail}"
            )
        else:
            fact_text += "; no conflicts detected"
    else:
        fact_text = "Not needed for this mode"
    steps_list = [
        _NODE_STEP_LABELS.get(step, step) for step in rag_res.get("node_trace", [])
    ]
    secs = rag_res["latency_ms"] / 1000.0
    outcome_text = _RESPONSE_MODE_LABELS.get(
        rag_res["response_mode"], str(rag_res["response_mode"].value)
    )
    log_event(
        logger,
        logging.INFO,
        area="AI Chat & Research",
        summary=f'Asked "{q_preview}" -> {outcome_text} via {rag_res["model_used"]} ({secs:.2f}s).',
        details={
            "Question": payload.question.strip()[:300],
            "Assistant Mode": _CHAT_MODE_LABELS.get(payload.chat_mode, payload.chat_mode.value),
            "Outcome": outcome_text,
            "Document Sources": doc_source_text,
            "Web Sources": web_source_text,
            "Fact Check": fact_text,
            "AI Model Used": rag_res["model_used"],
            "Steps Completed": " -> ".join(steps_list) if steps_list else "Direct response",
            "Time Taken": f"{secs:.2f} seconds",
            "Session ID": sid,
            "Answer Preview": ans_preview,
        },
    )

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


def _parse_log_block(
    fname: str,
    start_line: int,
    block_lines: list[str],
    emails_by_uid: dict[str, str],
    uids_by_email: dict[str, str],
) -> tuple[LogEntrySummary, str]:
    raw_block = redact_secrets("\n".join(block_lines))
    header_match = _LOG_HEADER_RE.match(block_lines[0])
    if not header_match:
        return (
            LogEntrySummary(
                log_id=f"{fname}:{start_line}",
                source_file=fname,
                line_number=start_line,
                ts="",
                level="INFO",
                logger="raw",
                request_id="-",
                user_id="-",
                user_email=None,
                message=raw_block,
            ),
            raw_block,
        )

    who = header_match.group("who").strip()
    uid, uemail = "-", None
    if who.startswith("User: "):
        uemail = who[6:].strip()
        uid = uids_by_email.get(uemail.lower(), "-")
    elif who.startswith("User ID: "):
        uid = who[9:].strip()
        uemail = emails_by_uid.get(uid)

    summary_msg, extra, tb_lines, in_tb = "", {}, [], False
    for ln in block_lines[1:]:
        stripped = ln.strip()
        if not stripped or stripped == "Details:":
            continue
        if stripped == "Technical Error Details:":
            in_tb = True
            continue
        if in_tb and not stripped.startswith("- "):
            tb_lines.append(stripped)
            continue
        in_tb = False
        if stripped.startswith("Summary: "):
            summary_msg = stripped[9:].strip()
        elif stripped.startswith("- ") and ": " in stripped[2:]:
            k, v = stripped[2:].split(": ", 1)
            extra[k.strip()] = redact_secrets(v.strip())
    if tb_lines:
        extra["Technical Error Details"] = redact_secrets("\n".join(tb_lines))

    return (
        LogEntrySummary(
            log_id=f"{fname}:{start_line}",
            source_file=fname,
            line_number=start_line,
            ts=header_match.group("ts").strip(),
            level=header_match.group("level").upper(),
            logger=header_match.group("area").strip(),
            request_id=(header_match.group("ref") or "-").strip(),
            user_id=uid,
            user_email=uemail,
            message=redact_secrets(summary_msg or header_match.group("area").strip()),
            extra_fields=extra,
        ),
        raw_block,
    )


def _read_log_entries(
    settings: Settings, emails_by_uid: dict[str, str], uids_by_email: dict[str, str]
) -> list[tuple[LogEntrySummary, str]]:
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
        cur_start: int | None = None
        cur_lines: list[str] = []

        def _flush(fname: str = path.name) -> None:
            nonlocal cur_start, cur_lines
            if cur_lines and cur_start is not None:
                entries.append(
                    _parse_log_block(fname, cur_start, cur_lines, emails_by_uid, uids_by_email)
                )
            cur_start, cur_lines = None, []

        for idx, raw_line in enumerate(
            path.read_text(encoding="utf-8", errors="replace").splitlines(), 1
        ):
            line = raw_line.rstrip("\r\n")
            if not line.strip():
                _flush()
                continue
            if line.lstrip().startswith("{") and not line.startswith((" ", "\t")):
                _flush()
                raw = redact_secrets(line)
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
                        user_email=emails_by_uid.get(uid),
                        message=redact_secrets(str(p.get("message") or "")),
                        extra_fields={
                            k: redact_secrets(v) if isinstance(v, str) else v
                            for k, v in p.items()
                            if k not in base_keys
                        },
                    )
                except Exception:
                    summary = _parse_log_block(
                        path.name, idx, [line], emails_by_uid, uids_by_email
                    )[0]
                entries.append((summary, raw))
                continue
            if _LOG_HEADER_RE.match(line):
                _flush()
                cur_start, cur_lines = idx, [line]
            elif cur_lines:
                cur_lines.append(line)
            else:
                entries.append(
                    _parse_log_block(path.name, idx, [line], emails_by_uid, uids_by_email)
                )
        _flush()

    entries.sort(key=lambda item: (_parse_log_ts(item[0].ts), item[0].line_number), reverse=True)
    return entries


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
    """Read redacted logs (human-readable blocks or legacy JSON), either filtered list or detail."""
    data = await read_db(db_path)
    emails_by_uid = {u["user_id"]: u["email"] for u in data["users"]}
    uids_by_email = {u["email"].lower(): u["user_id"] for u in data["users"]}
    entries = _read_log_entries(settings, emails_by_uid, uids_by_email)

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
                key=lambda e: (_parse_log_ts(e.ts), e.line_number),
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
            in (
                f"{e.message} {e.logger} {e.request_id} {e.user_email or ''} {e.user_id} "
                + " ".join(f"{k} {v}" for k, v in e.extra_fields.items())
            ).lower()
        )
    ]
    return AdminLogListResponse(
        items=filtered[offset : offset + limit],
        total=len(filtered),
        log_file=settings.log_file_path,
        level_counts=dict(counts),
    )


_SIM_EVENTS: dict[str, tuple[int, str, str, dict[str, str]]] = {
    "remove_api": (
        logging.CRITICAL,
        "AI Service (API Key)",
        "CRITICAL: AI API key was removed — AI question answering is offline until restored.",
        {
            "Action": "Disconnect / Remove API",
            "Impact": "New chat questions will fail with API_KEY_MISSING (HTTP 502)",
            "How to Fix": "Click 'Reconnect API' (client sidebar) or 'Restore API' (Admin)",
        },
    ),
    "restore_api": (
        logging.INFO,
        "AI Service (API Key)",
        "AI API key was restored — AI question answering is back online.",
        {"Action": "Restore API", "Status": "AI Service Active"},
    ),
    "stop_backend": (
        logging.CRITICAL,
        "System Outage",
        "CRITICAL: Backend service stopped — user chat, uploads, and readiness checks are offline.",
        {
            "Action": "Disconnect / Stop Backend",
            "Impact": "Readiness check returns 503 Not Ready; document & AI requests pause",
            "How to Fix": "Click 'Reconnect Backend' (client sidebar) or 'Start Backend' (Admin)",
        },
    ),
    "start_backend": (
        logging.INFO,
        "System Outage",
        "Backend service started — all document, search, and AI features are online.",
        {"Action": "Start Backend", "Status": "Backend Ready (HTTP 200)"},
    ),
}


async def manage_admin_runtime(
    deps: dict[str, Any], *, action: str | None = None, actor_email: str | None = None
) -> AdminRuntimeStatusResponse:
    """Return current runtime status or apply a reversible admin outage/error test action."""
    settings: Settings = deps["settings"]
    last_event = ""
    if action is not None:
        if action == "remove_api":
            if not deps.get("api_removed") and settings.groq_api_key is not None:
                deps["_saved_groq_api_key"] = settings.groq_api_key
            deps["api_removed"] = True
            settings.groq_api_key = None
        elif action == "restore_api":
            deps["api_removed"] = False
            if deps.get("_saved_groq_api_key") is not None:
                settings.groq_api_key = deps["_saved_groq_api_key"]
        elif action == "stop_backend":
            deps["backend_stopped"] = True
        elif action == "start_backend":
            deps["backend_stopped"] = False

        lvl, area, summary, details = _SIM_EVENTS[action]
        log_event(
            logger,
            lvl,
            area=area,
            user_email=actor_email,
            summary=summary,
            details={**details, "Triggered By": actor_email or "Admin Console"},
        )
        last_event = summary

    return AdminRuntimeStatusResponse(
        api_configured=not deps.get("api_removed", False) and bool(settings.groq_api_key),
        backend_stopped=bool(deps.get("backend_stopped", False)),
        last_event=last_event,
    )
