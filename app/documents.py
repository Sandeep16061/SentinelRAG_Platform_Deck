"""Upload validation, local file storage, extraction, and LangChain text splitting."""

import asyncio
import hashlib
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Protocol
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

from app.config import AppError
from app.schemas import FileType

_CHUNK_READ_SIZE = 64 * 1024
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")


@dataclass(frozen=True)
class StoredFileResult:
    storage_key: str
    file_size_bytes: int
    sha256_hash: str


class StorageBackend(Protocol):
    async def save_upload(
        self,
        *,
        upload_file: UploadFile,
        user_id: UUID,
        document_id: UUID,
        extension: str,
        max_bytes: int,
    ) -> StoredFileResult: ...

    async def read_bytes(self, storage_key: str) -> bytes: ...

    async def delete(self, storage_key: str) -> bool: ...


def detect_file_type(filename: str | None) -> FileType:
    if not filename or "." not in filename:
        raise AppError(
            415, "UNSUPPORTED_FILE_TYPE", "Only .pdf, .docx, and .txt files are supported."
        )
    try:
        return FileType(filename.rsplit(".", 1)[-1].strip().lower())
    except ValueError as exc:
        raise AppError(
            415, "UNSUPPORTED_FILE_TYPE", "Only .pdf, .docx, and .txt files are supported."
        ) from exc


def validate_magic_bytes(header: bytes, file_type: FileType) -> None:
    if not header:
        raise AppError(400, "EMPTY_FILE", "Uploaded file is empty.")
    if file_type == FileType.PDF and b"%PDF-" not in header[:16]:
        raise AppError(415, "UNSUPPORTED_FILE_TYPE", "File header is not a valid PDF signature.")
    if file_type == FileType.DOCX and not header.startswith(b"PK\x03\x04"):
        raise AppError(415, "UNSUPPORTED_FILE_TYPE", "File header is not a valid DOCX archive.")
    if file_type == FileType.TXT and b"\x00" in header:
        raise AppError(415, "UNSUPPORTED_FILE_TYPE", "Binary null bytes detected in TXT upload.")


class LocalFileStorage:
    """Stores raw uploaded documents under `{upload_dir}/{user_id}/{document_id}.{ext}`."""

    def __init__(self, base_dir: str | Path) -> None:
        self.base_dir = Path(base_dir).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _resolve_key(self, storage_key: str) -> Path:
        candidate = (self.base_dir / storage_key).resolve()
        if not candidate.is_relative_to(self.base_dir):
            raise AppError(400, "INVALID_STORAGE_KEY", "Invalid storage key path.")
        return candidate

    async def save_upload(
        self,
        *,
        upload_file: UploadFile,
        user_id: UUID,
        document_id: UUID,
        extension: str,
        max_bytes: int,
    ) -> StoredFileResult:
        storage_key = f"{user_id}/{document_id}.{extension}"
        target = self._resolve_key(storage_key)
        target.parent.mkdir(parents=True, exist_ok=True)
        hasher = hashlib.sha256()
        total_bytes, checked = 0, False
        file_type = FileType(extension)

        try:
            with target.open("wb") as out:
                while chunk := await upload_file.read(_CHUNK_READ_SIZE):
                    if not checked:
                        validate_magic_bytes(chunk[:64], file_type)
                        checked = True
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        max_mb = max_bytes / (1024 * 1024)
                        raise AppError(
                            413, "FILE_TOO_LARGE", f"File exceeds {max_mb:.1f} MB limit."
                        )
                    hasher.update(chunk)
                    out.write(chunk)
            if total_bytes == 0:
                raise AppError(400, "EMPTY_FILE", "Uploaded file is empty.")
        except Exception:
            target.unlink(missing_ok=True)
            raise

        return StoredFileResult(storage_key, total_bytes, hasher.hexdigest())

    async def read_bytes(self, storage_key: str) -> bytes:
        return await asyncio.to_thread(self._resolve_key(storage_key).read_bytes)

    async def delete(self, storage_key: str) -> bool:
        target = self._resolve_key(storage_key)
        if target.exists():
            await asyncio.to_thread(target.unlink, missing_ok=True)
            return True
        return False


def clean_text(raw_text: str) -> str:
    """Normalize Unicode, strip control bytes, and collapse extra whitespace."""
    text = _CONTROL_CHARS_RE.sub(
        "", unicodedata.normalize("NFKC", raw_text).replace("\r\n", "\n").replace("\r", "\n")
    )
    lines = [_MULTI_SPACE_RE.sub(" ", line).rstrip() for line in text.split("\n")]
    return _MULTI_NEWLINE_RE.sub("\n\n", "\n".join(lines)).strip()


def _table_to_markdown(rows: list[list[str]]) -> str:
    cleaned = [[clean_text(c).replace("\n", " ") for c in row] for row in rows]
    cleaned = [r for r in cleaned if any(r)]
    if not cleaned:
        return ""
    cols = max(len(r) for r in cleaned)
    padded = [r + [""] * (cols - len(r)) for r in cleaned]
    lines = [" | ".join(padded[0])]
    if len(padded) > 1:
        lines.append(" | ".join(["---"] * cols))
        lines.extend(" | ".join(r) for r in padded[1:])
    return "\n".join(lines)


def _repeated_edge_lines(pages_dicts: list[dict], page_heights: list[float]) -> set[str]:
    if len(pages_dicts) < 3:
        return set()
    counts: Counter[str] = Counter()
    for p_dict, height in zip(pages_dicts, page_heights, strict=True):
        if height <= 0:
            continue
        seen: set[str] = set()
        for block in p_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                bbox = line.get("bbox", (0.0, 0.0, 0.0, 0.0))
                if float(bbox[1]) > height * 0.11 and float(bbox[3]) < height * 0.89:
                    continue
                txt = clean_text("".join(s.get("text", "") for s in line.get("spans", [])))
                if txt and len(txt) <= 120:
                    seen.add(txt)
        counts.update(seen)
    cutoff = max(3, int(len(pages_dicts) * 0.6))
    return {txt for txt, n in counts.items() if n >= cutoff}


def _extract_pdf(content: bytes, max_pdf_pages: int) -> tuple[list[LCDocument], int]:
    try:
        doc = pymupdf.open(stream=content, filetype="pdf")
    except Exception as exc:
        raise AppError(
            422, "CORRUPTED_DOCUMENT", "Unable to parse PDF; file appears corrupted."
        ) from exc
    try:
        if doc.is_encrypted:
            raise AppError(422, "ENCRYPTED_PDF_UNSUPPORTED", "Encrypted PDFs are not supported.")
        if doc.page_count == 0:
            raise AppError(422, "EMPTY_DOCUMENT", "Uploaded PDF contains zero pages.")
        if doc.page_count > max_pdf_pages:
            raise AppError(422, "PDF_PAGE_LIMIT_EXCEEDED", f"PDF exceeds {max_pdf_pages} pages.")

        pages_dicts, page_heights, image_pages, char_total = [], [], 0, 0
        for idx in range(doc.page_count):
            page = doc.load_page(idx)
            page_heights.append(float(page.rect.height))
            pages_dicts.append(page.get_text("dict"))
            char_total += len(clean_text(page.get_text("text")))
            if page.get_images(full=False):
                image_pages += 1

        if char_total == 0 and image_pages == 0:
            raise AppError(422, "EMPTY_DOCUMENT", "Uploaded PDF contains no extractable text.")
        if (char_total / doc.page_count) < 30 and image_pages > 0:
            raise AppError(
                422, "SCANNED_PDF_UNSUPPORTED", "Scanned/image-only PDFs are not supported."
            )

        boilerplate = _repeated_edge_lines(pages_dicts, page_heights)
        docs: list[LCDocument] = []
        for idx in range(doc.page_count):
            page = doc.load_page(idx)
            text = clean_text(page.get_text("text"))
            if boilerplate and text:
                text = "\n".join(
                    ln for ln in text.split("\n") if ln.strip() not in boilerplate
                ).strip()
            tables: list[str] = []
            try:
                for tbl in getattr(page.find_tables(), "tables", []):
                    md = _table_to_markdown([[str(c or "") for c in r] for r in tbl.extract()])
                    if md:
                        tables.append(md)
            except Exception:
                pass
            combined = (f"{text}\n\n" + "\n\n".join(tables) if tables else text).strip()
            if combined:
                docs.append(
                    LCDocument(
                        page_content=combined,
                        metadata={"page_number": idx + 1, "section_title": None},
                    )
                )
        if not docs:
            raise AppError(422, "EMPTY_DOCUMENT", "PDF contains no readable text after cleaning.")
        return docs, doc.page_count
    finally:
        doc.close()


def _extract_docx(content: bytes) -> tuple[list[LCDocument], int]:
    try:
        document = docx.Document(BytesIO(content))
    except (BadZipFile, PackageNotFoundError, ValueError) as exc:
        raise AppError(
            422, "CORRUPTED_DOCUMENT", "Unable to parse DOCX; file appears corrupted."
        ) from exc

    docs: list[LCDocument] = []
    section: str | None = None
    buf: list[str] = []

    def _flush() -> None:
        if buf:
            merged = clean_text("\n\n".join(buf))
            if merged:
                docs.append(
                    LCDocument(
                        page_content=merged,
                        metadata={"page_number": None, "section_title": section},
                    )
                )
            buf.clear()

    for item in document.iter_inner_content():
        if isinstance(item, Paragraph):
            text = clean_text(item.text)
            if not text:
                continue
            if item.style and (item.style.name or "").lower().startswith("heading"):
                _flush()
                section = text[:200]
            buf.append(text)
        elif isinstance(item, Table):
            md = _table_to_markdown([[c.text for c in r.cells] for r in item.rows])
            if md:
                buf.append(md)
    _flush()
    if not docs:
        raise AppError(422, "EMPTY_DOCUMENT", "Uploaded DOCX contains no extractable text.")
    return docs, 1


def _extract_txt(content: bytes) -> tuple[list[LCDocument], int]:
    if b"\x00" in content:
        raise AppError(422, "CORRUPTED_DOCUMENT", "TXT file contains binary null bytes.")
    try:
        cleaned = clean_text(content.decode("utf-8-sig"))
    except UnicodeDecodeError as exc:
        raise AppError(422, "UNSUPPORTED_ENCODING", "TXT file must be valid UTF-8.") from exc
    if not cleaned:
        raise AppError(422, "EMPTY_DOCUMENT", "Uploaded TXT file is empty.")
    return [
        LCDocument(page_content=cleaned, metadata={"page_number": None, "section_title": None})
    ], 1


def extract_and_split(
    content: bytes,
    file_type: FileType,
    *,
    chunk_size: int = 1200,
    chunk_overlap: int = 200,
    max_pdf_pages: int = 300,
) -> tuple[list[LCDocument], int]:
    """Extract PDF/DOCX/TXT into LangChain Documents and split via LangChain text splitter."""
    if file_type == FileType.PDF:
        docs, page_count = _extract_pdf(content, max_pdf_pages)
    elif file_type == FileType.DOCX:
        docs, page_count = _extract_docx(content)
    elif file_type == FileType.TXT:
        docs, page_count = _extract_txt(content)
    else:
        raise AppError(415, "UNSUPPORTED_FILE_TYPE", f"Unsupported file type: {file_type}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = [c for c in splitter.split_documents(docs) if c.page_content.strip()]
    for idx, chunk in enumerate(chunks):
        text = chunk.page_content.strip()
        chunk.page_content = text
        chunk.metadata["chunk_index"] = idx
        chunk.metadata["content_hash"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return chunks, page_count
