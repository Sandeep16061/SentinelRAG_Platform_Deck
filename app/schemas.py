"""Minimal Pydantic v2 request/response schemas and shared enums."""

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ErrorDetail(BaseModel):
    code: str
    message: str
    request_id: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str
    environment: str


class DependencyStatus(BaseModel):
    status: Literal["up", "down"]
    detail: str | None = None


class ReadinessResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    database: DependencyStatus
    qdrant: DependencyStatus


class UserRole(StrEnum):
    ADMIN = "admin"
    USER = "user"


def _normalize_email(value: str) -> str:
    cleaned = value.strip().lower()
    if "@" not in cleaned or "." not in cleaned.split("@", 1)[-1]:
        raise ValueError("Enter a valid email address.")
    return cleaned


class RegisterRequest(BaseModel):
    email: str = Field(min_length=5, max_length=255)
    password: str = Field(min_length=8, max_length=128)
    full_name: str | None = Field(default=None, max_length=120)

    @field_validator("email")
    @classmethod
    def clean_email(cls, value: str) -> str:
        return _normalize_email(value)

    @field_validator("full_name")
    @classmethod
    def clean_name(cls, value: str | None) -> str | None:
        return value.strip() or None if value is not None else None


class LoginRequest(BaseModel):
    email: str = Field(min_length=5, max_length=255)
    password: str = Field(min_length=1, max_length=128)

    @field_validator("email")
    @classmethod
    def clean_email(cls, value: str) -> str:
        return _normalize_email(value)


class UserPublicResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    user_id: UUID
    email: str
    full_name: str | None = None
    role: UserRole
    is_active: bool
    created_at: datetime


class AuthTokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int = Field(gt=0)
    user: UserPublicResponse


class AdminUserSummary(BaseModel):
    user_id: UUID
    email: str
    full_name: str | None = None
    role: UserRole
    is_active: bool
    document_count: int = Field(ge=0)
    session_count: int = Field(ge=0)
    created_at: datetime


class AdminUserListResponse(BaseModel):
    items: list[AdminUserSummary]
    total: int = Field(ge=0)


class LogEntrySummary(BaseModel):
    log_id: str
    source_file: str
    line_number: int = Field(ge=1)
    ts: str
    level: str
    logger: str
    request_id: str
    user_id: str
    user_email: str | None = None
    message: str
    extra_fields: dict[str, Any] = Field(default_factory=dict)


class AdminLogListResponse(BaseModel):
    items: list[LogEntrySummary]
    total: int = Field(ge=0)
    log_file: str
    level_counts: dict[str, int] = Field(default_factory=dict)


class AdminLogDetailResponse(BaseModel):
    entry: LogEntrySummary
    correlated_logs: list[LogEntrySummary] = Field(default_factory=list)
    raw_json: str


class DocumentStatus(StrEnum):
    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class JobStatus(StrEnum):
    QUEUED = "QUEUED"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class FileType(StrEnum):
    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"


class DocumentUploadResponse(BaseModel):
    document_id: UUID
    job_id: UUID
    filename: str
    file_type: FileType
    file_size_bytes: int = Field(gt=0)
    status: DocumentStatus
    created_at: datetime


class DocumentJobResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    job_id: UUID
    status: JobStatus
    stage: str
    attempt_count: int = Field(ge=1)
    error_code: str | None = None
    error_detail: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    created_at: datetime


class DocumentMetadataResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    document_id: UUID
    filename: str
    file_type: FileType
    file_size_bytes: int = Field(ge=0)
    status: DocumentStatus
    page_count: int | None = None
    chunk_count: int | None = None
    embedding_model: str | None = None
    embedding_dimension: int | None = None
    error_code: str | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime


class DocumentDetailResponse(DocumentMetadataResponse):
    latest_job: DocumentJobResponse | None = None


class DocumentListResponse(BaseModel):
    items: list[DocumentMetadataResponse]
    total: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)


class DocumentDeleteResponse(BaseModel):
    document_id: UUID
    deleted: bool
    vectors_deleted: bool
    file_deleted: bool


class MessageRole(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"


class ChatMode(StrEnum):
    HYBRID = "hybrid"
    STRICT_DOCS = "strict_docs"
    WEB_ONLY = "web_only"
    GENERAL_CHAT = "general_chat"


class ResponseMode(StrEnum):
    GROUNDED = "grounded"
    WEB_GROUNDED = "web_grounded"
    HYBRID_GROUNDED = "hybrid_grounded"
    CHAT = "chat"
    ABSTAINED = "abstained"


@dataclass(frozen=True)
class CitationCreateInput:
    """Internal citation record stored in SQL after verification."""

    document_id: UUID | None
    document_filename: str
    chunk_index: int
    page_number: int | None
    section_title: str | None
    similarity_score: float
    excerpt: str


class WebSourceSchema(BaseModel):
    title: str
    url: str
    snippet: str = Field(max_length=600)


class ClaimVerificationSchema(BaseModel):
    claim: str
    status: Literal["verified", "synthesis", "unverified"]
    best_source_ref: str | None = None
    best_source_label: str | None = None
    alignment_score: float = Field(ge=0.0, le=1.0)


class ConflictAlertSchema(BaseModel):
    topic_overlap: list[str] = Field(default_factory=list)
    source_a_ref: str
    source_b_ref: str
    detail: str


class VerificationReportSchema(BaseModel):
    grounding_score: float = Field(ge=0.0, le=1.0)
    verified_count: int = Field(ge=0)
    total_claims: int = Field(ge=0)
    claims: list[ClaimVerificationSchema] = Field(default_factory=list)
    conflicts: list[ConflictAlertSchema] = Field(default_factory=list)


class CitationSchema(BaseModel):
    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    document_id: UUID | None = None
    filename: str
    page_number: int | None = Field(default=None, ge=1)
    section_title: str | None = None
    chunk_index: int = Field(ge=0)
    score: float = Field(ge=0.0, le=1.0)
    excerpt: str = Field(max_length=500)


class CreateSessionRequest(BaseModel):
    title: str | None = Field(default=None, max_length=120)

    @field_validator("title")
    @classmethod
    def clean_title(cls, value: str | None) -> str | None:
        return value.strip() or None if value is not None else None


class ChatSessionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    session_id: UUID
    title: str | None = None
    created_at: datetime
    updated_at: datetime


class ChatMessageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    message_id: UUID
    role: MessageRole
    content: str
    is_grounded: bool | None = None
    response_mode: ResponseMode | None = None
    model_used: str | None = None
    latency_ms: int | None = None
    citations: list[CitationSchema] = Field(default_factory=list)
    web_sources: list[WebSourceSchema] = Field(default_factory=list)
    node_trace: list[str] = Field(default_factory=list)
    prediction_context: dict[str, Any] | None = None
    verification_report: VerificationReportSchema | None = None
    created_at: datetime


class ChatSessionDetailResponse(ChatSessionResponse):
    messages: list[ChatMessageResponse] = Field(default_factory=list)


class AskQuestionRequest(BaseModel):
    session_id: UUID | None = None
    question: str = Field(min_length=1, max_length=2000)
    document_ids: list[UUID] | None = Field(default=None, max_length=20)
    top_k: int = Field(default=6, ge=1, le=15)
    chat_mode: ChatMode = ChatMode.HYBRID
    enable_web_search: bool = True

    @field_validator("question")
    @classmethod
    def strip_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question must contain non-whitespace characters.")
        return cleaned

    @field_validator("document_ids")
    @classmethod
    def dedupe_document_ids(cls, value: list[UUID] | None) -> list[UUID] | None:
        return list(dict.fromkeys(value)) if value is not None else None


class AskQuestionResponse(BaseModel):
    session_id: UUID
    message_id: UUID
    answer: str
    is_grounded: bool
    response_mode: ResponseMode = ResponseMode.GROUNDED
    citations: list[CitationSchema]
    web_sources: list[WebSourceSchema] = Field(default_factory=list)
    node_trace: list[str] = Field(default_factory=list)
    prediction_context: dict[str, Any] | None = None
    verification_report: VerificationReportSchema | None = None
    model_used: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_ms: int = Field(ge=0)
    request_id: str | None = None
