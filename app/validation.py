"""Pydantic validation schemas, runtime settings, enums, and validators."""

from datetime import datetime
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict


def _clean_email(value: str) -> str:
    cleaned = value.strip().lower()
    if "@" not in cleaned or "." not in cleaned.split("@", 1)[-1]:
        raise ValueError("Enter a valid email address.")
    return cleaned


CleanEmail = Annotated[str, AfterValidator(_clean_email)]
CleanOptStr = Annotated[
    str | None, AfterValidator(lambda v: v.strip() or None if v is not None else None)
]


class Settings(BaseSettings):
    """Typed environment settings."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "grounded-rag-assistant"
    app_version: str = "1.0.0"
    app_env: Literal["development", "test", "staging", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_to_file: bool = True
    log_file_path: str = "./logs/app.log"
    log_max_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    log_backup_count: int = Field(default=5, ge=1, le=30)
    api_prefix: str = "/api/v1"
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:8501", "http://127.0.0.1:8501"]
    )

    auth_secret_key: SecretStr = SecretStr("dev-only-hmac-secret-change-in-production")
    auth_token_ttl_minutes: int = Field(default=60 * 24, ge=5, le=60 * 24 * 30)
    admin_bootstrap_email: str = "admin@local.dev"
    admin_bootstrap_password: SecretStr = SecretStr("Admin@12345")
    dev_bootstrap_email: str = "dev@local.dev"
    dev_bootstrap_password: SecretStr = SecretStr("User@12345")
    dev_bootstrap_api_key: SecretStr = SecretStr("dev-local-rag-key")
    allow_dev_user_fallback: bool = False

    json_db_path: str = "./data/db.json"
    qdrant_url: str | None = None
    qdrant_api_key: SecretStr | None = None
    qdrant_local_path: str | None = "./data/qdrant_local"
    qdrant_collection_name: str = "document_chunks"
    qdrant_timeout_seconds: float = Field(default=10.0, gt=0)

    upload_dir: str = "./data/uploads"
    max_upload_bytes: int = Field(default=20 * 1024 * 1024, gt=0)
    max_pdf_pages: int = Field(default=300, gt=0)

    llm_provider: Literal["groq"] = "groq"
    llm_model: str = "openai/gpt-oss-20b"
    llm_fallback_models: list[str] = Field(
        default_factory=lambda: ["openai/gpt-oss-120b", "qwen/qwen3.8-27b"]
    )
    llm_fallback_base_url: str | None = None
    llm_fallback_api_key: SecretStr | None = None
    llm_fallback_provider_model: str | None = None
    llm_temperature: float = Field(default=0.1, ge=0.0, le=1.0)
    llm_max_tokens: int = Field(default=1024, ge=64, le=8192)
    llm_timeout_seconds: float = Field(default=30.0, gt=0)
    groq_api_key: SecretStr | None = None

    embedding_provider: Literal["sentence_transformers"] = "sentence_transformers"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dimension: int = Field(default=384, ge=64, le=3072)
    embedding_batch_size: int = Field(default=32, ge=1, le=256)

    chunk_size_chars: int = Field(default=1200, ge=250, le=8000)
    chunk_overlap_chars: int = Field(default=200, ge=0, le=2000)
    retrieval_top_k: int = Field(default=6, ge=1, le=20)
    min_similarity_score: float = Field(default=0.38, ge=0.0, le=1.0)
    max_history_turns: int = Field(default=4, ge=0, le=20)

    web_search_enabled: bool = True
    web_search_max_results: int = Field(default=5, ge=1, le=10)
    web_search_timeout_seconds: float = Field(default=8.0, gt=0)

    @property
    def upload_path(self) -> Path:
        return Path(self.upload_dir)

    @model_validator(mode="after")
    def validate_rules(self) -> "Settings":
        if self.chunk_overlap_chars >= self.chunk_size_chars:
            raise ValueError("chunk_overlap_chars must be less than chunk_size_chars.")
        if self.allow_dev_user_fallback and self.app_env != "development":
            raise ValueError("allow_dev_user_fallback is only permitted in development.")
        if self.app_env in {
            "staging",
            "production",
        } and self.auth_secret_key.get_secret_value().startswith("dev-only-"):
            raise ValueError("AUTH_SECRET_KEY must be set in staging/production.")
        if not self.qdrant_url and not self.qdrant_local_path:
            raise ValueError("Either qdrant_url or qdrant_local_path must be set.")
        if self.llm_fallback_base_url and not self.llm_fallback_provider_model:
            raise ValueError("llm_fallback_provider_model is required with llm_fallback_base_url.")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


class GroundedLLMOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    response_mode: Literal["grounded", "web_grounded", "hybrid_grounded", "chat", "abstained"]
    is_answerable: bool
    answer: str
    cited_chunk_ids: list[str]
    cited_web_ids: list[str]


class UserRole(StrEnum):
    ADMIN = "admin"
    USER = "user"


class DocumentStatus(StrEnum):
    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class FileType(StrEnum):
    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"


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


class RegisterRequest(BaseModel):
    email: CleanEmail = Field(min_length=5, max_length=255)
    password: str = Field(min_length=8, max_length=128)
    full_name: CleanOptStr = Field(default=None, max_length=120)


class LoginRequest(BaseModel):
    email: CleanEmail = Field(min_length=5, max_length=255)
    password: str = Field(min_length=1, max_length=128)


class UserPublicResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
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


class AdminSimRequest(BaseModel):
    action: Literal["remove_api", "restore_api", "stop_backend", "start_backend"]


class AdminRuntimeStatusResponse(BaseModel):
    api_configured: bool
    backend_stopped: bool
    last_event: str = ""


class DocumentUploadResponse(BaseModel):
    document_id: UUID
    filename: str
    file_type: FileType
    file_size_bytes: int = Field(gt=0)
    status: DocumentStatus
    created_at: datetime


class DocumentMetadataResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    document_id: UUID
    filename: str
    file_type: FileType
    file_size_bytes: int = Field(ge=0)
    status: DocumentStatus
    page_count: int | None = None
    chunk_count: int | None = None
    error_code: str | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime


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
    model_config = ConfigDict(from_attributes=True)
    document_id: UUID | None = None
    filename: str
    page_number: int | None = Field(default=None, ge=1)
    section_title: str | None = None
    chunk_index: int = Field(ge=0)
    score: float = Field(ge=0.0, le=1.0)
    excerpt: str = Field(max_length=500)


class CreateSessionRequest(BaseModel):
    title: CleanOptStr = Field(default=None, max_length=120)


class ChatSessionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    session_id: UUID
    title: str | None = None
    created_at: datetime
    updated_at: datetime


class ChatMessageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    message_id: UUID
    role: MessageRole
    content: str
    is_grounded: bool | None = None
    response_mode: ResponseMode | None = None
    model_used: str | None = None
    latency_ms: int | None = None
    citations: list[CitationSchema] = Field(default_factory=list)
    web_sources: list[WebSourceSchema] = Field(default_factory=list)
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
    def strip_question(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Question cannot be blank.")
        return cleaned

    @field_validator("document_ids")
    @classmethod
    def dedupe_document_ids(cls, v: list[UUID] | None) -> list[UUID] | None:
        return list(dict.fromkeys(v)) if v is not None else None


class AskQuestionResponse(BaseModel):
    session_id: UUID
    message_id: UUID
    answer: str
    is_grounded: bool
    response_mode: ResponseMode = ResponseMode.GROUNDED
    citations: list[CitationSchema]
    web_sources: list[WebSourceSchema] = Field(default_factory=list)
    verification_report: VerificationReportSchema | None = None
    model_used: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_ms: int = Field(ge=0)
    request_id: str | None = None
