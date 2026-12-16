"""Application settings, single error type, redacted JSON logging, and auth helpers."""

import base64
import hashlib
import hmac
import json
import logging
import os
import re
import sys
import time
import uuid
from contextvars import ContextVar
from datetime import UTC, datetime
from functools import lru_cache
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response


class Settings(BaseSettings):
    """Typed configuration loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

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

    # Auth
    auth_secret_key: SecretStr = SecretStr("dev-only-hmac-secret-change-in-production")
    auth_token_ttl_minutes: int = Field(default=60 * 24, ge=5, le=60 * 24 * 30)
    admin_bootstrap_email: str = "admin@local.dev"
    admin_bootstrap_password: SecretStr = SecretStr("Admin@12345")
    dev_bootstrap_email: str = "dev@local.dev"
    dev_bootstrap_password: SecretStr = SecretStr("User@12345")
    dev_bootstrap_api_key: SecretStr = SecretStr("dev-local-rag-key")
    allow_dev_user_fallback: bool = False

    # JSON Data Store & Qdrant Vector DB
    json_db_path: str = "./data/db.json"
    qdrant_url: str | None = None
    qdrant_api_key: SecretStr | None = None
    qdrant_local_path: str | None = "./data/qdrant_local"
    qdrant_collection_name: str = "document_chunks"
    qdrant_timeout_seconds: float = Field(default=10.0, gt=0)

    # Upload & Document Extraction Limits
    upload_dir: str = "./data/uploads"
    max_upload_bytes: int = Field(default=20 * 1024 * 1024, gt=0)
    max_pdf_pages: int = Field(default=300, gt=0)

    # LangChain LLM & Embeddings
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

    # RAG & Semantic Search Tuning
    chunk_size_chars: int = Field(default=1200, ge=250, le=8000)
    chunk_overlap_chars: int = Field(default=200, ge=0, le=2000)
    retrieval_top_k: int = Field(default=6, ge=1, le=20)
    min_similarity_score: float = Field(default=0.38, ge=0.0, le=1.0)
    max_history_turns: int = Field(default=4, ge=0, le=20)

    # Web Search
    web_search_enabled: bool = True
    web_search_max_results: int = Field(default=5, ge=1, le=10)
    web_search_timeout_seconds: float = Field(default=8.0, gt=0)

    @property
    def upload_path(self) -> Path:
        return Path(self.upload_dir)

    @model_validator(mode="after")
    def validate_rules(self) -> "Settings":
        if self.chunk_overlap_chars >= self.chunk_size_chars:
            raise ValueError("chunk_overlap_chars must be strictly less than chunk_size_chars.")
        if self.allow_dev_user_fallback and self.app_env != "development":
            raise ValueError("allow_dev_user_fallback is only permitted in development.")
        if self.app_env in {
            "staging",
            "production",
        } and self.auth_secret_key.get_secret_value().startswith("dev-only-"):
            raise ValueError("AUTH_SECRET_KEY must be set in staging/production.")
        if not self.qdrant_url and not self.qdrant_local_path:
            raise ValueError("Either qdrant_url or qdrant_local_path must be configured.")
        if self.llm_fallback_base_url and not self.llm_fallback_provider_model:
            raise ValueError("llm_fallback_provider_model is required with llm_fallback_base_url.")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def clear_settings_cache() -> None:
    get_settings.cache_clear()


class AppError(Exception):
    """Unified application error mapped directly to a JSON HTTP error response."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        self.status_code = status_code
        self.code = code
        self.message = message
        super().__init__(message)


# ---------------------------------------------------------------------------
# Redacted Structured Logging & Request Correlation
# ---------------------------------------------------------------------------

request_id_ctx: ContextVar[str | None] = ContextVar("request_id", default=None)
user_id_ctx: ContextVar[str | None] = ContextVar("user_id", default=None)

_SAFE_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9\-_]{8,64}$")
_SECRET_PATTERNS = (
    (re.compile(r"gsk_[A-Za-z0-9_\-]{12,}"), "[REDACTED_GROQ_KEY]"),
    (re.compile(r"sk-[A-Za-z0-9_\-]{12,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"AIza[0-9A-Za-z\-_]{16,}"), "[REDACTED_GEMINI_KEY]"),
    (re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE), r"\1[REDACTED_TOKEN]"),
    (re.compile(r"(postgresql(?:\+\w+)?://[^:]+:)[^@]+(@)"), r"\1[REDACTED_PASSWORD]\2"),
)


def redact_secrets(text: str) -> str:
    """Scrub API keys, bearer tokens, and DB passwords before logging."""
    for pattern, replacement in _SECRET_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


class _ContextRedactionFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_ctx.get() or "-"
        record.user_id = user_id_ctx.get() or "-"
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg)
        if isinstance(record.args, tuple):
            record.args = tuple(redact_secrets(a) if isinstance(a, str) else a for a in record.args)
        return True


class JsonLogFormatter(logging.Formatter):
    """Emit compact structured JSON log lines for the admin log explorer."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", "-"),
            "user_id": getattr(record, "user_id", "-"),
            "message": redact_secrets(record.getMessage()),
        }
        if record.exc_info:
            payload["exception"] = redact_secrets(self.formatException(record.exc_info))
        return json.dumps(payload, default=str)


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Attach correlation request_id, measure latency, and emit HTTP access logs."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        incoming = request.headers.get("X-Request-ID", "").strip()
        request_id = incoming if _SAFE_REQUEST_ID_RE.match(incoming) else uuid.uuid4().hex[:16]
        req_token = request_id_ctx.set(request_id)
        user_token = user_id_ctx.set(None)
        request.state.request_id = request_id
        started = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
        finally:
            ms = int((time.perf_counter() - started) * 1000)
            logging.getLogger("app.http").info(
                "%s %s -> %s (%d ms)", request.method, request.url.path, status_code, ms
            )
            request_id_ctx.reset(req_token)
            user_id_ctx.reset(user_token)
        response.headers["X-Request-ID"] = request_id
        return response


def configure_logging(
    log_level: str = "INFO",
    app_env: str = "development",
    *,
    log_to_file: bool = False,
    log_file_path: str | Path = "./logs/app.log",
    log_max_bytes: int = 10 * 1024 * 1024,
    log_backup_count: int = 5,
) -> None:
    """Configure console and optional rotating JSON file loggers."""
    root = logging.getLogger()
    root.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    root.handlers.clear()
    redaction = _ContextRedactionFilter()

    stream = logging.StreamHandler(sys.stdout)
    stream.addFilter(redaction)
    if app_env in {"staging", "production"}:
        stream.setFormatter(JsonLogFormatter())
    else:
        stream.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(levelname)-8s | req=%(request_id)s | %(name)s | %(message)s"
            )
        )
    root.addHandler(stream)

    if log_to_file:
        target = Path(log_file_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fh = RotatingFileHandler(
            target, maxBytes=log_max_bytes, backupCount=log_backup_count, encoding="utf-8"
        )
        fh.addFilter(redaction)
        fh.setFormatter(JsonLogFormatter())
        root.addHandler(fh)

    for noisy in ("httpx", "httpcore", "sentence_transformers", "uvicorn.access"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# Password Hashing & Signed Bearer Tokens
# ---------------------------------------------------------------------------

_PBKDF2_ITERATIONS = 200_000


def hash_api_key(raw_api_key: str) -> str:
    return hashlib.sha256(raw_api_key.encode("utf-8")).hexdigest()


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str | None) -> bool:
    if not stored_hash:
        return False
    parts = stored_hash.split("$")
    if len(parts) != 4 or parts[0] != "pbkdf2_sha256":
        return False
    try:
        actual = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), bytes.fromhex(parts[2]), int(parts[1])
        )
        return hmac.compare_digest(actual, bytes.fromhex(parts[3]))
    except ValueError:
        return False


def _b64_enc(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64_dec(encoded: str) -> bytes:
    return base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))


def create_access_token(
    *, user_id: uuid.UUID, email: str, role: str, secret_key: str, ttl_minutes: int
) -> tuple[str, int]:
    """Create compact HMAC-SHA256 signed bearer token (`v1.<payload>.<sig>`)."""
    expires_in = ttl_minutes * 60
    payload = {
        "sub": str(user_id),
        "email": email,
        "role": role,
        "exp": int(time.time()) + expires_in,
    }
    body = _b64_enc(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    sig = hmac.new(
        secret_key.encode("utf-8"), f"v1.{body}".encode("ascii"), hashlib.sha256
    ).digest()
    return f"v1.{body}.{_b64_enc(sig)}", expires_in


def decode_access_token(token: str, secret_key: str) -> dict[str, Any] | None:
    """Verify signature and expiry on a `v1.<payload>.<sig>` token."""
    parts = token.split(".")
    if len(parts) != 3 or parts[0] != "v1":
        return None
    expected = hmac.new(
        secret_key.encode("utf-8"), f"v1.{parts[1]}".encode("ascii"), hashlib.sha256
    ).digest()
    try:
        if not hmac.compare_digest(expected, _b64_dec(parts[2])):
            return None
        payload = json.loads(_b64_dec(parts[1]).decode("utf-8"))
    except Exception:
        return None
    if not isinstance(payload, dict) or int(payload.get("exp", 0)) <= int(time.time()):
        return None
    return payload
