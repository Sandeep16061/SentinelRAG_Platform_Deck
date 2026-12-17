"""Core infra: AppError, redacted logging, auth crypto, DI, and FastAPI app factory."""

import base64
import contextlib
import hashlib
import hmac
import json
import logging
import os
import re
import sys
import time
import uuid
from contextlib import asynccontextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Annotated, Any, cast
from uuid import UUID

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from langchain_core.runnables import Runnable
from qdrant_client import QdrantClient
from starlette.responses import Response

from app.validation import (
    AuthTokenResponse,
    DocumentStatus,
    ErrorDetail,
    ErrorResponse,
    Settings,
    UserPublicResponse,
    UserRole,
    get_settings,
)

if TYPE_CHECKING:
    from app.rag import WebSearchFn

logger = logging.getLogger(__name__)
_bearer = HTTPBearer(auto_error=False)
request_id_ctx: ContextVar[str | None] = ContextVar("request_id", default=None)
user_id_ctx: ContextVar[str | None] = ContextVar("user_id", default=None)

_SECRET_PATTERNS = (
    (re.compile(r"gsk_[A-Za-z0-9_\-]{12,}"), "[REDACTED_GROQ_KEY]"),
    (re.compile(r"sk-[A-Za-z0-9_\-]{12,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"AIza[0-9A-Za-z\-_]{16,}"), "[REDACTED_GEMINI_KEY]"),
    (re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE), r"\1[REDACTED_TOKEN]"),
    (re.compile(r"(postgresql(?:\+\w+)?://[^:]+:)[^@]+(@)"), r"\1[REDACTED_PASSWORD]\2"),
)


class AppError(Exception):
    """Unified error mapped to a JSON HTTP error response."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        self.status_code, self.code, self.message = status_code, code, message
        super().__init__(message)


# ---------------------------------------------------------------------------
# Redacted JSON Logging
# ---------------------------------------------------------------------------


def redact_secrets(text: str) -> str:
    for pattern, repl in _SECRET_PATTERNS:
        text = pattern.sub(repl, text)
    return text


def format_json_log(record: logging.LogRecord) -> str:
    payload: dict[str, Any] = {
        "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
        "level": record.levelname,
        "logger": record.name,
        "request_id": getattr(record, "request_id", "-"),
        "user_id": getattr(record, "user_id", "-"),
        "message": redact_secrets(record.getMessage()),
    }
    if record.exc_info:
        payload["exception"] = redact_secrets(logging.Formatter().formatException(record.exc_info))
    return json.dumps(payload, default=str)


def configure_logging(
    log_level: str = "INFO",
    app_env: str = "development",
    *,
    log_to_file: bool = False,
    log_file_path: str | Path = "./logs/app.log",
    log_max_bytes: int = 10 * 1024 * 1024,
    log_backup_count: int = 5,
) -> None:
    def _filter(record: logging.LogRecord) -> bool:
        record.request_id = request_id_ctx.get() or "-"
        record.user_id = user_id_ctx.get() or "-"
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg)
        if isinstance(record.args, tuple):
            record.args = tuple(redact_secrets(a) if isinstance(a, str) else a for a in record.args)
        return True

    root = logging.getLogger()
    root.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    root.handlers.clear()
    json_fmt: Any = SimpleNamespace(format=format_json_log)

    stream = logging.StreamHandler(sys.stdout)
    stream.addFilter(_filter)
    stream.setFormatter(
        json_fmt
        if app_env in {"staging", "production"}
        else logging.Formatter(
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
        fh.addFilter(_filter)
        fh.setFormatter(json_fmt)
        root.addHandler(fh)

    for noisy in ("httpx", "httpcore", "sentence_transformers", "uvicorn.access"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# Auth Crypto & Signed Bearer Tokens
# ---------------------------------------------------------------------------


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 100_000)
    return f"{salt.hex()}:{digest.hex()}"


def verify_password(password: str, stored_hash: str | None) -> bool:
    if not stored_hash or ":" not in stored_hash:
        return False
    try:
        salt_hex, expected_hex = stored_hash.split(":", 1)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt_hex), 100_000)
        return hmac.compare_digest(actual, bytes.fromhex(expected_hex))
    except ValueError:
        return False


def create_access_token(
    *, user_id: UUID, email: str, role: str, secret_key: str, ttl_minutes: int
) -> tuple[str, int]:
    expires_in = ttl_minutes * 60
    payload = {
        "sub": str(user_id),
        "email": email,
        "role": role,
        "exp": int(time.time()) + expires_in,
    }
    body = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode()
    sig = hmac.new(secret_key.encode(), body.encode(), hashlib.sha256).hexdigest()
    return f"{body}.{sig}", expires_in


def decode_access_token(token: str, secret_key: str) -> dict[str, Any] | None:
    if "." not in token:
        return None
    body, sig = token.rsplit(".", 1)
    expected = hmac.new(secret_key.encode(), body.encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, sig):
        return None
    try:
        payload = json.loads(base64.urlsafe_b64decode(body).decode())
    except Exception:
        return None
    if not isinstance(payload, dict) or int(payload.get("exp", 0)) <= int(time.time()):
        return None
    return payload


# ---------------------------------------------------------------------------
# Dependency Injection, Auth Guards & FastAPI App Factory
# ---------------------------------------------------------------------------


def build_app_deps(
    settings: Settings,
    *,
    embeddings: Any = None,
    llm: Runnable | None = None,
    web_search_fn: "WebSearchFn | None" = None,
    qdrant_client: QdrantClient | None = None,
) -> dict[str, Any]:
    from app.data_manager import read_db
    from app.rag import build_llm, build_rag_graph, create_qdrant_client, get_embeddings, search_web

    db_path = settings.json_db_path
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    _ = read_db  # ensure JSON DB module loaded
    embed_ref = embeddings if embeddings is not None else (lambda: get_embeddings(settings))
    chat_llm = llm or build_llm(settings)
    client = qdrant_client or create_qdrant_client(settings)
    graph = build_rag_graph(
        settings=settings,
        embeddings=embed_ref,
        qdrant_client=client,
        llm=chat_llm,
        web_search_fn=web_search_fn or search_web,
    )
    return {
        "settings": settings,
        "db_path": db_path,
        "embeddings": embed_ref,
        "llm": chat_llm,
        "qdrant_client": client,
        "rag_graph": graph,
    }


def get_deps(request: Request) -> dict[str, Any]:
    return cast(dict[str, Any], request.app.state.deps)


async def get_current_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    deps: Annotated[dict[str, Any], Depends(get_deps)],
) -> dict[str, Any]:
    from app.data_manager import ensure_api_user, find_user

    settings: Settings = deps["settings"]
    db_path: str = deps["db_path"]
    user: dict[str, Any] | None = None
    if credentials and credentials.credentials:
        token = credentials.credentials.strip()
        payload = decode_access_token(token, settings.auth_secret_key.get_secret_value())
        if payload and "sub" in payload:
            try:
                user = await find_user(db_path, user_id=UUID(str(payload["sub"])))
            except ValueError:
                user = None
        if user is None:
            user = await find_user(db_path, raw_api_key=token)
        if user is None:
            raise AppError(401, "UNAUTHORIZED", "Invalid or expired credentials.")
    elif settings.app_env == "development" and settings.allow_dev_user_fallback:
        user = await ensure_api_user(
            db_path,
            email=settings.dev_bootstrap_email,
            raw_api_key=settings.dev_bootstrap_api_key.get_secret_value(),
            password=settings.dev_bootstrap_password.get_secret_value(),
            full_name="Standard User",
            role=UserRole.USER,
        )
    else:
        raise AppError(401, "UNAUTHORIZED", "Missing Bearer authentication token.")
    user_id_ctx.set(user["user_id"])
    return user


def require_role(role: UserRole):
    """Dependency factory enforcing either ADMIN or USER access."""

    async def _guard(user: Annotated[dict[str, Any], Depends(get_current_user)]) -> dict[str, Any]:
        if user["role"] != role.value:
            msg = (
                "Administrator privileges required."
                if role == UserRole.ADMIN
                else "Administrator accounts can only access logging endpoints."
            )
            raise AppError(403, "FORBIDDEN", msg)
        return user

    return _guard


def token_response(user: dict[str, Any], settings: Settings) -> AuthTokenResponse:
    token, expires_in = create_access_token(
        user_id=UUID(user["user_id"]),
        email=user["email"],
        role=user["role"],
        secret_key=settings.auth_secret_key.get_secret_value(),
        ttl_minutes=settings.auth_token_ttl_minutes,
    )
    return AuthTokenResponse(
        access_token=token, expires_in=expires_in, user=UserPublicResponse.model_validate(user)
    )


def create_app(settings: Settings | None = None, *, deps: dict[str, Any] | None = None) -> FastAPI:
    from app.app import API_ROUTERS
    from app.data_manager import db_transaction, ensure_api_user
    from app.rag import ensure_collection

    cfg = settings or (deps["settings"] if deps else get_settings())
    configure_logging(
        log_level=cfg.log_level,
        app_env=cfg.app_env,
        log_to_file=cfg.log_to_file and cfg.app_env != "test",
        log_file_path=cfg.log_file_path,
        log_max_bytes=cfg.log_max_bytes,
        log_backup_count=cfg.log_backup_count,
    )

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        active = deps or build_app_deps(cfg)
        app_instance.state.deps = active
        await ensure_collection(active["qdrant_client"], cfg)
        now = datetime.now(UTC).isoformat()
        async with db_transaction(active["db_path"]) as data:
            for doc in data["documents"]:
                if doc["status"] in {DocumentStatus.PENDING.value, DocumentStatus.PROCESSING.value}:
                    doc.update(
                        status=DocumentStatus.FAILED.value,
                        error_code="WORKER_INTERRUPTED",
                        error_message="Server restarted before ingestion completed.",
                        updated_at=now,
                    )
        if cfg.app_env == "development":
            await ensure_api_user(
                active["db_path"],
                email=cfg.dev_bootstrap_email,
                raw_api_key=cfg.dev_bootstrap_api_key.get_secret_value(),
                password=cfg.dev_bootstrap_password.get_secret_value(),
                full_name="Standard User",
                role=UserRole.USER,
            )
            await ensure_api_user(
                active["db_path"],
                email=cfg.admin_bootstrap_email,
                password=cfg.admin_bootstrap_password.get_secret_value(),
                full_name="System Admin",
                role=UserRole.ADMIN,
            )
        yield
        with contextlib.suppress(Exception):
            active["qdrant_client"].close()

    fastapi_app = FastAPI(
        title="Grounded RAG & LangGraph Assistant API", version=cfg.app_version, lifespan=lifespan
    )

    @fastapi_app.middleware("http")
    async def request_context(request: Request, call_next: Any) -> Response:
        req_id = request.headers.get("X-Request-ID", "").strip()
        if not re.match(r"^[A-Za-z0-9\-_]{8,64}$", req_id):
            req_id = uuid.uuid4().hex[:16]
        t1, t2 = request_id_ctx.set(req_id), user_id_ctx.set(None)
        request.state.request_id = req_id
        started, status_code = time.perf_counter(), 500
        try:
            response: Response = await call_next(request)
            status_code = response.status_code
        finally:
            ms = int((time.perf_counter() - started) * 1000)
            logging.getLogger("app.http").info(
                "%s %s -> %s (%d ms)", request.method, request.url.path, status_code, ms
            )
            request_id_ctx.reset(t1)
            user_id_ctx.reset(t2)
        response.headers["X-Request-ID"] = req_id
        return response

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
    )

    def _err_resp(req: Request, status: int, code: str, msg: str) -> JSONResponse:
        rid = getattr(req.state, "request_id", None)
        body = ErrorResponse(error=ErrorDetail(code=code, message=msg, request_id=rid))
        return JSONResponse(status_code=status, content=body.model_dump())

    @fastapi_app.exception_handler(AppError)
    async def on_app_err(req: Request, exc: AppError) -> JSONResponse:
        return _err_resp(req, exc.status_code, exc.code, exc.message)

    @fastapi_app.exception_handler(RequestValidationError)
    async def on_val_err(req: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(p) for p in first.get("loc", []))
        msg = f"{loc}: {first.get('msg', 'Invalid payload.')}" if loc else "Invalid payload."
        return _err_resp(req, 422, "REQUEST_VALIDATION_ERROR", msg)

    @fastapi_app.exception_handler(Exception)
    async def on_unhandled(req: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error for %s %s", req.method, req.url.path)
        _ = exc
        return _err_resp(
            req, 500, "INTERNAL_SERVER_ERROR", "An unexpected internal error occurred."
        )

    for router in API_ROUTERS:
        fastapi_app.include_router(router, prefix=cfg.api_prefix)
    return fastapi_app


def __getattr__(name: str) -> Any:
    if name == "app":
        instance = create_app()
        globals()["app"] = instance
        return instance
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
