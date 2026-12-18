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
user_email_ctx: ContextVar[str | None] = ContextVar("user_email", default=None)
request_log_ctx: ContextVar[dict[str, Any] | None] = ContextVar("request_log", default=None)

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


_AREA_LABELS = {
    "app.main": "System",
    "app.http": "Web Request",
    "app.data_manager": "Documents & Data",
    "app.rag": "AI & Search",
    "primp": "Web Search",
    "ddgs": "Web Search",
    "httpx": "Network",
    "httpx2": "Network",
    "huggingface_hub": "AI Models",
    "sentence_transformers": "Embeddings",
    "qdrant_client": "Vector Database",
    "groq": "AI Provider",
}

_STATUS_LABELS = {
    400: "Invalid Request",
    401: "Unauthorized (Sign-In Required)",
    403: "Forbidden (Permission Denied)",
    404: "Not Found",
    409: "Conflict (Already Exists or Busy)",
    413: "File Too Large",
    415: "Unsupported File Type",
    422: "Validation Error",
    500: "Internal Server Error",
    502: "AI or Database Service Error",
    503: "Service Unavailable",
    504: "Timed Out",
}


def _single_line(text: Any, limit: int = 0) -> str:
    cleaned = redact_secrets(re.sub(r"\s+", " ", str(text or "")).strip())
    if limit > 3 and len(cleaned) > limit:
        return f"{cleaned[: limit - 3].rstrip()}..."
    return cleaned


def log_event(
    log: logging.Logger,
    level: int,
    *,
    area: str,
    summary: str,
    details: dict[str, Any] | None = None,
    user_id: str | None = None,
    user_email: str | None = None,
    request_id: str | None = None,
    exc_info: Any = False,
    mark_handled: bool = True,
) -> None:
    """Emit a structured, plain-English log record understandable by non-technical readers."""
    clean_details = (
        {
            _single_line(k): _single_line(v)
            for k, v in details.items()
            if v is not None and str(v).strip() != ""
        }
        if details
        else {}
    )
    extra: dict[str, Any] = {
        "log_area": area,
        "log_summary": _single_line(summary),
        "log_details": clean_details,
    }
    if user_id:
        extra["log_user_id"] = user_id
    if user_email:
        extra["log_user_email"] = user_email
    if request_id:
        extra["log_request_id"] = request_id
    if mark_handled and (req_log := request_log_ctx.get()) is not None:
        req_log["handled"] = True
        if user_id:
            req_log["user_id"] = user_id
        if user_email:
            req_log["user_email"] = user_email
    log.log(level, _single_line(summary), extra=extra, exc_info=exc_info)


def format_human_log(record: logging.LogRecord) -> str:
    local_dt = datetime.fromtimestamp(record.created).astimezone()
    ts_label = local_dt.strftime("%Y-%m-%d %H:%M:%S %Z").strip()
    area = getattr(record, "log_area", None) or next(
        (label for prefix, label in _AREA_LABELS.items() if record.name.startswith(prefix)),
        record.name,
    )
    email = getattr(record, "log_user_email", None) or getattr(record, "user_email", None)
    uid = getattr(record, "log_user_id", None) or getattr(record, "user_id", None)
    rid = getattr(record, "log_request_id", None) or getattr(record, "request_id", None)

    if email and email != "-":
        who = f"User: {email}"
    elif uid and uid != "-":
        who = f"User ID: {uid}"
    else:
        who = "System"

    header = f"[{ts_label}] [{record.levelname}] [{area}] {who}"
    if rid and rid != "-":
        header += f" | Ref: {rid}"

    summary = _single_line(getattr(record, "log_summary", None) or record.getMessage())
    lines = [header, f"  Summary: {summary}"]

    details = getattr(record, "log_details", None)
    if isinstance(details, dict) and details:
        lines.append("  Details:")
        for key, val in details.items():
            if val is not None and str(val).strip() != "":
                lines.append(f"    - {_single_line(key)}: {_single_line(val)}")

    if record.exc_info:
        tb_text = redact_secrets(logging.Formatter().formatException(record.exc_info))
        tb_lines = [ln for ln in tb_text.splitlines() if ln.strip()]
        if tb_lines:
            lines.append("  Technical Error Details:")
            lines.extend(f"    {ln}" for ln in tb_lines)

    return "\n".join(lines) + "\n"


def configure_logging(
    log_level: str = "INFO",
    app_env: str = "development",
    *,
    log_to_file: bool = False,
    log_file_path: str | Path = "./logs/app.log",
    log_max_bytes: int = 10 * 1024 * 1024,
    log_backup_count: int = 5,
) -> None:
    _ = app_env

    def _filter(record: logging.LogRecord) -> bool:
        if not hasattr(record, "request_id"):
            record.request_id = request_id_ctx.get() or "-"
        if not hasattr(record, "user_id"):
            record.user_id = user_id_ctx.get() or "-"
        if not hasattr(record, "user_email"):
            record.user_email = user_email_ctx.get() or "-"
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg)
        if isinstance(record.args, tuple):
            record.args = tuple(redact_secrets(a) if isinstance(a, str) else a for a in record.args)
        return True

    root = logging.getLogger()
    root.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    root.handlers.clear()
    human_fmt: Any = SimpleNamespace(format=format_human_log)

    stream = logging.StreamHandler(sys.stdout)
    stream.addFilter(_filter)
    stream.setFormatter(human_fmt)
    root.addHandler(stream)

    if log_to_file:
        target = Path(log_file_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fh = RotatingFileHandler(
            target, maxBytes=log_max_bytes, backupCount=log_backup_count, encoding="utf-8"
        )
        orig_emit = fh.emit

        def _safe_emit(record: logging.LogRecord) -> None:
            try:
                cur = os.stat(fh.baseFilename)
                cur_id: tuple[int, int] | None = (cur.st_dev, cur.st_ino)
            except FileNotFoundError:
                cur_id = None
            open_stat = os.fstat(fh.stream.fileno()) if fh.stream else None
            open_id = (open_stat.st_dev, open_stat.st_ino) if open_stat else None
            if cur_id != open_id:
                if fh.stream:
                    fh.stream.close()
                    fh.stream = None  # type: ignore[assignment]
                fh.stream = fh._open()
            orig_emit(record)

        fh.emit = _safe_emit  # type: ignore[method-assign]
        fh.addFilter(_filter)
        fh.setFormatter(human_fmt)
        root.addHandler(fh)

    for noisy in (
        "httpx",
        "httpx2",
        "httpcore",
        "sentence_transformers",
        "primp",
        "rquest",
        "ddgs",
        "duckduckgo_search",
        "uvicorn.access",
        "qdrant_client",
        "groq",
    ):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)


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
        "backend_stopped": False,
        "api_removed": False,
        "_saved_groq_api_key": settings.groq_api_key,
    }


def get_deps(request: Request) -> dict[str, Any]:
    return cast(dict[str, Any], request.app.state.deps)


async def get_current_user(
    request: Request,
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
            raise AppError(401, "UNAUTHORIZED", "Your login session is invalid or has expired.")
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
        raise AppError(401, "UNAUTHORIZED", "You must sign in before performing this action.")
    user_id_ctx.set(user["user_id"])
    user_email_ctx.set(user["email"])
    request.state.user_id = user["user_id"]
    request.state.user_email = user["email"]
    if (req_log := request_log_ctx.get()) is not None:
        req_log["user_id"] = user["user_id"]
        req_log["user_email"] = user["email"]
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
        interrupted_docs: list[tuple[str, str, str | None]] = []
        async with db_transaction(active["db_path"]) as data:
            emails_by_uid = {u["user_id"]: u["email"] for u in data["users"]}
            for doc in data["documents"]:
                if doc["status"] in {DocumentStatus.PENDING.value, DocumentStatus.PROCESSING.value}:
                    doc.update(
                        status=DocumentStatus.FAILED.value,
                        error_code="WORKER_INTERRUPTED",
                        error_message="Server restarted before indexing completed.",
                        updated_at=now,
                    )
                    interrupted_docs.append(
                        (
                            str(doc.get("filename") or doc["document_id"]),
                            str(doc["document_id"]),
                            emails_by_uid.get(doc.get("user_id", "")),
                        )
                    )
        for fname, did, owner_email in interrupted_docs:
            log_event(
                logger,
                logging.WARNING,
                area="Document Indexing",
                user_email=owner_email,
                summary=(
                    f"Document '{fname}' was marked Failed because the server restarted before "
                    "indexing finished."
                ),
                details={
                    "Filename": fname,
                    "Document ID": did,
                    "Recovery Action": "Marked as FAILED so the user can re-upload if needed",
                },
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
        log_event(
            logger,
            logging.INFO,
            area="System",
            summary=f"Application started in {cfg.app_env} mode and is ready for requests.",
            details={
                "Vector Search Collection": cfg.qdrant_collection_name,
                "AI Chat Model": cfg.llm_model,
                "Web Search Enabled": "Yes" if cfg.web_search_enabled else "No",
                "Demo Accounts": (
                    f"{cfg.dev_bootstrap_email}, {cfg.admin_bootstrap_email}"
                    if cfg.app_env == "development"
                    else "Disabled"
                ),
            },
        )
        yield
        log_event(logger, logging.INFO, area="System", summary="Application shut down cleanly.")
        with contextlib.suppress(Exception):
            active["qdrant_client"].close()

    fastapi_app = FastAPI(
        title="Grounded RAG & LangGraph Assistant API", version=cfg.app_version, lifespan=lifespan
    )

    def _describe_route(method: str, path: str) -> str:
        if path.endswith("/ready"):
            return "System readiness check"
        if path.endswith("/auth/login"):
            return "Sign-in attempt"
        if path.endswith("/auth/register"):
            return "Account registration"
        if path.endswith("/documents/upload"):
            return "Document upload"
        if path.endswith("/chat/ask"):
            return "AI question request"
        if path.endswith("/chat/sessions"):
            return "Chat session request"
        if "/admin/" in path:
            return "Admin dashboard request"
        if "/documents/" in path:
            return "Document request"
        return f"{method} {path}"

    @fastapi_app.middleware("http")
    async def request_context(request: Request, call_next: Any) -> Response:
        req_id = request.headers.get("X-Request-ID", "").strip()
        if not re.match(r"^[A-Za-z0-9\-_]{8,64}$", req_id):
            req_id = uuid.uuid4().hex[:16]
        t1 = request_id_ctx.set(req_id)
        t2 = user_id_ctx.set(None)
        t3 = user_email_ctx.set(None)
        req_log: dict[str, Any] = {"user_id": None, "user_email": None, "handled": False}
        t4 = request_log_ctx.set(req_log)
        request.state.request_id = req_id
        started, status_code = time.perf_counter(), 500
        try:
            response: Response = await call_next(request)
            status_code = response.status_code
        finally:
            ms = int((time.perf_counter() - started) * 1000)
            path = request.url.path
            uid = req_log.get("user_id") or getattr(request.state, "user_id", None)
            uemail = req_log.get("user_email") or getattr(request.state, "user_email", None)
            handled = bool(req_log.get("handled") or getattr(request.state, "log_handled", False))
            err_code = req_log.get("error_code") or getattr(request.state, "error_code", None)
            err_msg = req_log.get("error_message") or getattr(request.state, "error_message", None)
            is_routine_get = (
                request.method == "GET"
                and status_code < 400
                and (
                    path.endswith(
                        (
                            "/health",
                            "/ready",
                            "/auth/me",
                            "/documents",
                            "/admin/users",
                            "/admin/logs",
                            "/runtime",
                        )
                    )
                    or path.startswith(
                        (
                            f"{cfg.api_prefix}/documents/",
                            f"{cfg.api_prefix}/chat/sessions/",
                            f"{cfg.api_prefix}/admin/logs/",
                        )
                    )
                )
            )
            is_browser_probe = status_code == 404 and path in {"/", "/favicon.ico"}
            is_expected_outage_poll = path.endswith("/ready") and err_code == "BACKEND_STOPPED"

            if (
                not handled
                and not is_routine_get
                and not is_browser_probe
                and not is_expected_outage_poll
            ):
                action_label = _describe_route(request.method, path)
                if status_code >= 400:
                    status_name = _STATUS_LABELS.get(status_code, f"HTTP {status_code}")
                    area = "Security / Access" if status_code in {401, 403} else (
                        "System Error" if status_code >= 500 else "Request Issue"
                    )
                    level = logging.ERROR if status_code >= 500 else logging.WARNING
                    reason = err_msg or "The request could not be completed."
                    log_event(
                        logging.getLogger("app.http"),
                        level,
                        area=area,
                        user_id=uid,
                        user_email=uemail,
                        request_id=req_id,
                        summary=f"{action_label} failed ({status_code} {status_name}): {reason}",
                        details={
                            "Action": action_label,
                            "Endpoint": f"{request.method} {path}",
                            "Outcome": f"Failed ({status_code} - {status_name})",
                            "Error Code": err_code,
                            "Reason": reason,
                            "Time Taken": f"{ms} ms",
                        },
                    )
                else:
                    log_event(
                        logging.getLogger("app.http"),
                        logging.INFO,
                        area="Web Request",
                        user_id=uid,
                        user_email=uemail,
                        request_id=req_id,
                        summary=f"{action_label} completed successfully ({ms} ms).",
                        details={
                            "Endpoint": f"{request.method} {path}",
                            "Status": str(status_code),
                            "Time Taken": f"{ms} ms",
                        },
                    )
            else:
                logging.getLogger("app.http").debug(
                    "%s %s -> %s (%d ms)", request.method, path, status_code, ms
                )
            request_id_ctx.reset(t1)
            user_id_ctx.reset(t2)
            user_email_ctx.reset(t3)
            request_log_ctx.reset(t4)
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
        req.state.error_code = exc.code
        req.state.error_message = exc.message
        if (req_log := request_log_ctx.get()) is not None:
            req_log["error_code"] = exc.code
            req_log["error_message"] = exc.message
        return _err_resp(req, exc.status_code, exc.code, exc.message)

    @fastapi_app.exception_handler(RequestValidationError)
    async def on_val_err(req: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(p) for p in first.get("loc", []))
        msg = f"{loc}: {first.get('msg', 'Invalid payload.')}" if loc else "Invalid payload."
        req.state.error_code = "REQUEST_VALIDATION_ERROR"
        req.state.error_message = msg
        if (req_log := request_log_ctx.get()) is not None:
            req_log["error_code"] = "REQUEST_VALIDATION_ERROR"
            req_log["error_message"] = msg
        return _err_resp(req, 422, "REQUEST_VALIDATION_ERROR", msg)

    @fastapi_app.exception_handler(Exception)
    async def on_unhandled(req: Request, exc: Exception) -> JSONResponse:
        req.state.error_code = "INTERNAL_SERVER_ERROR"
        req.state.error_message = f"Unexpected internal error ({type(exc).__name__})."
        req.state.log_handled = True
        log_event(
            logger,
            logging.ERROR,
            area="System Error",
            user_id=getattr(req.state, "user_id", None) or user_id_ctx.get(),
            user_email=getattr(req.state, "user_email", None) or user_email_ctx.get(),
            request_id=getattr(req.state, "request_id", None),
            summary=(
                f"Unexpected error during {_describe_route(req.method, req.url.path)}: "
                f"{type(exc).__name__}."
            ),
            details={
                "Endpoint": f"{req.method} {req.url.path}",
                "Error Type": type(exc).__name__,
                "Message": str(exc) or "No error message provided",
            },
            exc_info=True,
        )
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
