"""FastAPI entrypoint: DI container, RBAC guards, REST routes, and app factory."""

import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated, Any, cast
from uuid import UUID

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from langchain_core.embeddings import Embeddings
from langchain_core.runnables import Runnable

from app.config import (
    AppError,
    RequestContextMiddleware,
    Settings,
    configure_logging,
    create_access_token,
    decode_access_token,
    get_settings,
    user_id_ctx,
)
from app.documents import LocalFileStorage, StorageBackend
from app.json_db import JsonDB
from app.rag_graph import DDGSWebSearch, RAGPipeline, WebSearchProvider, build_llm
from app.schemas import (
    AdminLogDetailResponse,
    AdminLogListResponse,
    AdminUserListResponse,
    AskQuestionRequest,
    AskQuestionResponse,
    AuthTokenResponse,
    ChatSessionDetailResponse,
    ChatSessionResponse,
    CreateSessionRequest,
    DependencyStatus,
    DocumentDeleteResponse,
    DocumentDetailResponse,
    DocumentListResponse,
    DocumentStatus,
    DocumentUploadResponse,
    ErrorDetail,
    ErrorResponse,
    HealthResponse,
    LoginRequest,
    ReadinessResponse,
    RegisterRequest,
    UserPublicResponse,
    UserRole,
)
from app.services import AdminService, AuthService, ChatService, DocumentService
from app.vector_db import VectorDB, build_embeddings

logger = logging.getLogger(__name__)
_bearer = HTTPBearer(auto_error=False)


@dataclass
class AppContainer:
    settings: Settings
    db: JsonDB
    storage: StorageBackend
    embeddings: Embeddings
    llm: Runnable
    vector_db: VectorDB
    rag_pipeline: RAGPipeline
    document_service: DocumentService
    chat_service: ChatService
    admin_service: AdminService


def build_app_container(
    settings: Settings,
    *,
    db: JsonDB | None = None,
    embeddings: Embeddings | None = None,
    llm: Runnable | None = None,
    web_search_provider: WebSearchProvider | None = None,
    vector_db: VectorDB | None = None,
    storage: StorageBackend | None = None,
) -> AppContainer:
    json_db = db or JsonDB(settings.json_db_path)
    file_storage = storage or LocalFileStorage(settings.upload_path)
    embed_model = embeddings or build_embeddings(settings)
    chat_llm = llm or build_llm(settings)
    web_search = web_search_provider or DDGSWebSearch(
        timeout_seconds=settings.web_search_timeout_seconds
    )
    qdrant = vector_db or VectorDB(settings, embed_model)
    rag_pipeline = RAGPipeline(
        settings=settings,
        embeddings=embed_model,
        vector_db=qdrant,
        llm=chat_llm,
        web_search_provider=web_search,
    )
    return AppContainer(
        settings=settings,
        db=json_db,
        storage=file_storage,
        embeddings=embed_model,
        llm=chat_llm,
        vector_db=qdrant,
        rag_pipeline=rag_pipeline,
        document_service=DocumentService(
            settings=settings, storage=file_storage, vector_db=qdrant, db=json_db
        ),
        chat_service=ChatService(settings=settings, rag_pipeline=rag_pipeline, db=json_db),
        admin_service=AdminService(settings=settings, db=json_db),
    )


def get_container(request: Request) -> AppContainer:
    return cast(AppContainer, request.app.state.container)


async def get_current_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    container: Annotated[AppContainer, Depends(get_container)],
) -> dict[str, Any]:
    user: dict[str, Any] | None = None
    if credentials is not None and credentials.credentials:
        raw_token = credentials.credentials.strip()
        payload = decode_access_token(
            raw_token, container.settings.auth_secret_key.get_secret_value()
        )
        if payload and "sub" in payload:
            try:
                user = await AuthService.get_by_id(container.db, UUID(str(payload["sub"])))
            except ValueError:
                user = None
        if user is None:
            user = await AuthService.get_by_api_key(container.db, raw_token)
        if user is None:
            raise AppError(401, "UNAUTHORIZED", "Invalid or expired credentials.")
    elif container.settings.app_env == "development" and container.settings.allow_dev_user_fallback:
        user = await AuthService.ensure_api_user(
            container.db,
            email=container.settings.dev_bootstrap_email,
            raw_api_key=container.settings.dev_bootstrap_api_key.get_secret_value(),
            password=container.settings.dev_bootstrap_password.get_secret_value(),
            full_name="Standard User",
            role=UserRole.USER,
        )
    else:
        raise AppError(401, "UNAUTHORIZED", "Missing Bearer authentication token.")
    user_id_ctx.set(user["user_id"])
    return user


async def require_admin(
    current_user: Annotated[dict[str, Any], Depends(get_current_user)],
) -> dict[str, Any]:
    if current_user["role"] != UserRole.ADMIN.value:
        raise AppError(403, "FORBIDDEN", "Administrator privileges required.")
    return current_user


async def require_standard_user(
    current_user: Annotated[dict[str, Any], Depends(get_current_user)],
) -> dict[str, Any]:
    if current_user["role"] != UserRole.USER.value:
        raise AppError(
            403, "FORBIDDEN", "Administrator accounts can only access logging endpoints."
        )
    return current_user


# ---------------------------------------------------------------------------
# Routes (/health, /ready, /auth, /admin, /documents, /chat)
# ---------------------------------------------------------------------------

system_router = APIRouter(tags=["System"])
auth_router = APIRouter(prefix="/auth", tags=["Authentication"])
admin_router = APIRouter(prefix="/admin", tags=["Admin"])
documents_router = APIRouter(prefix="/documents", tags=["Documents"])
chat_router = APIRouter(prefix="/chat", tags=["Chat"])


@system_router.get("/health", response_model=HealthResponse)
async def health_check(
    container: Annotated[AppContainer, Depends(get_container)],
) -> HealthResponse:
    return HealthResponse(
        status="ok", version=container.settings.app_version, environment=container.settings.app_env
    )


@system_router.get("/ready", response_model=ReadinessResponse)
async def readiness_check(
    response: Response, container: Annotated[AppContainer, Depends(get_container)]
) -> ReadinessResponse:
    db_ok, db_detail = await container.db.check_ready()
    db_status = DependencyStatus(status="up" if db_ok else "down", detail=db_detail)
    q_ok, q_detail = await container.vector_db.check_ready()
    q_status = DependencyStatus(status="up" if q_ok else "down", detail=q_detail)
    ready = db_status.status == "up" and q_status.status == "up"
    if not ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return ReadinessResponse(
        status="ready" if ready else "not_ready", database=db_status, qdrant=q_status
    )


def _token_response(user: dict[str, Any], container: AppContainer) -> AuthTokenResponse:
    token, expires_in = create_access_token(
        user_id=UUID(user["user_id"]),
        email=user["email"],
        role=user["role"],
        secret_key=container.settings.auth_secret_key.get_secret_value(),
        ttl_minutes=container.settings.auth_token_ttl_minutes,
    )
    return AuthTokenResponse(
        access_token=token, expires_in=expires_in, user=UserPublicResponse.model_validate(user)
    )


@auth_router.post(
    "/register", response_model=AuthTokenResponse, status_code=status.HTTP_201_CREATED
)
async def register_user(
    payload: RegisterRequest, container: Annotated[AppContainer, Depends(get_container)]
) -> AuthTokenResponse:
    user = await AuthService.register_user(
        container.db, email=payload.email, password=payload.password, full_name=payload.full_name
    )
    return _token_response(user, container)


@auth_router.post("/login", response_model=AuthTokenResponse)
async def login_user(
    payload: LoginRequest, container: Annotated[AppContainer, Depends(get_container)]
) -> AuthTokenResponse:
    user = await AuthService.authenticate_user(
        container.db, email=payload.email, password=payload.password
    )
    return _token_response(user, container)


@auth_router.get("/me", response_model=UserPublicResponse)
async def get_me(
    current_user: Annotated[dict[str, Any], Depends(get_current_user)],
) -> UserPublicResponse:
    return UserPublicResponse.model_validate(current_user)


@admin_router.get("/users", response_model=AdminUserListResponse)
async def list_all_users(
    _admin: Annotated[dict[str, Any], Depends(require_admin)],
    container: Annotated[AppContainer, Depends(get_container)],
) -> AdminUserListResponse:
    return await container.admin_service.list_users()


@admin_router.get("/logs", response_model=AdminLogListResponse)
async def list_system_logs(
    _admin: Annotated[dict[str, Any], Depends(require_admin)],
    container: Annotated[AppContainer, Depends(get_container)],
    level: Annotated[str | None, Query(max_length=16)] = None,
    user_id: Annotated[str | None, Query(max_length=64)] = None,
    request_id: Annotated[str | None, Query(max_length=64)] = None,
    search: Annotated[str | None, Query(max_length=120)] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> AdminLogListResponse:
    return await container.admin_service.list_logs(
        level=level,
        user_id=user_id,
        request_id=request_id,
        search=search,
        limit=limit,
        offset=offset,
    )


@admin_router.get("/logs/{log_id}", response_model=AdminLogDetailResponse)
async def get_individual_log(
    log_id: str,
    _admin: Annotated[dict[str, Any], Depends(require_admin)],
    container: Annotated[AppContainer, Depends(get_container)],
) -> AdminLogDetailResponse:
    return await container.admin_service.get_log_detail(log_id=log_id)


@documents_router.post(
    "/upload", response_model=DocumentUploadResponse, status_code=status.HTTP_202_ACCEPTED
)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: Annotated[UploadFile, File(...)],
    current_user: Annotated[dict[str, Any], Depends(require_standard_user)],
    container: Annotated[AppContainer, Depends(get_container)],
) -> DocumentUploadResponse:
    staged = await container.document_service.stage_upload(
        user_id=UUID(current_user["user_id"]), upload_file=file
    )
    background_tasks.add_task(
        container.document_service.process_document_job, staged.document_id, staged.job_id
    )
    return staged


@documents_router.get("", response_model=DocumentListResponse)
async def list_documents(
    current_user: Annotated[dict[str, Any], Depends(require_standard_user)],
    container: Annotated[AppContainer, Depends(get_container)],
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
    doc_status: Annotated[DocumentStatus | None, Query(alias="status")] = None,
) -> DocumentListResponse:
    return await container.document_service.list_documents(
        user_id=UUID(current_user["user_id"]), limit=limit, offset=offset, status=doc_status
    )


@documents_router.get("/{document_id}", response_model=DocumentDetailResponse)
async def get_document(
    document_id: UUID,
    current_user: Annotated[dict[str, Any], Depends(require_standard_user)],
    container: Annotated[AppContainer, Depends(get_container)],
) -> DocumentDetailResponse:
    return await container.document_service.get_document_detail(
        user_id=UUID(current_user["user_id"]), document_id=document_id
    )


@documents_router.delete("/{document_id}", response_model=DocumentDeleteResponse)
async def delete_document(
    document_id: UUID,
    current_user: Annotated[dict[str, Any], Depends(require_standard_user)],
    container: Annotated[AppContainer, Depends(get_container)],
) -> DocumentDeleteResponse:
    return await container.document_service.delete_document(
        user_id=UUID(current_user["user_id"]), document_id=document_id
    )


@chat_router.post(
    "/sessions", response_model=ChatSessionResponse, status_code=status.HTTP_201_CREATED
)
async def create_chat_session(
    payload: CreateSessionRequest,
    current_user: Annotated[dict[str, Any], Depends(require_standard_user)],
    container: Annotated[AppContainer, Depends(get_container)],
) -> ChatSessionResponse:
    return await container.chat_service.create_session(
        user_id=UUID(current_user["user_id"]), title=payload.title
    )


@chat_router.get("/sessions/{session_id}", response_model=ChatSessionDetailResponse)
async def get_chat_session(
    session_id: UUID,
    current_user: Annotated[dict[str, Any], Depends(require_standard_user)],
    container: Annotated[AppContainer, Depends(get_container)],
) -> ChatSessionDetailResponse:
    return await container.chat_service.get_session_detail(
        user_id=UUID(current_user["user_id"]), session_id=session_id
    )


@chat_router.post("/ask", response_model=AskQuestionResponse)
async def ask_question(
    request: Request,
    payload: AskQuestionRequest,
    current_user: Annotated[dict[str, Any], Depends(require_standard_user)],
    container: Annotated[AppContainer, Depends(get_container)],
) -> AskQuestionResponse:
    return await container.chat_service.ask_question(
        user_id=UUID(current_user["user_id"]),
        payload=payload,
        request_id=getattr(request.state, "request_id", None),
    )


def create_app(
    settings: Settings | None = None, *, container: AppContainer | None = None
) -> FastAPI:
    cfg = settings or (container.settings if container else get_settings())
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
        active = container or build_app_container(cfg)
        app_instance.state.container = active
        await active.vector_db.ensure_collection()
        await DocumentService.mark_stale_jobs_failed(active.db)
        if cfg.app_env == "development":
            await AuthService.bootstrap_dev_accounts(active.db, cfg)
        yield
        active.vector_db.close()

    app = FastAPI(
        title="Grounded RAG & LangGraph Assistant API", version=cfg.app_version, lifespan=lifespan
    )
    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
    )

    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        body = ErrorResponse(
            error=ErrorDetail(code=exc.code, message=exc.message, request_id=req_id)
        )
        return JSONResponse(status_code=exc.status_code, content=body.model_dump())

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(p) for p in first.get("loc", []))
        msg = (
            f"{loc}: {first.get('msg', 'Invalid request payload.')}"
            if loc
            else first.get("msg", "Invalid payload.")
        )
        body = ErrorResponse(
            error=ErrorDetail(code="REQUEST_VALIDATION_ERROR", message=msg, request_id=req_id)
        )
        return JSONResponse(status_code=422, content=body.model_dump())

    @app.exception_handler(Exception)
    async def handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        logger.exception("Unhandled error for %s %s", request.method, request.url.path)
        _ = exc
        body = ErrorResponse(
            error=ErrorDetail(
                code="INTERNAL_SERVER_ERROR",
                message="An unexpected internal error occurred.",
                request_id=req_id,
            )
        )
        return JSONResponse(status_code=500, content=body.model_dump())

    for router in (system_router, auth_router, admin_router, documents_router, chat_router):
        app.include_router(router, prefix=cfg.api_prefix)
    return app


app = create_app()
