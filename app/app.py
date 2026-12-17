"""REST API routes only."""

from typing import Annotated, Any, cast
from uuid import UUID

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)

from app.data_manager import (
    ask_question,
    check_db_ready,
    delete_document,
    get_documents,
    get_logs,
    list_users,
    manage_admin_runtime,
    manage_session,
    process_document_job,
    register_or_login,
    stage_upload,
)
from app.main import get_current_user, get_deps, require_role, token_response
from app.rag import check_qdrant_ready
from app.validation import (
    AdminLogDetailResponse,
    AdminLogListResponse,
    AdminRuntimeStatusResponse,
    AdminSimRequest,
    AdminUserListResponse,
    AskQuestionRequest,
    AskQuestionResponse,
    AuthTokenResponse,
    ChatSessionDetailResponse,
    ChatSessionResponse,
    CreateSessionRequest,
    DependencyStatus,
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentMetadataResponse,
    DocumentStatus,
    DocumentUploadResponse,
    HealthResponse,
    LoginRequest,
    ReadinessResponse,
    RegisterRequest,
    Settings,
    UserPublicResponse,
    UserRole,
)

system_router = APIRouter(tags=["System"])
auth_router = APIRouter(prefix="/auth", tags=["Authentication"])
admin_router = APIRouter(prefix="/admin", tags=["Admin"])
documents_router = APIRouter(prefix="/documents", tags=["Documents"])
chat_router = APIRouter(prefix="/chat", tags=["Chat"])

_admin_only = require_role(UserRole.ADMIN)
_user_only = require_role(UserRole.USER)


@system_router.get("/health", response_model=HealthResponse)
async def health_check(deps: Annotated[dict[str, Any], Depends(get_deps)]) -> HealthResponse:
    s: Settings = deps["settings"]
    return HealthResponse(status="ok", version=s.app_version, environment=s.app_env)


@system_router.get("/ready", response_model=ReadinessResponse)
async def readiness_check(
    request: Request, response: Response, deps: Annotated[dict[str, Any], Depends(get_deps)]
) -> ReadinessResponse:
    if deps.get("backend_stopped"):
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        request.state.error_code = "BACKEND_STOPPED"
        request.state.error_message = (
            "Backend service was stopped by administrator (simulated outage)."
        )
        return ReadinessResponse(
            status="not_ready",
            database=DependencyStatus(status="down", detail="Stopped by administrator"),
            qdrant=DependencyStatus(status="down", detail="Stopped by administrator"),
        )
    s: Settings = deps["settings"]
    db_ok, db_det = await check_db_ready(deps["db_path"])
    q_ok, q_det = await check_qdrant_ready(deps["qdrant_client"], s.qdrant_collection_name)
    ready = db_ok and q_ok
    if not ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return ReadinessResponse(
        status="ready" if ready else "not_ready",
        database=DependencyStatus(status="up" if db_ok else "down", detail=db_det),
        qdrant=DependencyStatus(status="up" if q_ok else "down", detail=q_det),
    )


@auth_router.post(
    "/register", response_model=AuthTokenResponse, status_code=status.HTTP_201_CREATED
)
async def register_user_route(
    payload: RegisterRequest, deps: Annotated[dict[str, Any], Depends(get_deps)]
) -> AuthTokenResponse:
    user = await register_or_login(
        deps["db_path"],
        email=payload.email,
        password=payload.password,
        full_name=payload.full_name,
        register=True,
    )
    return token_response(user, deps["settings"])


@auth_router.post("/login", response_model=AuthTokenResponse)
async def login_user_route(
    payload: LoginRequest, deps: Annotated[dict[str, Any], Depends(get_deps)]
) -> AuthTokenResponse:
    user = await register_or_login(
        deps["db_path"], email=payload.email, password=payload.password, register=False
    )
    return token_response(user, deps["settings"])


@auth_router.get("/me", response_model=UserPublicResponse)
async def get_me(user: Annotated[dict[str, Any], Depends(get_current_user)]) -> UserPublicResponse:
    return UserPublicResponse.model_validate(user)


@admin_router.get("/users", response_model=AdminUserListResponse)
async def list_all_users(
    _admin: Annotated[dict[str, Any], Depends(_admin_only)],
    deps: Annotated[dict[str, Any], Depends(get_deps)],
) -> AdminUserListResponse:
    return await list_users(deps["db_path"])


@admin_router.get("/logs", response_model=AdminLogListResponse)
async def list_system_logs(
    _admin: Annotated[dict[str, Any], Depends(_admin_only)],
    deps: Annotated[dict[str, Any], Depends(get_deps)],
    level: Annotated[str | None, Query(max_length=16)] = None,
    user_id: Annotated[str | None, Query(max_length=64)] = None,
    request_id: Annotated[str | None, Query(max_length=64)] = None,
    search: Annotated[str | None, Query(max_length=120)] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> AdminLogListResponse:
    return cast(
        AdminLogListResponse,
        await get_logs(
            deps["settings"],
            deps["db_path"],
            level=level,
            user_id=user_id,
            request_id=request_id,
            search=search,
            limit=limit,
            offset=offset,
        ),
    )


@admin_router.get("/logs/{log_id}", response_model=AdminLogDetailResponse)
async def get_individual_log(
    log_id: str,
    _admin: Annotated[dict[str, Any], Depends(_admin_only)],
    deps: Annotated[dict[str, Any], Depends(get_deps)],
) -> AdminLogDetailResponse:
    return cast(
        AdminLogDetailResponse,
        await get_logs(deps["settings"], deps["db_path"], log_id=log_id),
    )


@system_router.get("/runtime", response_model=AdminRuntimeStatusResponse)
async def get_runtime_status_route(
    _user: Annotated[dict[str, Any], Depends(get_current_user)],
    deps: Annotated[dict[str, Any], Depends(get_deps)],
) -> AdminRuntimeStatusResponse:
    return await manage_admin_runtime(deps)


@system_router.post("/runtime", response_model=AdminRuntimeStatusResponse)
async def simulate_admin_action_route(
    payload: AdminSimRequest,
    user: Annotated[dict[str, Any], Depends(get_current_user)],
    deps: Annotated[dict[str, Any], Depends(get_deps)],
) -> AdminRuntimeStatusResponse:
    return await manage_admin_runtime(
        deps, action=payload.action, actor_email=str(user.get("email") or "user")
    )


@documents_router.post(
    "/upload", response_model=DocumentUploadResponse, status_code=status.HTTP_202_ACCEPTED
)
async def upload_document_route(
    request: Request,
    background_tasks: BackgroundTasks,
    file: Annotated[UploadFile, File(...)],
    user: Annotated[dict[str, Any], Depends(_user_only)],
    deps: Annotated[dict[str, Any], Depends(get_deps)],
) -> DocumentUploadResponse:
    staged = await stage_upload(deps, user_id=UUID(user["user_id"]), upload_file=file)
    background_tasks.add_task(
        process_document_job,
        deps,
        staged.document_id,
        request_id=getattr(request.state, "request_id", None),
    )
    return staged


@documents_router.get("", response_model=DocumentListResponse)
async def list_documents_route(
    user: Annotated[dict[str, Any], Depends(_user_only)],
    deps: Annotated[dict[str, Any], Depends(get_deps)],
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
    doc_status: Annotated[DocumentStatus | None, Query(alias="status")] = None,
) -> DocumentListResponse:
    return cast(
        DocumentListResponse,
        await get_documents(
            deps["db_path"],
            user_id=UUID(user["user_id"]),
            limit=limit,
            offset=offset,
            status=doc_status,
        ),
    )


@documents_router.get("/{document_id}", response_model=DocumentMetadataResponse)
async def get_document_route(
    document_id: UUID,
    user: Annotated[dict[str, Any], Depends(_user_only)],
    deps: Annotated[dict[str, Any], Depends(get_deps)],
) -> DocumentMetadataResponse:
    return cast(
        DocumentMetadataResponse,
        await get_documents(
            deps["db_path"], user_id=UUID(user["user_id"]), document_id=document_id
        ),
    )


@documents_router.delete("/{document_id}", response_model=DocumentDeleteResponse)
async def delete_document_route(
    document_id: UUID,
    user: Annotated[dict[str, Any], Depends(_user_only)],
    deps: Annotated[dict[str, Any], Depends(get_deps)],
) -> DocumentDeleteResponse:
    return await delete_document(deps, user_id=UUID(user["user_id"]), document_id=document_id)


@chat_router.post(
    "/sessions", response_model=ChatSessionResponse, status_code=status.HTTP_201_CREATED
)
async def create_chat_session_route(
    payload: CreateSessionRequest,
    user: Annotated[dict[str, Any], Depends(_user_only)],
    deps: Annotated[dict[str, Any], Depends(get_deps)],
) -> ChatSessionResponse:
    return cast(
        ChatSessionResponse,
        await manage_session(deps["db_path"], user_id=UUID(user["user_id"]), title=payload.title),
    )


@chat_router.get("/sessions/{session_id}", response_model=ChatSessionDetailResponse)
async def get_chat_session_route(
    session_id: UUID,
    user: Annotated[dict[str, Any], Depends(_user_only)],
    deps: Annotated[dict[str, Any], Depends(get_deps)],
) -> ChatSessionDetailResponse:
    return cast(
        ChatSessionDetailResponse,
        await manage_session(deps["db_path"], user_id=UUID(user["user_id"]), session_id=session_id),
    )


@chat_router.post("/ask", response_model=AskQuestionResponse)
async def ask_question_route(
    request: Request,
    payload: AskQuestionRequest,
    user: Annotated[dict[str, Any], Depends(_user_only)],
    deps: Annotated[dict[str, Any], Depends(get_deps)],
) -> AskQuestionResponse:
    return await ask_question(
        deps,
        user_id=UUID(user["user_id"]),
        payload=payload,
        request_id=getattr(request.state, "request_id", None),
    )


API_ROUTERS = (system_router, auth_router, admin_router, documents_router, chat_router)
