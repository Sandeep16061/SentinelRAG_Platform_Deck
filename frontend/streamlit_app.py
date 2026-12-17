"""Streamlit UI with Login/Signup, Minimized RAG Chat, and Admin Logs Explorer."""

import html
import os
import time
from typing import Any

import httpx
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")
API_PREFIX = os.getenv("API_PREFIX", "/api/v1")


def _api_url(path: str) -> str:
    return f"{API_BASE_URL}{API_PREFIX}{path}"


def _http_client(timeout: float = 10.0) -> httpx.Client:
    return httpx.Client(timeout=timeout, trust_env=False)


def _headers() -> dict[str, str]:
    token = st.session_state.get("access_token")
    return {"Authorization": f"Bearer {token}"} if token else {}


def _extract_error(resp: httpx.Response) -> str:
    try:
        err = resp.json().get("error", {})
        if err:
            return f"[{err.get('code', resp.status_code)}] {err.get('message', resp.text)}"
    except Exception:
        pass
    return f"HTTP {resp.status_code}: {resp.text[:250]}"


# ---------------------------------------------------------------------------
# API Helpers
# ---------------------------------------------------------------------------


def _request(
    method: str, path: str, *, timeout: float = 10.0, auth: bool = True, **kwargs: Any
) -> Any:
    if auth:
        kwargs.setdefault("headers", _headers())
    with _http_client(timeout=timeout) as client:
        resp = client.request(method, _api_url(path), **kwargs)
        if resp.status_code >= 400:
            raise RuntimeError(_extract_error(resp))
        return resp.json()


def fetch_health() -> tuple[bool, dict[str, Any]]:
    try:
        with _http_client(timeout=5.0) as client:
            resp = client.get(_api_url("/ready"))
            return resp.status_code == 200, resp.json()
    except Exception as exc:
        return False, {"detail": str(exc)}


def api_login(email: str, password: str) -> dict[str, Any]:
    return _request(
        "POST", "/auth/login", auth=False, json={"email": email, "password": password}
    )


def api_register(email: str, password: str, full_name: str | None) -> dict[str, Any]:
    return _request(
        "POST",
        "/auth/register",
        auth=False,
        json={"email": email, "password": password, "full_name": full_name or None},
    )


def fetch_documents() -> list[dict[str, Any]]:
    return list(_request("GET", "/documents", params={"limit": 100}).get("items", []))


def upload_document(file_name: str, file_bytes: bytes, content_type: str) -> dict[str, Any]:
    return _request(
        "POST",
        "/documents/upload",
        timeout=30.0,
        files={"file": (file_name, file_bytes, content_type or "application/octet-stream")},
    )


def poll_document_until_done(document_id: str, timeout_s: float = 45.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        data = _request("GET", f"/documents/{document_id}")
        if data.get("status") in {"COMPLETED", "FAILED"}:
            return data
        time.sleep(0.8)
    raise TimeoutError("Document processing timed out while polling status.")


def delete_document(document_id: str) -> None:
    _request("DELETE", f"/documents/{document_id}", timeout=15.0)


def create_session(title: str | None = None) -> dict[str, Any]:
    return _request("POST", "/chat/sessions", json={"title": title})


def fetch_session(session_id: str) -> dict[str, Any]:
    return _request("GET", f"/chat/sessions/{session_id}")


def ask_question(
    question: str,
    session_id: str | None,
    document_ids: list[str] | None,
    top_k: int,
    chat_mode: str,
    enable_web_search: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "question": question,
        "top_k": top_k,
        "chat_mode": chat_mode,
        "enable_web_search": enable_web_search,
    }
    if session_id:
        payload["session_id"] = session_id
    if document_ids:
        payload["document_ids"] = document_ids
    return _request("POST", "/chat/ask", timeout=60.0, json=payload)


def fetch_admin_users() -> dict[str, Any]:
    return _request("GET", "/admin/users")


def fetch_admin_logs(
    *,
    level: str | None = None,
    user_id: str | None = None,
    request_id: str | None = None,
    search: str | None = None,
    limit: int = 100,
) -> dict[str, Any]:
    params: dict[str, Any] = {"limit": limit}
    if level and level != "ALL":
        params["level"] = level
    if user_id:
        params["user_id"] = user_id
    if request_id:
        params["request_id"] = request_id
    if search:
        params["search"] = search
    return _request("GET", "/admin/logs", params=params)


def fetch_individual_log(log_id: str) -> dict[str, Any]:
    return _request("GET", f"/admin/logs/{log_id}")


def fetch_runtime_status() -> dict[str, Any]:
    return _request("GET", "/runtime")


def run_admin_simulation(action: str) -> dict[str, Any]:
    return _request("POST", "/runtime", json={"action": action})


_LEVEL_STYLES: dict[str, tuple[str, str, str]] = {
    "CRITICAL": ("#9f1239", "#fff1f2", "#fb7185"),
    "ERROR": ("#dc2626", "#ffffff", "#fca5a5"),
    "WARNING": ("#d97706", "#ffffff", "#fcd34d"),
    "INFO": ("#0284c7", "#ffffff", "#7dd3fc"),
    "DEBUG": ("#475569", "#f8fafc", "#94a3b8"),
}


def _level_badge(level: str, label: str | None = None) -> str:
    lvl = level.upper()
    bg, fg, border = _LEVEL_STYLES.get(lvl, ("#475569", "#f8fafc", "#94a3b8"))
    text = html.escape(label or lvl)
    return (
        f'<span style="display:inline-block;padding:2px 9px;border-radius:999px;'
        f"background:{bg};color:{fg};border:1px solid {border};"
        f'font-size:0.78rem;font-weight:700;letter-spacing:0.03em;">{text}</span>'
    )


# ---------------------------------------------------------------------------
# Auth & Navigation Pages
# ---------------------------------------------------------------------------


def _store_auth(auth_payload: dict[str, Any]) -> None:
    st.session_state["access_token"] = auth_payload["access_token"]
    st.session_state["current_user"] = auth_payload["user"]
    st.session_state["session_id"] = None


def render_login_page() -> None:
    _, center, _ = st.columns([1, 1.6, 1])
    with center:
        st.title("Grounded RAG Assistant")
        st.caption(
            "Sign in or create an account to access isolated document Q&A, "
            "LangGraph web synthesis, or Administrator log auditing."
        )

        ready_ok, ready_info = fetch_health()
        if not ready_ok:
            st.error(f"Backend unavailable: {ready_info}")

        tab_login, tab_signup = st.tabs(["Sign In", "Create Account"])

        with tab_login:
            with st.form("login_form"):
                email = st.text_input("Email", placeholder="user@example.com")
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Sign In", use_container_width=True)
            if submitted:
                try:
                    _store_auth(api_login(email, password))
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

            with st.expander("Quick Demo Accounts (Development)", expanded=False):
                st.caption(
                    "Admin: `admin@local.dev` / `Admin@12345`  |  "
                    "User: `dev@local.dev` / `User@12345`"
                )
                c1, c2 = st.columns(2)
                with c1:
                    if st.button("Demo Admin Login", use_container_width=True):
                        try:
                            _store_auth(api_login("admin@local.dev", "Admin@12345"))
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc))
                with c2:
                    if st.button("Demo User Login", use_container_width=True):
                        try:
                            _store_auth(api_login("dev@local.dev", "User@12345"))
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc))

        with tab_signup:
            with st.form("signup_form"):
                full_name = st.text_input("Full Name (optional)", placeholder="Alex Rivera")
                reg_email = st.text_input("Email Address", placeholder="alex@example.com")
                reg_password = st.text_input("Password (min 8 chars)", type="password")
                reg_submit = st.form_submit_button("Create User Account", use_container_width=True)
            if reg_submit:
                try:
                    _store_auth(api_register(reg_email, reg_password, full_name))
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))


# ---------------------------------------------------------------------------
# Minimized Chat Output Components (All drop bars collapsed by default)
# ---------------------------------------------------------------------------


def _render_assistant_details(msg: dict[str, Any]) -> None:
    """Render concise answer metadata plus a minimized Sources & Citations drop bar."""
    mode = msg.get("response_mode") or ("grounded" if msg.get("is_grounded") else "abstained")
    model = msg.get("model_used") or "system"
    latency = msg.get("latency_ms") or 0
    citations = msg.get("citations") or []
    web_sources = msg.get("web_sources") or []
    report = msg.get("verification_report")
    conflicts = report.get("conflicts") or [] if isinstance(report, dict) else []

    mode_labels = {
        "grounded": "Grounded in Documents",
        "web_grounded": "Grounded on Web",
        "hybrid_grounded": "Docs + Web",
        "chat": "AI Chat",
        "abstained": "Abstained",
    }
    st.caption(
        f"{mode_labels.get(mode, mode)} · `{model}` · {latency} ms · "
        f"{len(citations)} doc(s) · {len(web_sources)} web"
    )

    for conflict in conflicts:
        st.warning(f"Cross-Source Conflict: {conflict['detail']}")

    if citations or web_sources:
        with st.expander(
            f"Sources & Citations ({len(citations)} docs, {len(web_sources)} web)",
            expanded=False,
        ):
            for idx, cite in enumerate(citations, start=1):
                page = f"p.{cite['page_number']}" if cite.get("page_number") else "p.N/A"
                sec = cite.get("section_title") or "General"
                st.markdown(
                    f"**[C{idx}] {cite['filename']}** ({page}, {sec}, Score `{cite['score']:.3f}`)"
                )
                st.markdown(f"> {cite['excerpt']}")
            for idx, src in enumerate(web_sources, start=1):
                st.markdown(f"**[W{idx}] [{src['title']}]({src['url']})**")
                st.markdown(f"> {src['snippet']}")


# ---------------------------------------------------------------------------
# Workspace Views
# ---------------------------------------------------------------------------


def render_chat_workspace(
    scoped_doc_ids: list[str],
    chat_mode: str,
    enable_web: bool,
    top_k: int,
) -> None:
    col_new, col_info = st.columns([1, 4])
    with col_new:
        if st.button("New Chat Session", use_container_width=True):
            try:
                created = create_session()
                st.session_state["session_id"] = created["session_id"]
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
    with col_info:
        if st.session_state.get("session_id"):
            st.caption(f"Active Session: `{st.session_state['session_id']}`")
        else:
            st.caption("Ask any question below to start a grounded conversation.")

    if st.session_state.get("session_id"):
        try:
            session_data = fetch_session(st.session_state["session_id"])
            for msg in session_data.get("messages", []):
                with st.chat_message(msg["role"]):
                    st.write(msg["content"])
                    if msg["role"] == "assistant":
                        _render_assistant_details(msg)
        except Exception as exc:
            st.warning(f"Could not load session history: {exc}")
            st.session_state["session_id"] = None

    if prompt := st.chat_input("Ask a question about your uploaded documents..."):
        with st.chat_message("user"):
            st.write(prompt)
        with (
            st.chat_message("assistant"),
            st.spinner("Running LangGraph, retrieving context, and auditing claims..."),
        ):
            try:
                result = ask_question(
                    question=prompt,
                    session_id=st.session_state.get("session_id"),
                    document_ids=scoped_doc_ids or None,
                    top_k=top_k,
                    chat_mode=chat_mode,
                    enable_web_search=enable_web,
                )
                st.session_state["session_id"] = result["session_id"]
                st.write(result["answer"])
                _render_assistant_details(result)
            except Exception as exc:
                st.error(str(exc))


def render_admin_console() -> None:
    st.subheader("Activity Logs (Plain-English System Audit)")
    st.caption(
        "Shows every sign-in, file upload, AI answer, and error in simple everyday language "
        "(sensitive passwords and API keys are automatically hidden)."
    )

    user_options: dict[str, str | None] = {
        "All Users (All Events)": None,
        "System Events Only": "-",
    }
    try:
        users_data = fetch_admin_users()
        for u in users_data.get("items", []):
            user_options[f"{u['email']} ({u['role'].upper()})"] = u["user_id"]
    except Exception:
        pass

    c1, c2, c3, c4, c5 = st.columns([2.2, 1.1, 1.5, 1.8, 0.9])
    with c1:
        selected_user_label = st.selectbox("Filter by Person", options=list(user_options.keys()))
    with c2:
        selected_level = st.selectbox(
            "Severity", options=["ALL", "INFO", "WARNING", "ERROR", "CRITICAL", "DEBUG"]
        )
    with c3:
        request_filter = st.text_input("Reference ID", placeholder="e.g. a1b2c3d4")
    with c4:
        search_filter = st.text_input("Search Details", placeholder="name, file, question...")
    with c5:
        st.write("")
        if st.button("Refresh", use_container_width=True):
            st.rerun()

    try:
        logs_data = fetch_admin_logs(
            level=selected_level,
            user_id=user_options[selected_user_label],
            request_id=request_filter.strip() or None,
            search=search_filter.strip() or None,
            limit=200,
        )
    except Exception as exc:
        st.error(f"Failed to load logs: {exc}")
        return

    items = logs_data.get("items", [])
    counts = logs_data.get("level_counts", {})
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Matching Events", logs_data.get("total", 0))
    m2.metric("Info", counts.get("INFO", 0))
    m3.metric("Warnings", counts.get("WARNING", 0))
    m4.metric("Errors", counts.get("ERROR", 0))
    m5.metric("Critical", counts.get("CRITICAL", 0))

    legend_html = " ".join(
        _level_badge(lvl, f"{lvl}: {counts.get(lvl, 0)}")
        for lvl in ("CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG")
    )
    st.markdown(f"**Log Level Colors:** &nbsp; {legend_html}", unsafe_allow_html=True)

    if not items:
        st.info("No log events matched the selected filters.")
        return

    rows = [
        {
            "When": item["ts"] or "-",
            "Severity": item["level"],
            "Category": item["logger"],
            "Who": item.get("user_email") or (
                "System" if item["user_id"] == "-" else item["user_id"]
            ),
            "What Happened": item["message"][:160],
            "Reference ID": item["request_id"],
            "Log ID": item["log_id"],
        }
        for item in items
    ]
    df = pd.DataFrame(rows)

    def _style_log_row(row: pd.Series) -> list[str]:
        lvl = str(row["Severity"]).upper()
        bg, fg, _ = _LEVEL_STYLES.get(lvl, ("#475569", "#f8fafc", "#94a3b8"))
        row_tint = {
            "CRITICAL": "background-color: rgba(159, 18, 57, 0.22);",
            "ERROR": "background-color: rgba(220, 38, 38, 0.16);",
            "WARNING": "background-color: rgba(217, 119, 6, 0.14);",
        }.get(lvl, "")
        return [
            f"background-color: {bg}; color: {fg}; font-weight: 700;"
            if col == "Severity"
            else row_tint
            for col in row.index
        ]

    st.dataframe(
        df.style.apply(_style_log_row, axis=1),
        hide_index=True,
        use_container_width=True,
        column_config={
            "When": st.column_config.TextColumn(width="medium"),
            "Severity": st.column_config.TextColumn(width="small"),
            "Category": st.column_config.TextColumn(width="medium"),
            "Who": st.column_config.TextColumn(width="medium"),
            "What Happened": st.column_config.TextColumn(width="large"),
        },
    )

    st.markdown("#### View Complete Event Details")
    log_choices = {
        f"[{item['ts'] or item['log_id']}] {item['level']} · {item['logger']} · "
        f"{item.get('user_email') or ('System' if item['user_id'] == '-' else item['user_id'])} · "
        f"{item['message'][:65]}": item["log_id"]
        for item in items
    }
    selected_log_label = st.selectbox(
        "Select an event to read full details", options=list(log_choices.keys())
    )
    if selected_log_label:
        try:
            detail = fetch_individual_log(log_choices[selected_log_label])
            entry = detail["entry"]
            who_label = entry.get("user_email") or (
                "System" if entry["user_id"] == "-" else entry["user_id"]
            )
            badge = _level_badge(entry["level"])
            banner_bg, _, banner_border = _LEVEL_STYLES.get(
                entry["level"].upper(), ("#0284c7", "#ffffff", "#7dd3fc")
            )
            safe_area = html.escape(str(entry["logger"]))
            safe_msg = html.escape(str(entry["message"]))
            st.markdown(
                f'<div style="padding:10px 14px;border-radius:8px;'
                f"border-left:5px solid {banner_bg};"
                f"background:rgba(15,23,42,0.55);border:1px solid {banner_border};"
                f'margin:6px 0 10px 0;">{badge} &nbsp; '
                f'<strong style="font-size:0.96rem;">{safe_area}:</strong> '
                f'<span>{safe_msg}</span></div>',
                unsafe_allow_html=True,
            )

            d1, d2, d3, d4 = st.columns(4)
            d1.caption(f"**When:** `{entry['ts'] or '-'}`")
            d2.caption(f"**Who:** `{who_label}`")
            d3.caption(f"**Severity:** `{entry['level']}`")
            d4.caption(f"**Reference ID:** `{entry['request_id']}`")

            extra = dict(entry.get("extra_fields") or {})
            tech_trace = extra.pop("Technical Error Details", None) or extra.pop("exception", None)
            if extra:
                st.markdown("**Complete Details**")
                for key, val in extra.items():
                    st.markdown(f"- **{key}:** {val}")

            if tech_trace:
                with st.expander("Technical Error Traceback (for developers)", expanded=False):
                    st.code(str(tech_trace), language="text")

            raw_text = detail["raw_json"]
            is_json = raw_text.lstrip().startswith("{")
            with st.expander("Raw Log Record", expanded=False):
                st.code(raw_text, language="json" if is_json else "text")

            correlated = detail.get("correlated_logs") or []
            if len(correlated) > 1:
                with st.expander(
                    f"Related Steps in This Action (Ref: `{entry['request_id']}`, "
                    f"{len(correlated)} steps)",
                    expanded=True,
                ):
                    for ev in correlated:
                        ev_badge = _level_badge(ev["level"])
                        ev_ts = html.escape(str(ev["ts"] or ev["log_id"]))
                        ev_area = html.escape(str(ev["logger"]))
                        ev_msg = html.escape(str(ev["message"]))
                        st.markdown(
                            f'<div style="margin:4px 0;"><code>{ev_ts}</code> {ev_badge} '
                            f"<strong>{ev_area}</strong> — {ev_msg}</div>",
                            unsafe_allow_html=True,
                        )
        except Exception as exc:
            st.error(f"Could not inspect log entry: {exc}")


# ---------------------------------------------------------------------------
# Application Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(
        page_title="Grounded RAG Document Assistant",
        page_icon="📚",
        layout="wide",
    )

    if not st.session_state.get("access_token") or not st.session_state.get("current_user"):
        render_login_page()
        return

    user = st.session_state["current_user"]
    role = str(user.get("role", "user")).lower()
    display_name = user.get("full_name") or user.get("email")

    with st.sidebar:
        st.markdown(f"**{display_name}** (`{role.upper()}`)")
        st.caption(user.get("email", ""))
        if st.button("Sign Out", use_container_width=True):
            st.session_state.clear()
            st.rerun()

        st.divider()
        ready_ok, _ = fetch_health()
        st.caption("Backend: Ready" if ready_ok else "Backend: Not Ready")

        if role == "admin":
            st.info("Administrator access is restricted to Logging.")
            scoped_doc_ids: list[str] = []
            chat_mode = "hybrid"
            enable_web = False
            top_k = 6
        else:
            try:
                client_rt = fetch_runtime_status()
            except Exception:
                client_rt = {"api_configured": True, "backend_stopped": False}
            client_api_ok = bool(client_rt.get("api_configured", True))
            client_stopped = bool(client_rt.get("backend_stopped", False))

            st.caption("AI API: Connected" if client_api_ok else "AI API: Disconnected")
            if sim_msg := st.session_state.pop("client_sim_notice", None):
                if "CRITICAL" in sim_msg:
                    st.warning(sim_msg)
                else:
                    st.success(sim_msg)

            backend_btn_label = "Reconnect Backend" if client_stopped else "Disconnect Backend"
            backend_btn_action = "start_backend" if client_stopped else "stop_backend"
            if st.button(backend_btn_label, key="client_toggle_backend", use_container_width=True):
                try:
                    res = run_admin_simulation(backend_btn_action)
                    st.session_state["client_sim_notice"] = res.get("last_event", backend_btn_label)
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

            api_btn_label = "Reconnect API" if not client_api_ok else "Disconnect API"
            api_btn_action = "restore_api" if not client_api_ok else "remove_api"
            if st.button(api_btn_label, key="client_toggle_api", use_container_width=True):
                try:
                    res = run_admin_simulation(api_btn_action)
                    st.session_state["client_sim_notice"] = res.get("last_event", api_btn_label)
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

            st.divider()
            chat_mode_label = st.selectbox(
                "Assistant Mode",
                options=[
                    "Hybrid (Docs + Web + AI Chat)",
                    "Strict Documents Only",
                    "Web Search Only",
                    "General AI Chat",
                ],
                index=0,
            )
            chat_mode = {
                "Hybrid (Docs + Web + AI Chat)": "hybrid",
                "Strict Documents Only": "strict_docs",
                "Web Search Only": "web_only",
                "General AI Chat": "general_chat",
            }[chat_mode_label]
            enable_web = st.checkbox(
                "Enable Live Web Search (DDGS)",
                value=True,
                disabled=(chat_mode in {"strict_docs", "general_chat"}),
            )
            top_k = st.slider("Top-K Chunks", min_value=1, max_value=12, value=6)

            st.divider()
            st.subheader("Documents")
            uploaded = st.file_uploader(
                "PDF, DOCX, TXT (max 20 MB)", type=["pdf", "docx", "txt"]
            )
            if uploaded is not None and st.button("Upload & Index", use_container_width=True):
                try:
                    with st.spinner("Uploading and indexing document..."):
                        staged = upload_document(uploaded.name, uploaded.getvalue(), uploaded.type)
                        final_doc = poll_document_until_done(staged["document_id"])
                    if final_doc["status"] == "COMPLETED":
                        st.success(
                            f"Indexed `{final_doc['filename']}` "
                            f"({final_doc.get('chunk_count', 0)} chunks)"
                        )
                    else:
                        st.error(
                            f"Failed: {final_doc.get('error_code')} — "
                            f"{final_doc.get('error_message')}"
                        )
                except Exception as exc:
                    st.error(str(exc))

            docs: list[dict[str, Any]] = []
            try:
                docs = fetch_documents()
            except Exception as exc:
                st.warning(f"Could not load documents: {exc}")

            completed_docs = [d for d in docs if d["status"] == "COMPLETED"]
            label_to_id = {
                f"{d['filename']} ({d['document_id'][:8]})": d["document_id"]
                for d in completed_docs
            }
            selected_labels = st.multiselect(
                "Scope to docs (optional)", options=list(label_to_id.keys())
            )
            scoped_doc_ids = [label_to_id[lbl] for lbl in selected_labels]

            for doc in docs:
                c1, c2 = st.columns([4, 1])
                with c1:
                    chunks = doc.get("chunk_count")
                    info = f"{doc['status']}" + (
                        f" · {chunks} chunks" if chunks is not None else ""
                    )
                    st.caption(f"**{doc['filename']}** — `{info}`")
                with c2:
                    if st.button("🗑️", key=f"del_{doc['document_id']}", help="Delete document"):
                        try:
                            delete_document(doc["document_id"])
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc))

    if role == "admin":
        st.title("Administrator Logging Dashboard")
        render_admin_console()
    else:
        st.title("Grounded RAG Document Assistant")
        render_chat_workspace(scoped_doc_ids, chat_mode, enable_web, top_k)


if __name__ == "__main__":
    main()
