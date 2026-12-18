"""Streamlit UI for Login/Signup, Client RAG Chat, and Color-Coded Admin Logs."""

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

_LEVEL_COLORS: dict[str, tuple[str, str, str]] = {
    "CRITICAL": ("#9f1239", "#fff1f2", "#fb7185"),
    "ERROR": ("#dc2626", "#ffffff", "#fca5a5"),
    "WARNING": ("#d97706", "#ffffff", "#fcd34d"),
    "INFO": ("#0284c7", "#ffffff", "#7dd3fc"),
    "DEBUG": ("#475569", "#f8fafc", "#94a3b8"),
}


# ---------------------------------------------------------------------------
# Simple API & UI Helpers
# ---------------------------------------------------------------------------


def call_api(
    method: str, path: str, *, timeout: float = 10.0, auth: bool = True, **kwargs: Any
) -> Any:
    """Send a request to the FastAPI backend and return JSON or raise a friendly error."""
    if auth:
        token = st.session_state.get("access_token")
        if token:
            kwargs.setdefault("headers", {"Authorization": f"Bearer {token}"})
    url = f"{API_BASE_URL}{API_PREFIX}{path}"
    with httpx.Client(timeout=timeout, trust_env=False) as client:
        resp = client.request(method, url, **kwargs)
    if resp.status_code >= 400:
        try:
            err = resp.json().get("error", {})
            if err:
                raise RuntimeError(
                    f"[{err.get('code', resp.status_code)}] {err.get('message', resp.text)}"
                )
        except RuntimeError:
            raise
        except Exception:
            pass
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:250]}")
    return resp.json()


def check_backend() -> tuple[bool, dict[str, Any]]:
    """Return whether the backend readiness check passes."""
    try:
        with httpx.Client(timeout=5.0, trust_env=False) as client:
            resp = client.get(f"{API_BASE_URL}{API_PREFIX}/ready")
            return resp.status_code == 200, resp.json()
    except Exception as exc:
        return False, {"detail": str(exc)}


def upload_and_wait(file_name: str, file_bytes: bytes, file_type: str) -> dict[str, Any]:
    """Upload a document and wait until text extraction and indexing finish."""
    staged = call_api(
        "POST",
        "/documents/upload",
        timeout=30.0,
        files={"file": (file_name, file_bytes, file_type or "application/octet-stream")},
    )
    deadline = time.monotonic() + 45.0
    while time.monotonic() < deadline:
        doc = call_api("GET", f"/documents/{staged['document_id']}")
        if doc.get("status") in {"COMPLETED", "FAILED"}:
            return dict(doc)
        time.sleep(0.8)
    raise TimeoutError("Document processing timed out while waiting for completion.")


def color_badge(level: str, label: str | None = None) -> str:
    """Build a color-coded HTML badge for a log level."""
    lvl = level.upper()
    bg, fg, border = _LEVEL_COLORS.get(lvl, ("#475569", "#f8fafc", "#94a3b8"))
    text = html.escape(label or lvl)
    return (
        f'<span style="display:inline-block;padding:2px 9px;border-radius:999px;'
        f"background:{bg};color:{fg};border:1px solid {border};"
        f'font-size:0.78rem;font-weight:700;letter-spacing:0.03em;">{text}</span>'
    )


def save_login(auth_data: dict[str, Any]) -> None:
    """Save the active user token and clear any previous chat session."""
    st.session_state["access_token"] = auth_data["access_token"]
    st.session_state["current_user"] = auth_data["user"]
    st.session_state["session_id"] = None


# ---------------------------------------------------------------------------
# Pages & Views
# ---------------------------------------------------------------------------


def show_login_page() -> None:
    _, center, _ = st.columns([1, 1.6, 1])
    with center:
        st.title("Grounded RAG Assistant")
        st.caption(
            "Sign in or create an account to access isolated document Q&A, "
            "LangGraph web synthesis, or Administrator log auditing."
        )

        ready_ok, ready_info = check_backend()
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
                    save_login(
                        call_api(
                            "POST",
                            "/auth/login",
                            auth=False,
                            json={"email": email, "password": password},
                        )
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

            with st.expander("Quick Demo Accounts (Development)", expanded=False):
                st.caption(
                    "Admin: `admin@local.dev` / `Admin@12345`  |  "
                    "User: `dev@local.dev` / `User@12345`"
                )
                c1, c2 = st.columns(2)
                for col, btn_label, demo_email, demo_pw in (
                    (c1, "Demo Admin Login", "admin@local.dev", "Admin@12345"),
                    (c2, "Demo User Login", "dev@local.dev", "User@12345"),
                ):
                    with col:
                        if st.button(btn_label, use_container_width=True):
                            try:
                                save_login(
                                    call_api(
                                        "POST",
                                        "/auth/login",
                                        auth=False,
                                        json={"email": demo_email, "password": demo_pw},
                                    )
                                )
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
                    save_login(
                        call_api(
                            "POST",
                            "/auth/register",
                            auth=False,
                            json={
                                "email": reg_email,
                                "password": reg_password,
                                "full_name": full_name or None,
                            },
                        )
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))


def show_answer_sources(msg: dict[str, Any]) -> None:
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


def show_chat_page(
    scoped_doc_ids: list[str],
    chat_mode: str,
    enable_web: bool,
    top_k: int,
) -> None:
    col_new, col_info = st.columns([1, 4])
    with col_new:
        if st.button("New Chat Session", use_container_width=True):
            try:
                created = call_api("POST", "/chat/sessions", json={"title": None})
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
            session_data = call_api("GET", f"/chat/sessions/{st.session_state['session_id']}")
            for msg in session_data.get("messages", []):
                with st.chat_message(msg["role"]):
                    st.write(msg["content"])
                    if msg["role"] == "assistant":
                        show_answer_sources(msg)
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
                payload: dict[str, Any] = {
                    "question": prompt,
                    "top_k": top_k,
                    "chat_mode": chat_mode,
                    "enable_web_search": enable_web,
                }
                if st.session_state.get("session_id"):
                    payload["session_id"] = st.session_state["session_id"]
                if scoped_doc_ids:
                    payload["document_ids"] = scoped_doc_ids
                result = call_api("POST", "/chat/ask", timeout=60.0, json=payload)
                st.session_state["session_id"] = result["session_id"]
                st.write(result["answer"])
                show_answer_sources(result)
            except Exception as exc:
                st.error(str(exc))


def show_admin_logs_page() -> None:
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
        users_data = call_api("GET", "/admin/users")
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

    params: dict[str, Any] = {"limit": 200}
    if selected_level != "ALL":
        params["level"] = selected_level
    if user_options[selected_user_label]:
        params["user_id"] = user_options[selected_user_label]
    if request_filter.strip():
        params["request_id"] = request_filter.strip()
    if search_filter.strip():
        params["search"] = search_filter.strip()

    try:
        logs_data = call_api("GET", "/admin/logs", params=params)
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
        color_badge(lvl, f"{lvl}: {counts.get(lvl, 0)}")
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

    def color_row(row: pd.Series) -> list[str]:
        lvl = str(row["Severity"]).upper()
        bg, fg, _ = _LEVEL_COLORS.get(lvl, ("#475569", "#f8fafc", "#94a3b8"))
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
        df.style.apply(color_row, axis=1),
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
            detail = call_api("GET", f"/admin/logs/{log_choices[selected_log_label]}")
            entry = detail["entry"]
            who_label = entry.get("user_email") or (
                "System" if entry["user_id"] == "-" else entry["user_id"]
            )
            badge = color_badge(entry["level"])
            banner_bg, _, banner_border = _LEVEL_COLORS.get(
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
            with st.expander("Raw Log Record", expanded=False):
                st.code(raw_text, language="json" if raw_text.lstrip().startswith("{") else "text")

            correlated = detail.get("correlated_logs") or []
            if len(correlated) > 1:
                with st.expander(
                    f"Related Steps in This Action (Ref: `{entry['request_id']}`, "
                    f"{len(correlated)} steps)",
                    expanded=True,
                ):
                    for ev in correlated:
                        ev_badge = color_badge(ev["level"])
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
# App Router
# ---------------------------------------------------------------------------


def run_app() -> None:
    st.set_page_config(
        page_title="Grounded RAG Document Assistant",
        page_icon="📚",
        layout="wide",
    )

    if not st.session_state.get("access_token") or not st.session_state.get("current_user"):
        show_login_page()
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
        ready_ok, _ = check_backend()
        st.caption("Backend: Ready" if ready_ok else "Backend: Not Ready")

        if role == "admin":
            st.info("Administrator access is restricted to Logging.")
        else:
            try:
                client_rt = call_api("GET", "/runtime")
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

            controls = (
                (
                    "Reconnect Backend" if client_stopped else "Disconnect Backend",
                    "start_backend" if client_stopped else "stop_backend",
                    "client_toggle_backend",
                ),
                (
                    "Reconnect API" if not client_api_ok else "Disconnect API",
                    "restore_api" if not client_api_ok else "remove_api",
                    "client_toggle_api",
                ),
            )
            for btn_label, btn_action, btn_key in controls:
                if st.button(btn_label, key=btn_key, use_container_width=True):
                    try:
                        res = call_api("POST", "/runtime", json={"action": btn_action})
                        st.session_state["client_sim_notice"] = res.get("last_event", btn_label)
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
                        final_doc = upload_and_wait(
                            uploaded.name, uploaded.getvalue(), uploaded.type
                        )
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
                docs = list(call_api("GET", "/documents", params={"limit": 100}).get("items", []))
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
                            call_api("DELETE", f"/documents/{doc['document_id']}", timeout=15.0)
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc))

    if role == "admin":
        st.title("Administrator Logging Dashboard")
        show_admin_logs_page()
    else:
        st.title("Grounded RAG Document Assistant")
        show_chat_page(scoped_doc_ids, chat_mode, enable_web, top_k)


if __name__ == "__main__":
    run_app()
