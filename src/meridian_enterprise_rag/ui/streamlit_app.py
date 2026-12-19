from __future__ import annotations

import json
import os
from typing import Any
import urllib.error
import urllib.request
import streamlit as st

DEFAULT_API_BASE_URL = os.getenv("MERIDIAN_API_BASE_URL", "http://127.0.0.1:8000/api/v1")
FALLBACK_ROLES = [
    "SUPPORT_AGENT",
    "PLATFORM_ENGINEER",
    "BILLING_ANALYST",
    "FINANCE_CONTROLLER",
    "SECURITY_OFFICER",
    "AUDITOR",
]


def _http_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 45.0,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    api_jwt = os.getenv("MERIDIAN_API_JWT", "").strip()
    if api_jwt:
        headers["Authorization"] = f"Bearer {api_jwt}"
    else:
        api_token = os.getenv("MERIDIAN_API_AUTH_TOKEN", "").strip()
        if api_token:
            headers["X-API-Key"] = api_token
    req = urllib.request.Request(url=url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            err_body = json.loads(raw)
        except json.JSONDecodeError:
            err_body = {"detail": raw or exc.reason}
        return exc.code, err_body
    except urllib.error.URLError as exc:
        return 0, {"detail": f"Connection failed: {exc.reason}"}


@st.cache_data(ttl=30, show_spinner=False)
def _fetch_roles_cached(api_base_url: str) -> list[str]:
    status_code, data = _http_json("GET", f"{api_base_url.rstrip('/')}/roles", timeout=5.0)
    if status_code == 200 and isinstance(data.get("available_roles"), list):
        return data["available_roles"]
    raise RuntimeError("Roles endpoint unavailable")


def fetch_roles(api_base_url: str) -> list[str]:
    try:
        return _fetch_roles_cached(api_base_url)
    except RuntimeError:
        return FALLBACK_ROLES


@st.cache_data(ttl=15, show_spinner=False)
def fetch_health(api_base_url: str) -> tuple[int, dict[str, Any]]:
    return _http_json("GET", f"{api_base_url.rstrip('/')}/health", timeout=5.0)


def post_ask(
    api_base_url: str,
    question: str,
    user_id: str,
    role: str,
    top_k: int,
    approved_restricted_resources: list[str],
    history: list[dict[str, str]],
) -> tuple[int, dict[str, Any]]:
    payload = {
        "question": question,
        "user_id": user_id,
        "role": role,
        "top_k": top_k,
        "approved_restricted_resources": approved_restricted_resources,
        "conversation_history": history[-6:],
    }
    return _http_json("POST", f"{api_base_url.rstrip('/')}/ask", payload=payload, timeout=95.0)


def main() -> None:
    st.set_page_config(
        page_title="Meridian Enterprise RAG",
        layout="wide",
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    with st.sidebar:
        st.subheader("API & RBAC Context")
        api_base_url = st.text_input("API Base URL", value=DEFAULT_API_BASE_URL).strip()

        health_code, health_data = fetch_health(api_base_url)
        if health_code == 200:
            st.caption(
                f"Status: Online | Model: {health_data.get('llm_model', 'unknown')}"
            )
        else:
            st.error(f"API Offline ({health_data.get('detail', 'unreachable')})")

        is_production = (
            os.getenv("MERIDIAN_ENVIRONMENT", "development").strip().lower() == "production"
        )
        if is_production:
            st.caption(
                "Production mode: identity, role, and restricted resources are derived from `MERIDIAN_API_JWT`."
            )
            user_id = ""
            effective_role = ""
            approved_resources: list[str] = []
        else:
            roles = fetch_roles(api_base_url)
            user_id = st.text_input("User ID", value="u-101").strip()
            role = st.selectbox("Principal Role", options=roles, index=0)
            custom_role = st.text_input(
                "Custom Role Override (for 403 RBAC testing)",
                value="",
                placeholder="e.g. EXTERNAL_GUEST",
            ).strip()
            effective_role = custom_role if custom_role else role

        top_k = st.slider("Top-K Chunks", min_value=1, max_value=15, value=5)
        if not is_production:
            restricted_raw = st.text_input(
                "Approved Restricted Resources (comma-separated)",
                value="",
                placeholder="e.g. MMT-SEC-005:4.2",
            )
            approved_resources = [
                item.strip() for item in restricted_raw.split(",") if item.strip()
            ]

        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    st.title("Meridian Enterprise Knowledge Assistant")
    st.caption("Connected to POST /api/v1/ask with fail-closed RBAC and citation grounding.")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            meta = msg.get("meta")
            if meta:
                st.caption(
                    f"Status: {meta['evidence_status']} | Role: {meta['role']} | "
                    f"Chunks: {meta['authorized_chunk_count']} | "
                    f"Latency: {meta['latency_ms']} ms | Request ID: {meta['request_id']}"
                )
                citations = meta.get("citations") or []
                if citations:
                    with st.expander(f"Sources ({len(citations)})", expanded=False):
                        for c in citations:
                            st.markdown(
                                f"- **{c['document_id']}** ({c['document_title']}) — "
                                f"Section `{c['section']}` | Chunk `{c['chunk_id']}`"
                            )

    prompt = st.chat_input("Ask an enterprise policy, engineering, or billing question...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        history_turns = [
            {"role": m["role"], "content": m["content"][:4000]}
            for m in st.session_state.messages[:-1]
            if m["role"] in ("user", "assistant") and m.get("content")
        ]

        with st.chat_message("assistant"):
            with st.spinner("Querying /api/v1/ask..."):
                status_code, resp = post_ask(
                    api_base_url=api_base_url,
                    question=prompt,
                    user_id="" if is_production else (user_id or "anonymous"),
                    role=effective_role,
                    top_k=top_k,
                    approved_restricted_resources=approved_resources,
                    history=history_turns,
                )

            if status_code == 200:
                answer_text = resp.get("answer", "")
                st.markdown(answer_text)
                meta = {
                    "request_id": resp.get("request_id", "unknown"),
                    "role": resp.get("role", effective_role),
                    "evidence_status": resp.get("evidence_status", "UNKNOWN"),
                    "authorized_chunk_count": resp.get("authorized_chunk_count", 0),
                    "latency_ms": resp.get("latency_ms", 0.0),
                    "citations": resp.get("citations", []),
                }
                st.caption(
                    f"Status: {meta['evidence_status']} | Role: {meta['role']} | "
                    f"Chunks: {meta['authorized_chunk_count']} | "
                    f"Latency: {meta['latency_ms']} ms | Request ID: {meta['request_id']}"
                )
                if meta["citations"]:
                    with st.expander(f"Sources ({len(meta['citations'])})", expanded=False):
                        for c in meta["citations"]:
                            st.markdown(
                                f"- **{c['document_id']}** ({c['document_title']}) — "
                                f"Section `{c['section']}` | Chunk `{c['chunk_id']}`"
                            )
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer_text, "meta": meta}
                )
            elif status_code == 403:
                denied_msg = f"Access Denied (403 Forbidden): {resp.get('detail', 'Unauthorized role')}"
                st.error(denied_msg)
                st.session_state.messages.append({"role": "assistant", "content": denied_msg})
            else:
                err_msg = f"API Error ({status_code}): {resp.get('detail', 'Unexpected failure')}"
                st.error(err_msg)
                st.session_state.messages.append({"role": "assistant", "content": err_msg})


if __name__ == "__main__":
    main()
