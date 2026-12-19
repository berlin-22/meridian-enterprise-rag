from __future__ import annotations

import time
from typing import Any
from fastapi import APIRouter, Depends, Request

from meridian_enterprise_rag.api.dependencies import (
    _deny_auth,
    get_answer_generator,
    get_retriever,
    reload_rag_services,
    resolve_user_principal,
)
from meridian_enterprise_rag.core.config import settings
from meridian_enterprise_rag.generation.answer_generator import AnswerGenerator
from meridian_enterprise_rag.guardrails.access_control import ROLE_POLICIES
from meridian_enterprise_rag.observability.audit_logger import emit_audit_event
from meridian_enterprise_rag.retrieval.hybrid_retriever import HybridRetriever
from meridian_enterprise_rag.schemas.api import (
    CitationOut,
    ConversationTurn,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    ReloadResponse,
    RetrieveResponse,
    RolesResponse,
)

router = APIRouter()
ADMIN_RELOAD_ROLES = {"SYS_ADMIN", "PLATFORM_ENGINEER"}


def _compose_effective_query(
    question: str,
    history: list[ConversationTurn],
) -> str:
    if not history:
        return question
    turns = [f"{turn.role}: {turn.content.strip()}" for turn in history[-4:]]
    return (
        "Conversation context:\n"
        + "\n".join(turns)
        + f"\n\nCurrent follow-up: {question}"
    )


def _serialize_chunk(chunk: Any) -> dict[str, Any]:
    if isinstance(chunk, dict):
        score = chunk.get("score")
        if score is None and chunk.get("distance") is not None:
            score = round(1.0 - float(chunk["distance"]), 6)
        return {
            "chunk_id": chunk.get("chunk_id") or chunk.get("id"),
            "text": chunk.get("text") or chunk.get("content", ""),
            "score": score,
            "metadata": chunk.get("metadata", {}),
        }
    score = getattr(chunk, "score", None)
    if score is None and getattr(chunk, "distance", None) is not None:
        score = round(1.0 - float(chunk.distance), 6)
    return {
        "chunk_id": getattr(chunk, "chunk_id", None),
        "text": getattr(chunk, "text", getattr(chunk, "content", "")),
        "score": score,
        "metadata": getattr(chunk, "metadata", {}),
    }


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    active_model = (
        settings.groq_model
        if settings.groq_api_key
        else (settings.llm_model or settings.groq_model)
    )
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        app_version=settings.app_version,
        environment=settings.environment,
        llm_model=active_model,
        embedding_model=settings.embedding_model,
    )


@router.get("/roles", response_model=RolesResponse, tags=["RBAC"])
def list_roles() -> RolesResponse:
    return RolesResponse(available_roles=sorted(ROLE_POLICIES.keys()))


@router.post("/retrieve", response_model=RetrieveResponse, tags=["RAG"])
def retrieve_chunks(
    payload: QueryRequest,
    request: Request,
    retriever: HybridRetriever = Depends(get_retriever),
) -> RetrieveResponse:
    start = time.perf_counter()
    principal = resolve_user_principal(
        user_id=payload.user_id,
        role=payload.role,
        approved_restricted_resources=payload.approved_restricted_resources,
        request=request,
    )
    effective_query = _compose_effective_query(
        payload.question,
        payload.conversation_history,
    )
    chunks = retriever.retrieve(
        query=effective_query,
        principal=principal,
        top_k=payload.top_k,
        metadata_filters=payload.metadata_filters,
    )
    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
    serialized = [_serialize_chunk(c) for c in chunks]
    req_id = getattr(request.state, "request_id", "unknown")

    emit_audit_event(
        request_id=req_id,
        event_type="retrieval_completed",
        endpoint=request.url.path,
        user_id=principal.user_id,
        role=principal.role,
        evidence_status="AUTHORIZED_CHUNKS" if serialized else "NO_AUTHORIZED_EVIDENCE",
        authorized_chunk_count=len(serialized),
        status_code=200,
        latency_ms=elapsed_ms,
    )

    return RetrieveResponse(
        request_id=req_id,
        user_id=principal.user_id,
        role=principal.role,
        authorized_chunk_count=len(serialized),
        chunks=serialized,
        latency_ms=elapsed_ms,
    )


@router.post("/ask", response_model=QueryResponse, tags=["RAG"])
@router.post("/query", response_model=QueryResponse, tags=["RAG"])
def query_rag(
    payload: QueryRequest,
    request: Request,
    generator: AnswerGenerator = Depends(get_answer_generator),
) -> QueryResponse:
    start = time.perf_counter()
    principal = resolve_user_principal(
        user_id=payload.user_id,
        role=payload.role,
        approved_restricted_resources=payload.approved_restricted_resources,
        request=request,
    )
    effective_query = _compose_effective_query(
        payload.question,
        payload.conversation_history,
    )
    generated = generator.answer_question(
        question=effective_query,
        principal=principal,
        top_k=payload.top_k,
        metadata_filters=payload.metadata_filters,
    )
    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
    req_id = getattr(request.state, "request_id", "unknown")

    emit_audit_event(
        request_id=req_id,
        event_type="generation_completed",
        endpoint=request.url.path,
        user_id=principal.user_id,
        role=principal.role,
        evidence_status=generated.evidence_status,
        authorized_chunk_count=generated.authorized_chunk_count,
        status_code=200,
        latency_ms=elapsed_ms,
        prompt_tokens=getattr(generated, "prompt_tokens", None),
        completion_tokens=getattr(generated, "completion_tokens", None),
        total_tokens=getattr(generated, "total_tokens", None),
    )

    citations_out = [
        CitationOut(
            document_id=c.document_id,
            document_title=c.document_title,
            section=c.section,
            chunk_id=c.chunk_id,
        )
        for c in (generated.citations or [])
    ]

    return QueryResponse(
        request_id=req_id,
        user_id=principal.user_id,
        role=principal.role,
        evidence_status=generated.evidence_status,
        answer=generated.answer,
        authorized_chunk_count=generated.authorized_chunk_count,
        citations=citations_out,
        formatted_citations=generated.formatted_citations,
        latency_ms=elapsed_ms,
    )


@router.post("/reload", response_model=ReloadResponse, tags=["System"])
def reload_services(request: Request) -> ReloadResponse:
    if (
        settings.environment.strip().lower() == "production"
        or request.headers.get("Authorization")
        or request.headers.get("X-API-Key")
    ):
        principal = resolve_user_principal(request=request)
        if principal.role not in ADMIN_RELOAD_ROLES:
            _deny_auth(
                request=request,
                user_id=principal.user_id,
                role=principal.role,
                status_code=403,
                evidence_status="UNAUTHORIZED_ROLE",
                reason="Admin role required for service reload",
                detail="Admin role required for service reload",
            )
        actor_id, actor_role = principal.user_id, principal.role
    else:
        actor_id, actor_role = "local-dev", "SYS_ADMIN"

    reload_rag_services()
    req_id = getattr(request.state, "request_id", "unknown")
    emit_audit_event(
        request_id=req_id,
        event_type="services_reloaded",
        endpoint=request.url.path,
        user_id=actor_id,
        role=actor_role,
        status_code=200,
        latency_ms=0.0,
    )
    return ReloadResponse(status="reloaded", request_id=req_id)
