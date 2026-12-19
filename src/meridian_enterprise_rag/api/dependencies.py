from __future__ import annotations

import base64
from functools import lru_cache
import hashlib
import hmac
import json
import time
from typing import Any
from fastapi import HTTPException, Request

from meridian_enterprise_rag.core.config import settings
from meridian_enterprise_rag.generation.answer_generator import AnswerGenerator
from meridian_enterprise_rag.guardrails.access_control import (
    ROLE_POLICIES,
    UserPrincipal,
    normalize_role,
)
from meridian_enterprise_rag.observability.audit_logger import emit_audit_event
from meridian_enterprise_rag.retrieval.hybrid_retriever import HybridRetriever


@lru_cache(maxsize=1)
def get_retriever() -> HybridRetriever:
    return HybridRetriever()


@lru_cache(maxsize=1)
def get_answer_generator() -> AnswerGenerator:
    return AnswerGenerator(retriever=get_retriever())


def reload_rag_services() -> None:
    """Clear cached RAG singletons and invalidate any retriever index caches."""
    if get_retriever.cache_info().currsize:
        invalidate = getattr(get_retriever(), "invalidate_cache", None)
        if callable(invalidate):
            invalidate()
    get_answer_generator.cache_clear()
    get_retriever.cache_clear()


def _b64url_decode(segment: str) -> bytes:
    padded = segment + ("=" * (-len(segment) % 4))
    return base64.urlsafe_b64decode(padded.encode("ascii"))


def _verify_hs256_jwt(token: str, secret: str) -> dict[str, Any]:
    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("Invalid JWT structure")
    header_b64, payload_b64, sig_b64 = parts
    try:
        header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
        actual_sig = _b64url_decode(sig_b64)
    except Exception as exc:
        raise ValueError("Malformed JWT encoding") from exc
    if not isinstance(header, dict) or header.get("alg") != "HS256":
        raise ValueError("Unsupported JWT algorithm")

    expected_sig = hmac.new(
        secret.encode("utf-8"),
        f"{header_b64}.{payload_b64}".encode("ascii"),
        hashlib.sha256,
    ).digest()
    if not hmac.compare_digest(actual_sig, expected_sig):
        raise ValueError("Invalid JWT signature")

    try:
        claims = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except Exception as exc:
        raise ValueError("Malformed JWT payload") from exc
    if not isinstance(claims, dict):
        raise ValueError("Invalid JWT claims")

    exp = claims.get("exp")
    if isinstance(exp, bool) or not isinstance(exp, (int, float)):
        raise ValueError("JWT missing valid exp claim")
    if time.time() >= float(exp):
        raise ValueError("JWT expired")
    return claims


def _deny_auth(
    request: Request | None,
    user_id: str,
    role: str,
    status_code: int,
    evidence_status: str,
    reason: str,
    detail: str,
) -> None:
    req_id = (
        getattr(request.state, "request_id", "unknown")
        if request is not None
        else "unknown"
    )
    endpoint = request.url.path if request is not None else None
    emit_audit_event(
        request_id=req_id,
        event_type="auth_denied",
        endpoint=endpoint,
        user_id=user_id.strip(),
        role=role,
        evidence_status=evidence_status,
        authorized_chunk_count=0,
        status_code=status_code,
        latency_ms=0.0,
        reason=reason,
    )
    raise HTTPException(status_code=status_code, detail=detail)


def _extract_api_token(request: Request | None) -> str:
    if request is None:
        return ""
    auth_header = request.headers.get("Authorization") or ""
    if auth_header[:7].lower() == "bearer ":
        return auth_header[7:].strip()
    api_key = request.headers.get("X-API-Key")
    if api_key and api_key.strip():
        return api_key.strip()
    return ""


def resolve_user_principal(
    user_id: str = "",
    role: str = "",
    approved_restricted_resources: list[str] | None = None,
    request: Request | None = None,
) -> UserPrincipal:
    configured_token = (settings.api_auth_token or "").strip()
    is_production = settings.environment.strip().lower() == "production"
    provided_token = _extract_api_token(request)

    if is_production or provided_token:
        audit_role = normalize_role(role) or role.strip()
        if not configured_token:
            _deny_auth(
                request=request,
                user_id=user_id,
                role=audit_role,
                status_code=403,
                evidence_status="AUTH_UNCONFIGURED",
                reason="API auth token is not configured in production",
                detail="API authentication is not configured",
            )
        if not provided_token:
            _deny_auth(
                request=request,
                user_id=user_id,
                role=audit_role,
                status_code=401,
                evidence_status="UNAUTHENTICATED",
                reason="Missing API credentials",
                detail="Missing API credentials",
            )
        try:
            claims = _verify_hs256_jwt(provided_token, configured_token)
        except ValueError as exc:
            msg = str(exc)
            _deny_auth(
                request=request,
                user_id=user_id,
                role=audit_role,
                status_code=401,
                evidence_status="TOKEN_EXPIRED" if "expired" in msg.lower() else "INVALID_CREDENTIALS",
                reason=msg,
                detail=msg,
            )

        jwt_user_id = str(claims.get("sub") or claims.get("user_id") or "").strip()
        jwt_role = str(claims.get("role") or "").strip()
        raw_resources = claims.get("approved_restricted_resources")
        if raw_resources is None:
            jwt_resources: list[str] = []
        elif isinstance(raw_resources, list):
            jwt_resources = [str(r).strip() for r in raw_resources if str(r).strip()]
        else:
            _deny_auth(
                request=request,
                user_id=jwt_user_id or user_id,
                role=jwt_role or audit_role,
                status_code=401,
                evidence_status="INVALID_CREDENTIALS",
                reason="Invalid approved_restricted_resources claim",
                detail="Invalid JWT claims",
            )

        if not jwt_user_id or not jwt_role:
            _deny_auth(
                request=request,
                user_id=jwt_user_id or user_id,
                role=jwt_role or audit_role,
                status_code=401,
                evidence_status="INVALID_CREDENTIALS",
                reason="JWT missing subject or role claim",
                detail="Invalid JWT claims",
            )

        canonical_role = normalize_role(jwt_role)
        body_role = role.strip()
        if body_role and body_role.lower() != "token" and normalize_role(body_role) != canonical_role:
            _deny_auth(
                request=request,
                user_id=jwt_user_id,
                role=canonical_role,
                status_code=403,
                evidence_status="ROLE_MISMATCH",
                reason="Body role does not match verified JWT claim",
                detail="Role does not match authenticated token",
            )

        body_resources = {
            r.strip() for r in (approved_restricted_resources or []) if r and r.strip()
        }
        if body_resources - set(jwt_resources):
            _deny_auth(
                request=request,
                user_id=jwt_user_id,
                role=canonical_role,
                status_code=403,
                evidence_status="RESTRICTED_RESOURCE_ESCALATION",
                reason="Body approved_restricted_resources exceeds JWT claims",
                detail="Approved restricted resources cannot exceed token claims",
            )

        effective_user_id = jwt_user_id
        approved = tuple(jwt_resources)
    else:
        effective_user_id = user_id.strip()
        if not effective_user_id:
            raise HTTPException(status_code=422, detail="user_id is required")
        canonical_role = normalize_role(role)
        approved = tuple(
            r.strip() for r in (approved_restricted_resources or []) if r and r.strip()
        )

    if canonical_role not in ROLE_POLICIES:
        _deny_auth(
            request=request,
            user_id=effective_user_id,
            role=canonical_role or role.strip(),
            status_code=403,
            evidence_status="UNAUTHORIZED_ROLE",
            reason="Unknown or unauthorized role",
            detail=f"Unknown or unauthorized role: '{canonical_role or role}'",
        )

    return UserPrincipal(
        user_id=effective_user_id,
        role=canonical_role,
        approved_restricted_resources=approved,
    )