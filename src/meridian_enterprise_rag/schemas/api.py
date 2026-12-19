from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field, field_validator


class ConversationTurn(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str = Field(..., min_length=1, max_length=4000)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000, description="User query")
    user_id: str = Field(default="", max_length=128)
    role: str = Field(default="", max_length=64)
    approved_restricted_resources: list[str] = Field(
        default_factory=list,
        description="Explicit resource keys (e.g. 'MMT-SEC-005:4.2') approved for RESTRICTED access",
    )
    top_k: int = Field(default=5, ge=1, le=20)
    metadata_filters: dict[str, str | int | float | bool] | None = Field(default=None)
    conversation_history: list[ConversationTurn] = Field(
        default_factory=list,
        max_length=10,
    )

    @field_validator("question")
    @classmethod
    def _strip_non_empty(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Field cannot be blank")
        return cleaned

    @field_validator("user_id", "role")
    @classmethod
    def _strip_optional(cls, v: str) -> str:
        return v.strip()


class CitationOut(BaseModel):
    document_id: str
    document_title: str
    section: str
    chunk_id: str


class QueryResponse(BaseModel):
    request_id: str
    user_id: str
    role: str
    evidence_status: str
    answer: str
    authorized_chunk_count: int
    citations: list[CitationOut]
    formatted_citations: str
    latency_ms: float


class RetrieveResponse(BaseModel):
    request_id: str
    user_id: str
    role: str
    authorized_chunk_count: int
    chunks: list[dict[str, Any]]
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    app_name: str
    app_version: str
    environment: str
    llm_model: str
    embedding_model: str


class RolesResponse(BaseModel):
    available_roles: list[str]


class ReloadResponse(BaseModel):
    status: str
    request_id: str