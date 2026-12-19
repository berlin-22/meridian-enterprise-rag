from typing import Any

from meridian_enterprise_rag.guardrails.access_control import (
    UserPrincipal,
    authorize_chunk,
)
from meridian_enterprise_rag.retrieval.semantic_retriever import RetrievedChunk


def _get_field(chunk: Any, key: str, default: Any = None) -> Any:
    if isinstance(chunk, dict):
        return chunk.get(key, default)
    return getattr(chunk, key, default)


def filter_authorized_chunks(
    chunks: list[Any],
    principal: UserPrincipal | None,
) -> list[RetrievedChunk]:
    """Re-verify RBAC on every chunk before context construction."""
    if principal is None or not chunks:
        return []

    authorized: list[RetrievedChunk] = []
    for item in chunks:
        metadata = dict(_get_field(item, "metadata", {}) or {})
        decision = authorize_chunk(principal=principal, metadata=metadata)
        if not decision.allowed:
            continue

        chunk_id = str(_get_field(item, "chunk_id", "") or "")
        text = str(_get_field(item, "text", "") or "")
        distance = float(_get_field(item, "distance", 0.0))
        authorized.append(
            RetrievedChunk(
                chunk_id=chunk_id,
                text=text,
                metadata=metadata,
                distance=distance,
            )
        )

    return authorized


def build_context(
    chunks: list[Any],
    principal: UserPrincipal | None = None,
    max_chars: int = 8000,
) -> tuple[str, list[RetrievedChunk]]:
    """Build bounded evidence context strictly from authorized chunks."""
    if principal is None:
        return ("No authorized evidence retrieved.", [])

    authorized = filter_authorized_chunks(chunks, principal)
    if not authorized:
        return ("No authorized evidence retrieved.", [])

    blocks: list[str] = []
    included_chunks: list[RetrievedChunk] = []
    used_chars = 0

    for idx, chunk in enumerate(authorized, start=1):
        meta = chunk.metadata or {}
        doc_id = meta.get("document_id") or "UNKNOWN_DOC"
        doc_title = meta.get("document_title") or "Untitled Document"
        section = meta.get("section") or "General"
        access_level = meta.get("access_level") or "UNKNOWN"

        header = (
            f"[Evidence {idx} | doc_id={doc_id} | title={doc_title} | "
            f"section={section} | access_level={access_level}]"
        )
        body = (chunk.text or "").strip()
        block = f"{header}\n{body}"

        separator_len = 2 if blocks else 0
        if used_chars + separator_len + len(block) > max_chars:
            if not blocks and max_chars > 0:
                blocks.append(block[:max_chars])
                included_chunks.append(chunk)
                break
            continue

        blocks.append(block)
        included_chunks.append(chunk)
        used_chars += separator_len + len(block)

    if not blocks:
        return ("No authorized evidence retrieved.", [])

    return ("\n\n".join(blocks), included_chunks)