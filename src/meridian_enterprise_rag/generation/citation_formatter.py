from dataclasses import dataclass
from typing import Any


@dataclass
class Citation:
    document_id: str
    document_title: str
    section: str
    chunk_id: str


def _meta(chunk: Any, key: str, default: Any = None) -> Any:
    metadata = chunk.get("metadata") if isinstance(chunk, dict) else getattr(chunk, "metadata", None)
    if isinstance(metadata, dict):
        return metadata.get(key, default)
    return default


def extract_citations(chunks: list[Any]) -> list[Citation]:
    """Deduplicate citations by (document_id, section) preserving order."""
    seen: set[tuple[str, str]] = set()
    citations: list[Citation] = []

    for chunk in chunks or []:
        doc_id = str(_meta(chunk, "document_id") or "UNKNOWN_DOC")
        doc_title = str(_meta(chunk, "document_title") or "Untitled Document")
        section = str(_meta(chunk, "section") or "General")
        chunk_id = str(
            chunk.get("chunk_id") if isinstance(chunk, dict) else getattr(chunk, "chunk_id", "") or ""
        )

        key = (doc_id, section)
        if key in seen:
            continue
        seen.add(key)
        citations.append(
            Citation(
                document_id=doc_id,
                document_title=doc_title,
                section=section,
                chunk_id=chunk_id,
            )
        )

    return citations


def format_citations(citations: list[Citation]) -> str:
    if not citations:
        return "Sources: None"

    lines = ["Sources:"]
    for item in citations:
        lines.append(
            f"- {item.document_id} ({item.document_title}) — Section: {item.section}"
        )
    return "\n".join(lines)