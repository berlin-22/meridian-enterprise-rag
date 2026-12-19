
from dataclasses import dataclass
from hashlib import sha256

from meridian_enterprise_rag.ingestion.docx_loader import LoadedDocument
from meridian_enterprise_rag.ingestion.metadata import DocumentMetadata
from meridian_enterprise_rag.ingestion.classification import ClassifiedBlock


@dataclass
class DocumentChunk:
    chunk_id: str
    document_id: str
    document_title: str
    section: str | None
    chunk_index: int
    text: str
    block_types: list[str]
    source_block_indices: list[int]
    access_level: str
    department: str | None
    document_type: str | None
    version: str | None
    status: str | None
    effective_date: str | None
    allowed_roles: list[str]
    tags: list[str]


def _split_paragraph(text: str, max_chars: int) -> list[str]:
    """Split oversized paragraphs without cutting words."""
    words = text.split()
    parts = []
    current = ""

    for word in words:
        candidate = f"{current} {word}".strip()

        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                parts.append(current)
            current = word

    if current:
        parts.append(current)

    return parts


def _split_table(text: str, max_chars: int) -> list[str]:
    """Split tables by rows while repeating the first row as a header."""
    rows = [row.strip() for row in text.splitlines() if row.strip()]

    if not rows:
        return []

    if len(text) <= max_chars:
        return [text]

    header = rows[0]
    data_rows = rows[1:]

    parts = []
    current_rows = [header]

    for row in data_rows:
        candidate = "\n".join(current_rows + [row])

        if len(candidate) <= max_chars:
            current_rows.append(row)
        else:
            if len(current_rows) > 1:
                parts.append("\n".join(current_rows))

            current_rows = [header, row]

    if current_rows:
        parts.append("\n".join(current_rows))

    return parts


def _make_chunk_id(
    document_id: str,
    section: str | None,
    chunk_index: int,
    text: str,
) -> str:
    raw = f"{document_id}|{section}|{chunk_index}|{text}"
    return sha256(raw.encode("utf-8")).hexdigest()[:24]


def chunk_document(
    document: LoadedDocument,
    metadata: DocumentMetadata,
    classified_blocks: list[ClassifiedBlock],
    max_chars: int = 1800,
) -> list[DocumentChunk]:
    """
    Convert classified document blocks into retrieval-ready chunks.

    Chunks never combine different sections or access levels.
    """
    if max_chars < 200:
        raise ValueError("max_chars must be at least 200")

    if len(document.blocks) != len(classified_blocks):
        raise ValueError(
            "Document blocks and classified blocks do not match"
        )

    if not metadata.document_id:
        raise ValueError("Document ID is required for chunking")

    chunks = []
    current_parts = []
    current_indices = []
    current_types = []
    current_length = 0

    current_section = None
    current_access = None

    def flush():
        nonlocal current_parts
        nonlocal current_indices
        nonlocal current_types
        nonlocal current_length

        if not current_parts:
            return

        chunk_index = len(chunks)
        chunk_text = "\n\n".join(current_parts)

        chunk_id = _make_chunk_id(
            metadata.document_id,
            current_section,
            chunk_index,
            chunk_text,
        )

        chunks.append(
            DocumentChunk(
                chunk_id=chunk_id,
                document_id=metadata.document_id,
                document_title=(
                    metadata.document_title
                    or document.title
                    or document.file_name
                ),
                section=current_section,
                chunk_index=chunk_index,
                text=chunk_text,
                block_types=list(dict.fromkeys(current_types)),
                source_block_indices=list(dict.fromkeys(current_indices)),
                access_level=current_access,
                department=metadata.department,
                document_type=metadata.document_type,
                version=metadata.version,
                status=metadata.status,
                effective_date=(
                    metadata.effective_date.isoformat()
                    if metadata.effective_date else None
                ),
                allowed_roles=metadata.allowed_roles.copy(),
                tags=metadata.tags.copy(),
            )
        )

        current_parts = []
        current_indices = []
        current_types = []
        current_length = 0

    for classified in classified_blocks:
        section = classified.section
        access = classified.access_level

        # Never combine different sections or security classifications.
        if current_parts and (
            section != current_section or access != current_access
        ):
            flush()

        current_section = section
        current_access = access

        if classified.block_type == "table":
            pieces = _split_table(classified.text, max_chars)
        else:
            pieces = _split_paragraph(classified.text, max_chars)

        for piece in pieces:
            additional_length = len(piece) + (
                2 if current_parts else 0
            )

            if current_parts and (
                current_length + additional_length > max_chars
            ):
                flush()

            current_parts.append(piece)
            current_indices.append(classified.index)
            current_types.append(classified.block_type)
            current_length += len(piece) + (
                2 if len(current_parts) > 1 else 0
            )

    flush()

    return chunks
