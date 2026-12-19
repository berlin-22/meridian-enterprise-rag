from dataclasses import dataclass, field
from datetime import date
import re

from meridian_enterprise_rag.ingestion.docx_loader import LoadedDocument


@dataclass
class DocumentMetadata:
    document_id: str | None = None
    document_title: str | None = None
    department: str | None = None
    document_type: str | None = None
    version: str | None = None
    status: str | None = None
    created_date: date | None = None
    effective_date: date | None = None
    last_updated: date | None = None
    access_level: str | None = None
    allowed_roles: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    extra_fields: dict[str, str] = field(default_factory=dict)


METADATA_FIELDS = {
    "document_id",
    "document_title",
    "department",
    "document_type",
    "version",
    "status",
    "created_date",
    "effective_date",
    "last_updated",
    "access_level",
    "allowed_roles",
    "tags",
}

KEY_ALIASES = {
    "doc_id": "document_id",
    "title": "document_title",
    "type": "document_type",
    "effective_from": "effective_date",
    "roles": "allowed_roles",
}


def normalize_key(key: str) -> str:
    cleaned = key.strip().lower()
    cleaned = re.sub(r"[\s-]+", "_", cleaned)
    return KEY_ALIASES.get(cleaned, cleaned)


def parse_date(value: str) -> date | None:
    cleaned = value.strip()
    if not cleaned or cleaned.lower() in {"n/a", "na", "none", "-"}:
        return None
    try:
        return date.fromisoformat(cleaned)
    except ValueError:
        return None


def parse_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def extract_metadata(document: LoadedDocument) -> DocumentMetadata:
    """
    Extract key-value metadata rows from the leading document metadata table.
    Original values are retained for fields such as access_level, because they
    may contain section-level classification notes.
    """
    raw_metadata: dict[str, str] = {}
    first_table = next(
        (block for block in document.blocks if block.block_type == "table"),
        None,
    )

    if first_table is not None:
        for line in first_table.text.splitlines():
            if "|" not in line:
                continue
            key, value = line.split("|", 1)
            normalized_key = normalize_key(key)
            if normalized_key in METADATA_FIELDS and normalized_key not in raw_metadata:
                raw_metadata[normalized_key] = value.strip()

    metadata = DocumentMetadata(
        document_id=raw_metadata.get("document_id"),
        document_title=raw_metadata.get("document_title"),
        department=raw_metadata.get("department"),
        document_type=raw_metadata.get("document_type"),
        version=raw_metadata.get("version"),
        status=raw_metadata.get("status"),
        created_date=parse_date(raw_metadata.get("created_date", "")),
        effective_date=parse_date(raw_metadata.get("effective_date", "")),
        last_updated=parse_date(raw_metadata.get("last_updated", "")),
        access_level=raw_metadata.get("access_level"),
        allowed_roles=parse_list(raw_metadata.get("allowed_roles", "")),
        tags=parse_list(raw_metadata.get("tags", "")),
    )
    metadata.extra_fields = {
        key: value for key, value in raw_metadata.items() if key not in METADATA_FIELDS
    }
    return metadata
