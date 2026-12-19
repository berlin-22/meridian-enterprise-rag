
import re
from dataclasses import dataclass

from meridian_enterprise_rag.ingestion.docx_loader import LoadedDocument


CLASSIFICATION_RANK = {
    "PUBLIC": 0,
    "INTERNAL": 1,
    "CONFIDENTIAL": 2,
    "RESTRICTED": 3,
}

CLASSIFICATION_PATTERN = re.compile(
    r"\b(PUBLIC|INTERNAL|CONFIDENTIAL|RESTRICTED)\b",
    re.IGNORECASE,
)

SECTION_OVERRIDE_PATTERN = re.compile(
    r"sections?\s+([\d.]+(?:(?:\s*,\s*(?:and\s+)?|\s+and\s+)[\d.]+)*)\s+"
    r"(?:are|is)\s+"
    r"(PUBLIC|INTERNAL|CONFIDENTIAL|RESTRICTED)",
    re.IGNORECASE,
)


@dataclass
class ClassifiedBlock:
    index: int
    section: str | None
    block_type: str
    text: str
    access_level: str


def _highest_classification(*levels: str) -> str:
    valid = [
        level.upper()
        for level in levels
        if level and level.upper() in CLASSIFICATION_RANK
    ]
    return max(valid, key=CLASSIFICATION_RANK.get) if valid else "INTERNAL"


def _metadata_section_overrides(
    access_level: str | None,
) -> dict[str, str]:
    if not access_level:
        return {}

    overrides: dict[str, str] = {}

    for match in SECTION_OVERRIDE_PATTERN.finditer(access_level):
        numbers = re.findall(r"\d+(?:\.\d+)*", match.group(1))
        level = match.group(2).upper()

        for number in numbers:
            overrides[number] = level

    return overrides


def _section_default(
    section: str | None,
    base_level: str,
    overrides: dict[str, str],
) -> str:
    """Use the most specific explicit section override, otherwise inherit."""
    if not section:
        return base_level

    parts = section.split(".")

    for index in range(len(parts), 0, -1):
        parent = ".".join(parts[:index])

        if parent in overrides:
            # An explicit lower classification is allowed by policy.
            return overrides[parent]

    return base_level


def _heading_section(block) -> str | None:
    if not block.style:
        return None

    if not block.style.lower().startswith("heading"):
        return None

    match = re.match(r"^\s*(\d+(?:\.\d+)*)[.)]?\s+", block.text)
    return match.group(1) if match else None


def _classification_marker(text: str) -> str | None:
    if not re.search(r"\bclassification\s*:", text, re.IGNORECASE):
        return None

    levels = CLASSIFICATION_PATTERN.findall(text)

    if not levels:
        return None

    # If a marker describes multiple classifications in one block,
    # use the highest classification until a later explicit marker.
    return _highest_classification(*levels)


def classify_document(
    document: LoadedDocument,
    document_access_level: str | None,
) -> list[ClassifiedBlock]:

    raw_level = (document_access_level or "").strip()
    if not raw_level:
        base_level = "INTERNAL"
    else:
        without_overrides = SECTION_OVERRIDE_PATTERN.sub("", raw_level)
        base_match = CLASSIFICATION_PATTERN.search(without_overrides)
        if not base_match:
            raise ValueError(
                f"Invalid document access_level: {document_access_level!r}"
            )
        base_level = base_match.group(1).upper()

    overrides = _metadata_section_overrides(document_access_level)

    results: list[ClassifiedBlock] = []
    current_section = None
    active_marker = None

    for block in document.blocks:
        heading = _heading_section(block)

        if heading:
            current_section = heading
            active_marker = None

        section_level = _section_default(
            current_section,
            base_level,
            overrides,
        )

        marker = _classification_marker(block.text)

        if marker:
            # The marker itself is classified conservatively.
            level = marker
            active_marker = marker
        elif active_marker:
            # A marker applies to following blocks in this section.
            level = active_marker
        else:
            level = section_level

        results.append(
            ClassifiedBlock(
                index=block.index,
                section=current_section,
                block_type=block.block_type,
                text=block.text,
                access_level=level,
            )
        )

    return results
