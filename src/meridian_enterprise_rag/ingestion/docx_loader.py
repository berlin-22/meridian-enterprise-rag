from dataclasses import dataclass
from pathlib import Path

from docx import Document
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph


@dataclass
class DocumentBlock:
    index: int
    block_type: str
    text: str
    style: str | None = None


@dataclass
class LoadedDocument:
    file_name: str
    title: str | None
    author: str | None
    blocks: list[DocumentBlock]


def extract_docx(file_path: Path) -> LoadedDocument:
    """
    Extract paragraphs and tables in their original DOCX order.
    """
    if not file_path.is_file():
        raise FileNotFoundError(f"Document not found: {file_path}")

    if file_path.suffix.lower() != ".docx":
        raise ValueError(f"Unsupported file type: {file_path.suffix}")

    document = Document(file_path)
    blocks: list[DocumentBlock] = []

    body = document.element.body

    for element in body.iterchildren():

        if isinstance(element, CT_P):
            paragraph = Paragraph(element, document)
            text = paragraph.text.strip()

            if text:
                blocks.append(
                    DocumentBlock(
                        index=len(blocks),
                        block_type="paragraph",
                        text=text,
                        style=paragraph.style.name if paragraph.style else None,
                    )
                )

        elif isinstance(element, CT_Tbl):
            table = Table(element, document)
            rows = []

            for row in table.rows:
                cells = [
                    cell.text.strip().replace("\n", " / ")
                    for cell in row.cells
                ]

                rows.append(" | ".join(cells))

            table_text = "\n".join(
                row for row in rows if row.strip()
            )

            if table_text:
                blocks.append(
                    DocumentBlock(
                        index=len(blocks),
                        block_type="table",
                        text=table_text,
                    )
                )

    properties = document.core_properties

    return LoadedDocument(
        file_name=file_path.name,
        title=properties.title or None,
        author=properties.author or None,
        blocks=blocks,
    )
