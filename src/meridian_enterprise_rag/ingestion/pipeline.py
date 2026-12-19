from __future__ import annotations

import argparse
from pathlib import Path

from meridian_enterprise_rag.core.config import settings
from meridian_enterprise_rag.ingestion.chunker import DocumentChunk, chunk_document
from meridian_enterprise_rag.ingestion.classification import classify_document
from meridian_enterprise_rag.ingestion.docx_loader import extract_docx
from meridian_enterprise_rag.ingestion.embeddings import EmbeddingService
from meridian_enterprise_rag.ingestion.metadata import extract_metadata
from meridian_enterprise_rag.retrieval.vector_store import VectorStore


def ingest_directory(source_dir: Path | None = None) -> int:
    """Load, classify, chunk, embed, and store all .docx files in source_dir."""
    target_dir = (
        Path(source_dir)
        if source_dir is not None
        else Path(settings.source_documents_dir)
    )
    if not target_dir.is_dir():
        raise FileNotFoundError(f"Source directory not found: {target_dir}")

    docx_files = sorted(target_dir.glob("*.docx"))
    if not docx_files:
        raise FileNotFoundError(f"No .docx files found in: {target_dir}")

    all_chunks: list[DocumentChunk] = []
    for file_path in docx_files:
        document = extract_docx(file_path)
        metadata = extract_metadata(document)
        classified = classify_document(document, metadata.access_level)
        all_chunks.extend(chunk_document(document, metadata, classified))

    embeddings = EmbeddingService().embed_documents(
        [chunk.text for chunk in all_chunks]
    )
    vector_store = VectorStore()
    vector_store.replace_chunks(all_chunks, embeddings)
    return vector_store.count()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Ingest .docx documents into the Chroma vector store.",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=None,
        help="Directory containing .docx files (defaults to settings.source_documents_dir).",
    )
    args = parser.parse_args(argv)
    count = ingest_directory(args.source_dir)
    print(f"Stored {count} chunks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
