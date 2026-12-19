from __future__ import annotations

__all__ = ["ingest_directory"]


def __getattr__(name: str):
    if name == "ingest_directory":
        from meridian_enterprise_rag.ingestion.pipeline import ingest_directory

        return ingest_directory
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
