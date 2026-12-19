
from pathlib import Path

import chromadb

from meridian_enterprise_rag.core.config import settings
from meridian_enterprise_rag.ingestion.chunker import DocumentChunk


class VectorStore:
    def __init__(self):
        chroma_host = getattr(settings, "chroma_host", None)
        if isinstance(chroma_host, str):
            chroma_host = chroma_host.strip() or None

        if chroma_host:
            self.client = chromadb.HttpClient(
                host=chroma_host,
                port=getattr(settings, "chroma_port", 8001),
            )
        else:
            persist_dir = Path(settings.chroma_persist_dir)
            persist_dir.mkdir(parents=True, exist_ok=True)

            self.client = chromadb.PersistentClient(
                path=str(persist_dir)
            )

        self.collection = self.client.get_or_create_collection(
            name=settings.chroma_collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @staticmethod
    def _to_chroma_metadata(chunk: DocumentChunk) -> dict:
        return {
            "document_id": chunk.document_id,
            "document_title": chunk.document_title,
            "section": chunk.section or "",
            "chunk_index": chunk.chunk_index,
            "block_types": ",".join(chunk.block_types),
            "source_block_indices": ",".join(
                str(index) for index in chunk.source_block_indices
            ),
            "access_level": chunk.access_level,
            "department": chunk.department or "",
            "document_type": chunk.document_type or "",
            "version": chunk.version or "",
            "status": chunk.status or "",
            "effective_date": chunk.effective_date or "",
            "allowed_roles": ",".join(chunk.allowed_roles),
            "tags": ",".join(chunk.tags),
        }

    def clear(self) -> None:
        existing = self.collection.get(include=[])

        existing_ids = existing.get("ids", [])

        if existing_ids:
            self.collection.delete(ids=existing_ids)

        remaining = self.collection.count()

        if remaining != 0:
            raise RuntimeError(
                f"Collection cleanup failed. "
                f"{remaining} records remain."
            )

    def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError(
                "Chunk count and embedding count do not match."
            )

        if not chunks:
            return

        chunk_ids = [chunk.chunk_id for chunk in chunks]

        if len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError(
                "Duplicate chunk IDs detected."
            )

        self.collection.upsert(
            ids=chunk_ids,
            documents=[chunk.text for chunk in chunks],
            embeddings=embeddings,
            metadatas=[
                self._to_chroma_metadata(chunk)
                for chunk in chunks
            ],
        )

    def replace_chunks(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> None:
        """
        Full corpus rebuild:
        1. Validate incoming data.
        2. Remove existing records.
        3. Verify collection is empty.
        4. Insert the new corpus.
        5. Verify stored count.
        """

        if not chunks:
            raise ValueError("Cannot replace corpus with an empty chunk list.")

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Chunk count and embedding count do not match."
            )

        chunk_ids = [chunk.chunk_id for chunk in chunks]

        if len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError(
                "Duplicate chunk IDs detected."
            )

        snapshot = self.collection.get(
            include=["documents", "metadatas", "embeddings"],
        )
        snapshot_ids = list(snapshot.get("ids") or [])
        raw_snapshot_embeddings = snapshot.get("embeddings")
        incoming_dim = len(embeddings[0])
        existing_dim = (
            len(raw_snapshot_embeddings[0])
            if raw_snapshot_embeddings is not None and len(raw_snapshot_embeddings) > 0
            else None
        )
        recreated = False
        if existing_dim is not None and existing_dim != incoming_dim:
            # Chroma locks HNSW dimensionality per collection; recreate on dimension change.
            self.client.delete_collection(name=settings.chroma_collection_name)
            self.collection = self.client.get_or_create_collection(
                name=settings.chroma_collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            recreated = True
        else:
            self.clear()

        try:
            self.upsert_chunks(chunks, embeddings)

            stored_count = self.count()

            if stored_count != len(chunks):
                raise RuntimeError(
                    f"Full rebuild verification failed. "
                    f"Expected {len(chunks)}, found {stored_count}."
                )
        except Exception:
            if snapshot_ids:
                # Restore previous corpus if rebuild failed after clear/recreate.
                if recreated:
                    self.client.delete_collection(name=settings.chroma_collection_name)
                    self.collection = self.client.get_or_create_collection(
                        name=settings.chroma_collection_name,
                        metadata={"hnsw:space": "cosine"},
                    )
                else:
                    self.clear()
                restored_embeddings = (
                    [
                        emb.tolist() if hasattr(emb, "tolist") else emb
                        for emb in raw_snapshot_embeddings
                    ]
                    if raw_snapshot_embeddings is not None
                    else None
                )
                self.collection.upsert(
                    ids=snapshot_ids,
                    documents=list(snapshot.get("documents") or []),
                    embeddings=restored_embeddings,
                    metadatas=list(snapshot.get("metadatas") or []),
                )
            raise

    def count(self) -> int:
        return self.collection.count()

    def get_sample(self, limit: int = 3) -> dict:
        return self.collection.get(
            limit=limit,
            include=["documents", "metadatas"],
        )
