
from dataclasses import dataclass
from typing import Any

import numpy as np

from meridian_enterprise_rag.core.config import settings
from meridian_enterprise_rag.guardrails.access_control import (
    CLASSIFICATION_RANK,
    ROLE_POLICIES,
    UserPrincipal,
    authorize_chunk,
    normalize_role,
)
from meridian_enterprise_rag.ingestion.embeddings import EmbeddingService
from meridian_enterprise_rag.retrieval.vector_store import VectorStore


def allowed_access_levels(principal: UserPrincipal) -> list[str]:
    """Return classification tiers at or below the principal's maximum level."""
    policy = ROLE_POLICIES.get(normalize_role(principal.role))
    if policy is None:
        return []
    user_max = CLASSIFICATION_RANK[policy.max_classification]
    return [level for level, rank in CLASSIFICATION_RANK.items() if rank <= user_max]


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    metadata: dict[str, Any]
    distance: float


def cosine_similarity(vec_a: Any, vec_b: Any) -> float:
    """Calculate cosine similarity between two embedding vectors."""
    if vec_a is None or vec_b is None:
        return 0.0

    a = np.asarray(vec_a, dtype=np.float64)
    b = np.asarray(vec_b, dtype=np.float64)

    if a.ndim != 1 or b.ndim != 1 or a.size == 0 or a.size != b.size:
        return 0.0

    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return float(np.dot(a, b) / (norm_a * norm_b))


def batch_cosine_similarity(query_vec: Any, doc_vecs: list[Any]) -> list[float]:
    """Calculate vectorized cosine similarity between one query vector and many document vectors."""
    if not doc_vecs or query_vec is None:
        return [0.0] * len(doc_vecs)

    q = np.asarray(query_vec, dtype=np.float64)
    if q.ndim != 1 or q.size == 0:
        return [0.0] * len(doc_vecs)

    q_norm = float(np.linalg.norm(q))
    if q_norm == 0.0:
        return [0.0] * len(doc_vecs)

    try:
        mat = np.asarray(doc_vecs, dtype=np.float64)
    except (ValueError, TypeError):
        return [cosine_similarity(q, v) for v in doc_vecs]

    if mat.ndim != 2 or mat.shape[1] != q.size:
        return [cosine_similarity(q, v) for v in doc_vecs]

    norms = np.linalg.norm(mat, axis=1)
    dots = mat @ q
    sims = np.zeros(len(doc_vecs), dtype=np.float64)
    nonzero = norms > 0.0
    sims[nonzero] = dots[nonzero] / (norms[nonzero] * q_norm)
    return sims.tolist()


def _as_embedding_list(vec: Any) -> list[float]:
    return vec.tolist() if hasattr(vec, "tolist") else list(vec)


class SemanticRetriever:
    ANN_THRESHOLD = 2000

    def __init__(self):
        self.embedding_service = EmbeddingService()
        self.vector_store = VectorStore()

    def retrieve(
        self,
        query: str,
        principal: UserPrincipal | None = None,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:

        if not query or not query.strip():
            raise ValueError("Query cannot be empty")

        if principal is None:
            raise ValueError("Authenticated UserPrincipal must be provided")

        k = settings.retrieval_top_k if top_k is None else top_k

        if k < 1:
            raise ValueError("top_k must be at least 1")

        allowed_levels = allowed_access_levels(principal)
        if not allowed_levels:
            return []

        collection = self.vector_store.collection
        where_clause = {"access_level": {"$in": allowed_levels}}
        count_fn = getattr(collection, "count", None)
        total_count = count_fn() if callable(count_fn) else None

        query_embedding: Any = None
        if (
            total_count is not None
            and total_count > self.ANN_THRESHOLD
            and hasattr(collection, "query")
        ):
            query_embedding = self.embedding_service.embed_query(query)
            n_results = min(total_count, max(k * 5, 50))
            stored = collection.query(
                query_embeddings=[_as_embedding_list(query_embedding)],
                n_results=n_results,
                where=where_clause,
                include=["documents", "metadatas", "embeddings"],
            )
            ids = (stored.get("ids") or [[]])[0]
            documents = (stored.get("documents") or [[]])[0]
            metadatas = (stored.get("metadatas") or [[]])[0]
            raw_embeddings = stored.get("embeddings")
            embeddings = (
                raw_embeddings[0]
                if raw_embeddings is not None and len(raw_embeddings) > 0
                else []
            )
        else:
            # 1. Load candidate chunks filtered by max allowed classification tier.
            stored = collection.get(
                where=where_clause,
                include=["documents", "metadatas", "embeddings"],
            )
            ids = stored.get("ids") or []
            documents = stored.get("documents") or []
            metadatas = stored.get("metadatas") or []
            embeddings = stored.get("embeddings")

        if not ids:
            return []

        if documents is None or metadatas is None:
            return []

        # 2. Authorize every chunk before semantic ranking.
        authorized_chunks = []

        for index, (chunk_id, text, metadata) in enumerate(
            zip(ids, documents, metadatas, strict=True)
        ):
            metadata = metadata or {}

            decision = authorize_chunk(
                principal=principal,
                metadata=metadata,
            )

            if not decision.allowed:
                continue

            embedding = (
                embeddings[index]
                if embeddings is not None and index < len(embeddings)
                else None
            )

            if embedding is None:
                continue

            authorized_chunks.append(
                {
                    "chunk_id": chunk_id,
                    "text": text,
                    "metadata": metadata,
                    "embedding": embedding,
                }
            )

        if not authorized_chunks:
            return []

        # 3. Embed the query (if not already computed for ANN query).
        if query_embedding is None:
            query_embedding = self.embedding_service.embed_query(query)

        # 4. Calculate vectorized similarity only against authorized chunks.
        similarities = batch_cosine_similarity(
            query_embedding,
            [chunk["embedding"] for chunk in authorized_chunks],
        )
        scored_chunks = [
            (
                similarity,
                RetrievedChunk(
                    chunk_id=chunk["chunk_id"],
                    text=chunk["text"],
                    metadata=chunk["metadata"],
                    distance=1.0 - similarity,
                ),
            )
            for chunk, similarity in zip(authorized_chunks, similarities, strict=True)
        ]

        # 5. Return the highest-scoring authorized chunks.
        scored_chunks.sort(
            key=lambda item: item[0],
            reverse=True,
        )

        return [
            chunk
            for _, chunk in scored_chunks[:k]
        ]
