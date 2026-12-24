from collections import OrderedDict
import json
import re
from typing import Any

from rank_bm25 import BM25Okapi

from meridian_enterprise_rag.core.config import settings
from meridian_enterprise_rag.guardrails.access_control import (
    UserPrincipal,
    authorize_chunk,
)
from meridian_enterprise_rag.ingestion.embeddings import EmbeddingService
from meridian_enterprise_rag.retrieval.query_rewriter import QueryRewriter
from meridian_enterprise_rag.retrieval.semantic_retriever import (
    RetrievedChunk,
    _as_embedding_list,
    allowed_access_levels,
    batch_cosine_similarity,
    cosine_similarity,
)
from meridian_enterprise_rag.retrieval.vector_store import VectorStore


def tokenize(text: str) -> list[str]:
    """Tokenize text while preserving identifiers such as CHG-ERR-17."""
    return re.findall(r"[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)*", text.lower())


class HybridRetriever:
    TOKEN_CACHE_MAX = 5000
    BM25_CACHE_MAX = 32
    CORPUS_CACHE_MAX = 32
    ANN_THRESHOLD = 2000

    def __init__(self, query_rewriter=None):
        self.embedding_service = EmbeddingService()
        self.vector_store = VectorStore()
        self._token_cache: OrderedDict[str, tuple[str, list[str]]] = OrderedDict()
        self._bm25_cache: OrderedDict[tuple[Any, ...], BM25Okapi] = OrderedDict()
        self._corpus_cache: OrderedDict[
            tuple[int, int, str],
            tuple[list[str], list[str], list[dict[str, Any]], list[Any]],
        ] = OrderedDict()

        if query_rewriter is False:
            self.query_rewriter = None
        elif query_rewriter is not None:
            self.query_rewriter = query_rewriter
        elif settings.query_rewriting_enabled:
            self.query_rewriter = QueryRewriter()
        else:
            self.query_rewriter = None

    @staticmethod
    def _ensure_ordered_cache(obj: Any, attr: str) -> OrderedDict:
        cache = getattr(obj, attr, None)
        if not isinstance(cache, OrderedDict):
            cache = OrderedDict(cache) if isinstance(cache, dict) else OrderedDict()
            setattr(obj, attr, cache)
        return cache

    def invalidate_cache(self) -> None:
        """Clear cached tokens, BM25 indexes, and corpus snapshots."""
        for attr in ("_token_cache", "_bm25_cache", "_corpus_cache"):
            cache = getattr(self, attr, None)
            if isinstance(cache, dict):
                cache.clear()

    def _tokenize_cached(self, chunk_id: str, text: str) -> list[str]:
        cache = self._ensure_ordered_cache(self, "_token_cache")
        cached = cache.get(chunk_id)
        if cached is not None and cached[0] == text:
            cache.move_to_end(chunk_id)
            return cached[1]
        tokens = tokenize(text)
        cache[chunk_id] = (text, tokens)
        cache.move_to_end(chunk_id)
        while len(cache) > self.TOKEN_CACHE_MAX:
            cache.popitem(last=False)
        return tokens

    def retrieve(
        self,
        query: str,
        principal: UserPrincipal | None = None,
        top_k: int | None = None,
        metadata_filters: dict[str, Any] | None = None,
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

        retrieval_query = (
            self.query_rewriter.rewrite(query)
            if self.query_rewriter is not None
            else query.strip()
        )

        collection = self.vector_store.collection

        filter_clauses: list[dict[str, Any]] = []
        has_access_level_filter = False
        if metadata_filters:
            has_access_level_filter = "access_level" in metadata_filters
            if any(key.startswith("$") for key in metadata_filters):
                filter_clauses.append(metadata_filters)
            else:
                filter_clauses.extend(
                    {key: value} for key, value in metadata_filters.items()
                )
        if not has_access_level_filter:
            filter_clauses.append({"access_level": {"$in": allowed_levels}})

        where_clause: dict[str, Any] | None = None
        if len(filter_clauses) == 1:
            where_clause = filter_clauses[0]
        elif len(filter_clauses) > 1:
            where_clause = {"$and": filter_clauses}

        count_fn = getattr(collection, "count", None)
        collection_count = count_fn() if callable(count_fn) else None

        query_embedding: Any = None
        if (
            collection_count is not None
            and collection_count > self.ANN_THRESHOLD
            and hasattr(collection, "query")
        ):
            query_embedding = self.embedding_service.embed_query(retrieval_query)
            n_results = min(collection_count, max(k * 10, 100))
            stored = collection.query(
                query_embeddings=[_as_embedding_list(query_embedding)],
                n_results=n_results,
                where=where_clause,
                include=["documents", "metadatas", "embeddings"],
            )
            raw_ids = (stored.get("ids") or [[]])[0]
            raw_documents = (stored.get("documents") or [[]])[0]
            raw_metadatas = (stored.get("metadatas") or [[]])[0]
            raw_embeddings_outer = stored.get("embeddings")
            raw_embeddings = (
                raw_embeddings_outer[0]
                if raw_embeddings_outer is not None and len(raw_embeddings_outer) > 0
                else []
            )
            ids = list(raw_ids) if raw_ids is not None else []
            documents = list(raw_documents) if raw_documents is not None else []
            metadatas = list(raw_metadatas) if raw_metadatas is not None else []
            embeddings = list(raw_embeddings) if raw_embeddings is not None else []
        else:
            corpus_cache = self._ensure_ordered_cache(self, "_corpus_cache")
            corpus_key = (
                (
                    id(collection),
                    collection_count,
                    json.dumps(where_clause, sort_keys=True)
                    if where_clause is not None
                    else "",
                )
                if collection_count is not None
                else None
            )
            cached_corpus = (
                corpus_cache.get(corpus_key) if corpus_key is not None else None
            )
            if cached_corpus is not None:
                corpus_cache.move_to_end(corpus_key)
                ids, documents, metadatas, embeddings = cached_corpus
            else:
                stored = collection.get(
                    where=where_clause,
                    include=["documents", "metadatas", "embeddings"],
                )
                raw_ids = stored.get("ids")
                raw_documents = stored.get("documents")
                raw_metadatas = stored.get("metadatas")
                raw_embeddings = stored.get("embeddings")

                ids = list(raw_ids) if raw_ids is not None else []
                documents = list(raw_documents) if raw_documents is not None else []
                metadatas = list(raw_metadatas) if raw_metadatas is not None else []
                embeddings = list(raw_embeddings) if raw_embeddings is not None else []

                if corpus_key is not None:
                    corpus_cache[corpus_key] = (ids, documents, metadatas, embeddings)
                    corpus_cache.move_to_end(corpus_key)
                    while len(corpus_cache) > self.CORPUS_CACHE_MAX:
                        corpus_cache.popitem(last=False)

        if not ids:
            return []

        authorized_chunks: list[dict[str, Any]] = []
        for idx, (chunk_id, text, metadata) in enumerate(
            zip(ids, documents, metadatas)
        ):
            embedding = embeddings[idx] if idx < len(embeddings) else None
            decision = authorize_chunk(principal=principal, metadata=metadata or {})
            if decision.allowed:
                authorized_chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "text": text,
                        "metadata": metadata or {},
                        "embedding": embedding,
                    }
                )

        if not authorized_chunks:
            return []

        # 1. BM25 lexical ranking over authorized chunks only (including doc title/section metadata)
        tokenized_corpus = [
            self._tokenize_cached(
                chunk["chunk_id"],
                " ".join(
                    part
                    for part in (
                        str(chunk["metadata"].get("document_id") or ""),
                        str(chunk["metadata"].get("document_title") or ""),
                        str(chunk["metadata"].get("section") or ""),
                        chunk["text"] or "",
                    )
                    if part
                ),
            )
            for chunk in authorized_chunks
        ]
        query_tokens = tokenize(retrieval_query)
        if query_tokens and any(tokenized_corpus):
            bm25_cache = self._ensure_ordered_cache(self, "_bm25_cache")
            bm25_key = (
                (
                    id(collection),
                    collection_count,
                    tuple(chunk["chunk_id"] for chunk in authorized_chunks),
                )
                if collection_count is not None
                else None
            )
            bm25 = bm25_cache.get(bm25_key) if bm25_key is not None else None
            if bm25 is not None:
                bm25_cache.move_to_end(bm25_key)
            else:
                bm25 = BM25Okapi(tokenized_corpus)
                if bm25_key is not None:
                    bm25_cache[bm25_key] = bm25
                    bm25_cache.move_to_end(bm25_key)
                    while len(bm25_cache) > self.BM25_CACHE_MAX:
                        bm25_cache.popitem(last=False)
            bm25_scores = bm25.get_scores(query_tokens)
            bm25_order = [
                idx
                for idx in sorted(
                    range(len(authorized_chunks)),
                    key=lambda idx: bm25_scores[idx],
                    reverse=True,
                )
                if bm25_scores[idx] > 0
            ]
        else:
            bm25_order = []

        # 2. Semantic vector ranking over the exact same authorized chunk set
        if query_embedding is None:
            query_embedding = self.embedding_service.embed_query(retrieval_query)
        similarities = batch_cosine_similarity(
            query_embedding,
            [chunk["embedding"] for chunk in authorized_chunks],
        )
        semantic_order = sorted(
            enumerate(similarities),
            key=lambda item: item[1],
            reverse=True,
        )

        # 3. Weighted Reciprocal Rank Fusion (RRF): prioritize dense embeddings
        # while giving BM25 full weight when exact identifiers (e.g. CHG-ERR-17) appear.
        has_identifier = bool(re.search(r"[A-Z]{2,}-[A-Z0-9]{2,}", retrieval_query))
        dense_weight = 1.0
        bm25_weight = 1.0 if has_identifier else 0.5
        rrf_scores: dict[str, float] = {}
        result_data: dict[str, dict[str, Any]] = {}
        rrf_constant = 60

        for rank, index in enumerate(bm25_order, start=1):
            chunk = authorized_chunks[index]
            chunk_id = chunk["chunk_id"]
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + bm25_weight / (
                rrf_constant + rank
            )

        for rank, (index, similarity) in enumerate(semantic_order, start=1):
            chunk = authorized_chunks[index]
            chunk_id = chunk["chunk_id"]
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + dense_weight / (
                rrf_constant + rank
            )
            result_data[chunk_id] = {
                "text": chunk["text"],
                "metadata": chunk["metadata"],
                "distance": 1.0 - similarity,
            }

        ranked_ids = sorted(
            rrf_scores,
            key=rrf_scores.get,
            reverse=True,
        )

        return [
            RetrievedChunk(
                chunk_id=chunk_id,
                text=result_data[chunk_id]["text"],
                metadata=result_data[chunk_id]["metadata"],
                distance=result_data[chunk_id]["distance"],
            )
            for chunk_id in ranked_ids[:k]
        ]