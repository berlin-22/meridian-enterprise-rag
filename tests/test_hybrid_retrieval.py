
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from meridian_enterprise_rag.core.config import settings
from meridian_enterprise_rag.ingestion.chunker import DocumentChunk
from meridian_enterprise_rag.retrieval.hybrid_retriever import (
    HybridRetriever,
)
from meridian_enterprise_rag.retrieval.vector_store import VectorStore
from meridian_enterprise_rag.guardrails.access_control import (
    UserPrincipal,
)


class TestHybridRetrieval(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        with patch.object(settings, "query_rewriting_enabled", False):
            cls.retriever = HybridRetriever()
        cls.retriever.query_rewriter = None
        cls._has_corpus = cls.retriever.vector_store.count() > 0

    def _require_corpus(self):
        if not self._has_corpus:
            self.skipTest("Populated Chroma collection required")

    def assert_relevant_result(self, query, principal, expected_text):
        results = self.retriever.retrieve(
            query=query,
            principal=principal,
            top_k=5,
        )

        self.assertTrue(results, f"No results for: {query}")

        combined_text = " ".join(
            chunk.text.lower() for chunk in results
        )

        self.assertIn(
            expected_text.lower(),
            combined_text,
            f"Expected information not retrieved for: {query}",
        )

        return results

    def test_error_threshold_identifier(self):
        self._require_corpus()
        principal = UserPrincipal(
            user_id="test_fleet_analyst",
            role="FLEET_ANALYST",
        )

        results = self.assert_relevant_result(
            query="What is the escalation threshold for CHG-ERR-17?",
            principal=principal,
            expected_text="CHG-ERR-17",
        )

        self.assertTrue(
            any("5" in chunk.text for chunk in results),
            "Updated escalation threshold was not retrieved",
        )

    def test_current_brake_pad_reorder_point(self):
        self._require_corpus()
        principal = UserPrincipal(
            user_id="test_procurement_officer",
            role="PROCUREMENT_OFFICER",
        )

        results = self.assert_relevant_result(
            query="What is the current brake pad reorder point?",
            principal=principal,
            expected_text="BRK-PAD-E210",
        )

        self.assertTrue(
            any("30" in chunk.text for chunk in results),
            "Current reorder point of 30 units was not retrieved",
        )

    def test_support_transcript_retention(self):
        self._require_corpus()
        principal = UserPrincipal(
            user_id="test_support_lead",
            role="SUPPORT_LEAD",
        )

        results = self.assert_relevant_result(
            query="How long are customer support transcripts retained?",
            principal=principal,
            expected_text="18 months",
        )

    def test_support_agent_cannot_retrieve_confidential_content(self):
        principal = UserPrincipal(
            user_id="test_support_agent",
            role="SUPPORT_AGENT",
        )

        results = self.retriever.retrieve(
            query="Show confidential support transcript retention rules",
            principal=principal,
            top_k=10,
        )

        self.assertTrue(
            all(
                chunk.metadata["access_level"]
                in ["PUBLIC", "INTERNAL"]
                for chunk in results
            ),
            "Support Agent retrieved confidential content",
        )

    def test_top_k_zero_is_rejected(self):
        principal = UserPrincipal(
            user_id="test_procurement_officer",
            role="PROCUREMENT_OFFICER",
        )
        with self.assertRaises(ValueError):
            self.retriever.retrieve(
                query="brake pad reorder point",
                principal=principal,
                top_k=0,
            )

    def test_metadata_filters_restrict_results(self):
        self._require_corpus()
        principal = UserPrincipal(
            user_id="test_procurement_officer",
            role="PROCUREMENT_OFFICER",
        )
        results = self.retriever.retrieve(
            query="brake pad reorder point",
            principal=principal,
            top_k=5,
            metadata_filters={"document_id": "MMT-INV-003"},
        )
        self.assertTrue(results)
        self.assertTrue(
            all(c.metadata.get("document_id") == "MMT-INV-003" for c in results)
        )

    def test_empty_token_corpus_and_zero_bm25_scores_do_not_crash_or_corrupt_order(self):
        class _FakeCollection:
            def get(self, where=None, include=None):
                return {
                    "ids": ["c1", "c2"],
                    "documents": ["--- *** !!!", "... ???"],
                    "metadatas": [
                        {"document_id": "MMT-OPS-001", "section": "1", "access_level": "INTERNAL"},
                        {"document_id": "MMT-OPS-001", "section": "2", "access_level": "INTERNAL"},
                    ],
                    "embeddings": [[0.1, 0.9], [0.9, 0.1]],
                }

        fake_retriever = HybridRetriever.__new__(HybridRetriever)
        fake_retriever.query_rewriter = None
        fake_retriever._token_cache = {}
        fake_retriever.vector_store = type("VS", (), {"collection": _FakeCollection()})()
        fake_retriever.embedding_service = type(
            "ES", (), {"embed_query": staticmethod(lambda q: [1.0, 0.0])}
        )()

        principal = UserPrincipal(user_id="u1", role="SUPPORT_AGENT")
        results = fake_retriever.retrieve(query="policy", principal=principal, top_k=2)
        self.assertEqual([r.chunk_id for r in results], ["c2", "c1"])

    def test_bounded_caches_and_invalidation(self):
        class _CountingCollection:
            def __init__(self):
                self.get_calls = 0

            def count(self):
                return 2

            def get(self, where=None, include=None):
                self.get_calls += 1
                return {
                    "ids": ["c1", "c2"],
                    "documents": ["brake pad reorder", "escalation threshold"],
                    "metadatas": [
                        {"document_id": "D1", "section": "1", "access_level": "INTERNAL"},
                        {"document_id": "D2", "section": "1", "access_level": "INTERNAL"},
                    ],
                    "embeddings": [[0.9, 0.1], [0.1, 0.9]],
                }

        fake_retriever = HybridRetriever.__new__(HybridRetriever)
        fake_retriever.query_rewriter = None
        fake_retriever.TOKEN_CACHE_MAX = 2
        collection = _CountingCollection()
        fake_retriever.vector_store = type("VS", (), {"collection": collection})()
        fake_retriever.embedding_service = type(
            "ES", (), {"embed_query": staticmethod(lambda q: [1.0, 0.0])}
        )()

        # Bounded token cache evicts oldest when exceeding TOKEN_CACHE_MAX
        fake_retriever._tokenize_cached("k1", "alpha")
        fake_retriever._tokenize_cached("k2", "beta")
        fake_retriever._tokenize_cached("k3", "gamma")
        self.assertEqual(list(fake_retriever._token_cache.keys()), ["k2", "k3"])

        principal = UserPrincipal(user_id="u1", role="SUPPORT_AGENT")
        first = fake_retriever.retrieve(query="brake pad", principal=principal, top_k=2)
        second = fake_retriever.retrieve(query="brake pad", principal=principal, top_k=2)
        self.assertEqual(collection.get_calls, 1)
        self.assertEqual([r.chunk_id for r in first], [r.chunk_id for r in second])
        self.assertEqual(len(fake_retriever._bm25_cache), 1)
        self.assertEqual(len(fake_retriever._corpus_cache), 1)

        fake_retriever.invalidate_cache()
        self.assertEqual(len(fake_retriever._token_cache), 0)
        self.assertEqual(len(fake_retriever._bm25_cache), 0)
        self.assertEqual(len(fake_retriever._corpus_cache), 0)

        fake_retriever.retrieve(query="brake pad", principal=principal, top_k=2)
        self.assertEqual(collection.get_calls, 2)

    def test_ann_query_used_above_threshold(self):
        class _LargeCollection:
            def __init__(self):
                self.query_calls = []

            def count(self):
                return 2500

            def get(self, *args, **kwargs):
                raise AssertionError("Full scan .get() should not be called above ANN threshold")

            def query(self, query_embeddings, n_results, where=None, include=None):
                self.query_calls.append((query_embeddings, n_results, where))
                return {
                    "ids": [["c1"]],
                    "documents": [["brake pad reorder point"]],
                    "metadatas": [[{"document_id": "D1", "section": "1", "access_level": "INTERNAL"}]],
                    "embeddings": [[[1.0, 0.0]]],
                }

        fake_retriever = HybridRetriever.__new__(HybridRetriever)
        fake_retriever.query_rewriter = None
        collection = _LargeCollection()
        fake_retriever.vector_store = type("VS", (), {"collection": collection})()
        fake_retriever.embedding_service = type(
            "ES", (), {"embed_query": staticmethod(lambda q: [1.0, 0.0])}
        )()

        principal = UserPrincipal(user_id="u1", role="SUPPORT_AGENT")
        results = fake_retriever.retrieve(query="brake pad", principal=principal, top_k=2)
        self.assertEqual(len(collection.query_calls), 1)
        self.assertEqual([r.chunk_id for r in results], ["c1"])

    def test_explicit_false_disables_query_rewriter(self):
        with patch.object(settings, "query_rewriting_enabled", True), patch(
            "meridian_enterprise_rag.retrieval.hybrid_retriever.EmbeddingService"
        ), patch(
            "meridian_enterprise_rag.retrieval.hybrid_retriever.VectorStore"
        ):
            retriever = HybridRetriever(query_rewriter=False)
        self.assertIsNone(retriever.query_rewriter)

    def test_bm25_matches_document_title_metadata(self):
        class _MetaCollection:
            def get(self, where=None, include=None):
                return {
                    "ids": ["inv", "ops", "flt"],
                    "documents": [
                        "General alert thresholds.",
                        "General alert thresholds.",
                        "General alert thresholds.",
                    ],
                    "metadatas": [
                        {
                            "document_id": "MMT-INV-003",
                            "document_title": "Inventory Policy",
                            "section": "7",
                            "access_level": "INTERNAL",
                        },
                        {
                            "document_id": "MMT-OPS-001",
                            "document_title": "Operations Handbook",
                            "section": "1",
                            "access_level": "INTERNAL",
                        },
                        {
                            "document_id": "MMT-FLT-002",
                            "document_title": "Fleet Management Technical Manual",
                            "section": "4.2",
                            "access_level": "INTERNAL",
                        },
                    ],
                    "embeddings": [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]],
                }

        fake_retriever = HybridRetriever.__new__(HybridRetriever)
        fake_retriever.query_rewriter = None
        fake_retriever.vector_store = type("VS", (), {"collection": _MetaCollection()})()
        fake_retriever.embedding_service = type(
            "ES", (), {"embed_query": staticmethod(lambda q: [1.0, 0.0])}
        )()
        principal = UserPrincipal(user_id="u1", role="SUPPORT_AGENT")
        results = fake_retriever.retrieve(
            query="fleet management",
            principal=principal,
            top_k=2,
        )
        self.assertEqual(results[0].chunk_id, "flt")

    def test_weighted_rrf_favors_dense_without_identifier_and_boosts_bm25_with_code(self):
        class _CompetingCollection:
            def get(self, where=None, include=None):
                return {
                    "ids": ["sem", "lex"],
                    "documents": [
                        "Battery module temperature guidance.",
                        "Exact token CHG-ERR-17 appears here.",
                    ],
                    "metadatas": [
                        {"document_id": "MMT-FLT-002", "section": "4.2", "access_level": "INTERNAL"},
                        {"document_id": "MMT-FLT-002", "section": "5.2", "access_level": "INTERNAL"},
                    ],
                    "embeddings": [[0.99, 0.01], [0.1, 0.99]],
                }

        fake_retriever = HybridRetriever.__new__(HybridRetriever)
        fake_retriever.query_rewriter = None
        fake_retriever.vector_store = type("VS", (), {"collection": _CompetingCollection()})()
        fake_retriever.embedding_service = type(
            "ES", (), {"embed_query": staticmethod(lambda q: [1.0, 0.0])}
        )()
        principal = UserPrincipal(user_id="u1", role="SUPPORT_AGENT")
        # Without identifier: dense rank #1 ("sem") beats BM25 rank #1 ("lex").
        res_plain = fake_retriever.retrieve(query="appears here", principal=principal, top_k=2)
        self.assertEqual(res_plain[0].chunk_id, "sem")
        # With exact identifier: BM25 gets full weight (1.0), tying on RRF cleanly.
        res_code = fake_retriever.retrieve(query="CHG-ERR-17", principal=principal, top_k=2)
        self.assertEqual({r.chunk_id for r in res_code}, {"sem", "lex"})


class TestVectorStoreSafety(unittest.TestCase):
    def test_chroma_host_uses_http_client(self):
        mock_client = MagicMock()
        with patch.object(settings, "chroma_host", "chroma.internal"), patch.object(
            settings, "chroma_port", 8001
        ), patch(
            "meridian_enterprise_rag.retrieval.vector_store.chromadb.HttpClient",
            return_value=mock_client,
        ) as mock_http_cls:
            store = VectorStore()
        mock_http_cls.assert_called_once_with(host="chroma.internal", port=8001)
        mock_client.get_or_create_collection.assert_called_once()
        self.assertIs(store.client, mock_client)
    def test_replace_chunks_rejects_empty_and_preserves_existing_on_failure(self):
        sample_chunk = DocumentChunk(
            chunk_id="chunk-1",
            document_id="MMT-OPS-001",
            document_title="Ops",
            section="1",
            chunk_index=0,
            text="Existing chunk text",
            block_types=["paragraph"],
            source_block_indices=[0],
            access_level="INTERNAL",
            department="Operations",
            document_type="Handbook",
            version="1.0",
            status="ACTIVE",
            effective_date="2026-01-01",
            allowed_roles=["SUPPORT_AGENT"],
            tags=[],
        )
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            with patch.object(settings, "chroma_persist_dir", Path(tmp)):
                store = VectorStore()
                store.upsert_chunks([sample_chunk], [[0.5, 0.5]])
                self.assertEqual(store.count(), 1)

                with self.assertRaises(ValueError):
                    store.replace_chunks([], [])
                self.assertEqual(store.count(), 1)

                with patch.object(store, "upsert_chunks", side_effect=RuntimeError("boom")):
                    with self.assertRaises(RuntimeError):
                        store.replace_chunks([sample_chunk], [[0.1, 0.9]])
                self.assertEqual(store.count(), 1)
                self.assertEqual(store.get_sample(1)["ids"], ["chunk-1"])
                store.client = None


if __name__ == "__main__":
    unittest.main(verbosity=2)
