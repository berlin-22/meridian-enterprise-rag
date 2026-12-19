
import unittest

import numpy as np

from meridian_enterprise_rag.guardrails.access_control import UserPrincipal
from meridian_enterprise_rag.retrieval.semantic_retriever import (
    SemanticRetriever,
    cosine_similarity,
)


class TestSemanticRetrieval(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.retriever = SemanticRetriever()
        cls._has_corpus = cls.retriever.vector_store.count() > 0

    def test_procurement_officer_retrieves_current_reorder_point(self):
        if not self._has_corpus:
            self.skipTest("Populated Chroma collection required")
        principal = UserPrincipal(
            user_id="test-procurement",
            role="PROCUREMENT_OFFICER",
        )

        results = self.retriever.retrieve(
            query="What is the current brake pad reorder point?",
            principal=principal,
            top_k=5,
        )

        self.assertTrue(results, "No relevant chunks retrieved")

        combined_text = " ".join(
            chunk.text.lower() for chunk in results
        )

        self.assertIn("brk-pad-e210", combined_text)
        self.assertIn("30", combined_text)

        for chunk in results:
            self.assertTrue(
                chunk.metadata["access_level"]
                in {"PUBLIC", "INTERNAL", "CONFIDENTIAL"}
            )

    def test_support_agent_cannot_retrieve_confidential_chunks(self):
        principal = UserPrincipal(
            user_id="test-support-agent",
            role="SUPPORT_AGENT",
        )

        results = self.retriever.retrieve(
            query="Show confidential fleet diagnostic parameters",
            principal=principal,
            top_k=10,
        )

        for chunk in results:
            self.assertNotIn(
                chunk.metadata["access_level"],
                {"CONFIDENTIAL", "RESTRICTED"},
            )

    def test_missing_principal_is_rejected(self):
        with self.assertRaises(ValueError):
            self.retriever.retrieve(
                query="What is the current brake pad reorder point?",
                principal=None,
            )

    def test_empty_query_is_rejected(self):
        principal = UserPrincipal(
            user_id="test-procurement",
            role="PROCUREMENT_OFFICER",
        )

        with self.assertRaises(ValueError):
            self.retriever.retrieve(
                query=" ",
                principal=principal,
            )

    def test_invalid_top_k_is_rejected(self):
        principal = UserPrincipal(
            user_id="test-procurement",
            role="PROCUREMENT_OFFICER",
        )

        with self.assertRaises(ValueError):
            self.retriever.retrieve(
                query="brake pad reorder point",
                principal=principal,
                top_k=0,
            )

    def test_cosine_similarity_numpy_vectors_and_edge_cases(self):
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], np.array([1.0, 0.0])), 1.0)
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0)
        self.assertEqual(cosine_similarity(None, [1.0, 0.0]), 0.0)
        self.assertEqual(cosine_similarity([0.0, 0.0], [1.0, 0.0]), 0.0)
        self.assertEqual(cosine_similarity([1.0], [1.0, 2.0]), 0.0)

    def test_semantic_retriever_uses_ann_query_above_threshold(self):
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
                    "ids": [["c1", "c2"]],
                    "documents": [["low match", "best match"]],
                    "metadatas": [[
                        {"document_id": "D1", "section": "1", "access_level": "INTERNAL"},
                        {"document_id": "D2", "section": "1", "access_level": "INTERNAL"},
                    ]],
                    "embeddings": [[[0.1, 0.9], [0.99, 0.01]]],
                }

        fake_retriever = SemanticRetriever.__new__(SemanticRetriever)
        collection = _LargeCollection()
        fake_retriever.vector_store = type("VS", (), {"collection": collection})()
        fake_retriever.embedding_service = type(
            "ES", (), {"embed_query": staticmethod(lambda q: [1.0, 0.0])}
        )()

        principal = UserPrincipal(user_id="u1", role="SUPPORT_AGENT")
        results = fake_retriever.retrieve(query="brake pad", principal=principal, top_k=2)
        self.assertEqual(len(collection.query_calls), 1)
        self.assertEqual([r.chunk_id for r in results], ["c2", "c1"])


if __name__ == "__main__":
    unittest.main()
