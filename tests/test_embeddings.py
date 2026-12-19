import unittest
from unittest.mock import MagicMock, patch

import httpx
import numpy as np

from meridian_enterprise_rag.ingestion.embeddings import EmbeddingService


def _mock_response(status_code: int, payload: dict) -> httpx.Response:
    request = httpx.Request("POST", "https://example.test/embeddings")
    return httpx.Response(status_code=status_code, json=payload, request=request)


class TestEmbeddingService(unittest.TestCase):
    def test_embed_documents_batches_sorts_and_normalizes(self):
        captured_payloads = []

        def fake_post(url, headers=None, json=None):
            captured_payloads.append((url, headers, json))
            n = len(json["input"])
            # Return reversed index order and non-unit vectors
            return _mock_response(
                200,
                {
                    "data": [
                        {"index": i, "embedding": [3.0, 4.0]}
                        for i in reversed(range(n))
                    ]
                },
            )

        mock_client = MagicMock(spec=httpx.Client)
        mock_client.post.side_effect = fake_post

        service = EmbeddingService(
            model_name="gemini-embedding-001",
            api_key="test-key",
            base_url="https://example.test/openai/",
            dimensions=768,
            client=mock_client,
        )
        texts = [f"doc {i}" for i in range(35)]
        vectors = service.embed_documents(texts)

        self.assertEqual(len(vectors), 35)
        self.assertEqual(len(captured_payloads), 2)
        self.assertEqual(captured_payloads[0][0], "https://example.test/openai/embeddings")
        self.assertEqual(captured_payloads[0][2]["dimensions"], 768)
        self.assertEqual(len(captured_payloads[0][2]["input"]), 32)
        self.assertEqual(len(captured_payloads[1][2]["input"]), 3)
        for vec in vectors:
            self.assertAlmostEqual(float(np.linalg.norm(vec)), 1.0, places=5)
            self.assertAlmostEqual(vec[0], 0.6, places=5)
            self.assertAlmostEqual(vec[1], 0.8, places=5)

    def test_embed_query_retries_on_429(self):
        mock_client = MagicMock(spec=httpx.Client)
        mock_client.post.side_effect = [
            _mock_response(429, {"error": "rate_limited"}),
            _mock_response(200, {"data": [{"index": 0, "embedding": [0.0, 2.0]}]}),
        ]
        service = EmbeddingService(
            model_name="gemini-embedding-001",
            api_key="test-key",
            base_url="https://example.test",
            dimensions=768,
            client=mock_client,
        )
        with patch("meridian_enterprise_rag.ingestion.embeddings.time.sleep"):
            vec = service.embed_query("brake pad")

        self.assertEqual(mock_client.post.call_count, 2)
        self.assertAlmostEqual(vec[0], 0.0, places=5)
        self.assertAlmostEqual(vec[1], 1.0, places=5)

    def test_missing_api_key_raises_clear_error(self):
        mock_client = MagicMock(spec=httpx.Client)
        service = EmbeddingService(
            model_name="gemini-embedding-001",
            api_key="",
            base_url="https://example.test",
            client=mock_client,
        )
        with self.assertRaises(RuntimeError):
            service.embed_query("hello")
        mock_client.post.assert_not_called()

    def test_empty_documents_returns_empty_list(self):
        mock_client = MagicMock(spec=httpx.Client)
        service = EmbeddingService(api_key="", client=mock_client)
        self.assertEqual(service.embed_documents([]), [])
        mock_client.post.assert_not_called()


if __name__ == "__main__":
    unittest.main()
