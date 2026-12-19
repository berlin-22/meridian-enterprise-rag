import unittest
from unittest.mock import patch

import httpx

from meridian_enterprise_rag.core.config import settings
from meridian_enterprise_rag.retrieval.query_rewriter import QueryRewriter


class TestQueryRewriter(unittest.TestCase):
    def setUp(self):
        self.rewriter = QueryRewriter(
            api_key="test-api-key",
            model="test-model",
            timeout=5,
        )

    def tearDown(self):
        self.rewriter.close()

    def mock_api_response(
        self,
        content: str,
        url: str = QueryRewriter.API_URL,
        status_code: int = 200,
    ) -> httpx.Response:
        request = httpx.Request("POST", url)
        return httpx.Response(
            status_code,
            json={"choices": [{"message": {"content": content}}]},
            request=request,
        )

    def test_successful_rewriting(self):
        with patch.object(
            self.rewriter._client,
            "post",
            return_value=self.mock_api_response(
                "What is the current inventory reorder point for brake pad item BRK-PAD-E210?"
            ),
        ):
            rewritten = self.rewriter.rewrite("Current brake pad reorder point?")
        self.assertEqual(
            rewritten,
            "What is the current inventory reorder point for brake pad item BRK-PAD-E210?",
        )

    def test_fallback_on_network_error_logs_warning(self):
        original = "What is the escalation threshold for CHG-ERR-17?"
        with patch.object(
            self.rewriter._client,
            "post",
            side_effect=httpx.ConnectError("Connection refused"),
        ), self.assertLogs(
            "meridian_enterprise_rag.retrieval.query_rewriter",
            level="WARNING",
        ) as logs:
            result = self.rewriter.rewrite(original)
        self.assertEqual(result, original)
        self.assertTrue(any("ConnectError" in msg for msg in logs.output))

    def test_fallback_on_malformed_json(self):
        bad_response = httpx.Response(
            200,
            content=b"not-json",
            request=httpx.Request("POST", QueryRewriter.API_URL),
        )
        original = "How long do we keep transcripts?"
        with patch.object(self.rewriter._client, "post", return_value=bad_response):
            self.assertEqual(self.rewriter.rewrite(original), original)

    def test_fallback_on_empty_content(self):
        original = "What changed in CHG-002?"
        with patch.object(
            self.rewriter._client,
            "post",
            return_value=self.mock_api_response("   "),
        ):
            self.assertEqual(self.rewriter.rewrite(original), original)

    def test_fallback_when_api_key_missing(self):
        rewriter = QueryRewriter(api_key="", model="test-model", timeout=5)
        try:
            original = "Is the old paper form still valid?"
            self.assertEqual(rewriter.rewrite(original), original)
        finally:
            rewriter.close()

    def test_fallback_to_tokenrouter_when_groq_fails(self):
        seen_urls = []

        def fake_post(url, json=None, headers=None, timeout=None):
            seen_urls.append(url)
            if "api.groq.com" in url:
                raise httpx.ConnectError("Groq unreachable")
            return self.mock_api_response("Rewritten via TokenRouter", url=url)

        with patch.object(settings, "llm_api_key", "tr-test-key"), patch.object(
            settings, "llm_base_url", "https://api.tokenrouter.com/v1"
        ), patch.object(settings, "llm_model", "tr-model"), patch.object(
            self.rewriter._client, "post", side_effect=fake_post
        ):
            rewritten = self.rewriter.rewrite("Current brake pad reorder point?")

        self.assertEqual(rewritten, "Rewritten via TokenRouter")
        self.assertEqual(
            seen_urls,
            [
                "https://api.groq.com/openai/v1/chat/completions",
                "https://api.tokenrouter.com/v1/chat/completions",
            ],
        )

    def test_long_multiturn_preserves_current_followup_and_full_fallback(self):
        history_filler = "assistant: " + ("Policy detail. " * 45)
        followup = "Current follow-up: Who approves emergency BRK-PAD-E210 purchases?"
        long_query = f"Conversation context:\n{history_filler}\n\n{followup}"
        self.assertGreater(len(long_query), QueryRewriter.MAX_QUERY_LENGTH)

        with patch.object(
            self.rewriter._client,
            "post",
            return_value=self.mock_api_response(
                "Who approves emergency BRK-PAD-E210 brake pad purchases?"
            ),
        ) as mock_post:
            rewritten = self.rewriter.rewrite(long_query)
            sent_payload = mock_post.call_args.kwargs["json"]
        self.assertEqual(
            rewritten,
            "Who approves emergency BRK-PAD-E210 brake pad purchases?",
        )
        sent_user_text = sent_payload["messages"][1]["content"]
        self.assertIn("Who approves emergency BRK-PAD-E210 purchases?", sent_user_text)

        with patch.object(
            self.rewriter._client,
            "post",
            side_effect=httpx.ConnectError("offline"),
        ):
            self.assertEqual(self.rewriter.rewrite(long_query), long_query)


if __name__ == "__main__":
    unittest.main()