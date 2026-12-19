from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

from meridian_enterprise_rag.api import dependencies
from meridian_enterprise_rag.api.app import create_app
from meridian_enterprise_rag.api.dependencies import get_answer_generator, get_retriever
from meridian_enterprise_rag.generation.answer_generator import GeneratedAnswer
from meridian_enterprise_rag.generation.citation_formatter import Citation
from meridian_enterprise_rag.retrieval.semantic_retriever import RetrievedChunk


class _StubRetriever:
    def retrieve(self, query, principal, top_k=5, metadata_filters=None):
        return [
            RetrievedChunk(
                chunk_id="MMT-CSB-004-c1",
                text="Monthly subscribers may request a refund within 10 calendar days.",
                distance=0.09,
                metadata={
                    "document_id": "MMT-CSB-004",
                    "document_title": "Customer Support and Billing SOP",
                    "section": "7.1",
                    "access_level": "INTERNAL",
                },
            )
        ]


class _StubGenerator:
    def __init__(self):
        self.last_question: str | None = None

    def answer_question(self, question, principal, top_k=5, metadata_filters=None):
        self.last_question = question
        return GeneratedAnswer(
            answer="Monthly subscribers have 10 calendar days from the charge date [MMT-CSB-004 | 7.1].",
            citations=[
                Citation(
                    document_id="MMT-CSB-004",
                    document_title="Customer Support and Billing SOP",
                    section="7.1",
                    chunk_id="MMT-CSB-004-c1",
                )
            ],
            evidence_status="GROUNDED",
            authorized_chunk_count=1,
        )


def _make_jwt(secret: str, claims: dict, alg: str = "HS256") -> str:
    def _b64(obj: dict) -> str:
        raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")

    header_b64 = _b64({"alg": alg, "typ": "JWT"})
    payload_b64 = _b64(claims)
    sig = hmac.new(
        secret.encode("utf-8"),
        f"{header_b64}.{payload_b64}".encode("ascii"),
        hashlib.sha256,
    ).digest()
    sig_b64 = base64.urlsafe_b64encode(sig).rstrip(b"=").decode("ascii")
    return f"{header_b64}.{payload_b64}.{sig_b64}"


class TestMeridianAPI(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.audit_log_path = Path(self._tmpdir.name) / "audit.jsonl"

        self._env_patch = patch.object(dependencies.settings, "environment", "development")
        self._token_patch = patch.object(dependencies.settings, "api_auth_token", None)
        self._env_patch.start()
        self._token_patch.start()

        self.generator = _StubGenerator()
        app = create_app(audit_log_path=self.audit_log_path)
        app.dependency_overrides[get_retriever] = lambda: _StubRetriever()
        app.dependency_overrides[get_answer_generator] = lambda: self.generator
        self.client = TestClient(app)

    def tearDown(self):
        self._env_patch.stop()
        self._token_patch.stop()
        audit_logger = logging.getLogger("meridian_enterprise_rag.audit")
        for handler in list(audit_logger.handlers):
            handler.close()
            audit_logger.removeHandler(handler)
        if hasattr(audit_logger, "_audit_log_path"):
            delattr(audit_logger, "_audit_log_path")
        self._tmpdir.cleanup()

    def test_health_and_roles_endpoints(self):
        with patch.object(dependencies.settings, "groq_api_key", "gsk_test"), patch.object(
            dependencies.settings, "groq_model", "openai/gpt-oss-120b"
        ), patch.object(
            dependencies.settings, "llm_model", "z-ai/glm-5.3-flash-free"
        ):
            res = self.client.get("/api/v1/health")
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json()["status"], "ok")
            self.assertEqual(res.json()["llm_model"], "openai/gpt-oss-120b")
            self.assertIn("X-Request-ID", res.headers)

        roles_res = self.client.get("/api/v1/roles")
        self.assertEqual(roles_res.status_code, 200)
        self.assertIn("SUPPORT_AGENT", roles_res.json()["available_roles"])

    def test_unknown_role_rejected_fail_closed(self):
        res = self.client.post(
            "/api/v1/query",
            json={
                "question": "What is the refund policy?",
                "user_id": "u-999",
                "role": "EXTERNAL_HACKER",
            },
        )
        self.assertEqual(res.status_code, 403)

    def test_query_returns_grounded_answer_and_citations(self):
        res = self.client.post(
            "/api/v1/query",
            json={
                "question": "What is the monthly refund window?",
                "user_id": "u-101",
                "role": "Support Agent",
            },
        )
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["role"], "SUPPORT_AGENT")
        self.assertEqual(body["evidence_status"], "GROUNDED")
        self.assertEqual(body["authorized_chunk_count"], 1)
        self.assertEqual(body["citations"][0]["document_id"], "MMT-CSB-004")

    def test_retrieve_serializes_retrieved_chunk_distance_as_score(self):
        res = self.client.post(
            "/api/v1/retrieve",
            json={
                "question": "What is the monthly refund window?",
                "user_id": "u-101",
                "role": "SUPPORT_AGENT",
            },
        )
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["authorized_chunk_count"], 1)
        self.assertEqual(body["chunks"][0]["chunk_id"], "MMT-CSB-004-c1")
        self.assertAlmostEqual(body["chunks"][0]["score"], 0.91, places=6)

    def test_ask_endpoint_and_conversation_history(self):
        res = self.client.post(
            "/api/v1/ask",
            json={
                "question": "What about annual plans?",
                "user_id": "u-101",
                "role": "SUPPORT_AGENT",
                "conversation_history": [
                    {"role": "user", "content": "What is the refund window?"},
                    {"role": "assistant", "content": "10 calendar days for monthly."},
                ],
            },
        )
        self.assertEqual(res.status_code, 200)
        self.assertIn("Current follow-up: What about annual plans?", self.generator.last_question or "")
        self.assertTrue(self.audit_log_path.exists())

    def test_invalid_metadata_filters_returns_422(self):
        res = self.client.post(
            "/api/v1/retrieve",
            json={
                "question": "What is the refund policy?",
                "user_id": "u-101",
                "role": "SUPPORT_AGENT",
                "metadata_filters": {"document_id": ["MMT-CSB-004", "MMT-SEC-005"]},
            },
        )
        self.assertEqual(res.status_code, 422)

    def test_production_auth_token_enforcement(self):
        payload = {
            "question": "What is the monthly refund window?",
            "user_id": "body-user",
            "role": "SUPPORT_AGENT",
        }
        secret = "secret-jwt-key-123"
        with patch.object(dependencies.settings, "environment", "production"):
            with patch.object(dependencies.settings, "api_auth_token", None):
                unconfigured = self.client.post("/api/v1/ask", json=payload)
                self.assertEqual(unconfigured.status_code, 403)

            with patch.object(dependencies.settings, "api_auth_token", secret):
                missing = self.client.post("/api/v1/ask", json=payload)
                self.assertEqual(missing.status_code, 401)

                wrong_sig = _make_jwt(
                    "wrong-secret",
                    {"sub": "jwt-u1", "role": "SUPPORT_AGENT", "exp": time.time() + 300},
                )
                self.assertEqual(
                    self.client.post(
                        "/api/v1/ask",
                        json=payload,
                        headers={"Authorization": f"Bearer {wrong_sig}"},
                    ).status_code,
                    401,
                )

                expired = _make_jwt(
                    secret,
                    {"sub": "jwt-u1", "role": "SUPPORT_AGENT", "exp": time.time() - 10},
                )
                self.assertEqual(
                    self.client.post(
                        "/api/v1/ask",
                        json=payload,
                        headers={"Authorization": f"Bearer {expired}"},
                    ).status_code,
                    401,
                )

                valid_jwt = _make_jwt(
                    secret,
                    {
                        "sub": "jwt-u1",
                        "role": "SUPPORT_AGENT",
                        "approved_restricted_resources": ["MMT-SEC-005:4.2"],
                        "exp": time.time() + 300,
                    },
                )
                ok_omitted = self.client.post(
                    "/api/v1/ask",
                    json={"question": "What is the monthly refund window?"},
                    headers={"Authorization": f"Bearer {valid_jwt}"},
                )
                self.assertEqual(ok_omitted.status_code, 200)
                self.assertEqual(ok_omitted.json()["user_id"], "jwt-u1")
                self.assertEqual(ok_omitted.json()["role"], "SUPPORT_AGENT")

                ok_matching = self.client.post(
                    "/api/v1/ask",
                    json={
                        **payload,
                        "approved_restricted_resources": ["MMT-SEC-005:4.2"],
                    },
                    headers={"Authorization": f"Bearer {valid_jwt}"},
                )
                self.assertEqual(ok_matching.status_code, 200)
                self.assertEqual(ok_matching.json()["user_id"], "jwt-u1")

                role_escalation = self.client.post(
                    "/api/v1/ask",
                    json={
                        "question": "What is the monthly refund window?",
                        "user_id": "body-user",
                        "role": "SYS_ADMIN",
                    },
                    headers={"Authorization": f"Bearer {valid_jwt}"},
                )
                self.assertEqual(role_escalation.status_code, 403)

                resource_escalation = self.client.post(
                    "/api/v1/ask",
                    json={
                        "question": "What is the monthly refund window?",
                        "approved_restricted_resources": ["MMT-SEC-005:4.2", "MMT-HR-001:1.0"],
                    },
                    headers={"Authorization": f"Bearer {valid_jwt}"},
                )
                self.assertEqual(resource_escalation.status_code, 403)

    def test_production_rate_limiting(self):
        with (
            patch.object(dependencies.settings, "environment", "production"),
            patch.object(dependencies.settings, "rate_limit_per_minute", 2),
        ):
            rate_app = create_app(audit_log_path=self.audit_log_path, warmup=False)
            rate_client = TestClient(rate_app)
            self.assertEqual(rate_client.get("/api/v1/health").status_code, 200)
            self.assertEqual(rate_client.get("/api/v1/health").status_code, 200)
            limited = rate_client.get("/api/v1/health")
            self.assertEqual(limited.status_code, 429)
            self.assertEqual(limited.headers.get("Retry-After"), "60")

        audit_lines = self.audit_log_path.read_text(encoding="utf-8").splitlines()
        events = [json.loads(line)["event_type"] for line in audit_lines]
        self.assertIn("rate_limited", events)

    def test_reload_endpoint_and_warmup(self):
        fake_retriever = MagicMock()
        with patch.object(dependencies, "HybridRetriever", return_value=fake_retriever):
            dependencies.get_retriever()
            self.assertEqual(dependencies.get_retriever.cache_info().currsize, 1)

            dev_reload = self.client.post("/api/v1/reload")
            self.assertEqual(dev_reload.status_code, 200)
            self.assertEqual(dev_reload.json()["status"], "reloaded")
            fake_retriever.invalidate_cache.assert_called_once()
            self.assertEqual(dependencies.get_retriever.cache_info().currsize, 0)

        secret = "reload-secret"
        with (
            patch.object(dependencies.settings, "environment", "production"),
            patch.object(dependencies.settings, "api_auth_token", secret),
        ):
            support_jwt = _make_jwt(
                secret, {"sub": "u-1", "role": "SUPPORT_AGENT", "exp": time.time() + 300}
            )
            self.assertEqual(
                self.client.post(
                    "/api/v1/reload",
                    headers={"Authorization": f"Bearer {support_jwt}"},
                ).status_code,
                403,
            )
            admin_jwt = _make_jwt(
                secret, {"sub": "admin-1", "role": "SYS_ADMIN", "exp": time.time() + 300}
            )
            self.assertEqual(
                self.client.post(
                    "/api/v1/reload",
                    headers={"Authorization": f"Bearer {admin_jwt}"},
                ).status_code,
                200,
            )

        warmup_calls = 0

        def _warm_gen():
            nonlocal warmup_calls
            warmup_calls += 1
            return _StubGenerator()

        warm_app = create_app(audit_log_path=self.audit_log_path, warmup=True)
        warm_app.dependency_overrides[get_answer_generator] = _warm_gen
        with TestClient(warm_app):
            self.assertEqual(warmup_calls, 1)


if __name__ == "__main__":
    unittest.main()