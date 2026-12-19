from __future__ import annotations

import json
import logging
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient

from meridian_enterprise_rag.api import dependencies
from meridian_enterprise_rag.api.app import create_app
from meridian_enterprise_rag.api.dependencies import get_answer_generator, get_retriever
from meridian_enterprise_rag.generation.answer_generator import GeneratedAnswer
from meridian_enterprise_rag.observability.audit_logger import (
    configure_audit_logger,
    emit_audit_event,
)


class _StubRetriever:
    def retrieve(self, query, principal, top_k=5, metadata_filters=None):
        return []


class _StubGenerator:
    def answer_question(self, question, principal, top_k=5, metadata_filters=None):
        return GeneratedAnswer(
            answer="I cannot provide an answer because no authorized supporting evidence is available.",
            citations=[],
            evidence_status="NO_AUTHORIZED_EVIDENCE",
            authorized_chunk_count=0,
        )


class TestAuditObservability(unittest.TestCase):
    def test_emit_audit_event_writes_valid_json_without_secret_fields(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = Path(tmpdir) / "audit.jsonl"
            logger_name = f"test.audit.{id(self)}"
            logger = configure_audit_logger(log_path=log_file, logger_name=logger_name)

            emit_audit_event(
                request_id="req-123",
                event_type="generation_completed",
                endpoint="/api/v1/query",
                user_id="u-42",
                role="SUPPORT_AGENT",
                evidence_status="NO_AUTHORIZED_EVIDENCE",
                authorized_chunk_count=0,
                status_code=200,
                latency_ms=14.25,
                logger=logger,
            )

            for h in list(logger.handlers):
                h.close()
                logger.removeHandler(h)

            raw = log_file.read_text(encoding="utf-8").strip()
            parsed = json.loads(raw)
            self.assertEqual(parsed["request_id"], "req-123")
            self.assertEqual(parsed["role"], "SUPPORT_AGENT")
            self.assertEqual(parsed["evidence_status"], "NO_AUTHORIZED_EVIDENCE")
            self.assertEqual(parsed["status_code"], 200)
            self.assertNotIn("question", parsed)
            self.assertNotIn("answer", parsed)

    def test_configure_audit_logger_switches_log_path_cleanly(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            first_log = Path(tmpdir) / "first.jsonl"
            second_log = Path(tmpdir) / "second.jsonl"
            logger_name = f"test.switch.{id(self)}"

            logger = configure_audit_logger(log_path=first_log, logger_name=logger_name)
            emit_audit_event(
                request_id="req-1",
                event_type="first",
                status_code=200,
                latency_ms=1.0,
                logger=logger,
            )

            logger = configure_audit_logger(log_path=second_log, logger_name=logger_name)
            emit_audit_event(
                request_id="req-2",
                event_type="second",
                status_code=200,
                latency_ms=2.0,
                logger=logger,
            )

            for h in list(logger.handlers):
                h.close()
                logger.removeHandler(h)

            self.assertEqual(len(first_log.read_text(encoding="utf-8").splitlines()), 1)
            self.assertEqual(len(second_log.read_text(encoding="utf-8").splitlines()), 1)

    def test_api_emits_audit_logs_for_200_and_403_without_leaking_question(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            audit_path = Path(tmpdir) / "audit.jsonl"
            with (
                patch.object(dependencies.settings, "environment", "development"),
                patch.object(dependencies.settings, "api_auth_token", None),
            ):
                app = create_app(audit_log_path=audit_path)
                app.dependency_overrides[get_retriever] = lambda: _StubRetriever()
                app.dependency_overrides[get_answer_generator] = lambda: _StubGenerator()
                client = TestClient(app)

                secret_phrase = "SUPER_SECRET_QUERY_PHRASE_98765"
                with self.assertLogs("meridian_enterprise_rag.audit", level="INFO") as cm:
                    res_ok = client.post(
                        "/api/v1/query",
                        headers={"X-Request-ID": "req-ok-1"},
                        json={
                            "question": secret_phrase,
                            "user_id": "u-10",
                            "role": "SUPPORT_AGENT",
                        },
                    )
                    self.assertEqual(res_ok.status_code, 200)

                    res_denied = client.post(
                        "/api/v1/query",
                        headers={"X-Request-ID": "req-deny-1"},
                        json={
                            "question": secret_phrase,
                            "user_id": "u-99",
                            "role": "UNKNOWN_ROLE",
                        },
                    )
                    self.assertEqual(res_denied.status_code, 403)

            audit_logger = logging.getLogger("meridian_enterprise_rag.audit")
            for h in list(audit_logger.handlers):
                h.close()
                audit_logger.removeHandler(h)
            if hasattr(audit_logger, "_audit_log_path"):
                delattr(audit_logger, "_audit_log_path")

        payloads = [getattr(rec, "audit_payload", {}) for rec in cm.records]
        serialized = json.dumps(payloads)

        self.assertEqual(len(payloads), 2)
        self.assertEqual(payloads[0]["request_id"], "req-ok-1")
        self.assertEqual(payloads[0]["event_type"], "generation_completed")
        self.assertEqual(payloads[0]["status_code"], 200)

        self.assertEqual(payloads[1]["request_id"], "req-deny-1")
        self.assertEqual(payloads[1]["event_type"], "auth_denied")
        self.assertEqual(payloads[1]["status_code"], 403)

        self.assertNotIn(secret_phrase, serialized)
        self.assertNotIn(secret_phrase, "\n".join(cm.output))

    def test_emit_audit_event_includes_optional_token_usage_and_rotates(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = Path(tmpdir) / "audit.jsonl"
            logger_name = f"test.rotate.{id(self)}"
            logger = configure_audit_logger(
                log_path=log_file,
                logger_name=logger_name,
                max_bytes=220,
                backup_count=2,
            )

            for idx in range(5):
                emit_audit_event(
                    request_id=f"req-{idx}",
                    event_type="generation_completed",
                    endpoint="/api/v1/ask",
                    user_id="u-42",
                    role="SUPPORT_AGENT",
                    evidence_status="GROUNDED",
                    authorized_chunk_count=2,
                    status_code=200,
                    latency_ms=12.5,
                    prompt_tokens=100 + idx,
                    completion_tokens=40,
                    total_tokens=140 + idx,
                    logger=logger,
                )

            for h in list(logger.handlers):
                h.close()
                logger.removeHandler(h)

            rotated = Path(tmpdir) / "audit.jsonl.1"
            self.assertTrue(rotated.exists())
            parsed = json.loads(log_file.read_text(encoding="utf-8").splitlines()[-1])
            self.assertEqual(parsed["prompt_tokens"], 104)
            self.assertEqual(parsed["completion_tokens"], 40)
            self.assertEqual(parsed["total_tokens"], 144)

    def test_api_forwards_token_usage_to_audit_log(self):
        class _TokenStubGenerator(_StubGenerator):
            def answer_question(self, question, principal, top_k=5, metadata_filters=None):
                res = super().answer_question(question, principal, top_k, metadata_filters)
                res.prompt_tokens = 21  # type: ignore[attr-defined]
                res.completion_tokens = 9  # type: ignore[attr-defined]
                res.total_tokens = 30  # type: ignore[attr-defined]
                return res

        with tempfile.TemporaryDirectory() as tmpdir:
            audit_path = Path(tmpdir) / "audit.jsonl"
            with (
                patch.object(dependencies.settings, "environment", "development"),
                patch.object(dependencies.settings, "api_auth_token", None),
            ):
                app = create_app(audit_log_path=audit_path)
                app.dependency_overrides[get_retriever] = lambda: _StubRetriever()
                app.dependency_overrides[get_answer_generator] = lambda: _TokenStubGenerator()
                client = TestClient(app)

                res = client.post(
                    "/api/v1/ask",
                    json={"question": "Hello", "user_id": "u-1", "role": "SUPPORT_AGENT"},
                )
                self.assertEqual(res.status_code, 200)

            audit_logger = logging.getLogger("meridian_enterprise_rag.audit")
            for h in list(audit_logger.handlers):
                h.close()
                audit_logger.removeHandler(h)
            for attr in ("_audit_log_path", "_audit_config"):
                if hasattr(audit_logger, attr):
                    delattr(audit_logger, attr)

            parsed = json.loads(audit_path.read_text(encoding="utf-8").splitlines()[-1])
            self.assertEqual(parsed["prompt_tokens"], 21)
            self.assertEqual(parsed["completion_tokens"], 9)
            self.assertEqual(parsed["total_tokens"], 30)


if __name__ == "__main__":
    unittest.main()