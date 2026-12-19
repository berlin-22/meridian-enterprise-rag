from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from meridian_enterprise_rag.core.config import settings

DEFAULT_AUDIT_LOG_PATH = Path("logs/audit.jsonl")


class JsonLineFormatter(logging.Formatter):
    """Formats log records as single-line JSON without leaking raw payloads."""

    def format(self, record: logging.LogRecord) -> str:
        payload = getattr(record, "audit_payload", None)
        if isinstance(payload, dict):
            return json.dumps(payload, ensure_ascii=False)
        return json.dumps(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "level": record.levelname,
                "logger": record.name,
                "message": record.getMessage(),
            },
            ensure_ascii=False,
        )


def configure_audit_logger(
    log_path: Path = DEFAULT_AUDIT_LOG_PATH,
    logger_name: str = "meridian_enterprise_rag.audit",
    max_bytes: int | None = None,
    backup_count: int | None = None,
) -> logging.Logger:
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    resolved_path = Path(log_path)
    resolved_max_bytes = (
        settings.audit_log_max_bytes if max_bytes is None else max_bytes
    )
    resolved_backup_count = (
        settings.audit_log_backup_count if backup_count is None else backup_count
    )
    config_key = (resolved_path, resolved_max_bytes, resolved_backup_count)
    current_config = getattr(logger, "_audit_config", None)

    if logger.handlers and current_config == config_key:
        return logger

    if logger.handlers:
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)

    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    formatter = JsonLineFormatter()

    file_handler = RotatingFileHandler(
        resolved_path,
        maxBytes=resolved_max_bytes,
        backupCount=resolved_backup_count,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    logger._audit_log_path = resolved_path  # type: ignore[attr-defined]
    logger._audit_config = config_key  # type: ignore[attr-defined]

    return logger


def emit_audit_event(
    *,
    request_id: str,
    event_type: str,
    status_code: int,
    latency_ms: float,
    user_id: str | None = None,
    role: str | None = None,
    evidence_status: str | None = None,
    authorized_chunk_count: int | None = None,
    endpoint: str | None = None,
    reason: str | None = None,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    total_tokens: int | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Emit a structured JSON audit record containing strictly non-sensitive metadata."""
    if logger is not None:
        target_logger = logger
    else:
        default_logger = logging.getLogger("meridian_enterprise_rag.audit")
        target_logger = (
            default_logger
            if default_logger.handlers
            else configure_audit_logger()
        )
    event: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "request_id": request_id,
        "event_type": event_type,
        "endpoint": endpoint,
        "user_id": user_id,
        "role": role,
        "evidence_status": evidence_status,
        "authorized_chunk_count": authorized_chunk_count,
        "status_code": status_code,
        "latency_ms": round(float(latency_ms), 2),
    }
    if reason:
        event["reason"] = reason
    if prompt_tokens is not None:
        event["prompt_tokens"] = prompt_tokens
    if completion_tokens is not None:
        event["completion_tokens"] = completion_tokens
    if total_tokens is not None:
        event["total_tokens"] = total_tokens

    target_logger.info(event_type, extra={"audit_payload": event})
    return event