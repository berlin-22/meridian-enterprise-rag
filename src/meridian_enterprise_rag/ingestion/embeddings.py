from __future__ import annotations

import logging
import time
from typing import Any

import httpx
import numpy as np

from meridian_enterprise_rag.core.config import settings

logger = logging.getLogger("meridian_enterprise_rag.embeddings")

DEFAULT_EMBEDDING_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"


def _normalize(vector: list[float]) -> list[float]:
    arr = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr.tolist()


class EmbeddingService:
    """OpenAI-compatible embedding client (default: Gemini `gemini-embedding-001`)."""

    BATCH_SIZE = 32
    MAX_RETRIES = 2

    def __init__(
        self,
        model_name: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        dimensions: int | None = None,
        timeout_seconds: float | None = None,
        client: httpx.Client | None = None,
    ):
        self.model_name = model_name or settings.embedding_model
        self.api_key = (
            api_key
            if api_key is not None
            else (settings.embedding_api_key or settings.llm_api_key)
        )
        raw_base = (
            base_url
            if base_url is not None
            else (
                settings.embedding_base_url
                or settings.llm_base_url
                or DEFAULT_EMBEDDING_BASE_URL
            )
        )
        self.base_url = raw_base.rstrip("/")
        self.dimensions = (
            settings.embedding_dimensions if dimensions is None else dimensions
        )
        self.timeout_seconds = (
            settings.embedding_timeout_seconds
            if timeout_seconds is None
            else timeout_seconds
        )
        self._owns_client = client is None
        self._client = client or httpx.Client(
            timeout=self.timeout_seconds,
            limits=httpx.Limits(max_connections=10, max_keepalive_connections=5),
        )

    def close(self) -> None:
        if self._owns_client and not self._client.is_closed:
            self._client.close()

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        key = (self.api_key or "").strip()
        if not key:
            raise RuntimeError(
                "Embedding API key is missing. Set EMBEDDING_API_KEY or LLM_API_KEY."
            )

        payload: dict[str, Any] = {
            "model": self.model_name,
            "input": texts,
        }
        if self.dimensions and self.dimensions > 0:
            payload["dimensions"] = self.dimensions

        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        }
        url = f"{self.base_url}/embeddings"

        last_error: Exception | None = None
        for attempt in range(self.MAX_RETRIES + 1):
            try:
                response = self._client.post(url, headers=headers, json=payload)
                if response.status_code in {429, 500, 502, 503, 504} and attempt < self.MAX_RETRIES:
                    retry_after = response.headers.get("Retry-After")
                    if retry_after and retry_after.strip().isdigit():
                        wait_s = min(float(retry_after.strip()), 60.0)
                    elif response.status_code == 429:
                        wait_s = min(15.0 * (2**attempt), 45.0)
                    else:
                        wait_s = min(1.5 * (2**attempt), 5.0)
                    logger.warning(
                        "Embedding API returned %s; retrying in %.1fs (%d/%d)",
                        response.status_code,
                        wait_s,
                        attempt + 1,
                        self.MAX_RETRIES,
                    )
                    time.sleep(wait_s)
                    continue
                response.raise_for_status()
                body = response.json()
                items = sorted(body["data"], key=lambda item: item.get("index", 0))
                if len(items) != len(texts):
                    raise RuntimeError(
                        f"Embedding API returned {len(items)} vectors for {len(texts)} inputs."
                    )
                return [_normalize(item["embedding"]) for item in items]
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                last_error = exc
                status = (
                    exc.response.status_code
                    if isinstance(exc, httpx.HTTPStatusError) and exc.response is not None
                    else None
                )
                retryable = isinstance(exc, httpx.TransportError) or status in {
                    429,
                    500,
                    502,
                    503,
                    504,
                }
                if retryable and attempt < self.MAX_RETRIES:
                    wait_s = min(1.5 * (2**attempt), 5.0)
                    logger.warning(
                        "Embedding request failed (%s); retrying in %.1fs (%d/%d)",
                        type(exc).__name__,
                        wait_s,
                        attempt + 1,
                        self.MAX_RETRIES,
                    )
                    time.sleep(wait_s)
                    continue
                raise

        raise RuntimeError("Embedding request failed after retries") from last_error

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.BATCH_SIZE):
            vectors.extend(self._embed_batch(texts[start : start + self.BATCH_SIZE]))
        return vectors

    def embed_query(self, query: str) -> list[float]:
        return self._embed_batch([query])[0]
