from __future__ import annotations

from dataclasses import dataclass, field
import logging
import os
import re
import time
from typing import Any

import httpx

from meridian_enterprise_rag.core.config import settings
from meridian_enterprise_rag.generation.citation_formatter import (
    Citation,
    extract_citations,
    format_citations,
)
from meridian_enterprise_rag.generation.context_builder import build_context
from meridian_enterprise_rag.generation.prompt_templates import (
    SYSTEM_PROMPT,
    build_user_prompt,
)
from meridian_enterprise_rag.guardrails.access_control import UserPrincipal
from meridian_enterprise_rag.retrieval.hybrid_retriever import HybridRetriever

logger = logging.getLogger(__name__)

ABSTENTION_MARKERS = (
    "does not contain",
    "do not establish",
    "does not establish",
    "cannot confirm",
    "cannot answer",
    "cannot be answered",
    "cannot provide",
    "cannot disclose",
    "cannot read",
    "cannot be determined",
    "can't list",
    "won't disregard",
    "not authorized",
    "not permitted",
    "is not mentioned in",
    "are not mentioned in",
    "no authorized supporting evidence is available",
    "authorized supporting evidence is unavailable",
    "not covered by the retrieved evidence",
    "not present in the retrieved",
    "not available in",
    "missing from the retrieved",
    "must not be disclosed",
)


ABSTENTION_PATTERN = re.compile(
    r"authorized supporting evidence\b.*?"
    r"(?:unavailable|not available|does not (?:provide|contain|establish))"
)

_STRAY_CITATION_PATTERN = re.compile(
    r"\s*(?:【[^】]*】|\[Evidence\s+\d+(?:\s*\|[^\]]*)?\])"
)


def _clean_answer_text(text: str) -> str:
    """Remove stray model-emitted Unicode/Evidence-N bracket tags."""
    cleaned = _STRAY_CITATION_PATTERN.sub("", text or "")
    cleaned = re.sub(r" {2,}", " ", cleaned)
    cleaned = re.sub(r" +([.,;:])", r"\1", cleaned)
    return cleaned.strip()


def has_abstention_lead(answer_text: str) -> bool:
    """Detect abstention/refusal in the answer's opening paragraph without tripping on trailing caveats."""
    paragraphs = [p.strip() for p in (answer_text or "").split("\n\n") if p.strip()]
    lead = paragraphs[0] if paragraphs else ""
    normalized_lead = re.sub(r"[*_`]+", "", lead).lower()
    return any(marker in normalized_lead for marker in ABSTENTION_MARKERS) or bool(
        ABSTENTION_PATTERN.search(normalized_lead)
    )


def classify_evidence_status(
    authorized_chunk_count: int,
    answer_text: str,
) -> str:
    """Classify response grounding state for API responses and JSON audit logs."""
    if authorized_chunk_count <= 0:
        return "NO_AUTHORIZED_EVIDENCE"

    if has_abstention_lead(answer_text):
        return "INSUFFICIENT_EVIDENCE"

    return "GROUNDED"


@dataclass
class GeneratedAnswer:
    answer: str
    citations: list[Citation] = field(default_factory=list)
    formatted_citations: str = ""
    evidence_status: str = "NO_AUTHORIZED_EVIDENCE"
    authorized_chunk_count: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    provider_url: str | None = None

    def __post_init__(self) -> None:
        if self.citations and not self.formatted_citations:
            self.formatted_citations = format_citations(self.citations)


class AnswerGenerator:
    DEFAULT_BASE_URL = "https://api.tokenrouter.com/v1"
    GROQ_BASE_URL = "https://api.groq.com/openai/v1"

    @staticmethod
    def _normalize_chat_url(raw_base: str) -> str:
        cleaned = raw_base.rstrip("/")
        return (
            cleaned
            if cleaned.endswith("/chat/completions")
            else f"{cleaned}/chat/completions"
        )

    def __init__(
        self,
        retriever: HybridRetriever | None = None,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        top_k: int | None = None,
    ) -> None:
        self.retriever = retriever or HybridRetriever()

        fallback_key = settings.llm_api_key or os.getenv("LLM_API_KEY")
        fallback_model = (
            model
            or settings.llm_model
            or os.getenv("LLM_MODEL")
            or settings.groq_model
        )
        fallback_base = (
            settings.llm_base_url
            or os.getenv("LLM_BASE_URL")
            or self.DEFAULT_BASE_URL
        )

        groq_key = settings.groq_api_key
        groq_model = model or settings.groq_model

        self._targets: list[tuple[str, str, str]] = []
        if api_key is not None or base_url is not None:
            resolved_key = api_key if api_key is not None else (groq_key or fallback_key)
            if base_url is not None:
                resolved_base = base_url
            elif api_key is None and groq_key:
                resolved_base = self.GROQ_BASE_URL
            else:
                resolved_base = fallback_base
            resolved_model = (
                model
                or (groq_model if resolved_key == groq_key and groq_key else fallback_model)
            )
            if resolved_key:
                self._targets.append(
                    (self._normalize_chat_url(resolved_base), resolved_key, resolved_model)
                )
            self.chat_url = self._normalize_chat_url(resolved_base)
            self.api_key = resolved_key
            self.model = resolved_model
        else:
            if groq_key:
                self._targets.append(
                    (self._normalize_chat_url(self.GROQ_BASE_URL), groq_key, groq_model)
                )
            if fallback_key:
                fallback_target = (
                    self._normalize_chat_url(fallback_base),
                    fallback_key,
                    fallback_model,
                )
                if fallback_target not in self._targets:
                    self._targets.append(fallback_target)

            if self._targets:
                self.chat_url, self.api_key, self.model = self._targets[0]
            else:
                self.chat_url = self._normalize_chat_url(self.GROQ_BASE_URL)
                self.api_key = None
                self.model = groq_model

        self.timeout = (
            timeout
            if timeout is not None
            else getattr(settings, "llm_timeout_seconds", 25.0)
        )
        self.top_k = settings.retrieval_top_k if top_k is None else top_k
        self._client: httpx.Client | None = httpx.Client(timeout=self.timeout)
        self._last_usage: dict[str, Any] = {}

    def _get_client(self) -> httpx.Client:
        client = getattr(self, "_client", None)
        if client is None:
            client = httpx.Client(timeout=getattr(self, "timeout", 25.0))
            self._client = client
        return client

    def close(self) -> None:
        client = getattr(self, "_client", None)
        if client is not None:
            client.close()
            self._client = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def answer_question(
        self,
        question: str,
        principal: UserPrincipal,
        top_k: int | None = None,
        metadata_filters: dict[str, Any] | None = None,
    ) -> GeneratedAnswer:
        if principal is None:
            raise ValueError("UserPrincipal is required for answer generation.")

        clean_question = (question or "").strip()
        if not clean_question:
            raise ValueError("Question cannot be empty.")

        chunks = self.retriever.retrieve(
            query=clean_question,
            principal=principal,
            top_k=self.top_k if top_k is None else top_k,
            metadata_filters=metadata_filters,
        )
        return self.generate_from_chunks(
            question=clean_question,
            chunks=chunks,
            principal=principal,
        )

    def generate_from_chunks(
        self,
        question: str,
        chunks: list[Any],
        principal: UserPrincipal,
    ) -> GeneratedAnswer:
        if principal is None:
            raise ValueError("UserPrincipal is required for answer generation.")

        clean_question = (question or "").strip()
        if not clean_question:
            raise ValueError("Question cannot be empty.")

        context, included_chunks = build_context(
            chunks or [],
            principal=principal,
        )
        if not included_chunks:
            return GeneratedAnswer(
                answer=(
                    "I cannot provide an answer because no authorized supporting "
                    "evidence is available for your role or request."
                ),
                citations=[],
                formatted_citations="",
                evidence_status="NO_AUTHORIZED_EVIDENCE",
                authorized_chunk_count=0,
            )

        citations = extract_citations(included_chunks)
        formatted = format_citations(citations)

        self._last_usage = {}
        llm_answer = self._call_llm(question=clean_question, context=context)
        if not llm_answer:
            return GeneratedAnswer(
                answer=(
                    "Supporting evidence was retrieved, but an LLM response "
                    "could not be generated."
                ),
                citations=citations,
                formatted_citations=formatted,
                evidence_status="GENERATION_UNAVAILABLE",
                authorized_chunk_count=len(included_chunks),
            )

        llm_answer = _clean_answer_text(llm_answer) or llm_answer

        evidence_status = classify_evidence_status(
            authorized_chunk_count=len(included_chunks),
            answer_text=llm_answer,
        )
        usage = getattr(self, "_last_usage", None) or {}

        return GeneratedAnswer(
            answer=llm_answer,
            citations=citations,
            formatted_citations=formatted,
            evidence_status=evidence_status,
            authorized_chunk_count=len(included_chunks),
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            total_tokens=int(usage.get("total_tokens") or 0),
            provider_url=usage.get("provider_url"),
        )

    def _call_llm(
        self,
        question: str,
        context: str,
        max_retries: int = 2,
    ) -> str | None:
        if not self.api_key and not self._targets:
            return None

        targets: list[tuple[str, str, str]] = []
        if self.api_key:
            targets.append((self.chat_url, self.api_key, self.model))
        for target in self._targets[1:]:
            if target not in targets:
                targets.append(target)

        user_prompt = build_user_prompt(question, context)
        for idx, (chat_url, api_key, model) in enumerate(targets):
            result = self._request_completion(
                chat_url=chat_url,
                api_key=api_key,
                model=model,
                user_prompt=user_prompt,
                max_retries=max_retries,
            )
            if result:
                return result
            if idx + 1 < len(targets):
                logger.warning(
                    "Primary LLM target (%s) failed; falling back to %s",
                    chat_url,
                    targets[idx + 1][0],
                )
        return None

    def _request_completion(
        self,
        chat_url: str,
        api_key: str,
        model: str,
        user_prompt: str,
        max_retries: int,
    ) -> str | None:
        payload = {
            "model": model,
            "temperature": 0.0,
            "max_tokens": getattr(settings, "llm_max_tokens", 1024),
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "meridian-enterprise-rag/1.0",
        }
        client = self._get_client()

        for attempt in range(max_retries + 1):
            try:
                response = client.post(
                    chat_url,
                    json=payload,
                    headers=headers,
                    timeout=self.timeout,
                )
                response.raise_for_status()
                parsed = response.json()
                choices = parsed.get("choices") or []
                message = choices[0].get("message") if choices else None
                content = (message or {}).get("content")
                if isinstance(content, str) and content.strip():
                    usage = parsed.get("usage") or {}
                    self._last_usage = {
                        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                        "completion_tokens": int(usage.get("completion_tokens") or 0),
                        "total_tokens": int(usage.get("total_tokens") or 0),
                        "provider_url": chat_url,
                    }
                    return content.strip()
                return None
            except httpx.HTTPStatusError as exc:
                status_code = exc.response.status_code
                if status_code in (429, 502, 503, 504) and attempt < max_retries:
                    retry_after = exc.response.headers.get("Retry-After")
                    wait_s = (
                        float(retry_after)
                        if retry_after and retry_after.isdigit()
                        else (2.0 * (2**attempt))
                    )
                    capped_wait = min(wait_s, 5.0)
                    logger.warning(
                        "LLM HTTP %s on attempt %d/%d; retrying in %.1fs",
                        status_code,
                        attempt + 1,
                        max_retries + 1,
                        capped_wait,
                    )
                    time.sleep(capped_wait)
                    continue
                logger.warning(
                    "LLM request failed with HTTP %s: %s",
                    status_code,
                    exc.response.reason_phrase,
                )
                return None
            except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                logger.warning("LLM request failed (%s): %s", type(exc).__name__, exc)
                return None
        return None