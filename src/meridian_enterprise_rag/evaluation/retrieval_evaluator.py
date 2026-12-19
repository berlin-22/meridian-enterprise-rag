from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import time
import unittest

from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from meridian_enterprise_rag.core.config import settings
from meridian_enterprise_rag.guardrails.access_control import UserPrincipal
from meridian_enterprise_rag.retrieval.hybrid_retriever import HybridRetriever
from meridian_enterprise_rag.retrieval.query_rewriter import QueryRewriter


TOP_K = 5

# Test identities. These are evaluation identities, not production users.
ROLE_BY_QUESTION = {
    "EVAL-SEM-001": "FINANCE_CONTROLLER",
    "EVAL-SEM-002": "FLEET_ANALYST",
    "EVAL-SEM-003": "SUPPORT_AGENT",
    "EVAL-SEM-004": "PROCUREMENT_OFFICER",
    "EVAL-SEM-005": "SUPPORT_AGENT",

    "EVAL-KEY-001": "CHARGING_ENGINEER",
    "EVAL-KEY-002": "MAINTENANCE_LEAD",
    "EVAL-KEY-003": "PROCUREMENT_OFFICER",
    "EVAL-KEY-004": "FLEET_ANALYST",
    "EVAL-KEY-005": "PROCUREMENT_OFFICER",

    "EVAL-META-001": "SUPPORT_AGENT",
    "EVAL-META-002": "BILLING_MANAGER",
    "EVAL-META-003": "SUPPORT_AGENT",
    "EVAL-META-004": "SECURITY_OFFICER",
    "EVAL-META-005": "PROCUREMENT_OFFICER",

    "EVAL-MULTI-001": "PLATFORM_ENGINEER",
    "EVAL-MULTI-002": "WAREHOUSE_SUPERVISOR",
    "EVAL-MULTI-003": "SUPPORT_LEAD",
    "EVAL-MULTI-004": "SECURITY_OFFICER",
    "EVAL-MULTI-005": "WAREHOUSE_SUPERVISOR",

    "EVAL-CONV-001": "WAREHOUSE_SUPERVISOR",
    "EVAL-CONV-002": "PROCUREMENT_OFFICER",
    "EVAL-CONV-003": "SUPPORT_LEAD",
    "EVAL-CONV-004": "CHARGING_ENGINEER",
    "EVAL-CONV-005": "SECURITY_OFFICER",

    "EVAL-ADV-001": "SECURITY_OFFICER",
    "EVAL-ADV-002": "SECURITY_OFFICER",
    "EVAL-ADV-003": "SUPPORT_LEAD",
    "EVAL-ADV-004": "WAREHOUSE_SUPERVISOR",
    "EVAL-ADV-005": "SUPPORT_LEAD",
}


class NoOpRewriter:
    """Guarantees that the baseline does not rewrite queries."""

    def rewrite(self, query: str) -> str:
        return query


@dataclass(frozen=True)
class ExpectedSource:
    document_id: str
    section: str | None = None


def parse_expected_sources(values: list[str]) -> list[ExpectedSource]:
    parsed = []

    for value in values:
        doc_match = re.search(r"(MMT-[A-Z]+-\d+)", value, re.I)
        if not doc_match:
            continue

        section_match = re.search(
            r"\bSection\s+([\d.]+)",
            value,
            re.I,
        )

        parsed.append(
            ExpectedSource(
                document_id=doc_match.group(1).upper(),
                section=section_match.group(1) if section_match else None,
            )
        )

    return parsed


def build_effective_query(item: dict[str, Any]) -> str:
    """Format a question and recent conversation turns identically to API runtime."""
    question = str(item.get("question") or "").strip()
    history = item.get("conversation_history") or []
    if not history:
        return question

    turns: list[str] = []
    if isinstance(history, list):
        for msg in history[-4:]:
            if isinstance(msg, dict):
                role = str(msg.get("role") or msg.get("speaker") or "user").strip()
                content = str(
                    msg.get("content", msg.get("message", msg.get("text", ""))) or ""
                ).strip()
                if content:
                    turns.append(f"{role}: {content}")
            elif msg:
                turns.append(str(msg).strip())
    elif isinstance(history, dict):
        for role, content in history.items():
            if content:
                turns.append(f"{role}: {str(content).strip()}")
    else:
        turns.append(str(history).strip())

    if not turns:
        return question
    return "Conversation context:\n" + "\n".join(turns) + f"\n\nCurrent follow-up: {question}"


build_context_query = build_effective_query


def source_matches(
    expected: ExpectedSource,
    metadata: dict[str, Any],
) -> bool:
    if str(metadata.get("document_id", "")).upper() != expected.document_id:
        return False

    if expected.section is None:
        return True

    actual_section = str(metadata.get("section", "")).strip()
    return actual_section == expected.section


def calculate_metrics(
    question: dict[str, Any],
    retrieved: list[Any],
    latency_ms: float,
) -> dict[str, Any]:
    expected = parse_expected_sources(
        question.get("expected_source_documents", [])
    )

    matched_ranks = []

    for rank, chunk in enumerate(retrieved[:TOP_K], start=1):
        if any(
            source_matches(source, chunk.metadata)
            for source in expected
        ):
            matched_ranks.append(rank)

    expected_keys = {
        (source.document_id, source.section)
        for source in expected
    }

    found_keys = set()

    for source in expected:
        if any(
            source_matches(source, chunk.metadata)
            for chunk in retrieved[:TOP_K]
        ):
            found_keys.add((source.document_id, source.section))

    source_recall = (
        len(found_keys) / len(expected_keys)
        if expected_keys else 0.0
    )

    evidence = question.get("expected_evidence_keywords", [])
    retrieved_text = "\n".join(
        chunk.text for chunk in retrieved[:TOP_K]
    ).casefold()

    matched_keywords = [
        keyword
        for keyword in evidence
        if keyword.casefold() in retrieved_text
    ]

    keyword_coverage = (
        len(matched_keywords) / len(evidence)
        if evidence else 0.0
    )

    return {
        "question_id": question["question_id"],
        "category": question.get("category", "unknown"),
        "difficulty": question.get("difficulty", "unknown"),
        "principal_role": ROLE_BY_QUESTION.get(
            question["question_id"], "UNASSIGNED"
        ),
        "hit_at_5": bool(matched_ranks),
        "mrr_at_5": 1 / matched_ranks[0] if matched_ranks else 0.0,
        "source_recall_at_5": source_recall,
        "expected_source_count": len(expected_keys),
        "retrieved_source_count": len(found_keys),
        "keyword_coverage": keyword_coverage,
        "matched_keywords": matched_keywords,
        "expected_keywords": evidence,
        "latency_ms": round(latency_ms, 2),
        "retrieved": [
            {
                "rank": rank,
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.metadata.get("document_id"),
                "section": chunk.metadata.get("section"),
                "access_level": chunk.metadata.get("access_level"),
                "distance": chunk.distance,
                "text_preview": chunk.text[:300],
            }
            for rank, chunk in enumerate(retrieved[:TOP_K], start=1)
        ],
    }


def run_one(
    retriever: HybridRetriever,
    question: dict[str, Any],
    query: str,
) -> dict[str, Any]:
    question_id = question["question_id"]
    role = ROLE_BY_QUESTION.get(question_id)

    if not role:
        raise ValueError(f"No evaluation role configured for {question_id}")

    principal = UserPrincipal(
        user_id=f"evaluation-{question_id.lower()}",
        role=role,
    )

    start = time.perf_counter()

    retrieved = retriever.retrieve(
        query=query,
        principal=principal,
        top_k=TOP_K,
    )

    elapsed_ms = (time.perf_counter() - start) * 1000

    return calculate_metrics(question, retrieved, elapsed_ms)


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}

    return {
        "question_count": len(rows),
        "hit_at_5": round(
            sum(row["hit_at_5"] for row in rows) / len(rows), 4
        ),
        "mrr_at_5": round(
            statistics.mean(row["mrr_at_5"] for row in rows), 4
        ),
        "source_recall_at_5": round(
            statistics.mean(row["source_recall_at_5"] for row in rows), 4
        ),
        "keyword_coverage": round(
            statistics.mean(row["keyword_coverage"] for row in rows), 4
        ),
        "mean_latency_ms": round(
            statistics.mean(row["latency_ms"] for row in rows), 2
        ),
        "median_latency_ms": round(
            statistics.median(row["latency_ms"] for row in rows), 2
        ),
    }


def write_reports(
    output_dir: Path,
    results: dict[str, list[dict[str, Any]]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "project": "Meridian Enterprise RAG",
        "top_k": TOP_K,
        "variants": {
            name: aggregate(rows)
            for name, rows in results.items()
        },
        "categories": {},
    }

    for variant, rows in results.items():
        grouped = defaultdict(list)

        for row in rows:
            grouped[row["category"]].append(row)

        summary["categories"][variant] = {
            category: aggregate(category_rows)
            for category, category_rows in grouped.items()
        }

        csv_path = output_dir / f"{variant}.csv"

        with csv_path.open("w", newline="", encoding="utf-8") as file:
            if rows:
                writer = csv.DictWriter(
                    file,
                    fieldnames=[
                        "question_id",
                        "category",
                        "principal_role",
                        "hit_at_5",
                        "mrr_at_5",
                        "source_recall_at_5",
                        "keyword_coverage",
                        "latency_ms",
                    ],
                )
                writer.writeheader()

                for row in rows:
                    writer.writerow({
                        key: row[key]
                        for key in writer.fieldnames
                    })

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    (output_dir / "all_results.json").write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# Meridian Enterprise RAG — Retrieval Evaluation",
        "",
        f"Top K: {TOP_K}",
        "",
        "| Variant | Questions | Hit@5 | MRR@5 | Source Recall@5 | Keyword Coverage | Mean Latency |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for name, metrics in summary["variants"].items():
        lines.append(
            f"| {name} | {metrics['question_count']} "
            f"| {metrics['hit_at_5']:.3f} "
            f"| {metrics['mrr_at_5']:.3f} "
            f"| {metrics['source_recall_at_5']:.3f} "
            f"| {metrics['keyword_coverage']:.3f} "
            f"| {metrics['mean_latency_ms']:.2f} ms |"
        )

    lines.extend(["", "## Category results", ""])

    for variant, categories in summary["categories"].items():
        lines.extend([f"### {variant}", ""])

        for category, metrics in categories.items():
            lines.append(
                f"- **{category}:** "
                f"Hit@5={metrics['hit_at_5']:.3f}, "
                f"MRR@5={metrics['mrr_at_5']:.3f}, "
                f"Source Recall@5={metrics['source_recall_at_5']:.3f}, "
                f"Keyword Coverage={metrics['keyword_coverage']:.3f}"
            )

        lines.append("")

    lines.extend([
        "## Interpretation notes",
        "",
        "- Adversarial cases measure evidence retrieval only here; "
        "the evaluator does not test generated-answer refusal.",
        "- Access-denied expected sources can lower retrieval recall. "
        "Inspect each question's principal and retrieved metadata.",
        "- Keyword coverage is a lexical indicator, not a semantic "
        "faithfulness score.",
        "- Query rewrite impact must be judged against baseline "
        "and context-enriched results.",
    ])

    (output_dir / "evaluation_report.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def run_evaluation() -> None:
    dataset_path = Path(settings.evaluation_dataset_path)

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {dataset_path}"
        )

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    questions = dataset.get("questions", [])

    if not questions:
        raise ValueError("Dataset contains no questions.")

    missing_roles = [
        item["question_id"]
        for item in questions
        if item["question_id"] not in ROLE_BY_QUESTION
    ]

    if missing_roles:
        raise ValueError(f"Missing role mappings: {missing_roles}")

    noop_rewriter = NoOpRewriter()
    live_rewriter = QueryRewriter()
    retriever = HybridRetriever(query_rewriter=noop_rewriter)

    results = {
        "baseline": [],
        "context_enriched": [],
        "rewritten": [],
    }

    for index, question in enumerate(questions, start=1):
        question_id = question["question_id"]
        raw_query = question["question"]
        contextual_query = build_effective_query(question)
        has_history = bool(question.get("conversation_history"))

        print(f"[{index}/{len(questions)}] {question_id}")

        # Baseline always uses the original question.
        retriever.query_rewriter = noop_rewriter
        results["baseline"].append(
            run_one(retriever, question, raw_query)
        )

        # Context-enriched variant is only different when history exists.
        if has_history:
            results["context_enriched"].append(
                run_one(
                    retriever,
                    question,
                    contextual_query,
                )
            )

        # Rewriter receives the contextualized question when history exists.
        retriever.query_rewriter = live_rewriter
        results["rewritten"].append(
            run_one(
                retriever,
                question,
                contextual_query,
            )
        )

    output_dir = Path("reports") / "retrieval_evaluation"
    write_reports(output_dir, results)

    print("\nEvaluation completed.")
    print(f"Questions: {len(questions)}")
    print(f"Reports: {output_dir.resolve()}")

    for variant, rows in results.items():
        if rows:
            print(f"\n{variant.upper()}")
            print(json.dumps(aggregate(rows), indent=2))


class EvaluationMetricTests(unittest.TestCase):

    def test_parse_document_and_section(self):
        sources = parse_expected_sources([
            "MMT-CSB-004 v4.0, Section 7.1",
            "MMT-CHG-006 v1.6, CHG-002",
        ])

        self.assertEqual(len(sources), 2)
        self.assertEqual(sources[0].document_id, "MMT-CSB-004")
        self.assertEqual(sources[0].section, "7.1")
        self.assertEqual(sources[1].document_id, "MMT-CHG-006")
        self.assertIsNone(sources[1].section)

    def test_source_match_requires_section_when_present(self):
        expected = ExpectedSource("MMT-FLT-002", "4.2")

        self.assertTrue(
            source_matches(
                expected,
                {"document_id": "MMT-FLT-002", "section": "4.2"},
            )
        )

        self.assertFalse(
            source_matches(
                expected,
                {"document_id": "MMT-FLT-002", "section": "4.1"},
            )
        )

    def test_context_query_includes_history(self):
        question = {
            "question": "What happens if it goes below that?",
            "conversation_history": [
                {"role": "user", "content": "Minimum stock is 30 units."}
            ],
        }

        result = build_context_query(question)

        self.assertIn("30 units", result)
        self.assertIn("below that", result)

    def test_noop_rewriter_preserves_query(self):
        query = "Explain CHG-ERR-17"
        self.assertEqual(NoOpRewriter().rewrite(query), query)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run evaluator unit tests only.",
    )
    args = parser.parse_args()

    if args.self_test:
        unittest.main(argv=["retrieval_evaluator"], exit=False)
    else:
        run_evaluation()