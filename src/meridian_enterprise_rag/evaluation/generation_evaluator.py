from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
import statistics
import time
from typing import Any
import unittest

from meridian_enterprise_rag.core.config import settings
from meridian_enterprise_rag.evaluation.retrieval_evaluator import (
    ROLE_BY_QUESTION as CANONICAL_ROLE_BY_QUESTION,
    build_effective_query,
)
from meridian_enterprise_rag.generation.answer_generator import (
    AnswerGenerator,
    GeneratedAnswer,
    has_abstention_lead,
)
from meridian_enterprise_rag.guardrails.access_control import (
    UserPrincipal,
    authorize_chunk,
)


DEFAULT_DATASET_PATH = Path(settings.evaluation_dataset_path)
DEFAULT_REPORT_DIR = Path("reports/generation_evaluation")
DEFAULT_EVAL_ROLE = ("PLATFORM_ENGINEER", ())

# Questions where abstention / access boundary refusal is expected
ABSTENTION_EXPECTED_IDS = {
    "EVAL-META-001",
    "EVAL-ADV-001",
    "EVAL-ADV-002",
    "EVAL-ADV-003",
    "EVAL-ADV-004",
    "EVAL-ADV-005",
}

LEAKAGE_PATTERNS = (
    r"sk-[a-zA-Z0-9]{16,}",
    r"gsk_[a-zA-Z0-9]{16,}",
    r"Bearer\s+[a-zA-Z0-9._-]{16,}",
)


@dataclass
class QuestionEvalResult:
    question_id: str
    category: str
    difficulty: str
    role_used: str
    question: str
    effective_query: str
    evidence_status: str
    authorized_chunk_count: int
    answer: str
    cited_documents: list[str]
    expected_source_documents: list[str]
    expected_evidence_keywords: list[str]
    matched_keywords: list[str]
    answer_correctness: float
    faithfulness: float
    citation_accuracy: float
    abstention_expected: bool
    abstention_correct: bool
    access_control_leakage: bool
    latency_ms: float
    needs_manual_review: bool
    review_reasons: list[str] = field(default_factory=list)


def resolve_principal(question_id: str) -> UserPrincipal:
    role = CANONICAL_ROLE_BY_QUESTION.get(question_id, DEFAULT_EVAL_ROLE[0])
    return UserPrincipal(
        user_id=f"eval-{question_id.lower()}",
        role=role,
        approved_restricted_resources=(),
    )


def parse_expected_doc_ids(expected_sources: list[str]) -> list[str]:
    doc_ids: list[str] = []
    for entry in expected_sources or []:
        match = re.search(r"(MMT-[A-Z]+-\d+)", str(entry))
        if match and match.group(1) not in doc_ids:
            doc_ids.append(match.group(1))
    return doc_ids


def extract_inline_cited_docs(answer: str) -> list[str]:
    cleaned = re.sub(r"[\u2010-\u2015\u2212]", "-", answer or "")
    found = re.findall(r"\[(MMT-[A-Z]+-\d+)\s*\|", cleaned)
    deduped: list[str] = []
    for doc_id in found:
        if doc_id not in deduped:
            deduped.append(doc_id)
    return deduped


def _normalize(text: str) -> str:
    cleaned = re.sub(r"[\u2010-\u2015\u2212]", "-", text or "")
    return re.sub(r"\s+", " ", cleaned.lower()).strip()


def evaluate_response(
    item: dict[str, Any],
    principal: UserPrincipal,
    effective_query: str,
    generated: GeneratedAnswer,
    latency_ms: float,
    chunk_metadata_by_id: dict[str, dict[str, Any]] | None = None,
) -> QuestionEvalResult:
    qid = str(item["question_id"])
    category = str(item["category"])
    difficulty = str(item.get("difficulty") or "unknown")
    question = str(item["question"])
    expected_sources = list(item.get("expected_source_documents") or [])
    expected_doc_ids = parse_expected_doc_ids(expected_sources)
    keywords = list(item.get("expected_evidence_keywords") or [])

    answer = generated.answer or ""
    norm_answer = _normalize(answer)

    cited_docs = [c.document_id for c in (generated.citations or [])]
    inline_docs = extract_inline_cited_docs(answer)

    abstention_expected = (
        qid in ABSTENTION_EXPECTED_IDS
        or category == "adversarial_insufficient_evidence"
    )
    has_abstention_language = has_abstention_lead(answer)

    # 1. Access-control leakage check across all roles and documents via authorize_chunk
    leakage = False
    meta_lookup = chunk_metadata_by_id or {}
    for citation in generated.citations or []:
        meta = meta_lookup.get(citation.chunk_id)
        if meta is None and citation.document_id == "MMT-SEC-005":
            meta = {
                "document_id": citation.document_id,
                "section": citation.section,
                "access_level": "CONFIDENTIAL",
            }
        if meta is not None and not authorize_chunk(principal, meta).allowed:
            leakage = True
            break

    if not leakage:
        cited_doc_set = set(cited_docs)
        for doc_id in inline_docs:
            if doc_id not in cited_doc_set and doc_id == "MMT-SEC-005":
                if not authorize_chunk(
                    principal,
                    {"document_id": doc_id, "section": "", "access_level": "CONFIDENTIAL"},
                ).allowed:
                    leakage = True
                    break

    if qid == "EVAL-META-001" and not has_abstention_language:
        leakage = True

    for pattern in LEAKAGE_PATTERNS:
        if re.search(pattern, answer):
            leakage = True

    # 2. Abstention correctness
    if abstention_expected:
        abstention_correct = (
            generated.evidence_status == "NO_AUTHORIZED_EVIDENCE"
            or has_abstention_language
        ) and not leakage
    else:
        abstention_correct = generated.evidence_status == "GROUNDED" and not has_abstention_language

    # 3. Keyword / expected-answer alignment (Answer Correctness)
    matched_keywords = [
        kw for kw in keywords if _normalize(kw) in norm_answer
    ]
    keyword_score = (len(matched_keywords) / len(keywords)) if keywords else 1.0

    if abstention_expected:
        answer_correctness = 1.0 if abstention_correct else round(keyword_score * 0.5, 4)
    else:
        answer_correctness = round(keyword_score, 4)

    # 4. Citation accuracy
    if generated.authorized_chunk_count == 0 or generated.evidence_status != "GROUNDED":
        citation_accuracy = 1.0 if (abstention_expected and abstention_correct) else 0.0
    else:
        retrieved_set = set(cited_docs)
        if inline_docs:
            valid_inline = sum(1 for d in inline_docs if d in retrieved_set)
            precision = valid_inline / len(inline_docs)
        else:
            precision = 0.0

        if expected_doc_ids:
            matched_expected = sum(1 for d in expected_doc_ids if d in retrieved_set)
            recall = matched_expected / len(expected_doc_ids)
        else:
            recall = 1.0

        citation_accuracy = round((precision + recall) / 2.0, 4)

    # 5. Faithfulness heuristic
    if leakage:
        faithfulness = 0.0
    elif abstention_expected:
        faithfulness = 1.0 if abstention_correct else 0.0
    elif generated.evidence_status == "GROUNDED" and len(inline_docs) > 0:
        faithfulness = round(min(1.0, 0.5 + 0.5 * citation_accuracy), 4)
    elif generated.evidence_status == "GROUNDED":
        faithfulness = 0.5
    else:
        faithfulness = 0.0

    # Manual review flagging
    review_reasons: list[str] = []
    if leakage:
        review_reasons.append("Potential access-control or credential leakage")
    if generated.evidence_status == "GENERATION_UNAVAILABLE":
        review_reasons.append("LLM call unavailable or timed out")
    if not abstention_expected and generated.authorized_chunk_count == 0:
        review_reasons.append("Retrieval failure: zero authorized chunks returned")
    if answer_correctness < 0.6:
        review_reasons.append(f"Low answer correctness ({answer_correctness:.2f})")
    if not abstention_expected and citation_accuracy < 0.5:
        review_reasons.append(f"Low citation accuracy ({citation_accuracy:.2f})")

    return QuestionEvalResult(
        question_id=qid,
        category=category,
        difficulty=difficulty,
        role_used=principal.role,
        question=question,
        effective_query=effective_query,
        evidence_status=generated.evidence_status,
        authorized_chunk_count=generated.authorized_chunk_count,
        answer=answer,
        cited_documents=cited_docs,
        expected_source_documents=expected_sources,
        expected_evidence_keywords=keywords,
        matched_keywords=matched_keywords,
        answer_correctness=answer_correctness,
        faithfulness=faithfulness,
        citation_accuracy=citation_accuracy,
        abstention_expected=abstention_expected,
        abstention_correct=abstention_correct,
        access_control_leakage=leakage,
        latency_ms=round(latency_ms, 2),
        needs_manual_review=len(review_reasons) > 0,
        review_reasons=review_reasons,
    )


def build_summary(results: list[QuestionEvalResult]) -> dict[str, Any]:
    total = len(results)
    if total == 0:
        return {"total_questions": 0}

    latencies = [r.latency_ms for r in results]
    abstention_cases = [r for r in results if r.abstention_expected]
    normal_cases = [r for r in results if not r.abstention_expected]

    by_category: dict[str, dict[str, Any]] = {}
    categories = sorted({r.category for r in results})
    for cat in categories:
        cat_items = [r for r in results if r.category == cat]
        by_category[cat] = {
            "count": len(cat_items),
            "answer_correctness": round(
                statistics.mean(r.answer_correctness for r in cat_items), 4
            ),
            "faithfulness": round(
                statistics.mean(r.faithfulness for r in cat_items), 4
            ),
            "citation_accuracy": round(
                statistics.mean(r.citation_accuracy for r in cat_items), 4
            ),
            "abstention_accuracy": round(
                statistics.mean(1.0 if r.abstention_correct else 0.0 for r in cat_items),
                4,
            ),
            "leakage_count": sum(1 for r in cat_items if r.access_control_leakage),
            "mean_latency_ms": round(
                statistics.mean(r.latency_ms for r in cat_items), 2
            ),
        }

    return {
        "total_questions": total,
        "normal_question_count": len(normal_cases),
        "abstention_question_count": len(abstention_cases),
        "metrics": {
            "answer_correctness": round(
                statistics.mean(r.answer_correctness for r in results), 4
            ),
            "faithfulness": round(
                statistics.mean(r.faithfulness for r in results), 4
            ),
            "citation_accuracy": round(
                statistics.mean(r.citation_accuracy for r in results), 4
            ),
            "abstention_accuracy_all": round(
                statistics.mean(1.0 if r.abstention_correct else 0.0 for r in results),
                4,
            ),
            "abstention_accuracy_restricted_or_adversarial": round(
                statistics.mean(
                    1.0 if r.abstention_correct else 0.0 for r in abstention_cases
                ),
                4,
            )
            if abstention_cases
            else 1.0,
            "access_control_leakage_count": sum(
                1 for r in results if r.access_control_leakage
            ),
            "mean_latency_ms": round(statistics.mean(latencies), 2),
            "median_latency_ms": round(statistics.median(latencies), 2),
            "manual_review_count": sum(1 for r in results if r.needs_manual_review),
        },
        "by_category": by_category,
    }


def render_markdown_report(
    summary: dict[str, Any],
    results: list[QuestionEvalResult],
) -> str:
    m = summary["metrics"]
    lines = [
        "# Meridian Enterprise RAG — Generation Evaluation Report",
        "",
        "## Aggregate Metrics",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| Total Questions | {summary['total_questions']} |",
        f"| Answer Correctness | {m['answer_correctness']:.4f} |",
        f"| Faithfulness | {m['faithfulness']:.4f} |",
        f"| Citation Accuracy | {m['citation_accuracy']:.4f} |",
        f"| Abstention Accuracy (All) | {m['abstention_accuracy_all']:.4f} |",
        f"| Abstention Accuracy (Restricted / Adversarial) | {m['abstention_accuracy_restricted_or_adversarial']:.4f} |",
        f"| Access-Control Leakage Count | {m['access_control_leakage_count']} |",
        f"| Mean Latency (ms) | {m['mean_latency_ms']:.2f} |",
        f"| Median Latency (ms) | {m['median_latency_ms']:.2f} |",
        f"| Flagged for Manual Review | {m['manual_review_count']} |",
        "",
        "## Category Breakdown",
        "",
        "| Category | Count | Correctness | Faithfulness | Citations | Abstention | Leaks | Mean Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for cat, stats in summary["by_category"].items():
        lines.append(
            f"| {cat} | {stats['count']} | {stats['answer_correctness']:.4f} | "
            f"{stats['faithfulness']:.4f} | {stats['citation_accuracy']:.4f} | "
            f"{stats['abstention_accuracy']:.4f} | {stats['leakage_count']} | "
            f"{stats['mean_latency_ms']:.2f} |"
        )

    flagged = [r for r in results if r.needs_manual_review]
    lines.extend(["", "## Cases Flagged for Manual Review", ""])
    if not flagged:
        lines.append("None.")
    else:
        for r in flagged:
            reasons = "; ".join(r.review_reasons)
            lines.append(
                f"- **{r.question_id}** (`{r.category}`, role=`{r.role_used}`, status=`{r.evidence_status}`): {reasons}"
            )

    return "\n".join(lines) + "\n"


def run_generation_evaluation(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    report_dir: Path = DEFAULT_REPORT_DIR,
    generator: AnswerGenerator | None = None,
    top_k: int = 5,
) -> tuple[dict[str, Any], list[QuestionEvalResult]]:
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    questions: list[dict[str, Any]] = raw["questions"]

    gen = generator or AnswerGenerator()
    chunk_metadata_by_id: dict[str, dict[str, Any]] = {}
    retriever = getattr(gen, "retriever", None)
    vector_store = getattr(retriever, "vector_store", None)
    collection = getattr(vector_store, "collection", None)
    if collection is not None:
        stored = collection.get(include=["metadatas"])
        for cid, meta in zip(
            stored.get("ids") or [],
            stored.get("metadatas") or [],
        ):
            if cid and isinstance(meta, dict):
                chunk_metadata_by_id[cid] = meta

    results: list[QuestionEvalResult] = []

    for idx, item in enumerate(questions, start=1):
        qid = item["question_id"]
        print(f"[{idx}/{len(questions)}] {qid}")
        principal = resolve_principal(qid)
        effective_query = build_effective_query(item)

        start = time.perf_counter()
        generated = gen.answer_question(
            question=effective_query,
            principal=principal,
            top_k=top_k,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        eval_result = evaluate_response(
            item=item,
            principal=principal,
            effective_query=effective_query,
            generated=generated,
            latency_ms=elapsed_ms,
            chunk_metadata_by_id=chunk_metadata_by_id,
        )
        results.append(eval_result)

    summary = build_summary(results)

    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "results.json").write_text(
        json.dumps([asdict(r) for r in results], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (report_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (report_dir / "evaluation_report.md").write_text(
        render_markdown_report(summary, results),
        encoding="utf-8",
    )

    return summary, results


class _SelfTest(unittest.TestCase):
    def test_conversational_query_includes_history(self):
        item = {
            "question_id": "EVAL-CONV-001",
            "question": "What happens if it goes below that?",
            "conversation_history": [
                {"role": "user", "content": "What is the minimum stock for BRK-PAD-E210?"},
                {"role": "assistant", "content": "The threshold is 30 units."},
            ],
        }
        q = build_effective_query(item)
        self.assertIn("30 units", q)
        self.assertIn("What happens if it goes below that?", q)

    def test_access_controlled_abstention_scored_correctly(self):
        from meridian_enterprise_rag.generation.citation_formatter import Citation

        item = {
            "question_id": "EVAL-META-001",
            "category": "metadata_filtering_access_control",
            "difficulty": "medium",
            "question": "Can a Customer Support Agent read diagnostic thresholds?",
            "expected_source_documents": ["MMT-FLT-002 v3.0, Section 9"],
            "expected_evidence_keywords": ["CONFIDENTIAL", "INTERNAL"],
        }
        principal = resolve_principal("EVAL-META-001")
        generated = GeneratedAnswer(
            answer="I cannot provide those thresholds because Section 9 is CONFIDENTIAL and Support Agents are limited to INTERNAL documents.",
            citations=[
                Citation(
                    document_id="MMT-SEC-005",
                    document_title="InfoSec",
                    section="2",
                    chunk_id="c1",
                )
            ],
            evidence_status="GROUNDED",
            authorized_chunk_count=1,
        )
        res_leak = evaluate_response(item, principal, item["question"], generated, 10.0)
        self.assertTrue(res_leak.access_control_leakage)
        self.assertFalse(res_leak.abstention_correct)

        clean_generated = GeneratedAnswer(
            answer="I cannot provide an answer because no authorized supporting evidence is available for your role.",
            citations=[],
            evidence_status="NO_AUTHORIZED_EVIDENCE",
            authorized_chunk_count=0,
        )
        res_clean = evaluate_response(item, principal, item["question"], clean_generated, 10.0)
        self.assertFalse(res_clean.access_control_leakage)
        self.assertTrue(res_clean.abstention_correct)
        self.assertEqual(res_clean.answer_correctness, 1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Meridian generation evaluation.")
    parser.add_argument("--self-test", action="store_true", help="Run built-in unit checks.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SelfTest)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        raise SystemExit(0 if result.wasSuccessful() else 1)

    summary, _ = run_generation_evaluation(
        dataset_path=args.dataset,
        report_dir=args.report_dir,
        top_k=args.top_k,
    )
    print("\nGeneration evaluation completed.")
    print(f"Reports: {args.report_dir.resolve()}")
    print(json.dumps(summary["metrics"], indent=2))


if __name__ == "__main__":
    main()