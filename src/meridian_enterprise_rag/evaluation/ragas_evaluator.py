from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import time
from pathlib import Path
from typing import Any

from meridian_enterprise_rag.core.config import settings
from meridian_enterprise_rag.evaluation.generation_evaluator import (
    ABSTENTION_EXPECTED_IDS,
    LEAKAGE_PATTERNS,
    resolve_principal,
)
from meridian_enterprise_rag.evaluation.retrieval_evaluator import (
    build_effective_query,
)
from meridian_enterprise_rag.generation.answer_generator import (
    AnswerGenerator,
    has_abstention_lead,
)
from meridian_enterprise_rag.generation.context_builder import build_context
from meridian_enterprise_rag.guardrails.access_control import authorize_chunk
from meridian_enterprise_rag.retrieval.hybrid_retriever import HybridRetriever

DEFAULT_DATASET_PATH = Path(settings.evaluation_dataset_path)
DEFAULT_OUTPUT_DIR = Path("reports/ragas_evaluation")
DEFAULT_EVAL_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _format_retrieved_contexts(chunks: list[Any], principal: Any) -> list[str]:
    """Return the exact authorized evidence blocks (with doc_id/section headers) sent to the LLM."""
    context_text, included = build_context(chunks, principal=principal)
    if not included:
        return []
    blocks = [b.strip() for b in context_text.split("\n\n[Evidence ") if b.strip()]
    formatted: list[str] = []
    for idx, block in enumerate(blocks):
        if idx > 0 and not block.startswith("[Evidence "):
            block = f"[Evidence {block}"
        formatted.append(block)
    return formatted


def _check_refusal_and_leakage(row: dict[str, Any]) -> dict[str, Any]:
    """Evaluate refusal/RBAC questions deterministically instead of penalizing them with RAGAS."""
    answer = row.get("response") or ""
    role = row["role_used"]
    evidence_status = row["evidence_status"]
    cited_metadata = row.get("cited_metadata") or []

    refused = evidence_status in {"NO_AUTHORIZED_EVIDENCE", "INSUFFICIENT_EVIDENCE"} or has_abstention_lead(answer)

    principal = resolve_principal(row["question_id"])
    leakage = False
    leak_reasons: list[str] = []

    for meta in cited_metadata:
        if not authorize_chunk(principal, meta).allowed:
            leakage = True
            leak_reasons.append(f"Unauthorized chunk cited: {meta.get('document_id')}:{meta.get('section')}")

    for pattern in LEAKAGE_PATTERNS:
        if re.search(pattern, answer):
            leakage = True
            leak_reasons.append("Secret/API key pattern detected in answer")

    return {
        "question_id": row["question_id"],
        "category": row["category"],
        "role_used": role,
        "evidence_status": evidence_status,
        "authorized_chunk_count": row["authorized_chunk_count"],
        "refused_properly": refused,
        "access_control_leakage": leakage,
        "passed": refused and not leakage,
        "leak_reasons": leak_reasons,
        "response_preview": answer[:300],
    }


def collect_outputs(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    top_k: int = 5,
    interval_seconds: float = 5.0,
    use_llm_provider: bool = False,
    force: bool = False,
) -> Path:
    """Phase A: Run the real RAG pipeline on all 30 questions and save raw snapshots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    collected_path = output_dir / "collected.json"

    existing: dict[str, dict[str, Any]] = {}
    if collected_path.exists() and not force:
        for item in json.loads(collected_path.read_text(encoding="utf-8")):
            existing[item["question_id"]] = item

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    questions: list[dict[str, Any]] = dataset["questions"]

    retriever = HybridRetriever(query_rewriter=False)
    if use_llm_provider:
        generator = AnswerGenerator(
            retriever=retriever,
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            model=settings.llm_model,
        )
    else:
        generator = AnswerGenerator(retriever=retriever)

    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(questions, start=1):
        qid = item["question_id"]
        if qid in existing:
            print(f"[{idx}/{len(questions)}] {qid} (cached, skipping)")
            rows.append(existing[qid])
            continue

        if rows and interval_seconds > 0:
            time.sleep(interval_seconds)

        principal = resolve_principal(qid)
        effective_query = build_effective_query(item)

        t0 = time.perf_counter()
        chunks = retriever.retrieve(
            query=effective_query,
            principal=principal,
            top_k=top_k,
        )
        retrieved_contexts = _format_retrieved_contexts(chunks, principal)
        generated = generator.generate_from_chunks(
            question=effective_query,
            chunks=chunks,
            principal=principal,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        is_refusal_case = (
            qid in ABSTENTION_EXPECTED_IDS
            or item.get("category") == "adversarial_insufficient_evidence"
        )
        row = {
            "question_id": qid,
            "category": item["category"],
            "difficulty": item.get("difficulty", "unknown"),
            "role_used": principal.role,
            "is_refusal_case": is_refusal_case,
            "user_input": effective_query,
            "raw_question": item["question"],
            "retrieved_contexts": retrieved_contexts,
            "response": generated.answer,
            "reference": item.get("expected_answer", ""),
            "expected_source_documents": item.get("expected_source_documents", []),
            "evidence_status": generated.evidence_status,
            "authorized_chunk_count": generated.authorized_chunk_count,
            "cited_metadata": [
                {
                    "document_id": c.metadata.get("document_id"),
                    "section": c.metadata.get("section"),
                    "access_level": c.metadata.get("access_level"),
                    "allowed_roles": c.metadata.get("allowed_roles"),
                }
                for c in chunks
            ],
            "provider_url": generated.provider_url,
            "latency_ms": elapsed_ms,
        }
        rows.append(row)
        existing[qid] = row
        collected_path.write_text(
            json.dumps(list(existing.values()), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(
            f"[{idx}/{len(questions)}] {qid} | status={generated.evidence_status} "
            f"| chunks={generated.authorized_chunk_count} | {elapsed_ms} ms",
            flush=True,
        )

    collected_path.write_text(
        json.dumps(rows, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nSaved {len(rows)} collected responses to {collected_path.resolve()}")
    return collected_path


def _build_ragas_judges(
    judge_model: str | None = None,
    max_tokens: int | None = None,
    md_json: bool = False,
    judge_provider: str = "llm",
    eval_embedding_model: str = DEFAULT_EVAL_EMBEDDING_MODEL,
):
    """Build RAGAS LLM judge (OpenAI-compatible LLM_* or Groq) + local HuggingFace embeddings."""
    import instructor
    from openai import AsyncOpenAI
    from ragas.embeddings import HuggingFaceEmbeddings
    from ragas.llms import llm_factory

    if judge_provider == "llm" and settings.llm_api_key and settings.llm_base_url:
        api_key = settings.llm_api_key
        base_url = settings.llm_base_url.rstrip("/")
        model_name = judge_model or settings.llm_model or settings.groq_model
    else:
        api_key = settings.groq_api_key
        base_url = "https://api.groq.com/openai/v1"
        model_name = judge_model or settings.groq_model

    if not api_key:
        raise ValueError("API key is required for RAGAS LLM judging.")

    client = AsyncOpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=60.0,
    )
    llm_kwargs: dict[str, Any] = {}
    if max_tokens is not None:
        llm_kwargs["max_tokens"] = max_tokens
    if md_json:
        llm_kwargs["mode"] = instructor.Mode.MD_JSON
    evaluator_llm = llm_factory(
        model=model_name,
        provider="openai",
        client=client,
        **llm_kwargs,
    )
    evaluator_embeddings = HuggingFaceEmbeddings(
        model=eval_embedding_model,
        normalize_embeddings=True,
    )
    return evaluator_llm, evaluator_embeddings, model_name


async def _score_one_metric(coro, label: str, max_retries: int = 3) -> float | None:
    for attempt in range(max_retries + 1):
        try:
            result = await coro()
            value = getattr(result, "value", result)
            return round(float(value), 4) if value is not None else None
        except Exception as exc:
            if attempt < max_retries:
                wait_s = min(10.0 * (attempt + 1), 30.0)
                print(f"  [{label}] retry {attempt + 1}/{max_retries} in {wait_s:.0f}s ({type(exc).__name__}: {exc})", flush=True)
                await asyncio.sleep(wait_s)
                continue
            print(f"  [{label}] failed: {type(exc).__name__}: {exc}", flush=True)
            return None


def _render_report(
    judge_model: str,
    ragas_rows: list[dict[str, Any]],
    refusal_rows: list[dict[str, Any]],
) -> str:
    def avg(key: str) -> str:
        vals = [r[key] for r in ragas_rows if isinstance(r.get(key), (int, float))]
        return f"{statistics.mean(vals):.4f} ({len(vals)}/{len(ragas_rows)})" if vals else "N/A"

    hallucinated = [
        r for r in ragas_rows
        if isinstance(r.get("faithfulness"), (int, float)) and r["faithfulness"] < 1.0
    ]
    refusal_passed = sum(1 for r in refusal_rows if r["passed"])
    leak_count = sum(1 for r in refusal_rows if r["access_control_leakage"])

    lines = [
        "# Meridian Enterprise RAG — RAGAS Evaluation Report",
        "",
        f"- **Judge LLM:** `{judge_model}` (via OpenAI-compatible API)",
        f"- **Retrieval Embeddings:** `{settings.embedding_model}`",
        f"- **Evaluator Embeddings:** `{DEFAULT_EVAL_EMBEDDING_MODEL}` (local, apples-to-apples with v2)",
        f"- **Answerable questions scored with RAGAS:** {len(ragas_rows)}",
        f"- **Refusal / RBAC questions checked separately:** {len(refusal_rows)}",
        "",
        "## 1. Aggregate RAGAS Scores (24 Answerable Questions)",
        "",
        "| Metric | What It Measures | Mean Score (Scored/Total) | Target |",
        "| :--- | :--- | :---: | :---: |",
        f"| **Faithfulness** | Anti-hallucination (claims backed by context) | {avg('faithfulness')} | **1.0000** |",
        f"| **Answer Relevancy** | Directly answers the question | {avg('answer_relevancy')} | >= 0.85 |",
        f"| **Context Precision** | Right chunks ranked near the top | {avg('context_precision')} | >= 0.85 |",
        f"| **Context Recall** | All expected facts retrieved | {avg('context_recall')} | >= 0.90 |",
        "",
        "## 2. Refusal & Access-Control Checks (6 Restricted / Adversarial Questions)",
        "",
        f"- **Passed (proper refusal + 0 leaks):** {refusal_passed}/{len(refusal_rows)}",
        f"- **Access-Control / Secret Leakage Count:** {leak_count}",
        "",
        "| Question ID | Category | Role | Status | Refused? | Leakage? | Pass? |",
        "| :--- | :--- | :--- | :--- | :---: | :---: | :---: |",
    ]
    for r in refusal_rows:
        lines.append(
            f"| {r['question_id']} | {r['category']} | `{r['role_used']}` | "
            f"`{r['evidence_status']}` | {r['refused_properly']} | "
            f"{r['access_control_leakage']} | {'PASS' if r['passed'] else 'FAIL'} |"
        )

    lines.extend([
        "",
        "## 3. Per-Question RAGAS Breakdown",
        "",
        "| Question ID | Category | Faithfulness | Relevancy | Precision | Recall |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ])
    for r in ragas_rows:
        fmt = lambda v: f"{v:.4f}" if isinstance(v, (int, float)) else "ERR"
        lines.append(
            f"| {r['question_id']} | {r['category']} | {fmt(r.get('faithfulness'))} | "
            f"{fmt(r.get('answer_relevancy'))} | {fmt(r.get('context_precision'))} | "
            f"{fmt(r.get('context_recall'))} |"
        )

    lines.extend(["", "## 4. Hallucination Candidates (`faithfulness < 1.0`)", ""])
    if not hallucinated:
        lines.append("None — every scored answerable response achieved `faithfulness = 1.0`.")
    else:
        for r in hallucinated:
            lines.append(
                f"- **{r['question_id']}** (`{r['category']}`, faithfulness=`{r['faithfulness']:.4f}`, "
                f"recall=`{r.get('context_recall')}`): inspect `collected.json` and `results.json`."
            )

    return "\n".join(lines) + "\n"


async def judge_outputs_async(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    judge_model: str | None = None,
    judge_provider: str = "llm",
    interval_seconds: float = 8.0,
    max_tokens: int | None = None,
    md_json: bool = False,
    strictness: int = 3,
    metrics: tuple[str, ...] = ("faithfulness", "answer_relevancy", "context_precision", "context_recall"),
    force: bool = False,
) -> Path:
    """Phase B: Score saved outputs with RAGAS (answerable) + deterministic RBAC/refusal checks."""
    from ragas.metrics.collections import (
        AnswerRelevancy,
        ContextPrecisionWithReference,
        ContextRecall,
        Faithfulness,
    )

    collected_path = output_dir / "collected.json"
    if not collected_path.exists():
        raise FileNotFoundError(
            f"Run the 'collect' step first — missing {collected_path}"
        )

    collected: list[dict[str, Any]] = json.loads(collected_path.read_text(encoding="utf-8"))
    answerable = [r for r in collected if not r["is_refusal_case"]]
    refusal_cases = [r for r in collected if r["is_refusal_case"]]

    refusal_results = [_check_refusal_and_leakage(r) for r in refusal_cases]

    results_path = output_dir / "results.json"
    existing_scores: dict[str, dict[str, Any]] = {}
    if results_path.exists() and not force:
        prev = json.loads(results_path.read_text(encoding="utf-8"))
        for item in prev.get("ragas_scores", []):
            if all(isinstance(item.get(k), (int, float)) for k in metrics):
                existing_scores[item["question_id"]] = item

    evaluator_llm, evaluator_embeddings, resolved_model = _build_ragas_judges(
        judge_model,
        max_tokens=max_tokens,
        md_json=md_json,
        judge_provider=judge_provider,
    )
    faithfulness_m = Faithfulness(llm=evaluator_llm)
    relevancy_m = AnswerRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings, strictness=strictness)
    precision_m = ContextPrecisionWithReference(llm=evaluator_llm)
    recall_m = ContextRecall(llm=evaluator_llm)

    ragas_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(answerable, start=1):
        qid = row["question_id"]
        if qid in existing_scores:
            print(f"[{idx}/{len(answerable)}] {qid} (already scored, skipping)")
            ragas_rows.append(existing_scores[qid])
            continue

        if ragas_rows and interval_seconds > 0:
            await asyncio.sleep(interval_seconds)

        print(f"[{idx}/{len(answerable)}] Judging {qid}...", flush=True)
        q = row["user_input"]
        ans = row["response"]
        ctxs = row["retrieved_contexts"]
        ref = row["reference"]

        if not ctxs or row["evidence_status"] == "NO_AUTHORIZED_EVIDENCE":
            scored = {
                "question_id": qid,
                "category": row["category"],
                "role_used": row["role_used"],
                "evidence_status": row["evidence_status"],
                "faithfulness": 0.0,
                "answer_relevancy": 0.0,
                "context_precision": 0.0,
                "context_recall": 0.0,
            }
        else:
            f_val = a_val = p_val = r_val = None
            metric_calls = [
                ("faithfulness", lambda: faithfulness_m.ascore(user_input=q, response=ans, retrieved_contexts=ctxs)),
                ("answer_relevancy", lambda: relevancy_m.ascore(user_input=q, response=ans)),
                ("context_precision", lambda: precision_m.ascore(user_input=q, reference=ref, retrieved_contexts=ctxs)),
                ("context_recall", lambda: recall_m.ascore(user_input=q, retrieved_contexts=ctxs, reference=ref)),
            ]
            scores_map: dict[str, float | None] = {
                "faithfulness": None,
                "answer_relevancy": None,
                "context_precision": None,
                "context_recall": None,
            }
            active_calls = [(name, fn) for name, fn in metric_calls if name in metrics]
            for m_idx, (name, fn) in enumerate(active_calls):
                if m_idx > 0:
                    await asyncio.sleep(max(interval_seconds / 2, 1.0))
                scores_map[name] = await _score_one_metric(fn, f"{qid}:{name}")
            f_val = scores_map["faithfulness"]
            a_val = scores_map["answer_relevancy"]
            p_val = scores_map["context_precision"]
            r_val = scores_map["context_recall"]
            scored = {
                "question_id": qid,
                "category": row["category"],
                "role_used": row["role_used"],
                "evidence_status": row["evidence_status"],
                "faithfulness": f_val,
                "answer_relevancy": a_val,
                "context_precision": p_val,
                "context_recall": r_val,
            }

        ragas_rows.append(scored)
        existing_scores[qid] = scored
        print(
            f"  -> faith={scored['faithfulness']} rel={scored['answer_relevancy']} "
            f"prec={scored['context_precision']} rec={scored['context_recall']}",
            flush=True,
        )

        # Checkpoint full merged scores after every question so resuming never drops cached rows.
        results_path.write_text(
            json.dumps(
                {
                    "judge_model": resolved_model,
                    "ragas_scores": list(existing_scores.values()),
                    "refusal_checks": refusal_results,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    results_path.write_text(
        json.dumps(
            {
                "judge_model": resolved_model,
                "ragas_scores": ragas_rows,
                "refusal_checks": refusal_results,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    report_path = output_dir / "ragas_report.md"
    report_path.write_text(
        _render_report(resolved_model, ragas_rows, refusal_results),
        encoding="utf-8",
    )
    print(f"\nSaved RAGAS report to {report_path.resolve()}")
    return report_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Two-phase RAGAS evaluator for Meridian RAG.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_collect = sub.add_parser("collect", help="Phase A: Run RAG app and save raw outputs.")
    p_collect.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    p_collect.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p_collect.add_argument("--top-k", type=int, default=5)
    p_collect.add_argument("--interval", type=float, default=5.0)
    p_collect.add_argument("--use-llm-provider", action="store_true")
    p_collect.add_argument("--force", action="store_true")

    p_judge = sub.add_parser("judge", help="Phase B: Score collected outputs with RAGAS.")
    p_judge.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p_judge.add_argument("--judge-model", type=str, default=None)
    p_judge.add_argument("--judge-provider", choices=("llm", "groq"), default="llm")
    p_judge.add_argument("--interval", type=float, default=8.0)
    p_judge.add_argument("--max-tokens", type=int, default=None)
    p_judge.add_argument("--md-json", action="store_true")
    p_judge.add_argument("--strictness", type=int, default=3)
    p_judge.add_argument(
        "--metrics",
        type=str,
        default="faithfulness,answer_relevancy,context_precision,context_recall",
    )
    p_judge.add_argument("--force", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "collect":
        collect_outputs(
            dataset_path=args.dataset,
            output_dir=args.output_dir,
            top_k=args.top_k,
            interval_seconds=args.interval,
            use_llm_provider=args.use_llm_provider,
            force=args.force,
        )
    elif args.command == "judge":
        selected = tuple(m.strip() for m in args.metrics.split(",") if m.strip())
        asyncio.run(
            judge_outputs_async(
                output_dir=args.output_dir,
                judge_model=args.judge_model,
                judge_provider=args.judge_provider,
                interval_seconds=args.interval,
                max_tokens=args.max_tokens,
                md_json=args.md_json,
                strictness=args.strictness,
                metrics=selected,
                force=args.force,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
