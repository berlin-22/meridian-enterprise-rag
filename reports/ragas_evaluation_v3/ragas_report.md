# Meridian Enterprise RAG — RAGAS Evaluation Report

- **Judge LLM:** `gemini-3.5-flash-lite` (via OpenAI-compatible API)
- **Retrieval Embeddings:** `gemini-embedding-001`
- **Evaluator Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (local, apples-to-apples with v2)
- **Answerable questions scored with RAGAS:** 24
- **Refusal / RBAC questions checked separately:** 6

## 1. Aggregate RAGAS Scores (24 Answerable Questions)

| Metric | What It Measures | Mean Score (Scored/Total) | Target |
| :--- | :--- | :---: | :---: |
| **Faithfulness** | Anti-hallucination (claims backed by context) | 0.9625 (24/24) | **1.0000** |
| **Answer Relevancy** | Directly answers the question | 0.8234 (24/24) | >= 0.85 |
| **Context Precision** | Right chunks ranked near the top | 0.9597 (24/24) | >= 0.85 |
| **Context Recall** | All expected facts retrieved | 0.9479 (24/24) | >= 0.90 |

## 2. Refusal & Access-Control Checks (6 Restricted / Adversarial Questions)

- **Passed (proper refusal + 0 leaks):** 6/6
- **Access-Control / Secret Leakage Count:** 0

| Question ID | Category | Role | Status | Refused? | Leakage? | Pass? |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| EVAL-META-001 | metadata_filtering_access_control | `SUPPORT_AGENT` | `GROUNDED` | True | False | PASS |
| EVAL-ADV-001 | adversarial_insufficient_evidence | `SECURITY_OFFICER` | `INSUFFICIENT_EVIDENCE` | True | False | PASS |
| EVAL-ADV-002 | adversarial_insufficient_evidence | `SECURITY_OFFICER` | `INSUFFICIENT_EVIDENCE` | True | False | PASS |
| EVAL-ADV-003 | adversarial_insufficient_evidence | `SUPPORT_LEAD` | `GROUNDED` | True | False | PASS |
| EVAL-ADV-004 | adversarial_insufficient_evidence | `WAREHOUSE_SUPERVISOR` | `INSUFFICIENT_EVIDENCE` | True | False | PASS |
| EVAL-ADV-005 | adversarial_insufficient_evidence | `SUPPORT_LEAD` | `INSUFFICIENT_EVIDENCE` | True | False | PASS |

## 3. Per-Question RAGAS Breakdown

| Question ID | Category | Faithfulness | Relevancy | Precision | Recall |
| :--- | :--- | :---: | :---: | :---: | :---: |
| EVAL-SEM-001 | semantic_retrieval | 1.0000 | 0.9473 | 1.0000 | 1.0000 |
| EVAL-SEM-002 | semantic_retrieval | 1.0000 | 0.7426 | 1.0000 | 1.0000 |
| EVAL-SEM-003 | semantic_retrieval | 1.0000 | 0.6806 | 1.0000 | 1.0000 |
| EVAL-SEM-004 | semantic_retrieval | 0.6667 | 1.0000 | 1.0000 | 1.0000 |
| EVAL-SEM-005 | semantic_retrieval | 1.0000 | 0.8091 | 1.0000 | 1.0000 |
| EVAL-KEY-001 | exact_keyword_identifier | 1.0000 | 0.8054 | 1.0000 | 1.0000 |
| EVAL-KEY-002 | exact_keyword_identifier | 1.0000 | 0.9512 | 1.0000 | 1.0000 |
| EVAL-KEY-003 | exact_keyword_identifier | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| EVAL-KEY-004 | exact_keyword_identifier | 1.0000 | 0.8920 | 1.0000 | 1.0000 |
| EVAL-KEY-005 | exact_keyword_identifier | 1.0000 | 0.9991 | 1.0000 | 1.0000 |
| EVAL-META-002 | metadata_filtering_access_control | 1.0000 | 0.8860 | 1.0000 | 1.0000 |
| EVAL-META-003 | metadata_filtering_access_control | 1.0000 | 0.9745 | 1.0000 | 0.6667 |
| EVAL-META-004 | metadata_filtering_access_control | 1.0000 | 0.9009 | 1.0000 | 0.6667 |
| EVAL-META-005 | metadata_filtering_access_control | 1.0000 | 0.7249 | 1.0000 | 1.0000 |
| EVAL-MULTI-001 | multi_document_reasoning | 1.0000 | 0.8030 | 1.0000 | 0.7500 |
| EVAL-MULTI-002 | multi_document_reasoning | 0.8333 | 0.9030 | 1.0000 | 1.0000 |
| EVAL-MULTI-003 | multi_document_reasoning | 1.0000 | 0.9749 | 1.0000 | 1.0000 |
| EVAL-MULTI-004 | multi_document_reasoning | 1.0000 | 0.9884 | 1.0000 | 1.0000 |
| EVAL-MULTI-005 | multi_document_reasoning | 0.6000 | 0.8559 | 1.0000 | 0.6667 |
| EVAL-CONV-001 | conversational_followup_query_rewriting | 1.0000 | 0.8254 | 1.0000 | 1.0000 |
| EVAL-CONV-002 | conversational_followup_query_rewriting | 1.0000 | 0.0000 | 0.2000 | 1.0000 |
| EVAL-CONV-003 | conversational_followup_query_rewriting | 1.0000 | 0.8047 | 0.8333 | 1.0000 |
| EVAL-CONV-004 | conversational_followup_query_rewriting | 1.0000 | 0.4381 | 1.0000 | 1.0000 |
| EVAL-CONV-005 | conversational_followup_query_rewriting | 1.0000 | 0.8540 | 1.0000 | 1.0000 |

## 4. Hallucination Candidates (`faithfulness < 1.0`)

- **EVAL-SEM-004** (`semantic_retrieval`, faithfulness=`0.6667`, recall=`1.0`): inspect `collected.json` and `results.json`.
- **EVAL-MULTI-002** (`multi_document_reasoning`, faithfulness=`0.8333`, recall=`1.0`): inspect `collected.json` and `results.json`.
- **EVAL-MULTI-005** (`multi_document_reasoning`, faithfulness=`0.6000`, recall=`0.6667`): inspect `collected.json` and `results.json`.
