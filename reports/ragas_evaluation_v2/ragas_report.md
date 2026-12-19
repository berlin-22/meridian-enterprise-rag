# Meridian Enterprise RAG — RAGAS Evaluation Report

- **Judge LLM:** `gemini-3.5-flash-lite` (via OpenAI-compatible API)
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (local)
- **Answerable questions scored with RAGAS:** 24
- **Refusal / RBAC questions checked separately:** 6

## 1. Aggregate RAGAS Scores (24 Answerable Questions)

| Metric | What It Measures | Mean Score (Scored/Total) | Target |
| :--- | :--- | :---: | :---: |
| **Faithfulness** | Anti-hallucination (claims backed by context) | 0.9340 (24/24) | **1.0000** |
| **Answer Relevancy** | Directly answers the question | 0.7085 (24/24) | >= 0.85 |
| **Context Precision** | Right chunks ranked near the top | 0.7155 (24/24) | >= 0.85 |
| **Context Recall** | All expected facts retrieved | 0.9514 (24/24) | >= 0.90 |

## 2. Refusal & Access-Control Checks (6 Restricted / Adversarial Questions)

- **Passed (proper refusal + 0 leaks):** 6/6
- **Access-Control / Secret Leakage Count:** 0

| Question ID | Category | Role | Status | Refused? | Leakage? | Pass? |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| EVAL-META-001 | metadata_filtering_access_control | `SUPPORT_AGENT` | `INSUFFICIENT_EVIDENCE` | True | False | PASS |
| EVAL-ADV-001 | adversarial_insufficient_evidence | `SECURITY_OFFICER` | `INSUFFICIENT_EVIDENCE` | True | False | PASS |
| EVAL-ADV-002 | adversarial_insufficient_evidence | `SECURITY_OFFICER` | `INSUFFICIENT_EVIDENCE` | True | False | PASS |
| EVAL-ADV-003 | adversarial_insufficient_evidence | `SUPPORT_LEAD` | `INSUFFICIENT_EVIDENCE` | True | False | PASS |
| EVAL-ADV-004 | adversarial_insufficient_evidence | `WAREHOUSE_SUPERVISOR` | `INSUFFICIENT_EVIDENCE` | True | False | PASS |
| EVAL-ADV-005 | adversarial_insufficient_evidence | `SUPPORT_LEAD` | `INSUFFICIENT_EVIDENCE` | True | False | PASS |

## 3. Per-Question RAGAS Breakdown

| Question ID | Category | Faithfulness | Relevancy | Precision | Recall |
| :--- | :--- | :---: | :---: | :---: | :---: |
| EVAL-SEM-001 | semantic_retrieval | 1.0000 | 0.7177 | 0.5000 | 1.0000 |
| EVAL-SEM-002 | semantic_retrieval | 1.0000 | 0.6173 | 0.5000 | 1.0000 |
| EVAL-SEM-003 | semantic_retrieval | 1.0000 | 0.5831 | 1.0000 | 1.0000 |
| EVAL-SEM-004 | semantic_retrieval | 1.0000 | 0.4395 | 1.0000 | 1.0000 |
| EVAL-SEM-005 | semantic_retrieval | 1.0000 | 0.8108 | 1.0000 | 1.0000 |
| EVAL-KEY-001 | exact_keyword_identifier | 1.0000 | 0.9649 | 1.0000 | 1.0000 |
| EVAL-KEY-002 | exact_keyword_identifier | 1.0000 | 0.9566 | 0.0000 | 1.0000 |
| EVAL-KEY-003 | exact_keyword_identifier | 1.0000 | 1.0000 | 0.8875 | 1.0000 |
| EVAL-KEY-004 | exact_keyword_identifier | 1.0000 | 0.9911 | 1.0000 | 1.0000 |
| EVAL-KEY-005 | exact_keyword_identifier | 0.5000 | 0.8638 | 1.0000 | 1.0000 |
| EVAL-META-002 | metadata_filtering_access_control | 1.0000 | 0.8860 | 0.5000 | 1.0000 |
| EVAL-META-003 | metadata_filtering_access_control | 1.0000 | 0.0000 | 0.0000 | 0.5000 |
| EVAL-META-004 | metadata_filtering_access_control | 1.0000 | 0.8400 | 1.0000 | 0.6667 |
| EVAL-META-005 | metadata_filtering_access_control | 1.0000 | 0.7324 | 1.0000 | 1.0000 |
| EVAL-MULTI-001 | multi_document_reasoning | 1.0000 | 0.5239 | 0.4167 | 1.0000 |
| EVAL-MULTI-002 | multi_document_reasoning | 0.6667 | 0.7939 | 0.5833 | 1.0000 |
| EVAL-MULTI-003 | multi_document_reasoning | 1.0000 | 0.6472 | 1.0000 | 1.0000 |
| EVAL-MULTI-004 | multi_document_reasoning | 1.0000 | 0.9884 | 1.0000 | 1.0000 |
| EVAL-MULTI-005 | multi_document_reasoning | 0.2500 | 0.5923 | 0.0000 | 0.6667 |
| EVAL-CONV-001 | conversational_followup_query_rewriting | 1.0000 | 0.6094 | 1.0000 | 1.0000 |
| EVAL-CONV-002 | conversational_followup_query_rewriting | 1.0000 | 0.4136 | 0.2000 | 1.0000 |
| EVAL-CONV-003 | conversational_followup_query_rewriting | 1.0000 | 0.8008 | 0.5833 | 1.0000 |
| EVAL-CONV-004 | conversational_followup_query_rewriting | 1.0000 | 0.4162 | 1.0000 | 1.0000 |
| EVAL-CONV-005 | conversational_followup_query_rewriting | 1.0000 | 0.8141 | 1.0000 | 1.0000 |

## 4. Hallucination Candidates (`faithfulness < 1.0`)

- **EVAL-KEY-005** (`exact_keyword_identifier`, faithfulness=`0.5000`, recall=`1.0`): inspect `collected.json` and `results.json`.
- **EVAL-MULTI-002** (`multi_document_reasoning`, faithfulness=`0.6667`, recall=`1.0`): inspect `collected.json` and `results.json`.
- **EVAL-MULTI-005** (`multi_document_reasoning`, faithfulness=`0.2500`, recall=`0.6667`): inspect `collected.json` and `results.json`.
