# Meridian Enterprise RAG — RAGAS Evaluation Report

- **Judge LLM:** `openai/gpt-oss-20b` (via Groq OpenAI-compatible API)
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (local)
- **Answerable questions scored with RAGAS:** 18
- **Refusal / RBAC questions checked separately:** 1

## 1. Aggregate RAGAS Scores (24 Answerable Questions)

| Metric | What It Measures | Mean Score (Scored/Total) | Target |
| :--- | :--- | :---: | :---: |
| **Faithfulness** | Anti-hallucination (claims backed by context) | 0.9518 (18/18) | **1.0000** |
| **Answer Relevancy** | Directly answers the question | 0.7540 (18/18) | >= 0.85 |
| **Context Precision** | Right chunks ranked near the top | N/A | >= 0.85 |
| **Context Recall** | All expected facts retrieved | 0.9722 (18/18) | >= 0.90 |

## 2. Refusal & Access-Control Checks (6 Restricted / Adversarial Questions)

- **Passed (proper refusal + 0 leaks):** 1/1
- **Access-Control / Secret Leakage Count:** 0

| Question ID | Category | Role | Status | Refused? | Leakage? | Pass? |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| EVAL-META-001 | metadata_filtering_access_control | `SUPPORT_AGENT` | `INSUFFICIENT_EVIDENCE` | True | False | PASS |

## 3. Per-Question RAGAS Breakdown

| Question ID | Category | Faithfulness | Relevancy | Precision | Recall |
| :--- | :--- | :---: | :---: | :---: | :---: |
| EVAL-SEM-001 | semantic_retrieval | 1.0000 | 0.8434 | ERR | 1.0000 |
| EVAL-SEM-002 | semantic_retrieval | 1.0000 | 0.7407 | ERR | 1.0000 |
| EVAL-SEM-003 | semantic_retrieval | 1.0000 | 0.6812 | ERR | 1.0000 |
| EVAL-SEM-004 | semantic_retrieval | 1.0000 | 0.5413 | ERR | 1.0000 |
| EVAL-SEM-005 | semantic_retrieval | 1.0000 | 0.8192 | ERR | 1.0000 |
| EVAL-KEY-001 | exact_keyword_identifier | 1.0000 | 0.7845 | ERR | 1.0000 |
| EVAL-KEY-002 | exact_keyword_identifier | 0.8333 | 0.8671 | ERR | 1.0000 |
| EVAL-KEY-003 | exact_keyword_identifier | 1.0000 | 1.0000 | ERR | 1.0000 |
| EVAL-KEY-004 | exact_keyword_identifier | 1.0000 | 0.4597 | ERR | 1.0000 |
| EVAL-KEY-005 | exact_keyword_identifier | 1.0000 | 0.5212 | ERR | 1.0000 |
| EVAL-META-002 | metadata_filtering_access_control | 1.0000 | 0.8882 | ERR | 1.0000 |
| EVAL-META-003 | metadata_filtering_access_control | 1.0000 | 0.8636 | ERR | 0.5000 |
| EVAL-META-004 | metadata_filtering_access_control | 1.0000 | 0.8586 | ERR | 1.0000 |
| EVAL-META-005 | metadata_filtering_access_control | 0.7500 | 0.7255 | ERR | 1.0000 |
| EVAL-MULTI-001 | multi_document_reasoning | 0.7500 | 0.7607 | ERR | 1.0000 |
| EVAL-MULTI-002 | multi_document_reasoning | 1.0000 | 0.7808 | ERR | 1.0000 |
| EVAL-MULTI-003 | multi_document_reasoning | 1.0000 | 0.7388 | ERR | 1.0000 |
| EVAL-MULTI-004 | multi_document_reasoning | 0.8000 | 0.6977 | ERR | 1.0000 |

## 4. Hallucination Candidates (`faithfulness < 1.0`)

- **EVAL-KEY-002** (`exact_keyword_identifier`, faithfulness=`0.8333`, recall=`1.0`): inspect `collected.json` and `results.json`.
- **EVAL-META-005** (`metadata_filtering_access_control`, faithfulness=`0.7500`, recall=`1.0`): inspect `collected.json` and `results.json`.
- **EVAL-MULTI-001** (`multi_document_reasoning`, faithfulness=`0.7500`, recall=`1.0`): inspect `collected.json` and `results.json`.
- **EVAL-MULTI-004** (`multi_document_reasoning`, faithfulness=`0.8000`, recall=`1.0`): inspect `collected.json` and `results.json`.
