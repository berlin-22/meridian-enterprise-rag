# Meridian Enterprise RAG

RBAC-enforced hybrid Retrieval-Augmented Generation (RAG) service built with FastAPI, ChromaDB, BM25 + dense semantic retrieval, and a Streamlit chat client.

## Architecture

- **Ingestion (`src/meridian_enterprise_rag/ingestion/`)**: Loads `.docx` policy/SOP documents, extracts document classification and role metadata, chunks content by section, embeds with `sentence-transformers/all-MiniLM-L6-v2`, and indexes into ChromaDB.
- **Guardrails (`src/meridian_enterprise_rag/guardrails/`)**: Fail-closed RBAC enforcing classification ranks (`PUBLIC`, `INTERNAL`, `CONFIDENTIAL`, `RESTRICTED`), document `allowed_roles`, and explicit `approved_restricted_resources`.
- **Retrieval & Generation (`src/meridian_enterprise_rag/retrieval/`, `generation/`)**: Combines semantic vector search and BM25 lexical retrieval with reciprocal rank fusion, grounded prompt construction, citation extraction, and abstention detection.
- **API & Observability (`src/meridian_enterprise_rag/api/`, `observability/`)**: FastAPI endpoints (`/api/v1/health`, `/api/v1/roles`, `/api/v1/retrieve`, `/api/v1/ask`, `/api/v1/query`, `/api/v1/reload`), sliding-window per-IP rate limiting in production, and rotating JSONL audit logs (`logs/audit.jsonl`) without sensitive query/answer payloads.
- **UI (`src/meridian_enterprise_rag/ui/streamlit_app.py`)**: Streamlit frontend connected to `POST /api/v1/ask`.

## Authentication & RBAC (HS256 JWT)

- **Development (`ENVIRONMENT=development`)**: No token is required; `user_id`, `role`, and `approved_restricted_resources` can be sent in the request body for local RBAC testing.
- **Production (`ENVIRONMENT=production`, or whenever a Bearer/API-Key token is sent)**:
  - Set `API_AUTH_TOKEN` to the HS256 JWT signing secret (missing `API_AUTH_TOKEN` in production fails closed with `403`).
  - Clients must send an HS256-signed JWT via `Authorization: Bearer <jwt>` (or `X-API-Key: <jwt>`) containing `sub` (or `user_id`), `role`, `exp`, and optional `approved_restricted_resources` (list of `"DOC_ID:SECTION"` strings).
  - Missing, malformed, or expired tokens return `401`.
  - If the JSON body specifies a different `role` (other than `""` or `"token"`) or extra `approved_restricted_resources` beyond the verified JWT claims, the API rejects the request with `403` and logs an `auth_denied` audit event.
  - `POST /api/v1/reload` clears cached retriever/generator instances in-process and requires `SYS_ADMIN` or `PLATFORM_ENGINEER` in production.

Example one-liner to mint a local test JWT using Python's stdlib:

```bash
uv run python -c "import base64,hashlib,hmac,json,time; b=lambda d: base64.urlsafe_b64encode(json.dumps(d).encode()).rstrip(b'=').decode(); h,p=b({'alg':'HS256','typ':'JWT'}),b({'sub':'u-101','role':'SUPPORT_AGENT','approved_restricted_resources':[],'exp':int(time.time())+3600}); s=base64.urlsafe_b64encode(hmac.new(b'your-secret',f'{h}.{p}'.encode(),hashlib.sha256).digest()).rstrip(b'=').decode(); print(f'{h}.{p}.{s}')"
```

## Setup & Local Runbook

1. Copy `.env.example` to `.env` and configure your LLM key (`GROQ_API_KEY` or `LLM_API_KEY`) and `API_AUTH_TOKEN`.
2. Sync dependencies:

```bash
uv sync
```

3. Run ingestion (`meridian-ingest`) from your source `.docx` directory (`SOURCE_DOCUMENTS_DIR`, defaults to `dataset/raw`):

```bash
uv run meridian-ingest --help
uv run meridian-ingest
```

4. Start the API server (`http://localhost:8000`, Swagger UI at `/docs`):

```bash
uv run meridian-enterprise-rag
```

5. Start the Streamlit UI (`http://localhost:8501`):

```bash
uv run streamlit run src/meridian_enterprise_rag/ui/streamlit_app.py
```

When running the UI against a production API, set `MERIDIAN_ENVIRONMENT=production` and `MERIDIAN_API_JWT=<signed-jwt>` so the UI hides dev role-override inputs and sends `Authorization: Bearer ...`.

## Docker

Build and run both the API (`8000`) and Streamlit UI (`8501`):

```bash
docker compose up --build
```

- `UVICORN_WORKERS` defaults to `1` in `Dockerfile` to keep embedded local ChromaDB/SQLite safe.
- To scale horizontally with multiple workers, run a dedicated ChromaDB server and set `CHROMA_HOST` and `CHROMA_PORT` (default `8001`).
- Adjust `RATE_LIMIT_PER_MINUTE` (default `60`) to tune per-IP production rate limiting (`0` disables it).

## Tests & Evaluation

Run unit tests:

```bash
uv run python -m unittest discover -s tests -p "test_*.py" -v
```

Run integration and evaluator self-tests:

```bash
uv run python -m unittest tests/integration/test_generation_flow.py tests/integration/test_generation_evaluator.py -v
uv run python -m meridian_enterprise_rag.evaluation.retrieval_evaluator --self-test
uv run python -m meridian_enterprise_rag.evaluation.generation_evaluator --self-test
```
