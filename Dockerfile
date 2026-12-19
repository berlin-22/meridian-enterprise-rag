FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UVICORN_WORKERS=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Install system certificates and curl for container healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install uv from official image
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Copy dependency manifests, source code, and fictional .docx manuals
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY dataset/raw ./dataset/raw

# Install locked production dependencies into /app/.venv (no PyTorch / sentence-transformers)
RUN uv sync --frozen --no-dev

# Create non-root user and writable runtime directories for ChromaDB and audit logs
RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/storage/chroma /app/logs \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD sh -c 'curl --fail "http://127.0.0.1:${PORT:-8000}/api/v1/health" || exit 1'

# Keep UVICORN_WORKERS=1 with embedded local Chroma/SQLite; set CHROMA_HOST for multi-worker scaling
CMD ["sh", "-c", "uvicorn meridian_enterprise_rag.api.app:app --host 0.0.0.0 --port ${PORT:-8000} --workers ${UVICORN_WORKERS:-1}"]
