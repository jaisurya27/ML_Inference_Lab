# ── Gateway container ──────────────────────────────────────────────────────
# Runs the FastAPI proxy + local sentence-transformers embeddings model.
# Uses CPU-only PyTorch to keep the image lean (no CUDA needed here).
FROM python:3.11-slim

WORKDIR /app

# System deps for healthcheck and potential tokenizer builds
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first so we don't pull the heavy CUDA wheel later.
RUN pip install --no-cache-dir \
        torch \
        --index-url https://download.pytorch.org/whl/cpu

# Install application dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source
COPY *.py ./

# Log directory (bind-mounted at runtime; keep placeholder for standalone runs)
RUN mkdir -p /logs

EXPOSE 8080

HEALTHCHECK --interval=15s --timeout=5s --start-period=90s --retries=6 \
    CMD curl -sf http://localhost:8080/health || exit 1

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080", "--log-level", "info"]
