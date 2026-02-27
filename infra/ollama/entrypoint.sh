#!/bin/sh
# ── Ollama startup script ──────────────────────────────────────────────────
# 1. Starts the Ollama server in the background
# 2. Waits until its REST API is up
# 3. Pulls the configured model (skipped if already cached in the volume)
# 4. Keeps the server running in the foreground
#
# Env vars:
#   OLLAMA_MODEL  – model tag to pull & serve (default: qwen2.5:0.5b)
set -e

MODEL="${OLLAMA_MODEL:-qwen2.5:0.5b}"

echo "[ollama] Starting server..."
ollama serve &
SERVE_PID=$!

echo "[ollama] Waiting for API to be ready..."
until curl -sf http://localhost:11434/api/tags > /dev/null 2>&1; do
    sleep 2
done
echo "[ollama] API is up."

echo "[ollama] Pulling model: ${MODEL} (skipped if already cached)"
ollama pull "${MODEL}"
echo "[ollama] Model '${MODEL}' is ready."

# Keep the server process in the foreground
wait "${SERVE_PID}"
