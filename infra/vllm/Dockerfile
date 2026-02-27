# ── vLLM + LMCache container ───────────────────────────────────────────────
# Extends the official vLLM OpenAI-compatible server image and adds LMCache
# for Redis-backed KV-cache offloading.
#
# The official image already contains CUDA, PyTorch, and vLLM.
# We just pip-install lmcache on top and drop in our entrypoint.
FROM vllm/vllm-openai:latest

# Install LMCache (KV-cache offloading library)
RUN pip install --no-cache-dir lmcache

# Copy and register our startup script
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

# vLLM's base image exposes 8000; honour that.
EXPOSE 8000

ENTRYPOINT ["/entrypoint.sh"]
