# ── Ollama container ───────────────────────────────────────────────────────
# Extends the official Ollama image with curl (for the startup health-wait)
# and a custom entrypoint that auto-pulls the configured model on first boot.
FROM ollama/ollama:latest

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

EXPOSE 11434

ENTRYPOINT ["/entrypoint.sh"]
