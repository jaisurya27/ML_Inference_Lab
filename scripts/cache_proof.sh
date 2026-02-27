#!/usr/bin/env bash
# ── Prefix-cache reuse proof ───────────────────────────────────────────────
# Sends two requests sharing a large system-prompt prefix to the gateway and
# compares their latencies.
#
# With Ollama, prefix caching is handled in-process (no Redis KV chunks), but
# the second request still benefits from Ollama's internal KV-cache reuse —
# the shared prompt tokens don't need to be re-computed.
#
# Usage:
#   bash scripts/cache_proof.sh
#
# Optional env overrides:
#   GATEWAY_URL    – default: http://localhost:8080
#   REDIS_HOST     – default: localhost
#   REDIS_PORT     – default: 6380   (mapped host port in docker-compose)
#   OLLAMA_MODEL   – default: qwen2.5:0.5b
#   LOGS_PATH      – default: ./logs/requests.jsonl
set -euo pipefail

GATEWAY="${GATEWAY_URL:-http://localhost:8080}"
REDIS_HOST="${REDIS_HOST:-localhost}"
REDIS_PORT="${REDIS_PORT:-6380}"
MODEL="${OLLAMA_MODEL:-qwen2.5:0.5b}"
# Default log path is relative to the repo root (one level up from scripts/).
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LOGS_PATH="${LOGS_PATH:-${SCRIPT_DIR}/../logs/requests.jsonl}"

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'
title() { echo -e "\n${YELLOW}==>  $*${NC}"; }
info()  { echo -e "    ${CYAN}→${NC} $*"; }
pass()  { echo -e "    ${GREEN}✓${NC} $*"; }

# Portable millisecond timestamp — macOS date doesn't support %N (nanoseconds).
now_ms() { python3 -c "import time; print(int(time.time() * 1000))"; }

# ── Large shared prefix ────────────────────────────────────────────────────
# Identical system message in both requests. Ollama (and vLLM) can reuse
# the KV tensors for this prefix on the second call, skipping re-computation.
SHARED_PREFIX="You are an expert assistant specialising in machine learning research.

Machine learning is a branch of artificial intelligence that enables systems to \
learn and improve from experience without being explicitly programmed. The discipline \
draws on statistics, optimisation theory, and computer science to build models that \
generalise from data.

Key paradigms include:

Supervised learning – the model is trained on labelled input-output pairs. \
Common algorithms are linear regression, decision trees, support vector machines, \
and neural networks. The goal is to minimise a loss function such as mean-squared \
error (regression) or cross-entropy (classification).

Unsupervised learning – the model discovers hidden structure in unlabelled data. \
Techniques include clustering (k-means, DBSCAN, hierarchical), dimensionality \
reduction (PCA, t-SNE, UMAP), and generative modelling (VAEs, GANs, diffusion models).

Reinforcement learning – an agent interacts with an environment, receives reward \
signals, and learns a policy that maximises cumulative reward. Foundational \
algorithms include Q-learning, SARSA, policy gradients (REINFORCE), and actor-critic \
methods (PPO, SAC, TD3).

Deep learning – a subfield that uses multi-layer neural networks (deep nets) to \
learn hierarchical feature representations directly from raw data. Transformers, \
CNNs, RNNs, and graph neural networks are common architectures used in NLP, vision, \
speech, and graph-structured data respectively.

Transfer learning and fine-tuning allow practitioners to adapt large pre-trained \
models to downstream tasks with limited labelled data, dramatically reducing \
compute and data requirements."

CHAR_COUNT=${#SHARED_PREFIX}
title "Prefix-Cache Proof  (model: ${MODEL})"
info "Shared system-prompt: ${CHAR_COUNT} chars (~$((CHAR_COUNT / 4)) tokens)"
info "Backend: Ollama — KV-cache reuse is in-process (no Redis KV chunks)"

# ── Helper: build JSON payload ─────────────────────────────────────────────
make_payload() {
    local question="$1"
    python3 - "${MODEL}" "${SHARED_PREFIX}" "${question}" <<'PYEOF'
import json, sys
model, system, question = sys.argv[1], sys.argv[2], sys.argv[3]
payload = {
    "model": model,
    "messages": [
        {"role": "system", "content": system},
        {"role": "user",   "content": question},
    ],
    "max_tokens": 80,
    "temperature": 0.0,
}
print(json.dumps(payload))
PYEOF
}

# ── Request #1 ─────────────────────────────────────────────────────────────
title "Request #1 — 'What is supervised learning?'  (cold cache)"
PAYLOAD1=$(make_payload "What is supervised learning? Give a one-sentence definition.")
T1_START=$(now_ms)
RESP1=$(curl -sf -w "\n%{time_total}" -X POST "${GATEWAY}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d "${PAYLOAD1}")
T1_END=$(now_ms)
T1_CURL=$(echo "${RESP1}" | tail -1)
T1_WALL=$(( T1_END - T1_START ))
ANSWER1=$(echo "${RESP1}" | head -1 | python3 -c "
import sys, json
d = json.load(sys.stdin)
print(d.get('choices', [{}])[0].get('message', {}).get('content', '(no answer)').strip()[:120])
")
info "Answer : ${ANSWER1}"
info "Latency: ${T1_WALL}ms  (curl reports ${T1_CURL}s)"

# ── Request #2 ─────────────────────────────────────────────────────────────
title "Request #2 — 'What is unsupervised learning?'  (warm cache, same prefix)"
PAYLOAD2=$(make_payload "What is unsupervised learning? Give a one-sentence definition.")
T2_START=$(now_ms)
RESP2=$(curl -sf -w "\n%{time_total}" -X POST "${GATEWAY}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d "${PAYLOAD2}")
T2_END=$(now_ms)
T2_CURL=$(echo "${RESP2}" | tail -1)
T2_WALL=$(( T2_END - T2_START ))
ANSWER2=$(echo "${RESP2}" | head -1 | python3 -c "
import sys, json
d = json.load(sys.stdin)
print(d.get('choices', [{}])[0].get('message', {}).get('content', '(no answer)').strip()[:120])
")
info "Answer : ${ANSWER2}"
info "Latency: ${T2_WALL}ms  (curl reports ${T2_CURL}s)"

# ── Comparison ─────────────────────────────────────────────────────────────
title "Latency comparison"
info "Request #1: ${T1_WALL}ms"
info "Request #2: ${T2_WALL}ms"
if [ "${T2_WALL}" -lt "${T1_WALL}" ]; then
    SAVING=$(( T1_WALL - T2_WALL ))
    pass "Request #2 was ${SAVING}ms faster — Ollama prefix-cache reuse is active!"
else
    info "Request #2 was not faster this run."
    info "Possible reasons: model is fast enough that KV reuse isn't measurable,"
    info "or OLLAMA_NUM_CTX is too small to hold the full prefix.  Try a longer prefix."
fi

# ── Gateway log inspection ─────────────────────────────────────────────────
title "Gateway JSONL log (last 4 chat entries)"
info "Log file: ${LOGS_PATH}"
if [ -f "${LOGS_PATH}" ]; then
    # Collect matching lines into a shell variable first (avoids the pipe+heredoc
    # stdin conflict where <<'PYEOF' would steal stdin from the pipe).
    LOG_LINES=$(grep '"chat_completions"' "${LOGS_PATH}" 2>/dev/null | tail -4 || true)
    # Use -c so Python reads the script from the argument, leaving stdin free
    # for the echo pipe.
    echo "${LOG_LINES}" | python3 -c "
import sys, json
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        d = json.loads(line)
        rid   = d.get('request_id', '?')[:8]
        gw    = d.get('gateway_total_ms', '?')
        up    = d.get('vllm_upstream_ms', '?')
        chars = d.get('prompt_chars', '?')
        print(f'      req={rid}\u2026  prompt_chars={chars}  gateway={gw}ms  upstream={up}ms')
    except Exception:
        pass
"
else
    info "Log file not found at ${LOGS_PATH}"
    info "Try: docker compose -f infra/docker-compose.yml exec gateway tail -20 /logs/requests.jsonl"
fi

# ── Redis note ─────────────────────────────────────────────────────────────
title "Redis status"
info "With Ollama, KV-cache reuse is in-process — no LMCache chunks are written to Redis."
info "Redis is still running and available (e.g. for rate-limiting, session state)."
# Prefer docker compose exec (works on Mac where redis-cli may not be installed).
# Falls back to a direct redis-cli call if compose is unavailable.
COMPOSE_FILE="${SCRIPT_DIR}/../infra/docker-compose.yml"
if docker compose -f "${COMPOSE_FILE}" exec -T redis redis-cli PING > /dev/null 2>&1; then
    TOTAL_KEYS=$(docker compose -f "${COMPOSE_FILE}" exec -T redis redis-cli DBSIZE 2>/dev/null || echo "?")
    info "Redis DBSIZE: ${TOTAL_KEYS}  (via docker compose exec)"
    SCAN_SAMPLE=$(docker compose -f "${COMPOSE_FILE}" exec -T redis \
        redis-cli SCAN 0 COUNT 20 2>/dev/null | tail -n +2 | head -5 || true)
    if [ -n "${SCAN_SAMPLE}" ]; then
        info "Sample Redis keys:"
        echo "${SCAN_SAMPLE}" | while IFS= read -r key; do info "  ${key}"; done
    else
        info "No keys in Redis (expected with Ollama — LMCache only writes keys with vLLM)"
    fi
elif command -v redis-cli > /dev/null 2>&1; then
    TOTAL_KEYS=$(redis-cli -h "${REDIS_HOST}" -p "${REDIS_PORT}" DBSIZE 2>/dev/null || echo "unreachable")
    info "Redis DBSIZE: ${TOTAL_KEYS}"
else
    info "redis-cli not found on host and docker compose exec failed — skipping Redis check"
    info "Manual check: docker compose -f infra/docker-compose.yml exec redis redis-cli DBSIZE"
fi
info ""
info "To switch to vLLM + LMCache Redis KV-cache offloading (requires Linux + NVIDIA GPU):"
info "  1. Uncomment the deploy block in infra/docker-compose.yml"
info "  2. Replace the ollama service with the vllm service"
info "  3. Set LLM_BASE_URL=http://vllm:8000 in .env"

# ── Done ───────────────────────────────────────────────────────────────────
echo ""
echo -e "${GREEN}Cache proof run complete.${NC}"
echo ""
echo "Watch the gateway log live:"
echo "  tail -f ${LOGS_PATH} | python3 -m json.tool"
