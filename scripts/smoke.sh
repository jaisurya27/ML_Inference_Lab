#!/usr/bin/env bash
# ── Smoke test suite ───────────────────────────────────────────────────────
# Validates that all three gateway endpoints are reachable and return sane
# responses.  Run AFTER docker compose up (see README for timing).
#
# Usage:
#   bash scripts/smoke.sh
#
# Optional env overrides:
#   GATEWAY_URL    – default: http://localhost:8080
#   OLLAMA_MODEL   – default: qwen2.5:0.5b
#   MAX_WAIT       – seconds to wait for gateway readiness (default: 300)
set -euo pipefail

GATEWAY="${GATEWAY_URL:-http://localhost:8080}"
MODEL="${OLLAMA_MODEL:-qwen2.5:0.5b}"
MAX_WAIT="${MAX_WAIT:-300}"
INTERVAL=5

# ── colour helpers ─────────────────────────────────────────────────────────
GREEN='\033[0;32m'; RED='\033[0;31m'; YELLOW='\033[1;33m'; NC='\033[0m'
pass()  { echo -e "    ${GREEN}✓ PASS${NC}: $*"; }
fail()  { echo -e "    ${RED}✗ FAIL${NC}: $*"; exit 1; }
info()  { echo -e "    ${YELLOW}→${NC} $*"; }
title() { echo -e "\n${YELLOW}==>  $*${NC}"; }

# ── wait for gateway ───────────────────────────────────────────────────────
title "Waiting for gateway to be ready (max ${MAX_WAIT}s)…"
TRIES=$(( MAX_WAIT / INTERVAL ))
for i in $(seq 1 "${TRIES}"); do
    if curl -sf "${GATEWAY}/health" > /dev/null 2>&1; then
        pass "Gateway is up (attempt ${i}/${TRIES})"
        break
    fi
    if [ "${i}" -eq "${TRIES}" ]; then
        fail "Gateway did not become ready in ${MAX_WAIT}s"
    fi
    info "Attempt ${i}/${TRIES} — sleeping ${INTERVAL}s…"
    sleep "${INTERVAL}"
done

# ── /health ────────────────────────────────────────────────────────────────
title "GET /health"
RESP=$(curl -sf "${GATEWAY}/health")
info "Response: ${RESP}"
STATUS=$(echo "${RESP}" | python3 -c "import sys,json; print(json.load(sys.stdin).get('status',''))")
[ "${STATUS}" = "ok" ] && pass "/health returned status=ok" || fail "Unexpected: ${RESP}"

# ── /v1/embeddings ─────────────────────────────────────────────────────────
title "POST /v1/embeddings"
EMBED_RESP=$(curl -sf -X POST "${GATEWAY}/v1/embeddings" \
    -H "Content-Type: application/json" \
    -d '{"input": ["hello world", "stateful inference"], "model": "test"}')

OBJ=$(echo "${EMBED_RESP}" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get('object','?'))")
DIM=$(echo "${EMBED_RESP}" | python3 -c "import sys,json; d=json.load(sys.stdin); print(len(d['data'][0]['embedding']))")
N=$(echo "${EMBED_RESP}"   | python3 -c "import sys,json; d=json.load(sys.stdin); print(len(d['data']))")

info "object=${OBJ}, items=${N}, embedding_dim=${DIM}"
[ "${OBJ}" = "list" ]  || fail "Expected object=list, got ${OBJ}"
[ "${N}"   = "2"    ]  || fail "Expected 2 embeddings, got ${N}"
[ "${DIM}" -gt 0    ]  || fail "Embedding dimension should be >0"
pass "/v1/embeddings returned ${N} embeddings of dim ${DIM}"

# ── /v1/chat/completions ───────────────────────────────────────────────────
title "POST /v1/chat/completions  (model: ${MODEL})"
PAYLOAD=$(python3 -c "
import json, sys
print(json.dumps({
    'model': '${MODEL}',
    'messages': [{'role': 'user', 'content': 'Reply with exactly one word: hello'}],
    'max_tokens': 16,
    'temperature': 0.0,
}))
")

# Use -i to include response headers in output, parse body and header together
CHAT_RAW=$(curl -si -X POST "${GATEWAY}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d "${PAYLOAD}")

# Split headers (before blank line) from JSON body (after blank line)
CHAT_HEADERS=$(echo "${CHAT_RAW}" | awk '/^\r?$/{found=1; next} !found{print}')
CHAT_RESP=$(echo "${CHAT_RAW}"    | awk '/^\r?$/{found=1; next} found{print}')

ANSWER=$(echo "${CHAT_RESP}" | python3 -c "
import sys, json
d = json.load(sys.stdin)
if 'error' in d:
    print('ERROR:', d['error'], file=sys.stderr); sys.exit(1)
print(d['choices'][0]['message']['content'].strip())
")
info "Model replied: '${ANSWER}'"

# X-Request-Id comes from the same single request — no second round-trip needed
REQ_ID=$(echo "${CHAT_HEADERS}" | grep -i "x-request-id" | tr -d '[:space:]\r' || true)
if [ -n "${REQ_ID}" ]; then
    pass "X-Request-Id header present: ${REQ_ID}"
else
    info "X-Request-Id header not found in response headers"
fi

pass "/v1/chat/completions returned a response"

# ── done ───────────────────────────────────────────────────────────────────
echo ""
echo -e "${GREEN}All smoke tests passed.${NC}"
