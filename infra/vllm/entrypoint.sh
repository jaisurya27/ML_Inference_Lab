#!/usr/bin/env bash
# ── vLLM startup script ────────────────────────────────────────────────────
# Reads environment variables and builds the vLLM CLI argument list so that
# JSON arguments (--kv-transfer-config) are passed safely without shell
# word-splitting issues.
#
# Key env vars:
#   MODEL_ID          – HuggingFace model repo ID (required)
#   MAX_MODEL_LEN     – Max sequence length (default: 4096)
#   GPU_MEM_UTIL      – GPU memory fraction (default: 0.85)
#   ENABLE_LMCACHE    – "true"/"false" – attach LMCache KV connector (default: true)
#   KV_CONNECTOR      – Connector class (default: LMCacheConnectorV1Dynamic)
#   KV_MODULE_PATH    – Python module path for the connector
#   TRUST_REMOTE_CODE – "true"/"false" (default: false)
#   DTYPE             – Model dtype, e.g. "auto", "float16", "bfloat16" (default: auto)
set -euo pipefail

: "${MODEL_ID:?MODEL_ID environment variable is required}"

MAX_LEN="${MAX_MODEL_LEN:-4096}"
GPU_UTIL="${GPU_MEM_UTIL:-0.85}"
DTYPE="${DTYPE:-auto}"
ENABLE_LMCACHE="${ENABLE_LMCACHE:-true}"

# LMCache KV-connector identifiers
# LMCacheConnectorV1Dynamic  → vLLM V1 engine (recommended, newer installs)
# LMCacheConnectorV1         → fallback for older vLLM releases
KV_CONNECTOR="${KV_CONNECTOR:-LMCacheConnectorV1Dynamic}"
KV_MODULE_PATH="${KV_MODULE_PATH:-lmcache.integration.vllm.lmcache_connector_v1}"

# Build argument array
ARGS=(
    --model          "${MODEL_ID}"
    --host           0.0.0.0
    --port           8000
    --max-model-len  "${MAX_LEN}"
    --gpu-memory-utilization "${GPU_UTIL}"
    --dtype          "${DTYPE}"
    --enable-prefix-caching
)

# Add trust-remote-code if requested (needed for some community models)
if [ "${TRUST_REMOTE_CODE:-false}" = "true" ]; then
    ARGS+=(--trust-remote-code)
fi

# Attach LMCache KV-cache connector when enabled
if [ "${ENABLE_LMCACHE}" = "true" ]; then
    # Build the JSON inline so no shell-quoting issues arise
    KV_CFG=$(python3 -c "
import json, sys
cfg = {
    'kv_connector': '${KV_CONNECTOR}',
    'kv_role': 'kv_both',
}
# Dynamic connector requires the module path for dynamic import
if '${KV_CONNECTOR}' == 'LMCacheConnectorV1Dynamic':
    cfg['kv_connector_module_path'] = '${KV_MODULE_PATH}'
print(json.dumps(cfg))
")
    ARGS+=(--kv-transfer-config "${KV_CFG}")
fi

echo "[entrypoint] Starting vLLM with args: ${ARGS[*]}"
exec python -m vllm.entrypoints.openai.api_server "${ARGS[@]}"
