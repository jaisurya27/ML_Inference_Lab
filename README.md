# Stateful Inference Lab

A production-pattern MVP that demonstrates **KV-cache reuse across LLM requests** using:

| Component | Role |
|-----------|------|
| **vLLM** | OpenAI-compatible inference server with prefix caching |
| **LMCache** | Offloads vLLM KV-cache tensors to Redis for cross-request reuse |
| **Redis** | Durable remote KV-cache backing store |
| **FastAPI Gateway** | Proxy + local embeddings + observability + prefix canonicalisation |

```
Client
  │
  ▼
Gateway :8080          (proxy, embeddings, JSONL logging)
  │  ▲
  │  └─ X-Request-Id header
  ▼
vLLM :8000             (OpenAI API, prefix cache + LMCache connector)
  │
  ▼
Redis :6379            (LMCache KV chunk store)
```

---

## Prerequisites

| Requirement | Notes |
|-------------|-------|
| Docker ≥ 24 + Compose V2 | `docker compose version` |
| NVIDIA GPU + nvidia-container-toolkit | Required for vLLM; see [GPU setup](#gpu-setup) |
| HuggingFace account / token | Only for gated models (Llama, Mistral, …) |

---

## Quickstart

### 1. Clone and configure

```bash
git clone <repo-url>
cd stateful-inference-lab

# Copy and edit the environment file
cp .env.example .env
$EDITOR .env          # set MODEL_ID, HF_TOKEN (if needed)
```

Key variables in `.env`:

```dotenv
# Small model — no token required, works on a single consumer GPU
MODEL_ID=Qwen/Qwen2.5-0.5B-Instruct

# Required only for gated models (Llama, Mistral, …)
HF_TOKEN=hf_…

# GPU memory fraction (reduce if you hit OOM)
GPU_MEM_UTIL=0.85
```

### 2. Start the stack

```bash
cd infra
docker compose up --build
```

Or from the repo root:

```bash
docker compose -f infra/docker-compose.yml up --build
```

**First run takes a while** — Docker builds the gateway image and vLLM downloads the
model weights.  Subsequent runs reuse the `hf_cache` named volume and are much faster.

Watch for these log lines to confirm readiness:

```
vllm   | INFO:     Application startup complete.
gateway| INFO:     Application startup complete.
```

### 3. Verify

```bash
# Basic smoke test (waits up to 5 min for vLLM to load the model)
bash scripts/smoke.sh

# KV-cache reuse proof (demonstrates speedup + Redis key creation)
bash scripts/cache_proof.sh
```

---

## API reference

All endpoints are on the **gateway** (`http://localhost:8080`).

### `GET /health`

```bash
curl http://localhost:8080/health
# {"status":"ok"}
```

### `POST /v1/embeddings`

Runs the local `sentence-transformers` model (default: `all-MiniLM-L6-v2`).
Returns OpenAI-compatible schema.

```bash
curl -s -X POST http://localhost:8080/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"input": ["hello world", "foo bar"], "model": "my-model"}' | python3 -m json.tool
```

Response shape:
```json
{
  "object": "list",
  "data": [
    {"object": "embedding", "index": 0, "embedding": [0.023, …]},
    {"object": "embedding", "index": 1, "embedding": [0.041, …]}
  ],
  "model": "sentence-transformers/all-MiniLM-L6-v2",
  "usage": {"prompt_tokens": 4, "total_tokens": 4}
}
```

### `POST /v1/chat/completions`

Proxied to vLLM.  Accepts the full OpenAI chat completions schema.

```bash
curl -s -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen2.5-0.5B-Instruct",
    "messages": [{"role": "user", "content": "What is the capital of France?"}],
    "max_tokens": 64,
    "temperature": 0.0
  }' | python3 -m json.tool
```

The gateway adds:
- `X-Request-Id` response header (UUID per request)
- Default `temperature: 0.0` and `max_tokens: 512` if not supplied
- Optional system-prompt injection (`SYSTEM_PROMPT` env)
- Whitespace canonicalisation for better cache-hit rates (`CANONICALIZE=true`)

Streaming is supported — pass `"stream": true` in the payload.

### `GET /metrics`

Prometheus text exposition (if `prometheus-client` is installed):

```bash
curl http://localhost:8080/metrics
```

Counters / histograms:

| Metric | Type | Description |
|--------|------|-------------|
| `gateway_requests_total` | Counter | Requests by endpoint + status |
| `gateway_total_ms` | Histogram | End-to-end gateway latency |
| `vllm_upstream_ms` | Histogram | vLLM round-trip latency |

---

## Verifying KV-cache reuse

### Method 1 — Gateway logs (latency)

The gateway writes a JSONL record for every request to `logs/requests.jsonl`.

```bash
# Tail the log while running cache_proof.sh
tail -f logs/requests.jsonl | python3 -c "
import sys, json
for line in sys.stdin:
    d = json.loads(line)
    if d.get('endpoint') == 'chat_completions':
        print(f\"req={d['request_id'][:8]}…  "
              f\"chars={d['prompt_chars']}  "
              f\"gateway={d['gateway_total_ms']}ms  "
              f\"upstream={d['vllm_upstream_ms']}ms\")
"
```

Requests sharing a long prefix should show a lower `vllm_upstream_ms` on the
second call once the KV tensors are cached.

### Method 2 — Redis key scan

LMCache writes KV-cache chunks as Redis keys.  Use `SCAN` (never `KEYS`) to
inspect them:

```bash
# Redis is exposed on host port 6380
redis-cli -h localhost -p 6380 SCAN 0 COUNT 100

# Count total keys
redis-cli -h localhost -p 6380 DBSIZE

# Inspect a specific key's type and TTL
redis-cli -h localhost -p 6380 TYPE <key>
redis-cli -h localhost -p 6380 TTL  <key>
```

After `cache_proof.sh` completes you should see one or more keys; their
presence confirms that LMCache successfully stored KV tensors in Redis.

### Running the proof script

```bash
# From repo root (Redis exposed on 6380)
REDIS_PORT=6380 bash scripts/cache_proof.sh
```

Expected output:

```
==>  Cache Proof — Shared Prefix Demo
    → Shared system-prompt length: 1843 characters (~460 tokens)

==>  Request #1: 'What is supervised learning?'
    → Answer: Supervised learning is a type of …
    → Wall time: 3241ms  |  curl total: 3.241s

==>  Request #2: 'What is unsupervised learning?' (same prefix → cache hit expected)
    → Answer: Unsupervised learning is a type of …
    → Wall time: 1187ms  |  curl total: 1.187s

==>  Latency comparison
    → Request #1: 3241ms
    → Request #2: 1187ms
    ✓ Request #2 was 2054ms faster — prefix KV cache reuse likely active!

==>  Redis KV-cache key scan
    → Total Redis DBSIZE: 14
    ✓ Redis contains keys — LMCache has written KV data:
      lmcache:chunk:abc123…
```

---

## Architecture

```
┌────────────────────────────────────────────────────────┐
│  docker-compose network: lab                           │
│                                                        │
│  ┌──────────────────────────────────────────────────┐  │
│  │  gateway  :8080  (FastAPI)                       │  │
│  │                                                  │  │
│  │  POST /v1/chat/completions  ──────────────────►  │  │
│  │  POST /v1/embeddings        (sentence-trans.)    │  │
│  │  GET  /health               (always-on check)   │  │
│  │  GET  /metrics              (Prometheus)         │  │
│  │                                                  │  │
│  │  • Canonicalises whitespace (→ more cache hits)  │  │
│  │  • Injects SYSTEM_PROMPT if caller omits one     │  │
│  │  • Adds X-Request-Id to every response           │  │
│  │  • Writes JSONL to /logs/requests.jsonl          │  │
│  └──────────┬───────────────────────────────────────┘  │
│             │ httpx proxy                               │
│  ┌──────────▼───────────────────────────────────────┐  │
│  │  vllm    :8000  (vLLM OpenAI server)             │  │
│  │                                                  │  │
│  │  --enable-prefix-caching                         │  │
│  │  --kv-transfer-config  LMCacheConnectorV1Dynamic │  │
│  │  LMCACHE_CONFIG_FILE=/configs/redis-offload.yaml │  │
│  └──────────┬───────────────────────────────────────┘  │
│             │ LMCache KV-chunk offload                  │
│  ┌──────────▼───────────────────────────────────────┐  │
│  │  redis   :6379  (Redis 7)                        │  │
│  │                                                  │  │
│  │  KV tensors stored as binary blobs               │  │
│  │  chunk_size=256 tokens, serde=naive              │  │
│  └──────────────────────────────────────────────────┘  │
└────────────────────────────────────────────────────────┘
```

**Request flow for cache hit:**

1. Client → Gateway: `POST /v1/chat/completions` with `[system, user]` messages
2. Gateway canonicalises whitespace, injects `SYSTEM_PROMPT` if needed
3. Gateway → vLLM: forwarded payload
4. vLLM checks its in-process prefix cache → **miss** (first request)
5. vLLM processes prompt, computes KV tensors, generates tokens
6. LMCache connector serialises KV chunks → Redis (`SET lmcache:chunk:…`)
7. vLLM → Gateway → Client: response

Second request with same prefix:

4. vLLM checks in-process prefix cache → may hit; or
5. LMCache fetches pre-computed KV chunks from Redis → **partial prefill skip**
6. Only the new user tokens need KV computation → **faster TTFT**

---

## Configuration reference

| Variable | Default | Where used | Description |
|----------|---------|-----------|-------------|
| `MODEL_ID` | `Qwen/Qwen2.5-0.5B-Instruct` | vLLM | Model to serve |
| `HF_TOKEN` | *(empty)* | vLLM | HuggingFace auth token |
| `MAX_MODEL_LEN` | `4096` | vLLM | Max sequence length |
| `GPU_MEM_UTIL` | `0.85` | vLLM | GPU memory fraction |
| `DTYPE` | `auto` | vLLM | Weight dtype |
| `TRUST_REMOTE_CODE` | `false` | vLLM | Allow custom model code |
| `ENABLE_LMCACHE` | `true` | vLLM | Attach LMCache KV connector |
| `KV_CONNECTOR` | `LMCacheConnectorV1Dynamic` | vLLM | LMCache class name |
| `KV_MODULE_PATH` | `lmcache.integration.vllm.…` | vLLM | Dynamic import path |
| `EMBED_MODEL_ID` | `all-MiniLM-L6-v2` | Gateway | Embeddings model |
| `SYSTEM_PROMPT` | *(empty)* | Gateway | Auto-prepended system message |
| `CANONICALIZE` | `true` | Gateway | Normalise whitespace |
| `LOGS_DIR` | `/logs` | Gateway | JSONL log directory |

---

## GPU setup

vLLM requires a CUDA-capable GPU and the NVIDIA container runtime.

```bash
# Ubuntu/Debian — install nvidia-container-toolkit
distribution=$(. /etc/os-release; echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list \
    | sudo tee /etc/apt/sources.list.d/nvidia-docker.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo systemctl restart docker
```

If you don't have a GPU, comment out the `deploy.resources` block in
`infra/docker-compose.yml` and use a vLLM CPU build (slower, but functional
for endpoint testing without LMCache KV benefits).

## LMCache version compatibility

| vLLM version | Recommended connector |
|---|---|
| ≥ 0.6 (V1 engine) | `LMCacheConnectorV1Dynamic` (default) |
| 0.4 – 0.5 | `LMCacheConnectorV1` — set `KV_CONNECTOR=LMCacheConnectorV1` in `.env` |

If vLLM fails to start with an `UnknownConnector` error, switch the connector:

```dotenv
# .env
KV_CONNECTOR=LMCacheConnectorV1
```

The `kv_connector_module_path` key is omitted automatically for the non-Dynamic variant by `infra/vllm/entrypoint.sh`.

---

## File layout

```
.
├── gateway/
│   ├── main.py              # FastAPI app — all endpoints
│   ├── proxy.py             # httpx proxy to vLLM + canonicalisation
│   ├── embeddings.py        # sentence-transformers + LRU cache
│   ├── logging_utils.py     # JSONL appender
│   ├── requirements.txt
│   └── Dockerfile
├── configs/
│   └── redis-offload.yaml   # LMCache Redis backend config
├── infra/
│   ├── docker-compose.yml   # All three services
│   └── vllm/
│       ├── Dockerfile       # vllm-openai + lmcache
│       └── entrypoint.sh    # CLI arg builder
├── scripts/
│   ├── smoke.sh             # /health + /embeddings + /chat smoke test
│   └── cache_proof.sh       # Latency comparison + Redis verification
├── logs/
│   └── .gitkeep             # Bind-mounted; JSONL written here at runtime
├── .env.example
└── README.md
```
