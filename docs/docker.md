# Running Gwenedeg with Docker

The [Dockerfile](../Dockerfile) builds portable Linux x86-64 images powered by `gwenedeg-portable` (`make portable`).
A single image embeds four stripped ISA tiers and live-detects the host CPU at startup via `__builtin_cpu_supports()`:

| Tier | Instructions | Target CPUs |
|---|---|---|
| `v4-bf16` | AVX-512 VNNI + VBMI + VBMI2 + BF16 | AMD Zen 4 / Zen 5, Intel Sapphire Rapids+ |
| `v4-vnni` | AVX-512 VNNI + VBMI + VBMI2 | Intel Ice Lake / Rocket Lake / Tiger Lake |
| `v3` | AVX2 + FMA + F16C + BMI2 | AMD Zen 2 / Zen 3, Intel Haswell–Raptor Lake |
| `v2` | SSE4.2 + POPCNT | Baseline x86-64 fallback |

At startup, the launcher loads the matching tier into an anonymous in-memory `memfd` and replaces itself via `fexecve()` (zero disk writes, zero hot-path overhead, works under Docker's default seccomp profile).

Two image targets are provided:

- **`runtime`** *(default, ~127 MB)* — `gwenedeg` CLI and single-model OpenAI-compatible HTTP server (`ENTRYPOINT ["gwenedeg"]`, port `8080`).
- **`meta`** *(~234 MB)* — adds [gwenedeg-meta](../meta/README.md) for single-model live switching across multiple models (`ENTRYPOINT ["gwenedeg-meta"]`, port `8420`).

---

## Building the images

```bash
# Single-model CLI & HTTP server (default target)
docker build -t gwenedeg .

# Multi-model live-switching supervisor (gwenedeg + gwenedeg-meta)
docker build --target meta -t gwenedeg-meta .
```

---

## Running a single model (`gwenedeg`)

### Auto-download & serve (one-liner)

The `runtime` image includes built-in shortcuts that automatically download (resumable, cached in `/models`) and launch ready-tuned models:

```bash
# Download and serve Qwen4-35B-A3B Q4T (or Q3T for ~25% smaller trunk & faster decode)
# with --repack, 128K q8-dot KV cache, and exact MTP speculative decoding:
docker run --rm -p 8080:8080 \
  -v gwenedeg-models:/models \
  jeko/gwenedeg serve qwen4-35b-a3b-q4t

# Lower-memory / faster 3.50-bpw Q3T-v1 variant (reuses Q4T Shard 2 Engram if present):
docker run --rm -p 8080:8080 \
  -v gwenedeg-models:/models \
  jeko/gwenedeg serve qwen4-35b-a3b-q3t

# List all built-in shortcuts (qwen4-35b-a3b-q4t, qwen4-35b-a3b-q3t, qwen3-0.6b, qwen3.5-0.8b, qwen3.5-4b):
docker run --rm jeko/gwenedeg list-models

# One-shot CLI with auto-download:
docker run --rm -v gwenedeg-models:/models \
  jeko/gwenedeg qwen3-0.6b -t 0 -r 0 -n 32 -i "What is the capital of Australia?"
```

Any extra flags passed after the shortcut override the defaults. Passing a regular file path (`/models/my-model.gguf`) passes straight through to `gwenedeg` unchanged.

### One-shot CLI test (local GGUF)

```bash
docker run --rm \
  -v /path/to/models:/models:ro \
  gwenedeg /models/Qwen3-0.6B-Q8_0.gguf -t 0 -r 0 -i "What is the capital of Australia?"
```

### OpenAI-compatible HTTP server (`gwenedeg serve`)

Bind `--host 0.0.0.0` inside the container and publish port `8080`:

```bash
docker run -d --name gwenedeg \
  --restart unless-stopped \
  --stop-timeout 60 \
  -p 8080:8080 \
  -e GWENEDEG_API_KEY="your-secret-key" \
  -v /path/to/models:/models:ro \
  -v /path/to/kv-cache:/kv-cache \
  gwenedeg serve /models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
    --host 0.0.0.0 --port 8080 \
    --name qwen4-35b-a3b \
    --ctx 262144 -k q8-dot \
    --draft mtp -G 6 --tau 0.5 \
    --mem 0 --page-cache keep \
    --slots 4 --parallel 2 --admit bound \
    --kv-disk /kv-cache --kv-disk-max 10 --kv-disk-free 14 \
    --timeout 0
```

Omit `-e GWENEDEG_API_KEY=...` if you do not want bearer-token auth (e.g. on a private network or behind a reverse proxy).

Verify:

```bash
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/models
```

---

## Running multiple models with live switching (`gwenedeg-meta`)

`gwenedeg-meta` keeps at most one `gwenedeg serve` backend loaded at a time, drains in-flight requests cleanly via `POST /shutdown`, and switches automatically when a request names another model.

### 1. Create a `meta.toml` for the container

Use container paths (`/models/...`, `/kv-cache`, `/var/lib/gwenedeg-meta`) and `gwenedeg` (installed in `/usr/local/bin/gwenedeg`):

```toml
[server]
host = "0.0.0.0"
port = 8420
default_model = "qwen3.8-27b-iq3s"
state_dir = "/var/lib/gwenedeg-meta"
startup_timeout = 300
drain_timeout = 0
terminate_timeout = 10
max_waiting = 32
client_max_size = 16777216

[models."qwen3.8-27b-iq3s"]
command = [
  "gwenedeg", "serve",
  "/models/Qwen3.8-27B-GSQ-RCO-GGUF/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf",
  "--ctx", "98304",
  "--timeout", "0",
  "--draft", "mtp", "-G", "6", "--tau", "0.5",
  "--repack", "--act256",
  "-k", "q4-dot",
  "--slots", "6", "--parallel", "4", "--admit", "bound",
  "--kv-disk", "/kv-cache", "--kv-disk-max", "10", "--kv-disk-free", "14",
  "--host", "127.0.0.1", "--port", "0",
  "--name", "qwen3.8-27b-iq3s",
]

[models."qwen4-35b-a3b"]
command = [
  "gwenedeg", "serve",
  "/models/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
  "--ctx", "262144",
  "--timeout", "0",
  "--draft", "mtp", "-G", "6", "--tau", "0.5",
  "--mem", "0", "--page-cache", "keep",
  "-k", "q8-dot",
  "--slots", "4", "--parallel", "2", "--admit", "bound",
  "--kv-disk", "/kv-cache", "--kv-disk-max", "10", "--kv-disk-free", "14",
  "--host", "127.0.0.1", "--port", "0",
  "--name", "qwen4-35b-a3b",
]

[models."qwen3.5-0.8b"]
command = [
  "gwenedeg", "serve",
  "/models/Qwen3.5-0.8B-MTP-GGUF/Qwen3.5-0.8B-mtp-Q8_0.gguf",
  "--ctx", "32768",
  "--timeout", "0",
  "--draft", "mtp", "-G", "5", "--tau", "0.4",
  "-k", "q8-dot",
  "--slots", "6", "--parallel", "4", "--admit", "bound",
  "--host", "127.0.0.1", "--port", "0",
  "--name", "qwen3.5-0.8b",
]
```

> **Note:** `context_length` and `max_model_len` on `GET /v1/models` are inferred automatically from each model's `--ctx` / `-c` flag (or can be set explicitly with `context_length = ...` under `[models.<name>]`).

### 2. Run `gwenedeg-meta`

```bash
docker run -d --name gwenedeg-meta \
  --restart unless-stopped \
  --stop-timeout 60 \
  -p 8420:8420 \
  -e GWENEDEG_META_API_KEY="your-secret-key" \
  -v /path/to/models:/models:ro \
  -v /path/to/kv-cache:/kv-cache \
  -v /path/to/meta.toml:/etc/gwenedeg/meta.toml:ro \
  gwenedeg-meta --config /etc/gwenedeg/meta.toml
```

### Docker Compose example

```yaml
services:
  gwenedeg-meta:
    image: gwenedeg-meta:latest
    build:
      context: .
      target: meta
    restart: unless-stopped
    stop_grace_period: 60s
    ports:
      - "8420:8420"
    environment:
      # Optional: protects /v1/models and /v1/chat/completions (forwarded to child backends as GWENEDEG_API_KEY)
      # GWENEDEG_META_API_KEY: "your-secret-key"
      GWENEDEG_ISA_VERBOSE: "1"
    volumes:
      - ./models:/models:ro
      - ./kv-cache:/kv-cache
      - ./meta.toml:/etc/gwenedeg/meta.toml:ro
    command: ["--config", "/etc/gwenedeg/meta.toml"]
    healthcheck:
      test: ["CMD", "python3", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8420/health')"]
      interval: 30s
      timeout: 5s
      retries: 3
```

---

## Volumes & permissions

| Mount path | Mode | Purpose |
|---|---|---|
| `/models` | `:ro` | Directory containing `.gguf` checkpoints (read-only). For multi-shard GGUFs (e.g. Qwen4), mount the directory holding all shards. |
| `/kv-cache` | `:rw` | Optional SSD-backed KV cache disk tier (`--kv-disk /kv-cache`). Persists prefix caches across restarts and model switches. `--kv-disk-max` applies **globally across `/kv-cache`** (evicting oldest entries across unused models), and `--kv-disk-free` enforces a free-space floor on the underlying filesystem. |
| `/etc/gwenedeg/meta.toml` | `:ro` | TOML config for `gwenedeg-meta`. |
| `/var/lib/gwenedeg-meta` | `:rw` | Lock directory (`backend.lock`) for `gwenedeg-meta`. Ephemeral inside the container by default (no host mount required unless sharing the lock across containers). |

The container runs as non-root user **`gwenedeg` (UID `1000`)**. If your host `/path/to/kv-cache` directory is owned by a different UID, either `chown 1000:1000 /path/to/kv-cache` or pass `--user "$(id -u):$(id -g)"` to `docker run`.

---

## Environment variables

| Variable | Applies to | Description |
|---|---|---|
| `GWENEDEG_ISA` | Both | Force a specific x86-64 ISA tier (`v4-bf16`, `v4-vnni`, `v3`, `v2`). Validated against the host CPU before exec. |
| `GWENEDEG_ISA_VERBOSE` | Both | Set to `1` to log the selected ISA tier to stderr at startup. |
| `GWENEDEG_API_KEY` | `gwenedeg serve` | Require `Authorization: Bearer <key>` on all endpoints except `/health`. |
| `GWENEDEG_META_API_KEY` | `gwenedeg-meta` | Require bearer auth on `gwenedeg-meta` and pass the same key to child `gwenedeg serve` processes as `GWENEDEG_API_KEY`. |
| `OMP_NUM_THREADS` | Both | Default thread count when `--threads` is not specified. |

---

## Container CPU & memory notes

- **Memory limits:** `gwenedeg`'s default `--mem` check and `--kv-mem` budget read `/proc/meminfo` (host RAM). If you constrain a container with `docker run --memory ...`, pass `--kv-mem <GiB>` (and `--mem <GiB>` or `--mem 0`) to match the container's limit.
- **CPU pinning / threads:** By default `gwenedeg` uses `nproc - nproc/8` threads. When running with `--cpus` or `--cpuset-cpus`, set `--threads <N>` (or `OMP_NUM_THREADS=<N>`) explicitly to match the container's allocated cores.
- **Graceful shutdown:** Always give Docker enough stop grace (`--stop-timeout 60` or `stop_grace_period: 60s`) so in-flight generations can drain and active slots can flush to `/kv-cache` before `SIGKILL`.
