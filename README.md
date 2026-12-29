# Gwenedeg

A plain-C CPU inference engine for **Mistral 5 (`nemochonk`)**, **Qwen4**, **Qwen3 / 3.5 / 3.8**, and **Inkling-2** models — no third-party libraries, just libc, libm, and pthreads.

Ships as a C library (`src/gwenedeg.h`), a CLI, an OpenAI-compatible HTTP server, a multi-model supervisor (`gwenedeg-meta`), and a self-dispatching multi-ISA Docker image.

**[fovea.cc/gwenedeg](https://fovea.cc/gwenedeg/)** · **[Research Papers](https://fovea.cc/gwenedeg/papers/)** · **[Q4T weights on Hugging Face](https://huggingface.co/fovea-cc/Qwen4-35B-A3B-Q4T-GGUF)** · **[Benchmarks](https://fovea.cc/gwenedeg/benchmarks/)** · **[Changelog](CHANGELOG.md)**

![Gwenedeg v0.12 Overview](docs/img/card5_overview_bento.png)

---

## Try it

### Docker (auto-downloads and serves)

```sh
docker run --rm -p 8080:8080 -v gwenedeg-models:/models \
  jeko/gwenedeg serve qwen4-35b-a3b-q4t
# Open http://localhost:8080 for the built-in dashboard & chat playground
```

Single portable image: auto-detects AVX-512 BF16, AVX-512 VNNI, AVX2, or SSE4.2 at startup. Run `docker run --rm jeko/gwenedeg list-models` for smaller shortcuts (`qwen3-0.6b`, `qwen3.5-0.8b`, `qwen3.5-4b`).

### Build from source

```sh
make                                         # -> ./gwenedeg (or `make portable`)
scripts/download_models.py q8gguf            # Qwen3-0.6B Q8_0 (639 MB)

./gwenedeg models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf -c 4096
./gwenedeg serve models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf
```

---

## Why Gwenedeg

- **Fast on Qwen4-35B-A3B.** Lossless 16-row VNNI/AVX2 tiled `--repack` (with disk-backed `--repack-cache`) for 11 GGUF quant formats plus our own **experimental `Q4T` (4.50 bpw, `GGML_Q4T = 200`) and `Q3T` (3.50 bpw, `GGML_Q3T = 201`)** pre-tiled formats (0 ms load-time MoE repack, Dual-LUT `vpternlogd`+`vpshufb` unpack, −40% active RAM on `Q3T`), and opt-in adaptive MoE pruning (`--moe-mass` / `--moe-k`).
- **Exact MTP speculative decoding.** Uses the model's built-in MTP head (`blk.40` on Qwen4, `blk.64` on Qwen3.8-27B), a draft model, or prompt lookup — output is bit-identical to plain decoding.
- **Bit-exact determinism within one build.** Same logits regardless of thread count, prefill chunk size (`-b 1 == -b 7 == -b 64`), or batch composition. Different compilers, compiler versions, ISAs, or libc/libm implementations can change the last bits; per-ISA/GCC test references live in `tests/golden/`.
- **Small memory footprint.** 8-bit / 4-bit KV caches (`q8`, `q4`, `q4k4`), disk-backed KV persistence (`--kv-disk`), and SSD-paged Engram tables for Qwen4 (~1.5 GiB KV at 128K context).
- **Zero-dependency server & built-in dashboard.** OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`, direct Claude Code support) HTTP APIs with streaming, continuous batching, prefix reuse, tool calls, constrained JSON decoding, memory-aware admission, live `/status` telemetry, and an embedded offline web dashboard + chat playground at `/`.

---

## Benchmarks

Every table below holds the machine and workload fixed and varies one thing at a time. Full setups and caveats: [BENCHMARKS.md](BENCHMARKS.md).

### 1. Qwen4-35B-A3B on Zen 4 AVX-512 — engines compared (same box, 12T, 30 GiB RAM, `UD-IQ4_XS`)

![Qwen4-35B-A3B on Zen 4 AVX-512](docs/img/card1_qwen4_zen4.png)

| Engine | `pp512` / `pp504` | `pp2400` QSA | `tg128` plain | `tg128` 128K MTP | Fits 30 GiB RAM |
|---|---:|---:|---:|---:|---|
| **Gwenedeg v0.12 (`--repack`)** | **478.0 tok/s** *(536.9 @ 14T, 546.7 @ 16T)* | **504.3 tok/s** *(549.1 `-b 2048`, 687.3 @ 16T 8K)* | **41.3 tok/s** *(47.2 @ 16T 8K)* | **53.4 tok/s** *(52.4 @ 16T 8K)* | **Yes** |
| `ik_llama.cpp` (`-fa on -rtr 0`) | 236.3 tok/s | 370.1 tok/s | 35.7 tok/s | — | Yes |
| `ik_llama.cpp` (`-fa on -rtr 1`) | — | — | — | — | OOM-killed |

### 2. Qwen4-35B-A3B on Haswell AVX2 — quants & engines compared (same box, 6C/12T, 251 GiB RAM)

![Q4T-v1 Quality & Haswell AVX2 Decode](docs/img/card2_q4t_quality_speed.png)

| Engine & Quant | Shard 1 | Beagle PPL / KL vs `Q8_0` | `pp504` | `pp2587` QSA | `tg128` plain | `tg128` MTP |
|---|---:|---|---:|---:|---:|---:|
| **Gwenedeg `Q8_0` (`--repack`, 12T)** | 35.6 GiB | `9.474` / `0.000` *(ref)* | **66.7 tok/s** | **61.5 tok/s** | 8.8 tok/s | **10.3 tok/s** *(63.6 pp @ 9.6K)* |
| **Gwenedeg `Q4T-v1` (`--repack`, 12T)** | **20.2 GiB** | **`9.187` / `0.219`** | **63.8 tok/s** | **58.1 tok/s** | 9.6 tok/s | **11.2 tok/s** |
| **Gwenedeg `Q4T` (`--all`, 0 ms repack, 12T)** | 19.8 GiB | — | 56.1 tok/s | 52.5 tok/s | **12.6 tok/s** | **13.0 tok/s** |
| **Gwenedeg `ISTA IQ3_XXS` (`--repack`, 12T)** | 14.5 GiB | `10.149` / `0.429` | **63.3 tok/s** | **57.2 tok/s** | 11.0 tok/s | **11.6 tok/s** |
| `ik_llama.cpp` `ISTA IQ3_XXS` (`-rtr 1`, 6T) | 14.5 GiB | `10.149` / `0.429` | 59.7 tok/s | 53.9 tok/s | 11.1 tok/s | — |

At long context on the same Haswell AVX2 box, `Q8_0` (`--repack -k q8-dot`) stays flat from 4K to 32K: **64.2 / 63.8 / 62.8 / 57.9 tok/s** prefill and **8.9 / 9.3 / 9.1 tok/s** plain decode (**13.4–14.4 tok/s** with MTP at 8K–32K).

### 3. Qwen3.8-27B `IQ3_S` server workloads — engines compared (same box, 14T Zen 4 VM)

![Multi-Client Serving & 32K Long Context](docs/img/card3_server_batching.png)

| Workload | Gwenedeg serve (MTP, 8/4-bit KV) | `ik_llama.cpp` (1 slot + MTP) | `llama.cpp` (`f16` KV) |
|---|---:|---:|---:|
| Decode, 1 client (thinking on / off) | **17.5 / 21.2 tok/s** | 9.6 / 11.3 | 5.2 / 4.9 |
| Decode, 4 clients aggregate (on / off) | **23.0 / 26.2 tok/s** | 7.3 / 8.6 | 5.2 / 5.3 |
| Decode at 32–37K context | **14.0–14.8 tok/s** | 2.1–2.5 | 3.8–3.9 |
| Prefill, 0.8–2.5K prompts | **113–130 tok/s** | 117–125 | 68–78 |

### 4. Mistral 5 (`NemoChonk-Nano-95B-A7B-Preview` `MXFP4`) on Zen 2 AVX2 (32C EPYC 7502P, `--repack -b 512`, F16 KV)

![Mistral 5 NemoChonk-95B on Zen 2 AVX2](docs/img/card6_mistral5_zen2.png)

| Context / Workload | `--repack` plain | `--repack -D mtp -G 3 --mtp-vocab 32768` |
|---|---:|---:|
| Prefill `PP4164` / `PP16384` | **176.6 / 171.0 tok/s** | — |
| Decode `TG128` | **9.0 tok/s** | **19.7–20.1 tok/s** *(byte-identical)* |

---

## Models & Formats

- **Architectures:** Mistral 5 (`nemochonk`: `NemoChonk-Nano-95B-A7B-Preview`), Qwen4 (`qwen4exp`: Qwen4-35B-A3B, Qwen3.8-Flash-Next), Qwen3 / Qwen3.5 / Qwen3.8 dense, Inkling-2 (`inkling2_loop`).
- **GGUF formats:** `MXFP4`, `BF16`, `F16`, experimental `Q4T` (`GGML_Q4T = 200`) and `Q3T` (`GGML_Q3T = 201`, 3.50 bpw; may change before v1.1), `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`–`Q6_K`, `IQ1_S`–`IQ4_XS` / `IQ4_NL` / `Q2_0`, plus qwen3.c `.bin`.
- **Pre-built Q4T / Q3T weights:** [fovea-cc/Qwen4-35B-A3B-Q4T-GGUF](https://huggingface.co/fovea-cc/Qwen4-35B-A3B-Q4T-GGUF) (`Q4T-v1` 20.23 GiB shard 1, Beagle Ch.1 PPL `9.187` / KL `0.2189` vs `Q8_0`; `Q3T-v1` ~16 GiB shard 1 for 24–32 GiB RAM hosts), or convert your own from `BF16`/`Q8_0`/GGML with `make convert-q4t` or `make convert-q3t`.
- **Scope:** CPU only (x86-64 AVX-512 / AVX2, Apple Silicon NEON, generic C fallback). No images, no RoPE scaling, no legacy `qwen3moe`/`qwen35moe`, no TLS (put behind nginx/Caddy if exposed).

---

## Documentation

- **Using it:** [CLI & options](docs/usage.md) · [Models](docs/models.md) · [Docker](docs/docker.md) · [HTTP server](docs/server.md) · [Multi-model supervisor](meta/README.md) · [KV disk tier](docs/kv-disk.md) · [Memory admission](docs/memory-admission.md)
- **Internals:** [C API (`gwenedeg.h`)](docs/library.md) · [`Q4T` format spec](docs/q4t-format.md) · [`Q3T` format spec](docs/q3t-format.md) · [i-quants](docs/iquants.md) · [KV quantization](docs/kv-quant.md) · [Qwen3.5 architecture](docs/qwen35.md) · [Development notes](docs/DEVELOPMENT.md)
- **Full index:** [docs/README.md](docs/README.md) · **Tests:** [tests/README.md](tests/README.md)

## Testing

```sh
make models          # download Qwen3-0.6B (~2.6 GB) and build test venv (once)
make test            # full regression suite (determinism, HF goldens, server, spec)
make q4e-simd-test   # 64/64 Qwen4 raw + repacked kernels (AVX-512 + AVX2)
make q4t-test        # Q4T bit-exactness across AVX-512, AVX2, scalar, and batch sizes
make q3t-test        # Q3T bit-exactness across AVX-512, AVX2, scalar, and batch sizes
```

## License & Credits

MIT-licensed ([LICENSE](LICENSE)), built by [Fovea](https://fovea.cc/). Started from [qwen3.c](https://github.com/adriancable/qwen3.c) (Adrian Cable, MIT) and [llama2.c](https://github.com/karpathy/llama2.c) (Andrej Karpathy, MIT); GGUF and quant block formats follow [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp). Third-party notices: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
