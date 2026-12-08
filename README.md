# Gwenedeg

A plain-C CPU inference engine for **Qwen4**, **Qwen3 / 3.5 / 3.8**, and **Inkling-2** models — no third-party libraries, just libc, libm, and pthreads.

Ships as a C library (`src/gwenedeg.h`), a CLI, an OpenAI-compatible HTTP server, a multi-model supervisor (`gwenedeg-meta`), and a self-dispatching multi-ISA Docker image.

**[fovea.cc/gwenedeg](https://fovea.cc/gwenedeg/)** · **[Q4T weights on Hugging Face](https://huggingface.co/fovea-cc/Qwen4-35B-A3B-Q4T-GGUF)** · **[Benchmarks](BENCHMARKS.md)** · **[Changelog](CHANGELOG.md)**

---

## Try it

### Docker (auto-downloads and serves)

```sh
docker run --rm -p 8080:8080 -v gwenedeg-models:/models \
  jeko/gwenedeg serve qwen4-35b-a3b-q4t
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

- **Fast on Qwen4-35B-A3B.** Lossless 16-row VNNI/AVX2 tiled `--repack` for 11 GGUF quant formats plus our own 4.50 bpw pre-tiled **`Q4T`** format (`GGML_Q4T = 200`, 0 ms load-time repack, 1-instruction `vpshufb` unpack).
- **Exact MTP speculative decoding.** Uses the model's built-in MTP head (`blk.40` on Qwen4, `blk.64` on Qwen3.8-27B), a draft model, or prompt lookup — output is bit-identical to plain decoding.
- **Bit-exact determinism.** Same logits regardless of thread count, prefill chunk size (`-b 1 == -b 7 == -b 64`), or batch composition.
- **Small memory footprint.** 8-bit / 4-bit KV caches (`q8`, `q4`, `q4k4`), disk-backed KV persistence (`--kv-disk`), and SSD-paged Engram tables for Qwen4 (~1.5 GiB KV at 128K context).
- **Zero-dependency server.** OpenAI-compatible `/v1/chat/completions` with streaming, continuous batching, prefix reuse, tool calls, constrained JSON decoding, and memory-aware admission.

---

## Benchmarks

Full tables, hardware details, and caveats are in [BENCHMARKS.md](BENCHMARKS.md).

### Qwen4-35B-A3B (`main`, 2026-12-08)

| Host & ISA | Model / Mode | Prefill (~512) | 2.4K QSA prefill | Plain decode | MTP decode |
|---|---|---:|---:|---:|---:|
| Zen 4 EPYC Genoa (12T, AVX-512 VNNI) | `UD-IQ4_XS --repack` | **325–344 tok/s** | **211–228 tok/s** | **30.7–33.2 tok/s** | 26.3–27.5 tok/s *(3.1× verify)* |
| Haswell Xeon E5-1650 v3 (12T, AVX2) | `Q4T-v1 --repack` | **56.9 tok/s** | **41.4 tok/s** | **9.4 tok/s** | **10.7 tok/s** |
| Haswell Xeon E5-1650 v3 (12T, AVX2) | Native `Q4T` (0 ms repack) | 50.5 tok/s | 26.4 tok/s *(6T)* | **11.7 tok/s** | 10.0 tok/s *(6T)* |
| Haswell Xeon E5-1650 v3 (6T, AVX2) | `ik_llama.cpp` (`-rtr 1`, ref) | 59.7 tok/s | 53.9 tok/s | 11.1 tok/s | — |

### Qwen3.8-27B `IQ3_S` server workloads (14T Zen 4 VM, 2026-11-22)

| Workload | gwenedeg serve (MTP, 8/4-bit KV) | llama.cpp (f16 KV) | ik_llama.cpp (1 slot + MTP) |
|---|---:|---:|---:|
| Decode, 1 client (thinking on / off) | **17.5 / 21.2 tok/s** | 5.2 / 4.9 | 9.6 / 11.3 |
| Decode, 4 clients aggregate (on / off) | **23.0 / 26.2 tok/s** | 5.2 / 5.3 | 7.3 / 8.6 |
| Decode at 32–37K context | **14.0–14.8 tok/s** | 3.8–3.9 | 2.1–2.5 |
| Prefill, 0.8–2.5K prompts | **113–130 tok/s** | 68–78 | 117–125 |

---

## Models & Formats

- **Architectures:** Qwen4 (`qwen4exp`: Qwen4-35B-A3B, Qwen3.8-Flash-Next), Qwen3 / Qwen3.5 / Qwen3.8 dense, Inkling-2 (`inkling2_loop`).
- **GGUF formats:** `Q4T` (`GGML_Q4T = 200`), `F16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`–`Q6_K`, `IQ1_S`–`IQ4_XS` / `IQ4_NL` / `Q2_0`, plus qwen3.c `.bin`.
- **Pre-built Q4T weights:** [fovea-cc/Qwen4-35B-A3B-Q4T-GGUF](https://huggingface.co/fovea-cc/Qwen4-35B-A3B-Q4T-GGUF) (20.23 GiB shard 1, Beagle Ch.1 PPL `9.187` / KL `0.2189` vs `Q8_0`), or convert your own with `make convert-q4t`.
- **Scope:** CPU only (x86-64 AVX-512 / AVX2, Apple Silicon NEON, generic C fallback). No images, no RoPE scaling, no legacy `qwen3moe`/`qwen35moe`, no TLS (put behind nginx/Caddy if exposed).

---

## Documentation

- **Using it:** [CLI & options](docs/usage.md) · [Models](docs/models.md) · [Docker](docs/docker.md) · [HTTP server](docs/server.md) · [Multi-model supervisor](meta/README.md) · [KV disk tier](docs/kv-disk.md) · [Memory admission](docs/memory-admission.md)
- **Internals:** [C API (`gwenedeg.h`)](docs/library.md) · [`Q4T` format spec](docs/q4t-format.md) · [i-quants](docs/iquants.md) · [KV quantization](docs/kv-quant.md) · [Qwen3.5 architecture](docs/qwen35.md) · [Development notes](docs/DEVELOPMENT.md)
- **Full index:** [docs/README.md](docs/README.md) · **Tests:** [tests/README.md](tests/README.md)

## Testing

```sh
make models          # download Qwen3-0.6B (~2.6 GB) and build test venv (once)
make test            # full regression suite (determinism, HF goldens, server, spec)
make q4e-simd-test   # 64/64 Qwen4 raw + repacked kernels (AVX-512 + AVX2)
make q4t-test        # Q4T bit-exactness across AVX-512, AVX2, scalar, and batch sizes
```

## License & Credits

MIT-licensed ([LICENSE](LICENSE)), built by [Fovea](https://fovea.cc/). Started from [qwen3.c](https://github.com/adriancable/qwen3.c) (Adrian Cable, MIT) and [llama2.c](https://github.com/karpathy/llama2.c) (Andrej Karpathy, MIT); GGUF and quant block formats follow [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp). Third-party notices: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
