---
base_model: unsloth/Qwen4-35B-A3B-GGUF
license: apache-2.0
tags:
  - gguf
  - q4t
  - gwenedeg
  - qwen4
  - cpu-inference
  - avx512
  - avx2
---

# Qwen4-35B-A3B — Gwenedeg `Q4T` (v1)

**SIMD-native pre-tiled 4-bit LUT quantization (`GGML_Q4T = 200`)** of **Qwen4-35B-A3B**, built specifically for **[Gwenedeg](https://fovea.cc/gwenedeg/)**.

> **Experimental:** `Q4T-v1` is an experimental Gwenedeg format in v1.0 and may change before v1.1. Keep the source weights and conversion recipe so files can be regenerated.

> **Compatibility note:** This GGUF uses Gwenedeg's `GGML_Q4T` (`type = 200`, version 1) pre-tiled tensor format for **0 ms load-time repacking** and **1-instruction `vpshufb` unpack** on both AVX-512 VNNI and AVX2+F16C. It requires **[Gwenedeg](https://fovea.cc/gwenedeg/)** (stock `llama.cpp` will report unknown tensor type `200`).

## Quick Start

### Docker (auto-downloads and serves)

```sh
docker run --rm -p 8080:8080 -v gwenedeg-models:/models \
  jeko/gwenedeg serve qwen4-35b-a3b-q4t
```

### Native CLI ([fovea.cc/gwenedeg](https://fovea.cc/gwenedeg/))

```sh
# Interactive chat (128K q8-dot KV cache + exact MTP speculative decoding)
gwenedeg Qwen4-35B-A3B-Q4T-v1-00001-of-00002.gguf \
  --repack -c 131072 -k q8-dot -D mtp -G 6 --tau 0.5

# OpenAI-compatible HTTP server
gwenedeg serve Qwen4-35B-A3B-Q4T-v1-00001-of-00002.gguf \
  --repack --ctx 131072 -k q8-dot --draft mtp -G 6 --tau 0.5 \
  --host 0.0.0.0 --port 8080
```

## Recipe (`Q4T-v1`, `--moe-only` + Lloyd-Max)

- **Source:** `unsloth/Qwen4-35B-A3B-GGUF` (`Q8_0`, 35.61 GiB shard 1)
- **Quantized to `GGML_Q4T` (4.50 bpw):** All 123 3D MoE expert tensors (`ffn_{gate,up,down}_exps`), each fitted with a **per-tensor optimal 16-entry int8 Lloyd-Max LUT** + 2-iteration least-squares per-32 group scale refinement.
- **Preserved at full `Q8_0` / `BF16` / `F32`:** All 788 sensitive trunk tensors (attention, Gated DeltaNet, Hyper-Connections, shared experts, QSA indexer, `token_embd`, `output.weight`, and `blk.40` MTP head).
- **Shard 1 (trunk + MoE):** `Qwen4-35B-A3B-Q4T-v1-00001-of-00002.gguf` (**20.23 GiB** — fits comfortably in 32 GiB RAM).
- **Shard 2 (Engram n-gram table, demand-paged from NVMe SSD):** `Qwen4-35B-A3B-Q4T-v1-00002-of-00002.gguf` (**20.27 GiB**, `Q8_0` lookup table).

## Quality (Beagle Ch.1, 590 positions, vs `Q8_0`)

| Variant | Shard 1 Size | Perplexity | ΔPPL vs `Q8_0` | KL vs `Q8_0` | Top-1 vs `Q8_0` | Mean Cosine |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen4-35B-A3B-Q8_0` *(ref)* | 35.61 GiB | 9.474 | — | 0.0000 | 100.0% | 1.00000 |
| **`Qwen4-35B-A3B-Q4T-v1` (Lloyd-Max)** | **20.23 GiB** | **9.187** | **-0.287** | **0.2189** | **82.7%** | **0.96341** |
| `ISTA-DASLab GSQ-RCO IQ3_XXS` | 14.47 GiB | 10.149 | +0.675 | 0.4291 | 77.5% | 0.92879 |

## Speed

- **Bit-exact determinism:** `-b 1 == -b 7 == -b 64` (0 ULPs across AVX-512 VNNI, AVX2+F16C, and scalar).
- **Haswell AVX2 (6C/12T Xeon E5-1650 v3, 12 threads, `--repack` on the small `Q8_0` trunk):**
  - `pp504`: **56.9 tok/s** (matches `Q8_0`'s 57.8 tok/s at 43% less RAM and 2.7× faster total wall time)
  - `pp2587` QSA sparse prefill: **41.4 tok/s**
  - `tg128` plain: **9.4 tok/s** (+11% over `Q8_0`'s 8.5 tok/s) | MTP (`-D mtp -G 6 --tau 0.5`): **10.7 tok/s**
- **Zen 4 AVX-512 VNNI:** `Q4T` kernel hits up to **7.23 TOPS** on 16 vCPUs (5.13× vs raw `IQ4_XS`).

More benchmarks, docs, and downloads: **[fovea.cc/gwenedeg](https://fovea.cc/gwenedeg/)**
