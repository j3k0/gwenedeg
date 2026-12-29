---
base_model: unsloth/Qwen4-35B-A3B-GGUF
license: apache-2.0
tags:
  - gguf
  - q4t
  - q3t
  - gwenedeg
  - qwen4
  - cpu-inference
  - avx512
  - avx2
---

# Qwen4-35B-A3B — Gwenedeg `Q4T` & `Q3T` (v1)

**SIMD-native pre-tiled 4-bit (`GGML_Q4T = 200`, 4.50 bpw) and 3-bit (`GGML_Q3T = 201`, 3.50 bpw) LUT quantizations** of **Qwen4-35B-A3B**, built specifically for **[Gwenedeg](https://fovea.cc/gwenedeg/)**.

> **Experimental:** `Q4T-v1` and `Q3T-v1` are experimental Gwenedeg formats and may change before v1.1. Keep the source weights and conversion recipe so files can be regenerated.

> **Compatibility note:** These GGUFs use Gwenedeg's `GGML_Q4T` (`type = 200`) and `GGML_Q3T` (`type = 201`, requires **Gwenedeg v0.13+**) pre-tiled tensor formats for **0 ms load-time MoE repacking** on both AVX-512 VNNI and AVX2+F16C. Stock `llama.cpp` will report unknown tensor type `200`/`201`.

## Variants (Published Alongside, Sharing Shard 2)

| Variant | Shard 1 Size | Active RSS | Best For | Docker Shortcut |
|---|---:|---:|---|---|
| **`Q4T-v1`** (4.50 bpw MoE, `Q8_0` trunk) | **20.23 GiB** | ~20 GiB | 32+ GiB dedicated RAM, highest fidelity | `qwen4-35b-a3b-q4t` |
| **`Q3T-v1`** (3.50 bpw MoE, `Q8_0` trunk + `blk.40` MTP) | **16.86 GiB** | **~11.9–16.9 GiB** | 24–32 GiB laptops/servers (zero swap, 1.14–1.50× faster MoE verify) | `qwen4-35b-a3b-q3t` |

Both variants share the same Shard 2 Engram n-gram lookup table (demand-paged from NVMe SSD); symlink or copy Shard 2 alongside Shard 1 matching its filename prefix (`-00002-of-00002.gguf`).

## Quick Start

### Docker (auto-downloads and serves)

```sh
# 4-bit Q4T (32+ GiB RAM)
docker run --rm -p 8080:8080 -v gwenedeg-models:/models \
  jeko/gwenedeg serve qwen4-35b-a3b-q4t

# 3-bit Q3T (24–32 GiB RAM, requires v0.13+)
docker run --rm -p 8080:8080 -v gwenedeg-models:/models \
  jeko/gwenedeg serve qwen4-35b-a3b-q3t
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

## Recipe (`Q3T-v1`, `--moe-all --keep-mtp` + Lloyd-Max)

- **Source:** `unsloth/Qwen4-35B-A3B-GGUF` (`Q8_0`, 35.61 GiB shard 1 — ~45 dB SQNR vs BF16, zero double-quantization loss at 3.50 bpw).
- **Command:** `build/convert_q3t Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf Qwen4-35B-A3B-Q3T-v1-00001-of-00002.gguf --moe-all --keep-mtp` (Gwenedeg `v0.13`).
- **Quantized to `GGML_Q3T` (3.50 bpw):** All 120 3D MoE expert tensors (`blk.0..39` `ffn_{gate,up,down}_exps`), each fitted with a **per-tensor optimal 8-entry int8 Lloyd-Max LUT** + multi-start least-squares FP16 scale search per 32-weight group (mean SQNR **15.58 dB**).
- **Preserved at full `Q8_0` / `BF16` / `F32`:** All 791 sensitive trunk tensors (attention, Gated DeltaNet, Hyper-Connections, shared experts, QSA indexer, `token_embd`, `output.weight`, and the entire `blk.40` MTP speculative draft layer including its MoE experts).
- **Shard 1 (trunk + MoE):** `Qwen4-35B-A3B-Q3T-v1-00001-of-00002.gguf` (**16.86 GiB**, `18,102,050,688` bytes).
- **Shard 2 (shared Engram n-gram table):** reuse `Qwen4-35B-A3B-Q4T-v1-00002-of-00002.gguf` (**20.27 GiB**, identical SHA-256 `537fac73...`) symlinked/renamed as `Qwen4-35B-A3B-Q3T-v1-00002-of-00002.gguf`.

## Quality (Beagle Ch.1, 590 positions, vs `Q8_0`)

| Variant | Shard 1 Size | Perplexity | ΔPPL vs `Q8_0` | KL vs `Q8_0` | Top-1 vs `Q8_0` | Mean Cosine |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen4-35B-A3B-Q8_0` *(ref)* | 35.61 GiB | 9.474 *(9.194†)* | — | 0.0000 | 100.0% | 1.00000 |
| **`Qwen4-35B-A3B-Q4T-v1` (Lloyd-Max)** | **20.23 GiB** | **9.187** | **-0.287** | **0.2189** | **82.7%** | **0.96341** |
| **`Qwen4-35B-A3B-Q3T-v1` (Dual-LUT, zero-calibration)** | **16.86 GiB** | **10.369†** | **+1.175†** | **0.4269** | **77.3%** | **0.92590** |
| `ISTA-DASLab GSQ-RCO IQ3_XXS` | 14.47 GiB | 10.149 | +0.675 | 0.4291 | 77.5% | 0.92879 |

*† Measured via `long_ctx -A` on the first 591 tokens of `bench/ppl_beagle_ch1.txt` (`f16` KV cache) against the same `Q8_0` reference (`9.194`). Zero-calibration `Q3T-v1` matches or beats Hessian-calibrated `GSQ-RCO IQ3_XXS` on KL divergence (`0.4269` vs `0.4291`) while keeping 0 ms MoE repack and 52.3% MTP draft acceptance.*

## Speed

- **Bit-exact determinism:** `-b 1 == -b 7 == -b 64` and `plain == MTP` (0 byte diff; 0 ULPs across AVX-512 VNNI, AVX2+F16C, and scalar).
- **`Q3T-v1` on 2019 Zen 2 AVX2 (EPYC 7502P, 24 threads, `--repack -k q8-dot`):**
  - `tg64` plain: **23.2 tok/s** | MTP (`-D mtp -G 6 --tau 0.5`, 52.3% acc, 2.21 tok/pass): **31.8 tok/s** (0.2 s cold load).
- **`Q3T` on Zen 4 AVX-512 VNNI (16 vCPUs, `--repack -k q8-dot`):**
  - **1.14×** faster than `Q4T` at `nb=5` (`1,509` vs `1,329` GOPS), **1.50×** faster at `nb=7` (`2,242` vs `1,499` GOPS), **564.4 tok/s** `PP580`, **49.7 tok/s** `MTP-G4`.
- **`Q4T-v1` on Haswell AVX2 (6C/12T Xeon E5-1650 v3, 12 threads, `--repack` on the small `Q8_0` trunk):**
  - `pp504`: **56.9 tok/s** (matches `Q8_0`'s 57.8 tok/s at 43% less RAM and 2.7× faster total wall time)
  - `pp2587` QSA sparse prefill: **41.4 tok/s**
  - `tg128` plain: **9.4 tok/s** (+11% over `Q8_0`'s 8.5 tok/s) | MTP (`-D mtp -G 6 --tau 0.5`): **10.7 tok/s**
- **`Q4T` on Zen 4 AVX-512 VNNI:** kernel hits up to **7.23 TOPS** on 16 vCPUs (5.13× vs raw `IQ4_XS`).

More benchmarks, docs, and downloads: **[fovea.cc/gwenedeg](https://fovea.cc/gwenedeg/)**
