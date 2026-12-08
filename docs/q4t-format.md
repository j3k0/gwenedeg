# Q4T: SIMD-Native Pre-Tiled 4-Bit Weight Format Specification

> **Status: experimental in v1.0.** The on-disk format is versioned (`Q4T-v1`) but may change before v1.1; do not treat it as a stable interchange format yet. Keep the source weights and the conversion recipe so files can be regenerated.

`Q4T` (4-bit Tiled) is a purpose-built, SIMD-native 4-bit quantized weight format designed for **direct `mmap` streaming with zero load-time repacking** on both **AVX-512 VNNI (+BW+VL)** and **AVX2 (+FMA+F16C)** CPUs.

It combines:
1. **Cache-line aligned 16×64 pre-tiled layout** (576 bytes = 9 × 64B cache lines, **4.50 bpw**).
2. **K-interleaved 4-element nibble packing** enabling **1-instruction LUT unpack (`vpshufb`)** directly into `vpdpbusd` (AVX-512 VNNI) or `vpmaddubsw`/`vpmaddwd` (AVX2) with **zero horizontal reductions** and **zero lane shuffles**.
3. **Per-tensor 16-entry signed `int8` non-linear codebook** (values in `[-127, 127]`), supporting both **per-tensor Lloyd-Max / imatrix-weighted quantization** and **exact lossless representation** of `IQ4_NL` (0.0 error), `IQ4_XS`, and `IQ3_XXS` codebooks.
4. **100% bit-exact arithmetic** (`0 ULPs`, `memcmp == 0`) across AVX-512 VNNI, AVX2, scalar, and all batch sizes (`nb = 1, 4, 16, 64, 512, ...`).

---

## 1. Motivation: Why `IQ4_XS` and `Q4_K` Leave Performance on the Table

Existing GGUF 4-bit formats (`IQ4_XS`, `Q4_K`, `IQ4_NL`) were designed around 1D row-major blocks of 32 or 256 weights. Streaming them directly from `mmap` incurs four structural overheads:

| Bottleneck | `IQ4_XS` (4.25 bpw) | `Q4_K` (4.50 bpw) | **`Q4T` (4.50 bpw)** |
|---|---|---|---|
| Cache-line alignment | 136 B / 256 weights (unaligned) | 144 B / 256 weights (unaligned) | **576 B = 9 × 64 B (64B aligned)** |
| Weight unpack (64 wts) | 7 ops (`and`, `srli`, `permute2x128`×2, `inserti64x4`, `vpshufb`) | 6 ops + 6-bit scale bit-unpack | **3 ops (`and`/`srli` + 1× `vpshufb`)** |
| Inner-loop dot product | `vpdpbusd` + `vpmulld` (sub-scale) + `vpaddd` + scalar bias | `vpdpbusd` + `vpmulld` + min-bias | **Pure `vpdpbusd` (embedded `{1to16}` bcast)** |
| Horizontal reduction | Required every 256 elements | Required every 256 elements | **ZERO (16 rows live in 16 `int32` lanes)** |
| Multi-row streaming | Strided row pointers (`row + r*rb`) | Strided row pointers | **Contiguous 16-row tile strips** |
| Load-time repack | Needed for peak GEMM (`IQ4_XS_R8`) | Needed for peak GEMM | **Zero (native on-disk layout)** |

---

## 2. Binary Layout Specification

### 2.1 GGUF Tensor Type ID
- **Type enum**: `GGML_Q4T = 200` (`0xC8`) — collision-free with upstream `ggml` (`0..42`) and `ik_llama.cpp` custom types.
- **Logical shape**:
  - 2D matrix `[ncols, nrows]` (`ne[0] = K`, `ne[1] = M`): `64 + M_tiles * K_tiles * 576` bytes, where `M_tiles = ceil(M / 16)` and `K_tiles = K / 64` (requires `K % 64 == 0`).
  - 3D MoE tensor `[ncols, nrows, n_experts]` (`ne[0] = K`, `ne[1] = M`, `ne[2] = E`): `E` contiguous self-contained 2D `Q4T` slices (`E * (64 + M_tiles * K_tiles * 576)` bytes). Each expert slice has its own 64-byte `Q4tHeader` (allowing per-expert optimal 16-entry LUTs and 64-byte alignment for every expert slice `e` via `q4e_expert_rows`).
- **GGUF alignment**: `tools/convert_q4t.c` sets `general.alignment >= 64` so every tensor starts on a 64-byte cache-line boundary for direct `mmap` streaming with **0 ms load-time repack and 1× file RAM**.

### 2.2 Tensor Header (`Q4tHeader`, 64 bytes, 64-byte aligned)

```c
typedef struct __attribute__((aligned(64))) {
    uint8_t  magic[4];      /* "Q4T\0" (0x51, 0x34, 0x54, 0x00) */
    uint16_t version;       /* 1 */
    uint16_t flags;         /* bit 0: 0 = default IQ4_NL LUT, 1 = custom per-tensor LUT */
    uint32_t nrows;         /* logical M */
    uint32_t ncols;         /* logical K */
    int8_t   lut[16];       /* 16-entry signed int8 codebook, strictly in [-127, 127] */
    uint8_t  reserved[32];  /* zero-padded to 64 bytes */
} Q4tHeader;
```

- **LUT invariant**: Every entry `lut[i]` MUST satisfy `-127 <= lut[i] <= 127` (never `-128`). This guarantees:
  1. On AVX-512 VNNI: `lut_u8[i] = lut[i] + 128` lies in `[1, 255]` (`uint8`), valid for `vpdpbusd(acc, u8, i8)`.
  2. On AVX2: `|lut[i]| <= 127` and `|qx| <= 127`, so `vpmaddubsw(|w|, sign(x, w))` produces sums bounded by `127 * 127 * 2 = 32258 <= 32767` — **100% overflow-free** without saturation!
- **Built-in lossless codebooks**:
  - `IQ4_NL` / `IQ4_XS`: `{-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}`
  - `IQ3_XXS`: `{-15, -13, -11, -9, -7, -5, -3, -1, 1, 3, 5, 7, 9, 11, 13, 15}`

### 2.3 Tile Layout (`Q4tTile`, 576 bytes = 9 cache lines)

Tiles are stored in **row-major tile order** `tile[mt * K_tiles + kt]` (`mt = 0..M_tiles-1`, `kt = 0..K_tiles-1`). Each thread owning a contiguous range of row-tiles `[mt0, mt1)` streams 100% contiguous memory with zero false sharing.

```c
typedef struct __attribute__((aligned(64))) {
    uint16_t d0[16];      /* offset   0.. 31: FP16 scales for Group 0 (cols  0..31, rows 0..15) */
    uint16_t d1[16];      /* offset  32.. 63: FP16 scales for Group 1 (cols 32..63, rows 0..15) */
    uint8_t  qs0[4][64];  /* offset  64..319: Group 0 nibbles (4 x 64B cache lines) */
    uint8_t  qs1[4][64];  /* offset 320..575: Group 1 nibbles (4 x 64B cache lines) */
} Q4tTile;
```

**Exact nibble addressing** for weight `(r, c)` inside a tile (`0 <= r < 16`, `0 <= c < 64`):
- `grp = c >> 5` (`0` → `d0/qs0`, `1` → `d1/qs1`)
- `c_in = c & 31`
- `sub = c_in >> 3` (`0..3`, each 64-byte cache line covers **16 rows × 8 cols = 128 weights**)
- `lane = c_in & 3` (`0..3`)
- Byte offset in `qs_grp[sub][64]`: **`r * 4 + lane`**
  - **Low nibble** (`& 0x0F`): weight `(r, grp*32 + sub*8 + lane)` (columns `0..3` of the 8-col chunk)
  - **High nibble** (`>> 4`): weight `(r, grp*32 + sub*8 + 4 + lane)` (columns `4..7` of the 8-col chunk)

Notice how **bytes `0..31`** of `qs_grp[sub]` hold rows `0..7` (one 256-bit AVX2 register) and **bytes `32..63`** hold rows `8..15` (a second 256-bit AVX2 register), while **bytes `0..63`** together hold all 16 rows in a single 512-bit AVX-512 register!

### 2.4 Effective Bits-Per-Weight Comparison

| Format | Group Size | Bytes / 1024 wts | Effective bpw | Notes |
|---|---:|---:|---:|---|
| `IQ3_XXS` | 32 (256 SB) | 392 B | 3.0625 bpw | Codebook grid lookup, slow unpack |
| `IQ4_XS` | 32 (256 SB) | 544 B | 4.2500 bpw | 6-bit sub-scales, unaligned 136B SB |
| **`Q4T` (this spec)** | **32** | **576 B** | **4.5000 bpw** | **64B aligned, 1-instr unpack, per-tensor LUT** |
| `Q4T_64` (optional) | 64 | 544 B (1088B / 16×128) | 4.2500 bpw | 17 cache lines / 16×128 tile, 1 FP16 / 64 wts |
| `Q4_K` | 32 (256 SB) | 576 B | 4.5000 bpw | Asymmetric affine, 6-bit scale+min unpack |
| `IQ4_NL` | 32 | 576 B | 4.5000 bpw | Fixed Gaussian LUT, unaligned 18B blocks |
| `Q8_0` | 32 | 1088 B | 8.5000 bpw | 8-bit reference |

---

## 3. SIMD Microkernel Instruction Sequences & Theoretical Peak

### 3.1 AVX-512 VNNI (+BW+VL) Unpack + Dot Sequence

For each 64-byte sub-chunk `qs_grp[sub]` (16 rows × 8 cols = 128 weights), reused across `BN = 12` tokens in GEMM (or `BN = 1` in GEMV):

```asm
; 1 aligned 64B load + 2x 1-instruction LUT unpack (128 weights total):
vmovdqa64 zmm_raw, [rsi + sub*64]      ; 1 load = 16 rows x 8 cols
vpandq    zmm_lo,  zmm_raw, zmm_0f     ; cols 0..3 indices (rows 0..15)
vpsrlw    zmm_hi,  zmm_raw, 4
vpandq    zmm_hi,  zmm_hi,  zmm_0f     ; cols 4..7 indices (rows 0..15)
vpshufb   zmm_wlo, zmm_lut, zmm_lo     ; 1-instr LUT unpack (64 u8 weights)
vpshufb   zmm_whi, zmm_lut, zmm_hi     ; 1-instr LUT unpack (64 u8 weights)

; For each token t = 0 .. BN-1 (embedded {1to16} 32-bit broadcast load!):
vpdpbusd  zmm_acc[t], zmm_wlo, dword ptr [r_x[t] + 8*sub]{1to16}
vpdpbusd  zmm_acc[t], zmm_whi, dword ptr [r_x[t] + 8*sub + 4]{1to16}
```

- **Register budget (`BN = 12`)**: `12` `f_acc` + `12` `i_acc` + `3` constants (`lut_u8, m0f, z512`) + `3` temps (`raw, wlo, whi`) = **30 ZMM registers** (zero spills in 32 ZMMs!).
- **Compute density**: For `BN = 12`, each 64-byte chunk executes **24 `vpdpbusd`** instructions (1,536 MACs = **3,072 FLOPs**) vs only **6 unpack instructions** — **80% pure VNNI MAC utilization**.
- **Theoretical peak on AMD EPYC Genoa (16 cores, 2× 512-bit VNNI/core)**:
  - At ~3.5 GHz: `16 × 2 × 64 MAC/cyc × 2 FLOP/MAC × 3.5 GHz = 14.3 TOPS` theoretical hardware ceiling; at 50–55% sustained end-to-end utilization (including FP32 scale/acc, activation quant, and OpenMP), **~7.0–7.5 TOPS**. Measured peak: **7.23 TOPS (7,234 GOPS)**!

### 3.2 AVX2 (+FMA+F16C) Unpack + Dot Sequence (Same On-Disk Bytes)

Processes 8 rows per pass (`half = 0`: bytes `0..31`, `half = 1`: bytes `32..63`), with `BN = 8` tokens in GEMM:

```asm
vmovdqa   ymm_raw, [rsi + sub*64 + half*32] ; 8 rows x 8 cols = 64 weights
vpand     ymm_ilo, ymm_raw, ymm_0f
vpsrlw    ymm_ihi, ymm_raw, 4
vpand     ymm_ihi, ymm_ihi, ymm_0f
vpshufb   ymm_wlo, ymm_lut_i8,  ymm_ilo     ; signed int8 weights
vpshufb   ymm_alo, ymm_lut_abs, ymm_ilo     ; |w| in [0..127] (precomputed LUT)
vpshufb   ymm_whi, ymm_lut_i8,  ymm_ihi
vpshufb   ymm_ahi, ymm_lut_abs, ymm_ihi

; For each token t = 0 .. BN-1:
vpbroadcastd ymm_x0, dword ptr [r_x[t] + 8*sub]
vpsignb      ymm_s0, ymm_x0, ymm_wlo        ; sign(x, w)
vpmaddubsw   ymm_p0, ymm_alo, ymm_s0        ; |w|*sign(x,w) pairs, max 32258 (no sat!)
vpmaddwd     ymm_d0, ymm_p0, ymm_ones16     ; 8 exact int32 lanes (1 per row)
vpaddd       ymm_acc[t], ymm_acc[t], ymm_d0 ; ZERO horizontal reduction!
```

---

## 4. Bit-Exactness Invariants

For every output row `r` and token `t`, `Q4T` defines its exact output as:
```c
float acc = 0.0f;
for (int g = 0; g < K / 32; g++) {
    int32_t dot = 0;
    for (int j = 0; j < 32; j++)
        dot += (int32_t)lut[idx(r, 32*g + j)] * (int32_t)qx[t][32*g + j];
    float ds   = f16_to_f32(d[r][g]) * sx[t][g];
    float term = (float)dot * ds;
    acc = acc + term;  /* no FMA contraction, no reassociation */
}
```
Because all 16 rows (AVX-512) or 8 rows (AVX2) are independent lanes with **no horizontal FP reduction**, every backend executes the **exact same IEEE-754 operations in the exact same order** (compiled with `-ffp-contract=off` and `#pragma GCC optimize("no-associative-math")`). Verified to **0 ULPs (`memcmp == 0`)** across AVX-512 VNNI, AVX2, scalar, and `nb ∈ {1, 2, 3, 4, 7, 12, 16, 25, 64, 512}`.

---

## 5. Measured Microbenchmark Results (`devbox3`: 16-core AMD EPYC Genoa)

Benchmarked with `tests/kernels/q4t_bench.c` (`OMP_NUM_THREADS=16`) directly side-by-side against `src/q4e_kern.h` (including end-to-end activation quantization for all formats).

### 5.1 AVX-512 VNNI (16 threads)

| Matrix `[M × K]` | `nb` | Metric | **Q4T** | `IQ4_XS` | `IQ3_XXS` | `Q4_K` | `Q8_0` | Speedup vs `IQ4_XS` / `Q4_K` / `Q8_0` |
|---|---:|---|---:|---:|---:|---:|---:|---|
| `[2048 × 2048]` | 1 | GB/s (GOPS) | **237.5** (844.5) | 50.3 (189.4) | 24.1 (125.8) | 58.8 (209.1) | 241.6 (454.8) | **4.46× / 4.04× / 1.86×** |
| `[2048 × 2048]` | 4 | GOPS | **2247.2** | 340.1 | 140.5 | 304.1 | 397.3 | **6.61× / 7.39× / 5.66×** |
| `[2048 × 2048]` | 64 | GOPS | **5658.8** | 1133.4 | 757.6 | 1144.1 | 1628.5 | **4.99× / 4.95× / 3.47×** |
| `[2048 × 2048]` | 512 | GOPS | **4662.2** | 1172.8 | 851.5 | 1161.7 | 1925.2 | **3.98× / 4.01× / 2.42×** |
| `[512 × 2048]` | 64 | GOPS | **3346.9** | 947.4 | 730.6 | 840.5 | 1354.5 | **3.53× / 3.98× / 2.47×** |
| `[2048 × 512]` | 512 | GOPS | **4856.4** | 780.7 | 553.1 | 791.7 | 1531.1 | **6.22× / 6.13× / 3.17×** |
| `[12288 × 2048]` | 1 | GB/s (GOPS) | **497.4** (1768.6) | 141.7 (533.3) | 32.9 (171.9) | 159.3 (566.5) | 412.6 (776.7) | **3.32× / 3.12× / 2.28×** |
| `[12288 × 2048]` | 4 | GOPS | **4407.6** | 693.8 | 673.6 | 673.8 | 814.1 | **6.35× / 6.54× / 5.41×** |
| `[12288 × 2048]` | 16 | GOPS | **5406.5** | 1373.4 | 968.9 | 1422.5 | 1950.0 | **3.94× / 3.80× / 2.77×** |
| `[12288 × 2048]` | 64 | GOPS | **7234.4** | 1409.5 | 819.8 | 1416.3 | 2605.7 | **5.13× / 5.11× / 2.78×** |
| `[12288 × 2048]` | 512 | GOPS | **6266.1** | 1412.6 | 915.9 | 1325.8 | 2144.7 | **4.44× / 4.73× / 2.92×** |

### 5.2 AVX2 + F16C (16 threads, `-mno-avx512f`)

| Matrix `[M × K]` | `nb` | Metric | **Q4T** | `IQ4_XS` | `IQ3_XXS` | `Q4_K` | `Q8_0` | Speedup vs `IQ4_XS` / `Q4_K` / `Q8_0` |
|---|---:|---|---:|---:|---:|---:|---:|---|
| `[2048 × 2048]` | 1 | GB/s (GOPS) | **162.0** (576.1) | 90.9 (342.1) | 11.2 (58.5) | 120.6 (429.0) | 200.4 (377.3) | **1.68× / 1.34× / 1.53×** |
| `[2048 × 2048]` | 64 | GOPS | **1713.1** | 1080.5 | 658.4 | 900.5 | 1086.5 | **1.59× / 1.90× / 1.58×** |
| `[2048 × 2048]` | 512 | GOPS | **1794.3** | 796.1 | 755.6 | 1195.6 | 1120.1 | **2.25× / 1.50× / 1.60×** |
| `[12288 × 2048]` | 1 | GB/s (GOPS) | **265.0** (942.4) | 151.6 (570.7) | 26.0 (136.0) | 158.2 (562.4) | 360.2 (677.9) | **1.65× / 1.68× / 1.39×** |
| `[12288 × 2048]` | 16 | GOPS | **1775.5** | 940.7 | 650.4 | 1059.6 | 1196.1 | **1.89× / 1.68× / 1.48×** |
| `[12288 × 2048]` | 512 | GOPS | **1701.6** | 1042.4 | 797.7 | 1139.0 | 1328.1 | **1.63× / 1.49× / 1.28×** |

---

## 6. Quantization Quality (`scripts/quant_q4t.py`)

Evaluated on 6 real BF16 MLP projection tensors from `Qwen3.5-0.8B` (`layers.0..1.{down,gate,up}_proj`) and synthetic heavy-tailed distributions:

| Dataset | `Q4_0` SQNR | `IQ4_NL` SQNR | **`Q4T` (Lloyd-Max)** | Gain vs `IQ4_NL` | **`Q4T` (imatrix wSQNR)** |
|---|---:|---:|---:|---:|---:|
| Real `Qwen3.5-0.8B` BF16 (avg of 6 tensors) | 21.197 dB | 21.745 dB | **21.975 dB** | **+0.230 dB** (+0.778 dB vs `Q4_0`) | **22.26 dB** (**+0.518 dB** vs `IQ4_NL`) |
| Synthetic Gaussian | 21.335 dB | 21.820 dB | **22.045 dB** | **+0.225 dB** | **22.35 dB** (+0.53 dB) |
| Synthetic Laplace | 19.430 dB | 20.642 dB | **21.087 dB** | **+0.446 dB** | **21.31 dB** (+0.67 dB) |
| Synthetic Student-t (df=3) | 18.004 dB | 19.547 dB | **20.634 dB** | **+1.087 dB** | **20.79 dB** (+1.17 dB) |
| Lossless `IQ4_NL → Q4T` conversion | — | — | **∞ dB** (`0.000e+00` max diff) | Exact | — |
| Lossless `IQ4_XS → Q4T` conversion | — | — | **73.73 dB** (`3.25e-4` rel) | FP16 scale rounding only | — |

---

## 7. End-to-End `Qwen4-35B-A3B` Integration & Benchmarks

`GGML_Q4T = 200` is wired end-to-end into `gwenedeg` (`src/internal.h`, `src/gguf.c`, `src/model.c`, `src/q4e_kern.h`, `src/q4e.h`) with a streaming multi-threaded C converter (`tools/convert_q4t.c`, `make convert-q4t`).

- **Bit-exactness on 35B MoE (`Qwen4-35B-A3B-Q4T`)**: `-m logits` across `-b 1`, `-b 7`, and `-b 64` is **100% bit-identical (`cmp == 0`, 0 ULPs across all 248,320 logits × 15 positions)**.
- **Zero load-time repack, 1× file RAM**: `UD-IQ4_XS` shard 1 converts `19.11 GiB → 19.12 GiB` in `109.3 s` (16T); `ISTA-DASLab IQ3_XXS` shard 1 converts `14.47 GiB → 19.79 GiB` in `136.1 s` (12T on `tripster-2`).
- **End-to-end `devbox3` Zen 4 AVX-512 (`OMP_NUM_THREADS=12`, `Qwen4-35B-A3B`, `-b 512`)**:

| Benchmark (`devbox3`, 12T) | `UD-IQ4_XS` (baseline) | **Native `Q4T` (0 ms repack)** | Speedup |
|---|---:|---:|---:|
| **`pp504` (prefill)** | `115.0 tok/s` | **`182.0 tok/s`** | **1.58× (+58.3%)** |
| **`pp2587` (prefill)** | `116.7 tok/s` | **`197.8 tok/s`** | **1.70× (+69.5%)** |
| **`tg16` (warm decode after pp2587)** | `20.3 tok/s` | **`24.0 tok/s`** | **1.18× (+18.2%)** |
| **`tg64` (decode)** | `10.1 tok/s` | **`10.7 tok/s`** | **1.06× (+5.9%)** |
| **`mtp64` (MTP `-D mtp -G 3`)** | `13.8 tok/s` | **`15.1 tok/s`** | **1.09× (+9.4%)** |
