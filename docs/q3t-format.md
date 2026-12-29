# Q3T: SIMD-Native Pre-Tiled 3-Bit Weight Format Specification

> **Status: experimental in v0.13.** The on-disk format is versioned (`Q3T-v1`, `GGML_Q3T = 201`) and may evolve before v1.1. Keep the source weights (`BF16` or `Q8_0`) and conversion recipe so files can be regenerated.

`Q3T` (3-bit Tiled) is the 3.50 bpw sibling of [`Q4T`](q4t-format.md) (`GGML_Q4T = 200`), engineered for **direct `mmap` streaming with zero load-time MoE repacking** on both **AVX-512 VNNI (+BW+VL)** and **AVX2 (+FMA+F16C)** CPUs.

It combines:
1. **Cache-line aligned `16×64` pre-tiled layout** (`448 bytes = 7 × 64B` cache lines, **3.50 bpw** — 22.2% smaller than `Q4T` and ~30% smaller than repacked `IQ4_XS`/`Q4_K`).
2. **Dual-LUT Ternary-Logic Unpacking** (`vpternlogd(..., 0xEA)` + `vpshufb`) exploiting the unused 4th index bit of `vpshufb` so one 2-bit high-bit pair serves two consecutive sub-chunks with **3 cache-line loads per 512 weights**, **zero mask registers**, and **zero horizontal reductions**.
3. **Per-tensor 8-entry signed `int8` Lloyd-Max codebook** (`lut[8]` in `[-127, 127]`) + per-32 IEEE-754 FP16 group scales fitted via multi-start least-squares search.
4. **100% 0-ULP bit-exact arithmetic** (`memcmp == 0`) across AVX-512 VNNI, AVX2+F16C, scalar, and all batch sizes (`nb = 1, 2, ..., 512+`).

See also the companion research paper in [`docs/papers/q3t-dual-lut-moe/`](papers/q3t-dual-lut-moe/).

---

## 1. Motivation

On 24–32 GiB CPU servers running sparse MoE models such as `Qwen4-35B-A3B` (32.21B routed MoE weights + 3.5B dense trunk + Engram PLE), 4-bit `Q4T` (4.50 bpw) still needs ~20.2 GiB for Shard 1 alone, and standard `IQ4_XS --repack` expands to ~19.9–23.6 GiB of anonymous RAM with a 12.3 s startup cost — causing swap thrashing when other services share the host. Standard 3-bit GGML formats (`Q3_K`, `IQ3_XXS`, `IQ3_S`) shrink file size but rely on complex 256-weight super-blocks that are slow unless repacked back into anonymous RAM.

`Q3T` solves both simultaneously: all 120 routed MoE tensors shrink to **13.1 GiB** directly `mmap`'d (0 ms MoE repack, zero anonymous MoE RAM), while the small dense trunk stays at high precision (`BF16`/`Q8_0`/`Q5_K`/`Q6_K`), cutting peak RSS by **40%** (`19.93 -> 11.89 GiB`) and running **1.14–1.50× faster** than 4-bit `Q4T` on speculative verify batches (`nb = 5..7`).

---

## 2. Binary Layout Specification

### 2.1 GGUF Tensor Type ID
- **Type enum**: `GGML_Q3T = 201` (`0xC9`).
- **Logical shape**:
  - 2D matrix `[K, M]` (`ne[0] = K`, `ne[1] = M`, `K % 64 == 0`): `64 + ceil(M/16) * (K/64) * 448` bytes.
  - 3D MoE tensor `[K, M, E]` (`ne[2] = E`): `E` contiguous self-contained 2D `Q3T` slices, each starting with its own 64-byte `Q3tHeader` on a 64-byte boundary.
- **GGUF alignment**: `tools/convert_q3t.c` sets `general.alignment >= 64`.

### 2.2 Tensor Header (`Q3tHeader`, 64 bytes, 64-byte aligned)

```c
typedef struct __attribute__((aligned(64))) {
    uint8_t  magic[4];      /* "Q3T\0" (0x51, 0x33, 0x54, 0x00) */
    uint16_t version;       /* 1 */
    uint16_t flags;         /* bit 0: 0 = default Lloyd-Max LUT, 1 = custom per-tensor LUT */
    uint32_t nrows;         /* logical M */
    uint32_t ncols;         /* logical K */
    int8_t   lut[8];        /* 8-entry signed int8 codebook, strictly in [-127, 127] */
    uint8_t  reserved[40];  /* zero-padded to 64 bytes (verified on load) */
} Q3tHeader;
```

- **Default codebook (`q3t_default_lut`)**: optimal 3-bit Gaussian Lloyd-Max centroids scaled to `[-127, +127]`:
  `{-127, -79, -45, -14, +14, +45, +79, +127}`.
- **LUT invariant**: every entry MUST satisfy `-127 <= lut[i] <= 127` (never `-128`), guaranteeing unsigned `[1..255]` after XOR `0x80` on AVX-512 VNNI and overflow-free `127 * 127 * 2 = 32258 <= 32767` in `vpmaddubsw` on AVX2.

### 2.3 Tile Layout (`Q3tTile`, 448 bytes = 7 cache lines)

Stored in row-major tile order `tile[mt * (K/64) + kt]`:

```c
typedef struct __attribute__((aligned(64))) {
    uint16_t d0[16];      /* CL 0,   0.. 31: FP16 scales for Group 0 (cols  0..31) */
    uint16_t d1[16];      /* CL 0,  32.. 63: FP16 scales for Group 1 (cols 32..63) */
    uint8_t  ql0[2][64];  /* CL 1-2, 64..191: Group 0 low  2 bits (p=0 cols 0..15, p=1 cols 16..31) */
    uint8_t  qh0[64];     /* CL 3,  192..255: Group 0 high 1 bit  (bit s = col 4*s+lane, s=0..7) */
    uint8_t  ql1[2][64];  /* CL 4-5,256..383: Group 1 low  2 bits (p=0 cols 32..47, p=1 cols 48..63) */
    uint8_t  qh1[64];     /* CL 6,  384..447: Group 1 high 1 bit  (bit s = col 32+4*s+lane, s=0..7) */
} Q3tTile;
```

For group `grp ∈ {0,1}`, row `rm ∈ [0,15]`, sub-chunk `s ∈ [0,7]`, and `lane ∈ [0,3]` (`col = grp*32 + 4*s + lane`, byte offset `pos = rm*4 + lane`):
- Low 2 bits: `(ql[s >> 2][pos] >> (2 * (s & 3))) & 0x03`
- High 1 bit: `(qh[pos] >> s) & 0x01`
- 3-bit codebook index: `q3 = lo2 | (hi1 << 2)`

---

## 3. Dual-LUT Ternary-Logic Unpacking & Lane-Aliased Verify Kernels

Because `vpshufb` indexes 16 entries (4 bits) while `Q3T` uses 8 entries (3 bits), the kernel expands `L[0..7]` into two complementary 16-byte tables:
- `lut_b2[16]` = `{L[0..7], L[0..7]}` — reads bit 2 as MSB, ignores bit 3.
- `lut_b3[16]` = `{L[0..3], L[0..3], L[4..7], L[4..7]}` — reads bit 3 as MSB, ignores bit 2.

Extracting a 2-bit pair from `qh` into bits `[3:2]` (`hp = (qh >> sh) & 0x0C`) serves two consecutive sub-chunks `s = 2k` and `s = 2k+1`:
```c
__m512i wa = _mm512_shuffle_epi8(lut_b2, _mm512_ternarylogic_epi32(raw_a, m03, hp, 0xEA));
__m512i wb = _mm512_shuffle_epi8(lut_b3, _mm512_ternarylogic_epi32(raw_b, m03, hp, 0xEA));
```
where `0xEA` computes `(A & B) | C` in one instruction.

For speculative verify passes (`nb = 2..7`), `Q3T` instantiates only two compile-time-unrolled kernels (`BN = 4` for `rem ∈ [2,4]` and `BN = 8` for `full 8` and `rem ∈ [5,7]`), aliasing unused lanes (`t >= bn`) to token 0's pointers so all 16 accumulators stay in ZMM registers with zero stack spills.

---

## 4. Converting Models (`tools/convert_q3t.c`)

Build the streaming multi-threaded converter:
```sh
make convert-q3t
```

### Recommended recipes

```sh
# 1. From BF16 source (recommended for publishing — zero double quantization):
#    Quantize 3D MoE experts to Q3T (3.50 bpw), quantize 2D BF16 trunk matmuls to Q8_0,
#    and keep blk.40 MTP draft / embeddings / norms / output.weight at full precision:
OMP_NUM_THREADS=16 build/convert_q3t --moe-only --trunk-q8 --keep-mtp \
  Qwen4-35B-A3B-BF16-00001-of-0000N.gguf Qwen4-35B-A3B-Q3T-v1-00001-of-00002.gguf

# 2. From BF16 source keeping the dense trunk in BF16 (native AVX-512 BF16):
OMP_NUM_THREADS=16 build/convert_q3t --moe-only --keep-mtp \
  Qwen4-35B-A3B-BF16-00001-of-0000N.gguf Qwen4-35B-A3B-Q3T-BF16-00001-of-00002.gguf

# 3. From Q8_0 source (preserves Q8_0 dense trunk + blk.40 MTP):
OMP_NUM_THREADS=16 build/convert_q3t --moe-all --keep-mtp \
  Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf Qwen4-35B-A3B-Q3T-v1-00001-of-00002.gguf

# 4. From UD-IQ4_XS source (converts 120 main MoE experts; keeps Q5_K/Q6_K/Q8_0 + blk.40):
OMP_NUM_THREADS=16 build/convert_q3t --moe-only \
  Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf Qwen4-35B-A3B-Q3T-00001-of-00002.gguf
```

All flags:
- `--moe-only` *(default)*: converts 3D MoE tensors (`<= 4-bit` or `BF16`/`F16`/`F32`), keeping `Q5_K`/`Q6_K`/`Q8_0` untouched.
- `--moe-all`: converts all 3D MoE tensors (including `Q5_K`/`Q8_0`).
- `--all`: converts all 2D/3D matmul tensors (excluding embeddings and `output.weight`).
- `--keep-mtp`: keeps `blk.40.*` (MTP draft block) verbatim.
- `--trunk-q8`: quantizes 2D `BF16`/`F16`/`F32` dense trunk matmuls (excluding routers, `ple_*`, conv, norms, embeddings, `output.weight`) to `Q8_0`.
- `--no-lloyd`: uses the fixed Gaussian Lloyd-Max LUT instead of per-tensor 20-iteration k-means fitting.

---

## 5. Verification & Benchmarks

```sh
make q3t-test   # 0-ULP bit-exactness across AVX-512 VNNI, AVX2+F16C, scalar, nb=1..120
make q3t-bench  # 64 cold MoE experts [512x2048] Q3T vs Q4T microbenchmark
```

On 16-vCPU AMD EPYC Genoa (Zen 4, AVX-512 VNNI, 30 GiB host):
- **Cross-ISA parity hash (`[64×512], nb=64`):** `0x357d69fb53d9dc56` (identical on AVX-512 VNNI, AVX2+F16C, scalar).
- **64 cold MoE experts `[512×2048]` (`29.4 MB` Q3T vs `37.8 MB` Q4T):**
  - `nb=1`: **873.7** vs 845.7 GOPS (**1.03×**)
  - `nb=5` (MTP-G4): **1,509.0** vs 1,319.5 GOPS (**1.14×**)
  - `nb=7` (MTP-G6): **2,242.1** vs 1,490.4 GOPS (**1.50×**)
  - `nb=16`: **3,006.9** vs 2,745.5 GOPS (**1.10×**)
  - `nb=64`: **3,761.4** vs 3,596.8 GOPS (**1.05×**)
- **Live `Qwen4-35B-A3B` (`Q3T --repack` dense trunk only vs `UD-IQ4_XS --repack`):**
  - Load time: **3.4 s** vs 12.3 s (**3.6× faster**; **0.8 s** with `Q3T mmap` / 0 ms repack)
  - Peak RSS: **11.89 GiB** vs 19.93 GiB (**−40.3%**, zero swap)
  - `PP580`: **564.4 tok/s** | `MTP-G4 Code`: **49.7 tok/s** | 40-layer `nb=5`: **46.33 ms** | **100% 0-ULP `plain == MTP`**
