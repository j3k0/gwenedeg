# Changelog

Behaviour changes and performance, per release. A release is a git tag; the numbers a page or a README quotes are the
ones of the release they name. Each entry lists what changed **and what moved in the published figures**, so the site
and the README can be updated without re-measuring anything.

Numbers live in [README.md](README.md#headline-numbers) (current, one set) and [BENCHMARKS.md](BENCHMARKS.md) (every
table, labelled with its release). Measurements and setups behind a figure are linked from each.

## v0.13 — 2026-12-29

New **`Q3T` (`GGML_Q3T = 201`)** 3.50-bpw SIMD-native Dual-LUT ternary-offset 3-bit MoE weight format (**−40% RSS**,
**0.8–3.4 s** load, **1.14–1.50×** faster than `Q4T` in speculative verify), **adaptive probability-mass MoE pruning**
(`--moe-mass` / `--moe-min-k` / `--moe-k`), **single-pass AVX-512 VNNI speculative-verify kernels** (`nb=5..7`),
**disk-backed `--repack-cache`**, **Mistral 5 AVX-512 VNNI/BF16 kernels**, and two new single-advancement research
papers (`Paper 4` and `Paper 5`).

- **`Q3T` (`GGML_Q3T = 201`) 3.50-bpw Dual-LUT SIMD-native MoE format (`207f775`, `src/q3t_kern.h`, `tools/convert_q3t.c`, `docs/q3t-format.md`):**
  - 448-byte (`7 × 64B` cache-line-aligned) `[8×128]` super-tile: `2×` FP16 row scales (`32 B`) + `4×` 2-bit-packed
    sub-block scales (`32 B`) + `128 B` 1-bit high-bit mask (`hbits`) + `256 B` 2-bit low-bit quads (`lbits`).
  - Dual-LUT AVX-512 VNNI (`vpternlogd(0xEA)` + `vpshufb` + `vpdpbusd`), AVX2+F16C, and scalar reference kernels with
    0-ULP bit-exact parity (`0x357d69fb53d9dc56`). Compile-time unrolled `BN=4` / `BN=8` lane-aliased verify kernels
    eliminate ZMM spills (`+41.5%` at `nb=5`, `+61.1%` at `nb=7`), outperforming `Q4T` at every batch size on Zen 4
    (`nb=1`: `874` vs `843` GOPS; `nb=5`: `1,509` vs `1,329` GOPS [1.14×]; `nb=7`: `2,242` vs `1,499` GOPS [1.50×];
    `nb=16`: `3,007` GOPS; `nb=64`: `3,761` GOPS).
  - Offline converter `tools/convert_q3t.c` (`make convert-q3t`) supporting `BF16`, `F16`, `F32`, `Q8_0`, and all
    standard GGML 3–6 bit formats, with `--moe-only`, `--trunk-q8` (quantizes 2D BF16/F16/F32 dense trunk projections to
    `Q8_0`), `--keep-mtp` (keeps `blk.40` full-precision), and multi-threaded MSE-optimal scale search.
  - Added `qwen4-35b-a3b-q3t` Docker auto-download shortcut (`scripts/docker-entrypoint.sh`, sharing Shard 2 Engram
    with `qwen4-35b-a3b-q4t`) and full format docs (`docs/q3t-format.md`, `docs/hf-q4t-model-card.md`).
  - **Measured on Zen 4 AVX-512 VNNI (`devbox3`, 16-vCPU Genoa VM, `Qwen4-35B-A3B` converted to `Q3T`, `-k q8-dot`, 100% 0-ULP `plain == MTP`):**
    - `Q3T --repack` (dense trunk only): **3.4 s** load, **11.89 GiB** RSS (**−40.3%** vs `19.93 GiB` `IQ4_XS --repack`),
      **564.4 tok/s** `PP580`, **49.7 tok/s** `MTP-G4` (40-layer `nb=5` forward: **46.33 ms**).
    - `Q3T mmap` (zero-repack): **0.8 s** load, **11.31 GiB** RSS, **42.5 tok/s** `MTP-G4`.
- **Adaptive probability-mass MoE pruning & lock-free sync / page-cache fixes (`207f775`, `src/q4e.h`, `src/model.c`, `src/main.c`):**
  - Added `--moe-mass M` (nucleus probability-mass truncation per token), `--moe-min-k K` (floor), and `--moe-k K`
    (static cap) for Qwen4's 256-expert top-8 MoE. On WikiText-2 / reasoning text, `--moe-mass 0.88` achieves **−0.05% ΔPPL**
    (`KL=0.0496`) vs static `--moe-k 6` (`+4.50% ΔPPL`, `KL=0.1303`) and `--moe-k 4` (`+33.83% ΔPPL`).
  - Replaced mutable `Sc->exp_off[E]` / `Sc->topk_id[]` reads in `PH_BEGIN` with immutable per-application
    `Sc->layer_n_grp[a_idx]` and `Sc->layer_k_eff[a_idx]`, fixing a lagging-thread work-stealing race/deadlock under
    variable expert counts (verified 10/10 deterministic).
  - Removed a redundant whole-file `drop_cached(fd, map, map, 0)` call in `src/model.c` that evicted directly-`mmap`'d
    `Q3T`/`Q4T` expert weights back to SSD after dense-trunk `--repack`.
- **AVX-512 VNNI `q4e` verify & prequant speedups (`04b2230`, `src/q4e.h`, `src/q4e_kern.h`):**
  - Single-pass `nb=5..7` AVX-512 VNNI kernels for `IQ4_XS` / `Q8_0` / `Q4T` (`acc[5..7][4]`, removing split-pass overhead
    during MTP speculative verification), 2-accumulator `nb=1` decode, L2-aware `TB=64/512` tiling, and zero-barrier
    `wso` / `wo` / `hc_head` / `blk.40` prequant fusions.
  - Fixed `nb>=16` K-tiled FP32 router parity to match single-token decode within 0–1 ULP.
- **Disk-backed `--repack-cache` (`1bc1d45`, `src/model.c`, `src/main.c`):**
  - Added `--repack-cache <dir>` to cache `--repack` weight panels as `mmap`'d files on disk for instant cold restarts
    with zero repack latency, and fixed `mtp_disk` file existence check.
- **Mistral 5 (`nemochonk`) AVX-512 VNNI/BF16 kernels (`d13ef07`, `src/m5.h`, `src/q4e_kern.h`, `src/q4e_repack.h`):**
  - Added native AVX-512 `4×6` BF16 GEMM, 12-column `MXFP4` VNNI kernel, and 16-wide AVX-512 DSA indexer, MQA, and
    Gated DeltaProduct kernels.
- **Research papers & benchmark cards (`1e2298b`, `99f4834`, `5bf1863`, `8929f04`, `207f775`):**
  - Added `Paper 4` (`docs/papers/bf16-panel-blis-avx2`) and `Paper 5` (`docs/papers/q3t-dual-lut-moe`), both with
    zero-dependency VectorPDF figure generators (`gen_figures.py`).
  - Refreshed `docs/img/` overview and benchmark cards to lead with MTP decode speed and explicitly label Zen 4 vs 2019 Zen 2 hosts.
- **Verified:** `make gwenedeg`, `make generic`, `make portable` (all 4 ISA tiers `v2`/`v3`/`v4-vnni`/`v4-bf16`, 0 warnings),
  `make convert-q3t` (0 warnings + synthetic BF16 → Q3T / `--trunk-q8` / `--keep-mtp` roundtrip), `make q3t-test`,
  `make q4t-test`, `make q4e-simd-test`, `make mxfp4-test`, `make m5-synth-test`, and `sh -n scripts/docker-entrypoint.sh`.

## v0.12 — 2026-12-27

Major **Mistral 5 (`nemochonk`, `NemoChonk-Nano-95B-A7B-Preview` `MXFP4`)** Zen 2 / AVX2 optimization breakthrough
(**+64%** prefill across 4K–16K, **+23%** exact MTP decode), a critical **Qwen4 (`q4e`) cross-layer phase-sync
deadlock fix** under memory pressure, and three focused single-advancement research papers under `docs/papers/`.

- **Mistral 5 (`nemochonk`) Zen 2 / AVX2 breakthroughs (`b3518a2`, `src/m5.h`, `src/q4e_kern.h`, `src/q4e_repack.h`, `src/model.c`, `tests/kernels/q4e_simd_test.c`):**
  - Lossless `BF16` 16-row panel `--repack` (`Q4E_RP_BF16_ON`) and shared pre-packed BLIS `X` GEMM (`q4e_rp256_bf16_xp`,
    `q4e_k_blis_6x16_avx2_xp`) with 0-ULP bit-exact parity across `nb=1..2048`.
  - AVX2 Gated DeltaProduct conv + minimax SiLU and decay hoisting (`gdp_c`, `gdp_r`).
  - `MXFP4` AVX2 `3→2` `vpmaddwd` fusion, token-chunked MoE dispatch with immutable per-layer task counts, and
    register-fused AVX2 scatter-norm.
  - $O(n)$ signed-float radix histogram + bitset top-K DSA Lightning Indexer, 4-key batched AVX2 scoring, and
    chunk-deduplicated FP32 MQA (`m5_att_slice_cached`, guarded to AVX2+FMA non-generic builds for 0-ULP generic parity).
  - **Measured on Zen 2 AVX2 (`dexez-slave4`, 32C EPYC 7502P, `NemoChonk-Nano-95B-A7B-Preview-MXFP4`, `--repack -b 512`, F16 KV, 100% byte-exact `plain == MTP`):**
    - `PP4164`: `107.8` → **176.6 tok/s** (**+63.8%**).
    - `PP16384`: `104.5` → **171.0 tok/s** (**+63.6%**).
    - `TG128 MTP` (`32T-phys`, `--mtp-vocab 32768`): `16.3` → **19.7–20.1 tok/s** (**+21–23%**).
- **Qwen4 (`q4e`) cross-layer phase-sync deadlock fix (`2034bde`, `src/q4e.h`, `src/forward.c`):**
  - Replaced shared `Q4eScratch` scalars (`qsa_n_uniq`, `qsa_pool_mode`, `n_act_exp`) with immutable per-application
    arrays (`layer_qsa_n_uniq[a_idx]`, `layer_qsa_pool_mode[a_idx]`, `layer_n_act_exp[a_idx]`), eliminating a rare
    deadlock where a worker preempted under swap pressure woke up in layer `l` after fast threads overwrote shared
    scalars in layer `l+1`.
  - Pre-allocated dynamic QSA scratch buffers (`qsa_sc`, `qsa_pk4`, `qsa_tile_map`, `qsa_tile_list`) serially in
    `q4e_prepare_qsa_bufs()` before `rq_parallel`, and fixed `GWENEDEG_Q4E_DBG=1` thread branch symmetry.
- **Focused research papers (`482ec54`, `docs/papers/`):**
  - Published three single-advancement papers (replacing `docs/papers/v0.9/`):
    `zero-copy-ssm-rollback`, `avx2-deferred-widening`, and `page-coalesced-sparse-attention`.
- **Verified:** `make gwenedeg`, `make generic`, `make portable` (all 4 ISA tiers `v2`/`v3`/`v4-vnni`/`v4-bf16`, 0 warnings),
  `make q4e-simd-test` (21/21 + 11/11 AVX-512 VNNI; 21/21 + 11/11 + BF16/rp AVX2), `make mxfp4-test`,
  `make m5-synth-test`, `make api-test`, and `make meta-test` (19/19).

## v0.11 — 2026-12-26

Three rounds of **Qwen4-35B-A3B (`qwen4exp`)** microarchitectural optimization targeting **AVX-512 VNNI / BF16 (Zen 4)**
with cross-cutting gains on **AVX2 (Zen 2)**: **+34–36%** 8K QSA prefill (`~505 → 687–695 tok/s`), **+45%** 8K MTP
decode (`36.2 → 52.4 tok/s`), **2.02×** `ik_llama.cpp` on 12T Zen 4 `pp504`, and **+12.7%** Zen 2 Q8_0 QSA prefill
(`198.7 → 223.9 tok/s` bit-exact, **250.7 tok/s** at 10K with `--fast-act`), all while preserving 100% exact
`plain == MTP` parity across `q8-dot` and `f16` KV caches.

- **Round 1 — Balanced scheduling, L2-resident fused HC, pool-cached BF16 QSA & zero-spill VNNI (`c8573c0`, `src/q4e.h`, `src/q4e_kern.h`, `src/q4e_repack.h`):**
  - Balanced MoE, QSA, and MTP parallel phases across cores and deferred HC combine.
  - L2-resident fused hyper-connection prefill (`BS=8`) keeping `lx + lqx` inside Zen 4's 1 MiB L2 per core.
  - Pool-cached BF16 `kpool=4` QSA + Split-K and BF16 QSA indexer.
  - Zero-spill `acc[8][16]` AVX-512 VNNI tiled kernels across repacked weight formats.
- **Round 2 — L1d DeltaNet, linear-stream QSA/indexer, O(n) radix top-k & fused phases (`5a3c6c4`, `src/q4e.h`):**
  - L1d-resident stripe-outer DeltaNet recurrence (`S_loc[128][32]`, `nb >= 16`) with factored `vdec` / `vdec_nx` across
    `nb==1`, `nb=2..15`, `stripe32`, and `q4e_rb_replay_worker` (preserving 0-ULP speculative rollback parity).
  - 2-pool linear-stream AVX-512 BF16 QSA QK (`q4e_qsa_prep_qp4` + `q4e_qsa_bf16_block16_lin`) and 4-pool linear-stream
    BF16 QSA indexer (`q4e_qsa_pack_pk4` + `q4e_qsa_score_batch4_pk4`) with 4-way SIMD transpose-reduce (`q4e_qsa_red4_relu`).
  - O(n) 11-bit radix histogram + bitset top-K (`q4e_qsa_select_topk`), fused `L->idx_k` and `L->idx_q` into `qsa_qkv`,
    parallel activation prequantization (`nb >= 2`), and fused L1d-resident `moe_dn + scatter` (`nb = 2..4`).
- **Round 3 — Unified 4 KB-page QSA KV cache, L1d K-tiled router GEMM & 8-slot fused scatter (`cf273d5`, `src/q4e.h`):**
  - Replaced separate `qsa_k_bf16` / `qsa_v_bf16` buffers with a unified interleaved 4 KB-page-contiguous `[K_pool, V_pool]`
    BF16 cache (`qsa_kv_bf16`), added `pool_nx` software prefetching inside `q4e_qsa_bf16_block16_lin`, and hoisted
    `if (!any_resc)` outside the `d` loop (`qsa_att` `-17%`, `~305 → 247–262 ms` per 2048-tok sparse chunk).
  - L1d K-tiled (`d0 += 256`) FP32 router GEMM with 4-way vectorized `Q4E_RT_ADD4` + AVX-512 branchless top-K (`rt+pk`
    `-18%`, `~195 → 153–165 ms`, leaving `nb < 6` on the exact full-`D` path for 0-ULP decode/verify parity).
  - 8-slot register-fused AVX-512 MoE scatter with prefetching (`scat` `-19%`, `~62 → 48–52 ms`).
- **Measured on Zen 4 AVX-512 VNNI (`devbox3`, 16-vCPU Genoa VM, 30 GiB RAM, `Qwen4-35B-A3B-UD-IQ4_XS`, `--repack -k q8-dot`):**
  - `12T` head-to-head vs `v0.9` (`437.8 / 492.2 / 41.2`) and `ik_llama.cpp` (`236.3 / 370.1 / 35.7`):
    - `pp504`: `437.8` → **478.0 tok/s** (**+9.2%**, **2.02×** `ik_llama.cpp`; **536.9 tok/s** @ 14T, **546.7 tok/s** @ 16T).
    - `pp2587` QSA: `492.2` → **504.3 tok/s** (`-b 512`) / `497.4` → **549.1 tok/s** (`-b 2048`, **+10.4%**).
    - `tg128` plain: **41.3 tok/s** (12T) / **47.2–48.6 tok/s** (16T @ 8K ctx, up from `~31 tok/s` pre-v0.11).
    - `tg128` 128K MTP (`-G 3 --tau 0.5 --mtp-vocab 16384`): **53.4 tok/s** (12T, 56.2% acc).
  - `16T` long-context QSA (`-b 2048`): `pp5768` **677.4 tok/s** (vs `564.0` on `pp4800`, **+20.1%**); `pp8286` **687.3–694.9 tok/s**
    plain (`~505` baseline, **+36%**) / **662.6 tok/s** MTP (`493.5` baseline, **+34%**); 8K MTP decode **51.3–52.4 tok/s**
    (`36.2` baseline, **+45%**).
- **Measured on Zen 2 AVX2 (`dexez-slave4`, 32C EPYC 7502P, `Qwen4-35B-A3B Q8_0`, 32T, `--repack -k q8-dot`):**
  - `2,589 tok` QSA (`-b 2048`): `198.7` → **223.9 tok/s** bit-exact (**+12.7%**), `220.9` → **235.1 tok/s** `--fast-act`,
    **18.1 tok/s** plain decode / **20.6 tok/s** MTP decode.
  - `10,005 tok` QSA (`-b 2048`): **218.9 tok/s** bit-exact / **250.7 tok/s** `--fast-act`, **17.6–18.1 tok/s** plain /
    **20.1 tok/s** MTP decode.
- **Verified:** `make gwenedeg`, `make gwenedeg-generic`, `make portable` (all 4 ISA tiers, 0 warnings),
  `make q4e-simd-test` (21/21 + 11/11 on AVX-512 VNNI & AVX2 INT8), `make mxfp4-test`, `make m5-synth-test`,
  `make api-test`, `make meta-test`, and 100% exact `plain == MTP` parity on both Zen 4 (`q8-dot` & `f16`) and Zen 2 (`Q8_0`).

## v0.10 — 2026-12-22

Full **Mistral 5 (`nemochonk`, `NemoChonk-Nano-95B-A7B-Preview`)** architecture support with native **MXFP4**,
**Tekken** tokenization, embedded/standalone **MTP** speculative decoding, and **2× Zen 2 / AVX2** prefill &
long-context speedups, plus the **AVX2 / Zen 2 Qwen4** kernel overhaul and exact Leviathan stochastic speculative
sampling (`--spec-sample`).

- **Mistral 5 (`nemochonk`) architecture, MXFP4 & 2× AVX2/Zen 2 optimizations (`src/m5.h`, `src/m5_model.h`, `src/chat_m5.c`, `src/q4e_kern.h`, `src/q4e_repack.h`, `src/q4e.h`, `src/model.c`, `src/tokenizer.c`):**
  - Full architecture support: 3-stream wide residuals (`hc_*`), NoPE Sparse MQA (`KV=1`) + DSA Lightning Indexer
    (2,048-token sparse attention), Gated DeltaProduct (`P=3` Householder recurrence), Shortcut Latent MoE with native
    `MXFP4` (`GGML_MXFP4 = 39`, tiled `--repack`) experts and `BF16` backbone, Tekken (`num3`) tokenizer, Mistral 5
    chat / tool-calling / thinking (`-e max`) template, and embedded/standalone MTP (`-D mtp`).
  - **Shared-KV MQA & F16C KV dequant:** dequantizes `KV=1` once across all `H=16` query heads with contiguous-run
    coalescing + F16C SIMD and deterministic 32-split Split-K for `nb <= 8` (`0-ULP` identical `nb=1` vs `nb=2..8`),
    cutting `att_mqa` 11× in prefill (`2,900 → 254 ms`) and 15× in 4K decode (`25 → 1.6 ms`).
  - **Parallel F16C DSA Lightning Indexer:** 4-head unrolled key scoring, 64-key block parallelism for decode, and
    4-query key reuse for prefill (`att_idx` 2.6× faster in decode, 1.6× in prefill).
  - **BLIS `6×16` outer-product AVX2 GEMM (`BF16` & `F32`):** `MC=64 / NC=48 / KC=256` kernel (`1.43 TFLOP/s` on Zen 2),
    un-shadowing `q4e_k_dispatch` before `q4e_mat_bf16` and adding an `F32` fast path for MoE routers.
  - **Zero-spill AVX2 repacked MXFP4 & vectorized clamped ReLU²:** compile-time `BN` specialization (`1..4`) + exact
    INT16 fusion (`8 → 3 vpmaddwd`/block, `-31%` on `moe_up + moe_dn`), plus 1-ULP AVX2/AVX-512 SIMD `tanh` with
    `x <= 0` fast skip (`-200 ms` on `moe_up`).
  - **Fused L1D-local wide-residual write & fine-grained GDP recurrence:** removes 76 serial cross-CCX epilogues per
    forward pass (cutting `nb=4` `gdp_o` `14.1 → 3.2 ms` and `moe_o` `20.0 → 8.4 ms`), fuses 3-pass Householder updates
    across `h * 8 = 192` tasks, reduces MoE pre-quant rows 7×, and adds opt-in `GWENEDEG_M5_PROF`.
  - **Measured on Zen 2 (`dexez-slave4`, 32C/64T EPYC 7502P, `NemoChonk-Nano-95B-A7B-Preview-MXFP4`, `--repack -b 512`, F16 KV, byte-identical across plain/MTP):**
    - Prefill flat across 1K–32K: `PP1024` **111.6–112.8 tok/s** (1.70×), `PP2048` **110.6–111.3 tok/s** (1.84×),
      `PP4096` **109.53 tok/s** (1.94×), `PP8192` **105.42 tok/s** (1.96×), `PP16384` **104.54 tok/s** (2.01×),
      `PP32768` **103.04 tok/s** (2.06×, `656.7 s → 318.0 s`).
    - Decode: `TG128` **9.0 tok/s** plain / **16.2–16.9 tok/s** MTP (`-D mtp -G 3`); `TG32 @ 4K ctx` **8.6 tok/s** plain
      (1.25×) / **15.6 tok/s** MTP.
- **AVX2 / Zen 2 Qwen4 kernel overhaul (`0f276b5`, `39ff8be`, `38788aa`, `2c4751c`):**
  - Deferred `vpmaddwd`, zero-spill `Q8_0` / repacked / `Q4T` AVX2 kernels, `ATT256` multi-query attention, opt-in
    `--fast-act` 6-bit activation quantization (`M=2`) for `IQ4_XS` / `Q8_0` / `Q4T`, and refreshed `bench/benchmarks.json`.
- **Speculative decoding & AVX-512 repacker (`f1e1be7`, `b0a1864`):**
  - Exact Leviathan stochastic speculative sampling (`--spec-sample`) for non-greedy temperatures (`-t > 0`).
  - `NC=8` AVX-512 `Q8_0` repacker + L1 skew optimization.
- **Technical paper (`abfa247`):** added LaTeX sources and vector figure generator for the v0.9 Qwen4 CPU inference
  paper under `docs/papers/v0.9/`.
- **Verified:** `make gwenedeg`, `make gwenedeg-generic`, `make portable` (all 4 ISA tiers, 0 warnings),
  `make q4e-simd-test`, `make mxfp4-test`, `make m5-synth-test`, `make api-test`, `make meta-test`, and live
  byte-identical `NemoChonk-Nano-95B` parity on `dexez-slave4`.

## v0.9 — 2026-12-17

Major Qwen4-35B-A3B (`qwen4exp`) optimization release across both **AVX-512 VNNI+BF16** and **AVX2+FMA**, plus
dashboard streaming scroll and Model/Client telemetry improvements. On Zen 4 AVX-512 (`devbox3`, 12T, `UD-IQ4_XS`),
Gwenedeg now beats `ik_llama.cpp` on **every** column — short prefill, long-context QSA sparse prefill (`2×` faster
than `v0.6`), plain decode, and 128K MTP speculative decode — while remaining 100% bit-exact (`-b 1 == -b 512 == -b 2048`
and `plain == MTP`).

- **Qwen4-35B-A3B AVX-512 & AVX2 kernel, MTP, QSA, and MoE prefill optimizations (`src/q4e.h`, `src/q4e_repack.h`, `src/spec.c`, `src/forward.c`, `src/model.c`, `src/internal.h`):**
  - **MTP drafting & zero-copy SSM rollback:** repacked `blk.40` (`mtp_layer`, `mtp_eh_proj`, `mtp_hc_head`) in
    `q4e_repack_all()`; replaced `(nd-1) × 62.9 MiB` verify SSM checkpoint writes with a single `S(P+1)` snapshot +
    lightweight DeltaNet input replay (`q4e_rb_*` on both AVX-512 and AVX2) + `MADV_POPULATE_WRITE` pre-faulting +
    zero-copy pointer-swap rollback on `q4e`; vectorized `rq_spec_pick()` on both AVX-512 and AVX2 to skip
    `RQ_LOGIT_OFF` / underflowing (`< max - 88`) logits (~1.2–1.7 ms/step draft latency with `--mtp-vocab 16384`).
  - **Chunk-cached Sparse QSA Attention (AVX-512 BF16 & AVX2/VNNI FP32):** deduplicates touched `ATT_T = 16` KV tiles
    once per chunk across threads (`q4e_qsa_bf16_block16` using `vdpbf16ps` on AVX-512 BF16; quarter-contiguous FP32
    tile cache + 8-chunk Split-K `q4e_qsa_f32_avx2_pair4` on AVX2 & AVX-512 VNNI), eliminating ~95% of redundant KV
    dequantization at long context (`pos >= 2048`) while keeping `plain == MTP` bit-exact (and `-b 1 == -b 2048`
    0-ULP bit-exact on AVX2; `mean_KL = 3.45e-05` and 100/100 top-1 vs FP32 on AVX-512 BF16).
  - **256-expert MoE prefill scaling (`-b 2048`):** raised `RQ_BATCH_MAX` from `512` to `2048` (`RQ_BATCH_DEFAULT 512`),
    raising per-expert batch size 4× (`16 → 64` tokens/expert) to cut 17.5 GiB MoE weight DRAM streaming on long
    prompts; added L1d-tiled AVX-512 `Q8_0` (`G_BLK = 40`, `T_BLK = 48`, `NC = 12`).
  - **DeltaNet, hyper-connections & barrier fusion:** no-spill L1-tiled 1-pass `pred_carry` DeltaNet on both AVX-512
    and AVX2 (read-only Pass 1 + fused Pass 2/Pass 1 even during MTP verify checkpoints); fused `hc_up + hc_mix`,
    `dn_qkv + dn_z + dn_ba`, `wq + wk + wv`, `moe_qx` gather epilogue, `hc_lo` prequant epilogue, and `sh_h` prequant
    piggyback (~190 fewer barriers/pass); L2-tiled router GEMM + vectorized `q4e_expf_v16`/`q4e_expf_v8` softmax,
    AVX-512/AVX2 `q4e_mat_bf16`, parallel NVMe Engram reads (`nb <= 8`), and dense attention via `attention_part()`.
- **Zen 4 AVX-512 (`devbox3`, 16-vCPU Genoa, 30 GiB RAM, `UD-IQ4_XS`, `--repack -k q8-dot`, 128K context):**
  - `12T` head-to-head vs `v0.6` (`305.8 / 246.0 / 34.2 / 34.2`) and `ik_llama.cpp` (`236.3 / 370.1 / 35.7 / —`):
    - `pp504`: `305.8` → **437.8 tok/s** (**+43%**, **1.85×** `ik_llama.cpp`; **481.5 tok/s** @ 14T).
    - `pp2400` QSA: `246.0` → **492.2 tok/s** (`-b 512`) / **497.4 tok/s** (`-b 2048`, **2.02×** `v0.6`, **1.34×** `ik_llama.cpp`; **564.0 tok/s** @ 16T `-b 2048` on `pp4800`).
    - `tg128` plain: `34.2` → **41.2 tok/s** (**+20%**, **1.15×** `ik_llama.cpp`).
    - `tg128` 128K MTP (`-G 3 --tau 0.5 --mtp-vocab 16384`): `34.2` → **55.0 tok/s** (**+61%**; **64.0 tok/s** @ 14T, 78.9% accept).
  - Same-box AVX2-only (`gwenedeg-v3`, `12T`): **184.8 tok/s** `pp504`, **174.9 tok/s** `pp2400` QSA (`-b 2048`), **27.7 → 37.2 tok/s** `tg128` plain/MTP (**45.3 tok/s** MTP on C coding chat).
- **Dashboard & telemetry (`9c1009f`, `src/ui.html`, `meta/gwenedeg_meta/`, `src/serve.c`, `src/http.c`, `src/engine.c`):**
  - Fixed chat playground scroll-lock during live streaming refreshes by updating the active assistant message node in place instead of rebuilding the DOM on every token.
  - Added `model`, `client` (detected harness/requester such as `Claude Code`, `OpenCode`, `Playground`, `User-Agent`), and `peer` (honoring `X-Forwarded-For`) to `Recent Completions` and `Active Requests` in both `gwenedeg serve` and `gwenedeg-meta`, preserving history across model switches.
- **Verified:** `make gwenedeg`, `make portable` (all 4 ISA tiers, 0 warnings), `make q4e-simd-test` (`21/21 + 11/11` bit-exact on both AVX-512 VNNI and AVX2 INT8), `make meta-test` (`19/19`), byte-for-byte `-b 1 == -b 512 == -b 2048` and `plain == MTP3` across dense & QSA on both AVX-512 and AVX2.

## v0.8 — 2026-12-15

Built-in zero-dependency web dashboard, live in-flight request progress telemetry, and native Anthropic Messages API
for direct Claude Code usage.

- **Built-in single-file web dashboard & chat playground (`GET /`, `src/ui.html`, `src/ui_html.h`, `meta/gwenedeg_meta/ui.html`):**
  - Embedded offline HTML/CSS/JS UI (~65 KB, zero external assets or build toolchain) served by both `gwenedeg serve`
    and `gwenedeg-meta`.
  - Live KPI strip (decode `tok/s` with SVG sparkline, prefill `tok/s` + prefix cache hit %, MTP accept %, RSS / KV
    admission bar), collapsible `<think>` reasoning blocks, per-message `pp / tg / cache % / MTP %` badges, default
    Gwenedeg-aware system prompt, and copy-paste **Connect** snippets (Claude Code, OpenCode, Pi, Aider, LiteLLM,
    Open WebUI/Cline, cURL, Python).
  - Unauthenticated static shell at `/` with Bearer token prompt (`sessionStorage`) when `GWENEDEG_API_KEY` /
    `GWENEDEG_META_API_KEY` is configured; `/status` remains authenticated.
- **Live `/status` & in-flight `active_jobs` telemetry (`src/serve.h`, `src/engine.c`, `src/serve.c`, `meta/gwenedeg_meta/`):**
  - Lock-safe `engine_jobs()` snapshot published between forward passes: live prefill progress (`prefill_done` /
    `prefill_total`, `%`, `prefill_tps`, `eta_s`, `prompt_cached`), live decode progress (`gen_done` / `gen_max`,
    `decode_tps`, `mtp_accept_pct`), and queued/paused states.
  - `GET /status` (also `/v1/status`) exposes ISA tier, threads, model metadata, process RSS & host available RAM,
    rolling throughput & MTP counters, a 12-entry recent completions ring buffer, and `active_jobs`. `gwenedeg-meta`
    merges supervisor state, configured model roster, and active backend `/status`.
- **Native Anthropic Messages API (`POST /v1/messages`, `POST /v1/messages/count_tokens`, `x-api-key` auth):**
  - Direct zero-proxy **Claude Code** support via `ANTHROPIC_BASE_URL=... claude`: supports `system` (top-level and
    in-message), streaming SSE (`message_start`, `ping`, `thinking_delta` + `signature_delta`, `text_delta`, `tool_use` +
    `input_json_delta`, `message_delta`, `message_stop`), non-streaming JSON, `thinking` (`enabled` / `adaptive` /
    `disabled` + `budget_tokens`), `tools` / `tool_use` / `tool_result` multi-turn conversations, `cache_read_input_tokens`,
    and Anthropic-format overflow errors (`prompt is too long: N tokens > M maximum`).
  - `gwenedeg-meta` forwards `/v1/messages` and `/v1/messages/count_tokens` with `x-api-key` / Bearer auth and keeps
    Claude Code helper requests (`claude-haiku-*`, etc.) on the active or default model without unwanted model swaps.
- **Verified:** `tests/server_test.py` (71/71 passed), multi-turn Anthropic tool-use + prefix-cache smoke on
  `Qwen3.5-0.8B`, `meta/tests` (18/18 passed), and `make portable` (all 4 ISA tiers).

## v0.7 — 2026-12-13

AVX2 long-context `Q8_0` & Qwen4 (`qwen4exp`) optimization release. On Haswell AVX2 (`tripster-2`), Gwenedeg now
beats `ik_llama.cpp` across prefill, QSA prefill, and decode (`Q8_0`, `Q4T-v1`, native `Q4T`, and `IQ3_XXS`), while
keeping `Q8_0` prefill and decode flat from 512 to 32K context.

- **AVX2 long-context `Q8_0` & Qwen4 (`qwen4exp`) prefill/decode optimization (`dbc0766`, `4490c19`):**
  - **Sparse QSA & long-context attention (`src/forward.c`, `src/q4e.h`):** skip redundant full-history KV dequantization
    during sparse QSA (64× less KV work at long context), add shared-KV prefill and Split-K decode across threads, and
    vectorize 8-key online softmax on AVX2.
  - **AVX2 `Q8_0` tiled GEMM/GEMV & `IQ4_XS` (`src/q4e_repack.h`, `src/q4e_kern.h`, `src/model.c`):** single-pass 16-row
    AVX2 `Q8_0` `b1` decode kernel, wider prefill blocking, `lm_head` repacking, and hoisted `lut_abs` in
    `q4e_rp256_iq4xs_half` (tested single-pass 16-row `b1` on LUT-based 3–4 bit quants and kept only the non-regressing
    hoist after measuring AVX2 YMM spill regressions on `Q4T` and `IQ3_XXS`).
  - **DeltaNet / MoE / HC overhead reduction (`src/forward.c`):** fused `dn_rec`, SIMD `dn_conv` and `ple_conv1d`,
    4-token MoE router batching, and parallel `nb=1` hyper-connection projection — speeding up **all** Qwen4 quants.
  - **Haswell AVX2 long-context `Q8_0` (`tripster-2`, Xeon E5-1650 v3, 12T, `--repack -k q8-dot`):**
    - `p512` (488 tok): prefill `53.9` → **69.9 tok/s** (**1.30×**), decode `8.3` → **9.1 tok/s** (**1.10×**).
    - `p4k` (3,908 tok): prefill `24.7` → **64.2 tok/s** (**2.60×**), decode `5.4` → **8.9 tok/s** (**1.65×**).
    - `p8k` (7,820 tok): prefill `15.2` → **63.8 tok/s** (**4.20×**), decode `4.3` → **9.3 tok/s** (**2.16×**; **13.4 tok/s** with MTP, 76.8% accept).
    - `p16k` (15,279 tok): prefill **62.8 tok/s** (`243.5 s`), decode **9.1 tok/s** (flat vs 512).
    - `p32k` (30,673 tok, MTP): prefill **57.9 tok/s** (`529.7 s`), decode **14.4 tok/s** (88.9% accept), exact needle recall.
  - **Haswell AVX2 4-quant sweep (`tripster-2`, 12T warm, vs `088814d` and `ik_llama.cpp` `acb18b1` 6T `59.7 / 53.9 / 11.1`):**
    - `Q8_0 --repack`: `pp504` `57.8` → **67.0 tok/s** (+16%), `pp2587` QSA **55.6 tok/s**, `tg128` plain `8.5` → **9.0 tok/s**, MTP **10.0 tok/s**.
    - `Q4T-v1 --repack`: `pp504` `56.9` → **64.1 tok/s** (+13%), `pp2587` QSA `41.4` → **54.7 tok/s** (+32%), `tg128` plain `9.4` → **10.2 tok/s**, MTP `10.7` → **12.0 tok/s**.
    - Native `Q4T --all` (0 ms repack): `pp504` `50.5` → **60.9 tok/s** (+21%), `pp2587` QSA `26.4` → **54.0 tok/s** (+105%), `tg128` plain `11.7` → **13.8 tok/s** (+18%), MTP `10.0` → **11.4 tok/s** — beating `ik_llama.cpp` on every metric.
    - `ISTA IQ3_XXS --repack`: `pp504` `49.1` → **58.4 tok/s** (+19%), `pp2587` QSA `39.3` → **52.6 tok/s** (+34%), `tg128` plain `10.4` → **12.1 tok/s** (+16%), MTP `11.2` → **12.7 tok/s** — beating `ik_llama.cpp` on the exact same GGUF for both plain and MTP decode.
  - Verified bit-exact across AVX-512 VNNI and AVX2 INT8 (`make q4e-simd-test`, `make q4t-test`, `make portable`, and `make test` 1986/1986).

## v0.6 — 2026-12-09

Production readiness, Q4T hardening and the final Zen 2 / Zen 3 / Zen 4 sweep. Final results live in
`bench/benchmarks.json` (`rig_sweep`) and `bench/rigs/*-final/`: Zen 4 7700 **1969/1969 tests**,
Zen 3 5950X 1948/1949 and Zen 2 3700X 1947/1949, with every failing timing check passing in an isolated rerun
(66/66 and 15/15). All three builds have zero warnings, all Qwen4 smoke checks pass, and `q4e-simd-test` is
21/21 + 21/21. Q4T remains experimental.

- **Experimental native SIMD pre-tiled `GGML_Q4T` (`type = 200`) format & streaming converter (the on-disk format may change before v1.1): (`fc63c3d`, `a8cba61`, `088814d`):**
  - 4.50 bpw on-disk tiled layout (64 B header + 576 B cache-line-aligned 16×64 tiles, K-interleaved nibbles) for
    **0 ms load-time repack** and **1-instruction `vpshufb` unpack** on both AVX-512 VNNI (`vpdpbusd`, up to
    **7,234 GOPS** on 16-vCPU Genoa) and AVX2+F16C (`vpshufb` + `vpsignb` + `vpmaddubsw`, up to **1,794 GOPS**, exact
    same on-disk bytes). **0-ULP bit-exact** across AVX-512, AVX2, scalar, and all batch sizes (`make q4t-test`,
    cross-ISA fingerprint `0x0b25f605dd69f352`; full 35B MoE `-b 1 == -b 7 == -b 64` bit-exact across 248,320 logits).
  - Streaming OpenMP C converter (`tools/convert_q4t.c`, `make convert-q4t`, `--keep-high-prec` default preserves
    `Q8_0`/`Q6_K`/`Q5_K` verbatim while converting 2–4 bit MoE/trunk tensors; `--all` converts everything) and
    Lloyd-Max / imatrix Python quantizer (`scripts/quant_q4t.py`, +0.23 dB vs `IQ4_NL` / +0.52 dB with imatrix on real
    Qwen3.5 BF16 weights). Spec: [docs/q4t-format.md](docs/q4t-format.md).
- **Qwen4 (`qwen4exp`) lossless 11-format VNNI/AVX2 `--repack` + wide GEMM + `BF16` + AVX2 QSA (`02fee3e`, `e5ff1a5`, `088814d`):**
  - Load-time lossless 16-row VNNI/AVX2 tile repacking (`src/q4e_repack.h`) covering all 11 dominant `qwen4exp` quant
    formats (`Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS` — 100%
    of `UD-IQ4_XS` and `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`), dropping source page cache per tensor (~1× RAM).
  - Added AVX-512 `BF16` (`vdpbf16ps`) matmul, shared `H_->up` prequantization, and AVX2 8-wide FMA QSA attention /
    `expf` / `sigmoid` / `silu`.
  - **`Qwen4-35B-A3B-UD-IQ4_XS --repack` (12T Genoa VM):** `nb=512` prefill `139.0` → **325–344 tok/s** (**2.47×**
    over `d856807`, **~5.2×** over pre-pivot), 2.3K QSA prefill **211–228 tok/s**, plain decode **30.7–33.2 tok/s**
    (+22–32%), MTP verify **3.1×** faster.
  - **`ISTA-DASLab IQ3_XXS` on Haswell AVX2 (`tripster-2`, 6C/12T vs `ik_llama.cpp` `acb18b1` 59.7 pp512 / 53.9 pp2587 /
    11.1 tg128):** `Q4T-hp + --repack` (12T) hits **54.5 tok/s** `pp504` (2.68× over 20.3 baseline, beats `ik_llama.cpp`
    12T's 51.7), **39.7 tok/s** `pp2587` QSA (2.56× over 15.5), and **11.2 tok/s** plain `tg128` (native `Q4T`: **11.7
    tok/s**, beating `ik_llama.cpp`'s 11.1); `ISTA --repack` hits **49.1 tok/s** `pp504`, **39.3 tok/s** `pp2587`, and
    **11.2 tok/s** MTP decode (6T).
  - Verified by `make q4e-simd-test`: **64/64 passed** (21 raw + 11 repacked on both AVX-512 VNNI and AVX2 INT8).
- **Qwen4 16-bit KV block stride fix (`FOV-3313`), batch-shape bit-exactness, & raw prefill speedup (`3d4b6d0`, `d856807`):**
  - Fixed `q4e_kv_block` (`src/q4e.h`) 16-bit KV stride past position 256 (`-k f16` vs `-k f32` top-1 99.73%, post-256
    cos 0.9880).
  - Made `qwen4exp` `-b 1 == -b 7 == -b 64` 100% bit-exact (`max_abs = 0.000e+00`). The paired/tail Q8_0 bias now
    uses one association, which deliberately changes Qwen4 Q8_0 results versus the previous release.
  - Re-measured after the exact dense-attention fix (`1d5524c`): versus `3d4b6d0`, current prefill is **1.10×** on
    525 tokens (102.4 → 113.0 tok/s) and **1.16×** on 2610 tokens (78.9 → 91.2 tok/s), Qwen4 IQ3_XXS, 12 threads on
    the Genoa VM, 2026-12-09. The earlier 2.10× figure predates that correctness fix.
- **Native 1×-RAM `Q4_0`, `Q4_1`, and `F16` matmul kernels (`e54eb7e`):**
  - Standard models (`src/q4f16_kern.h`) keep `GGML_Q4_0` (18 B/32), `GGML_Q4_1` (20 B/32), and `GGML_F16` (2 B/elem) in
    compact 1× file RAM across all matmul roles (eliminating 6.4× `Q4_1` FP32 widening and 2× `Q4_0`/`F16` widening),
    100% byte-for-byte identical across AVX-512 VNNI, AVX2+F16C, generic scalar, and batch sizes (`make q4f16-test`,
    plus tiny real-GGUF Q4_0 / Q4_1 / F16 loader/forward checks in `make test`).
  - Added AVX-512 & AVX2+F16C `F16` matmul kernel to `src/q4e_kern.h`.
- **Multi-ISA portable binary, Docker images, & global `--kv-disk-max` (`6cdc410`, `cd0960e`, `22c174f`, `ed8db49`, `ae1a9db`):**
  - `make portable` builds `gwenedeg-portable` embedding 4 stripped x86-64 ISA tiers (`v4-bf16`, `v4-vnni`, `v3`, `v2`)
    with runtime CPU dispatch (`memfd_create` + `fexecve`).
  - Multi-stage `Dockerfile` (`gwenedeg` and `--target meta` `gwenedeg-meta`) + [docs/docker.md](docs/docker.md).
  - Global `--kv-disk-max` eviction across sibling model directories and `context_length` / `max_model_len` on `/v1/models`.
- **Q4T loader hardening:** dequantization now takes the model's column count instead of trusting the file header;
  every Q4T tensor / MoE expert header is validated at load (magic, version, shape, flags, LUT and reserved bytes),
  and Q4T embeddings are rejected. An ASan/UBSan crafted-header regression runs in `make test`.
- **Qwen4 dense-attention correctness:** the shared-KV dense QSA path keeps per-key online softmax
  (the 16-key tiled softmax changed real tool calls to `[]`). Tool calling, parallel-vs-alone, cached-prefix and
  KV-disk smoke checks pass on real Qwen4-35B-A3B AVX2 and AVX-512 (IQ3_XXS); prefill is ~13% slower than the
  incorrect tiled-softmax shortcut on the AVX2 host, while the shared-KV dequantization optimization remains.
- **Q8_0 exactness across targets:** one non-FMA fold for Q8A GEMV and GEMM; generic `dot_q8` /
  `dot_q8_x4` are contraction-free and spell out the same `(ws * xs) * isum` association. This keeps decode and
  batched passes bit-identical on Haswell as well as Zen; Haswell's generic-dot FMA no longer changes output by path.
    On non-GCC generic builds (clang / ARM), spelling out this association changes Q8_0 logits versus the previous release;
    NEON already used this order and now matches generic.
- **AVX2 Q8_0 kernels (`src/kernels_avx2.h`, `q8-avx2-test`):** Q8_0 GEMV / batched GEMM on
  AVX2 + FMA hosts (Zen 2 / Zen 3), the same packed bytes as q / s, interleaved 8 rows per YMM.
  On a 4-thread znver3 build, `Qwen3-0.6B Q8_0` prefill improves from ~119 to ~213 tok/s
  (~1.8×) and decode from ~38 to ~71 tok/s. Bit-identical to the generic kernels, including
  activations of -128; the model's packed stride is Q8X_BLOCK_STRIDE (two 8-row groups per
  16-row loader block).
- **AVX2 K-quant fix (`e74adbc`):** `kq2_rows` read the activation group sums at the row stride
  under `--no-act256`; Q4_K / Q5_K logits were wrong on AVX2 hosts. Fixed, with a regression
  test in `make iq3s-avx2-test`.
- **`gwenedeg-meta` single-model supervisor:** live model switching through an OpenAI-compatible Python/
  `aiohttp` control plane, streamed-response pinning, bounded startup and process cleanup, and a backend-held
  OS lock that prevents two managed models from loading even across supervisor failure. `gwenedeg serve`
  adds `POST /shutdown` with atomic idle draining and optional `accept_new` (default true). See
  [meta/README.md](meta/README.md).
- **Inkling-2 attention fixed for KV caches other than `-k f32` (changes Inkling logits):** the 16-bit caches
  (`f16`, the default, `bf16`, `*-dot`) read another head's keys and values from position 256 on (the second
  attention block), and the q8 / q4 caches skipped the Hadamard rotation of the query and of the output, so their
  replies were gibberish from the first token. All types now match `-k f32` on the real file (856 positions: cos mean
  0.9996 `f16`, 0.9984 `q8`, 0.9964 `q4-dot`). Qwen logits are unchanged.

## v0.5 — 2026-12-05

Major **Qwen4 (`qwen4exp`)** prefill and decode speedup across **all 17 quantized GGUF formats** on both **AVX-512 VNNI**
and **AVX2 INT8**: `Qwen4-35B-A3B-UD-IQ4_XS` jumps from 84.7 → **122.9 tok/s** prefill (+45%), hits **100.0 tok/s** on
2.4K-token QSA sparse prefill, and reaches **29.7–34.2 tok/s** plain decode / **30.9–34.1 tok/s** 128K MTP decode on a
16-vCPU Genoa VM.

**Added**

- **Full 17-type AVX-512 VNNI + AVX2 INT8 `qwen4exp` kernel suite (`src/q4e_kern.h`, `adbed88`):** Complete coverage of
  all 17 quantized GGUF matrix formats (`Q8_0`, `Q5_0`, `Q5_1`, `IQ4_NL`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`,
  `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`) for both AVX-512 VNNI and AVX2 + FMA +
  F16C, verified by `make q4e-simd-test` (34/34 pass: 17/17 AVX-512 VNNI + 17/17 AVX2 INT8, `min_cos >= 0.999980`).
- **Register-blocked `2×8` (AVX-512 VNNI) / `2×4` (AVX2 INT8) microkernels & shared parallel pre-quantization
  (`e74c923`, `9562d40`, HEAD):**
  - Eliminated 4 KB L1D set aliasing in `Q4eQxCache` with a compact dynamic stride (`k + 64`, `CAP = 64`), plus
    compile-time `bn == 8`/`4` and `bn == 1` unrolling for zero ZMM/YMM spills on `Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, and
    `IQ4_XS` (plus AVX-512BW `vptestmb` high-bit unpacking for `Q5_K`).
  - Added shared parallel activation pre-quantization (`Q4eQxView`, `Sc->sh_qx`, `Sc->moe_qx`) for `nb >= 32` across
    both AVX-512 and AVX2: quantizes once across threads for DeltaNet `wqkv`+`wz`, `wso`, FullAttn `wq`+`wk`+`wv`, `wo`,
    and MoE `gate_up`+`down` (eliminating 12×–160× redundant quantization and reading large weights once per chunk),
    with token-parallel batching on small matrices (`hc_down_inject`, `hc_up`, `wba`).
  - Parallelized QSA indexer (`qk_norm_rope`, `kv_store`, `idx_k`, `idx_q`, `q4e_qsa_topk`), tiled the F32 MoE router
    (8 tokens/row AVX-512), register-tiled the `dv == 128` Gated DeltaNet recurrence in 8 ZMMs, and added 16-wide
    AVX-512 `expf`/`sigmoid`/`silu` for HC mix and MoE `gate_up`.

**Numbers (`Qwen4-35B-A3B-UD-IQ4_XS`, 16-vCPU AMD EPYC Genoa VM, 30 GiB RAM, 12 threads, warm page cache):**

| workload | v0.4 | **v0.5** | speedup |
|---|---:|---:|---:|
| **~800-tok prefill** (`README.md[:2500]`, `-c 4096`) | 84.7 tok/s | **122.9 tok/s** (809 tok / 6.58 s) | **+45.1%** |
| **2,389-tok QSA sparse prefill** (`>2048` tok, `-c 4096`) | *(serial QSA)* | **100.0 tok/s** (23.90 s) | — |
| **Plain decode** (`-c 4096`, 64 tok / post-prefill 16 tok) | 22.5–25.1 tok/s | **29.7–34.2 tok/s** | **+32–36%** |
| **MTP 128K decode** (`-k q8-dot -D mtp -G 6 --tau 0.5`) | 30.5 tok/s | **30.9–34.1 tok/s** (`approx 0`) | **+1–12%** |

Verified against `GWENEDEG_Q4E_FP32=1` (`-m logits`, 89-token prompt): **89/89 top-1 match**, `mean_cos = 0.985442`.
Full table: [BENCHMARKS.md](BENCHMARKS.md#qwen4-35b-a3b-qwen4exp-on-avx-512-vnni-2026-12-04-updated-v05-2026-12-05).

## v0.4 — 2026-12-04

Full **Qwen4 (`qwen4exp`)** support — including **Qwen4-35B-A3B** (35B total / ~3.8B active MoE + 20B SSD-paged
Engram n-gram table + native 1M context + MTP) and **ThinkingCap-Qwen3.8-Flash-Next** (125B / ~6B active) — plus
AVX-512 VNNI kernels for `qwen4exp` pushing `Qwen4-35B-A3B-UD-IQ4_XS` to **30.5 tok/s MTP decode at 128K context** on a
16-vCPU Genoa VM.

**Added**

- **Qwen4 / Qwen3.8-Flash-Next (`qwen4exp`, `797239f`, `7e5160a`):** Full forward pass in `src/q4e.h` / `src/q4e_model.h`:
  multi-shard split GGUFs (`*-00001-of-NNNNN.gguf`), 4-stream Hyper-Connections (`hc_*`, fused or split), 3:1 hybrid
  Gated DeltaNet + QSA sparse attention (`indexer.*`, `compress_ratios`, `top_k`), MoE + shared expert (fused or split),
  demand-paged PLE / Engram n-gram embeddings (`per_layer_token_embd.weight` mapped read-only from NVMe SSD with
  `MADV_RANDOM`, excluded from resident RAM admission via `read_ple`), `blk.<n_layers>` MTP speculative decoding
  (`-D mtp`), `Q5_0`/`Q5_1` kernels, `blk.%d.ssm_beta_alpha.weight` fallback, and `tokenizer.ggml.pre = qwen4`.
- **AVX-512 VNNI kernels for `qwen4exp` (`7e5160a`):** `vpdpbusd` kernels for `Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `IQ4_XS`,
  and `IQ4_NL` with 8-token batching (so MTP `-G 6` reads every weight matrix once per verify pass), per-256 integer
  super-block accumulation, and a per-phase thread-local activation quantization cache (`GWENEDEG_Q4E_FP32=1` falls back
  to the bit-exact FP32 path). Verified against FP32 logits: 5/5 top-1 match, cosine 0.9935–0.9995, MTP `approx 0`.
- **Looped-Qwen3.8-Flash-Next adapter overlay (`30d48e5`):** `--loop-adapter` and `--loop-passes` for FP32 looped-core
  safetensors adapters on `qwen4exp`.
- **`launch-server qwen4-35b` (`ce592b4`):** Ready-to-run server config for `Qwen4-35B-A3B-UD-IQ4_XS` (`--ctx 131072`,
  `-k q8-dot`, `--draft mtp -G 6 --tau 0.5`, `--parallel 1 --admit bound`).

**Numbers (AVX-512 VNNI, `Qwen4-35B-A3B` on 16-vCPU AMD EPYC Genoa VM, 30 GiB RAM, 12 threads, warm page cache):**

| variant (`unsloth/Qwen4-35B-A3B-GGUF`) | core / engram (SSD) | plain decode (FP32 → **VNNI**) | **MTP 128K (`-k q8-dot -G 6 --tau 0.5`)** | 787-tok prefill |
|---|---:|---:|---:|---:|
| `UD-IQ3_XXS` | 16.0 GiB / 11.5 GB | 15.1 → **18.4 tok/s** | **22.6 tok/s** (est. 18.27 GiB) | 71.9 tok/s |
| **`UD-IQ4_XS`** | **19.2 GiB / 11.5 GB** | 15.1 → **25.1 tok/s** | **30.5 tok/s** (est. 21.35 GiB) | **84.7 tok/s** |

Context cost is ~3× lower than `Qwen3.8-27B` (`21.25 KiB/tok` F16 / `11.9 KiB/tok` Q8 vs `64 / 34 KiB/tok`; 128K
`q8-dot` KV + DeltaNet state is ~1.51 GiB). Full Genoa and Zen 2 (`ThinkingCap-Qwen3.8-Flash-Next`) tables:
[BENCHMARKS.md](BENCHMARKS.md#qwen4-35b-a3b-qwen4exp-on-avx-512-vnni-2026-12-04).

## v0.3 — 2026-12-02

Bit-identical AVX2 + F16C kernels for x86-64 CPUs without AVX-512, Inkling-2-Mini (`inkling2_loop`) support,
`GWENEDEG_API_KEY` server auth, and faster long-context prefill attention. Outputs on AVX-512 builds are bit-identical
to v0.2.

**Added**

- **AVX2 + F16C (+ FMA) kernels (`3a24e26`, `01fbea4`):** Compiled automatically on x86-64 CPUs without AVX-512 VNNI
  (zero codegen change on AVX-512 builds and `-DGWENEDEG_GENERIC`). Covers all 13 i-quant formats (`Q2_K`, `IQ1_S`,
  `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `--repack` `IQ3_XXS_R` / `IQ3_S_R`, `IQ4_NL`,
  `Q2_0`) for both standard and `--act256` activations, all 4 K-quants (`Q3_K` .. `Q6_K`) across decode, MTP verify,
  and prefill, plus all 13 Inkling MoE formats (`src/ink_kern.h`). Verified bit-identical to the generic definitions
  by `make iq3s-avx2-test` (32 checks, including `xq = -128`).
- **Inkling-2-Mini (`inkling2_loop`, `5541225`):** Looped MoE forward pass, `IQ4_NL` / `Q2_0` 64-value block kernels
  (generic, AVX-512, AVX2), Inkling-2 tokenizer, chat template, reply parser, and `gwenedeg serve` chat / tool-call
  support.
- **`gwenedeg serve` reads its API key from `GWENEDEG_API_KEY`** (`2fb0804`) when `--api-key` is not given, so the key
  need not appear on the command line where `ps` shows it to local accounts (systemd: `EnvironmentFile=`). Set but
  empty, the server refuses to start instead of running without auth. `--api-key` still works and wins. No output
  changes.

**Changed**

- **Prefill attention against a long cache is 5-7% faster** (`cb7f5cf`, `ATT_ROWS` 6 -> 10: more query rows share each
  attention item's K/V expansion). Output bit-identical (`compare_bins` 792/792). Measured on Qwen3.8-27B ISTA `IQ3_S`,
  14 threads, a 2,560-token chunk: -4.8% at 64k, -6.6% at 98k; no change on short prompts.

**Fixed**

- **The test suite no longer fills `/var/tmp`** (`15b3a32`). A killed run (timeout, OOM, `kill -9`) used to leave its
  scratch directory behind (~10 GB per `check.py`). `tests/tmpdir.py` now cleans up on normal exit and `SIGTERM`, and
  sweeps directories whose owning process is gone. Tests only; no output changes.

**Numbers (AVX2, Qwen3.8-27B `IQ3_S` on 32-core AMD EPYC 7502P Zen 2, no AVX-512, 68.96 GiB/s DRAM):**

| mode / prompt (`gcc-12 -Ofast -march=znver2`, 32 threads) | v0.2 (generic C) | **v0.3 (AVX2)** | speedup |
|---|---:|---:|---:|
| plain, 23-tok prompt (`-n 48`) | 0.7 / 0.175 tok/s | **29.6 / 4.0 tok/s** | **42× / 23×** |
| plain + `--repack`, 23-tok prompt (`-n 48`) | 0.7 / 0.175 tok/s | **34.4 / 5.1 tok/s** | **49× / 29×** |
| `--repack -D mtp -G 3`, 23-tok prompt (`-n 48`) | 0.7 / 0.418 tok/s | **33.4 / 10.5 tok/s** | **47× / 25×** |
| `--repack --act256 -D mtp -G 6 --tau 0.5`, 23-tok (`-n 64`) | — | **33.0 / 11.3–11.4 tok/s** | — |
| `--repack --act256 -D mtp -G 6 --tau 0.5`, 719-tok (`-n 32`) | — | **33.8 / 10.6 tok/s** | — |

Full setup, `Q8_0` comparison, and Zen 2 roofline analysis:
[BENCHMARKS.md](BENCHMARKS.md#qwen38-27b-iq3_s-on-avx2-without-avx-512-2026-12-01). AVX-512 headline numbers are
unchanged from v0.2.

## v0.2 — 2026-11-25

One activation scale per 256 values replaces per 32 as the default for the quantized files that have kernels for it.

**Changed (user-visible)**

- **The activation format is per file.** A GGUF file whose matmul weights are mostly Q2_K, i-quants or Q3_K .. Q6_K now
  runs with one activation scale per 256 values by default; Q8_0, F32 / BF16, NariQ and `.bin` files are unchanged, and
  so is any file whose hidden size is not a multiple of 256. The choice is read from the file's tensor table, never from
  the build, so the same command gives the same bits on every build and every CPU.
- `--act256` still forces one scale per 256, the new `--no-act256` forces per 32. `RqModelInfo.act256` and the
  `gwenedeg serve` banner report the choice ("activations per 256 (the file's choice)").
- Faster prefill, unchanged decode, and a small quality cost — the tables below. For a file of a K-quant / i-quant mix,
  this is a behaviour change: its output is not what v0.1 produced.

**Added**

- Per-256 kernels for every i-quant type and Q2_K (AVX-512), and for Q3_K .. Q6_K (AVX-512, rows and tiled). The
  definition, and the kernel of the generic build, is `kqf_dot` in `src/kquants.h`.
- `GWENEDEG_ACT256=0|1`: pins the format when no flag is given. A test switch: the suite exports `0` so its goldens
  keep their per-32 meaning; `q35/act256_auto` checks the auto rule itself on 11 files.

**Fixed**

- The generic build was 3x slower with the flag (`kqf_dot` unpacked to int32 and multiplied signed by signed). It is now
  at parity with the per-32 kernel (`kqf_dot` / `kq_dot` 0.70-1.10 per type).

**Numbers** (measured on the same files and prompts on both sides; setups: [docs/v4h.md](docs/v4h.md) sections 12-14)

| prefill, tok/s | v0.1 | v0.2 | |
|---|---:|---:|---|
| Qwen3.5-0.8B Q3_K_M, 1,500 tok, 8 threads | 2,304 | 2,529 | 1.10x |
| Qwen3.5-0.8B Q4_K_M, 1,500 tok, 8 threads | 2,399 | 2,502 | 1.04x |
| Qwen3.8-27B Q3_K_M, 1,540 tok, 14 threads | 98.8 | 111.6 | 1.13x |
| Qwen3.8-27B Q3_K_M, 8,040 tok, 14 threads | 96.5 | 111.3 | 1.15x |
| Qwen3.8-27B IQ3_S (`--repack`, the server's file), 1,540 tok | 99.9 | 115.0 | 1.15x |

Decode is unchanged within the noise (27B Q3_K_M, 128 tokens: 9.8 / 10.2 / 10.8 tok/s at v0.1, 10.9 / 10.6 / 9.6 at
v0.2). The 27B server workloads of the headline table were not re-run: its prefill rows carry the 1.12-1.17x measured on
that file (see the website notes below).

**Quality** (measured against the per-32 definition of the same file)

- 27B Q3_K_M, 16,384 tokens (8k wiki + 8k code): KL 0.00215 / 0.00119, top-1 agreement 97.77% / 99.51%, perplexity
  x1.0014 / x0.9994.
- 27B IQ3_S: perplexity x1.004 (prose) / x1.000 (code) — the file the headline table measures.
- Qwen3.5-0.8B Q4_K_M / Q3_K_M: KL +0.0025 / +0.0012 (wiki), +0.0006 / +0.0008 (code) against the file's own error
  (1-8% of it).
- Qwen3-0.6B Q4_K_M against HF fp32: 1 - cos 0.0159 -> 0.0177 pooled over 79 positions (+11%); top-1 68/84 either way.
  Small files pay proportionally more than 27B ones.

**Tests**

- Suite: 1,953 passed, 5 failed on this box under load (3 known disk/load-dependent server checks, 2 timing checks that
  pass on a rerun of the server group, 198/198).
- `build/flat_bench`: 199 cases, every kernel bit-identical to `kqf_dot`.
- `--act256` runs on the 27B synthetic model (full `api_test`, 34/34) and the real 0.8B Q3_K_M (bit-identical across
  batch sizes, thread counts, AVX-512 vs generic, and the API's batched passes).

## v0.1 — 2026-11-24

The first tag: the state every benchmark table in the repository was measured on. One activation scale per 32 values
(Q8_0 and the quantized formats alike), i-quant and Q2_K tiled prefill GEMM, speculative decoding with an MTP drafter,
quantized KV caches with a disk tier, memory-aware admission, the OpenAI-compatible server.

Its numbers are the "v0.1" columns of [BENCHMARKS.md](BENCHMARKS.md) and of the v0.2 entry above. The per-32 default is
still reachable with `--no-act256`.

---

# Publishing the numbers (fovea.cc/gwenedeg)

What a page that quotes this project needs from a release. Take current figures from
[README.md](README.md#headline-numbers) only; [BENCHMARKS.md](BENCHMARKS.md) is the archive and its tables are labelled
with the release they belong to.

## Headline table, v0.2

| tok/s unless noted | gwenedeg | llama.cpp | ik_llama.cpp |
|---|---|---|---|
| decode, 1 client, thinking on / off | 17.5 / 21.2 | 5.2 / 4.9 | 9.6 / 11.3 |
| decode, 4 clients at once (aggregate), thinking on / off | 23.0 / 26.2 | 5.2 / 5.3 (4 slots) | 7.3 / 8.6 (queued) |
| decode in a 32-37k-token session | 14.0-14.8 | 3.8-3.9 | 2.1-2.5 |
| a pi-shaped follow-up turn (+2.5k tokens) on a 32k session, wall | 72-75 s | 218-224 s | 273-285 s |
| prefill, 0.8-2.5k-token prompts | 113-130 | 68-78 | 117-125 |
| prefill, a cold 31.8k-token prompt | 334-349 s | 682 s | 309 s |
| perplexity on the same tokens (prose / code) | 9.52 / 7.13 | 9.480 / 7.141 | 9.493 / 7.145 |

Qwen3.8-27B, the same IQ3_S file of 12.1 GB, 14 threads, 16-vCPU AMD EPYC Genoa (Zen 4) VM, one day of runs. Compared
with the v0.1 headline: **prefill 101-111 tok/s and 391 s became 113-130 tok/s and 334-349 s**, and perplexity
9.483 / 7.133 became 9.52 / 7.13 (the per-256 format costs 0.4% on prose, 0.0% on code). Everything else is unchanged.

## Claims that move with it

| claim | v0.1 | v0.2 |
|---|---|---|
| prefill vs llama.cpp, short prompts | 1.3-1.5x faster | 1.4-1.9x faster |
| prefill vs llama.cpp, cold 32k prompt | 1.7x faster | 2.0x faster |
| prefill vs ik_llama.cpp, short prompts | ik faster: 0.79-0.95x | 0.90-1.11x (parity) |
| prefill vs ik_llama.cpp, cold 32k | ik faster: 0.79x | 0.89-0.92x |
| quality vs the other engines | perplexities within 0.2% | within 0.5% |
| decode vs both | 3.4-4.4x (one client), 4.1-5.7x (four), 3.7-3.9x / 5.5-7.2x at 32k | unchanged |

If the page describes the activation format, it is now: one scale per 256 values by default for K-quant and i-quant
GGUF files, one per 32 for everything else (`--no-act256` forces per 32, `--act256` forces per 256). Q8_0 / F32 / NariQ
outputs are identical to v0.1.

## Facts to keep attached

- The machine is a shared 16-vCPU KVM VM; run-to-run noise is ±15-30%, so quote ranges, not single runs.
- The 27B table is one run per cell, from one day (2026-11-22), and the two engines were configured from their
  documentation — their authors may know better settings.
- gwenedeg's two prefill cells in that table are that run scaled by the 1.12-1.17x that the per-256 format measured on
  the same file; the other engines' cells are as run. Re-running the server workloads is what would replace them.
- Small-model figures: 1,813 / 2,287 tok/s prefill for Qwen3-0.6B Q8_0 and the qwen3.c comparison are unaffected by
  v0.2 (Q8_0 is not a quantized-activation file). The K-quant rows of BENCHMARKS.md's all-model table are v0.1 and are
  now 4-15% conservative on prefill; label them as v0.1 or leave them out.
- Apple M1 Pro / NEON numbers predate v0.2 and are v0.1.

## For the next release

Add an entry with: what changed for a user, the numbers that moved (old and new, same file and prompt), the quality
measurement, and the test result — then bump the tag and point the site at the new entry. If a figure was not re-run,
say which measurement it was scaled from; never let a scaled figure stand as a measured one.
