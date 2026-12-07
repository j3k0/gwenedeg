# Notes: zen3-5950x (2026-12-06 / 07)

**Q8_0 on AVX2 (2026-12-07):** these are pre-`cfbf0ca` measurements. The new AVX2 Q8_0 kernel was
not measured on this box; the small-model numbers below must be re-measured before being quoted as current.


Rented auction box, Ryzen 9 5950X (Zen 3, 16 cores, AVX2, no AVX-512), 128 GiB DDR4 ECC, datacenter NVMe;
Debian 13, gcc 14. `scripts/rig_bench.py`, 16 threads. Read bandwidth 36-40 GB/s (`hw.json`, rerun at `a64f367`:
`bench/bw.c` did not compile without AVX-512 before; the first `hw` run is `hw-45883a4.json`).

- The benchmark steps (`gwenedeg`, `serve`, `llamacpp`, `ikllama`) ran at `45883a4` (`build.json`, `summary.md`,
  `recipes.json`). They use `--act256 auto` (on for K-quant files), which the bug below did not touch.
- First `make test` at `45883a4` (`test-45883a4.json`, `logs-45883a4/`): 1627 passed, 302 failed. Most of the failures were
  garbage logits from K-quant matrices on AVX2. `kq2_rows` read the activation group sums at the wrong stride under
  the per-32 activation definition (`GWENEDEG_ACT256=0`, which `run_tests.sh` exports), with more than one row per pass.
  That was fixed in `e74adbc`, and `make test` now runs the AVX2 kernel test as `kernels/avx2`.
- `make test` at `e74adbc` (`test.json`, `build-e74adbc.json`, `logs/*make*`): 1908 passed, 22 failed.
  - 12 are expected on any AVX2 build (tests/README: the greedy goldens belong to AVX-512 builds): `greedy/*` (10),
    `chat/thinking` (turn 1's reasoning no longer ends within `-n`), `kv_q4_logits/en` (cos mean 0.9876 < 0.99, the
    same value on an AVX2 build on another host).
  - 10 are server tests under the full suite's load (no process cap at 128 GiB). Starting a server with a draft took
    ~140 s: the vocabulary index and the cost calibration took ~70 s each, against ~2.4 s each on a quiet box. That
    failed `disk/start` and `disk/watch_start` and left their servers running (`a64f367` waits 300 s and kills them).
    Also failed: `queue/cancel_on_disconnect_stream`, `admit/three_short_bitwise` and `admit/no_max_tokens_waits`
    (timing). Rerun alone on the quiet box (`quiet-reruns/`): basic 66/66, `--disk` 13/13, `--admit` 15/15.
  - `admit_chunk_qwen35` 21/26 alone too: every output == alone, but the /health poll saw 2 of 3 (and 0 of 2) requests
    parked at once, and the greedy `thinking` reply runs to its 400-token limit. Test expectations to revisit, not an
    engine fault.
- `make test-models` (3.5-4b-q8, 3.8-27b-q4km): 139 passed, 3 failed, the `greedy` goldens again (AVX2).
- Qwen4 smoke (`smoke.json`): the same as the Zen 4 box. All features work (401 without a key, 2 requests overlapped,
  streaming, tool calls, prefix reuse and the `--kv-disk` restore of 740 tokens, == the cached prefix). Answers still
  depend on the batch shape (`bit_exact_across_batch_shapes: false`).
- 27B server (`serve.json`): exit 0, 0 errors. 1 client 5.4 (thinking) / 6.8 tok/s; 4 clients 7.3-7.4 / 9.4-10.0 tok/s.
- On this box the Q8_0 files' prefill on AVX2 trails llama.cpp by 2.3-2.8x (0.6B: 349 vs 983 tok/s; 3.5-4B: 53.5 vs
  137). Decode is 5-13% behind.
