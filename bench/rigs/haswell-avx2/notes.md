# Notes: haswell-avx2 (2026-12-07)

Existing server (not rented): Intel Xeon E5-1650 v3 (Haswell), 6 physical cores / 12 SMT, 251.6 GiB RAM,
DDR4-1866 configured. AVX2 + FMA, no AVX-512. gcc 13.3. Built `main` `675a37a` with
`-Ofast -march=znver2` (the same AVX2 target as the Zen rigs), 6 threads. No production service was changed.

- `make q4e-simd-test`: 20/20 + 20/20. `make q8-avx2-test`: PASS on znver2 and on a Haswell-target build
  (the Haswell fold is conditional on GCC's FMA choice).
- Full `make test` on the znver2 target: **1905 passed, 25 failed** (`test-znver2.json`, `full-suite-znver2.log`).
  The failures are the AVX2 greedy/golden cases and server timing checks, plus `chat/multiturn_golden` and
  `kv_q8-dot_logits/top1_pooled` (33/39, just under the 0.85 threshold). The last one fails identically on the
  generic build, so it is not a Q8A regression. The Haswell-target control (FMA in the generic scalar dot) is not
  supported for bitwise sign-off: it showed more failures even with Q8A disabled.
- Same-box generic comparison on the same prompt: Qwen3-0.6B Q8_0 prefill 137.6 vs 60.0 tok/s and decode 37.3 vs
  20.0 tok/s; Qwen3.5-0.8B Q8_0 prefill 125.7 vs 55.5 and decode 40.2 vs 21.0 tok/s. These are the current Q8A
  numbers on an Intel AVX2 host, not a re-run of the Zen 2/3 rigs.
- Build has 8 GCC `-Wformat-truncation` warnings (serve.c / engine.c / cli.c), no errors.
