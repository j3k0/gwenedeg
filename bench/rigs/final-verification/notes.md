# Final v1.0 verification record (2026-12-09)

## Intel AVX2 full suite

Existing Intel Haswell server, 6 physical cores, 252 GiB RAM, `main` `87272e1`, `-Ofast -march=znver2`, 6 threads.
The full logs and machine-readable summary are here.

- GCC 13: **1932 passed, 4 failed**.
- GCC 14: **1923 passed, 13 failed** before the recorded-reference corpus fix (`726876b`). Its greedy/chat groups then
  passed **21/21** against the recorded AVX2 outputs; the remaining failures are the same timing-sensitive groups: the four from GCC13 plus `admit_chunk/cancel_swapped` on GCC14 (five in that run).
- Every remaining group passes alone: generic MTP 13/13, Qwen3 chunked admission 23/23, Qwen3.5 admission 15/15.
  The full-run failures are load/timing observations, not output mismatches. This is not represented as a literal green
  full-suite run.

## Qwen4 AVX-512 smoke

devbox3 AVX-512, Qwen4-35B-A3B **IQ3_XXS** (smaller 16 GiB resident variant), 4 threads, a 20 GiB scope, current exact
dense-attention code. The host had ~21 GiB available rather than the requested 24 GiB, so the smaller quant was used
instead of stopping production. All checks pass: parallel == alone (12.14 s overlap), cached prefix == fresh, KV-disk
restore, streaming, API key rejection, and a real tool call. See `qwen4-avx512-smoke.json`.

The full suites ran at `87272e1`. `726876b` is test-only and `b5fa249` only fixes bounded error/path formatting;
neither changes inference arithmetic. The verification record intentionally keeps those version boundaries explicit.
