# Notes: zen2-3700x-final (2026-12-09)

Rented auction box, cancelled after fetch and isolated reruns. `main` `a0596bf`, Ryzen 7 3700X (Zen 2),
8 cores, 62.7 GiB RAM, 2x DDR4-2666 ECC, AVX2, gcc 14.2, Debian 13. `scripts/rig_bench.py`, 8 threads.

- Build: **zero warnings**. `q4e-simd-test` **21/21 + 21/21**.
- Full `make test`: **1947 passed, 2 failed** (`queue/cancel_on_disconnect_stream`, `admit/no_max_tokens_waits`,
  62.9 min). Isolated basic server group **66/66**, Qwen3.5 admit group **15/15**; both failed cases pass.
- Real Qwen4 smoke: all pass, including parallel == alone, cached prefix == fresh, KV-disk restore and a real tool call.
- 27B server: exit 0, 0 errors.
- AVX2 Q8A small-model prefill: 273.3 tok/s on Qwen3-0.6B and 261.4 on Qwen3.5-0.8B, versus 178.2 / 175.0
  in the earlier pre-Q8A Zen 2 run. Decode is 42.1 / 34.7 tok/s.
- Read bandwidth 23-36 GB/s; NVMe 3.20 GB/s sequential, 0.73 GB/s 4K QD32.
- Raw data: `summary.md`, `recipes.json`, `hw.json`, `gwenedeg.json`, `serve.json`, `smoke.json`, `test.json`,
  `llamacpp.json`, `ikllama.json`, `logs/`.
