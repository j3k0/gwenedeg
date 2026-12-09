# Notes: zen3-5950x-final (2026-12-09)

Rented auction box, cancelled after fetch and an isolated rerun. `main` `a0596bf`, Ryzen 9 5950X (Zen 3),
16 cores, 125.7 GiB RAM, 4x DDR4-2666 ECC, AVX2, gcc 14.2, Debian 13. `scripts/rig_bench.py`, 16 threads.

- Build: **zero warnings**. `q4e-simd-test` **21/21 + 21/21**.
- Full `make test`: **1948 passed, 1 failed** (`server/queue/cancel_on_disconnect_stream`, 47.5 min).
  Rerun of the whole basic server group on the quiet box: **66/66 passed**, including that disconnect case.
- Real Qwen4 smoke: all pass, including parallel == alone, cached prefix == fresh, KV-disk restore and a real tool call.
- 27B server: exit 0, 0 errors.
- AVX2 Q8A small-model prefill: 605.9 tok/s on Qwen3-0.6B and 584.0 on Qwen3.5-0.8B, versus 348.9 / 346.2
  in the earlier pre-Q8A Zen 3 run. Decode is 48.9 / 39.6 tok/s.
- Read bandwidth 36-40 GB/s; NVMe 6.79 GB/s sequential, 0.99 GB/s 4K QD32.
- Raw data: `summary.md`, `recipes.json`, `hw.json`, `gwenedeg.json`, `serve.json`, `smoke.json`, `test.json`,
  `llamacpp.json`, `ikllama.json`, `logs/`.
EOF
cd /opt/projects/tools/gwenedeg; git add bench/rigs/zen3-5950x-final && git commit -q -m "bench: final Zen 3 rig sweep (a0596bf): 1948/1949 + 66/66 server rerun, AVX2 Q8A speedups" && git push -q && git log --oneline -1