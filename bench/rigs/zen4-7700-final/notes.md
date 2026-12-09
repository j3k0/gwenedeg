# Notes: zen4-7700-final (2026-12-09)

Rented auction box, cancelled after fetch. `main` `a0596bf`, Ryzen 7 7700 (Zen 4), 8 cores, 62 GiB RAM,
2x DDR5-4800, AVX-512 VNNI, gcc 14.2, Debian 13. `scripts/rig_bench.py`, 8 threads.

- Build: **zero warnings**. `q4e-simd-test` **21/21 + 21/21**.
- Full `make test`: **1969 passed, 0 failed** (26.4 min). `make test-models` (3.5-4b-q8, 3.8-27b-q4km): exit 0.
- Real Qwen4 smoke: 401 without key, two overlapped requests (5.21 s) == alone, cached prefix == fresh (740 tokens),
  streaming, real tool call, `--kv-disk` restore == cached and fresh answers. `bit_exact_across_batch_shapes: true`.
- 27B server: exit 0, 0 errors. Thinking on: 1 client mean 8.505 tok/s, 4 clients 14.867 / 11.299;
  thinking off: 10.392, 15.843 / 16.282.
- Read bandwidth 53-56 GB/s; NVMe 6.99 GB/s sequential, 1.36 GB/s 4K QD32.
- Raw data: `summary.md`, `recipes.json`, `hw.json`, `gwenedeg.json`, `serve.json`, `smoke.json`, `test.json`,
  `llamacpp.json`, `ikllama.json`, `logs/`.
EOF
cd /opt/projects/tools/gwenedeg; git add bench/rigs/zen4-7700-final && git commit -q -m "bench: final Zen 4 rig sweep (a0596bf): 1969/1969 tests and Qwen4 smoke" && git push -q && git log --oneline -1