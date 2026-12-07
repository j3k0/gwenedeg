# Notes: zen2-3700x (2026-12-07)

**Q8_0 on AVX2 (2026-12-07):** these are pre-`cfbf0ca` measurements. The new AVX2 Q8_0 kernel was
not measured on this box; the small-model numbers below must be re-measured before being quoted as current.


Rented auction box: Ryzen 7 3700X (Zen 2, 8 cores, AVX2, no AVX-512), 128 GiB DDR4-2666 ECC (4 DIMMs) and a
datacenter NVMe for the system and `models/` (the box's ten HDDs were not used). Debian 13, gcc 14. The whole run used
`scripts/rig_bench.py` at `4c95167`, which includes the AVX2 K-quant fix (`e74adbc`) and the server_test deadlines
(`a64f367`), with 8 threads. Read bandwidth 23 GB/s on 1 thread, 33-37 GB/s on 4 or more.

- Build: 0 warnings. `q4e-simd-test` passed 19/19 + 19/19.
- `make test`: 1908 passed, 21 failed.
  - 17 fail on any AVX2 build (tests/README): `greedy/*` (10), `chat/thinking`, `kv_q4_logits/en` and
    `admit_chunk_qwen35/*` (5; every reply == alone). The Zen 3 box failed the same 17.
  - 4 are timing checks under the full suite's load: `queue/cancel_on_disconnect_stream`,
    `admit_qwen35/admit/{three_short_bitwise,no_max_tokens_waits}` and `spec_server/mtp_generic/server/start`. The
    last one also fails under load on the AVX-512 dev box. On the Zen 3 box the first three passed when rerun alone.
  - The disk group passed this time (300 s start deadline).
- `make test-models` (3.5-4b-q8, 3.8-27b-q4km): 139 passed, 3 failed, the `greedy` goldens (AVX2).
- Qwen4 smoke (`smoke.json`): every feature works, as on the other boxes (401, 2 requests overlapped, streaming,
  tool calls, prefix reuse, the `--kv-disk` restore of 740 tokens == the cached prefix). Answers still depend on the
  batch shape.
- 27B server (`serve.json`): exit 0, 0 errors. 1 client 4.6 (thinking) / 5.5 tok/s; 4 clients 5.8-6.0 / 6.8-7.3 tok/s.
- As on Zen 3, prefill of the Q8_0 files trails llama.cpp by 2.4-2.8x (no AVX2 Q8_0 kernel; the generic one runs).
  Qwen4 prefill trails llama.cpp by ~1.5x and ik_llama.cpp by ~2.2x. Decode is level; on the 27B, ik_llama.cpp's
  prefill is 6-15% ahead.
