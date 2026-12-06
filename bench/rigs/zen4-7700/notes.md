# Notes: zen4-7700 (2026-12-06)

Rented auction box, Ryzen 7 7700 (Zen 4), 2x DDR5-4800, NVMe; Debian 13, gcc 14. `scripts/rig_bench.py` at
`d8b2e25`, 8 threads. Files: `summary.md` (the table), one JSON per step, `logs/` (every command's output).

- `make test`: 1952 passed, 1 failed: `server/disk_qwen3/disk/error` (`ConnectionRefusedError`: the disk-watch
  server was gone before the test finished; the test removes its server log, so there is no stderr). Reran that
  group (`tests/server_test.py --disk`, Qwen3-0.6B Q8_0 + Q4_K_M draft) on the same box once alone and four
  times at once: 13/13 passed every time. It happened only under the full suite's load; treat it as flaky
  until it reproduces. `make test-models` (3.5-4b-q8, 3.8-27b-q4km): 142 passed.
- Qwen4 smoke (`smoke.json`, IQ4_XS, `serve --parallel 2 --draft mtp --kv-disk`): no key → 401, two requests
  overlapped (both running at admission, 4.9 s of decode overlap), streaming, tool calls, prefix reuse
  (740 tokens cached) and the `--kv-disk` restore (740 tokens) all work. `"ok": false` is the determinism
  finding: a Qwen4 answer depends on how its tokens were batched. The two parallel answers differ from the
  same requests alone, and 740 cached + 7 new tokens give a different answer than a fresh 747-token prefill.
  The `--kv-disk` restore gives the same answer as the in-memory cached prefix. The dense models stay
  bit-exact across batch sizes, threads and kernels (`test.json`).
- llama.cpp `527b671` and ik_llama.cpp `d6960b3` numbers are `llama-bench -p 512 -n 128 -r 2 -fa on`; gwenedeg's are
  its `[timing]` lines on a ~504-token prompt and 128 generated tokens, page cache warm unless marked cold.
