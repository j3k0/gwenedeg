# Inkling reference tooling (tests/ink_ref)

Status 2026-11-28, branch `ink-refs`. The reproducible reference set for the Inkling-2-Mini (`inkling2_loop`) port
(PLAN-INKLING.md INK.3): brought in from the evaluation session `/var/tmp/inkedeg-ref-hf` (reports
`/var/tmp/inkedeg-eval/report-hf.md`, `report-np.md`). Usage, the venv recipe and every command:
`tests/ink_ref/README.md`.

## What is in the repo

- `tiny.py` — tiny random `inkling2_loop` under HF transformers 5.24.1 (fp32, CPU, seed 20261128), with
  per-application intermediates in `ref.npz`; covers window, rel-extent cut-off, tau, both conv kinds, the clips,
  the loop messages, top-k routing.
- `plan_ref.py` — independent forward from the plan's section 1.2, checked against HF; 10 `MUT=` negative controls.
- `tiny_gguf.py` + `real_kv.json` — the tiny model as a GGUF as llama.cpp's converter would write it (f32 / bf16 /
  q8_0). `real_kv.json` (6.7 KB) is the real file's KV skeleton, extracted from its header, so no 32 MiB header dump
  is needed.
- `np_forward.py` — numpy forward from any inkling2_loop GGUF, including the real 11 GB file by `pread`
  (peak RSS 235 MB, only routed experts dequantized), fp32, chunked-state support, layout ablations.
- `check_layout.py` + `fetch_orig.py` — the real GGUF vs range-requested pieces of the original checkpoint.
- `compare_logits.py` — engine `-m logits` binary or `.npy` vs np_forward logits: cos / top-1 / KL per position,
  thresholds as args, exit code for test scripts.
- `make_tiny.sh`, `check_hashes.py`, `hashes.sha256` — regeneration into `build/ink_ref/` (git-ignored) and a
  sha256 manifest of the deterministic outputs (17 entries; `.npz` hashed by array content). Generated binaries are
  not committed.

Changes against the session scripts: `ggufmini` imported from `tests/` (was: the inkedeg-kern checkout);
`tiny_gguf.py` reads `real_kv.json` (was: `/var/tmp/inkedeg-eval/dl-gguf-head/head.bin`); `fetch_orig.py` fetches the
safetensors header itself (was: a local copy).

## Verified on 2026-11-28 (this branch, worktree build)

- `make_tiny.sh` run twice: 17/17 hashes match; regenerated `ref.npz` array-equal (220 arrays) to the session's
  `tiny-out/ref.npz`; `tiny.gguf` byte-identical to the session's.
- np_forward (tiny f32 GGUF) vs HF: worst per-application rel err **2.2e-5**, min cos 0.99999988, top-1 equal at all
  24 positions (3.2e-5 with `--split 16`). plan_ref vs HF: 3.9e-5, logits max|diff| 1.0e-4.
- `fetch_orig.py` re-download == the session's `dl-orig/` byte-for-byte; `check_layout.py` on the real file:
  25 OK, no DIFF, A2 de-interleave fraction 1.0000.
- `compare_logits.py`: engine-binary path (padded vocab cut), PASS on identical inputs, FAIL (exit 1) on a
  permuted row.
- Real file NOT re-run here (RAM rules); its saved logits are the reference:
  `/var/tmp/inkedeg-ref-hf/real-out/france5_logits.npy` sha256
  `9f24498babdb7714d986a8c5391bbb2a8346a85012c13a5c38b71d85c805307e` — France prompt, top-1 ` Paris` 27.46.
  (`hello_logits.npy`, both `*_app_norms.npy`: hashes in the README.)

## For the C engine's tests (INK.2/INK.3)

- Tiny gates: vs HF `ref.npz` cos >= 0.9999, top-1 all (f32 file); vs np_forward on the SAME bf16/q8 file bitwise-tight
  (the tiny router flips experts under quantization noise — do not compare quantized files to `ref.npz`).
- Real-file gate: `compare_logits.py engine.bin /var/tmp/inkedeg-ref-hf/real-out/france5_logits.npy --min-cos 0.999`
  (cos >= 0.999, top-1 >= 60/62 expected; routing flips may cost some).
- Unresolved (from report-np.md): the dynamic-tap LAG order rests on HF + llama.cpp code only (the real model is
  insensitive to it); the tiny model covers it — keep the tiny tests in the C suite. No independent ground truth for
  the real file's logits exists (no HF run of the 11 GB model, by the rules).
