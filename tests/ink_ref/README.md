# ink_ref: reproducible references for the Inkling-2-Mini (inkling2_loop) port

The reference tooling for PLAN-INKLING.md's INK.3 gate, brought in from the evaluation session
(`/var/tmp/inkedeg-ref-hf`, reports `/var/tmp/inkedeg-eval/report-{hf,np}.md`). Everything runs on CPU with at most
2 torch/BLAS threads; the real 11 GB model is only ever read by `pread` (peak RSS ~235 MB), never loaded.

| file | what |
|---|---|
| `tiny.py` | a tiny random `inkling2_loop` (HF transformers 5.24.1, fp32, CPU, seed 20261128): 8 layers, 16 applications, 16 experts top-4, window 8 / extent 12 / tau floor 8 so every mechanism is exercised. Writes `tiny.safetensors`, `config.json`, `ref.npz` (logits + per-application intermediates), `summary.txt`. |
| `plan_ref.py` | an independent forward written from PLAN-INKLING.md 1.2 (not from HF code), checked against `ref.npz`. `MUT=<name>` breaks one assumption (negative controls: `bias_clamp no_tau win+1 no_norm sel_unbiased gateup_swap tap_flip msg_order bank_all pass_continue`). |
| `tiny_gguf.py` | writes the tiny model as a GGUF the way llama.cpp's converter would (names, flips, merges, forced-F32 set, the real file's KV key set from `real_kv.json`). Modes `f32` / `bf16` / `q8_0`. |
| `np_forward.py` | numpy forward of any inkling2_loop GGUF incl. the real file (rows by `pread`, only the routed experts dequantized; fp32; per-application KV/conv state, chunked prompts with `--split N`). Layout ablations `--gu swap|interleave`, `--tapflip`, `--dynflip`. `--dump DIR` writes each application's intermediates (`in_q/in_k/in_v`, `att_post_conv`, `res`, `ffn_mix`, `moe`, `out`, `messages`, the attention's `q/k/v/rel/sink/gate/att` and the MoE's `pr/sel/wt`) as `<DIR>/appNN/*.npy`: the C ops' reference (`tests/ink_fwd_check.py`); `--dumpatt DIR` the last attention call's arrays alone. |
| `check_layout.py` + `fetch_orig.py` | compares the real GGUF's tensors with pieces of the ORIGINAL checkpoint (HTTP range requests, a few MB) — the evidence for A2 / A5 / the conv tap orders. |
| `compare_logits.py` | compares a logits `.npy` or the C engine's `-m logits -o FILE` binary against np_forward's output (cos, top-1, KL per position; thresholds as args). For the C engine's tests. |
| `make_tiny.sh` + `check_hashes.py` + `hashes.sha256` | regenerate everything into `build/ink_ref/` and verify the deterministic outputs by sha256 (`.npz` by array content). Generated binaries are NOT committed. |
| `real_kv.json` | every KV entry of the real file's header (key, type, raw value) minus the skipped/replaced ones; tiny_gguf's KV skeleton. |

`ggufmini` is imported from `tests/` (`sys.path` relative to the scripts), not from any other checkout.

## venv (once)

```sh
python3 -m venv /var/tmp/ink-venv                       # any path; ~1.2 GB
/var/tmp/ink-venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0"
/var/tmp/ink-venv/bin/pip install "transformers==5.24.1" "safetensors==0.8.0" "numpy==2.5.5"
```

(These are the exact versions of the session venv `/var/tmp/inkedeg-ref-hf/venv`, which `make_tiny.sh` uses by
default; override with `INK_PY=/path/to/venv/bin/python`. Only `tiny.py` needs torch/transformers; the rest runs on
python3 + numpy + safetensors.)

## regenerate the tiny reference set

```sh
INK_PY=/var/tmp/ink-venv/bin/python tests/ink_ref/make_tiny.sh            # -> build/ink_ref/, verifies hashes
python3 -I tests/ink_ref/check_hashes.py build/ink_ref                    # re-verify later
python3 -I tests/ink_ref/check_hashes.py build/ink_ref --write            # after an INTENDED change
```

Expected (and hashed): plan_ref vs HF worst intermediate rel err ~3.9e-5, logits max|diff| ~1.0e-4, min cos
0.99999988, top-1 equal at all 24 positions; **np_forward (tiny.gguf, f32) vs HF: worst per-application rel err
2.2e-5** (3.2e-5 with `--split 16`), messages and top-k expert ids equal, min cos 0.99999988. The bf16/q8_0 GGUFs do
NOT track `ref.npz` (the chaotic tiny router flips experts): compare a C run against `np_forward.py` on the SAME
file, not against `ref.npz`.

## the C engine's Inkling gate (INK.3)

```sh
python3 -I tests/ink_fwd_check.py            # builds nothing; needs ./gwenedeg, ./gwenedeg-generic and the tiny files
```

Runs the tiny model through the C engine and checks: the logits bit-identical over `-b 1 / 7 / 64`, 1 / 4 threads and
the generic build; every application's output rows (the C engine's `GWENEDEG_INK_DUMP=<prefix>` files, `appNN`) against
`np_forward.py --dump`, cos >= 0.9999; the logits against `np_forward.py`'s, cos >= 0.9999 and the top-1 at every
position; `tiny_q8.gguf` / `tiny_bf16.gguf` consistent between `-b 1` and `-b 7`. KV type: `-k f32` (an f16 / bf16 / q8
cache's rounding is a second difference on top; the path identity holds for every type too).

## the real file (never load it; pread only, keep runq-day running is fine at 235 MB, nice it)

```sh
GGUF=/opt/projects/tools/inkedeg/models/Inkling-2-Mini-GSQ-RCO-GGUF/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf
python3 -I tests/ink_ref/np_forward.py $GGUF OUT --ids 371,151451,149879,151194,149884   # "The capital of France is"
```

Expected: ~80 s on 2 threads; next-token top-1 **` Paris` 27.46** (then ` ________` 25.67, ` in` 25.52);
`OUT/logits.npy [5, 200058]`, `app_out.npy [48, 5, 2304]`, `top10.txt`. "Hello" = `--ids 32269` (top-1 `,` 26.89,
30 s). Saved session outputs (reference for the C engine until it has its own):

| file | sha256 |
|---|---|
| `/var/tmp/inkedeg-ref-hf/real-out/france5_logits.npy` | `9f24498babdb7714d986a8c5391bbb2a8346a85012c13a5c38b71d85c805307e` |
| `/var/tmp/inkedeg-ref-hf/real-out/hello_logits.npy` | `d400e548ef166d48e294ef9bce72c4eb1bdaee9586b0f591bf1fd1e909e35c98` |
| `/var/tmp/inkedeg-ref-hf/real-out/france5_app_norms.npy` | `a8621f3091b28dc97619204ddd6d6ae9a71aceafbde6d5c3f88095e1e2644931` |
| `/var/tmp/inkedeg-ref-hf/real-out/hello_app_norms.npy` | `83c7ee151764998fc047c70b8107249439c59823139b056444b57a8e3b73aa2a` |

Comparing the C engine against them (the INK.3 real-file gate: cos >= 0.999, top-1 >= 60/62 on a 62-token prompt):

```sh
gwenedeg $GGUF -c 4096 -m logits -b 64 -i "The capital of France is" -o /tmp/eng.bin
python3 -I tests/ink_ref/compare_logits.py /tmp/eng.bin /var/tmp/inkedeg-ref-hf/real-out/france5_logits.npy \
    --min-cos 0.999 --min-top1 0.95 --max-kl 0.1
```

## layout evidence (real file vs the original checkpoint; already run, all OK)

```sh
python3 -I tests/ink_ref/fetch_orig.py /var/tmp/NEW-EMPTY-DIR       # ~4.7 MB of range requests
python3 -I tests/ink_ref/check_layout.py $GGUF /var/tmp/NEW-EMPTY-DIR
```

Expected: 25 `OK` lines, no `DIFF`; A2: fraction of gate_up rows matching the converter's de-interleave = 1.0000
(min cos 0.987). This settled A2 (gate rows 0..1151, up 1152..), A5 (`loop_msg_query` rows = q,k,v,ffn) and the conv
tap order (tap index 3 = current everywhere) in the real file, bit-exactly.
