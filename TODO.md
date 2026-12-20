# TODO

Open work on Gwenedeg: concrete next steps only. Speculative directions are in [IDEAS.md](IDEAS.md), current
limitations in the [README](README.md#limitations), and finished work in the git history (the step-by-step
development log that this file used to hold: [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md#history)).

The rules for every change: logits stay bit-identical across paths (batched and sequential, any thread count, SIMD
and generic kernels, a request batched or alone), and a change of numerics must pass the logits-vs-HF thresholds
(`make test`, [tests/README.md](tests/README.md)). Numbers below are from the shared 16-vCPU AMD EPYC Genoa VM of
[BENCHMARKS.md](BENCHMARKS.md) (run-to-run noise ±15-30%) unless noted.

## Qwen3.8-27B with speculative decoding (the current target)

(The use it serves: the next section, agentic development at 96k context.)
Decode Qwen3.8-27B (`qwen35`, 64 layers, r = 3, untied, an MTP block) at ~13-18 tok/s on the dev box with
Qwen3.5-0.8B as the draft, the output **exactly** plain decoding's (tokens, greedy and seeded, and each emitted
token's logits bits). Facts, measurements and decisions: [docs/notes/qwen38-speculative.md](docs/notes/qwen38-speculative.md).
Added rule for this section: speculative output == plain output (tokens + a hash of each emitted token's logits).
The preparation is done (2026-10-27: the regression net `tests/compare_bins.sh REF_DIR NEW_DIR` over every model
family incl. Qwen3.5 and the synthetic r = 2 / 3 / 27B-shaped models; two models in one process; checkpoint sets and
`rq_seq_checkpoint_rows`; the memory estimate, `--mem` and the page-cache drop; `rq_gen_start` / `rq_gen_step`, top-k
and `general.sampling.*`; the file's specifics: the MTP block validated and skipped, F32 `ssm_alpha` / `ssm_beta` in
fp32, the 3.8 chat template with its reasoning effort; the verify-pass cost: small segments through the decode-rows
worker, a 4-row segment 1.20-1.29x a decode step), and so is S1, the loop (`rq_generate_spec` / `rq_spec_run`,
`src/spec.c`; CLI `-D` / `-G` / `--tau`; exact on Qwen3 and Qwen3.5, tested in `make test`'s `spec` group; Qwen3-1.7B
+ 0.6B Q4_K_M: 1.15-1.5x at k 3, [docs](docs/notes/qwen38-speculative.md#the-loop-s1)), and so is S7, the 27B bring-up
(Unsloth's Q4_K_M: 16.3 GiB of RSS, the load estimate within 0.3%; logits vs its numpy reference cos 0.9999, top-1
62/62; plain 8.7 tok/s, with the 0.8B Q4_K_M draft 13.2-14.1 tok/s thinking on, 16.6-17.2 off, 8 threads, every output
plain decoding's; a checkpoint per verify row 2.2 ms (S3's cost); the opt-in `3.8-27b-q4km` of the `models` group;
[docs](docs/notes/qwen38-speculative.md#the-27b-bring-up-s7)), and so is S8, the server (2026-10-28: `gwenedeg serve --draft FILE`
and / or `--lookup N`, the guesses verified in the engine's batched passes, the draft's steps in its own batched passes,
Qwen3.5's checkpoints per verify row transient next to the slot's G5 budget; outputs exactly plain decoding's,
`server_test.py --spec` in the `spec` group; the auto policy of G7; `timings.speculative`;
[docs](docs/server.md#speculative-decoding-todo-s8-g7)): each step below keeps `make test` green and compare_bins
identical where it promises no output change. **Disk and RAM:** ~29 GB free with the 27B Q4_K_M and Q3_K_M downloaded (`models/Qwen3.8-27B-GGUF`, sha256
checked; 2026-10-28), `models/` ~59 GB; `/tmp` is a 16 GB tmpfs (RAM: no models or venvs there); check `df` / `MemAvailable`
before every download or 27B run, keep >= 15 GB of disk free (the 4B / 1.7B HF checkpoints were removed: they only
regenerate committed goldens, re-download their pinned sets), and use `flock /tmp/cwayn-bench.lock` for timings
(several agents share the box).

Steps:

- [ ] **S5. The speculative loop on Qwen3.5.** Target Qwen3.5-4B Q8_0 + draft 0.8B (~6 GB), a checkpoint per row on both.
  Expect ~1.3-1.6x (a 0.8B guess costs ~18% of a 4B token). The loop already handles hybrid sequences (S1: a
  checkpoint per verify row on the target and per draft step on the draft, k + 2 slots, the target's checkpoints
  restored afterwards; `spec_api/qwen35/*` on the 0.8B Q8_0 + Q4_K_M pair, every rollback exact, and the CLI's
  `spec_cli/q35_*`). Left: `api_test --spec` and the CLI cases on the 4B + 0.8B by hand (both builds), the
  tok/s and acceptance there (with the copy cost per row, `bench_verify -c`), and the default k / tau for it (and for
  the 27B: `-G 6 --tau 0.4` was +4-7% over the default `-G 3` there). Done when outputs equal
  plain decoding bitwise (greedy, seeded, thinking on / off) and tok/s + acceptance are recorded.
- [ ] **S9. The MTP drafter** (`blk.64`, same file; validated at load into `RqModel.mtp`, `MtpBlock`: pointers into
  the mapping, to convert / repack when the drafter is built). The target's last hidden state + the next token's embedding ->
  `eh_proj` -> one full-attention layer with its own KV cache -> the shared output (~9-10 ms per guess for the 1 GB
  classifier; a vocabulary subset is fine, exactness does not care which guesses). Needs the final hidden state per
  row from the verify pass (a new `rq_forward_batch` output). Measure acceptance first; keep whichever draft gives
  more tok/s (the 0.8B Q4_K_M at S7: ~6.5 ms per guess, 13.2-14.1 tok/s thinking on, 16.6-17.2 off).
  - **Status (2026-11-08, branch `s9-mtp`, plan `PLAN-S9-mtp.md`):** S9.0, S9.0b, S9.1, S9a, S9w and **S9b done**: the
    CLI's `-D mtp` (`--mtp-vocab N`) and the API (`rq_generate_spec` / `rq_spec_run` / `rq_prefill_spec` with the
    target's MTP view as the draft, in lockstep; `RqSpecOpts.guess_hook` / `prior`, `RqSpecStats.mtp_rows` /
    `mtp_approx`); output == plain decoding on every case (spec group: `spec_api/mtp_synth*`, `spec_mtp/*`, the
    `mtp_lockstep` check after every run). On Qwen3.5-0.8B with its own block (the opt-in test file) as target and
    draft: 64 / 64 outputs == plain, 42-79% of the guesses accepted, 2.2-3.5 tokens per pass at k 2-4, 0.87-1.24x plain's
    tok/s on that small model (docs/notes/qwen38-speculative.md, "The loop"). `gwenedeg serve --draft mtp` runs since S9c.3
    (2026-11-09, docs/server.md), its view loaded from `--kv-disk` to the prompt's prefix and in the `--admit` terms
    since S9c.4; S9c.5 (2026-11-09) added the tools of the 27B's measurement in the server (`scripts/s9_gate.sh --server`,
    `scripts/s9c_bench.py`, `bench/s9c/`; the commands in docs/notes/qwen38-speculative.md, "In the server (S9c)") and the
    trained 0.8B block's whole `--spec mtp` group (`models/3.5-0.8b-mtp/server_spec/*`). **S9c.G done (2026-11-10,
    10:20-13:30Z, saluki down; 0a32bdc's `./gwenedeg`, `--repack` off; `--kv-mem 6` for both, 7 closed): DEPLOY** by the
    plan's rule (docs/notes/qwen38-speculative.md, "In the server (S9c)"). ISTA IQ3_S-mtp, 14 threads, `ista-iq3s`'s flags;
    A = `--draft mtp -G 6 --tau 0.5`, B = the 0.8B Q4_K_M `-G 5 --tau 0.4`:
    - G1: `--spec mtp --quick --one-server` 13 / 13 (== plain; `mtp_approx` 0 on 42 replies; `mtp_lockstep` 8 of 42
      dumps, `--mtp-dump-max 8`), `--disk --draft mtp --one-server` 11 / 11 + SKIP `disk/lock`; `servers at once: max 1`.
    - G2 (A B A B A B, `--short --think 1,0`): 192 hashes equal; medians A / B: 1 client thinking on **16.35 / 14.39
      (1.136)**, off **18.50 / 15.68 (1.180)**, 4 clients on **19.68 / 19.52 (1.009)** (3 of 4 run at once at 6 GiB);
      70-73% vs 63-64% of the guesses accepted; the view's B 1.0-1.1% of the step time.
    - G3 (32k, 3 turns): warm turns 2-3 **254.3 / 260.1 s (0.978)**; A decodes +28-29%, prefills +12-16% (the view
      follows); auto never took the 0.8B at 32k+ (B = plain + lookup); the view's guess 6.2 ms at 32-40k.
    - G4: leases A 1.81-1.86, B 1.87-1.93 GiB; VmHWM A 17.04-17.10, B 16.59-17.14 (G3: 14.77 / 14.20); the scope's
      peak <= 17.53 GiB (estimate 18.09 / 18.01, cap 19.09 / 19.01).
    - S9c.6 not triggered (A is 1.136 B; B's time < 3%). The setting for `ista-iq3s`: `--draft mtp -G 6 --tau 0.5`
      (S9c.D, the user's call). Open: `mtp_pass`'s dangling `else` (a spurious `-v` "view's pass failed ... ok" line
      per finished request, a real failure unlogged; logging only).
    **S9d.1 done (2026-11-09):** `scripts/s9_gate.sh` (the 27B gate: the estimate from metadata, the servers' `/health`
    margin and the timers that start one, a capped scope without swap, the watchdog, the bench lock) and
    `build/spec_sweep` (`make spec-sweep`: settings x S7's prompts in one process, every output checked against plain);
    the 0.8B-mtp through the gate: 80 / 80 runs == plain (docs/notes/qwen38-speculative.md, "The 27B gate"). **S9d.2 done
    (2026-11-09): go** (below). **Open:** S9c (the server; needs the user's OK, and for production an MTP file: the
    Saluki MTP variant below, the live Saluki IQ2-mix has no block); on the 27B `--spec auto` with the MTP (the prior
    0.8 unverified there), long contexts (S9w's costs only), Qwopus' block, llama.cpp's comparison (PLAN 8 item 6).
  - **S9d.2, the 27B's acceptance (2026-11-09, a window the user opened: saluki stopped, no gwenedeg server up):** every job
    through `scripts/s9_gate.sh --until 21:30`, `build/spec_sweep FILE -c 4096 -n 256`, 8 threads, S7's 4 prompts, box
    load 5-10 from other jobs (plain 7.2-8.1 tok/s on IQ3_S-mtp, 8.4-8.6 on the Q4_K_M; a nightly dry run's 27B server
    up 07:19:56-07:20:38Z and from 07:48:00Z, between / after the jobs, overlapping none). **172 / 172 runs == plain** (164 speculative, 128 with the MTP),
    `mtp_approx` 0. Tok/s, mean of the 4 prompts (docs/notes/qwen38-speculative.md, "The 27B's acceptance and the go"):
    | target, mode | plain | 0.8B `-G 3` | 0.8B `-G 6 --tau 0.4` | MTP `-G 3` | MTP `-G 6 --tau 0.5` |
    |---|---|---|---|---|---|
    | IQ3_S-mtp, greedy, thinking on | 7.96 | 9.95 (2.39 per pass) | 11.12 | 12.39 (3.01) | **12.85** (+16%) |
    | IQ3_S-mtp, greedy, thinking off | 8.00 | 12.83 | **14.28** | 13.61 | 13.77 (-4%) |
    | IQ3_S-mtp, seeded, on / off (100k subset) | 7.64 / 7.64 | | 10.34 / **13.41** | 11.21 / 13.13 | **12.05** (+17%) / 13.15 |
    | Unsloth Q4_K_M, greedy, thinking on | 8.46 | 13.13 | 14.07 | 15.23 (16.10 with 100k) | **17.08** (100k; +21%) |
    - Acceptance first: MTP k 3 3.01 tokens per pass (67% of the guesses, p 0.81 in S9w's model; go line 0.79 full) vs
      the 0.8B's 2.39 (p 0.66, its per-prompt numbers as at S7); predicted with S9w's costs +20%, measured +25% (12.48
      vs 10.02). The box's step was 128 ms, the 4-row verify 1.73 steps (Unsloth's 1.44), a guess 7.6-8.7 ms full /
      5.3-6.2 with 100,000.
    - **Go** (PLAN-S9-mtp.md 8): thinking on, the best fixed settings, +16% greedy (per prompt +12 / +9 / +27 / +12%), +17%
      seeded, +21% on Unsloth's Q4_K_M (every prompt ahead, +19-24%; at `-G 3` each +16%, +23% with 100k). Thinking off the
      0.8B is even or ahead (its long runs on code); long contexts and `--spec auto` with the MTP not measured on the 27B.
      Small sample: 4 prompts x <= 256 tokens, one run per cell, a loaded box (step 128 ms, not ~91).
    - `--mtp-vocab`: 100,000 accepts as 151,643 (tokens per pass -0.8% thinking on / -1.6% off vs all; 65,536 -1.9 /
      -4.1%) and gives the most tok/s: **the CLI's default** when the vocabulary is larger (`RqMtpOpts.vocab` 0 stays all).
      `RqSpecOpts.prior` for an MTP view: **0.8** (p at k 3: 0.81 / 0.76 greedy / seeded on, 0.88 / 0.85 off; was 0.7).
      `-G` stays 3; recommended `-D mtp -G 6 --tau 0.5` (+4% over `-G 3` thinking on).
    - BF16 `ssm_alpha` / `ssm_beta` == the F32 rewrite on the real file: `-m logits` of `...IQ3_S.gguf`,
      `...IQ3_S-f32ssm.gguf` and `...IQ3_S-mtp.gguf` byte-identical.
    - Gate per job (wall; the scope's peak / estimate / cap GiB): acceptance 5 min 18 s, 12.76 / 13.87 / 14.87; sweep
      30 min 51 s, 13.32 / 14.37 / 15.37; subsets 16 min 15 s, 12.61 / 13.52 / 14.52; seeded 12 min 38 s, 13.66 / 14.37 /
      15.37; logits 14-15 s each, 11.59 / 11.54 / 12.54; Unsloth 7 min 38 s, 18.16 / 18.78 / 19.78. Load 11-17 s.
    The commands (`G=models/Qwen3.8-27B-GSQ-RCO-GGUF/Qwen3.8-27B-GSQ-RCO`, `D8=models/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q4_K_M.gguf`,
    `export OMP_NUM_THREADS=8 TMPDIR=/var/tmp`; `scripts/s9_gate.sh --dry ...` first):
    ```
    scripts/s9_gate.sh --until 21:30 -- build/spec_sweep $G-IQ3_S-mtp.gguf -c 4096 -n 256 -r 1 -D $D8 -S plain -S "mtp -G 3" -S "draft -G 3"
    scripts/s9_gate.sh --until 21:30 -- build/spec_sweep $G-IQ3_S-mtp.gguf -c 4096 -n 256 -r 1,0 -D $D8 -S plain -S plain \
      -S "draft -G 3" -S "draft -G 6 --tau 0.4" -S "mtp -G 1" -S "mtp -G 2" -S "mtp -G 3" -S "mtp -G 4" -S "mtp -G 6" \
      -S "mtp -G 6 --tau 0.3" -S "mtp -G 6 --tau 0.5"
    S="mtp -G 6 --tau 0.5"; scripts/s9_gate.sh --until 21:30 -- build/spec_sweep $G-IQ3_S-mtp.gguf -c 4096 -n 256 -r 1,0 \
      -S "$S" -S "$S --mtp-vocab 65536" -S "$S --mtp-vocab 100000" -S "$S --mtp-vocab 151643" -S "mtp -G 3 --mtp-vocab 100000"
    scripts/s9_gate.sh --until 21:30 -- build/spec_sweep $G-IQ3_S-mtp.gguf -c 4096 -n 256 -r 1,0 -t 1 -p 0.95 -K 20 -s 42 -D $D8 \
      -S "draft -G 6 --tau 0.4" -S "mtp -G 6 --tau 0.5 --mtp-vocab 100000" -S "mtp -G 3 --mtp-vocab 100000"
    for f in IQ3_S IQ3_S-f32ssm IQ3_S-mtp; do scripts/s9_gate.sh --until 21:30 -- ./gwenedeg $G-$f.gguf -m logits -c 512 \
      -i "The capital of Australia is" -o /var/tmp/s9d2/$f.bin; done   # then cmp
    scripts/s9_gate.sh --until 21:30 -- build/spec_sweep models/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_K_M.gguf -c 4096 -n 256 -r 1 \
      -D $D8 -S plain -S "draft -G 3" -S "draft -G 6 --tau 0.4" -S "mtp -G 3" -S "mtp -G 3 --mtp-vocab 100000" \
      -S "mtp -G 6 --tau 0.5 --mtp-vocab 100000"
    ```
  - **Acceptance measured (2026-11-08, llama.cpp cf34d31 `--spec-type draft-mtp` vs `draft-simple -md` the 0.8B
    Q4_K_M; k 3, thinking on, T 0.6 / top_p 0.95 / top_k 20, 12 threads, CPU):** MTP 410 / 765 drafted tokens accepted
    (54%) vs the 0.8B 233 / 714 (33%), MTP ahead on each of the 4 prompts (38-70% vs 25-42%; LCB medium + 2 coding
    prompts, 96-192 tokens). Small sample (the details are in our benchmark harness's notes, not in this repo). llama.cpp's speed there
    is no guide (plain 3.5 tok/s vs gwenedeg's 11 on the same IQ3_S; its verify batch costs ~k steps, so no draft helped).
    Published, GPU: Qwopus3.8-27B-Flash-V2 card 80.7% (MTP) vs 66.1% base; Qwen3.5-27B n 1/2/3 -> 49/66/74%.
  - **Expected here (costs measured at S9w, 2026-11-08, on full-width synthetic files, 8 threads; the acceptance:
    S9d.2 above, p 0.81 at k 3 full, the go line's 0.79 met):** a guess (a one-row MTP pass) costs ~9 ms with the full vocabulary and ~5.7 ms with
    `--mtp-vocab 100000` on IQ3_S-mtp (Q4_K classifier) at short context, 11.9 / 9.3 ms at 98k (f16 MTP cache; q8 is
    slower there); Unsloth's Q6_K classifier ~9-10 / ~6. On IQ3_S-mtp at k = 3, thinking on, against the 0.8B's ~18.0
    tok/s (S7's `-G 3` mean of 2.53 tokens per pass, measured on the Q4_K_M target): p 0.70 / 0.75 / 0.80 per guess
    gives 18.4 / 19.9 / 21.5 tok/s (+2 / +11 / +19%) with the 100k subset, 17.2 / 18.6 / 20.0 (-4 / +3 / +11%) with
    the full vocabulary; even at p ~0.68 (subset) / ~0.73 (full), +10% at ~0.75 / ~0.79. The 100k subset covers 99.9% of pi sessions' reply tokens (99.82% of the 27B's own answers). Prompt: the
    MTP follows every chunk, +1.9% at short context, +5.0% at 98k, +4.3% for a cold 96k prefill. Memory: no 0.8B
    weights nor its 708.7 MiB draft sequence per slot, against one attention layer's KV (4 KiB per position) per slot.
    k and tau swept at S9d.2 (above: `-G 6 --tau 0.5` the best fixed setting, +4% over `-G 3`). Tables:
    docs/notes/qwen38-speculative.md, "The MTP drafter (S9)".
  - **Test files:** `models/Qwen3.8-27B-GSQ-RCO-GGUF/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf` (ISTA-DASLab, 12.1 GB, sha256
    58fd8267...; downloaded). Its `blk.64` (15 tensors: attn q/k/v/output, ffn gate/up/down, `nextn.eh_proj` all Q6_K;
    norms incl. `nextn.enorm` / `hnorm` / `shared_head_norm` F32) is a full block with its own FFN. Its trunk's
    `ssm_alpha` / `ssm_beta` are **BF16**, which `gguf_matrix` refuses: either rewrite the file with
    a BF16-to-F32 GGUF rewriter (exact, streaming; a local tool, not in this repo; done for the non-MTP IQ3_S as
    `...IQ3_S-f32ssm.gguf`, launch-server config `ista-iq3s`) or accept BF16 there (widened to F32 at load). Also
    with MTP blocks: Unsloth's `Qwen3.8-27B-Q4_K_M.gguf` (already here, the S7 target), Qwopus
    (`models/Qwopus3.8-27B-Flash-V2-GGUF/...-MTP-Q4_K_M.gguf`, launch-server `qwopus`) and the Saluki MTP variant below.
  - **Reference implementation:** llama.cpp at cf34d31 (`common/speculative.cpp`, the MTP
    draft context; merged in PR #22673). End-to-end check: a LiveCodeBench time-boxed night
    (our nightly benchmark harness, not in this repo: tok/s and solved per hour against the 0.8B draft).
- [ ] **S10. Seed-coupled drafting at temperature > 0.** The draft samples its guess with the target's next uniform
  draw u_j (known from a copy of the target's RNG: `rq_seq_rng` + `rq_rng_f32`) and the same settings, instead of its
  argmax: more accepted guesses (up to sum min(p, q)), output unchanged. Measure first with the API's `top_logprobs`
  = 20 (`scripts/spec_accept.py gen --top-logprobs 20`). Top-k is in the sampler (`rq_sample`'s exact order,
  `src/gwenedeg.h`). The guess is `draft_pick` in `src/spec.c` (S1: argmax; at temperature 1, k 3, the 1.7B accepted 64%
  of the 0.6B's guesses against 77% greedy).

RAM for the 27B runs (decided 2026-10-27): the parcolab, billing and triominos-server containers are stopped
for the runs (`docker compose -p NAME stop`; `start` brings them back), which leaves ~24 GB available: the Q4_K_M
file (measured at S7: 16.3 GiB of RSS alone, 17.4 GiB with the draft and its checkpoints; `api_test` on it alone
22.4 GiB) at short and medium contexts; the Q3_K_M (`3.8-27b-q3km`, 13.3 GB of RSS) for the 96k sessions with the
draft (G3, next section). Keep other jobs small while a 27B run is going.

## Agentic development at 96k context (pi), on Qwen3.8-27B

The use the 27B work is for: an agent harness such as pi (`openai-completions` provider: streamed chat completions
with tools, `reasoning_effort` / `chat_template_kwargs`, usage in the stream) driving `gwenedeg serve` with Qwen3.8-27B
and its draft. A context window of **96k tokens** is the minimum. A session grows by **2-3k tokens per turn** (tool
results, file contents) followed by a reply (reasoning, then a tool call or a code edit). When the context nears
the window, pi compacts: it summarizes the old messages in a separate request (the conversation serialized as text,
reasoning omitted, tool results cut to 2,000 characters: no prefix to reuse) and continues with the system prompt +
the summary + the last `keepRecentTokens`. Every item keeps the project's rules (bitwise paths; speculative == plain).

Where it stands (measured 2026-10-28 on the 27B: G3's gate, G0's replay and long-context costs, G2's retrieval, all done; the setup and its numbers in docs/server.md, "Qwen3.8-27B
with pi"; the measurements in docs/notes/qwen38-speculative.md, "Q3_K_M: the quality gate", "Long-context costs", "Agent
sessions"):
- **Memory: fits.** The agentic file is the **Q3_K_M** (G3's gate: top-1 = the API model's 96.5 / 94.5% thinking off /
  on against the Q4_K_M's 98.4 / 96.9%, perplexity +2.7%, KL 0.029 from the Q4_K_M on pi sessions' replies): Gwenedeg's
  estimate at `-c 98304` with 3 checkpoints 19.45 GiB + the 0.8B draft at that context 2.03 + the verify rows'
  checkpoints 0.66: ~22.1 GiB of ~24 available. The Q4_K_M: ~25.1 GiB with the draft (no), ~23.0 without it (~1 GiB
  to spare).
- **Prefill per turn** (16 threads, `-k bf16-dot`): P / 67.5 + 0.19 us x P x (L + P / 2) s, within 0-11% of every replayed
  prefill: a 2.5k-token chunk at ~90k ~80 s (8 threads ~140 s); a 2,560-token chunk at 98k 86 s (f16: 123 s).
- **Decode**: plain 6.9 tok/s at 98k (16 threads; 5.7 at 8), 8.5-9.3 at 16-32k; with speculation in the server 8.1-13.9
  tok/s at 21-81k (the lookup; the replay's probes), 15-23 at 2-3k (the draft; a live pi session).
- **Compaction** (one at 84k, `keepRecentTokens` 8,000): ~12.4 min (a 30k-token summary request 8 min, the next request
  from 0 4 min, its system block included: one slot).
- **Tools:** a live pi session on the 27B (read / bash / edit / write, thinking medium) finished a small coding task (a
  function, its tests, the test run: 7 / 7 pass) in 6 requests and ~80 s.

Goal, against the measurements: a 96k session with the draft fits with >= 2 GiB to spare (~2 GiB: met, barely); a
2.5k-token turn at 90k prefills in ~1 min (~80 s at 16 threads); decode >= 8 tok/s at 90k with speculation (8.1-8.7 at
66-81k when the lookup matches, 6.9 plain at 98k: not on reasoning text); no turn re-prefills more than its new tokens
plus the last reply (met: 46 of 52 tool turns exact, none beyond).

- [ ] **G3 leftovers: memory beyond the Q3_K_M.** (The quality gate is done: the Q3_K_M is the agentic file, the
  Q4_K_M the reference and the choice where it fits; docs/notes/qwen38-speculative.md, G3.) The ~2 GiB to spare are thin on a
  shared box, and the Q4_K_M at 96k with its draft needs ~3 GiB more:
  - The 8-bit / 4-bit KV cache is in (`-k q8`, `q4` = 8-bit K + 4-bit V, `q4k4`, each also `-dot`; docs/kv-quant.md):
    K and V Hadamard-rotated (instead of per-tile scales: the scales stay per position, so no path dependence),
    per-32-dim bf16 scales; the Q4_K_M at 98k 22.37 -> 19.56 GiB with `q8-dot`; KL on Qwen3.5-0.8B: `q8` +5% (the
    16-bit types' range), `q4` ~6x, `q4k4` ~7x; Qwen3 cannot take 4-bit K. Left: (a) G2's retrieval at ~84k on the
    27B with `q8-dot` / `q4k4-dot`, and the KL between its f16 and quantized caches (gwenedeg vs gwenedeg); (b) a fused kernel
    (each block is dequantized into scratch first: at decode as many instructions as the attention's; int8 K against
    a quantized q with VNNI, the scales per ATT_DC chunk, V's folded into the softmax weights); decode at 64k on
    Saluki is only ~5-20% faster today; (c) NEON's own conversion (it runs the generic C one).
  - The draft's own cost: its sequence at 96k (1.23 GiB) and its attention there. Its guesses never change the output,
    so it can run on a shorter recent window (measure the acceptance lost). At long context the server used only the
    lookup in the replay (G7 (a)): if a live session confirms the draft adds nothing past ~32k, a draft window of ~32k
    frees ~0.8 GiB.
  - The checkpoint budget: 150 MiB each for the 27B; `--checkpoints 3` is enough for Qwen3.8 (the header, the system
    block, the reply's end).
- [ ] **G4 leftovers: prefill attention against a long cache.** (a) and (b) are in (`082511f`, `-k bf16-dot` as an
  option; docs/notes/qwen38-speculative.md, "G4", "G4 (b)"). On the 27B (G0's run, the Q3_K_M): the 2,560-token chunk at 98k
  123 -> 86 s at 16 threads, 208 -> 148 s at 8 (1.41-1.43x the whole chunk); G2's retrieval at 88k passes with it. Left
  for the goal's ~1 min: the matmul part (38 of the 86 s at 16 threads; the Q3_K kernels' prefill is ~6% slower than
  the Q4_K_M's), an fp32-free softmax (a change of definition), and the KL at 64k-98k positions (the long group's golden
  keeps 576 ids per position). Not the default: `bf16-dot` stays opt-in (docs: the setting for the 27B's sessions).
- [ ] **G5 leftovers: re-prefill and compaction.** G5 is done (docs/server.md and docs/notes/qwen38-speculative.md,
  "Agent sessions"). Measured on the 27B (Q3_K_M, 16 threads): every tool turn prefills its new tokens, or those plus
  the previous reply's last few; a compaction at 84k with `keepRecentTokens` 8,000 costs ~12.4 min. Left: (a) the reply's
  own tokens for its span of the next prompt when the text matches (no re-prefill after a non-canonical sampled token
  or an empty reasoning; but the prompt is then not the canonical tokenization and the output depends on what was
  cached: opt-in only, if at all); (b) a pinned system-block cache outside the slot pool for one-slot setups (the 27B
  at 96k has one slot: the summary request takes it and the next request prefills the system block again, ~2 of the
  12.4 min; ~0.7 GiB for 8k tokens, which the memory above does not have yet; **in on disk instead**: `--kv-disk DIR`
  saves the session's slot before the summary request takes it and loads the system block back from the file, and
  the whole session after a restart: docs/server.md, "KV cache on disk"; measured on the 27B Q4_K_M at 27k: the system
  block back in 0.12 s, the session's next turn in 0.6 s instead of ~7 min, == a fresh prefill; a 98k session ~6.6 GiB,
  ~2.2 s to save, ~1.6 s to load); (c) pi-side: a
  `session_before_compact` extension summarizing without reasoning or with a smaller model (pi has no per-task model
  setting); `keepRecentTokens` 8,000 is in the documented setup.
- [ ] **KV cache on disk: leftovers** (`--kv-disk`, docs/server.md). (a) Measured on the 27B at 27k (Q4_K_M, the
  Q3_K_M was not on the box): left, a live pi session with a real compaction at ~84k, with the draft (its file beside
  the target's). (b) The I/O in the background (a thread of its own, the
  slot held while it runs) if the pauses show up with several slots running. (c) Load only the blocks past a slot's
  common prefix with the file (today a load replaces the slot's sequence; the margin rule keeps it from reading much
  for little). (d) The 8-bit KV cache (G3) halves the files and the I/O.
- [ ] **G6 leftovers: prompt lookup.** Prompt-lookup drafting is in (`--lookup N [--lookup-min M]`, with or without
  `-D`; exact; docs/notes/qwen38-speculative.md, "Prompt lookup": ~1.5 tokens per pass on agentic replies, 2.8-3.9x on edits
  that return the prompt's code; in the server and chosen per pass since S8 / G7; on the 27B's replay 47% of its guesses
  accepted at 21-81k). Left: tool schemas whose old / new text are plain string parameters (pi's `edits` array is
  JSON-escaped, so multi-line old text does not match the raw file text in the context: a pi-side change or a custom
  edit tool).
- [ ] **G7 leftovers: speculation at long context.** In (2026-10-28, docs/notes/qwen38-speculative.md, "In the server (S8)
  and the choice by position (G7)"): `gwenedeg serve --spec auto` and `gwenedeg --spec auto`. On the 27B (Q3_K_M, `bf16-dot`, 16
  threads): `bench_long -D`'s choice from the measured passes, the model k 3 up to 32k (x1.38-1.49), k 1 at 64-98k
  (x1.24 / x1.17), a 4-token lookup match 3 guesses (x1.47-2.10); in the server the replay's probes (256 tokens) at
  21-81k used the lookup only (805 / 1,699 accepted, 8.1-13.9 tok/s), a live session at 2-3k the draft (15-23 tok/s).
  Left: (a) the draft at 64-98k in a live session (the probes' `max_tokens` of 256 never paid for its catch-up of
  21-81k tokens; pi's 16,384 should: measure its gain there, and the acceptance on the 27B's own agentic replies (G0
  (c)'s proxies were other models' replies)); (b) the calibration: the attention slope at the default 8,192 positions
  is within the noise of the 27B's ~90 ms step (4 `bench_long` runs: 0.38-2.40 us per position for the first row against
  ~0.6 measured), and twice (once at `--spec-calibrate 32768`) the measurement fell under 10% of the estimate and the
  estimate was used (2.40 us: KV at 60 GB/s + 0.3 TFLOPS, ~4x the 27B's); calibrate at the target's context, take the
  slope from several positions, or fit the estimate's constants per box; and the online correction scales each model's
  whole cost by one ratio, so f(R)'s shape and the slope stay as calibrated; (c) the draft's prompt catch-up runs with
  the prefill (+~20 ms TTFT on short prompts with the 0.6B draft, more on long ones): defer it, or bound it by the
  expected reply length as the decode-time catch-up is; (d) adaptive length in auto (the draft's top-1 probability per
  guess, as tau, instead of the geometric p only); (e) S10's seed-coupled draft would raise p at temperature > 0, which
  the policy would then pick up.

## Qwen4-35B-A3B (qwen4exp): breakthrough experiments (`f1e1be7`, 2026-12-18..20)

`f1e1be7` prototyped opt-in experiments around `qwen4exp` (and Qwen3.5). Live Zen 4 measurements on
`Qwen4-35B-A3B-UD-IQ4_XS` (`--repack -k q8-dot`) showed only the AVX-512 Q8_0 repack tile (`NC=12 -> 8`, 378 -> 529
GOPS/core, bit-exact), the L1 anti-conflict skew (`src/q4t_kern.h`), and `--spec-sample` (lossless Leviathan/Chen
speculative sampling) earned their keep. `GWENEDEG_MOE_FUSE`, `RQ_BATCH_MAX=4096`, `GWENEDEG_MOE_TOPP`/`MINK` (+3.1%
PPL, 0.147 nats KL at 0.90 for +4% decode), and `--spec-tree` (diverged from plain decode and 44% slower at 29.4 vs
52.6 tok/s because 9 tree rows activate ~2.5x more unique experts in a 512-expert MoE) were reverted.

- [ ] **Optional: exact speculative sampling in the server.** `--spec-sample` (exact Leviathan/Chen accept and
  residual resample, `RqSpecOpts.stochastic`) is CLI-only: `src/engine.c`'s batched speculative loop still accepts
  by equality with the draft's greedy guess. Measured on Qwen4 (256 tokens, t=1.0 p=0.95, `-D mtp -G 4`): at matched
  `--tau 0` K=20 35.7 tok/s (2.02 tok/pass) vs legacy 35.0 (1.86); at `--tau 0.5` K=0 39.9 (1.97) vs 37.2 (1.83) —
  lossless and about free (`rq_dist_from_logits` / residual cost ~0.07 ms per call at V=248320). Wiring it into the
  engine needs the same dist + accept/residual in the verify rows' sampling rounds (temperature > 0 only).

## Platforms

- [ ] **macOS / NEON after Steps 8-11.** The full suite last ran on the Mac before the library split (Step 8); since
  then the code has only been built there (the server's portability fix, `32826f8`). Untested under clang
  `-ffast-math`: the Step 11 fixes in shared C code (RoPE as `expf(log_theta * x)`, rmsnorm's
  `ss * (1.0f / size)`, `src/forward.c`), the batched-decode changes (NEON keeps the GEMM path: no small-batch
  kernels, `bd_max` 0) and `tests/server_test.py`.
  Done when `make && make test`, `make kq-neon-test` and the server and synth groups pass on an Apple Silicon Mac,
  apart from the known greedy goldens (next item).
- [ ] **arm64 baseline for the text goldens.** On arm64, the tests that compare generated text with goldens
  recorded on x86 fail (8 at the last run: seven `greedy/*` and `chat/multiturn_golden`), because the compilers
  round some float code differently; the logits and bitwise checks all pass. Needs per-architecture greedy
  goldens (`--update-greedy` into a separate file, chosen by `uname -m`). Done when `make test` is green on the
  Mac.
- [ ] **NEON small-batch kernels.** Batched decode on AArch64 runs the prefill GEMM, whose per-call tile unpacking
  makes passes of 2-8 rows slow. M1 Pro, 0.6B Q4_K_M, 8 threads (2026-10-25, before the 16-bit KV cache): one
  decode step on the GEMV took 5.4 ms, a GEMM pass of 2 or 3 rows 7.6-8.2 ms. The AVX-512 version (`smb512_rows`
  in `src/kernels_avx512.h`) is 2.3x the GEMM at 1 row and 1.4x at 4. Port it with the same folds, then enable
  the decode-rows worker (`bd_max`). Done when `kq-neon-test` and the api digests are bit-identical and 8
  sequences give >= 3x the single-sequence rate.
- [x] **x86 without AVX-512 VNNI** (AVX2 + F16C, `3a24e26` + `01fbea4`): bit-identical AVX2 kernels for all 13 i-quants
  (`GWENEDEG_IQ2`, including `--repack` and `--act256`), all 4 K-quants (`GWENEDEG_KQ2`), and all 13 Inkling MoE
  formats (`src/ink_kern.h`), checked by `make iq3s-avx2-test`. On a 32-core Zen 2 (EPYC 7502P, no AVX-512),
  Qwen3.8-27B `IQ3_S` (`--repack --act256 -D mtp`) reaches 33-34 tok/s prefill and 10.6-11.4 tok/s decode
  ([BENCHMARKS.md](BENCHMARKS.md#qwen38-27b-iq3_s-on-avx2-without-avx-512-2026-12-01)).
- [ ] **Windows.** The code paths inherited from qwen3.c (`src/win.c`, the OpenMP region instead of the pool) are
  untested (no Windows toolchain was available), and `gwenedeg serve` is a stub there. A MinGW or MSVC build, plus the
  tests that need no server.

## Performance

- [ ] **Long-context decode: find the real bound.** After 3,000 tokens, decode moves 130-180 GB/s effective (Q8_0
  GGUF, f16 cache: 1.0 GB per token at ~128 tok/s, 8 threads), which is more than the 72-130 GB/s that the
  simple read test (`bench/bw.c`) measures on this VM. Re-measure the bandwidth limit, with a better test such
  as several streams per thread, then profile whether bandwidth or the attention items (8 kv heads x blocks of
  256 positions, after the q / k / v items) bound it. The 27B (G0, 2026-10-28, `bench_long`, the Q3_K_M, `bf16-dot`):
  a decode step at 98k is 146 ms at 16 threads against 83 at 512 positions, 175 / 100 ms at 8: the 6.4 GB of KV read in
  ~63 / ~75 ms, ~100 / ~86 GB/s (with the weights' 13 GB, ~133 / ~110 GB/s per step): the read is the bound there.
- [ ] **KV cache with f16 K and bf16 V.** In f16, `vcvtph2ps` costs ~0-4% of prefill attention (1-3% of a
  1,500-3,000-token prefill), while bf16 converts with a shift (almost free). Measured KL divergence from HF fp32
  on 45.6k tokens: bf16 V alone +0.7%, bf16 K alone +4.4% (on 5 of the 13 pieces), both +2.6%, f16 +0.2%
  (noise). A mixed cache would halve the conversion cost. Done when the logits thresholds pass, the KL stays
  within the noise of f16, and the bitwise invariants hold for the new type (add it to the `kv` group).
- [ ] **Prefill attention balance.** Prefill runs all blocks of a query vector in one work item (one item per
  (row block, kv head)); only single-row blocks are split per 256 positions. Items per (row block, kv head, block
  range) would balance long prompts better. (Measured for G4, a 512-row pass at 98k on synth-27b: the threads are
  busy 98.3% of the attention phase at 8 threads, 94.8% at 16; the passes that would gain are short ones, e.g. a
  turn's last few hundred rows: 100 rows = 17 row blocks x 4 kv heads on the 27B, 68 items for 16 threads.)
  Separately, the blocks still cost ~4-5% of the attention at 3,000 tokens (against a scratch build with
  4,096-position blocks: 1.69 vs 1.62-1.64 s). The arithmetic, including the combine order of `att_combine`, must
  stay as it is.

## Server (`gwenedeg serve`)

- [ ] **Memory admission: the measurements and the default.** `--admit bound` / `chunk` (+ `--admit-yield`) are in
  (2026-11-07, [docs/memory-admission.md](docs/memory-admission.md): the `admit` / `admit_chunk` groups on the 0.6B and
  the 0.8B); not measured. On Saluki (q8-dot, the 0.8B Q4_K_M draft, `-c 98304`; a test port, never the live server's
  `./kv-cache`): (1) `--admit bound --parallel 3 --slots 5`, the 1-3 request benchmark (prompts 600-800, 1,024 tokens):
  total tok/s, `committed` vs the ~16.8 GiB of `worst`, peak RSS vs the estimate; (2) `--parallel 4`: does a fourth
  request pay (compute, not memory, the expected limit); (3) an agent session (`scripts/replay_sessions.py`, 30-90k)
  with short requests beside it: waits, reclaims, the session's re-prefills, `mem_wait_ms`; (4) the same with
  `--kv-disk` (launch-server passes it now); (5) `--admit chunk` with requests without `max_tokens`: admitted at once,
  `renewals` / `swaps` / `paused_ms` per request, swap time vs generation time, the free disk as the limit (and
  `--admit-yield` with a long and a short client). Then decide the default (`worst` until then) and the chunk size;
  record the numbers in the doc's Measurements.

- [ ] **Tool calls, after G1.** (a) Stream a call's arguments as they are generated: each call goes out whole when its
  `</function>` arrives, so a long `write` / `edit` call shows no progress until it is complete (OpenAI streams the
  arguments' JSON in pieces; the typed conversion needs a parameter's end, a string parameter could stream its text).
  (b) `tool_choice: "required"` / a named function (a 400 today): force `<tool_call>\n<function=` (+ the name) as
  constrained decoding forces tokens; `none` could also mask the `<tool_call>` token (today the model may still write
  the XML, returned as content). (c) Constrain the parameter values by the tool's schema while decoding (enums,
  booleans, integers: `src/constrain.c`'s byte-level masking inside a `<parameter=...>` block; free strings need the
  JSON grammar below). (d) Qwen3's older templates (Qwen3 0.6B-8B, 2507: JSON `{"name": ..., "arguments": ...}` inside
  `<tool_call>`): another renderer and parser, a 400 today. (A multi-turn pi session on the 27B finished its edit task
  on 2026-10-28: docs/server.md, "Qwen3.8-27B with pi".)

- [ ] **Subset classifier at constrained decisions.** A decision step computes all 151,936 classifier rows, but only
  the allowed tokens matter (~13 for LiteLLM's four tiers). The last-row classifier costs 1.2 ms (8 threads; 1.8 ms
  at 4) of a 16.6 ms cached classification step (20 new tokens after 260 cached), ~7%. It needs a kernel in
  `src/forward.c` that computes selected rows whose bits equal the full classifier's (bitwise test against
  `RQ_LOGITS_LAST`), and the logprobs renormalized over the allowed set, as now.
- [ ] **`json_object` and free-form strings.** `response_format: json_object`, and `json_schema` with `string` (no
  enum), `number` or arrays, get a 400 today (`src/constrain.c` needs a finite set of outputs). A
  byte-level JSON grammar (estimated at ~400 lines) would run beside the trie, with the same byte-level masking
  and the same forced-token logic. Done when every output parses and validates (fuzzed schemas in
  `tests/server_test.py`).
- [ ] **`logprobs` while streaming** (rejected now): send each chunk's tokens with their logprobs in the SSE deltas,
  as OpenAI does.
- [ ] **Test the per-job fallback after a failed pass.** When a batched `rq_forward_batch` fails, `src/engine.c`
  re-runs it segment by segment, so that only the failing job gets its 500 (the passes validate everything before
  computing). No test reaches this path. It needs a fault-injection hook (e.g. an environment variable that fails
  one segment) and a test showing that the other jobs' outputs are unchanged, bitwise.

## Qwen3.5 (hybrid: Gated DeltaNet + gated attention)

Qwen3.5-0.8B (Q8_0 and Unsloth's Q4_K_M) and Qwen3.5-4B (Q8_0: more value heads than key heads) run and are tested
(`make test`'s `q35` group, the 4B in the `models` group); design, results and measurements in
[docs/qwen35.md](docs/qwen35.md). Untested but expected to load: 2B, 9B, 27B / Qwen3.6-27B (Q8_0 or Unsloth's Q4_K_M /
Q6_K files; 9B Q8_0 is 9.5 GB) and the 4B's Q4_K_M (Qwen3.8-27B Q4_K_M, the same architecture: tested, S7). The rules stay: `make test` green, Qwen3's outputs byte-identical
(`tests/compare_bins.sh`), the bitwise invariants on the new paths.

- [ ] **NEON check of the recurrence.** The blocked recurrence (`dn_prep` / `dn_rec` / `dn_out`, docs/qwen35.md) is
  plain C vectorized along v (no AVX-512 specifics; `DN_UNROLL` is `_Pragma("clang loop unroll(full)")` for clang),
  so it should be bit-identical to the generic build on arm64 too, and as fast as the new layouts allow; untested
  (the q35 group's AVX-512 vs generic checks, `tests/check_models.py`, on the Mac; then `-DGWENEDEG_PROFILE` for the
  split). Speed left: `dn_prep` scales poorly past 8 threads and `dn_rec` is ~2x its hot-cache cost (docs/qwen35.md).
- [ ] **MoE** (not now: the Qwen3.8-27B section first) (`qwen35moe`: Qwen3.5 / 3.6-35B-A3B and up; images are out of scope for this project, ideas:
  [IDEAS.md](IDEAS.md#images-qwen35-vision)).
  - Qwen3.6-35B-A3B and a tiny test model: router `ffn_gate_inp` (F32), experts
    `ffn_{gate,up,down}_exps` (3-D tensors), a shared expert `ffn_*_shexp` with its sigmoid gate
    `ffn_gate_inp_shexp`; softmax, top-8, always renormalized (as `qwen3moe`, which has no shared expert). The 35B's
    Q4_K_M file is 22 GB: gwenedeg copies and repacks all weights into RAM today, so the experts (19.5 GB) would be read
    in place from the mmap'd file (`ffn_down_exps` is Q5_K, supported now). Estimate: ~2.6 GB read per token, 30-40 tok/s
    with everything cached, a few tok/s on the 30 GB dev box. Reference: a numpy forward that dequantizes only the
    routed experts (HF's 67 GB bf16 is out of reach). Its linear layers have 16 key / 32 value heads, as 4B (done).
    Order: a tiny MoE (random-init `qwen3_5_moe`, converted by llama.cpp's converter: docs/qwen35.md design 8 did the
    same for the head mapping), then the 35B.

## Models and formats

- [x] **Q2_K and the i-quants** (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS; 2026-10-30): Underdog Saluki
  27B 1.0 (`saluki-27b`, 7.9 GB) and the Unsloth "UD" files made of them load and run; [docs/iquants.md](docs/iquants.md).
- [x] **i-quant prefill** (2026-11-21, branch `pp-tiled-iq`; docs/iquants.md "Batched rows", PP-RESULTS.md): a tiled GEMM
  for Q2_K and the i-quants on AVX-512 (`iqx_gemm_item`: the 32-row tile decoded once per claim, a 2-block x 6-row
  register tile on u8 codes), bit-identical; 17408 x 5120 at 512 rows, 8 threads: 1.43-2.11x per type (IQ3_S 2.11x).
  The ISTA 27B (2026-11-21 window, BENCHMARKS.md): bit-identical; prefill 81-83 -> 101-103 tok/s at 14 threads with
  `--repack` (1.24x; 1.35x at 8 threads, 1.49x without `--repack`). Open: why the GEMM phases gain 1.32x where the
  micro-benchmark says ~1.5x (`perf` at 14 threads); ~~the server workloads vs ik_llama.cpp again~~ done 2026-11-22
  (`bench/llamacpp-2026-11-22/`: short prompts 0.79-0.95x of ik, the cold 32k prompt 391 s, mainline llama.cpp added);
  NEON (still `iq_rows`, 32 rows per pass).
- [x] **`--repack`** (2026-11-09; docs/iquants.md, `--repack: 4-bit codes`): IQ3_S / IQ3_XXS stored as 4-bit codes at load,
  bit-identical; `--repack[=LIST]`, `--no-repack`, `--repack-info` (CLI, `gwenedeg serve`, `spec_sweep`). ISTA 27B, 8 threads:
  `--repack=IQ3_S` +0.74 GiB, decode 1.15x, 4-row pass 1.14x; all +1.37 GiB, 1.25x / 1.19x; 16 threads ~1.05x / 1.15x.
- [ ] **`--repack`, open:** (a) tok/s end to end on the 27B under `scripts/s9_gate.sh` (`build/spec_sweep $G --repack[=IQ3_S]`,
  plain and `-S "mtp -G 3"`, 8 and 16 threads; the gate was closed on 2026-11-09 evening: lcb-bench, the saluki server
  swapped); (b) prefill with the codes (the 64-row kernel 0.0074 vs 0.0116 ns: the i-quant prefill item below); (c) a
  default: off now; maybe `--repack=IQ3_S` when the estimate fits MemAvailable with a margin; (d) the launch-server
  configs (`ista-iq3s`); (e) NEON kernels for the codes.
- [x] **NEON kernels for the i-quants** (2026-10-30; `iqn_*` in `src/iquants.h`, `make iq-neon-test`): bit-identical to
  `iq_dot`; Saluki on an M1 Pro (8 threads): decode 0.6 -> 4.7 tok/s, prefill ~1 -> 15.8 tok/s (docs/iquants.md).
- [ ] **NEON i-quants, faster.** GEMV is instruction-bound (~6 IPC at ~1 instruction per weight, the codebook gathers
  and the sign masks; 97% of Saluki's decode on an M1 Pro is these kernels). Open: (a) IQ3_S, 0.095 ns/weight vs IQ3_XXS's
  0.067: its index bit 8 costs ~2.5 scalar instructions per entry; building the 9-bit indices in NEON and moving them over
  (umov, or a store and loads) was slower; storing them as u16 at load would need a layout of its own (+0.5 bit per
  weight) or a change of the shared one; (b) a NEON prefill GEMM (decode a 16-row block once into a scratch tile for all
  activation rows, as `kqn_unpack_tile`), with the AVX-512 one of the item above; (c) gcc on AArch64 Linux (Graviton) is
  untested (built and checked with Apple clang only).
- [ ] **The Saluki MTP variant** (`Kujira/Underdog-Saluki-27B-1.0-MTP-GGUF`: Saluki + an MTP block) once S9 runs MTP
  blocks: a self-drafting 7.9 GB 27B. S9d.2 (2026-11-09) is a go for MTP on the 27B; this file is S9c's prerequisite
  for production (with the user's OK).
- [ ] **More GGUF types**: Q4_0 / Q4_1, IQ4_NL, F16 / BF16 weights (Unsloth's Qwen3.5-0.8B UD-IQ3_XXS has F16 matrices).
  Each needs its block format, a repacked layout and generic, AVX-512 and NEON kernels that follow one
  arithmetic definition, as in `src/kquants.h` / `src/iquants.h` (Q5_K and Q3_K, done, are the templates: a new bit
  plane on Q4_K's fold, resp. 3-bit values with a bit plane on Q6_K's; the i-quants: an integer scale per sub-block). Tests:
  dequantization bitwise against gguf-py (`-m dequant`, `tests/make_dequant_golden.py`), logits against the file's
  dequantized-weights reference (`tests/make_model_ref.py`), and the bitwise groups. Q6_K-only files should already
  load, but are untested.
- [ ] **Qwen3-14B and larger dense models**: probably work (the Step 11 audit found no other size assumptions), but
  are untested (~9 GB at Q4_K_M). Done when `tests/run_tests.sh --models` covers one.
- [ ] **YaRN RoPE scaling**: contexts past 40,960 tokens for the hybrid Qwen3 models (Qwen documents YaRN up to
  131,072). The 2507 models need none up to 262,144. Files with RoPE scaling are rejected today.
- [ ] **Qwen3-Embedding / Qwen3-Reranker** (0.6B: the same architecture, vocabulary 151,669): a pooled-embedding
  output mode and the reranker's yes / no score, in the library and as `/v1/embeddings` (and a rerank endpoint).

## Library

- [ ] **Per-model activation group size.** The group size (32 for GGUF, 64 for the `.bin`) is process-wide, so
  `rq_model_load` refuses a second model with another one. Making it a model field touches every kernel call.
  The -Ofast code generation of `src/forward.c` must not change: check with `tests/compare_bins.sh`.
- [ ] **`rq_chat_render` with thinking on** drops the reasoning of every earlier assistant message. HF's template
  keeps it for assistant messages after the last user message, which only matters when a client continues an
  assistant turn. Add the case to `golden/chat_render.json`.

## Benchmarks and docs

- [ ] **A fresh BENCHMARKS.md session.** It is still the 2026-10-25 session (`d76e4cc`, before the Q4_K_M kernels,
  the thread pool, the f16 KV cache, batched decode and the server); later numbers are in BENCHMARKS.md (the all-models table) and
  [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md). Rerun `scripts/bench_all.sh`, `scripts/bench_models.py`,
  `scripts/bench_batch.sh` and `scripts/bench_serve.py` with one binary in one session, against qwen3.c and
  mynah-slm as before, and update its text.

## Distribution and model files

- [ ] **A model directory convention** (today: an explicit path, `./models`, or `$GWENEDEG_MODELS`, which only
  `scripts/download_models.py` reads; the binaries read neither). Proposal, XDG rather than a `~/.gwenedeg/` of our
  own: the cache dir is `${HF_HOME:-${XDG_CACHE_HOME:-~/.cache}/huggingface}/hub` (HF's own, see below) and
  `${XDG_CACHE_HOME:-~/.cache}/gwenedeg/models` second, with `$GWENEDEG_MODELS` overriding both for set
  resolutions; a bare set name on the command line (`gwenedeg qwen3.5-0.8b-q8 -i hi`) resolves as: a path, a file in
  `$GWENEDEG_MODELS`, then `./models`, then the cache dirs in order. In the HF cache, a set finds its file in
  `models--<org>--<repo>/snapshots/<rev>/<file>` under any revision (verify the content: the LFS symlink points to
  `../blobs/<sha256>`, whose name is the hash; else hash it against the pinned one), so anything the user already
  pulled with `hf download` is used as-is, offline and without re-verification of blobs named by their hash.
  `gwenedeg models` lists what is there (sets found in each location, files, sizes, and what each needs to download).
  Fetching stays out of the binaries (no TLS in them): `scripts/download_models.py` keeps the pinned sets and uses
  the `hf` CLI when available (`hf download <repo> <file> --revision <sha>`, resumable, writes the HF cache; it
  verifies nothing, so still check the sha256 before linking), else plain curl + sha256sum into the gwenedeg cache
  dir; the same logic as a `scripts/fetch.sh` (no Python needed). Done when a bare set name resolves in every
  location, `hf`-downloaded files are found and used without copying, `gwenedeg models` prints the table, and the docs
  (`docs/models.md`, `scripts/download_models.py --list`) agree.
