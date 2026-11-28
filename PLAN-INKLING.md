# PLAN INKLING: Inkling-2-Mini (looped MoE) on a forward pass shared with gwenedeg

Untracked planning file (move to docs/archive/ when done, like PLAN-A256.md). Written 2026-11-27 in the fork
`/opt/projects/tools/inkedeg`: a clone of gwenedeg at `main` = `a911989` (history shared; remote `gwenedeg` = the local
repository `/opt/projects/tools/gwenedeg`), work branch `inkling` (no commits of its own yet). Line numbers are for
`a911989`.

**A new session: read section 5 (working context) and section 1 (verified facts) before anything else. [V] = verified
on 2026-11-27 (source given); [A n] = an assumption, checked as section 4 says before anything is built on it.**

**Status (2026-11-27): INK.0 done (the fork, the file, the evaluation). INK.1 waits for the user's go on the order of
section 2.7 (refactor first).**

---

## 0. Goal and why

1. Run ISTA-DASLab's Inkling-2-Mini GSQ-RCO IQ3_S (11.4 GB, architecture `inkling2_loop`) on this VM's CPU, text only,
   as the CLI and `gwenedeg serve` for pi, with gwenedeg's properties (bit-exact invariants, the KV types, continuous
   batching). The user runs the model on oMLX already and wants it here; no llama.cpp baseline (user, 2026-11-27).
2. Share the work with gwenedeg. The user wants Qwen MoE (`qwen35moe`: Qwen3.5 / 3.6-35B-A3B) and expects the next
   Qwen generation to be MoE with a loop (user, 2026-11-27). The MoE FFN, the loop schedule and the per-slot state are
   written once, in a forward pass that merges back into gwenedeg.

Out of scope: images (the mmproj file), audio, NEON-specific kernels (ARM dropped 2026-11-25, PLAN-KVQ.md section 0;
the generic C twin is the ARM path). Later: the DSpark draft (`dspark-Inkling-2-Mini-Q8_0.gguf`, 0.4 GB), the disk tier.

---

## 1. Verified facts

### 1.1 The file [V: its GGUF header (first 32 MiB, /var/tmp/inkedeg-eval/scripts/gguf_head.py) and the published RCO allocation]

- `models/Inkling-2-Mini-GSQ-RCO-GGUF/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`: 11,425,259,648 bytes, revision `f0da1097633d`,
  sha256 `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb` = the LFS oid (checked after the download).
- GGUF v3, 704 tensors, 66 keys. 24 physical layers; embedding 2304; 24 query / 8 KV heads of 128; vocabulary 201,024
  rows, 200,058 tokens (the logits past them are dropped); no BOS; EOS = EOT = 200006 (`<|content_model_end_sampling|>`);
  pad 199999. `loop.start` 6, `loop.end` 18, `loop.count` 3, `loop.gate_rank` 64, `loop.varying` false. Sliding window
  1024 except on layers 5, 11, 17, 23. 128 experts, 8 used, expert FFN 1152, `expert_weights_scale` 8, SiTU betas 4 / 25,
  `attn_res.block_size` 6, `shortconv.l_cache` 4, final logit softcap 30, relative length 16 / extent 1024, `qk_clip`
  22.627, `relative_clip` 8, log-scale floor 8192 / alpha 0.1, RMS eps 1e-6.
- Tokenizer: `gpt2` BPE, `pre` = `inkling2`, 424,413 merges, 60 special tokens (role and content tokens). The chat
  template (6,868 bytes): roles `<|message_user|>`, `<|message_model|>`, `<|message_system|>`, `<|message_tool|>`;
  contents `<|content_text|>`, `<|content_thinking|>`, `<|content_invoke_tool_json|>`; a "Thinking effort level" system
  line; tools as sort_keys compact JSON; no generation-prompt branch [A 6].

| role | bytes | types |
|---|---|---|
| `ffn_gate_up_exps` (24 x [2304, 2 x 1152, 128]) | 5.22 GB | IQ1_S 3, IQ2_XXS 6, IQ2_XS 2, IQ2_S 3, IQ3_XXS 6, IQ3_S 4 |
| `ffn_down_exps` (24 x [1152, 2304, 128]) | 4.30 GB | IQ4_NL 21 (4.01 GB, 35% of the file), Q2_0 3 |
| `token_embd` | 0.93 GB | BF16 (a lookup) |
| `output` | 0.32 GB | Q5_K |
| `attn_q`, `_k`, `_v`, `_gate`, `_output` | 0.45 GB | IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0 |
| `attn_rel`, `attn_sink_proj`, `attn_{k,v}_conv_proj` | 0.05 GB | BF16 |
| `ffn_gate_inp` (routers), `loop_{q,k,v,ffn}_ctrl_{down,gain,forget}` | 0.13 GB | F32 |
| `*_res_query`, `loop_msg_query`, `exp_probs_b`, norms, clips, conv kernels, `attn_rel_bias` | small | F32 |

- F32 tensors holding bf16 values [V: /var/tmp/inkedeg-eval/scripts/bf16check.py, the first <= 65,536 values of 13
  tensors]: the 2 routers and 4 controllers sampled, `attn_k_conv`, `attn_q_clip`, `attn_rel_bias`, `output_norm`: all
  exact; `exp_probs_b`, `attn_res_query`, `loop_msg_query`: not.

### 1.2 The forward pass [V: llama.cpp `src/models/inkling2.cpp` and `inkling2-loop.cpp` at `29b52d39` (PR #32694; #32704 changed only NVFP4 scales); HF is the authority, A 1-5]

x = RMSNorm(token_embd row) (`token_embd_norm`). Applications in order: layers 0-5, 6-17 (pass 0), 6-17 (pass 1), 6-17
(pass 2), 18-23: 48, each with its own KV and conv state (8 global: layers 5, 23 and 11, 17 x 3; 40 sliding-window).
`mix(S, q)`: the states S RMS-normed (no weight), scores against the query rows q, x 1/sqrt(2304), softmax over the
states, the weighted sum of the normed states. `blocks`: the states that started each block of 6 layers.

One application of layer l:
1. Inputs: l = 0: x. Else mix([blocks, x], `attn_res_query`): one query (window layers) or three (global layers: the q,
   k and v inputs). Passes 1-2: each input = control(input, its message) (below).
2. Norms: `attn_norm` (window layers; on each of the three inputs when they differ) or `attn_{q,k,v}_inp_norm`.
3. Q = W_q x_q (3072), K = conv(W_k x_k) (1024), V = conv(W_v x_v) (1024), R = W_rel x_q (16 per head), t = W_sink x_q
   (one per head), gate = W_gate x_q (3072). conv: causal, 4 taps per channel on the slot's last 3 inputs; the global
   layers add input-dependent taps per KV head (`attn_{k,v}_conv_proj`: 4 x 8); (in + conv) / sqrt(5), / 3 with the taps.
4. Q = clip(Q * `attn_q_clip`, 22.627), K = clip(K, 22.627) per head (the 128 values scaled so that the L2 norm, + 1e-6,
   is at most the bound), V = RMSNorm per head without a weight, R = clip(R * `attn_rel_clip`, 8) per head; global
   layers: Q and R x tau, tau = 1 + 0.1 ln(max(1, (pos + 1) / 8192)).
5. Scores q.k / sqrt(128) + b_h(d), b_h(d) = R_h . `attn_rel_bias`[:, d] for distances d < 1024 (A 1 past them); a sink:
   exp(t_h) in the softmax's denominator; the window layers see their last 1024 positions.
6. Out = attention * sigmoid(gate), W_o (3072 -> 2304), conv (`attn_post_conv`, / sqrt(5)).
7. Residual: layers 0, 6, 12, 18 push their input onto `blocks` and go on from the attention output alone; the others
   add it to their input: x.
8. FFN: mix([blocks, x], `ffn_res_query`) (passes 1-2: control with the FFN message), RMSNorm (`ffn_norm`). Router
   logits W_r (128), p = sigmoid; the top 8 by p + `exp_probs_b`; weights p / sum x 8 (A 3). Per expert [g | u] = W_gu
   (2 x 1152; A 2), h = 4 tanh(g/4) sigmoid(g) * 25 tanh(u/25) (A 4), y = W_d h. The weighted sum, conv
   (`ffn_post_conv`, / sqrt(5)), added to x.

Loop (A 5): pass 0 of layers 6-17 runs without messages. Passes 1 and 2 restart from the output of layer 5 and its
`blocks`; the previous pass leaves a bank: [its block started at layer 12, its output]. Each core layer's messages:
mix(bank, `loop_msg_query`), 4 queries (q, k, v, FFN). control(x, m) = x - tanh(W_f g) * x + tanh(W_g g) * m,
g = W_d [RMSNorm(x); RMSNorm(m)] (`loop_*_ctrl_down` 4608 -> 64, `_gain` and `_forget` 64 -> 2304). Layers 18-23 go on
from the last pass.

Output: mix([blocks, x], `output_res_query`), RMSNorm (`output_norm`), W_out, 30 tanh(z / 30), the first 200,058 logits.

### 1.3 References [V]

- HF transformers v5.24.1 (PyPI's latest, 2026-11-24) has `models/inkling2_loop` (modeling 84,280 bytes; GitHub API).
  `.venv-hf5` has 5.21.0, whose `inkling` is the earlier model (`inkling_text`, shared experts, audio; no loop).
- `thinkingmachines/Inkling-2-Mini` (revision `c9d02830`, not gated): `tokenizer.json`, `tiktoken/tokenizer.model`,
  `chat_template.jinja`, `config.json` (its weights, NVFP4 / MXFP8, are not needed).
- llama.cpp: section 1.2. ik_llama.cpp #2967 has its own port, from the reference implementation (its PR description).

### 1.4 gwenedeg at `a911989` [V: the source]

- `src/forward.c` (4,409 lines) is one translation unit on purpose (internal.h: "so that the -Ofast code generation of the
  exact arithmetic stays as measured"). It spells the Qwen layer out three times: `decode_worker` (:2931; per layer 4
  phases: [q / k / v + attention], [wo; residual + RMSNorm + quantize], [w1 + w3 + SwiGLU + quantize], [w2; residual +
  the next RMSNorm + quantize]), `batch_decode_worker` (:3857; 4-6, `bd_phases`), `prefill_worker` (:3286; 10,
  `prefill_phases`): ~1,050 lines, with branches for Qwen3.5's DeltaNet layers, NariQ (`trl_pass`) and MTP views. The
  phase counts are summed before a pass (`rq_begin`); `PH_BEGIN` / `PH_END` use the locals `k_`, `tid`, `S`.
- Layers map to their state through `kv_layer[l]` / `lin_layer[l]`. RqSeq: one KV cache over `n_attn` layers (`kv_len`:
  the capacity in whole blocks of ATT_P = 256), Qwen3.5's recurrent state and its checkpoints (`RQ_SEQ_CK`).
- The loader rejects IQ4_NL and BF16 / F16 matrices (docs/models.md); BF16 is read for ssm_alpha / ssm_beta only, widened
  to F32 (model.c `fp_type`, forward.c `f32_rows`). `--act256` is per model and needs `hidden_dim % 256 == 0`
  (model.c:1252); `QuantizedTensor.act256` is per matrix.
- `tests/compare_bins.sh REF_DIR NEW_DIR`: byte-identical outputs of two builds on Qwen3 (.bin, Q8_0, Q4_K_M) and Qwen3.5
  (Q8_0, Q4_K_M, synthetic), 792 jobs in ~25 min (`--quick`: 172, ~1.5 min). Not the i-quant files, NariQ or MTP views:
  those are `tests/run_tests.sh --models --model-tags ...` (`3.5-0.8b-mtp`, `saluki-27b`, ...) and `tests/compare_mtp.py`.
- PLAN-KVQ.md stopped after Gate 3 (KVQ.1 is on `main`): no branch in progress rewrites forward.c.

### 1.5 Estimates from the file (not measured: A 12, A 13)

- Bytes read per decoded token, uniform routing: active experts 1.25 GB, attention and the small matrices 1.04 GB, head
  0.32 GB, controllers 0.11 and routers 0.03 GB as BF16: 2.75 GB (2.89 GB with them as F32). Qwen3.8-27B IQ3_S: ~12 GB
  at an effective 87-98 GB/s (7.2-8.1 tok/s plain): Inkling's ceiling 32-36 tok/s.
- A k-row pass reads 1.4x / 2.1x / 3.4x / 5.0x a row's bytes at k = 2 / 4 / 8 / 16 (the dense 27B: 4 rows ~1.2-1.3x).
- KV f16: 4 KiB per slot and position; the 8 global slots 32 KiB per position (1 GiB at 32k, 3 GiB at 98k); the 40 window
  slots 160 MiB as windows, 160 KiB per position if kept full length. Conv state: 6,656 channels x 3 x 48 slots, 3.8 MB
  per sequence in f32.

---

## 2. Design: one forward pass over a schedule of layer applications

### 2.1 Why

The workers hard-code how a Qwen layer is assembled. Inkling changes every stage of it and runs 12 layers three times,
each time with its own state. As branches in the three workers it would make them unreadable; as three workers of its
own it would copy the phase scaffolding and the exactness rules, and Qwen MoE would copy them once more. What the
families share is a vocabulary (attention variants, DeltaNet, dense or MoE FFN, per-slot state) and the scheduling; how
a layer is assembled differs. So the assembly becomes data.

### 2.2 The schedule

    typedef struct {
        int phys;          // the physical layer: its weights
        int slot;          // its state (KV, conv, DeltaNet) in RqSeq: the application's index
        int pass;          // loop pass (0: first)
        uint8_t mix, ffn;  // op kinds: MIX_ATT (Qwen), MIX_DN (Qwen3.5 DeltaNet), MIX_INK; FFN_DENSE, FFN_MOE
        uint8_t glue;      // GLUE_PLAIN (residual + RMSNorm), GLUE_BLOCKS (Inkling's block residuals)
        uint8_t hook;      // HOOK_NONE, HOOK_INK_MSG (Inkling's messages and controllers, passes 1-2)
    } LayerApp;

Qwen3 / 3.5 / 3.8: one application per layer, phys = slot. Inkling: 48. A loop is a schedule: a model that repeats
layers without messages needs nothing else; one with messages adds a hook. model.c builds the schedule and the per-layer
specs (the op variants and their weights, validated: names, shapes, types) per architecture.

### 2.3 Ops

Each kind has its three paths (one row, short segments, chunks), written once on the existing primitives (`matvec_rows`,
`rows_mm`, `gemm_plan` / `gemm_item`, `quantize_act`, `attention_part`, `kv_store`, the phases):

| op | variants (from the layer's spec) | users |
|---|---|---|
| attention | RoPE / none; QK-RMSNorm / L2 clip (+ channel scale); V as is / RMS without weight; the output gate in the q rows / its own matrix; full / window; distance bias; sink; K / V conv (+ input-dependent taps); log-position scale | Qwen3, 3.5, 3.8; Inkling |
| DeltaNet | as now | Qwen3.5, 3.8 |
| dense FFN | SwiGLU | Qwen |
| MoE FFN | router softmax / sigmoid; selection bias; top-k (ties: the lowest id); renormalized or not; scale; a shared expert with a sigmoid gate, or none; SwiGLU / SiTU; gate-up fused / two tensors | Inkling, qwen35moe |
| short conv | causal, k taps, residual, scale, per-slot state | Inkling |
| classifier | softcap, padded vocabulary | all |

MoE, decode: [router] (epilogue: top-k) -> [gate-up + activation + quantize per (expert, rows)] -> [down per output rows,
the experts summed in top-k order]. Short segments and chunks: rows grouped by expert, one GEMM per expert on its rows,
combined per row in top-k order: the bits of decode, since a GEMM row equals its GEMV (README, bit-exact determinism).

### 2.4 Glue and hooks

The per-row work between ops: Qwen's residual + RMSNorm + quantize; Inkling's block residuals (the mixes of 1.2). Decode
runs it in the epilogue of the op's last phase (as `decode_norm`), the other paths as a per-row phase (as
`bd_norm_row`). Inkling's controllers get phases of their own: 1.2 MB of weights each as BF16, 4 per application on
passes 1-2, ~0.1 ms each on one thread.

### 2.5 State

RqSeq gets slots: per slot a KV cache (full length first; window slots as rings in INK.4), a conv state, a DeltaNet
state. The checkpoints cover every state that cannot be rewound (DeltaNet, conv, rings), as Qwen3.5's do now.

### 2.6 Exactness

docs/DEVELOPMENT.md's rules, plus: top-k ties to the lowest expert id; the combine in top-k order; a grouped GEMM row =
its GEMV; one definition each for the clips, the bias, the sink, the mixes, tanh / sigmoid / log / exp. BF16 weights are
their exact F32 widening: a kernel reading BF16 in `f32_rows`'s order gives the bits of widening at load, at half the
bytes.

### 2.7 Where the code lives; the order; merging back

- forward.c stays one translation unit: the ops in headers it includes (`src/layers.h`: schedule, glue, dispatch;
  `src/moe.h`; `src/inkling.h`); the kernels in iquants.h / kernels_avx512.h as now.
- **Refactor first (INK.1).** The Qwen paths move onto the schedule and ops before any Inkling code, byte-identical by
  `compare_bins.sh` and the models group, and no slower. gwenedeg's binaries are the oracle, which Inkling will never
  have (its references are fp32). INK.1 changes no output, so it can merge into gwenedeg's `main` as soon as it passes;
  from then on both trees share the forward pass, and MoE, conv and the Inkling ops are additions that move either way.
  The alternative (Inkling first, the Qwen paths moved at the end) reaches an Inkling token a few days sooner but designs
  the shared layer from one model, and leaves the move for later.
- No renames in the code (rq_ API, gwenedeg.h, binaries): they make every cherry-pick conflict.
- Model-independent kernels (IQ4_NL, Q2_0, BF16 rows, the attention's window / bias / sink) in commits of their own.

---

## 3. Steps and gates

| step | what | gate |
|---|---|---|
| INK.0 done | the fork, the file, the evaluation (/var/tmp/inkedeg-eval/EVALUATION.md) | |
| INK.1 (3-5 days) | schedule, ops, glue, slots; the Qwen paths on them (Qwen3, 3.5, 3.8, MTP views, NariQ); the old workers deleted | compare_bins.sh 792 / 792 against gwenedeg's binaries; `make test`; `compare_mtp.py`; the models group's `3.5-0.8b-mtp`; the ISTA 27B's logits and MTP runs byte-identical (day server stopped); NariQ's (A 10); decode / short segments / prefill within noise (A/B alternated: Qwen3-0.6B Q8_0 at 8 and 16 threads, the 27B at 14) |
| INK.2 (~2 days) | the inkling2_loop loader (704 tensors: names, shapes, types; the schedule; the slots); IQ4_NL and Q2_0 kernels (generic + AVX-512, GEMV + tiled GEMM, dequant goldens as `golden/dequant/iq_blocks.npz`); BF16 rows; Inkling's schedule with the matmuls only, on the real file | decode >= 20 tok/s at 14 threads; under 15: rework the phases before INK.3 |
| INK.3 (1-1.5 weeks) | Inkling correct: every op, decode, short segments, chunked prefill; the tokenizer (tokenizer.json's split) vs HF tokenizers; references: a tiny random inkling2_loop (HF 5.24.1 in fp32; written to GGUF as `tests/make_synth*.py` do) and a numpy forward on the real file (the routed experts only), the two checked against each other on the tiny model | tiny: cos >= 0.9999, top-1 all vs HF; real file vs numpy: cos >= 0.999, top-1 >= 60 / 62 (the 27B: 0.9999, 62 / 62; routing flips may cost some); the bitwise invariants (threads, batches, generic vs AVX-512) |
| INK.4 (~1 week) | speed: phase fusion, the expert-grouped GEMM, act256 per matrix (all but `ffn_down_exps`, 1152 columns), routers and controllers as BF16, the KV types, window rings | decode >= 20 tok/s (aim 25), prefill >= 300 tok/s on 2k prompts (A 13) |
| INK.5 (~1 week) | the product: chat template and output parser (thinking, text, tool calls), the server (an MoE pass cost, slot state and checkpoints for prefix reuse, memory estimates), a launch-server config, pi | the server_test.py groups on Inkling; a pi session |
| INK.6 | merge into gwenedeg (INK.1 when it passes; the rest when the user wants) | gwenedeg's suite |
| INK.7 | qwen35moe: a tiny random `qwen3_5_moe` (HF goldens), then Qwen3.6-35B-A3B (22 GB Q4_K_M; experts read in place from the mapping, TODO.md) | |

---

## 4. Assumptions to check

| | assumption | check |
|---|---|---|
| A 1 | distances >= 1024 get no bias (llama.cpp pads `attn_rel_bias` with a zero row) | HF modeling_inkling2_loop; llama.cpp `set_input_relative_pos` |
| A 2 | in `ffn_gate_up_exps`, rows 0-1151 of an expert are the gate, 1152-2303 the up projection | HF; llama.cpp `build_moe_ffn`'s fused path |
| A 3 | selection by sigmoid + `exp_probs_b`, weights from the unbiased sigmoid, sum + 1e-20, x 8 | HF |
| A 4 | SiTU = 4 tanh(g/4) sigmoid(g) * 25 tanh(u/25) | HF |
| A 5 | the loop as in 1.2 (restart from layer 5's output; the bank; message order q, k, v, FFN: llama.cpp's converter stacks [q[2i], kv[2i], kv[2i+1], q[2i+1]]) | HF |
| A 6 | the prompt ends after the last message (and the effort line); the model writes `<\|message_model\|>` and its content token itself, and ends with 200006 | HF `chat_template.jinja` (a generation prompt?), its processor; llama.cpp's inkling chat parser |
| A 7 | the pre-tokenizer: llama.cpp uses its GPT-4o split for `inkling2`; tokenizer.json is the truth (its Split, a normalizer?) | tokenizer.json; ids vs HF tokenizers on fuzzed text (tests/fuzz_tokenizer.py's method) |
| A 8 | the F32 routers and controllers hold bf16 values throughout (6 of 6 sampled) | the loader checks every value before storing BF16; F32 otherwise |
| A 9 | IQ4_NL / Q2_0 dotted ggml's way (Q8_0 activations) fit gwenedeg's int8 activations per 32 | define the arithmetic; generic = AVX-512 bits; dequant goldens |
| A 10 | NariQ's path is covered only by its real file (deleted 2026-11-27) | re-fetch it to /mnt/devbox-data for INK.1's gate (`scripts/download_models.py nariq-27b`: how it picks the directory) |
| A 11 | compare_bins.sh, the models group and compare_mtp.py cover every Qwen path INK.1 moves | read run_tests.sh's groups (server_test.py, api_test --digest) |
| A 12 | 2.75 GB per token assumes uniform routing | measure the routing on real text |
| A 13 | decode 20-30 tok/s, prefill several hundred tok/s (estimates) | INK.2, INK.4 |
| A 14 | transformers 5.24.1 runs inkling2_loop on a tiny random config in fp32 (CPU torch, a new venv, ~1-2 GB) | install it |

---

## 5. Working context

- Machine: 16-vCPU AMD EPYC Genoa KVM VM (AVX-512 with VNNI, BF16, VBMI), 30 GB RAM, 15 GB swap (7 GB in use on
  2026-11-27), shared with other workloads (noise +-15-30%: alternate A/B runs).
- Day server: systemd user unit `runq-day` (`launch-daytime-server`: ista-iq3s, `-k q4-dot`; ~16 GB RSS; ~4 GB available
  while it runs). Real-file runs (Inkling; the 27B in INK.1's gate) need it stopped, user-approved 2026-11-27:
  `systemctl --user stop runq-day`; afterwards `systemctl --user start runq-day`, then `is-active` and a `/v1/models`
  request before the session ends. Day-to-day work on the tiny model.
- Disk: 19 GB free on / after the Inkling file; the suite needs ~10 GB in /var/tmp at its peak; large one-off files on
  /mnt/devbox-data (944 GB free, a loop device). NariQ was deleted 2026-11-27 (user-approved): `launch-server nariq` fails
  until `scripts/download_models.py nariq-27b`.
- The fork: /opt/projects/tools/inkedeg, branch `inkling`, remote `gwenedeg` (`git fetch gwenedeg`, then merge or
  cherry-pick `gwenedeg/main`). `make -j8`: 54 s. `models/` links gwenedeg's model directories (the Inkling file is the
  fork's own); `.venv` links gwenedeg's (excluded in .git/info/exclude).
- Scratch: /var/tmp/inkedeg-eval: EVALUATION.md (the evaluation of 2026-11-27), scripts/ (gguf_head.py, analyze.py,
  offsets.py, bf16check.py, dl_inkling.sh), dl-gguf-head/ (the file's first 32 MiB, the RCO allocation), dl-ranges/ (13
  sampled F32 tensors). `tests/ggufmini.py` also reads GGUF headers.
- Python with `-I`; downloads into new empty directories, scripts kept elsewhere.
