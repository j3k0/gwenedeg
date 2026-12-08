# Gwenedeg

Gwenedeg is a high-performance, zero-dependency CPU inference engine for **Qwen4 (`qwen4exp`: Qwen4-35B-A3B,
Qwen3.8-Flash-Next)**, Qwen3 / Qwen3.5 / Qwen3.8, and Inkling-2 language models — written in plain C with no third-party
libraries (only libc, libm, pthreads; on Linux, `ldd gwenedeg` also lists libmvec, glibc's vector math). It ships as a
small C library (`src/gwenedeg.h`), a CLI, an OpenAI-compatible HTTP server (`gwenedeg serve`), a multi-model supervisor
([gwenedeg-meta](meta/README.md)), a multi-ISA portable binary (`make portable`), and Docker images ([docs/docker.md](docs/docker.md)).
**The binary is called `gwenedeg`**, the library `gwenedeg.h` (its API keeps the short `rq_` prefix); the project grew from
[qwen3.c](https://github.com/adriancable/qwen3.c). The binary was called `runq` until 2026-11-22 (after qwen3.c's
`runq.c`, where it started); older raw data and logs use that name. It loads GGUF files directly (`Q4T`, `F16`, `Q4_0`,
`Q4_1`, `Q8_0`, `Q5_0`, `Q5_1`, `Q2_K` .. `Q6_K`, and all i-quants `IQ1_S` .. `IQ4_XS` / `IQ4_NL`) — weights, tokenizer,
and hyperparameters from the file.

## What is different

- **Bit-exact determinism.** Logits are bit-identical whatever the thread count, the prefill chunk size (`-b 1 == -b 7 == -b 64`),
  or the batch composition; a batched decode row equals decoding that sequence alone; and every SIMD kernel follows one written
  arithmetic definition (including 0-ULP cross-ISA identity between AVX-512 VNNI, AVX2+F16C, and scalar on `Q4T`, `Q4_0`, `Q4_1`,
  `F16`, and `Q8_0`). The test suite checks all of it (against Hugging Face transformers goldens as well: [tests/README.md](tests/README.md)).
- **SIMD-native `Q4T` format & lossless 11-format VNNI/AVX2 `--repack`.**
  - **`GGML_Q4T` (`type = 200`, [docs/q4t-format.md](docs/q4t-format.md)):** a purpose-built 4.50 bpw pre-tiled 16×64 4-bit LUT
    format stored directly in GGUF for **0 ms load-time repack** and **1-instruction `vpshufb` unpack** on both AVX-512 VNNI
    (up to **7.23 TOPS** on 16 vCPUs) and AVX2+F16C (exact same on-disk bytes). Includes a fast streaming C converter
    (`make convert-q4t`, `--keep-high-prec` / `--moe-only` with Lloyd-Max LUT fitting), a Python quantizer
    (`scripts/quant_q4t.py`), and pre-built weights on Hugging Face
    ([fovea-cc/Qwen4-35B-A3B-Q4T-GGUF](https://huggingface.co/fovea-cc/Qwen4-35B-A3B-Q4T-GGUF)).
  - **Lossless load-time `--repack`:** repacks existing GGUFs (`Q8_0`, `Q4_K`..`Q6_K`, `IQ1_M`..`IQ4_XS` for `qwen4exp`, plus
    `IQ3_S`/`IQ3_XXS` for standard models) into cache-line-aligned 16-row VNNI/AVX2 tiles while dropping source page cache per
    tensor (~1× RAM). On `Qwen4-35B-A3B-UD-IQ4_XS`, `--repack` lifts prefill **2.47×** (`139` → **325–344 tok/s** on 12-thread
    Zen 4) and plain decode **+22–32%** (**30.7–33.2 tok/s**).
- **Qwen4 MoE + SSD-paged Engram + exact MTP.** Full support for `Qwen4-35B-A3B` (35B / 3.8B active MoE + 20B demand-paged NVMe
  Engram table + 4-stream Hyper-Connections + 3:1 Gated DeltaNet / QSA sparse attention + `blk.40` MTP) and `Qwen3.8-Flash-Next`
  (125B MoE), including split GGUFs and 128K–256K `q8-dot` context (~1.5 GiB KV at 128K — 3× smaller than Qwen3.8-27B).
- **Speculative decoding that does not change the output.** A draft model of the same vocabulary, the model's own MTP
  block (`blk.40` on Qwen4, `blk.64` on Qwen3.8-27B), or a prompt lookup guesses; the model verifies the guesses in
  one batched pass. The output is exactly plain decoding's, greedy or seeded, whatever the draft. In `gwenedeg serve` the
  guesses of all running requests are batched into the same passes (continuous batching), and an auto policy chooses the
  source and the guess count per pass from a cost model ([docs/server.md](docs/server.md#speculative-decoding-todo-s8-g7)).
- **KV cache types.** f16 (default), bf16 and f32; `bf16-dot`, the attention's dot products as the AVX512_BF16
  instruction computes them; and 8-bit / 8-bit K + 4-bit V / 4-bit Walsh-Hadamard-rotated caches (`q8`, `q4`, `q4k4`:
  0.53 / 0.41 / 0.28 of f16's memory; Qwen3.8-27B at 98k positions: 6.0 GiB of KV in f16, 3.19 / 2.44 / 1.69 GiB). All
  are bit-exact across batches and threads. Their accuracy cost is measured per type:
  [docs/usage.md](docs/usage.md#kv-cache-types), [docs/kv-quant.md](docs/kv-quant.md).
- **OpenAI-compatible server & portable deployment.** `gwenedeg serve` offers streaming chat completions, continuous batching,
  KV prefix reuse, tool calls, constrained JSON decoding, memory-aware admission (`--admit`), and a **disk tier** (`--kv-disk`
  with global `--kv-disk-max`) that survives eviction and restart (a 27k-token Qwen3.8-27B conversation reloads in 0.58–0.61 s,
  [docs/kv-disk.md](docs/kv-disk.md)). [gwenedeg-meta](meta/README.md) supervises multiple models with live switching;
  `make portable` bundles 4 x86-64 ISA tiers (`v4-bf16`, `v4-vnni`, `v3`, `v2`) into one self-dispatching binary.
- **Exact tokenizer.** Byte-level BPE matching Hugging Face `tokenizers` on Qwen's tokenizer (including `qwen4` pre-tokenizer
  and NFC normalization, tested against HF).

## Headline numbers

Full tables, setups, and methodology: [BENCHMARKS.md](BENCHMARKS.md). The development machine is a 16-vCPU AMD EPYC Genoa
(Zen 4) KVM VM with 30 GB of RAM, shared with other workloads (run-to-run noise ±15–30%); AVX2 head-to-head numbers are
from a 6-core/12-thread Haswell Xeon (`tripster-2`, 251 GiB RAM) and three Hetzner auction rigs (Zen 2, Zen 3, Zen 4).

**Qwen4-35B-A3B (`qwen4exp`, `main` `088814d`, 2026-12-08):**
- **Zen 4 AVX-512** (`UD-IQ4_XS --repack`, 19.2 GiB core in RAM + 11.5 GB SSD-paged Engram, 12 threads, Genoa VM):
  **325–344 tok/s** `nb=512` prefill (**~5.2×** over pre-repack), **211–228 tok/s** 2.3K-token QSA sparse prefill, and
  **30.7–33.2 tok/s** plain decode (with 3.1× faster MTP verification).
- **Haswell AVX2** (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`, 6C/12T `tripster-2`, head-to-head vs `ik_llama.cpp` `acb18b1`):
  native `Q4T` hits **11.7 tok/s** plain decode (beating `ik_llama.cpp`'s 11.1 tok/s, with **0 ms** repack); `Q4T-hp + --repack`
  hits **54.5 tok/s** `pp504` (2.68× over baseline, beating `ik_llama.cpp` 12T's 51.7), **39.7 tok/s** `pp2587` QSA (2.56×),
  and **11.2 tok/s** plain decode.

**Qwen3.8-27B against llama.cpp and ik_llama.cpp** — same IQ3_S file of 12.1 GB, 14 threads, one day and the same server
benchmark `scripts/s9c_bench.py` (setups, tuning and all configurations:
[BENCHMARKS.md](BENCHMARKS.md#qwen38-27b-iq3_s-gwenedeg-vs-llamacpp-vs-ik_llamacpp-server-workloads-2026-11-22)):

| tok/s unless noted | gwenedeg serve (MTP, 8/4-bit KV) | llama.cpp (f16 KV, no MTP) | ik_llama.cpp (1 slot + MTP, 8/4-bit KV) |
|---|---|---|---|
| decode, 1 client, thinking on / off | **17.5 / 21.2** | 5.2 / 4.9 | 9.6 / 11.3 |
| decode, 4 clients at once (aggregate), thinking on / off | **23.0 / 26.2** | 5.2 / 5.3 (4 slots) | 7.3 / 8.6 (queued) |
| decode in a 32-37k-token session | **14.0-14.8** | 3.8-3.9 | 2.1-2.5 |
| a pi-shaped follow-up turn (+2.5k tokens) on a 32k session, wall | **72-75 s** | 218-224 s | 273-285 s |
| prefill, 0.8-2.5k-token prompts | **113-130** | 68-78 | 117-125 |
| prefill, a cold 31.8k-token prompt | **334-349 s** | 682 s | 309 s |
| perplexity on the same tokens (prose / code) | 9.52 / 7.13 | 9.480 / 7.141 (8/4-bit KV) | 9.493 / 7.145 |

llama.cpp is shown in its best measured configuration: an f16 KV cache, faster for it than 8-bit K / 4-bit V in every
row, and no MTP, which made it slower at every draft length. Against it, gwenedeg decodes 3.4-4.4x faster at one client,
4.1-5.7x at four and 3.7-3.9x at 32k, and prefills 1.4-1.9x faster on short prompts and 2.0x on the cold 32k prompt.
Against ik_llama.cpp, gwenedeg decodes 1.8-1.9x faster at one client, 2.6-3.6x at four and 5.5-7.2x at 32k; its prefill
is 0.90-1.11x ik's on short prompts and 0.89-0.92x on the cold 32k prompt. Quality is close: perplexities within
0.5%. One run per cell on a shared VM, and we configured the other two engines from their documentation, so their
authors may know better settings. gwenedeg's prefill and perplexity cells are that run with the 1.12-1.17x faster
prefill and the +0.4% prose perplexity that the per-256 activations measured on this file (docs/v4h.md sections 11-13);
the other engines' cells are as run.

Smaller models, same VM (8 / 12 threads): Qwen3-0.6B Q8_0 prefills 1,813 / 2,287 tok/s and decodes 207 / 165;
Qwen3.5-4B Q8_0 308 / 443 and 31 / 30. Against upstream qwen3.c on Qwen3-0.6B Q8_0: prefill of 451 tokens 2,058 tok/s at
8 threads, where qwen3.c prefills token by token at ~99; decode 148 against 101. The quantized files' per-file numbers,
perplexities and the Apple M1 Pro (NEON) results: [BENCHMARKS.md](BENCHMARKS.md).

## Quick start

Requirements: `make` and gcc (Linux) or Xcode's command-line tools (macOS); Python 3 (standard library only) for the
model download script.

```sh
make                                      # -> ./gwenedeg
scripts/download_models.py q8gguf         # Qwen3-0.6B Q8_0 (639 MB), pinned revision, checksummed
G=models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf

./gwenedeg $G -c 4096                         # interactive chat: one message per line, empty line / EOF ends
./gwenedeg $G -c 4096 -t 0 -n 200 -i "Why is the sky blue?"     # one turn, greedy, at most 200 tokens
./gwenedeg serve $G                           # OpenAI-compatible server on http://127.0.0.1:8080/v1

curl -s localhost:8080/v1/chat/completions \
  -d '{"messages": [{"role": "user", "content": "Hi!"}], "max_tokens": 32}'
```

`./gwenedeg` without arguments prints every option; [docs/usage.md](docs/usage.md) explains them. The server has no TLS
and binds to 127.0.0.1 without authentication by default (`--api-key KEY` or the `GWENEDEG_API_KEY` environment
variable requires a bearer token): keep it on localhost or a trusted network.

## Models

Qwen3 dense (0.6B, 1.7B, 4B, 8B; 4B-Instruct-2507 and 4B-Thinking-2507), Qwen3.5 dense (0.8B and 4B tested; the hybrid
Gated DeltaNet + gated attention architecture), Qwen3.8-27B (including Underdog Saluki 27B and NariQ), **Qwen4 / Qwen3.8-Flash-Next (`qwen4exp`: Qwen4-35B-A3B, ThinkingCap-Qwen3.8-Flash-Next)** with split GGUFs, SSD-paged Engram /
PLE tables, QSA sparse attention, and MTP, and **Inkling-2-Mini (`inkling2_loop`)**. GGUF types: **`Q4T` (`GGML_Q4T = 200`,
SIMD-native pre-tiled 4-bit LUT)**, `F16`, `Q4_0`, `Q4_1`, `Q8_0`, `Q5_0`, `Q5_1`, `Q2_K` .. `Q6_K`, and the i-quant mixes
(`IQ1_S` .. `IQ4_XS` / `IQ4_NL` / `Q2_0`), plus qwen3.c's `Q8_0` `.bin` export. `scripts/download_models.py --list` shows the downloadable sets. The model table, the
chat templates and what is not supported (legacy `qwen3moe` / `qwen35moe`, images, RoPE scaling, other GGUF types) are in
[docs/models.md](docs/models.md). No model weights are in this repository.

## Documentation

| | |
|---|---|
| **Users** | [docs/usage.md](docs/usage.md): command line, memory check, chat, speculative decoding, KV cache types · [docs/models.md](docs/models.md): model sets and files |
| **Operators** | [docs/server.md](docs/server.md): `gwenedeg serve` flags, endpoints, tool calls, speculation, pi / LiteLLM setups · [docs/docker.md](docs/docker.md): portable multi-ISA Docker images (`gwenedeg` & `gwenedeg-meta`), volumes, TOML config · [docs/memory-admission.md](docs/memory-admission.md): `--admit` · [docs/kv-disk.md](docs/kv-disk.md): the disk tier |
| **Internals** | [docs/library.md](docs/library.md): the C API and source map · [docs/q4t-format.md](docs/q4t-format.md): SIMD-native `Q4T` format & converter · [docs/iquants.md](docs/iquants.md) · [docs/kv-quant.md](docs/kv-quant.md) · [docs/qwen35.md](docs/qwen35.md) · [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md): changes from qwen3.c, rejected experiments, CI |
| **Measurements** | [BENCHMARKS.md](BENCHMARKS.md), [bench/](bench/) (raw logs), [CHANGELOG.md](CHANGELOG.md) (what moved per release) |
| **Open work** | [TODO.md](TODO.md), [IDEAS.md](IDEAS.md) |
| **History and lab notes** | [docs/notes/](docs/notes/qwen38-speculative.md): the dated notebook of the Qwen3.8-27B speculative-decoding work |
| **Tests** | [tests/README.md](tests/README.md) |

[docs/README.md](docs/README.md) is the index.

## Limitations

- Linux (gcc) is the main platform. macOS on Apple Silicon (Apple clang) builds and runs with the NEON kernels (tested on macOS only; the
  tests that compare generated text with goldens recorded on x86 need an arm64 baseline: [docs/usage.md](docs/usage.md#limitations)). The
  Windows code paths inherited from qwen3.c (OpenMP threads: build with `-fopenmp`) are kept but untested, and the server is POSIX only.
- Fast paths: x86-64 with AVX-512 VNNI or AVX2 + F16C (selected at compile time with `-march=native`; on a 32-core
  Zen 2 without AVX-512, Qwen3.8-27B `IQ3_S` with `--repack --act256 -D mtp` reaches 33-34 tok/s prefill and 10.6-11.4
  tok/s decode, [BENCHMARKS.md](BENCHMARKS.md#qwen38-27b-iq3_s-on-avx2-without-avx-512-2026-12-01)) and AArch64 with the
  dot-product extension. Other CPUs use the generic C kernels: the same bit-exact results, but slower. CPU only; one
  model per process (and its draft).
- Supported architectures: Qwen3 / Qwen3.5 / Qwen3.8 dense, Qwen4 (`qwen4exp` MoE + Engram + QSA), and Inkling-2 (`inkling2_loop`
  MoE); no legacy `qwen3moe` / `qwen35moe`, no images, no RoPE scaling, no Jinja interpreter (the chat templates are built in).
  `gwenedeg serve`: no TLS, `n` = 1, tool calls with Qwen3.5 / 3.8 / Inkling templates, a fixed pool of KV slots.

The full list is in [docs/usage.md](docs/usage.md#limitations) and [docs/server.md](docs/server.md#limitations).

## Testing

```sh
make models     # once: Qwen3-0.6B (~2.6 GB download), converted in a Python venv it makes (scripts/setup_venv.sh)
make test       # the regression suite
```

`make test` builds the binaries and runs the regression suite (tokenizer ids and logits against Hugging Face, batched
against sequential, thread-count and SIMD-against-generic bit-identity, the KV cache types, speculative decoding against
plain decoding, the server over HTTP, synthetic models with the bigger models' shapes). `make models` needs Python 3.11
or newer with `venv`; its `.venv` (1.1 GB) holds a CPU-only torch, transformers and numpy
(`PYTHON=python3.12 make models` picks the interpreter). qwen3.c's exporter is memory-hungry: 11 GB of RAM plus swap
were in use when it ran under a 4 GB cap. Groups whose model files are missing (Qwen3.5's, among others) are skipped
with a note. The suite runs as many test processes at once as the free memory allows, and keeps its temporary files (~10 GB at the peak)
in `/var/tmp`.
`make test-models` runs every downloaded bigger model. Counts, timings, memory and the other test groups:
[tests/README.md](tests/README.md); CI with Dagger and the benchmark scripts: [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

## Credits and license

Built by [Fovea](https://fovea.cc/).

Gwenedeg is MIT-licensed ([LICENSE](LICENSE)). The engine started from [qwen3.c](https://github.com/adriancable/qwen3.c)
by Adrian Cable (MIT), itself based on Andrej Karpathy's [llama2.c](https://github.com/karpathy/llama2.c) (MIT); an
unmodified copy of qwen3.c is kept in [third_party/qwen3.c](third_party/qwen3.c). The GGUF format and the quantization
block formats follow [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT); the implementation here is our own.
The Qwen models are by the Qwen team (Alibaba Cloud), Apache-2.0; **no model weights are included**,
`scripts/download_models.py` fetches them from Hugging Face. Third-party code, data and formats (Unicode tables, Qwen
chat templates and test data, LiteLLM's classifier rubric, the Beagle perplexity text, the optional mynah-slm
comparison) and their licenses are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
