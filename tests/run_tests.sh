#!/usr/bin/env bash
# Gwenedeg fast regression suite: tokenizer + logits vs HF (sequential and batched prefill),
# batched vs sequential logits, thread invariance, VNNI vs generic kernels, greedy tripwire, the
# library API (tests/api_test.c, built as build/api_test).
# Usage: tests/run_tests.sh [--update-greedy] [other tests/check.py options, e.g. -v, --only logits]
#        tests/run_tests.sh --models   the bigger Qwen3 models only (group models: every downloaded family file,
#                                      scripts/download_models.py family; slow, minutes; make test-models)
#        tests/run_tests.sh --long-context   the long-context checks only (group long, tests/check_long.py: Qwen3.5
#                                      at up to 98k positions; ~15-20 min; TMPDIR=/var/tmp where /tmp is small)
# Env:   OMP_NUM_THREADS (default 8), GWENEDEG_BIN (binary to test, default ./gwenedeg, built with make),
#        GWENEDEG_GENERIC (generic-kernel build to compare with, default ./gwenedeg-generic when GWENEDEG_BIN is
#        not set; with GWENEDEG_BIN set and GWENEDEG_GENERIC unset the kernels test is skipped; with GWENEDEG_BIN set the
#        api test is skipped too: it links the library objects of this tree),
#        GGUF (GGUF Q8_0 file for the gguf tests, default models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf;
#        skipped if missing), Q4 (GGUF Q4_K_M file for the q4 tests, default
#        models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_K_M.gguf; skipped if missing). SEQFILE_V1REF_COMMIT (default 915894a): the
#        build whose api_test (tests/make_seqfile_v1ref.sh, build/seqfile-v1ref) writes the reference seqfile files.
#        GWENEDEG_TEST_PROCS=N: at most N test processes at a time (tests/procslots.py; 0: no cap, ~25 model processes
#        at the start, ~12-16 GB; default: as many as MemAvailable holds at the start, no cap from ~19 GiB); N=6 fits a
#        10 GB memory cap (systemd-run -p MemoryMax=10G). GWENEDEG_TEST_MEM_WAIT=S: how long a load the memory check
#        refused for lack of free memory is retried (default 120 s), before its checks are skipped (exit status 3).
set -euo pipefail
# (deprecated: RUNQ / RUNQ_GENERIC, the names before 2026-11-22, when the binary was runq)
GWENEDEG_BIN="${GWENEDEG_BIN:-${RUNQ:-}}" GWENEDEG_GENERIC="${GWENEDEG_GENERIC:-${RUNQ_GENERIC:-}}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

MODEL="models/Qwen3-0.6B-q8.bin"
if [[ ! -f "$MODEL" ]]; then
    echo "error: $MODEL not found (run: make models)" >&2
    exit 1
fi
GGUF="${GGUF-models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf}"
if [[ -n "$GGUF" && ! -f "$GGUF" ]]; then
    echo "note: $GGUF not found, skipping the GGUF tests (scripts/download_models.py q8gguf)" >&2
    GGUF=""
fi
Q4="${Q4-models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_K_M.gguf}"
if [[ -n "$Q4" && ! -f "$Q4" ]]; then
    echo "note: $Q4 not found, skipping the Q4_K_M tests (scripts/download_models.py q4km)" >&2
    Q4=""
fi

Q35="${Q35-models/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q8_0.gguf}"
if [[ -n "$Q35" && ! -f "$Q35" ]]; then
    echo "note: $Q35 not found, skipping the Qwen3.5 tests (scripts/download_models.py 3.5-0.8b-q8)" >&2
    Q35=""
fi

API_TEST=""
V1REF=""
if [[ -z "$GWENEDEG_BIN" ]]; then
    make -s -j8 gwenedeg gwenedeg-generic api-test tools-test
    if [[ "$(uname -m)" == x86_64 ]]; then make -s -j8 build/bf16dp_test build/bf16dp_test-emu build/iq3s_avx2_test build/q8_0_avx2_test build/q4f16_test build/q4f16_test_avx2 build/q4f16_test_generic build/q4t_security_test; fi
    if [[ "$(make -s test-vnni)" == yes ]]; then make -s build/iq_repack_test build/iq_gemm_test build/iq64_test build/flat_bench; fi # (--repack's kernels, the i-quant GEMM, --act256's)
    GWENEDEG_BIN="$ROOT/gwenedeg"
    GWENEDEG_GENERIC="${GWENEDEG_GENERIC:-$ROOT/gwenedeg-generic}"
    API_TEST="$ROOT/build/api_test"
    # (the seqfile checks against the files of a build before TODO S9c.2: its api_test, built once)
    if git -C "$ROOT" cat-file -e "${SEQFILE_V1REF_COMMIT:-915894a}^{commit}" 2>/dev/null; then
        tests/make_seqfile_v1ref.sh build/seqfile-v1ref >/dev/null && V1REF="$ROOT/build/seqfile-v1ref/build/api_test"
    else
        echo "note: no git commit ${SEQFILE_V1REF_COMMIT:-915894a}, skipping seqfile/v1_same and seqfile/v2_on_v1_reader" >&2
    fi
fi

if [[ -x .venv/bin/python ]]; then
    PY=(.venv/bin/python -I)
else
    PY=(python3 -I)
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
# the goldens and thresholds are the per-32 activation definition (--no-act256); the file's own choice (auto: on for the
# K-quant / i-quant files) is tested by q35/act256_auto, the --act256 definition by the act256 runs of the q35 group.
# GWENEDEG_ACT256=auto runs the whole suite under the auto rule (its goldens would then differ)
export GWENEDEG_ACT256="${GWENEDEG_ACT256-0}"
unset GWENEDEG_API_KEY  # (gwenedeg serve's key when --api-key is not given: the servers of the tests take none)
ARGS=()
LONG=0
for x in "$@"; do
    if [[ "$x" == "--models" ]]; then ARGS+=(--only models)
    elif [[ "$x" == "--long-context" ]]; then ARGS+=(--only long); LONG=1
    else ARGS+=("$x"); fi
done
set -- "${ARGS[@]+"${ARGS[@]}"}"
if [[ $LONG == 1 ]]; then make -s -j8 long-ctx; fi
TEST_ISA="${GWENEDEG_TEST_ISA:-$(make -s test-isa)}"
export GWENEDEG_TEST_ISA="$TEST_ISA" # (server_test.py reads the ISA-specific timing / reasoning budgets)
TEST_REF_SET="${GWENEDEG_TEST_REF_SET:-$TEST_ISA}"
if [[ "$TEST_ISA" == avx2 && -z "${GWENEDEG_TEST_REF_SET:-}" ]]; then TEST_REF_SET="avx2-gcc$(make -s test-cc-major)"; fi
exec "${PY[@]}" tests/check.py --gwenedeg "$GWENEDEG_BIN" --generic "${GWENEDEG_GENERIC:-}" --model "$MODEL" --gguf "$GGUF" --q4 "$Q4" \
    --api-test "$API_TEST" --v1ref-api-test "$V1REF" --q35 "$Q35" --isa "$TEST_ISA" --ref-set "$TEST_REF_SET" "$@"
