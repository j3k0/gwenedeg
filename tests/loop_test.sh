#!/usr/bin/env bash
# Fake-loop test (INK.1 B): GWENEDEG_TEST_LOOP=a:b:n repeats layers a..b n times, each application with its own KV slot,
# on Qwen3-0.6B Q8_0. The logits must be bit-identical across -b 1 / 7 / 64, 3 vs 4 threads, KV f16 / bf16, and the
# AVX-512 vs the generic build; and different from the plain model's (the hook is active).
# Usage: tests/loop_test.sh [MODEL]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
M="${1:-$ROOT/models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf}"
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
SHORT="The quick brown fox jumps over the lazy dog."
LONG="$(for i in $(seq 1 40); do printf 'Sentence %d: the quick brown fox jumps over the lazy dog near the river. ' $i; done)"
fail=0
run() { # NAME LOOP BIN THREADS KV B PROMPT
    GWENEDEG_TEST_LOOP="$2" OMP_NUM_THREADS="$4" "$3" "$M" -c 1024 -k "$5" -m logits -b "$6" -i "$7" -o "$T/$1" >/dev/null 2>"$T/$1.err" || { echo "run $1 failed"; cat "$T/$1.err"; fail=1; }
}
for loop in 2:5:3 0:27:2 10:10:2; do
    for p in short long; do
        P="$SHORT"; [[ $p = long ]] && P="$LONG"
        run ref "$loop" "$ROOT/gwenedeg" 4 f16 1 "$P"
        h0=$(sha256sum <"$T/ref" | cut -c1-16)
        for cfg in "gwenedeg 4 f16 7" "gwenedeg 4 f16 64" "gwenedeg 3 f16 64" "gwenedeg 3 f16 1" "gwenedeg-generic 4 f16 1" "gwenedeg-generic 3 f16 64" "gwenedeg-generic 4 f16 7"; do
            set -- $cfg
            run x "$loop" "$ROOT/$1" $2 $3 $4 "$P"
            h=$(sha256sum <"$T/x" | cut -c1-16)
            [[ $h = $h0 ]] || { echo "DIFF loop=$loop $p: $cfg"; fail=1; }
        done
        run plain "" "$ROOT/gwenedeg" 4 f16 1 "$P"
        [[ $(sha256sum <"$T/plain" | cut -c1-16) != $h0 ]] || { echo "loop=$loop $p: same as the plain model (hook inactive)"; fail=1; }
        # bf16 KV: self-consistent across -b
        run b1 "$loop" "$ROOT/gwenedeg" 4 bf16 1 "$P"; run b2 "$loop" "$ROOT/gwenedeg" 4 bf16 64 "$P"
        cmp -s "$T/b1" "$T/b2" || { echo "DIFF loop=$loop $p: bf16 b1 vs b64"; fail=1; }
        echo "loop $loop $p: $h0"
    done
done
# a hybrid (DeltaNet + attention) synthetic model, if built: per-application DeltaNet slots
S="$ROOT/build/synth-q35/synth-q35-27b.gguf"
if [[ -f $S ]]; then
    ref=""
    for cfg in "gwenedeg 4 1" "gwenedeg 4 7" "gwenedeg 3 64" "gwenedeg-generic 3 7"; do
        set -- $cfg
        GWENEDEG_TEST_LOOP=1:5:3 OMP_NUM_THREADS=$2 "$ROOT/$1" "$S" -c 512 -m logits -b $3 -i "$SHORT $SHORT" -o "$T/h" >/dev/null 2>&1 || { echo "hybrid run failed: $cfg"; fail=1; }
        h=$(sha256sum <"$T/h" | cut -c1-16); [[ -z $ref ]] && ref=$h
        [[ $h = $ref ]] || { echo "DIFF hybrid loop: $cfg"; fail=1; }
    done
    echo "hybrid loop 1:5:3: $ref"
fi
[[ $fail = 0 ]] && echo "loop_test: all identical" || { echo "loop_test: FAILED"; exit 1; }
