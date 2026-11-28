#!/usr/bin/env bash
# Inkling-2 loader: the three tiny GGUFs, the schedule / expert layout / BF16 narrowing, and negative files.
# usage: tests/ink_load_test.sh [TINY_DIR [REAL_GGUF]]; skips if the tiny fixtures are not present.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
TINY="${1:-${TINY_GGUF_DIR:-/var/tmp/inkedeg-ref-hf/tiny-out}}"
if [[ ! -f "$TINY/tiny.gguf" ]]; then
    echo "ink_load_test: SKIP ($TINY/tiny.gguf not found)"
    exit 0
fi
WORK="${TMPDIR:-/var/tmp}/inkedeg-load-test"
rm -rf "$WORK"
mkdir -p "$WORK"
python3 -I tests/ink_load_cases.py "$TINY" "$WORK"
make -s -j4 build/ink_load_test
if [[ $# -ge 2 ]]; then
    build/ink_load_test "$TINY" "$WORK" "$2"
else
    build/ink_load_test "$TINY" "$WORK"
fi
for f in tiny.gguf tiny_q8.gguf tiny_bf16.gguf; do
    ids="$(OMP_NUM_THREADS=4 ./gwenedeg "$TINY/$f" -m tokenize -i text 2>/dev/null)"
    [[ "$ids" == 0 ]]
    OMP_NUM_THREADS=4 ./gwenedeg "$TINY/$f" --load-only >/dev/null
done
echo "ink_load_test.sh: PASS (tiny F32 / Q8_0 / BF16, negatives, tokenize, load-only)"
