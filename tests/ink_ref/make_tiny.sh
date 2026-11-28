#!/bin/sh
# Regenerate the tiny inkling2_loop reference set (HF fp32 golden + GGUFs + numpy-forward outputs) and verify
# it against tests/ink_ref/hashes.sha256. Everything lands in BUILDDIR (default build/ink_ref, git-ignored).
#
# usage: [INK_PY=/path/to/venv/bin/python] tests/ink_ref/make_tiny.sh [BUILDDIR]
# INK_PY needs torch (CPU) + transformers 5.24.1 + safetensors + numpy (see tests/ink_ref/README.md);
# only tiny.py needs torch/transformers, the rest runs on plain python3 with numpy + safetensors.
set -eu
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
PY=${INK_PY:-/var/tmp/inkedeg-ref-hf/venv/bin/python}
OUT=${1:-$ROOT/build/ink_ref}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
cd "$ROOT"
echo "== python: $PY"; "$PY" -I -c 'import torch, transformers; print("  torch", torch.__version__, "transformers", transformers.__version__)'

echo "== tiny.py (HF fp32 model, goldens)"
"$PY" -I tests/ink_ref/tiny.py "$OUT/tiny"

echo "== plan_ref.py (independent forward vs HF; must print no MISMATCH)"
"$PY" -I tests/ink_ref/plan_ref.py "$OUT/tiny"

echo "== tiny_gguf.py (f32 / bf16 / q8_0)"
"$PY" -I tests/ink_ref/tiny_gguf.py "$OUT/tiny" "$OUT/tiny.gguf" f32
"$PY" -I tests/ink_ref/tiny_gguf.py "$OUT/tiny" "$OUT/tiny_bf16.gguf" bf16
"$PY" -I tests/ink_ref/tiny_gguf.py "$OUT/tiny" "$OUT/tiny_q8.gguf" q8_0

# tiny2: the same model with hidden_size > num_attention_heads * head_dim (nh * hd != dim: the buffers whose
# width the default model cannot distinguish; tests/ink_fwd_check.py runs it too)
echo "== tiny.py (INK_TINY_CFG, hidden 192: nh*hd 128 != dim 192)"
INK_TINY_CFG='{"hidden_size": 192}' "$PY" -I tests/ink_ref/tiny.py "$OUT/tiny2"

echo "== plan_ref.py (tiny2 vs HF; must print no MISMATCH)"
"$PY" -I tests/ink_ref/plan_ref.py "$OUT/tiny2"

echo "== tiny_gguf.py (tiny2 f32)"
"$PY" -I tests/ink_ref/tiny_gguf.py "$OUT/tiny2" "$OUT/tiny2.gguf" f32

IDS=$("$PY" -I -c "import numpy as np; print(','.join(map(str, np.load('$OUT/tiny/ref.npz')['input_ids'].tolist())))")
echo "== np_forward.py (ids $IDS)"
"$PY" -I tests/ink_ref/np_forward.py "$OUT/tiny.gguf" "$OUT/np-tiny" --ids "$IDS" --ref "$OUT/tiny/ref.npz"
"$PY" -I tests/ink_ref/np_forward.py "$OUT/tiny.gguf" "$OUT/np-tiny-split16" --ids "$IDS" --split 16 --ref "$OUT/tiny/ref.npz"
"$PY" -I tests/ink_ref/np_forward.py "$OUT/tiny_bf16.gguf" "$OUT/np-tiny-bf16" --ids "$IDS"
"$PY" -I tests/ink_ref/np_forward.py "$OUT/tiny_q8.gguf" "$OUT/np-tiny-q8" --ids "$IDS"
"$PY" -I tests/ink_ref/np_forward.py "$OUT/tiny2.gguf" "$OUT/np-tiny2" --ids "$IDS" --ref "$OUT/tiny2/ref.npz"

echo "== check_hashes.py"
python3 -I tests/ink_ref/check_hashes.py "$OUT"
