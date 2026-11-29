#!/usr/bin/env python3
"""synth-nl.gguf (~100 MB): a small Qwen3 model whose matrices are IQ4_NL and Q2_0 (src/iquants.h, INK.2: the formats of
Inkling-2-Mini's ffn_down_exps), at shapes no 256-column super-block fits: dim 576 (9 x 64), 8 query / 2 kv heads of 64
(q dim 512), ffn 1152 (Inkling's expert width: 18 x 64), 3 layers; every matrix an IQ4_NL or a Q2_0 one, mixed within the
fused q / k / v and gate / up phases (layer 0: q IQ4_NL, k Q2_0, v IQ4_NL, o Q2_0, gate IQ4_NL, up Q2_0, down IQ4_NL;
layer 1 the other way round; layer 2 all IQ4_NL); a tied Q8_0 token_embd (dim 576 is 18 blocks of 32). Random weights
(seed 5, N(0, 0.05) scaled by a per-row factor), norms ~1: not a language model, a test of the loader and the
kernels (tests/check_nl.py). The tokenizer metadata is copied from Qwen3-0.6B-Q4_K_M.gguf (--src).

Usage: python3 -I tests/make_synth_nl.py [--src Qwen3-0.6B-Q4_K_M.gguf] [--out build/synth] [--force]
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ggufmini as G  # noqa: E402
import iqquant as Q  # noqa: E402
import make_synth as MS  # noqa: E402

ROOT = os.path.dirname(HERE)
DIM, HEADS, KV_HEADS, HD, FFN, LAYERS = 576, 8, 2, 64, 1152, 3
NL, Q20 = G.IQ4_NL, G.Q2_0
TYPES = [  # per layer: q, k, v, o, gate, up, down
    [NL, Q20, NL, Q20, NL, Q20, NL],
    [Q20, NL, Q20, NL, Q20, NL, Q20],
    [NL] * 7,
]
ROLES = ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")


def q8_0(x):
    """Q8_0 blocks of float32 (rows, cols), cols % 32 == 0: fp16 d = amax / 127, q = round(x / d)"""
    nr, nc = x.shape
    xb = x.reshape(-1, 32)
    d = (np.abs(xb).max(1) / 127).astype(np.float16)
    df = d.astype(np.float32)
    q = np.rint(xb / np.where(df == 0, 1, df)[:, None]).astype(np.int8)
    out = np.zeros((xb.shape[0], 34), np.uint8)
    out[:, 0:2] = d.reshape(-1, 1).view(np.uint8)
    out[:, 2:] = q.view(np.uint8)
    return out.reshape(nr, nc // 32 * 34)


def build(f, path):
    rng = np.random.default_rng(5)
    V = f.tensors["token_embd.weight"][0][1]
    extra = {
        "qwen3.block_count": (G.GV_U32, LAYERS), "qwen3.embedding_length": (G.GV_U32, DIM),
        "qwen3.feed_forward_length": (G.GV_U32, FFN), "qwen3.attention.head_count": (G.GV_U32, HEADS),
        "qwen3.attention.head_count_kv": (G.GV_U32, KV_HEADS), "qwen3.attention.key_length": (G.GV_U32, HD),
        "qwen3.attention.value_length": (G.GV_U32, HD), "qwen3.rope.freq_base": (G.GV_F32, 1e6),
        "qwen3.context_length": (G.GV_U32, 4096),
        "general.name": (G.GV_STR, "gwenedeg-synth-nl (IQ4_NL / Q2_0 at k % 256 != 0)"),
    }
    kvs = MS.metadata(f, MS.template("instruct-2507"), extra)
    kvs = [(k, r) for k, r in kvs if not k.startswith("quantize.")]

    def w(d, k, scale=0.05):
        return (rng.standard_normal((d, k)).astype(np.float32) * scale * rng.uniform(0.5, 1.5, (d, 1)).astype(np.float32))

    emb = np.concatenate([q8_0(w(min(8192, V - r0), DIM, 0.03)) for r0 in range(0, V, 8192)])
    tensors = [("token_embd.weight", (DIM, V), G.Q8_0, emb.tobytes()),
               ("output_norm.weight", (DIM,), G.F32, (1 + 0.1 * rng.standard_normal(DIM)).astype(np.float32).tobytes())]
    qd, kvd = HEADS * HD, KV_HEADS * HD
    for l in range(LAYERS):
        for role, ty, (d, k) in zip(ROLES, TYPES[l], ((qd, DIM), (kvd, DIM), (kvd, DIM), (DIM, qd), (FFN, DIM), (FFN, DIM), (DIM, FFN))):
            tensors.append((f"blk.{l}.{role}.weight", (k, d), ty, Q.quantize(ty, w(d, k)).tobytes()))
        for role, n in (("attn_norm", DIM), ("ffn_norm", DIM), ("attn_q_norm", HD), ("attn_k_norm", HD)):
            tensors.append((f"blk.{l}.{role}.weight", (n,), G.F32, (1 + 0.1 * rng.standard_normal(n)).astype(np.float32).tobytes()))
    G.write_gguf(path, kvs, tensors)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", default=MS.SRC)
    ap.add_argument("--out", default=MS.OUT)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if not os.path.exists(a.src):
        print(f"missing {a.src}", file=sys.stderr)
        return 2
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "synth-nl.gguf")
    if a.force or not os.path.exists(path):
        build(G.GgufFile(a.src), path)
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
